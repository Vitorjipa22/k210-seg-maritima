"""Página no PC para a segmentação rodando NA K210: modo câmera (stream) ou imagem enviada pelo usuário.
Toda a inferência acontece na placa; o PC só envia os bytes da imagem, lê a grade 10x14 de volta e desenha.
Reinicia a placa e assume o laço via REPL (não altera /flash/main.py). Serve http://127.0.0.1:8765/ (somente local).
  Modo stream:  G <ms> <grade>  a cada quadro + T <miniatura 80x60 RGB565 b64> a cada 3 quadros
  Modo imagem:  a imagem (recortada para 4:3, 320x240, JPEG) vai para /flash/sim.jpg; a placa roda 3x
                (resize 224x160 -> KPU -> argmax) e devolve  I <ms médio> <grade>
Encerrar: Ctrl-C no terminal onde ele está rodando."""
import base64, http.server, io, json, os, queue, re, threading, time
from collections import deque
import k210util
import numpy as np, serial
from PIL import Image

PORT, OW, OH, TW, TH, EVERY = 8765, 14, 10, 80, 60, 3
MAX_BODY = 8 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 40_000_000
HOSTS = {"127.0.0.1:%d" % PORT, "localhost:%d" % PORT}
ORIGINS = {"http://" + h for h in HOSTS}

HTML = """<!doctype html><meta charset=utf-8><title>K210 - segmentação</title>
<style>
body{margin:0;background:#fff;color:#191919;font-family:system-ui,sans-serif}
header{display:flex;align-items:center;gap:26px;padding:14px 20px;border-bottom:1px solid #e3e3e3;flex-wrap:wrap}
h1{font-size:16px;margin:0;font-weight:600}
.fps{font-size:44px;font-weight:700;line-height:1;font-variant-numeric:tabular-nums}.fps small{display:block;font-size:12px;font-weight:400;color:#666;margin-top:2px}
.sub{font-size:13px;color:#666}
.ctl{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:12px 20px;border-bottom:1px solid #e3e3e3}
button,label.btn{font:inherit;font-size:14px;padding:7px 14px;border:1px solid #c9c9c9;background:#fff;border-radius:6px;cursor:pointer;color:#191919}
button.on{background:#191919;color:#fff;border-color:#191919}button:disabled{opacity:.5;cursor:default}
#status{font-size:13px;color:#666}#status.err{color:#c0392b}
main{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;padding:16px 20px;max-width:1200px}
figure{margin:0}canvas{width:100%;aspect-ratio:4/3;background:#f2f2f2;border:1px solid #e3e3e3;display:block}
figcaption{font-size:13px;font-weight:600;margin-top:6px}figcaption span{font-weight:400;color:#666}
.leg{padding:0 20px 8px;font-size:13px;display:flex;gap:18px;flex-wrap:wrap;align-items:center}
.leg i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.note{padding:4px 20px 18px;font-size:12px;color:#666;max-width:1100px;line-height:1.5}
</style>
<header><h1>MobileNetV1 α=0,5 · 224×160 · rodando na K210</h1>
<div class=fps><span id=fps>–</span><small id=fpslabel>FPS de inferência (na placa)</small></div>
<div class=sub id=sub></div></header>
<div class=ctl>
<button id=bs>Câmera (stream)</button>
<label class=btn id=lb>Enviar imagem…<input id=file type=file accept="image/*" hidden></label>
<span id=status></span></div>
<main>
<figure><canvas id=c0 width=320 height=240></canvas><figcaption id=t0>Original</figcaption></figure>
<figure><canvas id=c1 width=320 height=240></canvas><figcaption>Segmentação <span>(grade 10×14, calculada na K210)</span></figcaption></figure>
<figure><canvas id=c2 width=320 height=240></canvas><figcaption>Overlay <span>(original + segmentação)</span></figcaption></figure>
</main>
<div class=leg id=leg></div>
<div class=note id=note></div>
<script>
const COL=[[244,114,48],[37,125,224],[0,184,148]],NAME=['obstáculo','água','céu'],OW=14,OH=10;
const $=i=>document.getElementById(i);
$('leg').innerHTML=COL.map((c,i)=>`<span><i style="background:rgb(${c})"></i>${NAME[i]} <b id=p${i}>–</b></span>`).join('');
const [c0,c1,c2]=['c0','c1','c2'].map(i=>$(i).getContext('2d'));
const img=new Image();let key='';
function cells(ctx,grid,a){const w=320/OW,h=240/OH;ctx.globalAlpha=a;
 for(let j=0;j<OH;j++)for(let i=0;i<OW;i++){ctx.fillStyle=`rgb(${COL[grid[j*OW+i]]})`;ctx.fillRect(Math.floor(i*w),Math.floor(j*h),Math.ceil(w),Math.ceil(h));}ctx.globalAlpha=1;}
async function post(url,body){try{const r=await fetch(url,{method:'POST',body});if(!r.ok){$('status').className='err';$('status').textContent='erro: '+await r.text();}}catch(e){$('status').className='err';$('status').textContent='erro: '+e;}}
$('bs').onclick=()=>post('api/mode',JSON.stringify({mode:'stream'}));
$('file').onchange=async e=>{const f=e.target.files[0];e.target.value='';if(!f)return;$('status').className='';$('status').textContent='enviando…';await post('api/image',f);};
function draw(s){
 const im=s.mode==='image';
 $('bs').className=im?'':'on';$('bs').disabled=s.busy;$('lb').style.opacity=s.busy?.5:1;$('lb').style.pointerEvents=s.busy?'none':'auto';
 $('status').className=(s.status||'').startsWith('erro')?'err':'';$('status').textContent=s.status||'';
 $('t0').innerHTML=im?'Original <span>(imagem enviada, recortada para 4:3)</span>':'Original <span>(câmera, miniatura 80×60 ampliada)</span>';
 $('fpslabel').textContent=im?'FPS equivalente da inferência (média de 3 execuções na placa)':'FPS de inferência (na placa)';
 const g=s.grid?[...s.grid].map(Number):null;
 if(g){c1.clearRect(0,0,320,240);cells(c1,g,1);const cnt=[0,0,0];g.forEach(k=>cnt[k]++);cnt.forEach((n,k)=>$('p'+k).textContent=Math.round(100*n/g.length)+'%');}
 if(img.complete&&img.naturalWidth){c0.drawImage(img,0,0,320,240);c2.drawImage(img,0,0,320,240);const og=im?g:(s.thumb_grid?[...s.thumb_grid].map(Number):null);if(og)cells(c2,og,0.45);}
 $('fps').textContent=s.fps_inf?s.fps_inf.toFixed(2):'–';
 $('sub').textContent=s.ms?(im?`${s.ms} ms por inferência (resize + KPU + argmax, sem câmera)`:`${s.ms} ms por quadro · transmissão: ${s.fps_stream.toFixed(2)} quadros/s`):'aguardando a placa…';
 $('note').textContent=im?'Modo imagem: o PC só envia os bytes da imagem (320×240, JPEG) pela serial. Decodificação, redução para 224×160, KPU e argmax são feitos na K210; o PC desenha a grade devolvida. O OLED da placa mostra o mesmo resultado.':'Modo câmera: a segmentação e o FPS vêm da K210 a cada quadro. A imagem original é uma miniatura 80×60 enviada pela serial (115200 baud) a cada 3 quadros; o quadro real tem 320×240 e fica na placa. FPS = 1000 / tempo de (captura + redução + KPU + argmax), sem a transmissão.';}
async function tick(){try{const s=await (await fetch('state.json?'+Date.now())).json();
 const k=s.mode==='image'?'u'+s.image_id:'f'+s.frame_id;
 if(k!==key){key=k;await new Promise(r=>{img.onload=r;img.onerror=r;img.src=(s.mode==='image'?'upload.jpg?':'frame.png?')+s.image_id+'_'+s.frame_id;});}
 draw(s);}catch(e){}setTimeout(tick,250);}
tick();
</script>"""
# tudo é servido da memória (nada de arquivos em disco: no Windows, trocar um arquivo aberto pelo servidor falha)
blobs = {"/": (HTML.encode("utf-8"), "text/html; charset=utf-8"), "/index.html": (HTML.encode("utf-8"), "text/html; charset=utf-8")}

state = dict(mode="stream", busy=False, status="", n=0, ms=0, fps_inf=0.0, fps_stream=0.0, grid=None,
             thumb_grid=None, frame_id=0, image_id=0)
lock = threading.Lock(); cmds = queue.Queue()

def set_state(**kw):
    with lock:
        state.update(kw)
        blobs["/state.json"] = (json.dumps(state).encode("utf-8"), "application/json")

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def end_headers(self): self.send_header("Cache-Control", "no-store"); super().end_headers()
    def _ok(self):
        if self.headers.get("Host", "") not in HOSTS: self.send_error(403); return False
        return True
    def do_GET(self):
        if not self._ok(): return
        b = blobs.get(self.path.split("?")[0])
        if b is None: self.send_error(404); return
        self.send_response(200); self.send_header("Content-Type", b[1]); self.send_header("Content-Length", str(len(b[0]))); self.end_headers()
        self.wfile.write(b[0])
    def do_POST(self):
        if not self._ok(): return
        o = self.headers.get("Origin")
        if o is not None and o not in ORIGINS: self.send_error(403); return
        n = int(self.headers.get("Content-Length", "0") or 0)
        if n <= 0 or n > MAX_BODY: self.send_error(413, "corpo invalido ou maior que 8 MB"); return
        body = self.rfile.read(n)
        if state["busy"]: self.send_error(409, "a placa esta ocupada"); return
        if self.path == "/api/mode":
            try: ok = json.loads(body).get("mode") == "stream"
            except Exception: ok = False
            if not ok: self.send_error(400, "modo invalido"); return
            cmds.put(("stream", None))
        elif self.path == "/api/image":
            try:
                im = Image.open(io.BytesIO(body)); im.load(); im = im.convert("RGB")
                w, h = im.size; tw = min(w, h * 4 // 3); th = tw * 3 // 4          # recorte central 4:3
                x0, y0 = (w - tw) // 2, (h - th) // 2
                im = im.crop((x0, y0, x0 + tw, y0 + th))
                u = io.BytesIO(); im.resize((640, 480), Image.LANCZOS).save(u, "JPEG", quality=90); blobs["/upload.jpg"] = (u.getvalue(), "image/jpeg")
                b = io.BytesIO(); im.resize((320, 240), Image.LANCZOS).save(b, "JPEG", quality=85)
            except Exception as e:
                self.send_error(400, "imagem invalida: %s" % type(e).__name__); return
            cmds.put(("image", b.getvalue()))
        else:
            self.send_error(404); return
        set_state(busy=True)
        self.send_response(202); self.end_headers(); self.wfile.write(b"ok")

srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()

s = k210util.open_serial(timeout=0.5)

def paste(code, until, timeout=60):
    s.write(b"\x03"); time.sleep(.2); s.reset_input_buffer(); s.write(b"\x05"); time.sleep(.2)
    for l in code.splitlines(): s.write(l.encode() + b"\r\n"); time.sleep(0.02)
    s.write(b"\x04"); buf = b""; end = time.time() + timeout
    while time.time() < end and until.encode() not in buf and b"Error" not in buf: buf += s.read(4096)
    return buf.decode(errors="replace")

def to_repl():
    for _ in range(40):                      # manda Ctrl-C até aparecer o prompt do REPL
        s.write(b"\x03"); time.sleep(.5); r = s.read(3000)
        if b">>>" in r: time.sleep(.4); s.reset_input_buffer(); return True
    return False

STREAM = """import ubinascii
def stream(every=%d, tw=%d, th=%d):
    n = 0
    while True:
        t0 = time.ticks_ms()
        show = sensor.snapshot()
        small = show.resize(W, H)
        small.pix_to_ai()
        v = kpu.forward(task, small)[:]
        del small
        cls = classify(v)
        ms = time.ticks_diff(time.ticks_ms(), t0)
        if HAS_OLED:
            draw_oled(cls, 1000.0 / ms)
        print('G %%d %%s' %% (ms, ''.join(str(c) for c in cls)))
        if n %% every == 0:
            t = show.resize(tw, th)
            print('T ' + ubinascii.b2a_base64(t.to_bytes()).decode().strip().replace('\\n', ''))
            del t
        n += 1
        gc.collect()
stream()
""" % (EVERY, TW, TH)

IMGRUN = """img = image.Image('/flash/sim.jpg')
tt = []
for _ in range(3):
    t0 = time.ticks_ms()
    small = img.resize(W, H)
    small.pix_to_ai()
    v = kpu.forward(task, small)[:]
    del small
    cls = classify(v)
    tt.append(time.ticks_diff(time.ticks_ms(), t0))
del img
gc.collect()
ms = sum(tt) // 3
if HAS_OLED:
    draw_oled(cls, 1000.0 / ms)
print('I %d %s' % (ms, ''.join(str(c) for c in cls)))
print('FIM')"""

def start_stream():
    if not to_repl(): raise RuntimeError("a placa nao voltou ao REPL")
    s.write(b"\x05"); time.sleep(.2)
    for l in STREAM.splitlines(): s.write(l.encode() + b"\r\n"); time.sleep(0.02)
    s.write(b"\x04")

def run_image(jpg):
    set_state(status="enviando a imagem para a K210…")
    if not to_repl(): raise RuntimeError("a placa nao voltou ao REPL")
    b64 = base64.b64encode(jpg).decode()
    paste("import ubinascii, gc\ngc.collect()\nf = open('/flash/sim.jpg', 'wb')\nprint('OPEN')", "OPEN\r\n>>>")
    for k in range(0, len(b64), 2400):
        paste("".join("f.write(ubinascii.a2b_base64('%s'))\n" % b64[j:j + 480] for j in range(k, min(k + 2400, len(b64)), 480)) + "gc.collect()\nprint('W')", "W\r\n>>>")
        set_state(status="enviando a imagem para a K210… %d%%" % min(100, 100 * (k + 2400) // len(b64)))
    paste("f.close()\ngc.collect()\nprint('UP')", "UP\r\n>>>")
    set_state(status="processando na K210…")
    r = paste(IMGRUN, "FIM\r\n>>>", 90)
    m = re.search(r"^I (\d+) ([012]{%d})\r?$" % (OW * OH), r, re.M)
    if not m: raise RuntimeError("resposta inesperada da placa: " + r[-200:].replace("\r\n", " | "))
    ms = int(m.group(1))
    set_state(mode="image", busy=False, status="pronto: processado na K210", ms=ms, fps_inf=1000.0 / ms, grid=m.group(2),
              image_id=state["image_id"] + 1, fps_stream=0.0)

s.dtr = False; s.rts = True; time.sleep(.3); s.rts = False
print("reiniciando a placa (boot ~10 s)..."); time.sleep(8)
start_stream()
print("pronto -> abra http://127.0.0.1:%d/  (encerrar: Ctrl-C)" % PORT, flush=True)
set_state()
ts = deque(maxlen=11); ms_hist = deque(maxlen=5); last_grid = [None]; buf = b""
try:
    while True:
        try:
            cmd = cmds.get_nowait()
        except queue.Empty:
            cmd = None
        if cmd:
            kind, payload = cmd
            try:
                if kind == "image": run_image(payload)
                else:
                    start_stream(); ts.clear(); ms_hist.clear(); buf = b""
                    set_state(mode="stream", busy=False, status="", grid=None, thumb_grid=None, ms=0, fps_inf=0.0)
            except Exception as e:
                print("erro:", e, flush=True)
                try: start_stream(); ts.clear(); ms_hist.clear(); buf = b""
                except Exception: pass
                set_state(mode="stream", busy=False, status="erro: %s" % e)
            continue
        if state["mode"] == "image":
            s.read(4096); time.sleep(.1); continue
        buf += s.read(4096)
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1); line = line.decode(errors="ignore").strip()
            m = re.match(r"^G (\d+) ([012]{%d})$" % (OW * OH), line)
            if m:
                ts.append(time.time()); ms_hist.append(int(m.group(1))); last_grid[0] = m.group(2)
                set_state(n=state["n"] + 1, ms=int(m.group(1)), grid=m.group(2), fps_inf=1000.0 / (sum(ms_hist) / len(ms_hist)),
                          fps_stream=(len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 0.0); continue
            m = re.match(r"^T (\S+)$", line)
            if m:
                try:
                    raw = base64.b64decode(m.group(1))
                    if len(raw) == TW * TH * 2:
                        a = np.frombuffer(raw, ">u2").reshape(TH, TW).astype(np.uint16)
                        rgb = np.stack([(a >> 11) << 3, ((a >> 5) & 63) << 2, (a & 31) << 3], -1).astype(np.uint8)
                        fb = io.BytesIO(); Image.fromarray(rgb).save(fb, "PNG"); blobs["/frame.png"] = (fb.getvalue(), "image/png")
                        set_state(frame_id=state["frame_id"] + 1, thumb_grid=last_grid[0])
                except Exception: pass
        if state["n"] and state["n"] % 20 == 0:
            print("quadros: %d  FPS inferência %.2f  transmissão %.2f" % (state["n"], state["fps_inf"], state["fps_stream"]), flush=True); state["n"] += 1
except KeyboardInterrupt:
    pass
finally:
    try: s.write(b"\x03\x03")
    except Exception: pass
    srv.shutdown(); print("encerrado")
