"""Baixa o MaSTr1325 (imagens e máscaras 512x384) do site do ViCoS e extrai em data/mastr1325/{images,masks}.
Confere o SHA256 dos zips. O dataset NÃO faz parte deste repositório (veja a licença/termos no site do ViCoS).
Uso: python data/get_mastr.py"""
import hashlib, os, sys, urllib.request, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import k210util

BASE = "https://data.vicos.si/borja/mastr1325_dataset/"
FILES = [  # (zip, sha256, subpasta)
    ("MaSTr1325_images_512x384.zip", "3763337e780f463d8af98757f11dae4b00945d969dc04575fbbc5e5b0da56052", "images"),
    ("MaSTr1325_masks_512x384.zip", "1e2daf08637bad9acfc2aa2c7a5674982ba66d6005d61bd0f633cdb7fc286ab9", "masks"),
]
root = os.path.join("data", "mastr1325")
for name, sha, sub in FILES:
    zp = os.path.join(root, "zip", name)
    os.makedirs(os.path.dirname(zp), exist_ok=True)
    if not os.path.isfile(zp):
        print("baixando", BASE + name)
        urllib.request.urlretrieve(BASE + name, zp)
    h = hashlib.sha256(open(zp, "rb").read()).hexdigest()
    if h != sha:
        raise SystemExit("SHA256 de %s diferente do esperado (%s). Apague o arquivo e tente de novo." % (name, h))
    dst = os.path.realpath(os.path.join(root, sub)); os.makedirs(dst, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():                                   # impede caminhos fora da pasta de destino
            t = os.path.realpath(os.path.join(dst, n))
            if t != dst and not t.startswith(dst + os.sep):
                raise SystemExit("caminho suspeito no zip: " + n)
        z.extractall(dst)
        print(name, "->", dst, len(z.namelist()), "arquivos")
print("pronto. Próximo passo: python train_prepare.py")
