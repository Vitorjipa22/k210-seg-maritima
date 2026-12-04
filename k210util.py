"""Utilidades multiplataforma (Windows, Linux, macOS) usadas por todos os scripts.

Ao ser importado:
  * troca o diretório de trabalho para a raiz do repositório (os scripts usam caminhos relativos);
  * força UTF-8 na saída do terminal (o console do Windows usa cp1252 e quebraria com acentos e "α").

Porta serial: variável de ambiente K210_PORT (ex.: COM5 no Windows, /dev/ttyUSB0 no Linux);
se não estiver definida, procura sozinho um adaptador USB-serial conhecido (CP210x, CH340, FTDI).
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

BAUD = 115200
_KNOWN_VIDS = {0x10C4: "CP210x", 0x1A86: "CH340", 0x0403: "FTDI"}


def find_port():
    """Retorna o nome da porta serial da K210 ou levanta SystemExit com uma mensagem clara."""
    p = os.environ.get("K210_PORT")
    if p:
        return p
    from serial.tools import list_ports
    cands = [x for x in list_ports.comports() if x.vid in _KNOWN_VIDS]
    if len(cands) == 1:
        return cands[0].device
    todas = ", ".join("%s (%s)" % (x.device, x.description) for x in list_ports.comports()) or "nenhuma"
    if not cands:
        raise SystemExit("Nenhum adaptador USB-serial da K210 encontrado. Portas vistas: %s.\n"
                         "Conecte a placa (no Windows, instale o driver CP210x) ou defina K210_PORT." % todas)
    raise SystemExit("Mais de uma porta candidata: %s.\nDefina K210_PORT com a porta da K210 "
                     "(PowerShell: $env:K210_PORT='COM5'; cmd: set K210_PORT=COM5)." % todas)


def open_serial(timeout=1):
    import serial
    return serial.Serial(find_port(), BAUD, timeout=timeout)
