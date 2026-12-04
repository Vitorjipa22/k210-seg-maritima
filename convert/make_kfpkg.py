"""Empacota o kmodel em .kfpkg para gravar em 0x300000 (sem prefixo sha256, sem tocar no firmware).
Uso: python convert/make_kfpkg.py model/trained.kmodel model/trained.kfpkg"""
import os, sys, zipfile

FLASH_LIST = '{\n "version": "0.1.0",\n "files": [\n  {\n   "address": 0x300000,\n   "bin": "%s",\n   "sha256Prefix": false\n  }\n ]\n}\n'


def make_kfpkg(kmodel, out):
    name = os.path.basename(kmodel)
    with zipfile.ZipFile(out, "w") as z:
        z.write(kmodel, name)
        z.writestr("flash-list.json", FLASH_LIST % name)
    return FLASH_LIST % name


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(make_kfpkg(sys.argv[1], sys.argv[2]))
