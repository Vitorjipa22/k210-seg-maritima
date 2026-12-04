import sys, zipfile, os
z, dst = sys.argv[1], os.path.realpath(sys.argv[2])
with zipfile.ZipFile(z) as f:
    for n in f.namelist():
        t = os.path.realpath(os.path.join(dst, n))
        assert t == dst or t.startswith(dst + os.sep), "caminho suspeito: " + n
    f.extractall(dst); print(z, len(f.namelist()), "arquivos")
