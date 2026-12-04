# oled.py - driver mínimo SSD1306 128x64 (I2C) para MaixPy + fonte 3x5. Na pyBase da 01Studio: SCL=IO27, SDA=IO28, addr 0x3C.
from machine import I2C

_F = {
    '0': "###/#.#/#.#/#.#/###", '1': ".#./##./.#./.#./###", '2': "###/..#/###/#../###", '3': "###/..#/###/..#/###",
    '4': "#.#/#.#/###/..#/..#", '5': "###/#../###/..#/###", '6': "###/#../###/#.#/###", '7': "###/..#/.#./.#./.#.",
    '8': "###/#.#/###/#.#/###", '9': "###/#.#/###/..#/###", '.': ".../.../.../.../.#.", '%': "#.#/..#/.#./#../#.#",
    ':': ".../.#./.../.#./...", ' ': ".../.../.../.../...", 'F': "###/#../##./#../#..", 'P': "###/#.#/###/#../#..",
    'S': "###/#../###/..#/###", 'O': "###/#.#/#.#/#.#/###", 'B': "##./#.#/##./#.#/##.", 'A': ".#./#.#/###/#.#/#.#",
    'G': "###/#../#.#/#.#/###", 'U': "#.#/#.#/#.#/#.#/###", 'C': "###/#../#../#../###", 'E': "###/#../##./#../###",
    'K': "#.#/#.#/##./#.#/#.#", 'T': "###/.#./.#./.#./.#.", 'L': "#../#../#../#../###", 'D': "##./#.#/#.#/#.#/##.",
    'N': "###/#.#/#.#/#.#/#.#", 'I': "###/.#./.#./.#./###", 'R': "##./#.#/##./#.#/#.#", 'V': "#.#/#.#/#.#/#.#/.#.",
}


class OLED:
    def __init__(self, scl=27, sda=28, addr=0x3C, freq=400000):
        self.i2c = I2C(I2C.I2C0, freq=freq, scl=scl, sda=sda)
        self.addr = addr
        self.buf = bytearray(1024)
        for c in (0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0x20, 0x00,
                  0xA1, 0xC8, 0xDA, 0x12, 0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF):
            self.cmd(c)

    def cmd(self, c):
        self.i2c.writeto(self.addr, bytes([0x00, c]))

    def clear(self, v=0):
        b = self.buf
        for i in range(1024):
            b[i] = v

    def pixel(self, x, y, on=1):
        if 0 <= x < 128 and 0 <= y < 64:
            i = (y >> 3) * 128 + x
            if on:
                self.buf[i] |= 1 << (y & 7)
            else:
                self.buf[i] &= ~(1 << (y & 7))

    def rect(self, x, y, w, h, fill=1, on=1):
        for yy in range(y, y + h):
            for xx in range(x, x + w):
                if fill or yy in (y, y + h - 1) or xx in (x, x + w - 1):
                    self.pixel(xx, yy, on)

    def text(self, x, y, s, scale=1):
        for ch in s:
            g = _F.get(ch, _F[' ']).split('/')
            for r in range(5):
                for c in range(3):
                    if g[r][c] == '#':
                        self.rect(x + c * scale, y + r * scale, scale, scale)
            x += 4 * scale

    def show(self, first_page=0, last_page=7):
        for c in (0x21, 0, 127, 0x22, first_page, last_page):
            self.cmd(c)
        for p in range(first_page, last_page + 1):
            for k in range(0, 128, 32):
                i = p * 128 + k
                self.i2c.writeto(self.addr, b'\x40' + bytes(self.buf[i:i + 32]))

    def grid(self, cls, ow, oh, x0=2):
        """Mapa de classes: células 4x4 px (obstáculo=cheio, água=xadrez, céu=vazio), preenchendo o buffer por nibbles (rápido)."""
        b = self.buf
        P = ((15, 15, 15, 15), (5, 10, 5, 10))
        for j in range(oh):
            sh = 4 * (j & 1)
            row = (j >> 1) * 128 + x0
            for i in range(ow):
                c = cls[j * ow + i]
                if c < 2:
                    p = P[c]
                    k = row + i * 4
                    b[k] |= p[0] << sh
                    b[k + 1] |= p[1] << sh
                    b[k + 2] |= p[2] << sh
                    b[k + 3] |= p[3] << sh
        self.rect(x0 + ow * 4, 0, 1, oh * 4 + 2)
        self.rect(0, oh * 4 + 1, x0 + ow * 4 + 1, 1)

    def legend(self, y=46):
        self.rect(2, y, 6, 6)
        self.text(10, y + 1, 'OBST')
        for yy in range(6):
            for xx in range(6):
                if (xx + yy) % 2 == 0:
                    self.pixel(44 + xx, y + yy)
        self.text(52, y + 1, 'AGUA')
        self.rect(88, y, 6, 6, fill=0)
        self.text(96, y + 1, 'CEU')

