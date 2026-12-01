"""
A virtual PlayStation VRAM (1024x512 16-bit words). TIM images are pasted at their VRAM
positions, then textures are cut out the way the GPU reads them: a 256x256 texture page
(tpage) at 4/8/15 bits per pixel, coloured through a palette (CLUT) also stored in VRAM.
"""
import numpy as np

from ff9img import expand_indices, psx_color_to_rgba, read_tim

WIDTH, HEIGHT = 1024, 512


def tpage_info(tpage):
    """tpage word -> (x in words, y in lines, depth mode 0=4bpp 1=8bpp 2=15bpp, blend mode)."""
    return (tpage & 15) * 64, ((tpage >> 4) & 1) * 256, (tpage >> 7) & 3, (tpage >> 5) & 3


def clut_info(clut):
    """CLUT word -> (x in words, y in lines)."""
    return (clut & 63) * 16, (clut >> 6) & 0x1FF


class VRAM:
    def __init__(self):
        self.words = np.zeros((HEIGHT, WIDTH), np.uint16)
        self.filled = np.zeros((HEIGHT, WIDTH), bool)

    def paste(self, x, y, data):
        h, w = data.shape
        w2, h2 = min(w, WIDTH - x), min(h, HEIGHT - y)
        if w2 <= 0 or h2 <= 0:
            return
        self.words[y:y + h2, x:x + w2] = data[:h2, :w2]
        self.filled[y:y + h2, x:x + w2] = True

    def load_tim(self, img, addr):
        tim = read_tim(img, addr)
        if tim["clut"] is not None:
            cx, cy, _w, _h = tim["clut_rect"]
            self.paste(cx, cy, tim["clut"])
        if tim["format"] != 3:
            x, y, _w, _h = tim["rect"]
            self.paste(x, y, tim["data"])
        return tim

    def page(self, tpage, clut):
        """RGBA image (256x256) of a texture page read through a CLUT. None if the page
        isn't in VRAM."""
        px, py, mode, _abr = tpage_info(tpage)
        if mode == 3:
            return None
        wwords = {0: 64, 1: 128, 2: 256}[mode]
        words = np.zeros((256, wwords), np.uint16)
        sub = self.words[py:py + 256, px:px + wwords]
        words[:sub.shape[0], :sub.shape[1]] = sub
        if not self.filled[py:py + 256, px:px + wwords].any():
            return None
        if mode == 2:
            return psx_color_to_rgba(words)
        cx, cy = clut_info(clut)
        n = 16 if mode == 0 else 256
        pal = np.zeros(n, np.uint16)
        row = self.words[cy, cx:cx + n]
        pal[:len(row)] = row
        return psx_color_to_rgba(pal)[expand_indices(words, mode)]
