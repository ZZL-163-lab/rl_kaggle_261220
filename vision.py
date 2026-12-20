"""视觉层：画面签名(Scene) + 黑边检测(content_box) + 裁剪(GameAreaCropper) + 按钮检测。"""
import io
from collections import Counter

import numpy as np
from PIL import Image

from .config import (INK_SHARE, MIN_INK, MENU_MATCH_THRESH, PERCEPTION_GRID,
                     QWEN_CROP_MIN_CUT, QWEN_CROP_MIN_SIDE, QWEN_CROP_MARGIN,
                     QWEN_CROP_TOL, QWEN_IMG_SIDE, QWEN_UPSCALE_TO)


class Scene:
    """把截图压成感知网格，用于画面变化检测和菜单匹配。"""

    def __init__(self, jpeg_bytes):
        im = Image.open(io.BytesIO(jpeg_bytes))
        rgb = im.convert("RGB").resize(PERCEPTION_GRID, Image.NEAREST)
        arr = (np.asarray(rgb, dtype=np.uint8) >> 5).reshape(-1, 3)
        self.buckets = [(int(r), int(g), int(b)) for r, g, b in arr.tolist()]
        self._counts = Counter(self.buckets)
        self.small_gray = np.asarray(im.convert("L").resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0

    def frame_diff(self, other):
        """和另一帧的差异（0~1）。"""
        if other is None:
            return 1.0
        return float((np.abs(self.small_gray - other.small_gray) > 0.06).mean())

    def ink(self):
        """画面里"罕见颜色"的像素下标（菜单文字/按钮的粗粒度特征）。"""
        limit = INK_SHARE * len(self.buckets)
        return [i for i, b in enumerate(self.buckets) if self._counts[b] < limit]

    def ink_match(self, menu):
        """和某个菜单画面的匹配度（0~1）。"""
        ink = menu.ink()
        if len(ink) < MIN_INK * len(menu.buckets):
            return 0.0
        return sum(self.buckets[i] == menu.buckets[i] for i in ink) / float(len(ink))


def find_screen_buttons(jpeg_bytes, limit=8):
    """用边缘检测找画面里按钮的中心（0-999 网格坐标）。"""
    im = Image.open(io.BytesIO(jpeg_bytes))
    gray = np.asarray(im.convert("L").resize((200, 125), Image.BILINEAR), dtype=np.float32)
    edges = (np.abs(np.diff(gray, axis=0))[:, :-1] + np.abs(np.diff(gray, axis=1))[:-1, :]) > 40.0
    rows, cols = edges.shape
    x0, x1 = int(cols * 0.08), int(cols * 0.92)
    counts = edges[:, x0:x1].sum(axis=1)
    items = []
    start = None
    for r in range(rows + 1):
        hot = r < rows and int(counts[r]) >= 3
        if hot and start is None:
            start = r
        elif not hot and start is not None:
            if 2 <= r - start <= 22:
                xs = np.unique(np.nonzero(edges[start:r, x0:x1])[1] + x0)
                groups = [[int(xs[0])]]
                for x in xs[1:]:
                    xi = int(x)
                    if xi - groups[-1][-1] > 12:
                        groups.append([xi])
                    else:
                        groups[-1].append(xi)
                for grp in groups:
                    if len(grp) >= 3:
                        cx = int(round((grp[0] + grp[-1]) / 2.0 * 999.0 / (cols - 1)))
                        cy = int(round((start + r) / 2.0 * 999.0 / (rows - 1)))
                        items.append(((grp[-1] - grp[0]) / float(cols) > 0.40, cy, cx, cy))
            start = None
    items.sort()
    return [(x, y) for _, _, x, y in items[:limit]]


def content_box(frame, tol=QWEN_CROP_TOL):
    """检测画面四周的黑边，返回游戏内容边界框；全出血返回 None，空白返回 (-1..)。"""
    fw, fh = frame.size
    k = 4 if min(fw, fh) >= 400 else 1
    arr = np.asarray(frame.reduce(k) if k > 1 else frame, dtype=np.int16)
    h, w, _ = arr.shape
    ring = np.concatenate([arr[:2].reshape(-1, 3), arr[-2:].reshape(-1, 3),
                           arr[:, :2].reshape(-1, 3), arr[:, -2:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    if float((np.abs(ring - bg).max(1) > tol).mean()) > 0.03:
        return None
    mask = np.abs(arr - bg).max(2) > tol
    rows = np.flatnonzero(mask.sum(1) >= 2)
    cols = np.flatnonzero(mask.sum(0) >= 2)
    if rows.size == 0 or cols.size == 0:
        return (-1.0, -1.0, -1.0, -1.0)
    sx, sy = fw / float(w), fh / float(h)
    return (float(cols[0]) * sx, float(rows[0]) * sy, float(cols[-1] + 1) * sx, float(rows[-1] + 1) * sy)


class GameAreaCropper:
    """跟踪游戏画布边界，render_view() 裁掉黑边只留游戏画面。"""

    def __init__(self, *, enabled=True, tol=QWEN_CROP_TOL, min_cut=QWEN_CROP_MIN_CUT,
                 min_side=QWEN_CROP_MIN_SIDE, margin=QWEN_CROP_MARGIN,
                 upscale_to=QWEN_UPSCALE_TO, img_side=QWEN_IMG_SIDE):
        self.enabled = enabled
        self.tol = int(tol)
        self.min_cut = float(min_cut)
        self.min_side = float(min_side)
        self.margin = float(margin)
        self.upscale_to = int(upscale_to)
        self.img_side = int(img_side)
        self.reset()

    def reset(self):
        self.union = None
        self.full = False
        self.box = None
        self.fbox = None

    def update(self, frame, width, height, *, full_size=None):
        if not self.enabled or self.full:
            self.box = self.fbox = None
            return None, None
        b = content_box(frame, tol=self.tol)
        if b is None:
            self.full = True
            self.box = self.fbox = None
            return None, None
        if b[0] < 0.0:
            return self.box, self.fbox
        fw, fh = full_size if full_size is not None else frame.size
        u = self.union
        self.union = b if u is None else (min(u[0], b[0]), min(u[1], b[1]), max(u[2], b[2]), max(u[3], b[3]))
        x0, y0, x1, y1 = self.union
        x0 = max(0.0, x0 - self.margin * fw)
        y0 = max(0.0, y0 - self.margin * fh)
        x1 = min(float(fw), x1 + self.margin * fw)
        y1 = min(float(fh), y1 + self.margin * fh)
        if ((x1 - x0) < self.min_side * fw or (y1 - y0) < self.min_side * fh
                or (x1 - x0) * (y1 - y0) > (1.0 - self.min_cut) * fw * fh):
            self.box = self.fbox = None
            return None, None
        self.fbox = (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))
        sx, sy = width / float(max(1, fw)), height / float(max(1, fh))
        self.box = (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))
        return self.box, self.fbox

    def render_view(self, frame):
        im = frame.crop(self.fbox) if self.fbox else frame
        if im is frame:
            im = frame.copy()
        im.thumbnail((self.img_side, self.img_side))
        return im
