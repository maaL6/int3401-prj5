"""
Từ nét vẽ tay trên canvas -> ảnh 28x28 giống định dạng EMNIST, và dự đoán top-k.

Không phụ thuộc tkinter nên kiểm tra được bằng script (xem check_preprocess.py).

EMNIST (đã đo trên dữ liệu thật): chữ được co theo hộp bao sao cho cạnh lớn nhất
khoảng 24/28 pixel, căn giữa theo hộp bao (không phải theo trọng tâm như MNIST), nét
khá dày (~15% chiều cao chữ). Hàm preprocess làm đúng như vậy.
"""
import numpy as np
import torch
import torch.nn.functional as F

CANVAS_PX = 280      # canvas 280x280
BRUSH_R = 14         # bán kính cọ; đường kính ~ 15% chiều cao chữ khi vẽ to ~190px
GLYPH_PX = 24        # cạnh lớn nhất của chữ trong ảnh 28x28 (EMNIST: trung bình 23.8)


def make_brush(radius=BRUSH_R):
    r = np.arange(-radius, radius + 1)
    dist = np.sqrt(r[:, None] ** 2 + r[None, :] ** 2)
    return np.clip((radius - dist) / 2.0 + 0.5, 0.0, 1.0).astype(np.float32)


def stamp(pixels, brush, x, y):
    """Đóng dấu cọ tại (x, y) lên mảng pixels (H x W, 0..1)."""
    h, w = pixels.shape
    r = brush.shape[0] // 2
    x0, y0 = int(x) - r, int(y) - r
    sx0, sy0 = max(0, -x0), max(0, -y0)
    ex0, ey0 = max(0, x0), max(0, y0)
    ex1, ey1 = min(w, x0 + 2 * r + 1), min(h, y0 + 2 * r + 1)
    if ex1 <= ex0 or ey1 <= ey0:
        return
    k = brush[sy0:sy0 + (ey1 - ey0), sx0:sx0 + (ex1 - ex0)]
    region = pixels[ey0:ey1, ex0:ex1]
    np.maximum(region, k, out=region)


def draw_segment(pixels, brush, x0, y0, x1, y1):
    """Vẽ một đoạn thẳng bằng cách đóng dấu cọ dọc theo nó."""
    steps = int(max(abs(x1 - x0), abs(y1 - y0)) / 2) + 1
    for i in range(steps + 1):
        t = i / steps
        stamp(pixels, brush, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)


def preprocess(canvas):
    """
    canvas: mảng float (H x W), 0 = nền, 1 = nét vẽ.
    Trả về mảng (28, 28) trong [0, 1], hoặc None nếu canvas trống.
    """
    ys, xs = np.where(canvas > 0.1)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    side = max(h, w)

    # cắt hình vuông quanh tâm hộp bao (giữ tỉ lệ chữ), rồi co về GLYPH_PX
    cy, cx = (y0 + y1) / 2.0, (x0 + x1) / 2.0
    top, left = int(round(cy - side / 2.0)), int(round(cx - side / 2.0))
    padded = np.pad(canvas, side)
    window = padded[top + side:top + 2 * side, left + side:left + 2 * side]
    t = torch.tensor(window, dtype=torch.float32)[None, None]
    mode = "area" if side >= GLYPH_PX else "bilinear"
    kwargs = {} if mode == "area" else {"align_corners": False}
    glyph = F.interpolate(t, size=(GLYPH_PX, GLYPH_PX), mode=mode, **kwargs)[0, 0]

    # đặt vào giữa ảnh 28x28
    out = torch.zeros(28, 28)
    off = (28 - GLYPH_PX) // 2
    out[off:off + GLYPH_PX, off:off + GLYPH_PX] = glyph
    return out.clamp(0, 1).numpy()


@torch.no_grad()
def topk(model, img28, chars, k=5):
    """Trả về [(ký tự, xác suất), ...] giảm dần theo xác suất."""
    x = torch.tensor(img28, dtype=torch.float32).reshape(1, 1, 28, 28)
    p = F.softmax(model(x), dim=1)[0]
    vals, idx = p.topk(min(k, len(chars)))
    return [(chars[i], float(v)) for v, i in zip(vals, idx)]
