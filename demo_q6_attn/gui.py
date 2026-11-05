"""
Demo tkinter: ve chu so -> xem Q5 tich chap thanh feature map -> xem Q6 attention nhin vung nao.

    python demo_q6_attn/gui.py

Can co weights:  python demo_q6_attn/attn_vit.py --train
"""
import os
import sys
import tkinter as tk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import torch
import torch.nn.functional as F

import backend
import attn_vit as A

backend.use_graphics = False

CANVAS_PX = 280
BRUSH_R = 11
FM_SCALE = 10
PATCH_SCALE = 20


# --------------------------------------------------------------------------- #
# But ve va chuan hoa anh ve tay ve dung chuan MNIST
# --------------------------------------------------------------------------- #
def make_brush(radius):
    r = np.arange(-radius, radius + 1)
    dist = np.sqrt(r[:, None] ** 2 + r[None, :] ** 2)
    return np.clip((radius - dist) / 2.0 + 0.5, 0.0, 1.0).astype(np.float32)


def stamp(pixels, brush, x, y):
    r = BRUSH_R
    x0, y0 = int(x) - r, int(y) - r
    sx0, sy0 = max(0, -x0), max(0, -y0)
    ex0, ey0 = max(0, x0), max(0, y0)
    ex1, ey1 = min(CANVAS_PX, x0 + 2 * r + 1), min(CANVAS_PX, y0 + 2 * r + 1)
    if ex1 <= ex0 or ey1 <= ey0:
        return
    k = brush[sy0:sy0 + (ey1 - ey0), sx0:sx0 + (ex1 - ex0)]
    region = pixels[ey0:ey1, ex0:ex1]
    np.maximum(region, k, out=region)


def preprocess(canvas):
    """Can trong tam khoi luong roi thu ve 28x28, chuem chiem 20/28 nhu MNIST."""
    ys, xs = np.where(canvas > 0.1)
    if len(ys) == 0:
        return None
    side = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
    win = int(round(28.0 / 20.0 * side))
    total = canvas.sum()
    cy = (canvas.sum(axis=1) * (np.arange(canvas.shape[0]) + 0.5)).sum() / total
    cx = (canvas.sum(axis=0) * (np.arange(canvas.shape[1]) + 0.5)).sum() / total
    padded = np.pad(canvas, win)
    y0 = int(round(cy - win / 2)) + win
    x0 = int(round(cx - win / 2)) + win
    window = torch.tensor(padded[y0:y0 + win, x0:x0 + win], dtype=torch.float32)
    out = F.interpolate(window[None, None], size=(28, 28), mode="area")[0, 0].numpy()
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Ve khong dung PIL: sinh tk.PhotoImage tu mang so
# --------------------------------------------------------------------------- #
STOPS = [(0.13, 0.06, 0.30), (0.62, 0.16, 0.48), (0.95, 0.45, 0.30), (0.99, 0.90, 0.45)]


def _ramp(t):
    t = np.clip(t, 0.0, 1.0) * (len(STOPS) - 1)
    i = np.minimum(t.astype(int), len(STOPS) - 2)
    f = (t - i)[..., None]
    a = np.array(STOPS)[i]
    b = np.array(STOPS)[i + 1]
    return (a + (b - a) * f) * 255.0


def heatmap_rgb(a):
    a = np.asarray(a, dtype=float)
    return _ramp(a / max(float(np.abs(a).max()), 1e-8)).astype(np.uint8)


def gray_rgb(a, scale=1.0):
    g = np.clip(np.asarray(a, dtype=float) * scale, 0, 1) * 255
    g = (255 - g).astype(np.uint8)  # nen sang, net toi giong anh MNIST dao nguoc
    return np.stack([g, g, g], axis=-1)


def signed_rgb(a):
    """Do = duong, luc = am, trang = 0."""
    a = np.asarray(a, dtype=float)
    t = a / max(float(np.abs(a).max()), 1e-8)
    r = 0.15 + 0.85 * np.clip(t, 0, 1)
    g = 0.15 + 0.5 * (1 - np.abs(t))
    b = 0.35 + 0.6 * np.clip(-t, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def to_photo(rgb, scale):
    rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1).astype(np.uint8)
    h, w, _ = rgb.shape
    return tk.PhotoImage(data=b"P6 %d %d 255\n" % (w, h) + rgb.tobytes())


# --------------------------------------------------------------------------- #
# Giao dien
# --------------------------------------------------------------------------- #
class App:
    def __init__(self, root, model, kernel):
        self.model, self.kernel = model, kernel
        self.root = root
        root.title("Model nhin vung nao cua chu so?")
        root.resizable(False, False)

        self.pixels = np.zeros((CANVAS_PX, CANVAS_PX), dtype=np.float32)
        self.brush = make_brush(BRUSH_R)
        self.last = None
        self.sel = None
        self.fm = None
        self.weights = None

        top = tk.Frame(root, padx=12, pady=10)
        top.pack()

        left = tk.Frame(top)
        left.pack(side="left", anchor="n")
        tk.Label(left, text="Ve mot chu so (0-9)", font=("Helvetica", 12)).pack(anchor="w")
        self.canvas = tk.Canvas(left, width=CANVAS_PX, height=CANVAS_PX, bg="white",
                                highlightthickness=1, highlightbackground="#555", cursor="crosshair")
        self.canvas.pack()
        tk.Button(left, text="Xoa", command=self.clear, width=10).pack(pady=6)
        tk.Label(left, justify="left", fg="#666", font=("Helvetica", 10),
                 text="Bam vao mot o tren feature map\nxem vung do dang nhin vao dau.").pack(anchor="w")
        self.canvas.bind("<Button-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        self.img_panel = self.panel(top, "Anh 28x28\nda chuan hoa", 8)
        self.fm_panel = self.panel(top, "Feature map Q5 26x26\n(Bam vao mot o)", FM_SCALE)
        self.recv_panel = self.panel(top, "Vung nao\nduoc nhin nhieu nhat", PATCH_SCALE)
        self.look_panel = self.panel(top, "O duoc chon dang\nnhin vao vung nao", PATCH_SCALE)
        self.fm_panel["label"].bind("<Button-1>", self.on_pick)

        bottom = tk.Frame(root, padx=12)
        bottom.pack(fill="x", pady=(0, 10))
        self.result = tk.Label(bottom, text="-", font=("Helvetica", 18, "bold"), anchor="w")
        self.result.pack(fill="x")

        self.show(None)

    def panel(self, parent, caption, scale):
        col = tk.Frame(parent, padx=6)
        col.pack(side="left", anchor="n")
        tk.Label(col, text=caption, font=("Helvetica", 10), fg="#555").pack(anchor="w")
        lbl = tk.Label(col, bg="#1a1030")
        lbl.pack()
        return {"label": lbl, "scale": scale}

    # --- ve ---
    def on_press(self, e):
        self.last = (e.x, e.y)
        self.segment(e.x, e.y, e.x, e.y)

    def on_drag(self, e):
        if self.last is not None:
            self.segment(self.last[0], self.last[1], e.x, e.y)
        self.last = (e.x, e.y)

    def on_release(self, _e):
        self.last = None
        self.predict()

    def segment(self, x0, y0, x1, y1):
        steps = int(max(abs(x1 - x0), abs(y1 - y0)) / 2) + 1
        for i in range(steps + 1):
            t = i / steps
            stamp(self.pixels, self.brush, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
        self.canvas.create_line(x0, y0, x1, y1, width=2 * BRUSH_R, fill="black",
                                capstyle="round", smooth=True)

    def clear(self):
        self.pixels[:] = 0
        self.canvas.delete("all")
        self.predict()

    def on_pick(self, e):
        if self.fm is None:
            return
        row = min(int(e.y / FM_SCALE / 2), A.SIDE - 1)
        col = min(int(e.x / FM_SCALE / 2), A.SIDE - 1)
        self.sel = (row, col)
        self.refresh_look()

    # --- du toan ---
    def predict(self):
        img = preprocess(self.pixels)
        if img is None:
            self.fm = None
            self.show(None)
            return
        fm = A.convolve_one(img, self.kernel)
        self.fm = fm
        probs, weights = A.predict(fm, self.model)
        self.weights = weights
        self.show(img, fm, probs)

    def show(self, img, fm=None, probs=None):
        blank = np.full((28, 28), 0.0, dtype=np.float32)
        self.put(self.img_panel, gray_rgb(img if img is not None else blank, 1.0))
        self.put(self.fm_panel, signed_rgb(fm if fm is not None else np.zeros((26, 26))))
        if probs is None:
            self.put(self.recv_panel, np.zeros((A.SIDE, A.SIDE)))
            self.put(self.look_panel, np.zeros((A.SIDE, A.SIDE)))
            self.result.config(text="-  (ve mot chu so de bat dau)")
            return
        self.put(self.recv_panel, A.attention_received(self.weights))
        order = np.argsort(probs)[::-1][:3]
        self.result.config(text="Du doan: %d  (%.1f%%)   |   %.0f%% %.0f%% %.0f%% cho cac lop %d %d %d"
                            % (int(np.argmax(probs)), probs.max() * 100,
                               *(probs[order] * 100), *order))
        self.refresh_look()

    def refresh_look(self):
        if self.fm is None or self.weights is None:
            return
        if self.sel is None:
            self.sel = self.brightest_patch()
        row, col = self.sel
        self.put(self.look_panel, self.weights[row * A.SIDE + col].reshape(A.SIDE, A.SIDE))
        self.mark_sel()

    def brightest_patch(self):
        s = self.fm.reshape(A.SIDE, 2, A.SIDE, 2).transpose(0, 2, 1, 3).reshape(A.SIDE, A.SIDE, 4)
        r, c = np.unravel_index(np.argmax(s.sum(axis=-1)), s.shape[:2])
        return (int(r), int(c))

    def mark_sel(self):
        """Ve vien trang quanh o dang chon de biet 'ai dang hoi'."""
        rgb = signed_rgb(self.fm)
        row, col = self.sel
        for y0, y1, x0, x1 in ((2 * row, 2 * row + 2, 2 * col - 1, 2 * col),
                               (2 * row, 2 * row + 2, 2 * col + 2, 2 * col + 3),
                               (2 * row - 1, 2 * row, 2 * col, 2 * col + 2),
                               (2 * row + 2, 2 * row + 3, 2 * col, 2 * col + 2)):
            rgb[max(y0, 0):min(y1, 26), max(x0, 0):min(x1, 26)] = 255
        self.put(self.fm_panel, rgb)

    def put(self, panel, arr):
        rgb = heatmap_rgb(arr) if arr.ndim == 2 else arr
        panel["photo"] = to_photo(rgb, panel["scale"])
        panel["label"].config(image=panel["photo"])


def main():
    if not os.path.exists(A.CKPT):
        raise SystemExit("Chưa có weights. Chạy trước:  python demo_q6_attn/attn_vit.py --train")
    model = A.load_model()
    saved = torch.load(A.CKPT, map_location="cpu")
    print("TinyViT | test acc %.2f%% | pool=%s | %d lop attention"
          % (saved["acc"] * 100, model.pool, model.n_layers))
    root = tk.Tk()
    App(root, model, saved["kernel"])
    root.mainloop()


if __name__ == "__main__":
    main()
