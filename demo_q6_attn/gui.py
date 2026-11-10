"""
Demo tkinter: ve chu so -> so sanh 3 cach dung attention cua Q6.

    python demo_q6_attn/gui.py

Can co weights:
    python demo_q6_attn/attn_vit.py --train-anh    # ViT an anh goc   -> tiny_vit_raw.pt
    python demo_q6_attn/attn_vit.py --train        # ViT tren feature map -> tiny_vit.pt
    python demo_q6_attn/hybrid_q5.py --train       # Q5 quyet, Q6 goi y   -> hybrid_q5.pt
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
IMG_SCALE = 7
TOKEN_SCALE = 15

BG = "#f4f0fb"
CARD = "#ffffff"
INK = "#241a44"
MUTED = "#6b6290"
ACCENT = "#7b5cff"
ACCENT_SOFT = "#c9baf3"
EDGE = "#e3dcf3"

MODES = ("raw", "vit", "hyb")
LABEL = {"raw": "Q6 ăn ảnh gốc", "vit": "Q6 tự quyết", "hyb": "Q5 quyết, Q6 gợi ý"}
HEADLINE = {
    "raw": "Ảnh vẽ tay → 196 ô 2×2 ngay trên ảnh → Attention của Q6 vừa nhìn vừa tự quyết định.\n"
           "Không dùng conv của Q5, nên bản đồ attention ánh xạ thẳng lên nét bạn vẽ.",
    "vit": "Ảnh vẽ tay → conv 3×3 của Q5 thành feature map 26×26 → 169 ô 2×2 → Attention của Q6\n"
           "tự quyết định, head của Q5 bị bỏ hẳn.",
    "hyb": "Ảnh vẽ tay → conv Q5 → 169 ô → Attention chỉ được chỉnh lại từng vùng bằng\n"
           "w = 1 + α·gate, rồi feature map đó rơi vào Linear của Q5. Q5 vẫn là người trả lời.",
}
MAP_TITLE = {
    "raw": "196 từ model nhìn thấy",
    "vit": "169 từ trên feature map",
    "hyb": "169 từ sau khi Q6 chỉnh",
}
MAP_SUB = {
    "raw": "giá trị trung bình mỗi khối 2×2 của ảnh · bấm vào một ô",
    "vit": "trung bình mỗi khối 2×2 của feature map · bấm vào một ô",
    "hyb": "feature map × (1 + α·gate) · cái thực sự vào head Q5",
}


def font(size, weight="normal"):
    return ("Segoe UI", size, weight)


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
    """0 = nen sang, duong = do, am = luc (net toi hon tren nen trung tinh)."""
    a = np.asarray(a, dtype=float)
    t = a / max(float(np.abs(a).max()), 1e-8)
    p, n = np.clip(t, 0, 1), np.clip(-t, 0, 1)
    r = 0.96 - 0.01 * p - 0.76 * n
    g = 0.95 - 0.60 * p - 0.30 * n
    b = 0.98 - 0.68 * p - 0.53 * n
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def to_photo(rgb, scale):
    rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1).astype(np.uint8)
    h, w, _ = rgb.shape
    return tk.PhotoImage(data=b"P6 %d %d 255\n" % (w, h) + rgb.tobytes())


def token_grid(arr):
    """Map 2 chieu -> luoi token: moi o = gia tri trung binh cua khoi 2x2, dung nhu model."""
    s = arr.shape[-1] // 2
    return arr.reshape(s, 2, s, 2).transpose(0, 2, 1, 3).mean(axis=(-2, -1))


# --------------------------------------------------------------------------- #
# Ba cach dung attention, cung mot luoi net ve
# --------------------------------------------------------------------------- #
def load_models():
    """Du model + do chinh xac, bo qua model chua train."""
    import hybrid_q5 as H
    out, accs = {}, {}
    if os.path.exists(A.RAW_CKPT):
        out["raw"] = A.load_model(A.RAW_CKPT)
        accs["raw"] = float(torch.load(A.RAW_CKPT, map_location="cpu")["acc"])
    if os.path.exists(A.CKPT):
        out["vit"] = A.load_model()
        accs["vit"] = float(torch.load(A.CKPT, map_location="cpu")["acc"])
    if os.path.exists(H.CKPT):
        out["hyb"] = H.load_model()[0]
        accs["hyb"] = float(torch.load(H.CKPT, map_location="cpu")["acc"])
    return out, accs


def model_input(model, img, fm):
    """Model an anh goc thi đưa 28x28, model an feature map thi đưa 26x26."""
    x = img if model.side == A.IMG_SIDE else fm
    return torch.tensor(np.asarray(x, dtype=np.float32)[None])


def probs_of(model, x):
    with torch.no_grad():
        return F.softmax(model(x), dim=1)[0].numpy()


def attention_of(model, x):
    """Hàng attention của model trên cùng một phép tính nó dùng lúc dự đoán."""
    with torch.no_grad():
        if hasattr(model, "attns"):
            return A.attention_weights(model, x)[0].numpy()
        return A.attention_from_layer(model.attn, model.tokens(x))[0].numpy()


def gated_map(model, fm):
    """Feature map sau khi Q6 chỉnh: nhân w = 1 + alpha*gate (chi dung cho ban hybrid)."""
    with torch.no_grad():
        g = model.gate_map(torch.tensor(fm[None]))[0].numpy()
    w = 1.0 + float(model.alpha.detach()) * g
    return fm * np.repeat(np.repeat(w, 2, axis=0), 2, axis=1)


# --------------------------------------------------------------------------- #
# Giao dien
# --------------------------------------------------------------------------- #
class App:
    def __init__(self, root, models, accs, kernel):
        self.models, self.accs, self.kernel = models, accs, kernel
        self.root = root
        root.title("Q6 · Model đang nhìn vào vùng nào của chữ số?")
        root.resizable(False, False)
        root.configure(bg=BG)

        self.pixels = np.zeros((CANVAS_PX, CANVAS_PX), dtype=np.float32)
        self.brush = make_brush(BRUSH_R)
        self.last = None
        self.sel = None
        self.img = None
        self.fm = None
        self.map_arr = None
        self.weights = None
        self.mode = tk.StringVar(value=next(k for k in MODES if k in models))

        head = tk.Frame(root, bg=BG)
        head.pack(fill="x", padx=20, pady=(14, 2))
        tk.Label(head, text="Q6 · Model đang nhìn vào vùng nào của chữ số?",
                 font=font(19, "bold"), bg=BG, fg=INK).pack(anchor="w")
        self.subtitle = tk.Label(head, bg=BG, fg=MUTED, font=font(11), anchor="w",
                                 justify="left")
        self.subtitle.pack(anchor="w", pady=(3, 0))

        tabs = tk.Frame(head, bg=BG)
        tabs.pack(anchor="w", pady=(9, 0))
        self.pills = {}
        for key in MODES:
            if key not in models:
                continue
            b = tk.Button(tabs, text="%s  ·  %.2f%%" % (LABEL[key], accs[key] * 100),
                          font=font(11, "bold"), relief="flat", bd=0, cursor="hand2",
                          command=lambda k=key: self.set_mode(k))
            b.pack(side="left", padx=(0, 8), ipadx=10, ipady=4)
            self.pills[key] = b
        self.draw_tabs()

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=(12, 6))

        pen = tk.Frame(body, bg=BG)
        pen.pack(side="left", anchor="n")
        tk.Label(pen, text="Vẽ một chữ số (0–9)", font=font(12, "bold"), bg=BG,
                 fg=INK).pack(anchor="w", pady=(0, 6))
        self.canvas = tk.Canvas(pen, width=CANVAS_PX, height=CANVAS_PX, bg="white",
                                highlightthickness=2, highlightbackground=ACCENT,
                                cursor="crosshair")
        self.canvas.pack()
        ctl = tk.Frame(pen, bg=BG)
        ctl.pack(fill="x", pady=(9, 0))
        tk.Button(ctl, text="Xoá", command=self.clear, width=7, font=font(11, "bold"),
                  bg=ACCENT, fg="white", activebackground=INK, activeforeground="white",
                  relief="flat", bd=0, cursor="hand2").pack(side="left")
        tk.Label(ctl, bg=BG, fg=MUTED, font=font(10), justify="left", anchor="w",
                 text="bấm vào một ô trên bản đồ\nđể xem ô đó đang nhìn đi đâu"
                 ).pack(side="left", padx=(12, 0))
        self.canvas.bind("<Button-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        self.img_panel = self.panel(body, "Ảnh 28×28", "đã căn chuẩn MNIST", IMG_SCALE,
                                    wrap=28 * IMG_SCALE)
        self.map_panel = self.panel(body, MAP_TITLE["raw"], MAP_SUB["raw"], TOKEN_SCALE,
                                    wrap=14 * TOKEN_SCALE)
        self.recv_panel = self.panel(body, "Vùng được nhìn nhiều nhất",
                                     "trung bình cột của ma trận attention", TOKEN_SCALE,
                                     wrap=14 * TOKEN_SCALE)
        self.look_panel = self.panel(body, "Ô đang chọn nhìn vào đâu",
                                     "hàng của ma trận attention", TOKEN_SCALE,
                                     wrap=14 * TOKEN_SCALE)
        self.map_panel["label"].bind("<Button-1>", self.on_pick)

        card = tk.Frame(root, bg=CARD, highlightthickness=1, highlightbackground=EDGE)
        card.pack(fill="x", padx=20, pady=(8, 16))

        left = tk.Frame(card, bg=CARD)
        left.pack(side="left", padx=(18, 6), pady=14)
        tk.Label(left, text="DỰ ĐOÁN", font=font(10, "bold"), bg=CARD, fg=MUTED).pack(anchor="w")
        self.result = tk.Label(left, text="—", font=font(30, "bold"), bg=CARD, fg=INK)
        self.result.pack(anchor="w")
        self.sub = tk.Label(left, text="vẽ một chữ số để bắt đầu", font=font(10),
                            bg=CARD, fg=MUTED)
        self.sub.pack(anchor="w")

        mid = tk.Frame(card, bg=CARD)
        mid.pack(side="left", padx=(26, 0), pady=12)
        tk.Label(mid, text="5 LỚP CÓ ĐIỂM CAO NHẤT", font=font(10, "bold"), bg=CARD,
                 fg=MUTED).pack(anchor="w")
        self.bars = tk.Canvas(mid, width=392, height=112, bg=CARD, highlightthickness=0)
        self.bars.pack(anchor="w")

        cmp_ = tk.Frame(card, bg=CARD)
        cmp_.pack(side="left", padx=(26, 0), pady=12)
        tk.Label(cmp_, text="CẢ 3 MODEL TRÊN CÙNG NÉT VẼ", font=font(10, "bold"), bg=CARD,
                 fg=MUTED, justify="left").pack(anchor="w")
        self.compare = tk.Label(cmp_, justify="left", anchor="w", bg=CARD, fg=INK,
                                font=font(11))
        self.compare.pack(anchor="w", pady=(7, 0))

        right = tk.Frame(card, bg=CARD)
        right.pack(side="left", padx=(26, 18), pady=12)
        tk.Label(right, text="THANG MÀU", font=font(10, "bold"), bg=CARD, fg=MUTED).pack(anchor="w")
        self.legend_a = to_photo(_ramp(np.linspace(0, 1, 120)[None].repeat(9, 0)), 1)
        tk.Label(right, image=self.legend_a, bg=CARD).pack(anchor="w", pady=(6, 1))
        tk.Label(right, text="mức chú ý:   ít → nhiều", font=font(10), bg=CARD,
                 fg=MUTED).pack(anchor="w")
        self.legend_f = to_photo(signed_rgb(np.linspace(-1, 1, 120)[None].repeat(9, 0)), 1)
        tk.Label(right, image=self.legend_f, bg=CARD).pack(anchor="w", pady=(9, 1))
        tk.Label(right, text="ảnh / feature map:   âm ← 0 → dương", font=font(10), bg=CARD,
                 fg=MUTED).pack(anchor="w")

        self.set_mode(self.mode.get())

    def panel(self, parent, title, sub, scale, wrap=None):
        col = tk.Frame(parent, bg=BG, padx=7)
        col.pack(side="left", anchor="n")
        ttl = tk.Label(col, text=title, font=font(12, "bold"), bg=BG, fg=INK)
        ttl.pack(anchor="w")
        cap = tk.Label(col, text=sub, font=font(10), bg=BG, fg=MUTED, anchor="w",
                       justify="left", wraplength=wrap or 200)
        cap.pack(anchor="w")
        lbl = tk.Label(col, bg="#1a1030")
        lbl.pack(pady=(6, 0))
        return {"label": lbl, "scale": scale, "caption": cap, "title": ttl}

    def draw_tabs(self):
        for key, b in self.pills.items():
            on = key == self.mode.get()
            b.config(bg=ACCENT if on else ACCENT_SOFT, fg="white" if on else INK)

    @property
    def side(self):
        return self.models[self.mode.get()].side

    def set_mode(self, key):
        self.mode.set(key)
        self.sel = None
        self.draw_tabs()
        self.subtitle.config(text=HEADLINE[key])
        self.map_panel["caption"].config(text=MAP_SUB[key])
        self.map_panel["title"].config(text=MAP_TITLE[key])
        wide = self.side * TOKEN_SCALE
        for p in (self.map_panel, self.recv_panel, self.look_panel):
            p["caption"].config(wraplength=wide)
        self.recv_panel["caption"].config(
            text="trung bình cột của ma trận attention · lưới %d×%d" % (self.side, self.side))
        self.predict()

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
        if self.map_arr is None:
            return
        row = min(int(e.y / self.map_panel["scale"]), self.side - 1)
        col = min(int(e.x / self.map_panel["scale"]), self.side - 1)
        self.sel = (row, col)
        self.refresh_look()

    def map_rgb(self):
        """Ban do o ma nguoi dung bam vao: gia tri cua tung 'tu'."""
        if self.map_arr is None:
            return np.zeros((self.side, self.side, 3), np.uint8)
        if self.mode.get() == "raw":
            return gray_rgb(self.map_arr, 1.0)
        return signed_rgb(self.map_arr)

    # --- du doan ---
    def predict(self):
        img = preprocess(self.pixels)
        if img is None:
            self.img = self.fm = self.map_arr = self.weights = None
            self.show()
            return
        self.img = img
        self.fm = A.convolve_one(img, self.kernel)
        mode = self.mode.get()
        base = (img if mode == "raw" else
                gated_map(self.models["hyb"], self.fm) if mode == "hyb" else self.fm)
        self.map_arr = token_grid(base)
        self.show()

    def show(self):
        blank = np.full((28, 28), 0.0, dtype=np.float32)
        self.put(self.img_panel, gray_rgb(self.img if self.img is not None else blank, 1.0))
        self.put(self.map_panel, self.map_rgb())
        if self.img is None:
            self.put(self.recv_panel, np.zeros((self.side, self.side)))
            self.put(self.look_panel, np.zeros((self.side, self.side)))
            self.result.config(text="—", fg=MUTED)
            self.sub.config(text="vẽ một chữ số để bắt đầu")
            self.draw_bars([])
            self.compare.config(text="—")
            return

        x_img = torch.tensor(self.img[None])
        x_fm = torch.tensor(self.fm[None])
        all_probs = {}
        for key in MODES:
            if key not in self.models:
                continue
            m = self.models[key]
            all_probs[key] = probs_of(m, x_img if m.side == A.IMG_SIDE else x_fm)
        probs = all_probs[self.mode.get()]
        m = self.models[self.mode.get()]
        self.weights = attention_of(m, x_img if m.side == A.IMG_SIDE else x_fm)

        self.put(self.recv_panel, A.attention_received(self.weights, self.side))
        order = np.argsort(probs)[::-1][:5]
        top = int(order[0])
        self.result.config(text="%d  ·  %.1f%%" % (top, probs[top] * 100), fg=ACCENT)
        self.sub.config(text="%s · head %s" % (LABEL[self.mode.get()],
                                                "Q5" if self.mode.get() == "hyb" else "Q6"))
        self.draw_bars([(int(d), float(probs[d])) for d in order])
        self.draw_compare(all_probs)
        self.refresh_look()

    def draw_compare(self, all_probs):
        lines = []
        for key in MODES:
            if key not in all_probs:
                continue
            p = all_probs[key]
            d = int(p.argmax())
            mark = "▶ " if key == self.mode.get() else "   "
            lines.append("%s%-20s %d  %.1f%%" % (mark, LABEL[key], d, p[d] * 100))
        self.compare.config(text="\n".join(lines))

    def draw_bars(self, pairs):
        c = self.bars
        c.delete("all")
        if not pairs:
            return
        x0, wmax = 24, 300
        pmax = max(pairs[0][1], 1e-6)
        for i, (d, p) in enumerate(pairs):
            y = 12 + i * 21
            c.create_text(9, y, text=str(d), font=font(11, "bold"), fill=INK)
            c.create_rectangle(x0, y - 7, x0 + wmax, y + 7, fill="#efeaf9", outline="")
            c.create_rectangle(x0, y - 7, x0 + max(3.0, wmax * p / pmax), y + 7,
                               fill=ACCENT if i == 0 else ACCENT_SOFT, outline="")
            c.create_text(x0 + wmax + 32, y, text="%.1f%%" % (p * 100), font=font(10),
                          fill=MUTED)

    def refresh_look(self):
        if self.map_arr is None or self.weights is None:
            return
        if self.sel is None:
            self.sel = self.brightest_patch()
        row, col = self.sel
        self.look_panel["caption"].config(
            text="ô hàng %d · cột %d → nó nhìn %d ô còn lại" % (row, col, self.side ** 2 - 1))
        self.put(self.look_panel, self.weights[row * self.side + col].reshape(self.side,
                                                                             self.side))
        self.mark_sel()

    def brightest_patch(self):
        r, c = np.unravel_index(np.argmax(self.map_arr), self.map_arr.shape)
        return (int(r), int(c))

    def mark_sel(self):
        """Ve vien mong quanh o dang chon de biet 'ai dang hoi'."""
        scale = self.map_panel["scale"]
        big = np.repeat(np.repeat(self.map_rgb(), scale, axis=0), scale, axis=1)
        row, col = self.sel
        y0, y1 = row * scale, (row + 1) * scale - 1
        x0, x1 = col * scale, (col + 1) * scale - 1
        # vien tim: nhin thay tren ca nen sang (anh) lan nen toi (feature map)
        line = (123, 92, 255)
        big[y0:y0 + 2, x0:x1 + 1] = line
        big[y1 - 1:y1 + 1, x0:x1 + 1] = line
        big[y0:y1 + 1, x0:x0 + 2] = line
        big[y0:y1 + 1, x1 - 1:x1 + 1] = line
        self.put_photo(self.map_panel, big)

    def put(self, panel, arr):
        """arr la ban do o (2 chieu) hoac anh RGB da co dung luong pixel."""
        rgb = heatmap_rgb(arr) if arr.ndim == 2 else arr
        s = panel["scale"]
        self.put_photo(panel, np.repeat(np.repeat(rgb, s, axis=0), s, axis=1))

    def put_photo(self, panel, rgb):
        """rgb da la anh theo pixel man hinh, khong phong to nua."""
        panel["photo"] = to_photo(rgb, 1)
        panel["label"].config(image=panel["photo"])


def main():
    models, accs = load_models()
    if not models:
        raise SystemExit("Chưa có weights. Chạy trước:  python demo_q6_attn/attn_vit.py --train")
    for key in MODES:
        if key in models:
            print("%-22s %6.2f%%  luoi %dx%d" % (LABEL[key], accs[key] * 100,
                                                 models[key].side, models[key].side))
    root = tk.Tk()
    App(root, models, accs, A.load_q5_kernel())
    root.mainloop()


if __name__ == "__main__":
    main()
