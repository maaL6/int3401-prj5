"""Demo tkinter: vẽ chữ số / ký tự, xem attention Q6 nhìn vào đâu (hai nhiệm vụ, một cửa sổ)."""
import os
import sys
import tkinter as tk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import attn_vit as A
import backend
import char_vit as C
import numpy as np
import torch
import torch.nn.functional as F

backend.use_graphics = False

CANVAS_PX = 280           # canvas vẽ bằng chuột, preprocess() co về 28x28
BRUSH_R = 11              # bán kính bút cho chữ số (MNIST có nét mảnh hơn EMNIST)
EMN = C.emnist_module("preprocess")     # tiền xử lý nét vẽ theo chuẩn EMNIST, của bạn ấy
BRUSH_R_LETTER = EMN.BRUSH_R            # 14, dùng khi chuyển sang nhiệm vụ ký tự
IMG_SCALE = 7
TOKEN_SCALE = 15

BG = "#f4f0fb"
CARD = "#ffffff"
INK = "#241a44"
MUTED = "#6b6290"
ACCENT = "#7b5cff"
ACCENT_SOFT = "#c9baf3"
EDGE = "#e3dcf3"

TASKS = ("digits", "letters")
INFO = {
    "digits": {
        "label": "Chữ số · MNIST",
        "headline": "Ảnh vẽ tay → 196 ô 2x2 ngay trên ảnh → Attention của Q6 vừa nhìn vừa tự quyết định.",
        "map_title": "196 từ model nhìn thấy",
        "map_sub": "giá trị trung bình mỗi khối 2x2 của ảnh · bấm vào một ô",
        "pen": "Vẽ một chữ số (0–9)",
        "img_sub": "đã căn trọng tâm, cao 20/28 px (chuẩn MNIST)",
        "brush": BRUSH_R,
    },
    "letters": {
        "label": "Ký tự · EMNIST",
        "headline": "Cùng kiến trúc, chỉ đổi head thành 47 lớp (0-9, A-Z, 11 chữ thường).\n"
                    "Chữ vẽ theo chuẩn EMNIST: căn hộp bao, cao 24/28 px.",
        "map_title": "196 từ CharViT nhìn thấy",
        "map_sub": "trung bình mỗi khối 2x2 của ảnh 28x28 · bấm vào một ô",
        "pen": "Vẽ một ký tự (0-9, A-Z, a-z)",
        "img_sub": "căn hộp bao, cao 24/28 px (chuẩn EMNIST)",
        "brush": BRUSH_R_LETTER,
    },
}


def font(size, weight="normal"):
    return ("Segoe UI", size, weight)


def make_brush(radius):
    """Con dấu tròn, rìa mềm; stamp() lấy max nên vẽ đè không bị toè."""
    r = np.arange(-radius, radius + 1)
    dist = np.sqrt(r[:, None] ** 2 + r[None, :] ** 2)
    return np.clip((radius - dist) / 2.0 + 0.5, 0.0, 1.0).astype(np.float32)


def stamp(pixels, brush, x, y):
    """Đóng con dấu lên mảng canvas, tự cắt khi chạm mép."""
    r = brush.shape[0] // 2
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
    """Chuẩn MNIST: co cạnh dài nhất về 20/28 px rồi CĂN TRỌNG TÂM khối lượng vào giữa."""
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


def preprocess_emn(canvas):
    """Chuẩn EMNIST (của bạn ấy): co theo hộp bao, cạnh lớn 24/28 px, căn giữa theo hộp bao."""
    out = EMN.preprocess(canvas)
    return None if out is None else np.clip(out, 0.0, 1.0)


STOPS = [(0.13, 0.06, 0.30), (0.62, 0.16, 0.48), (0.95, 0.45, 0.30), (0.99, 0.90, 0.45)]


def _ramp(t):
    """Nội suy tuyến tính trên 4 màu của STOPS; t = 0..1."""
    t = np.clip(t, 0.0, 1.0) * (len(STOPS) - 1)
    i = np.minimum(t.astype(int), len(STOPS) - 2)
    f = (t - i)[..., None]
    a = np.array(STOPS)[i]
    b = np.array(STOPS)[i + 1]
    return (a + (b - a) * f) * 255.0


def heatmap_rgb(a):
    """Bản đồ attention -> màu tím-đỏ-vàng; chia theo giá trị lớn nhất của chính nó."""
    a = np.asarray(a, dtype=float)
    return _ramp(a / max(float(np.abs(a).max()), 1e-8)).astype(np.uint8)


def gray_rgb(a, scale=1.0):
    g = np.clip(np.asarray(a, dtype=float) * scale, 0, 1) * 255
    g = (255 - g).astype(np.uint8)  # nền sáng, nét tối: giống ảnh MNIST đảo ngược
    return np.stack([g, g, g], axis=-1)


def to_photo(rgb, scale):
    rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1).astype(np.uint8)
    h, w, _ = rgb.shape
    return tk.PhotoImage(data=b"P6 %d %d 255\n" % (w, h) + rgb.tobytes())


def token_grid(arr):
    """Ảnh 2 chiều -> lưới token: mỗi ô = giá trị trung bình của khối 2x2, đúng như model thấy."""
    s = arr.shape[-1] // 2
    return arr.reshape(s, 2, s, 2).transpose(0, 2, 1, 3).mean(axis=(-2, -1))


def load_models():
    """{task: model} + {task: accuracy}, bỏ qua nhiệm vụ chưa train (không có file weights)."""
    out, accs = {}, {}
    if os.path.exists(A.CKPT):
        out["digits"] = A.load_model()
        accs["digits"] = float(torch.load(A.CKPT, map_location="cpu")["acc"])
    if os.path.exists(C.CKPT):
        out["letters"] = A.load_model(C.CKPT)
        accs["letters"] = float(torch.load(C.CKPT, map_location="cpu")["acc"])
    return out, accs


def probs_of(model, x):
    """Bước cuối: logits -> xác suất. Chữ hiện trên màn hình chính là argmax của mảng này."""
    with torch.no_grad():
        return F.softmax(model(x), dim=1)[0].numpy()


def attention_of(model, x):
    """Ma trận attention của model trên CÙNG một phép tính nó dùng lúc dự đoán."""
    with torch.no_grad():
        return A.attention_weights(model, x)[0].numpy()


class App:
    """Một cửa sổ, hai nhiệm vụ. Vẽ xong là predict() chạy lại toàn bộ chuỗi, không có nút nào khác."""

    def __init__(self, root, models, accs, chars):
        self.models, self.accs, self.chars = models, accs, chars
        self.root = root
        root.title("Q6 · Model đang nhìn vào vùng nào của chữ?")
        root.resizable(False, False)
        root.configure(bg=BG)

        self.pixels = np.zeros((CANVAS_PX, CANVAS_PX), dtype=np.float32)  # nét vẽ, chưa chuẩn hoá
        self.brush_r = BRUSH_R
        self.brush = make_brush(self.brush_r)
        self.last = None        # điểm cuối của đoạn đang kéo
        self.sel = None         # ô token người dùng bấm vào để xem "nhìn đi đâu"
        self.img = None         # 28x28 sau chuẩn hoá
        self.map_arr = None     # lưới token đang hiển thị
        self.weights = None     # ma trận attention (n_token, n_token)
        self.task = tk.StringVar(value=next(k for k in TASKS if k in models))

        head = tk.Frame(root, bg=BG)
        head.pack(fill="x", padx=20, pady=(14, 2))
        tk.Label(head, text="Q6 · Model đang nhìn vào vùng nào của chữ?",
                 font=font(19, "bold"), bg=BG, fg=INK).pack(anchor="w")
        self.subtitle = tk.Label(head, bg=BG, fg=MUTED, font=font(11), anchor="w",
                                 justify="left")
        self.subtitle.pack(anchor="w", pady=(3, 0))

        tasks = tk.Frame(head, bg=BG)
        tasks.pack(anchor="w", pady=(9, 0))
        self.task_pills = {}
        for key in TASKS:
            if key not in models:
                continue
            b = tk.Button(tasks, text="%s  ·  %.2f%%" % (INFO[key]["label"], accs[key] * 100),
                          font=font(11, "bold"), relief="flat", bd=0, cursor="hand2", width=24,
                          command=lambda k=key: self.set_task(k))
            b.pack(side="left", padx=(0, 6), ipady=3)
            self.task_pills[key] = b

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=(12, 6))

        pen = tk.Frame(body, bg=BG)
        pen.pack(side="left", anchor="n")
        self.pen_title = tk.Label(pen, text=INFO["digits"]["pen"], font=font(12, "bold"),
                                  bg=BG, fg=INK)
        self.pen_title.pack(anchor="w", pady=(0, 6))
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

        self.img_panel = self.panel(body, "Ảnh 28x28", INFO["digits"]["img_sub"],
                                    IMG_SCALE, wrap=28 * IMG_SCALE)
        self.map_panel = self.panel(body, INFO["digits"]["map_title"], INFO["digits"]["map_sub"],
                                    TOKEN_SCALE, wrap=A.SIDE * TOKEN_SCALE)
        self.recv_panel = self.panel(body, "Vùng được nhìn nhiều nhất",
                                     "trung bình cột của ma trận attention", TOKEN_SCALE,
                                     wrap=A.SIDE * TOKEN_SCALE)
        self.look_panel = self.panel(body, "Ô đang chọn nhìn vào đâu",
                                     "hàng của ma trận attention", TOKEN_SCALE,
                                     wrap=A.SIDE * TOKEN_SCALE)
        self.map_panel["label"].bind("<Button-1>", self.on_pick)

        card = tk.Frame(root, bg=CARD, highlightthickness=1, highlightbackground=EDGE)
        card.pack(fill="x", padx=20, pady=(8, 16))

        left = tk.Frame(card, bg=CARD)
        left.pack(side="left", padx=(18, 6), pady=14)
        tk.Label(left, text="DỰ ĐOÁN", font=font(10, "bold"), bg=CARD, fg=MUTED).pack(anchor="w")
        self.result = tk.Label(left, text="—", font=font(30, "bold"), bg=CARD, fg=INK)
        self.result.pack(anchor="w")
        self.sub = tk.Label(left, text="vẽ một chữ để bắt đầu", font=font(10),
                            bg=CARD, fg=MUTED)
        self.sub.pack(anchor="w")

        mid = tk.Frame(card, bg=CARD)
        mid.pack(side="left", padx=(26, 0), pady=12)
        tk.Label(mid, text="5 LỚP CÓ ĐIỂM CAO NHẤT", font=font(10, "bold"), bg=CARD,
                 fg=MUTED).pack(anchor="w")
        self.bars = tk.Canvas(mid, width=392, height=112, bg=CARD, highlightthickness=0)
        self.bars.pack(anchor="w")

        right = tk.Frame(card, bg=CARD)
        right.pack(side="left", padx=(26, 18), pady=12)
        tk.Label(right, text="THANG MÀU", font=font(10, "bold"), bg=CARD, fg=MUTED).pack(anchor="w")
        self.legend_a = to_photo(_ramp(np.linspace(0, 1, 120)[None].repeat(9, 0)), 1)
        tk.Label(right, image=self.legend_a, bg=CARD).pack(anchor="w", pady=(6, 1))
        tk.Label(right, text="mức chú ý:   ít → nhiều", font=font(10), bg=CARD,
                 fg=MUTED).pack(anchor="w")

        self.set_task(self.task.get())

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

    @property
    def side(self):
        return self.models[self.task.get()].side

    def set_task(self, key):
        """Đổi nhiệm vụ: khác chuẩn ảnh, khác độ dày bút, nên phải xoá canvas rồi chạy lại."""
        self.task.set(key)
        info = INFO[key]
        self.brush_r = info["brush"]
        self.brush = make_brush(self.brush_r)
        self.pixels[:] = 0
        self.canvas.delete("all")
        self.sel = None
        self.subtitle.config(text=info["headline"])
        self.pen_title.config(text=info["pen"])
        self.img_panel["caption"].config(text=info["img_sub"])
        self.map_panel["title"].config(text=info["map_title"])
        self.map_panel["caption"].config(text=info["map_sub"])
        wide = self.side * TOKEN_SCALE
        for p in (self.map_panel, self.recv_panel, self.look_panel):
            p["caption"].config(wraplength=wide)
        self.recv_panel["caption"].config(
            text="trung bình cột của ma trận attention · lưới %dx%d" % (self.side, self.side))
        for k, b in self.task_pills.items():
            on = k == key
            b.config(bg=INK if on else "#e6e0f5", fg="white" if on else MUTED)
        self.predict()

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
        """In con dấu dọc theo đoạn thẳng, đồng thời vẽ nét lên canvas để mắt nhìn thấy."""
        steps = int(max(abs(x1 - x0), abs(y1 - y0)) / 2) + 1
        for i in range(steps + 1):
            t = i / steps
            stamp(self.pixels, self.brush, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
        self.canvas.create_line(x0, y0, x1, y1, width=2 * self.brush_r, fill="black",
                                capstyle="round", smooth=True)

    def clear(self):
        self.pixels[:] = 0
        self.canvas.delete("all")
        self.predict()

    def on_pick(self, e):
        """Bấm vào một ô token -> đổi ô được chọn, xem chính ô đó đang nhìn đi đâu."""
        if self.map_arr is None:
            return
        row = min(int(e.y / self.map_panel["scale"]), self.side - 1)
        col = min(int(e.x / self.map_panel["scale"]), self.side - 1)
        self.sel = (row, col)
        self.refresh_look()

    # --- dự đoán ---
    def predict(self):
        """Chuẩn hoá nét vẽ về 28x28 rồi cắt thành lưới token; chưa có nét nào thì xoá hết."""
        letters = self.task.get() == "letters"
        img = preprocess_emn(self.pixels) if letters else preprocess(self.pixels)
        if img is None:
            self.img = self.map_arr = self.weights = None
            self.show()
            return
        self.img = img
        self.map_arr = token_grid(img)    # lưới ô đang hiển thị = đúng lưới token của model
        self.show()

    def name_of(self, idx):
        """Dịch index lớp ra nhãn: bảng chữ cái EMNIST hay 0-9 tuỳ nhiệm vụ."""
        return self.chars[int(idx)] if self.task.get() == "letters" else str(int(idx))

    def show(self):
        """Chạy model của nhiệm vụ hiện tại trên ảnh vừa chuẩn hoá, rồi vẽ 4 bảng + card kết quả."""
        blank = np.full((28, 28), 0.0, dtype=np.float32)
        self.put(self.img_panel, gray_rgb(self.img if self.img is not None else blank, 1.0))
        self.put(self.map_panel, self.map_rgb())
        if self.img is None:
            self.put(self.recv_panel, np.zeros((self.side, self.side)))
            self.put(self.look_panel, np.zeros((self.side, self.side)))
            self.result.config(text="—", fg=MUTED)
            self.sub.config(text="vẽ một chữ để bắt đầu")
            self.draw_bars([])
            return

        x = torch.tensor(self.img[None])
        model = self.models[self.task.get()]
        probs = probs_of(model, x)
        self.weights = attention_of(model, x)

        self.put(self.recv_panel, A.attention_received(self.weights, self.side))
        order = np.argsort(probs)[::-1][:5]
        top = int(order[0])                                # argmax = chữ model "trả lời"
        self.result.config(text="%s  ·  %.1f%%" % (self.name_of(top), probs[top] * 100),
                           fg=ACCENT)
        self.sub.config(text="%d lớp · lưới %dx%d token · head Q6"
                        % (len(probs), self.side, self.side))
        self.draw_bars([(int(d), float(probs[d])) for d in order])
        self.refresh_look()

    def map_rgb(self):
        """Lưới token tô xám: nền sáng, nét tối, giống ảnh MNIST đảo ngược."""
        if self.map_arr is None:
            return np.zeros((self.side, self.side, 3), np.uint8)
        return gray_rgb(self.map_arr, 1.0)

    def draw_bars(self, pairs):
        c = self.bars
        c.delete("all")
        if not pairs:
            return
        x0, wmax = 24, 300
        pmax = max(pairs[0][1], 1e-6)
        for i, (d, p) in enumerate(pairs):
            y = 12 + i * 21
            c.create_text(9, y, text=self.name_of(d), font=font(11, "bold"), fill=INK)
            c.create_rectangle(x0, y - 7, x0 + wmax, y + 7, fill="#efeaf9", outline="")
            c.create_rectangle(x0, y - 7, x0 + max(3.0, wmax * p / pmax), y + 7,
                               fill=ACCENT if i == 0 else ACCENT_SOFT, outline="")
            c.create_text(x0 + wmax + 32, y, text="%.1f%%" % (p * 100), font=font(10),
                          fill=MUTED)

    def refresh_look(self):
        """Vẽ hàng attention của ô đang chọn; chưa chọn thì tự chọn ô sáng nhất."""
        if self.map_arr is None or self.weights is None:
            return
        if self.sel is None:
            self.sel = self.brightest_patch()
        row, col = self.sel
        self.look_panel["caption"].config(
            text="ô hàng %d · cột %d → nó nhìn %d ô còn lại" % (row, col, self.side ** 2 - 1))
        # weights là ma trận (n_token, n_token): hàng thứ (row*side+col) là "ai đang hỏi"
        self.put(self.look_panel, self.weights[row * self.side + col].reshape(self.side,
                                                                             self.side))
        self.mark_sel()

    def brightest_patch(self):
        """Ô token có giá trị trung bình lớn nhất = chỗ đậm nhất trên nét vẽ."""
        r, c = np.unravel_index(np.argmax(self.map_arr), self.map_arr.shape)
        return (int(r), int(c))

    def mark_sel(self):
        """Vẽ viền mỏng quanh ô đang chọn, để biết "ai đang hỏi" trên bảng token."""
        scale = self.map_panel["scale"]
        big = np.repeat(np.repeat(self.map_rgb(), scale, axis=0), scale, axis=1)
        row, col = self.sel
        y0, y1 = row * scale, (row + 1) * scale - 1
        x0, x1 = col * scale, (col + 1) * scale - 1
        line = (123, 92, 255)   # viền tím: nhìn thấy trên nền sáng của ảnh
        big[y0:y0 + 2, x0:x1 + 1] = line
        big[y1 - 1:y1 + 1, x0:x1 + 1] = line
        big[y0:y1 + 1, x0:x0 + 2] = line
        big[y0:y1 + 1, x1 - 1:x1 + 1] = line
        self.put_photo(self.map_panel, big)

    def put(self, panel, arr):
        """arr là bản đồ ô (2 chiều, tự tô heatmap) hoặc ảnh RGB đã đúng số pixel màn hình."""
        rgb = heatmap_rgb(arr) if arr.ndim == 2 else arr
        s = panel["scale"]
        self.put_photo(panel, np.repeat(np.repeat(rgb, s, axis=0), s, axis=1))

    def put_photo(self, panel, rgb):
        """rgb đã là ảnh theo pixel màn hình, không phóng to nữa (dùng khi vẽ viền lên ô)."""
        panel["photo"] = to_photo(rgb, 1)
        panel["label"].config(image=panel["photo"])


def main():
    models, accs = load_models()
    if not models:
        raise SystemExit("Chưa có weights. Chạy trước:  python demo_q6_attn/attn_vit.py --train")
    for key in TASKS:
        if key in models:
            print("%-24s %6.2f%%  luoi %dx%d" % (INFO[key]["label"], accs[key] * 100,
                                                 models[key].side, models[key].side))
    chars = C.load_chars() if "letters" in models else []
    root = tk.Tk()
    App(root, models, accs, chars)
    root.mainloop()


if __name__ == "__main__":
    main()