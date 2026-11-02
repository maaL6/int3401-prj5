"""
Demo tkinter: vẽ một chữ số, so sánh dự đoán của Q3 (MLP) và Q5 (convolution).

    python demo/demo.py              # chạy từ thư mục gốc của project
    python demo/demo.py --retrain    # train lại từ đầu (trọng số lưu trong demo/weights/)

File này chỉ IMPORT models/train/losses/backend, không sửa chúng.
"""
import os
import sys
import tkinter as tk

# models.py, train.py, backend.py nằm ở thư mục gốc (cha của demo/)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import torch
import torch.nn.functional as F

import backend
import models
import train

backend.use_graphics = False  # tắt cửa sổ matplotlib của backend

WEIGHTS_DIR = os.path.join(HERE, "weights")
Q5_TRAIN_SIZE = 5000  # autograder chỉ dùng 200 ảnh; Convolve rất chậm nên không train 60000

CANVAS_PX = 280  # canvas vẽ 280x280 = 28x28 nhân 10
BRUSH_R = 11


# --------------------------------------------------------------------------- #
# Train / load model
# --------------------------------------------------------------------------- #
def _accuracy(model, images, labels):
    with torch.no_grad():
        pred = model(torch.tensor(images, dtype=torch.float32)).argmax(dim=1).numpy()
    return float((pred == labels).mean())


def _load_or_train(name, model, trainer, retrain):
    path = os.path.join(WEIGHTS_DIR, name + ".pt")
    if os.path.exists(path) and not retrain:
        saved = torch.load(path)
        model.load_state_dict(saved["state"])
        return saved["test_acc"]
    acc = trainer(model)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    torch.save({"state": model.state_dict(), "test_acc": acc}, path)
    return acc


def build_models(retrain=False):
    with np.load(backend.get_data_path("mnist.npz")) as d:
        train_images, train_labels = d["train_images"], d["train_labels"]
        test_images, test_labels = d["test_images"], d["test_labels"]

    def train_q3(model):
        print("[Q3] Đang train MLP trên 60000 ảnh (khoảng 1-2 phút)...", flush=True)
        train.train_digitclassifier(model, backend.DigitClassificationDataset(model))
        return _accuracy(model, test_images, test_labels)

    def train_q5(model):
        print("[Q5] Đang train model convolution trên %d ảnh (khoảng 1-2 phút)..."
              % Q5_TRAIN_SIZE, flush=True)
        x = train_images[:Q5_TRAIN_SIZE].astype(np.float32)
        y = np.zeros((Q5_TRAIN_SIZE, 10), dtype=np.float32)
        y[range(Q5_TRAIN_SIZE), train_labels[:Q5_TRAIN_SIZE]] = 1
        train.Train_DigitConvolution(model, backend.Custom_Dataset(x, y))
        return _accuracy(model, test_images, test_labels)

    q3, q5 = models.DigitClassificationModel(), models.DigitConvolutionalModel()
    acc3 = _load_or_train("q3_mlp", q3, train_q3, retrain)
    acc5 = _load_or_train("q5_conv", q5, train_q5, retrain)
    q3.eval()
    q5.eval()
    print("Accuracy trên 10000 ảnh test của MNIST:  Q3 = %.2f%%   Q5 = %.2f%%"
          % (acc3 * 100, acc5 * 100))
    return q3, q5, acc3, acc5


# --------------------------------------------------------------------------- #
# Xử lý ảnh vẽ tay -> định dạng MNIST
# --------------------------------------------------------------------------- #
def preprocess(canvas):
    """
    canvas: mảng float (H x W), 0 = nền, 1 = nét vẽ.
    Làm giống MNIST: chữ số vừa khung 20x20 (giữ tỉ lệ) và trọng tâm khối lượng
    nằm đúng giữa ảnh 28x28. Trọng tâm được tính ở độ phân giải cao rồi cắt một
    cửa sổ quanh nó trước khi thu nhỏ, nên căn giữa chính xác dưới mức pixel.
    Trả về mảng (28, 28) trong [0, 1], hoặc None nếu canvas trống.
    """
    ys, xs = np.where(canvas > 0.1)
    if len(ys) == 0:
        return None
    side = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
    win = int(round(28.0 / 20.0 * side))  # cửa sổ lớn hơn chữ 1.4 lần: chữ chiếm 20/28

    total = canvas.sum()
    cy = (canvas.sum(axis=1) * (np.arange(canvas.shape[0]) + 0.5)).sum() / total
    cx = (canvas.sum(axis=0) * (np.arange(canvas.shape[1]) + 0.5)).sum() / total
    padded = np.pad(canvas, win)
    y0 = int(round(cy - win / 2)) + win
    x0 = int(round(cx - win / 2)) + win
    window = torch.tensor(padded[y0:y0 + win, x0:x0 + win], dtype=torch.float32)
    out = F.interpolate(window[None, None], size=(28, 28), mode="area")[0, 0].numpy()
    return np.clip(out, 0.0, 1.0)


def make_brush(radius):
    r = np.arange(-radius, radius + 1)
    dist = np.sqrt(r[:, None] ** 2 + r[None, :] ** 2)
    return np.clip((radius - dist) / 2.0 + 0.5, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# Hình ảnh cho tkinter (không cần PIL)
# --------------------------------------------------------------------------- #
def to_photo(rgb, scale):
    rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1).astype(np.uint8)
    h, w, _ = rgb.shape
    return tk.PhotoImage(data=b"P6 %d %d 255\n" % (w, h) + rgb.tobytes())


def gray_rgb(a):
    g = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def diverging_rgb(a):
    """Đỏ = dương, xanh = âm, trắng = 0 (chuẩn hóa theo giá trị tuyệt đối lớn nhất)."""
    t = a / max(float(np.abs(a).max()), 1e-8)
    r = 1 - np.clip(-t, 0, 1)
    g = 1 - np.abs(t)
    b = 1 - np.clip(t, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Giao diện
# --------------------------------------------------------------------------- #
class ProbPanel(tk.Frame):
    BAR_W = 170

    def __init__(self, parent, title, subtitle):
        super().__init__(parent, padx=10, pady=8, relief="groove", bd=2)
        tk.Label(self, text=title, font=("Helvetica", 13, "bold")).pack(anchor="w")
        tk.Label(self, text=subtitle, font=("Helvetica", 10), fg="#666666").pack(anchor="w")
        self.result = tk.Label(self, text="-", font=("Helvetica", 30, "bold"))
        self.result.pack(pady=(6, 6))
        self.bars = []
        for d in range(10):
            row = tk.Frame(self)
            row.pack(anchor="w", pady=1)
            tk.Label(row, text=str(d), width=2, font=("Helvetica", 11)).pack(side="left")
            cv = tk.Canvas(row, width=self.BAR_W, height=16, bg="#eeeeee",
                           highlightthickness=0)
            cv.pack(side="left")
            rect = cv.create_rectangle(0, 0, 0, 16, width=0, fill="#999999")
            pct = tk.Label(row, text="", width=6, anchor="e", font=("Helvetica", 10))
            pct.pack(side="left")
            self.bars.append((cv, rect, pct))

    def show(self, probs):
        if probs is None:
            self.result.config(text="-")
            for cv, rect, pct in self.bars:
                cv.coords(rect, 0, 0, 0, 16)
                pct.config(text="")
            return
        best = int(np.argmax(probs))
        self.result.config(text="%d  (%.0f%%)" % (best, probs[best] * 100))
        for d, (cv, rect, pct) in enumerate(self.bars):
            cv.coords(rect, 0, 0, probs[d] * self.BAR_W, 16)
            cv.itemconfig(rect, fill="#2e9e4f" if d == best else "#999999")
            pct.config(text="%.1f%%" % (probs[d] * 100))


class App:
    def __init__(self, root, q3, q5, acc3, acc5):
        self.q3, self.q5 = q3, q5
        self.root = root
        root.title("Vẽ số - Q3 (MLP) vs Q5 (Convolution)")
        root.resizable(False, False)

        self.pixels = np.zeros((CANVAS_PX, CANVAS_PX), dtype=np.float32)
        self.brush = make_brush(BRUSH_R)
        self.last = None

        top = tk.Frame(root, padx=10, pady=10)
        top.pack()

        left = tk.Frame(top)
        left.pack(side="left", anchor="n", padx=(0, 10))
        tk.Label(left, text="Vẽ một chữ số (0-9) vào khung", font=("Helvetica", 12)).pack(
            anchor="w", pady=(0, 4))
        self.canvas = tk.Canvas(left, width=CANVAS_PX, height=CANVAS_PX, bg="white",
                                highlightthickness=1, highlightbackground="#555555",
                                cursor="crosshair")
        self.canvas.pack()
        tk.Button(left, text="Xóa", command=self.clear, width=12).pack(pady=8)
        tk.Label(left, justify="left", fg="#666666", font=("Helvetica", 10),
                 text="Dự đoán tự cập nhật\nkhi bạn nhả chuột.\n"
                      "Vẽ to, rõ nét, ở giữa khung\nsẽ cho kết quả tốt hơn.").pack(anchor="w")
        self.canvas.bind("<Button-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        self.panel3 = ProbPanel(top, "Q3 - MLP", "784-500-250-10 | test acc %.1f%%" % (acc3 * 100))
        self.panel3.pack(side="left", anchor="n", padx=4)
        self.panel5 = ProbPanel(top, "Q5 - Convolution", "kernel 3x3 + Linear | test acc %.1f%%"
                                % (acc5 * 100))
        self.panel5.pack(side="left", anchor="n", padx=4)

        # Phần giải thích convolution của Q5
        bottom = tk.LabelFrame(root, text=" Bên trong Q5: convolution ", padx=10, pady=8)
        bottom.pack(fill="x", padx=10, pady=(0, 10))
        self.img_labels = []
        captions = ["Ảnh đưa vào model\n(28x28, đã chuẩn hóa)",
                    "Kernel 3x3 đã học\n(đỏ = dương, xanh = âm)",
                    "Feature map 26x26\n= Convolve(ảnh, kernel)"]
        for cap in captions:
            col = tk.Frame(bottom)
            col.pack(side="left", padx=14)
            lbl = tk.Label(col)
            lbl.pack()
            tk.Label(col, text=cap, font=("Helvetica", 10), fg="#555555").pack()
            self.img_labels.append(lbl)
        self.kernel_text = tk.Label(bottom, font=("Courier", 12), justify="left")
        self.kernel_text.pack(side="left", padx=14)
        self.photos = []
        self.refresh_conv(None)

    # --- vẽ ---
    def stamp(self, x, y):
        r = BRUSH_R
        x0, y0 = int(x) - r, int(y) - r
        sx0, sy0 = max(0, -x0), max(0, -y0)
        ex0, ey0 = max(0, x0), max(0, y0)
        ex1, ey1 = min(CANVAS_PX, x0 + 2 * r + 1), min(CANVAS_PX, y0 + 2 * r + 1)
        if ex1 <= ex0 or ey1 <= ey0:
            return
        k = self.brush[sy0:sy0 + (ey1 - ey0), sx0:sx0 + (ex1 - ex0)]
        region = self.pixels[ey0:ey1, ex0:ex1]
        np.maximum(region, k, out=region)

    def draw_segment(self, x0, y0, x1, y1):
        steps = int(max(abs(x1 - x0), abs(y1 - y0)) / 2) + 1
        for i in range(steps + 1):
            t = i / steps
            self.stamp(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
        self.canvas.create_line(x0, y0, x1, y1, width=2 * BRUSH_R, fill="black",
                                capstyle="round", smooth=True)

    def on_press(self, e):
        self.last = (e.x, e.y)
        self.draw_segment(e.x, e.y, e.x, e.y)

    def on_drag(self, e):
        if self.last is not None:
            self.draw_segment(self.last[0], self.last[1], e.x, e.y)
        self.last = (e.x, e.y)

    def on_release(self, _e):
        self.last = None
        self.predict()

    def clear(self):
        self.pixels[:] = 0
        self.canvas.delete("all")
        self.predict()

    # --- dự đoán ---
    def predict(self):
        img = preprocess(self.pixels)
        if img is None:
            self.panel3.show(None)
            self.panel5.show(None)
            self.refresh_conv(None)
            return
        x = torch.tensor(img.reshape(1, 784), dtype=torch.float32)
        with torch.no_grad():
            p3 = F.softmax(self.q3(x), dim=1)[0].numpy()
            p5 = F.softmax(self.q5(x), dim=1)[0].numpy()
            fmap = models.Convolve(x.view(28, 28), self.q5.convolution_weights).numpy()
        self.panel3.show(p3)
        self.panel5.show(p5)
        self.refresh_conv(img, fmap)

    def refresh_conv(self, img, fmap=None):
        kernel = self.q5.convolution_weights.detach().numpy()
        self.kernel_text.config(text="\n".join(
            " ".join("%+.2f" % v for v in row) for row in kernel))
        blank = np.full((28, 28, 3), 235, dtype=np.uint8)
        self.photos = [
            to_photo(gray_rgb(img) if img is not None else blank, 8),
            to_photo(diverging_rgb(kernel), 56),
            to_photo(diverging_rgb(fmap) if fmap is not None
                     else np.full((26, 26, 3), 235, dtype=np.uint8), 8),
        ]
        for lbl, ph in zip(self.img_labels, self.photos):
            lbl.config(image=ph)


def main():
    q3, q5, acc3, acc5 = build_models(retrain="--retrain" in sys.argv)
    root = tk.Tk()
    App(root, q3, q5, acc3, acc5)
    root.mainloop()


if __name__ == "__main__":
    main()
