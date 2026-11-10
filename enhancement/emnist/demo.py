"""
Demo tkinter: vẽ một chữ cái hoặc chữ số, mạng CNN (và MLP mốc so sánh) đoán top-5.

    python enhancement/emnist/demo.py
    python enhancement/emnist/demo.py --weights enhancement/emnist/weights/cnn.pt --baseline enhancement/emnist/weights/mlp.pt

Lưu ý: EMNIST balanced gộp hoa/thường của C I J K L M O P S U V W X Y Z, nên vẽ 'c'
thường sẽ hiện 'C'. Vẽ to, rõ nét, một ký tự mỗi lần sẽ cho kết quả tốt nhất.
"""
import argparse
import os
import sys
import tkinter as tk

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M
import preprocess as P

TOPK = 5
BAR_W = 190


def to_photo(rgb, scale):
    rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1).astype(np.uint8)
    h, w, _ = rgb.shape
    return tk.PhotoImage(data=b"P6 %d %d 255\n" % (w, h) + rgb.tobytes())


def gray_rgb(a):
    g = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


class TopPanel(tk.Frame):
    def __init__(self, parent, title, subtitle, big=True):
        super().__init__(parent, padx=10, pady=8, relief="groove", bd=2)
        tk.Label(self, text=title, font=("Helvetica", 13, "bold")).pack(anchor="w")
        tk.Label(self, text=subtitle, font=("Helvetica", 10), fg="#666666").pack(anchor="w")
        self.result = tk.Label(self, text="-", font=("Helvetica", 30 if big else 20, "bold"))
        self.result.pack(pady=(6, 6))
        self.rows = []
        for _ in range(TOPK):
            row = tk.Frame(self)
            row.pack(anchor="w", pady=1)
            ch = tk.Label(row, text="", width=3, font=("Helvetica", 12, "bold"))
            ch.pack(side="left")
            cv = tk.Canvas(row, width=BAR_W, height=16, bg="#eeeeee", highlightthickness=0)
            cv.pack(side="left")
            rect = cv.create_rectangle(0, 0, 0, 16, width=0, fill="#999999")
            pct = tk.Label(row, text="", width=7, anchor="e", font=("Helvetica", 10))
            pct.pack(side="left")
            self.rows.append((ch, cv, rect, pct))

    def show(self, result):
        """result: [(ký tự, xác suất), ...] hoặc None."""
        if not result:
            self.result.config(text="-")
            for ch, cv, rect, pct in self.rows:
                ch.config(text="")
                cv.coords(rect, 0, 0, 0, 16)
                pct.config(text="")
            return
        self.result.config(text="%s  (%.0f%%)" % (result[0][0], result[0][1] * 100))
        for i, (ch, cv, rect, pct) in enumerate(self.rows):
            c, p = result[i]
            ch.config(text=c)
            cv.coords(rect, 0, 0, p * BAR_W, 16)
            cv.itemconfig(rect, fill="#2e9e4f" if i == 0 else "#999999")
            pct.config(text="%.1f%%" % (p * 100))


class App:
    def __init__(self, root, cnn, chars, acc_cnn, mlp=None, acc_mlp=None):
        self.cnn, self.mlp, self.chars = cnn, mlp, chars
        root.title("Nhận dạng ký tự viết tay (EMNIST)")
        root.resizable(False, False)

        self.pixels = np.zeros((P.CANVAS_PX, P.CANVAS_PX), dtype=np.float32)
        self.brush = P.make_brush()
        self.last = None

        top = tk.Frame(root, padx=10, pady=10)
        top.pack()

        left = tk.Frame(top)
        left.pack(side="left", anchor="n", padx=(0, 10))
        tk.Label(left, text="Vẽ một chữ cái / chữ số vào khung", font=("Helvetica", 12)).pack(
            anchor="w", pady=(0, 4))
        self.canvas = tk.Canvas(left, width=P.CANVAS_PX, height=P.CANVAS_PX, bg="white",
                                highlightthickness=1, highlightbackground="#555555",
                                cursor="crosshair")
        self.canvas.pack()
        tk.Button(left, text="Xóa", command=self.clear, width=12).pack(pady=8)
        tk.Label(left, justify="left", fg="#666666", font=("Helvetica", 10),
                 text="Dự đoán tự cập nhật khi nhả chuột.\nVẽ to, rõ nét, ở giữa khung.\n"
                      "Hoa/thường của C I J K L M O P S\nU V W X Y Z được gộp làm một.").pack(anchor="w")
        self.canvas.bind("<Button-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        self.panel_cnn = TopPanel(top, "CharCNN", "CNN 5 lớp conv | test acc %.1f%%" % (acc_cnn * 100))
        self.panel_cnn.pack(side="left", anchor="n", padx=4)
        self.panel_mlp = None
        if mlp is not None:
            self.panel_mlp = TopPanel(top, "MLP (mốc so sánh)", "kiểu Q3 | test acc %.1f%%" % (acc_mlp * 100),
                                      big=False)
            self.panel_mlp.pack(side="left", anchor="n", padx=4)

        bottom = tk.LabelFrame(root, text=" Ảnh mô hình thực sự nhìn thấy ", padx=10, pady=8)
        bottom.pack(fill="x", padx=10, pady=(0, 10))
        self.input_label = tk.Label(bottom)
        self.input_label.pack(side="left", padx=14)
        tk.Label(bottom, justify="left", fg="#555555", font=("Helvetica", 10),
                 text="Nét vẽ được cắt theo hộp bao, co về 24x24 (giữ tỉ lệ)\n"
                      "rồi đặt giữa ảnh 28x28, giống cách EMNIST chuẩn bị dữ liệu.\n"
                      "Nếu ảnh này khác xa chữ bạn vẽ, kết quả sẽ không đáng tin.").pack(side="left")
        self.photo = None
        self.refresh_input(None)

    # --- vẽ ---
    def draw_segment(self, x0, y0, x1, y1):
        P.draw_segment(self.pixels, self.brush, x0, y0, x1, y1)
        self.canvas.create_line(x0, y0, x1, y1, width=2 * P.BRUSH_R, fill="black",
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
        img = P.preprocess(self.pixels)
        if img is None:
            self.panel_cnn.show(None)
            if self.panel_mlp:
                self.panel_mlp.show(None)
        else:
            self.panel_cnn.show(P.topk(self.cnn, img, self.chars, TOPK))
            if self.panel_mlp:
                self.panel_mlp.show(P.topk(self.mlp, img, self.chars, TOPK))
        self.refresh_input(img)

    def refresh_input(self, img):
        blank = np.full((28, 28, 3), 235, dtype=np.uint8)
        self.photo = to_photo(gray_rgb(img) if img is not None else blank, 8)
        self.input_label.config(image=self.photo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(HERE, "weights", "cnn.pt"))
    ap.add_argument("--baseline", default=os.path.join(HERE, "weights", "mlp.pt"),
                    help="MLP mốc so sánh (bỏ qua nếu không có file)")
    args = ap.parse_args()
    if not os.path.exists(args.weights):
        sys.exit("Chưa có trọng số %s. Train bằng: python enhancement/emnist/train.py --arch cnn" % args.weights)
    cnn, chars, acc = M.load(args.weights)
    mlp = acc_mlp = None
    if os.path.exists(args.baseline):
        mlp, _, acc_mlp = M.load(args.baseline)
    root = tk.Tk()
    App(root, cnn, chars, acc, mlp, acc_mlp)
    root.mainloop()


if __name__ == "__main__":
    main()
