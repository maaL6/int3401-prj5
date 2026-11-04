"""
Kiểm tra tiền xử lý + mô hình mà không cần giao diện.

  1. Vẽ các ký tự đơn giản bằng chính cọ/canvas của demo (nét thẳng/cong tổng hợp),
     chạy qua preprocess() rồi hỏi mô hình. Đây KHÔNG thay được việc vẽ tay thật,
     nhưng bắt được lỗi sai tỉ lệ, lệch tâm hoặc nét quá mỏng.
  2. (nếu có --data) Phóng ảnh EMNIST test lên canvas rồi chạy lại qua preprocess(),
     so độ chính xác với đưa thẳng ảnh gốc: nếu tụt nhiều nghĩa là preprocess làm
     méo ảnh.

    python enhancement/emnist/check_preprocess.py [--data enhancement/emnist/data/emnist_balanced.npz]
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M
import preprocess as P


def polyline(points, size=P.CANVAS_PX, margin=45, jitter=0.0, rng=None):
    """points: danh sách các nét, mỗi nét là list (x,y) trong [0,1]. Trả về canvas."""
    pixels = np.zeros((size, size), dtype=np.float32)
    brush = P.make_brush()
    span = size - 2 * margin
    for stroke in points:
        pts = [(margin + x * span, margin + y * span) for x, y in stroke]
        if jitter and rng is not None:
            pts = [(x + rng.normal(0, jitter), y + rng.normal(0, jitter)) for x, y in pts]
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            P.draw_segment(pixels, brush, x0, y0, x1, y1)
    return pixels


def circle(cx=0.5, cy=0.5, rx=0.5, ry=0.5, n=40, a0=0, a1=2 * math.pi):
    return [(cx + rx * math.cos(a0 + (a1 - a0) * i / n), cy + ry * math.sin(a0 + (a1 - a0) * i / n))
            for i in range(n + 1)]


GLYPHS = {   # ký tự kỳ vọng -> các nét (y hướng xuống)
    "T": [[(0, 0), (1, 0)], [(0.5, 0), (0.5, 1)]],
    "H": [[(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0, 0.5), (1, 0.5)]],
    "X": [[(0, 0), (1, 1)], [(1, 0), (0, 1)]],
    "V": [[(0, 0), (0.5, 1), (1, 0)]],
    "Z": [[(0, 0), (1, 0), (0, 1), (1, 1)]],
    "E": [[(1, 0), (0, 0), (0, 1), (1, 1)], [(0, 0.5), (0.8, 0.5)]],
    "7": [[(0, 0), (1, 0), (0.35, 1)]],
    "4": [[(0.7, 1), (0.7, 0), (0, 0.65), (1, 0.65)]],
    "A": [[(0, 1), (0.5, 0), (1, 1)], [(0.2, 0.65), (0.8, 0.65)]],
    "L": [[(0, 0), (0, 1), (0.8, 1)]],
    "C": [circle(0.55, 0.5, 0.55, 0.5, a0=math.radians(40), a1=math.radians(320))],
    "8": [circle(0.5, 0.25, 0.3, 0.25), circle(0.5, 0.75, 0.35, 0.25)],
    "O": [circle()],
    "2": [circle(0.5, 0.27, 0.4, 0.27, a0=math.radians(180), a1=math.radians(405)) + [(0, 1), (1, 1)]],
}


def check_synthetic(model, chars):
    rng = np.random.default_rng(0)
    print("== Ký tự tổng hợp vẽ bằng cọ của demo (3 biến thể mỗi ký tự)")
    ok = total = 0
    for want, strokes in GLYPHS.items():
        hits = []
        for v in range(3):
            canvas = polyline(strokes, jitter=0.0 if v == 0 else 4.0, rng=rng,
                              margin=[45, 70, 30][v])
            res = P.topk(model, P.preprocess(canvas), chars, k=3)
            hits.append(res[0][0])
            ok += res[0][0] == want
            total += 1
        print("  %-2s -> %s" % (want, "  ".join(hits)))
    print("  đúng top-1: %d/%d" % (ok, total))
    return ok, total


def check_roundtrip(model, chars, path, n=5000):
    d = np.load(path)
    x, y = d["test_x"][:n], d["test_y"][:n]
    direct = M_pred(model, torch.tensor(x, dtype=torch.float32) / 255)
    acc_direct = (direct == torch.tensor(y)).float().mean().item()

    rt = []
    for im in x:
        big = F.interpolate(torch.tensor(im, dtype=torch.float32)[None, None] / 255,
                            size=(200, 200), mode="bilinear", align_corners=False)[0, 0]
        canvas = np.zeros((P.CANVAS_PX, P.CANVAS_PX), dtype=np.float32)
        canvas[40:240, 40:240] = big.numpy()
        out = P.preprocess(canvas)
        rt.append(torch.tensor(out if out is not None else np.zeros((28, 28), np.float32)))
    via = M_pred(model, torch.stack(rt))
    acc_via = (via == torch.tensor(y)).float().mean().item()
    print("== Vòng đi-về trên %d ảnh EMNIST test" % n)
    print("  ảnh gốc đưa thẳng vào mô hình : %.2f%%" % (acc_direct * 100))
    print("  qua canvas + preprocess()      : %.2f%%" % (acc_via * 100))


@torch.no_grad()
def M_pred(model, x):
    return model(x.reshape(-1, 1, 28, 28)).argmax(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(HERE, "weights", "cnn.pt"))
    ap.add_argument("--data", default="")
    args = ap.parse_args()
    model, chars, acc = M.load(args.weights)
    print("mô hình:", os.path.basename(args.weights), "| test acc lúc train: %.2f%%" % (acc * 100))
    check_synthetic(model, chars)
    if args.data:
        check_roundtrip(model, chars, args.data)
