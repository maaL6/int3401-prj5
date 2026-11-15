"""CharViT: cùng TinyViT của attn_vit.py, head 47 lớp EMNIST; dữ liệu đọc từ enhancement/emnist/."""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (HERE, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)
import attn_vit as A  # noqa: E402

EMNIST_DIR = os.path.join(REPO, "enhancement", "emnist")
NPZ = os.path.join(EMNIST_DIR, "data", "emnist_balanced.npz")
CKPT = os.path.join(HERE, "weights", "char_vit.pt")
D_MODEL_CHAR = 64   # bản tốt nhất đã commit; chữ số dùng 32 bên attn_vit.py


def emnist_module(name):
    """Nạp file .py trong enhancement/emnist theo đường dẫn, tránh che file trùng tên ở gốc repo."""
    path = os.path.join(EMNIST_DIR, name + ".py")
    spec = importlib.util.spec_from_file_location("emnist_" + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_chars():
    """Thứ tự 47 ký tự, cũng chính là thứ tự các neuron của head."""
    with np.load(NPZ) as d:
        return [str(c) for c in d["chars"]]


def load_data(n_train, n_test, seed=0):
    """EMNIST đã trộn sẵn, vẫn đảo lại cho chắc; test giữ nguyên thứ tự để so được với CNN."""
    with np.load(NPZ) as d:
        rs = np.random.RandomState(seed)
        itr = rs.permutation(d["train_x"].shape[0])[:n_train]
        ite = np.arange(d["test_x"].shape[0])[:n_test]
        tr_x = d["train_x"][itr].astype(np.float32).reshape(-1, 28, 28) / 255.0
        tr_y = d["train_y"][itr].astype(np.int64)
        te_x = d["test_x"][ite].astype(np.float32).reshape(-1, 28, 28) / 255.0
        te_y = d["test_y"][ite].astype(np.int64)
    return (torch.tensor(tr_x), torch.tensor(tr_y),
            torch.tensor(te_x), torch.tensor(te_y))


def build(n_classes, d_model=D_MODEL_CHAR, n_layers=1):
    """Lưới 14x14 vì ăn ảnh gốc; pos khởi tạo ngẫu nhiên để token khác vị trí khác nhau."""
    model = A.TinyViT(d_model=d_model, n_layers=n_layers, side=A.SIDE, n_classes=n_classes)
    with torch.no_grad():
        model.pos.normal_(0, 0.02)
    return model


def save_ckpt(model, best, cfg, ckpt=CKPT):
    """cfg được lưu cùng weights để load_model() tự dựng lại đúng kiến trúc."""
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    torch.save({"state": {k: v.clone() for k, v in model.state_dict().items()},
                "acc": best, **cfg}, ckpt)


@torch.no_grad()
def accuracy(model, x, y, batch=1000):
    """Trả về (tỉ lệ đúng, dự đoán từng ảnh) — pred dùng lại cho ma trận nhầm lẫn."""
    pred = torch.cat([model(x[i:i + batch]).argmax(dim=1) for i in range(0, len(x), batch)])
    return float((pred == y).float().mean()), pred


def train_char(n_train=112800, n_test=18800, epochs=30, batch=128, lr=1e-3,
               augment=True, seed=0, quiet=False, save=True, ckpt=None,
               d_model=D_MODEL_CHAR, n_layers=1):
    """Mặc định = đúng bản đã commit (hết file npz, d_model=64, 45.231 tham số)."""
    ckpt = ckpt or CKPT
    chars = load_chars()
    cfg = dict(side=A.SIDE, n_classes=len(chars), d_model=d_model, n_layers=n_layers,
               n_train=n_train, epochs=epochs, augment=augment, chars=chars)
    tr_x, tr_y, te_x, te_y = load_data(n_train, n_test, seed)
    model = build(len(chars), d_model=d_model, n_layers=n_layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    best, best_epoch = -1.0, 0
    if not quiet:
        print("CharViT %dx%d token, %d lớp, %d ảnh train | d=%d layers=%d | %d tham số"
              % (A.SIDE, A.SIDE, len(chars), n_train, d_model, n_layers,
                 sum(p.numel() for p in model.parameters())), flush=True)

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_train)
        total = 0.0
        for start in range(0, n_train, batch):
            idx = perm[start:start + batch]
            opt.zero_grad()
            xb = A.jitter(tr_x[idx]) if augment else tr_x[idx]
            loss = F.cross_entropy(model(xb), tr_y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        acc, _ = accuracy(model, te_x, te_y)
        if acc > best:
            best, best_epoch = acc, epoch
            if save:
                save_ckpt(model, best, cfg, ckpt)   # lưu ngay khi tốt lên, chạy dở không mất weights
        if not quiet:
            print("epoch %2d  loss %.4f  test acc %.2f%%  (%d s)"
                  % (epoch, total / n_train, acc * 100, time.time() - t0), flush=True)

    if not quiet:
        print("tot nhat epoch %d: %.2f%% | %.0f s | luu %s"
              % (best_epoch, best * 100, time.time() - t0, ckpt), flush=True)
    return model, best


@torch.no_grad()
def baseline_cnn(n_test=18800):
    """Mốc so sánh: CharCNN của bạn (weights trong enhancement/emnist/weights/cnn.pt)."""
    mod = emnist_module("model")
    net, chars, acc = mod.load(os.path.join(EMNIST_DIR, "weights", "cnn.pt"))
    with np.load(NPZ) as d:
        x = torch.tensor(d["test_x"][:n_test].astype(np.float32).reshape(-1, 28, 28) / 255.0)
        y = torch.tensor(d["test_y"][:n_test])
    ok, _ = accuracy(net, x, y)
    return ok, acc * 100, chars


def report(model):
    """Toàn bộ những gì cần nói về một CharViT: accuracy, độ bền, ai nhầm ai, lớp nào tệ."""
    chars = load_chars()
    _, _, te_x, te_y = load_data(0, 18800)
    acc, pred = accuracy(model, te_x, te_y)
    print("CharViT tren 18800 anh test: %.2f%%" % (acc * 100))
    acc_j, _ = accuracy(model, A.jitter(te_x), te_y)
    print("   luc bi xoay/lechenh:              %.2f%%" % (acc_j * 100))
    ok_cnn, claimed, _ = baseline_cnn()
    print("   CharCNN cua ban (moc):            %.2f%%  (ckpt ghi %.2f%%)"
          % (ok_cnn * 100, claimed))
    y_np, p_np = te_y.numpy(), pred.numpy()
    conf = np.zeros((len(chars), len(chars)), dtype=np.int64)
    for t, p in zip(y_np, p_np):
        conf[t, p] += 1
    np.fill_diagonal(conf, 0)          # bỏ qua ô đúng, chỉ đếm các cặp nhầm lẫn
    pairs = sorted(((conf[i, j], i, j) for i in range(len(chars))
                    for j in range(len(chars))), reverse=True)[:8]
    print("   cap hay nham nhat: " + "  ".join(
        "%s->%s %d" % (chars[i], chars[j], n) for n, i, j in pairs))
    correct = y_np == p_np
    per = [(chars[i], 100.0 * correct[y_np == i].mean())
           for i in range(len(chars)) if (y_np == i).sum() > 0]
    print("   te nhat: " + "  ".join("%s %.0f%%" % w for w in sorted(per, key=lambda t: t[1])[:8]))


# toạ độ trên canvas 280x280: L/R = mép trái/phải, T/B = đỉnh/đáy, M = giữa
L, R, T, B, M = 90.0, 190.0, 50.0, 230.0, 140.0


def _ring(cx, cy, rx, ry, n=40):
    return _arc(cx, cy, rx, ry, 0, 360, n)


def _arc(cx, cy, rx, ry, a0, a1, n=24):
    """Cung tròn theo độ; y của canvas hướng xuống nên a=-90 là đỉnh, a=90 là đáy."""
    ts = np.linspace(a0, a1, n + 1) * np.pi / 180.0
    return [(cx + rx * np.cos(t), cy + ry * np.sin(t)) for t in ts]


# mỗi ký tự = danh sách nét thẳng (polyline), đúng kiểu chuột vẽ trong GUI
CHAR_SHAPES = [
    ("O", [_ring(M, M, 62, 78)]),
    ("D", [[(L, T), (L, B)], _arc(L, M, 62, 90, -90, 90)]),
    ("A", [[(L, B), (M, T), (R, B)], [(L + 18, M + 25), (R - 18, M + 25)]]),
    ("E", [[(R, T), (L, T), (L, B), (R, B)], [(L, M), (R - 25, M)]]),
    ("L", [[(L, T), (L, B), (R, B)]]),
    ("T", [[(L, T), (R, T)], [(M, T), (M, B)]]),
    ("X", [[(L, T), (R, B)], [(R, T), (L, B)]]),
    ("S", [[(R, T + 15), (L + 10, T), (L, M - 10), (R, M + 15), (R - 5, B - 15), (L + 5, B)]]),
    ("q", [_ring(M - 25, M - 25, 45, 45), [(R - 10, T), (M + 5, B)]]),
    ("2", [_arc(M, T + 45, 50, 40, 180, 360) + [(L, B), (R, B)]]),
    ("7", [[(L, T), (R, T), (L + 45, B)]]),
]


def render_char(strokes, radius=None):
    """Vẽ một ký tự bằng bút tròn trên canvas 280x280 rồi chuẩn hoá kiểu EMNIST."""
    prep = emnist_module("preprocess")
    radius = prep.BRUSH_R if radius is None else radius
    px = np.zeros((prep.CANVAS_PX, prep.CANVAS_PX), dtype=np.float32)
    br = prep.make_brush(radius)
    for pts in strokes:
        for i in range(len(pts) - 1):
            prep.draw_segment(px, br, *pts[i], *pts[i + 1])
    return prep.preprocess(px)


def measure_char_hand():
    """Ba model cùng nhìn một nét vẽ chuột: CharViT, CNN và MLP của bạn."""
    chars = load_chars()
    if not os.path.exists(CKPT):
        raise SystemExit("Chưa có weights CharViT. Chạy:  python demo_q6_attn/char_vit.py --train")
    vit = A.load_model(CKPT)
    mod = emnist_module("model")
    cnn, _, _ = mod.load(os.path.join(EMNIST_DIR, "weights", "cnn.pt"))
    mlp, _, _ = mod.load(os.path.join(EMNIST_DIR, "weights", "mlp.pt"))
    print("%-4s %-22s %-22s %-22s" % ("le", "CharViT (Q6 attention)", "CharCNN cua ban",
                                      "MLP cua ban"))
    hits = {k: 0 for k in ("vit", "cnn", "mlp")}
    for want, strokes in CHAR_SHAPES:
        img = render_char(strokes)
        x = torch.tensor(np.asarray(img, dtype=np.float32)[None])
        row = []
        for key, net in (("vit", vit), ("cnn", cnn), ("mlp", mlp)):
            with torch.no_grad():
                p = F.softmax(net(x), dim=1)[0]
            i = int(p.argmax())
            hits[key] += int(chars[i] == want)
            row.append("%s %5.1f%%" % (chars[i], p[i] * 100))
        print("%-4s %-22s %-22s %-22s" % (want, *row))
    n = len(CHAR_SHAPES)
    print("cong: CharViT %d/%d | CharCNN %d/%d | MLP %d/%d"
          % (hits["vit"], n, hits["cnn"], n, hits["mlp"], n))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ve-tay", action="store_true", dest="ve_tay")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-train", type=int, default=112800)
    ap.add_argument("--d-model", type=int, default=D_MODEL_CHAR, dest="d_model")
    ap.add_argument("--out", default=None, help="duong dan weights khac char_vit.pt")
    args = ap.parse_args()
    if args.train:
        train_char(n_train=args.n_train, epochs=args.epochs, ckpt=args.out,
                   d_model=args.d_model)
    if args.ve_tay:
        measure_char_hand()
    if args.check or not (args.train or args.ve_tay):
        if os.path.exists(CKPT):
            report(A.load_model(CKPT))
        else:
            print("Chua co weights. Chạy:  python demo_q6_attn/char_vit.py --train")
