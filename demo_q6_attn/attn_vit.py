"""
Mini Vision Transformer chay tren feature map 26x26 cua Q5.

Moi o 2x2 pixel cua feature map duoc coi nhu MOT TU. Attention cua Q6 quyet dinh
khi phan lo chu so, model "nhin" vung net nao nhieu nhat.

    python demo_q6_attn/attn_vit.py --train    # train (~1 phut) va luu vao demo_q6_attn/weights/
    python demo_q6_attn/attn_vit.py            # kiem tra accuracy hien tai

File nay chi DOC models.py, backend.py va demo/weights/q5_conv.pt; khong ghi ra ngoai thu muc nay.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import Linear, LayerNorm, Module, ModuleList, Parameter

import backend
import models

PATCH = 2
SIDE = 26 // PATCH          # luoi token tren feature map 26x26 cua Q5
IMG_SIDE = 28 // PATCH       # luoi token tren anh goc 28x28 (khong qua Q5)
N_TOKEN = SIDE * SIDE
D_MODEL = 32
WEIGHTS_DIR = os.path.join(HERE, "weights")
CKPT = os.path.join(WEIGHTS_DIR, "tiny_vit.pt")
RAW_CKPT = os.path.join(WEIGHTS_DIR, "tiny_vit_raw.pt")


def load_q5_kernel():
    saved = torch.load(os.path.join(ROOT, "demo", "weights", "q5_conv.pt"), map_location="cpu")
    q5 = models.DigitConvolutionalModel()
    q5.load_state_dict(saved["state"])
    return q5.convolution_weights.detach()


def feature_maps(images, kernel):
    out = np.zeros((len(images), 26, 26), dtype=np.float32)
    with torch.no_grad():
        for i, img in enumerate(images):
            out[i] = convolve_one(np.asarray(img, dtype=np.float32).reshape(28, 28), kernel)
    return out


def convolve_one(img28, kernel):
    """Tich chap 3x3 cua Q5 tren mot anh 28x28 -> mang 26x26."""
    with torch.no_grad():
        x = torch.tensor(np.asarray(img28, dtype=np.float32).reshape(28, 28))
        return models.Convolve(x, kernel).numpy()


def jitter(fm, deg=15.0, scale=0.15, shift=0.07):
    """Xoay/doi ty le/dich ngau nhien ban do 2 chieu (feature map 26x26 hoac anh 28x28)."""
    b, s = fm.shape[0], fm.shape[-1]
    a = torch.deg2rad(torch.empty(b).uniform_(-deg, deg))
    sc = 1.0 + torch.empty(b).uniform_(-scale, scale)
    theta = torch.stack([
        sc * torch.cos(a), sc * torch.sin(a), torch.empty(b).uniform_(-shift, shift),
        -sc * torch.sin(a), sc * torch.cos(a), torch.empty(b).uniform_(-shift, shift),
    ], dim=1).reshape(b, 2, 3)
    grid = F.affine_grid(theta, (b, 1, s, s), align_corners=False)
    return F.grid_sample(fm[:, None], grid, align_corners=False)[:, 0]


class TinyViT(Module):
    """side = so o moi chieu cua luoi token: 13 tren feature map Q5, 14 tren anh goc."""

    def __init__(self, causal=False, d_model=D_MODEL, n_layers=1, mlp_ratio=2, pool="mean",
                 side=SIDE, n_classes=10):
        super().__init__()
        self.d_model, self.n_layers, self.mlp_ratio, self.pool = d_model, n_layers, mlp_ratio, pool
        self.side, self.n_token, self.n_classes = side, side * side, n_classes
        self.embed = Linear(PATCH * PATCH, d_model)
        self.pos = Parameter(torch.zeros(self.n_token, d_model))
        self.norm1 = ModuleList([LayerNorm(d_model) for _ in range(n_layers)])
        # self.attns[0] = lớp đầu; gui và make_figures đọc hang attention cua lop nay
        self.attns = ModuleList([models.Attention(d_model, self.n_token) for _ in range(n_layers)])
        self.norm2 = ModuleList([LayerNorm(d_model) for _ in range(n_layers)])
        self.lin1 = ModuleList([Linear(d_model, mlp_ratio * d_model) for _ in range(n_layers)])
        self.lin2 = ModuleList([Linear(mlp_ratio * d_model, d_model) for _ in range(n_layers)])
        # mean: trung binh token (mat vi tri); max: giu "co token nao manh khong"; meanmax: ca hai
        self.head = Linear(d_model * (2 if pool == "meanmax" else 1), n_classes)
        self.causal = causal
        if not causal:
            for att in self.attns:
                att.mask.fill_(1.0)

    def tokens(self, fm):
        b, s, p = fm.shape[0], self.side, PATCH
        x = fm.view(b, s, p, s, p).permute(0, 1, 3, 2, 4)
        x = x.reshape(b, self.n_token, p * p)
        return self.embed(x) + self.pos

    def pooled(self, fm):
        h = self.tokens(fm)
        for i in range(self.n_layers):
            h = h + self.attns[i](self.norm1[i](h))
            h = h + self.lin2[i](F.relu(self.lin1[i](self.norm2[i](h))))
        if self.pool == "max":
            return h.max(dim=1).values
        if self.pool == "meanmax":
            return torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=1)
        return h.mean(dim=1)

    def forward(self, fm):
        return self.head(self.pooled(fm))


@torch.no_grad()
def attention_from_layer(att, z):
    """Ma tran attention (B, t, t) cua MOT models.Attention, tinh bang dung cong thuc no."""
    t = z.shape[1]
    scores = torch.matmul(att.q_layer(z), att.k_layer(z).transpose(-1, -2))
    scores = scores / (att.layer_size ** 0.5)
    scores = scores.masked_fill(att.mask[:, :, :t, :t] == 0, float("-inf"))
    return torch.softmax(scores.reshape(z.shape[0], t, t), dim=-1)


@torch.no_grad()
def attention_weights(model, fm):
    """Trong so attention (B, n_token, n_token) cua LOP dau tien."""
    return attention_from_layer(model.attns[0], model.norm1[0](model.tokens(fm)))


def attention_received(weights, side=SIDE):
    """(n,n) -> (side,side): vung nao duoc model nhieu su chu y nhat."""
    return weights.mean(axis=0).reshape(side, side)


def predict(fm_np, model):
    x = torch.tensor(np.asarray(fm_np, dtype=np.float32)[None])
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0].numpy()
        weights = attention_weights(model, x)[0].numpy()
    return probs, weights


def load_model(path=CKPT, required=True):
    if not os.path.exists(path):
        if required:
            raise SystemExit("Chưa có weights. Chạy:  python demo_q6_attn/attn_vit.py --train")
        return None
    saved = torch.load(path, map_location="cpu")
    # luoi token suy ra tu so token da luu: 169 -> 13 (feature map), 196 -> 14 (anh goc)
    side = saved.get("side") or int(round(saved["state"]["pos"].shape[0] ** 0.5))
    model = TinyViT(causal=saved.get("causal", False), d_model=saved.get("d_model", D_MODEL),
                    n_layers=saved.get("n_layers", 1), mlp_ratio=saved.get("mlp_ratio", 2),
                    pool=saved.get("pool", "mean"), side=side,
                    n_classes=saved.get("n_classes", 10))
    model.load_state_dict(saved["state"])
    model.eval()
    return model


def train_model(n_train=8000, n_test=2000, epochs=40, batch=128, causal=False,
                d_model=D_MODEL, n_layers=1, mlp_ratio=2, pool="mean", lr=1e-3, seed=0,
                save=True, quiet=False, wd=0.0, smoothing=0.0, cosine=False, augment=False,
                src="fm", ckpt=None):
    """src="fm": an feature map 26x26 cua Q5 (luoi 13x13).
    src="image": an thang anh 28x28, khong qua Q5 (luoi 14x14)."""
    side = SIDE if src == "fm" else IMG_SIDE
    ckpt = ckpt or (CKPT if src == "fm" else RAW_CKPT)
    cfg = dict(d_model=d_model, n_layers=n_layers, mlp_ratio=mlp_ratio, pool=pool,
               lr=lr, seed=seed, side=side, src=src)
    kernel = load_q5_kernel()
    with np.load(backend.get_data_path("mnist.npz")) as d:
        tr_x, tr_y = d["train_images"][:n_train], d["train_labels"][:n_train]
        te_x, te_y = d["test_images"][:n_test], d["test_labels"][:n_test]

    t0 = time.time()
    if src == "fm":
        if not quiet:
            print("Dang tinh feature map 26x26 bang Convolve cua Q5 (%d anh)..."
                  % (n_train + n_test), flush=True)
        fm_tr = torch.tensor(feature_maps(tr_x, kernel))
        fm_te = torch.tensor(feature_maps(te_x, kernel))
        if not quiet:
            print("  xong sau %.1f s" % (time.time() - t0), flush=True)
    else:
        fm_tr = torch.tensor(tr_x.astype(np.float32).reshape(-1, 28, 28))
        fm_te = torch.tensor(te_x.astype(np.float32).reshape(-1, 28, 28))
    y_tr = torch.tensor(tr_y.astype(np.int64))
    y_te = torch.tensor(te_y.astype(np.int64))

    torch.manual_seed(seed)
    model = TinyViT(causal=causal, d_model=d_model, n_layers=n_layers,
                    mlp_ratio=mlp_ratio, pool=pool, side=side)
    with torch.no_grad():
        model.pos.normal_(0, 0.02)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((n_train + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps) if cosine else None
    best, best_state, best_epoch, best_aug = -1.0, None, 0, 0.0

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_train)
        total = 0.0
        for start in range(0, n_train, batch):
            idx = perm[start:start + batch]
            opt.zero_grad()
            xb = jitter(fm_tr[idx]) if augment else fm_tr[idx]
            loss = F.cross_entropy(model(xb), y_tr[idx], label_smoothing=smoothing)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            total += loss.item() * len(idx)
        with torch.no_grad():
            acc = float((model(fm_te).argmax(dim=1) == y_te).float().mean())
            # acc_aug: do khi bi xoay/lechenh -> gan voi do robust voi net ve tay
            acc_aug = float((model(jitter(fm_te)).argmax(dim=1) == y_te).float().mean())
        if acc > best:
            best, best_state, best_epoch = acc, {k: v.clone() for k, v in
                                                 model.state_dict().items()}, epoch
            best_aug = acc_aug
        if not quiet and (epoch % 5 == 0 or epoch == 1):
            print("epoch %2d  loss %.4f  test acc %.2f%%  (xoay/lechenh %.2f%%)"
                  % (epoch, total / n_train, acc * 100, acc_aug * 100), flush=True)

    if not quiet:
        print("tot nhat epoch %d: %.2f%% (epoch cuoi: %.2f%%) | luc bi xoay/lechenh: %.2f%%"
              % (best_epoch, best * 100, acc * 100, best_aug * 100))
    if save:
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        torch.save({"state": best_state, "acc": best, "causal": causal, "n_train": n_train,
                    "epochs": epochs, "kernel": kernel, "augment": augment,
                    "acc_aug": best_aug, **cfg}, ckpt)
        print("Da luu weights vao", ckpt)
    return model, best


# --------------------------------------------------------------------------- #
# Do do robust tren NET VE TAY (khong phai anh MNIST):  python demo_q6_attn/attn_vit.py --ve-tay
# --------------------------------------------------------------------------- #
L, Rr, T, B, M = 80.0, 200.0, 45.0, 235.0, 140.0
HAND_SHAPES = [
    (1, [("p", [(M + 15, T), (M - 5, B)])]),
    (1, [("p", [(M + 20, T), (M + 5, B)]), ("p", [(M + 20, T), (L + 10, M - 10)])]),
    (1, [("p", [(M + 25, T), (M - 15, B)]), ("p", [(M + 25, T), (L, M - 35)])]),
    (1, [("p", [(M + 20, T), (M + 5, B)]), ("p", [(M + 20, T), (L, T + 40)]),
         ("p", [(L + 30, B), (Rr - 30, B)])]),
    (7, [("p", [(L + 15, T), (Rr - 15, T)]), ("p", [(Rr - 25, T), (M - 30, B)])]),
    (7, [("p", [(L + 10, T + 10), (Rr - 10, T)]), ("p", [(Rr - 20, T), (L + 60, B)])]),
    (4, [("p", [(Rr - 20, T), (L + 15, M + 45)]), ("p", [(L + 5, M + 45), (Rr, M + 45)]),
         ("p", [(Rr - 45, T), (Rr - 55, B)])]),
    (4, [("p", [(Rr - 30, T), (L + 15, M + 40)]), ("p", [(L + 10, M + 40), (Rr, M + 40)]),
         ("p", [(Rr - 30, T - 10), (Rr - 40, B)])]),
    (0, [("a", M, M, 60, 95, 0, 2 * np.pi)]),
    (0, [("a", M, M, 45, 95, 0, 2 * np.pi)]),
    (8, [("a", M, T + 48, 45, 45, 0, 2 * np.pi), ("a", M, B - 52, 55, 55, 0, 2 * np.pi)]),
    (2, [("a", M, T + 50, 55, 50, np.pi, 2.35 * np.pi), ("p", [(L + 8, B), (Rr - 8, B)])]),
    (3, [("a", M - 10, T + 48, 48, 45, -0.4, 1.35 * np.pi),
         ("a", M - 10, B - 50, 52, 48, -0.4, 1.35 * np.pi)]),
    (5, [("p", [(Rr - 20, T), (L + 25, T)]), ("p", [(L + 25, T), (L + 20, M - 5)]),
         ("a", M - 5, B - 55, 55, 52, 1.15 * np.pi, 0.35 * np.pi)]),
    (6, [("p", [(Rr - 30, T), (L + 25, B - 55)]), ("a", M - 5, B - 52, 50, 50, 0, 2 * np.pi)]),
    (9, [("a", M, T + 50, 50, 48, 0, 2 * np.pi), ("p", [(Rr - 12, T + 40), (M + 10, B)])]),
    (9, [("a", M - 10, T + 50, 48, 46, 0, 2 * np.pi), ("p", [(M + 30, T + 30), (M - 5, B)])]),
    (6, [("a", M, B - 55, 52, 50, 0, 2 * np.pi), ("p", [(Rr - 15, B - 90), (L + 20, T)])]),
]


def render_hand(strokes, radius=11):
    """Ve mot chu so bang but tron tren canvas 280x280 roi chuan hoa ve 28x28 kieu MNIST."""
    from gui import stamp, make_brush, preprocess, CANVAS_PX
    px = np.zeros((CANVAS_PX, CANVAS_PX), dtype=np.float32)
    br = make_brush(radius)
    for kind, *arg in strokes:
        if kind == "a":
            cx, cy, rx, ry, a0, a1 = arg
            pts = [(cx + rx * np.cos(t), cy + ry * np.sin(t))
                   for t in np.linspace(a0, a1, 28)]
        else:
            pts = arg[0]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            n = int(max(abs(x1 - x0), abs(y1 - y0)))
            for i in range(n + 1):
                stamp(px, br, x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n)
    return preprocess(px)


def real_hand_image():
    """Anh 28x28 lay ra tu screenshot that (out/chu1_ve_tay.png), neu co."""
    path = os.path.join(HERE, "out", "chu1_ve_tay.png")
    if not os.path.exists(path):
        return None
    try:
        from PIL import Image
    except ImportError:
        return None
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return 1.0 - g.reshape(28, 10, 28, 10).mean(axis=(1, 3)) / 255.0


def measure_handwriting():
    """So sanh 5 model tren cung mot bo net ve tay."""
    import hybrid_q5 as H
    kernel = load_q5_kernel()
    q3 = models.DigitClassificationModel()
    q3.load_state_dict(torch.load(os.path.join(ROOT, "demo", "weights", "q3_mlp.pt"),
                                  map_location="cpu")["state"])
    q5 = models.DigitConvolutionalModel()
    q5.load_state_dict(torch.load(os.path.join(ROOT, "demo", "weights", "q5_conv.pt"),
                                  map_location="cpu")["state"])
    hyb, _ = H.load_model()
    vit = load_model()
    raw = load_model(RAW_CKPT, required=False)
    for mm in (q3, q5):
        mm.eval()

    imgs = [render_hand(s) for _, s in HAND_SHAPES]
    disp = [str(d) for d, _ in HAND_SHAPES]
    real = real_hand_image()
    if real is not None:
        imgs.append(real)
        disp.append("1*")
    keys = ["Q3", "Q5", "ViT", "hyb"] + (["anh"] if raw is not None else [])
    hits = {k: 0 for k in keys}
    print("%-5s %s" % ("thuc", " ".join("%-15s" % k for k in keys)))
    for img, lab in zip(imgs, disp):
        f1 = torch.tensor(convolve_one(img, kernel)[None])
        i1 = torch.tensor(img.reshape(1, 784).astype(np.float32))
        with torch.no_grad():
            outs = {"Q3": F.softmax(q3(i1), 1)[0], "Q5": F.softmax(q5(i1), 1)[0],
                    "ViT": F.softmax(vit(f1), 1)[0], "hyb": F.softmax(hyb(f1), 1)[0]}
            if raw is not None:
                outs["anh"] = F.softmax(raw(torch.tensor(img[None])), 1)[0]
        cells = []
        for k in keys:
            p, d = outs[k], int(outs[k].argmax())
            ok = d == int(lab.rstrip("*"))
            hits[k] += ok
            cells.append("%d=%3.0f%%%s" % (d, 100 * p[d], "  ok" if ok else " SAI"))
        print("%-5s %s" % (lab, " ".join(cells)))
    if real is not None:
        print("(1* = anh chu 1 cat ra tu screenshot that)")
    print("\n=== Dung tren %d net ve tay ===" % len(imgs))
    for k in keys:
        print("  %-4s %2d/%d = %.0f%%" % (k, hits[k], len(imgs), 100 * hits[k] / len(imgs)))


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_model(n_train=20000, n_test=10000, epochs=40, pool="max", augment=True)
    elif "--train-anh" in sys.argv:
        train_model(n_train=20000, n_test=10000, epochs=40, pool="max", augment=True,
                    src="image")
    elif "--ve-tay" in sys.argv:
        measure_handwriting()
    else:
        model = load_model()
        saved = torch.load(CKPT, map_location="cpu")
        print("TinyViT tren feature map Q5 | test acc %.2f%% (xoay/lechenh %.2f%%) | "
              "d_model=%d, %d lop attention, pool=%s, %d anh train | %s"
              % (saved["acc"] * 100, saved.get("acc_aug", 0.0) * 100,
                 model.d_model, model.n_layers, model.pool, saved["n_train"],
                 "causal (chi nhin qua khu)" if model.causal else "attention 2 chieu"))
        if os.path.exists(RAW_CKPT):
            raw = load_model(RAW_CKPT)
            r = torch.load(RAW_CKPT, map_location="cpu")
            print("TinyViT an anh goc (khong qua Q5) | test acc %.2f%% (xoay/lechenh %.2f%%) | "
                  "luoi %dx%d = %d tu"
                  % (r["acc"] * 100, r.get("acc_aug", 0.0) * 100, raw.side, raw.side,
                     raw.n_token))
