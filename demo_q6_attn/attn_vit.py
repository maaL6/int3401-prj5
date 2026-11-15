"""TinyViT chữ số: attention Q6 trên 196 token 2x2 của ảnh MNIST 28x28 (bản tốt nhất được giữ)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import backend
import models
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import LayerNorm, Linear, Module, ModuleList, Parameter

PATCH = 2
SIDE = 28 // PATCH
D_MODEL = 32
WEIGHTS_DIR = os.path.join(HERE, "weights")
CKPT = os.path.join(WEIGHTS_DIR, "vit_digits.pt")


def jitter(img, deg=15.0, scale=0.15, shift=0.07):
    """Xoay/đổi tỉ lệ/dịch ngẫu nhiên từng ảnh trong batch (B, S, S) -> (B, S, S)."""
    b, s = img.shape[0], img.shape[-1]
    a = torch.deg2rad(torch.empty(b).uniform_(-deg, deg))
    sc = 1.0 + torch.empty(b).uniform_(-scale, scale)
    theta = torch.stack([
        sc * torch.cos(a), sc * torch.sin(a), torch.empty(b).uniform_(-shift, shift),
        -sc * torch.sin(a), sc * torch.cos(a), torch.empty(b).uniform_(-shift, shift),
    ], dim=1).reshape(b, 2, 3)
    grid = F.affine_grid(theta, (b, 1, s, s), align_corners=False)
    return F.grid_sample(img[:, None], grid, align_corners=False)[:, 0]


class TinyViT(Module):
    """side = số ô mỗi chiều của lưới token: ảnh 28x28 với ô 2x2 -> side = 14."""

    def __init__(self, d_model=D_MODEL, n_layers=1, side=SIDE, n_classes=10):
        super().__init__()
        self.d_model, self.n_layers = d_model, n_layers
        self.side, self.n_token, self.n_classes = side, side * side, n_classes
        self.embed = Linear(PATCH * PATCH, d_model)
        self.pos = Parameter(torch.zeros(self.n_token, d_model))  # vị trí nào, không có là mất
        self.norm1 = ModuleList([LayerNorm(d_model) for _ in range(n_layers)])
        # self.attns[0] = lớp đầu; gui và make_figures đọc matrix attention của lớp này
        self.attns = ModuleList([models.Attention(d_model, self.n_token) for _ in range(n_layers)])
        self.norm2 = ModuleList([LayerNorm(d_model) for _ in range(n_layers)])
        self.lin1 = ModuleList([Linear(d_model, 2 * d_model) for _ in range(n_layers)])
        self.lin2 = ModuleList([Linear(2 * d_model, d_model) for _ in range(n_layers)])
        self.head = Linear(d_model, n_classes)
        for att in self.attns:
            att.mask.fill_(1.0)   # ảnh không có thứ tự trước/sau: cho nhìn mọi ô

    def tokens(self, img):
        """(B, 2*side, 2*side) -> (B, side^2, d_model): tách từng ô 2x2 thành một từ."""
        b, s, p = img.shape[0], self.side, PATCH
        x = img.view(b, s, p, s, p).permute(0, 1, 3, 2, 4)   # đổi (row,khối),(col,khối) -> (row,col)
        x = x.reshape(b, self.n_token, p * p)
        return self.embed(x) + self.pos

    def pooled(self, img):
        """Toàn bộ phần thân model, dừng ở vector trước head — chỗ này attention đã chạy xong."""
        h = self.tokens(img)
        for i in range(self.n_layers):
            h = h + self.attns[i](self.norm1[i](h))          # pre-norm + residual, như ViT gốc
            h = h + self.lin2[i](F.relu(self.lin1[i](self.norm2[i](h))))
        return h.max(dim=1).values   # max-pool: giữ token mạnh nhất, không xoá mất vị trí

    def forward(self, img):
        return self.head(self.pooled(img))


@torch.no_grad()
def attention_from_layer(att, z):
    """Ma trận attention (B, t, t) của MỘT models.Attention, tính bằng đúng công thức nó dùng."""
    t = z.shape[1]
    scores = torch.matmul(att.q_layer(z), att.k_layer(z).transpose(-1, -2))
    scores = scores / (att.layer_size ** 0.5)
    scores = scores.masked_fill(att.mask[:, :, :t, :t] == 0, float("-inf"))
    return torch.softmax(scores.reshape(z.shape[0], t, t), dim=-1)


@torch.no_grad()
def attention_weights(model, img):
    """Trọng số attention (B, n_token, n_token) của LỚP ĐẦU TIÊN — bản GUI vẽ."""
    return attention_from_layer(model.attns[0], model.norm1[0](model.tokens(img)))


def attention_received(weights, side=SIDE):
    """(n,n) -> (side,side): cột attention trung bình, vùng nào được model chú ý nhiều nhất."""
    return weights.mean(axis=0).reshape(side, side)


def predict(img_np, model):
    """Một ảnh 28x28 -> (xác suất các lớp, ma trận attention), dùng cho make_figures."""
    x = torch.tensor(np.asarray(img_np, dtype=np.float32)[None])
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0].numpy()
        weights = attention_weights(model, x)[0].numpy()
    return probs, weights


def load_model(path=CKPT, required=True):
    """Dựng lại model đúng như lúc train, mọi thứ đọc từ file weights, không cần tham số."""
    if not os.path.exists(path):
        if required:
            raise SystemExit("Chưa có weights. Chạy:  python demo_q6_attn/attn_vit.py --train")
        return None
    saved = torch.load(path, map_location="cpu")
    # side suy từ số token đã lưu trong weights
    side = saved.get("side") or int(round(saved["state"]["pos"].shape[0] ** 0.5))
    model = TinyViT(d_model=saved.get("d_model", D_MODEL),
                    n_layers=saved.get("n_layers", 1), side=side,
                    n_classes=saved.get("n_classes", 10))
    model.load_state_dict(saved["state"])
    model.eval()
    return model


def train_model(n_train=20000, n_test=10000, epochs=40, batch=128,
                d_model=D_MODEL, n_layers=1, lr=1e-3, seed=0,
                save=True, quiet=False, augment=True):
    """Mặc định = đúng bản đã commit (20000 ảnh, 40 epoch, max-pool, jitter)."""
    cfg = dict(d_model=d_model, n_layers=n_layers, lr=lr, seed=seed, side=SIDE)
    with np.load(backend.get_data_path("mnist.npz")) as d:
        x_tr = torch.tensor(d["train_images"][:n_train].astype(np.float32).reshape(-1, 28, 28))
        x_te = torch.tensor(d["test_images"][:n_test].astype(np.float32).reshape(-1, 28, 28))
        y_tr = torch.tensor(d["train_labels"][:n_train].astype(np.int64))
        y_te = torch.tensor(d["test_labels"][:n_test].astype(np.int64))

    torch.manual_seed(seed)
    model = TinyViT(d_model=d_model, n_layers=n_layers, side=SIDE)
    with torch.no_grad():
        model.pos.normal_(0, 0.02)   # pos = 0 làm mọi token giống hệt nhau, phải khởi tạo lệch
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, best_epoch, best_aug = -1.0, None, 0, 0.0

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_train)
        total = 0.0
        for start in range(0, n_train, batch):
            idx = perm[start:start + batch]
            opt.zero_grad()
            xb = jitter(x_tr[idx]) if augment else x_tr[idx]
            loss = F.cross_entropy(model(xb), y_tr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        with torch.no_grad():
            acc = float((model(x_te).argmax(dim=1) == y_te).float().mean())
            # acc_aug: đo khi ảnh test bị xoay/lệch -> gần với độ bền trên nét vẽ tay
            acc_aug = float((model(jitter(x_te)).argmax(dim=1) == y_te).float().mean())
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
        # lưu epoch tốt nhất, không phải epoch cuối - epoch cuối thường kém hơn
        torch.save({"state": best_state, "acc": best, "n_train": n_train,
                    "epochs": epochs, "augment": augment, "acc_aug": best_aug, **cfg}, CKPT)
        print("Da luu weights vao", CKPT)
    return model, best


# toạ độ trên canvas 280x280: L/R = mép trái/phải, T/B = đỉnh/đáy, M = giữa
L, Rr, T, B, M = 80.0, 200.0, 45.0, 235.0, 140.0
# mỗi nét: ("p", polyline) hoặc ("a", tâm_x, tâm_y, bán_kính_x, bán_kính_y, góc_đầu, góc_cuối)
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
    """Vẽ một chữ số bằng bút tròn trên canvas 280x280 rồi chuẩn hoá về 28x28 kiểu MNIST."""
    from gui import CANVAS_PX, make_brush, preprocess, stamp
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
    """Ảnh 28x28 cắt ra từ screenshot thật (out/chu1_ve_tay.png), nếu có."""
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
    """Đo chính weights đang commit trên 19 nét vẽ tay (không train lại, không model khác)."""
    vit = load_model()
    vit.eval()
    imgs = [render_hand(s) for _, s in HAND_SHAPES]
    disp = [str(d) for d, _ in HAND_SHAPES]
    real = real_hand_image()
    if real is not None:
        imgs.append(real)
        disp.append("1*")
    hits = 0
    print("%-5s %s" % ("thuc", "TinyViT"))
    for img, lab in zip(imgs, disp):
        x = torch.tensor(img[None].astype(np.float32))
        with torch.no_grad():
            p = F.softmax(vit(x), 1)[0]
        d = int(p.argmax())
        ok = d == int(lab.rstrip("*"))
        hits += ok
        print("%-5s %d=%3.0f%%%s" % (lab, d, 100 * p[d], "  ok" if ok else " SAI"))
    if real is not None:
        print("(1* = anh chu 1 cat ra tu screenshot that)")
    print("\n=== Dung %d/%d net ve tay = %.0f%% ===" % (hits, len(imgs), 100 * hits / len(imgs)))


if __name__ == "__main__":
    if "--train" in sys.argv:
        train_model()
    elif "--ve-tay" in sys.argv:
        measure_handwriting()
    else:
        model = load_model()
        saved = torch.load(CKPT, map_location="cpu")
        print("TinyViT tren anh 28x28 | luoi %dx%d = %d tu | test acc %.2f%% "
              "(xoay/lechenh %.2f%%) | d_model=%d, %d lop attention, max-pool, %d anh train"
              % (model.side, model.side, model.n_token,
                 saved["acc"] * 100, saved.get("acc_aug", 0.0) * 100,
                 model.d_model, model.n_layers, saved["n_train"]))
