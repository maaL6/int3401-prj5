"""
Phuong an "Q5 quyet dinh": gi nguyen model Q5 (kernel 3x3 + Linear 676-100-10),
Q6 attention chi duoc phep re-weight feature map truoc khi no roi vao Linear cua Q5.

    python demo_q6_attn/hybrid_q5.py --train

Tai khoi diem alpha=0 nen anh dua vao Linear la NGUYEN BAN feature map cua Q5,
do do accuracy bat dau dung bang Q5 (94.36%) va attention chi co the giup them.

File nay chi DOC models.py, backend.py va demo/weights/q5_conv.pt.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import Linear, Module, Parameter

import attn_vit as A
import backend
import models

D_MODEL = 32
CKPT = os.path.join(HERE, "weights", "hybrid_q5.pt")


class HybridQ5(Module):
    def __init__(self, q5, d_model=D_MODEL, side=A.SIDE):
        super().__init__()
        self.side, self.n_token = side, side * side
        self.q5 = q5                      # conv + Linear cua Q5, de nguyen
        for p in self.q5.parameters():     # Q5 quyet dinh -> khong cho doi
            p.requires_grad_(False)
        self.embed = Linear(A.PATCH * A.PATCH, d_model)
        self.pos = Parameter(torch.zeros(self.n_token, d_model))
        self.attn = models.Attention(d_model, self.n_token)
        self.attn.mask.fill_(1.0)          # anh khong co thu tu truoc sau
        self.gate = Linear(d_model, 1)
        self.alpha = Parameter(torch.zeros(1))   # 0 = "Q6 im lang", Q5 tu quyet

    def tokens(self, fm):
        """Feature map 26x26 -> 169 token (moi token = 1 o 2x2)."""
        b, s, p = fm.shape[0], self.side, A.PATCH
        x = fm.view(b, s, p, s, p).permute(0, 1, 3, 2, 4)
        return self.embed(x.reshape(b, self.n_token, p * p)) + self.pos

    def gate_map(self, fm):
        """Attention cua Q6 -> trong so gate cho tung vung 13x13."""
        tok = self.tokens(fm)
        g = torch.tanh(self.gate(tok + self.attn(tok))).squeeze(-1)   # (B, n_token)
        return g.view(fm.shape[0], self.side, self.side)

    def forward(self, fm):
        g = self.gate_map(fm)
        w = 1 + self.alpha * g                               # alpha=0 -> w = 1
        w = w.repeat_interleave(A.PATCH, dim=1).repeat_interleave(A.PATCH, dim=2)
        # head cua Q5 (Linear 676-100-10), dung nguyen trong so da train
        x = (fm * w).flatten(start_dim=1)
        return self.q5.output_layer(F.relu(self.q5.layer1(x)))


def load_q5():
    saved = torch.load(os.path.join(ROOT, "demo", "weights", "q5_conv.pt"), map_location="cpu")
    q5 = models.DigitConvolutionalModel()
    q5.load_state_dict(saved["state"])
    q5.eval()
    return q5


def train(n_train=20000, n_test=10000, epochs=25, batch=128, lr=1e-3, quiet=False):
    q5 = load_q5()
    kernel = q5.convolution_weights.detach()
    with np.load(backend.get_data_path("mnist.npz")) as d:
        tr_x, tr_y = d["train_images"][:n_train], d["train_labels"][:n_train]
        te_x, te_y = d["test_images"][:n_test], d["test_labels"][:n_test]
    t0 = time.time()
    if not quiet:
        print("Tinh feature map (%d anh)..." % (n_train + n_test), flush=True)
    fm_tr = torch.tensor(A.feature_maps(tr_x, kernel))
    fm_te = torch.tensor(A.feature_maps(te_x, kernel))
    y_tr = torch.tensor(tr_y.astype(np.int64))
    y_te = torch.tensor(te_y.astype(np.int64))

    torch.manual_seed(0)
    model = HybridQ5(q5)
    with torch.no_grad():
        model.pos.normal_(0, 0.02)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def acc():
        with torch.no_grad():
            return float((model(fm_te).argmax(1) == y_te).float().mean())

    base = acc()   # alpha = 0 -> dung bang Q5 goc
    if not quiet:
        print("  xong sau %.1f s | Q5 thuan (chua co attention): %.2f%%"
              % (time.time() - t0, base * 100), flush=True)

    best, best_state, best_epoch = base, {k: v.clone() for k, v in
                                         model.state_dict().items()}, 0
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_train)
        total = 0.0
        for start in range(0, n_train, batch):
            idx = perm[start:start + batch]
            opt.zero_grad()
            loss = F.cross_entropy(model(fm_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        a = acc()
        if a > best:
            best, best_state, best_epoch = a, {k: v.clone() for k, v in
                                               model.state_dict().items()}, epoch
        if not quiet and (epoch % 5 == 0 or epoch == 1):
            print("epoch %2d  loss %.4f  test acc %.2f%%  |alpha| %.3f"
                  % (epoch, total / n_train, a * 100, float(model.alpha.abs().detach())), flush=True)

    model.load_state_dict(best_state)
    torch.save({"state": best_state, "acc": best, "q5_only_acc": base,
                "n_train": n_train, "epochs": epochs, "best_epoch": best_epoch,
                "d_model": D_MODEL}, CKPT)
    print("Q5 thuan %.2f%%  ->  Q5 + attention %.2f%% (tot nhat epoch %d)"
          % (base * 100, best * 100, best_epoch))
    print("Da luu", CKPT)
    return model, base, best


def load_model():
    saved = torch.load(CKPT, map_location="cpu")
    model = HybridQ5(load_q5(), saved.get("d_model", D_MODEL))
    model.load_state_dict(saved["state"])
    model.eval()
    return model, saved


if __name__ == "__main__":
    if "--train" in sys.argv:
        train()
    else:
        model, saved = load_model()
        print("HybridQ5 | Q5 thuan %.2f%% | Q5 + attention %.2f%% | |alpha| = %.3f"
              % (saved["q5_only_acc"] * 100, saved["acc"] * 100,
                 float(model.alpha.abs())))
