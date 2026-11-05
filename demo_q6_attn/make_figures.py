"""
In PNG cho slide: mot chu so -> feature map Q5 -> attention cua Q6 cho biet vung nao duoc nhin.

    python demo_q6_attn/make_figures.py

Anh luu vao demo_q6_attn/out/.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import backend
import attn_vit as A

OUT = os.path.join(HERE, "out")
DIGITS = [0, 1, 3, 5, 8]


def pick_test_images(want, model, kernel, scan=1000):
    """Chon anh ma model doan DUNG va tu tin nhat cho tung chu so."""
    with np.load(backend.get_data_path("mnist.npz")) as d:
        imgs, labs = d["test_images"][:scan], d["test_labels"][:scan]
    rows = []
    for digit in want:
        idx = np.where(labs == digit)[0]
        fm = torch.tensor(A.feature_maps(imgs[idx], kernel))
        with torch.no_grad():
            conf = torch.softmax(model(fm), 1).numpy()[np.arange(len(idx)), digit]
        best = idx[int(np.argmax(conf))]
        rows.append((digit, imgs[best].reshape(28, 28), float(conf.max())))
    return rows


def overlay(ax, img, recv, keep=0.5):
    """Vung attention cao nhat (50%) to mau nhat quan theo hang thu, con lai trong suot."""
    ax.imshow(img, cmap="gray_r", aspect="equal")
    rank = np.argsort(np.argsort(recv.ravel())).reshape(recv.shape)
    pct = rank / float(recv.size - 1)
    norm = np.clip((pct - (1.0 - keep)) / keep, 0.0, 1.0)
    rgba = matplotlib.colormaps["YlOrRd"](0.25 + 0.75 * norm)
    rgba[..., 3] = 0.85 * norm ** 0.8
    up = np.repeat(np.repeat(rgba, 2, axis=0), 2, axis=1)
    up = np.pad(up, ((1, 1), (1, 1), (0, 0)))  # feature map 26x26 nam giua anh 28x28
    ax.imshow(up, aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])


def main():
    model = A.load_model()
    saved = torch.load(A.CKPT, map_location="cpu")
    kernel, acc = saved["kernel"], saved["acc"]
    os.makedirs(OUT, exist_ok=True)

    rows = pick_test_images(DIGITS, model, kernel)
    cols = ["anh 28x28", "feature map Q5 (26x26)", "50% vung attention nhin nhieu nhat"]
    fig, axes = plt.subplots(len(rows), 3, figsize=(8.5, 2.1 * len(rows)))
    for r, (digit, img, conf) in enumerate(rows):
        fm = A.convolve_one(img, kernel)
        probs, weights = A.predict(fm, model)
        recv = A.attention_received(weights)
        axes[r][0].imshow(img, cmap="gray_r", aspect="equal")
        axes[r][1].imshow(fm, cmap="magma", aspect="equal")
        overlay(axes[r][2], img, recv)
        for c in range(3):
            axes[r][c].set_xticks([]); axes[r][c].set_yticks([])
            if r == 0:
                axes[r][c].set_title(cols[c], fontsize=10)
        axes[r][2].set_xlabel("chu %d | doan dung, tu tin %.0f%%" % (digit, conf * 100), fontsize=9)

    fig.suptitle("Q5 tich chap + Q6 attention | TinyViT test acc %.1f%%" % (acc * 100), fontsize=12)
    fig.text(0.5, 0.015,
             "O do roc o goc phai tren = \"attention sink\": o trang ma moi o khac deu nhin vao, "
             "can tru di khi doc ban do attention.",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=[0, 0.045, 1, 0.96])
    path = os.path.join(OUT, "attention_vung.png")
    fig.savefig(path, dpi=180)
    print("Da luu", path)

    digit, img, conf = rows[-1]
    fm = A.convolve_one(img, kernel)
    probs, weights = A.predict(fm, model)
    # chon o co cai "nhin" manh nhat (ngoai duong cheo) de hinh co chuyen de ke
    off = weights.copy()
    np.fill_diagonal(off, 0.0)
    q = int(np.argmax(off.max(axis=1)))
    j = int(np.argmax(off[q]))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
    box = lambda patch: ((patch % A.SIDE) * 2 + 0.5, (patch // A.SIDE) * 2 + 0.5)
    axes[0].imshow(img, cmap="gray_r", aspect="equal")
    for idx, color, label in ((q, "cyan", "o Q"), (j, "red", "o tro")):
        x, y = box(idx)
        axes[0].add_patch(matplotlib.patches.Rectangle((x, y), 2, 2, fill=False,
                                                      edgecolor=color, lw=2))
        axes[0].text(x + 1, y - 1.2, label, color=color, ha="center", fontsize=9,
                     fontweight="bold")
    axes[0].set_title("anh (chu %d)" % digit)

    overlay(axes[1], img, weights[q].reshape(A.SIDE, A.SIDE), keep=0.35)
    x, y = box(j)
    axes[1].add_patch(matplotlib.patches.Rectangle((x, y), 2, 2, fill=False,
                                                  edgecolor="lime", lw=2))
    axes[1].set_title("o Q dang NHIN (xanh la = o no nhin nhieu nhat)")

    im = axes[2].imshow(weights[q].reshape(A.SIDE, A.SIDE), cmap="magma", aspect="equal")
    axes[2].plot(q % A.SIDE, q // A.SIDE, marker="s", mfc="none", mec="cyan", ms=12, mew=2)
    axes[2].plot(j % A.SIDE, j // A.SIDE, marker="s", mfc="none", mec="lime", ms=12, mew=2)
    axes[2].set_title("hang attention cua o Q (%.0f%%)" % (weights[q, j] * 100))
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.suptitle("Mot patch tu chon trong TinyViT", fontsize=12)
    path2 = os.path.join(OUT, "attention_mot_o.png")
    fig.savefig(path2, dpi=180)
    print("Da luu", path2, "| o %d -> o %d voi %.0f%%" % (q, j, weights[q, j] * 100))


if __name__ == "__main__":
    main()
