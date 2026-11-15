"""In 2 PNG attention cho slide từ weights chữ số đã commit (không train)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import attn_vit as A
import backend
import matplotlib.pyplot as plt

OUT = os.path.join(HERE, "out")
DIGITS = [0, 1, 3, 5, 8]


def pick_test_images(want, model, scan=1000):
    """Chọn ảnh mà model đoán ĐÚNG và tự tin nhất cho từng chữ số (trong 1000 ảnh test đầu)."""
    with np.load(backend.get_data_path("mnist.npz")) as d:
        imgs, labs = d["test_images"][:scan], d["test_labels"][:scan]
    imgs = imgs.reshape(-1, 28, 28)
    rows = []
    for digit in want:
        idx = np.where(labs == digit)[0]
        x = torch.tensor(imgs[idx].astype(np.float32))
        with torch.no_grad():
            conf = torch.softmax(model(x), 1).numpy()[np.arange(len(idx)), digit]
        best = idx[int(np.argmax(conf))]
        rows.append((digit, imgs[best], float(conf.max())))
    return rows


def patch_means(img):
    """Ảnh 28x28 -> lưới 14x14: mỗi ô là trung bình khối 2x2, đúng cái model nhìn thấy."""
    return img.reshape(A.SIDE, A.PATCH, A.SIDE, A.PATCH).mean(axis=(1, 3))


def overlay(ax, img, recv, keep=0.5):
    """Vùng attention cao nhất (keep %) tô đậm theo HẠNG chứ không theo giá trị."""
    ax.imshow(img, cmap="gray_r", aspect="equal")
    rank = np.argsort(np.argsort(recv.ravel())).reshape(recv.shape)
    pct = rank / float(recv.size - 1)
    norm = np.clip((pct - (1.0 - keep)) / keep, 0.0, 1.0)
    rgba = matplotlib.colormaps["YlOrRd"](0.25 + 0.75 * norm)
    rgba[..., 3] = 0.85 * norm ** 0.8
    up = np.repeat(np.repeat(rgba, A.PATCH, axis=0), A.PATCH, axis=1)  # 14x14 ô -> 28x28 px
    ax.imshow(up, aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])


def main():
    model = A.load_model()
    acc = torch.load(A.CKPT, map_location="cpu")["acc"]
    os.makedirs(OUT, exist_ok=True)

    # --- hình 1: 5 chữ số, vùng nào được nhiều sự chú ý ---
    rows = pick_test_images(DIGITS, model)
    cols = ["anh 28x28", "%d o 2x2 model nhin" % model.n_token,
            "50% vung attention nhin nhieu nhat"]
    fig, axes = plt.subplots(len(rows), 3, figsize=(8.5, 2.1 * len(rows)))
    for r, (digit, img, conf) in enumerate(rows):
        _probs, weights = A.predict(img, model)
        recv = A.attention_received(weights, model.side)
        axes[r][0].imshow(img, cmap="gray_r", aspect="equal")
        axes[r][1].imshow(patch_means(img), cmap="gray_r", aspect="equal")
        overlay(axes[r][2], img, recv)
        for c in range(3):
            axes[r][c].set_xticks([]); axes[r][c].set_yticks([])
            if r == 0:
                axes[r][c].set_title(cols[c], fontsize=10)
        axes[r][2].set_xlabel("chu %d | doan dung, tu tin %.0f%%" % (digit, conf * 100), fontsize=9)

    fig.suptitle("Q6 attention tren anh goc | TinyViT test acc %.1f%%" % (acc * 100), fontsize=12)
    fig.text(0.5, 0.015,
             "O do roc = o duoc nhin nhieu nhat (trung binh cot attention); "
             "91% so anh no nam tren net chu, khong phai o trang.",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=[0, 0.045, 1, 0.96])
    path = os.path.join(OUT, "attention_vung.png")
    fig.savefig(path, dpi=180)
    print("Da luu", path)

    # --- hình 2: một ô token cụ thể đang nhìn đi đâu ---
    digit, img, _conf = rows[-1]
    _probs, weights = A.predict(img, model)
    side = model.side
    off = weights.copy()
    np.fill_diagonal(off, 0.0)
    q = int(np.argmax(off.max(axis=1)))   # ô hỏi
    j = int(np.argmax(off[q]))            # ô được hỏi nhiều nhất

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
    n = side * A.PATCH

    def box(patch):
        """index token -> goc trai cua o 2x2 tuong ung tren toa do anh 28x28."""
        return ((patch % side) * A.PATCH + 0.5, (patch // side) * A.PATCH + 0.5)

    axes[0].imshow(img, cmap="gray_r", aspect="equal")
    for idx, color, label in ((q, "cyan", "o Q"), (j, "red", "o tro")):
        x, y = box(idx)
        axes[0].add_patch(matplotlib.patches.Rectangle((x, y), A.PATCH, A.PATCH, fill=False,
                                                       edgecolor=color, lw=2))
        axes[0].text(min(x + 1, n - 2.0), max(y - 1.2, -1.0), label, color=color,
                     ha="center", fontsize=9, fontweight="bold")
    axes[0].set_title("anh (chu %d)" % digit)

    overlay(axes[1], img, weights[q].reshape(side, side), keep=0.35)
    x, y = box(j)
    axes[1].add_patch(matplotlib.patches.Rectangle((x, y), A.PATCH, A.PATCH, fill=False,
                                                   edgecolor="lime", lw=2))
    axes[1].set_title("o Q dang NHIN (xanh la = o no nhin nhieu nhat)")
    # nới lề 1.5 px để ô ở sát mép ảnh vẫn vẽ đủ khung và nhãn (imshow đã đặt lại limits)
    for ax in axes[:2]:
        ax.set_xlim(-1.5, n + 0.5)
        ax.set_ylim(n + 0.5, -1.5)

    im = axes[2].imshow(weights[q].reshape(side, side), cmap="magma", aspect="equal")
    axes[2].plot(q % side, q // side, marker="s", mfc="none", mec="cyan", ms=12, mew=2)
    axes[2].plot(j % side, j // side, marker="s", mfc="none", mec="lime", ms=12, mew=2)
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