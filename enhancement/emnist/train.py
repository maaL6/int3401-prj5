"""
Train mô hình nhận dạng ký tự trên EMNIST balanced.

    python enhancement/emnist/train.py --arch cnn --epochs 25 --device cuda
    python enhancement/emnist/train.py --arch mlp --epochs 25 --device cuda     # mốc so sánh
    python enhancement/emnist/train.py --arch cnn --epochs 1 --subset 5000      # chạy thử nhanh

Toàn bộ dữ liệu được đưa lên thiết bị một lần; tăng cường dữ liệu (xoay, co giãn,
dịch, nghiêng) chạy trực tiếp trên GPU nên không cần DataLoader.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as emnist_data
import model as M

HERE = os.path.dirname(os.path.abspath(__file__))


def augment(x):
    """x: (B,1,28,28) trong [0,1]. Biến đổi affine ngẫu nhiên cho từng ảnh."""
    b = x.shape[0]
    dev = x.device
    ang = (torch.rand(b, device=dev) * 2 - 1) * math.radians(12)
    scale = 1 + (torch.rand(b, device=dev) * 2 - 1) * 0.15
    shear = (torch.rand(b, device=dev) * 2 - 1) * 0.12
    tx = (torch.rand(b, device=dev) * 2 - 1) * 0.10  # theo tọa độ chuẩn hóa [-1,1] ~ 1.4 pixel
    ty = (torch.rand(b, device=dev) * 2 - 1) * 0.10
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([
        torch.stack([cos, -sin + shear, tx], dim=1),
        torch.stack([sin, cos, ty], dim=1),
    ], dim=1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def predict(model, x_u8, device, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(x_u8), bs):
        xb = x_u8[i:i + bs].to(device).float().div_(255).unsqueeze(1)
        out.append(model(xb).argmax(1).cpu())
    return torch.cat(out)


def top_confusions(pred, y, chars, k=15):
    n = len(chars)
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y.numpy(), pred.numpy()), 1)
    pairs = [(int(cm[i, j]), chars[i], chars[j]) for i in range(n) for j in range(n) if i != j and cm[i, j]]
    pairs.sort(reverse=True)
    return [{"true": t, "pred": p, "count": c} for c, t, p in pairs[:k]], cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(M.ARCHS), default="cnn")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--subset", type=int, default=0, help="chỉ dùng N mẫu train đầu (chạy thử)")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "weights"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    d = emnist_data.load(args.data_dir)
    chars = [str(c) for c in d["chars"]]
    tx, ty = torch.from_numpy(d["train_x"]), torch.from_numpy(d["train_y"])
    vx, vy = torch.from_numpy(d["test_x"]), torch.from_numpy(d["test_y"])
    if args.subset:
        tx, ty = tx[:args.subset], ty[:args.subset]
    dev = torch.device(args.device)
    tx, ty = tx.to(dev), ty.to(dev)

    model = M.build(args.arch, len(chars)).to(dev)
    print("arch=%s  params=%d  device=%s  train=%d  test=%d" %
          (args.arch, M.count_params(model), dev, len(tx), len(vx)), flush=True)

    steps_per_epoch = math.ceil(len(tx) / args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=steps_per_epoch)
    use_amp = dev.type == "cuda"

    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(tx), device=dev)
        total, n = 0.0, 0
        for i in range(0, len(tx), args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb = tx[idx].float().div_(255).unsqueeze(1)
            if not args.no_augment:
                xb = augment(xb)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(xb), ty[idx], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
            n += len(idx)
        acc = (predict(model, vx, dev) == vy).float().mean().item()
        print("epoch %2d/%d  loss %.4f  test acc %.2f%%  (%.0fs)" %
              (epoch + 1, args.epochs, total / n, acc * 100, time.time() - t0), flush=True)

    pred = predict(model, vx, dev)
    acc = (pred == vy).float().mean().item()
    confusions, _ = top_confusions(pred, vy, chars)
    print("\nĐộ chính xác test cuối: %.2f%%" % (acc * 100))
    print("Các cặp hay nhầm nhất:")
    for c in confusions[:10]:
        print("  %s -> %s : %d lần" % (c["true"], c["pred"], c["count"]))

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.arch + ("_subset" if args.subset else "")
    wpath = os.path.join(args.out_dir, "%s.pt" % tag)
    M.save(wpath, model.cpu(), args.arch, chars, acc,
           extra={"params": M.count_params(model), "epochs": args.epochs, "train_size": len(tx)})
    with open(os.path.join(args.out_dir, "%s_report.json" % tag), "w") as f:
        json.dump({"arch": args.arch, "test_acc": acc, "params": M.count_params(model),
                   "epochs": args.epochs, "train_size": len(tx), "top_confusions": confusions},
                  f, ensure_ascii=False, indent=2)
    print("Đã lưu:", wpath)


if __name__ == "__main__":
    main()
