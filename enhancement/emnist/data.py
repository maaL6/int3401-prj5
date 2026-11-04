"""
Nạp EMNIST 'balanced' (47 lớp: 0-9, A-Z, và 11 chữ thường a b d e f g h n q r t).

Không cần torchvision: tự tải gzip.zip của NIST, đọc file IDX bằng numpy rồi cache
thành một file .npz. Ảnh EMNIST gốc bị xoay/lật nên ở đây transpose lại cho đứng.

    python enhancement/emnist/data.py --data-dir /duong/dan     # tải + cache + in thống kê
"""
import argparse
import gzip
import io
import os
import urllib.request
import zipfile

import numpy as np

URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
SPLIT = "balanced"
CACHE_NAME = "emnist_balanced.npz"


def _read_idx(raw):
    """Đọc nội dung file IDX (đã giải nén gzip) thành mảng numpy."""
    magic = int.from_bytes(raw[0:4], "big")
    ndim = magic & 0xFF  # byte cuối của magic = số chiều
    shape = tuple(int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def _download_and_parse(data_dir):
    zip_path = os.path.join(data_dir, "emnist_gzip.zip")
    if not os.path.exists(zip_path):
        print("Tải EMNIST (~560MB) từ", URL, flush=True)
        tmp = zip_path + ".part"
        # NIST trả 403 cho User-Agent mặc định của urllib, nên đặt User-Agent riêng.
        req = urllib.request.Request(URL, headers={"User-Agent": "emnist-downloader/1.0"})
        with urllib.request.urlopen(req) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(tmp, zip_path)

    out = {}
    with zipfile.ZipFile(zip_path) as z:
        def member(suffix):
            names = [n for n in z.namelist() if n.endswith(suffix)]
            if len(names) != 1:
                raise RuntimeError("Không tìm thấy đúng 1 file '%s' trong zip: %s" % (suffix, names))
            return z.read(names[0])

        for part in ("train", "test"):
            imgs = _read_idx(gzip.decompress(member("emnist-%s-%s-images-idx3-ubyte.gz" % (SPLIT, part))))
            labs = _read_idx(gzip.decompress(member("emnist-%s-%s-labels-idx1-ubyte.gz" % (SPLIT, part))))
            # ảnh EMNIST gốc bị chuyển vị -> transpose lại cho đúng chiều
            out[part + "_x"] = np.ascontiguousarray(imgs.transpose(0, 2, 1))
            out[part + "_y"] = labs.astype(np.int64)

        mapping = member("emnist-%s-mapping.txt" % SPLIT).decode().split()
        # mỗi dòng: "<chỉ số lớp> <mã ASCII>"
        pairs = sorted((int(mapping[i]), int(mapping[i + 1])) for i in range(0, len(mapping), 2))
        out["chars"] = np.array([chr(code) for _, code in pairs])
    return out


def load(data_dir):
    """Trả về dict: train_x/test_x (N,28,28 uint8), train_y/test_y (N, int64), chars (47,)."""
    os.makedirs(data_dir, exist_ok=True)
    cache = os.path.join(data_dir, CACHE_NAME)
    if not os.path.exists(cache):
        data = _download_and_parse(data_dir)
        np.savez_compressed(cache, **data)
    with np.load(cache) as d:
        return {k: d[k] for k in d.files}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    args = ap.parse_args()
    d = load(args.data_dir)
    print("train:", d["train_x"].shape, " test:", d["test_x"].shape)
    print("lớp (%d): %s" % (len(d["chars"]), "".join(d["chars"])))
    counts = np.bincount(d["train_y"])
    print("số mẫu train mỗi lớp: min %d, max %d" % (counts.min(), counts.max()))
