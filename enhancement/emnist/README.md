# Nhận dạng ký tự viết tay (EMNIST balanced)

Mạng riêng để nhận dạng chữ số và chữ cái, không phụ thuộc Q3/Q5. Không sửa file nào
ở thư mục gốc (autograder và Q1-Q6 giữ nguyên).

## Chạy demo (cần `torch`, `numpy`, `tkinter`)

    python enhancement/emnist/demo.py

Vẽ một ký tự vào khung, nhả chuột để xem top-5 của CNN và MLP mốc so sánh. Trọng số
nằm sẵn ở `enhancement/emnist/weights/` (không commit, xem `.gitignore`).

## Kết quả (test 18.800 ảnh, 47 lớp)

| Mô hình | Tham số | Test acc |
|---|---|---|
| CharCNN (5 lớp conv + BN + Dropout) | 446k | **90,14%** |
| MLP kiểu Q3 | 545k | 86,82% |

Cặp hay nhầm nhất: `O`→`0`, `L`→`1`, `F`→`f`, `I`→`1`, `q`→`9`. Đây là các cặp rất khó
phân biệt ngay cả với người.

## 47 lớp là gì

`0-9`, `A-Z`, và 11 chữ thường `a b d e f g h n q r t`. EMNIST balanced **gộp hoa/thường**
của C I J K L M O P S U V W X Y Z, nên vẽ `c` thường sẽ hiện `C`.

## Các file

| File | Việc |
|---|---|
| `data.py` | Tải EMNIST từ NIST, đọc IDX bằng numpy (không cần torchvision), transpose ảnh cho đứng, cache `.npz` |
| `model.py` | `CharCNN`, `MLPBaseline`, hàm lưu/nạp |
| `train.py` | Train (AdamW + OneCycle, label smoothing, tăng cường dữ liệu affine chạy trên GPU), in các cặp nhầm lẫn |
| `preprocess.py` | Nét vẽ tay -> ảnh 28x28 kiểu EMNIST (cạnh lớn nhất 24px, căn giữa theo hộp bao) |
| `check_preprocess.py` | Kiểm tra tiền xử lý không cần giao diện |
| `demo.py` | Giao diện tkinter |

## Train lại

    python enhancement/emnist/train.py --arch cnn --epochs 30 --device cuda
    python enhancement/emnist/train.py --arch mlp --epochs 30 --device cuda
    python enhancement/emnist/train.py --arch cnn --epochs 1 --subset 5000      # chạy thử nhanh

Lần đầu `data.py` tự tải EMNIST (~560MB) vào `enhancement/emnist/data/`. Trên H100, CNN 30 epoch
mất khoảng 100 giây; trên CPU sẽ chậm hơn nhiều.

## Kiểm tra tiền xử lý

    python enhancement/emnist/check_preprocess.py --data enhancement/emnist/data/emnist_balanced.npz

## Hạn chế đã biết

- Mỗi lần chỉ nhận **một** ký tự; không tách chữ trong một dòng.
- Kiểm tra tiền xử lý dùng nét tổng hợp và ảnh EMNIST phóng to, chưa phải nét vẽ tay thật
  bằng chuột; chữ vẽ quá nhỏ, quá mảnh hoặc lệch nhiều có thể nhận sai.
- `0`/`O`, `1`/`I`/`L`, `5`/`S` về bản chất mơ hồ; hãy xem top-5 thay vì chỉ top-1.
