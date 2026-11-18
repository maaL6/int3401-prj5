# INT3401 – Project 5: Machine Learning

Lời giải của nhóm cho [CS188 Project 5: Machine Learning](https://inst.eecs.berkeley.edu/~cs188/archive/fa25/projects/proj5/)
(Q1–Q6, 25/25 điểm autograder), kèm hai phần mở rộng: nhận dạng 47 lớp ký tự EMNIST bằng CNN
và một Vision Transformer nhỏ dựng từ lớp `Attention` của Q6.

Báo cáo: [`report/IEEE-conference-template-062824.pdf`](report/IEEE-conference-template-062824.pdf)

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `models.py`, `losses.py`, `train.py` | Lời giải Q1–Q6 (ba file duy nhất được sửa so với khung đề bài) |
| `autograder.py`, `backend.py`, `data/` | Khung chấm và dữ liệu của đề bài |
| `demo/` | Giao diện vẽ chữ số, so sánh MLP (Q3) với convolution (Q5) |
| `enhancement/emnist/` | Mở rộng 1: CharCNN và MLP trên EMNIST Balanced (47 lớp) |
| `demo_q6_attn/` | Mở rộng 2: TinyViT / CharViT dùng attention của Q6, giao diện soi attention |
| `report/` | Mã LaTeX và PDF của báo cáo |

Mỗi thư mục mở rộng có README riêng mô tả chi tiết.

## Cài đặt

Cần Python ≥ 3.14 và [uv](https://docs.astral.sh/uv/):

    uv sync

Lệnh này tạo `.venv` với `torch` (bản CPU), `numpy`, `matplotlib`. Các giao diện demo cần thêm
`tkinter` (có sẵn trong hầu hết bản cài Python). Các lệnh dưới đây chạy từ thư mục gốc; nếu chưa
activate `.venv` thì thêm `uv run` phía trước.

## Chạy lại phần bắt buộc (Q1–Q6)

    python autograder.py                # cả 6 câu, khoảng 3–12 phút tuỳ máy
    python autograder.py -q q3          # một câu
    python autograder.py --no-graphics  # không mở cửa sổ đồ hoạ

Kết quả hiện tại:

| Câu | Bài toán | Ngưỡng | Kết quả | Điểm |
|---|---|---|---|---|
| Q1 | Perceptron nhị phân | 100% train | đạt | 5/5 |
| Q2 | Hồi quy sin(x) | loss ≤ 0,02 | 0,0101 | 5/5 |
| Q3 | Phân loại chữ số MNIST | test ≥ 97% | 98,36% | 5/5 |
| Q4 | Nhận dạng ngôn ngữ (RNN) | test ≥ 81% | 85,00% | 5/5 |
| Q5 | Convolution | test ≥ 80% | 100% | 3/3 |
| Q6 | Attention | khớp đáp án | đạt | 2/2 |

Các mô hình khởi tạo ngẫu nhiên nên con số ở Q2–Q4 dao động nhẹ giữa các lần chạy.

## Chạy các phần mở rộng

Trọng số đã huấn luyện nằm sẵn trong repo, nên các lệnh demo và đo chạy được ngay.

    # So sánh Q3 và Q5 trên nét vẽ tay (lần đầu tự train ~1,5 phút)
    python demo/demo.py

    # Mở rộng 1: nhận dạng ký tự bằng CharCNN / MLP
    python enhancement/emnist/demo.py

    # Mở rộng 2: ViT dùng attention của Q6
    python demo_q6_attn/gui.py          # giao diện: chữ số (MNIST) và ký tự (EMNIST)
    python demo_q6_attn/attn_vit.py     # đo TinyViT trên MNIST
    python demo_q6_attn/char_vit.py     # đo CharViT trên EMNIST, so với CharCNN
    python demo_q6_attn/make_figures.py # in lại hình attention dùng trong báo cáo

| Mô hình | Dữ liệu | Tham số | Test acc |
|---|---|---|---|
| CharCNN | EMNIST Balanced | 446k | 90,14% |
| MLP kiểu Q3 | EMNIST Balanced | 545k | 86,82% |
| CharViT (attention Q6) | EMNIST Balanced | 45k | 84,44% |
| TinyViT (attention Q6) | MNIST | 14k | 96,72% |

### Train lại

    python enhancement/emnist/train.py --arch cnn --epochs 30   # thêm --device cuda nếu có GPU
    python enhancement/emnist/train.py --arch mlp --epochs 30
    python demo_q6_attn/attn_vit.py --train                     # ~22 phút trên CPU
    python demo_q6_attn/char_vit.py --train                     # ~45 phút trên CPU

Dữ liệu EMNIST (`enhancement/emnist/data/emnist_balanced.npz`) nếu chưa có sẽ được
`enhancement/emnist/data.py` tự tải từ NIST (~560 MB) ở lần chạy đầu.

## Biên dịch báo cáo

    cd report && latexmk -pdf IEEE-conference-template-062824.tex
