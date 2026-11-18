# Demo Q6: attention nhìn vào đâu trên chữ số và ký tự

Thư mục **tách rời**, chỉ ĐỌC `models.py` (lớp `Attention` của Q6), `backend.py` (đường dẫn
`mnist.npz`) và `enhancement/emnist/` (bản 47 ký tự của bạn trong nhóm).
Không sửa và không ghi vào bất kỳ thư mục nào khác.

Bốn file, hai model:

| file | việc |
|---|---|
| `attn_vit.py` | TinyViT nhận dạng **chữ số** MNIST + train + đo nét vẽ tay |
| `char_vit.py` | cùng kiến trúc, đổi head thành **47 ký tự** EMNIST |
| `gui.py` | cửa sổ vẽ: chọn nhiệm vụ, xem attention nhìn vào đâu |
| `make_figures.py` | in 2 PNG cho slide vào `out/` |

Weights đã commit: `weights/vit_digits.pt` (chữ số), `weights/char_vit.pt` (ký tự).
Mở GUI là chạy được ngay, không phải train.

## Ý tưởng: một kiến trúc, hai nhiệm vụ

Q6 viết lớp `Attention` cho chuỗi token. Ở đây ta biến **ảnh** thành chuỗi token:
cắt ảnh 28×28 thành các ô 2×2 → 14×14 = **196 "từ"**, mỗi từ là 4 giá trị pixel.
Rồi cho attention tự quyết định chữ nào là chữ nào — không qua conv, không mượn head của model nào khác.

    nét chuột → pixels 280×280 → ảnh 28×28 (chuẩn MNIST hoặc EMNIST)
    → 196 ô 2×2 → Linear(4→d) + vector vị trí → Attention (Q6) → MLP
    → max-pool → Linear(d→số lớp) → softmax → argmax

Đúng một lớp `Attention`, dùng nguyên code trong `models.py`. Chữ số và ký tự chỉ khác nhau
ở **head** và **dữ liệu**:

| | chữ số (`attn_vit.py`) | ký tự (`char_vit.py`) |
|---|---|---|
| dữ liệu | MNIST 28×28 | EMNIST balanced 28×28 (0-9, A-Z, 11 chữ thường) |
| lưới token | 14×14 = 196 ô 2×2 | 14×14 = 196 ô 2×2 |
| `d_model` | 32 | 64 |
| head | 10 lớp | 47 lớp |
| tham số | **14.250** | **45.231** |
| ảnh train | 20.000 | 112.800 (hết file npz) |

Thêm chữ cái **không phải viết model mới**: `char_vit.py` gọi lại đúng lớp `TinyViT` của
`attn_vit.py`, chỉ truyền `n_classes=47`. Đó là chỗ chứng minh Q6 không phải mẹo riêng cho chữ số.

## Chạy

Từ thư mục gốc của project, với môi trường của project (`.venv`, tạo bằng `uv sync`;
PowerShell chưa activate thì gọi thẳng `.venv\Scripts\python.exe`):

    python demo_q6_attn/gui.py                 # demo tương tác, 2 nhiệm vụ 1 cửa sổ
    python demo_q6_attn/attn_vit.py            # in accuracy + cấu hình của model chữ số
    python demo_q6_attn/attn_vit.py --train    # train lại chữ số, ~22 phút
    python demo_q6_attn/attn_vit.py --ve-tay   # 19 nét vẽ tay, chỉ model chữ số
    python demo_q6_attn/char_vit.py            # đo CharViT + so CNN mốc, in cặp hay nhầm
    python demo_q6_attn/char_vit.py --ve-tay   # 11 nét vẽ tay, so CharViT / CNN / MLP
    python demo_q6_attn/char_vit.py --train    # train lại đúng bản đang dùng, ~45 phút
    python demo_q6_attn/make_figures.py        # in PNG vào demo_q6_attn/out/

## Luồng hoạt động của demo

Một chu trình đầy đủ từ chuột đến chữ hiện trên màn hình:

1. **Vẽ** — `on_press/on_drag` gọi `segment()`, in con dấu bút tròn (`stamp`) dọc nét chuột
   vào ma trận `pixels` 280×280. Nhả chuột (`on_release`) mới chạy `predict()`.
2. **Chuẩn hoá về 28×28** — chữ số: `preprocess()` căn **trọng tâm**, cao 20/28 px (chuẩn MNIST);
   ký tự: `preprocess_emn()` căn **hộp bao**, cao 24/28 px (dùng nguyên
   `enhancement/emnist/preprocess.py`). Ảnh trống thì xoá kết quả, không chạy model.
3. **Cắt token** — `token_grid()` lấy trung bình mỗi ô 2×2 → lưới 14×14 = 196 ô.
   Lưới này chính là bảng thứ hai trên cửa sổ: mắt thấy gì thì model ăn nấy.
4. **Embed** — `TinyViT.tokens()`: mỗi ô 4 pixel qua `Linear(4→d)` rồi cộng vector vị trí
   học được `pos` → `(1, 196, d)`. Không có `pos` thì các ô đổi chỗ cho nhau vẫn ra kết quả
   như nhau, nên đây là thành phần bắt buộc của ViT.
5. **Khối transformer** — `TinyViT.pooled()`: `h = h + Attention(LayerNorm(h))` rồi
   `h = h + MLP(LayerNorm(h))` (pre-norm + residual). `Attention` là **nguyên lớp của Q6**
   trong `models.py`: Q·Kᵀ/√d → softmax → nhân V, nhìn hai chiều (mask tam giác đã tắt).
6. **Ra chữ** — `max` theo chiều 196 token (giữ token mạnh nhất) → `head` `Linear(d→số lớp)`
   → softmax. **Argmax = chữ trên card kết quả**; 5 xác suất cao nhất vẽ thành thanh ngang.
7. **Soi attention** — `attention_from_layer()` tính lại đúng công thức Q·Kᵀ/√d → softmax
   như `models.Attention.forward` để lấy ma trận `(196,196)` ra ngoài mà không sửa file Q6:
   trung bình **cột** (`attention_received`) → bảng "vùng được nhìn nhiều nhất";
   **hàng** của ô đang chọn → bảng "ô này nhìn đi đâu". Bấm một ô trên lưới token (`on_pick`)
   để đổi hàng; chưa bấm thì tự chọn ô đậm nhất trên nét.

Đổi nhiệm vụ chỉ thay model (`vit_digits.pt` ↔ `char_vit.pt`), độ dày cọ và cách chuẩn hoá ở
bước 2 — toàn bộ các bước còn lại dùng chung một code.

## Đọc code thế nào

Thứ tự nên đọc, mỗi bước một hàm:

1. `attn_vit.py :: TinyViT.tokens()` — ảnh `(B,28,28)` thành `(B,196,32)`:
   `view/permute/reshape` tách ô 2×2, `embed` là `Linear(4→32)`, cộng `pos` (vector vị trí học được).
2. `TinyViT.pooled()` — thân model: `h = h + Attention(LayerNorm(h))` rồi `h = h + MLP(LayerNorm(h))`,
   pre-norm + residual như ViT gốc; cuối cùng `max` theo chiều token.
3. `models.Attention.forward()` (file của Q6, không sửa) — Q·Kᵀ/√d, mask, softmax, nhân V.
   `TinyViT` tắt mask tam giác (`att.mask.fill_(1.0)`) vì ảnh không có thứ tự trước/sau.
4. `attn_vit.py :: attention_from_layer()` — tính lại **đúng công thức đó** để lấy ma trận
   `(196,196)` ra ngoài mà không phải sửa `models.py`. Hàng = ô đang hỏi, cột = ô được nhìn.
5. `attention_received()` — trung bình cột: ô nào được cả ảnh nhìn nhiều nhất.
6. `gui.py :: predict() → show()` — chạy đúng chuỗi trên cho nét vẽ vừa vẽ, rồi tô 4 bảng.
7. `char_vit.py :: build()` — gọi lại `TinyViT` với `n_classes=47`; phần còn lại là nạp EMNIST
   và đo, không có kiến trúc mới.

## Kết quả đo được

Trên đủ 10.000 ảnh test của MNIST, model chữ số (TinyViT, Q6 attention, ăn ảnh gốc):

| phép đo | accuracy |
|---|---|
| ảnh test sạch | **96,72%** |
| ảnh test bị xoay/lệch (trung bình 5 lần jitter) | **96,06%** |
| 19 nét vẽ tay bằng bút tròn (`--ve-tay`) | **13/19 = 68%** |

Cột xoay/lệch là trung bình **5 lần** `jitter` ngẫu nhiên (mỗi lần một số khác nhau),
rớt 0,66 điểm. Trong ckpt ghi 96,12% — đó là một lần đo lúc train, không phải trung bình.
Cấu hình: 196 token, `d_model=32`, 1 lớp attention, max-pool,
20.000 ảnh train, 40 epoch, `jitter()` = xoay ±15°, co giãn ±15%, dịch 7%.

## Case study: chữ 1 vẽ tay cờ dài

Một bạn vẽ chữ 1 (nét thẳng hơi nghiêng + "cờ" chéo dài xuống tận giữa ô). Ảnh thật cắt lại
từ screenshot, lưu ở `out/chu1_ve_tay.png`. Model đang commit đọc ảnh đó là **1 với 98%**.

Vì sao nét này khó: so với 10.000 ảnh MNIST thì nó gần chữ 7 (cos 0,793) và chữ 4 (cos 0,791)
hơn gần chữ 1 (cos 0,788). MNIST không có chữ 1 nào cờ dài chéo như vậy (cờ của chữ 1 rộng
trung bình 8,6 px, nét này 11 px; chiều cao thì đã đúng chuẩn 20 px). Model không jitter
ở epoch 5 vẫn đọc nét này thành 4 (75%); phải train đủ 40 epoch có jitter mới đọc đúng
xem mục ablation.

## Độ bền trên nét vẽ tay (không phải ảnh MNIST)

`python demo_q6_attn/attn_vit.py --ve-tay` dựng 18 chữ số bằng bút tròn (như vẽ trong GUI)
cộng với chữ 1 thật ở trên, rồi chạy model chữ số trên từng nét: **13/19 = 68%**.

Nghĩa là khi vẽ tay, model sai khoảng 1/3 số nét — đó là khoảng cách phân phối giữa ảnh
MNIST (nét scan, căn trọng tâm) và nét vẽ chuột, không phải attention làm model tệ đi.
Vài nét trong bộ này chính chủ còn mơ hồ (chữ 2 vẽ thiếu chân bị đọc thành 3; chữ 4 vẽ
kiểu kín bị đọc thành 6).

## Ký tự: CharViT (47 lớp)

`char_vit.py` dùng **đúng lớp `TinyViT` và đúng lớp `Attention` của Q6**, chỉ đổi
`n_classes=47` và dữ liệu sang EMNIST balanced của bạn trong nhóm
(`enhancement/emnist/data/emnist_balanced.npz`, 112.800 ảnh train / 18.800 ảnh test).
Cấu hình: 196 ô 2×2 cắt thẳng từ ảnh gốc, `d_model=64`, max-pool, 30 epoch, jitter.

| model | tham số | ảnh train | 18.800 ảnh test | khi bị xoay/lệch |
|---|---|---|---|---|
| **CharViT (Q6 attention)** | 45.231 | 112.800 | **84,44%** | **84,22%** |
| CharCNN (của bạn) | 446.000 | 112.800 | 90,14% | — |
| MLP (của bạn) | 545.000 | 112.800 | 86,82% | — |

Cột xoay/lệch là trung bình 5 lần jitter: CharViT chỉ rớt **0,22 điểm**.
`--check` chỉ chạy một lần jitter ngẫu nhiên nên số đó dao động nhẹ quanh 84,2 mỗi lần chạy.

8 cặp CharViT nhầm nhiều nhất: `L→1` (148), `q→9` (143), `f→F` (136), `O→0` (122),
`F→f` (122), `I→1` (100), `0→O` (87), `1→L` (80) — đúng những cặp bạn ấy đã liệt kê trong
README của `enhancement/emnist/`. Lớp tệ nhất: `L` 45%, `q` 48%, `g` 50%, `f` 57%.

**Nhưng trên nét vẽ bằng chuột thì khoảng cách biến mất** (`--ve-tay`, 11 ký tự dựng bằng
bút tròn, cả ba model chạy trên cùng một ảnh):

| model | 11 nét vẽ tay |
|---|---|
| **CharViT** | **9/11** |
| CharCNN | 8/11 |
| MLP | 8/11 |

Cả ba cùng sai đúng 2 nét: `O`→`0` và `S`→`5` (bộ nét này chính chủ cũng mơ hồ hai ký tự đó).
Nét quyết định là `q`: CharViT đọc ra `q` với 54,0%, còn CNN và MLP cùng khẳng định đó là `9`
(51,1% và 43,3%). Với `2` thì cả ba đều đúng nhưng CharViT tự tin hơn CNN (73,0% so với 46,3%).
Nghĩa là 5,7 điểm accuracy chênh lệch trên ảnh scan của EMNIST **không tái hiện khi vẽ thật**:
trên đúng loại đầu vào mà demo này sinh ra, model 45k tham số không thua model 446k tham số.

## Demo tương tác (gui.py)

Đầu cửa sổ có **2 nút nhiệm vụ**, mỗi nút ghi accuracy của model nó chọn:

| nút | model | lưới token | head |
|---|---|---|---|
| **Chữ số · MNIST** | TinyViT (`vit_digits.pt`) | 14×14 = 196 | 10 lớp |
| **Ký tự · EMNIST** | CharViT (`char_vit.pt`) | 14×14 = 196 | 47 lớp |

Đổi sang ký tự thì cọ vẽ tự dày lên (11 → 14 px) và ảnh được căn theo **hộp bao, cao 24/28 px**
đúng chuẩn EMNIST — dùng nguyên `enhancement/emnist/preprocess.py`, không sửa file của bạn ấy.
Chữ số thì căn **trọng tâm, cao 20/28 px** chuẩn MNIST (`gui.py :: preprocess`).

Vẽ một chữ bên trái, nhả chuột là model chạy lại, bốn bảng lần lượt hiện:

- **Ảnh 28×28** sau khi căn chuẩn.
- **196 từ model nhìn thấy** — giá trị trung bình mỗi khối 2×2, đúng lưới token của model.
- **Vùng được nhìn nhiều nhất** — trung bình cột của ma trận attention.
- **Ô đang chọn nhìn vào đâu** — hàng của ma trận attention. Bấm vào một ô trên bảng token
  để đổi ô được chọn; chưa bấm thì tự chọn ô đậm nhất trên nét vẽ.

Card dưới cùng: dự đoán + 5 lớp điểm cao nhất (47 lớp thì nhãn là ký tự, không phải chữ số).

## Attention thực sự làm gì (đo trên 300 ảnh test)

- **Nó nhìn vào nét, không nhìn đều.** Ô được nhìn nhiều nhất trong một ảnh nhận trung bình
  **13,14%** lượng chú ý (chia đều 196 ô thì mỗi ô 0,51%), và **91%** số ảnh ô đó nằm trên
  nét chữ. Tương quan giữa "được nhìn" và độ sáng của ô là 0,289.
- **Ô trống vẫn có giá trị.** 78,3% số ô là nền trống, và 34,6% lượng chú ý rơi vào đó —
  ít hơn tỉ lệ diện tích, tức model ưu tiên ô có nét nhưng vẫn hỏi ô trống. Thông tin đi về
  là *giá trị tại ô được nhìn*, nên "ở đó trống" cũng là một câu trả lời có giá trị phân loại.
- **Attention đổi theo nội dung, không phải thói quen vị trí cố định.** Hàng attention của
  một ô giống hàng trung bình của chính nó ở mức cos 0,601, và top-5 ô nó nhìn chỉ trùng
  26% với top-5 của hàng trung bình. Cùng một ô, ảnh khác nhau thì nhìn khác nhau.
- Ma trận attention lấy ra bằng cách tính lại đúng công thức trong `models.Attention.forward`
  (`attention_from_layer`), đối chiếu được từng số, không phải sửa file của Q6.
- Mặc định attention nhìn hai chiều (đã tắt mask tam giác) vì ảnh không có thứ tự trước sau.

## Nó có đúng là ViT không (tháo từng thành phần, cùng weights)

Giữ nguyên weights đang commit, chỉ tháo một thành phần rồi đo lại 10.000 ảnh test
(đo bằng script tạm thời thời điểm đó; code hiện tại chỉ giữ cấu hình tốt nhất,
không còn các nút bật/tắt này):

| tháo gì | accuracy |
|---|---|
| không tháo gì (bản commit) | **96,72%** |
| xoá vector vị trí (`pos = 0`) | 20,77% |
| bỏ attention (thành MLP thuần) | 43,72% |
| attention đều, không học (nhìn mọi ô như nhau) | 39,28% |
| đổi max-pool → mean-pool | 11,35% |

Mọi thành phần của ViT đều đang làm việc thật: mất vị trí thì model gần như mù (20,77%),
mất attention thì còn một nửa (43,72%), và attention **học được** hơn attention đều
(96,72 so với 39,28). Đây là bằng chứng nó là ViT chứ không phải MLP đội lốt.

## Đã thử gì (ablation, cùng 20.000 ảnh / 5 epoch để so cho công bằng)

Các cấu hình dưới đây là lịch sử thử nghiệm; nút `pool` đã xoá khỏi code, bản tốt nhất
(max-pool + jitter) được giữ cố định.

| cấu hình | MNIST sau 5 epoch | 19 nét vẽ tay | chữ 1 vẽ thật |
|---|---|---|---|
| mean-pool | 84,20% | — | — |
| max-pool, có jitter | 90,51% | 9/19 | 4 = 75% (sai) |
| max-pool, không jitter | 90,87% | 12/19 | 1 = 76% (đúng) |
| **bản commit: max-pool + jitter, 40 epoch** | **96,72%** | **13/19** | **1 = 98%** |

- **Mean-pool là lỗi thiết kế, không phải lỗi train.** Gộp 196 token bằng trung bình cộng
  thì "vòng khép nằm ở đâu" bị xoá mất; đổi sang max-pool (giữ token mạnh nhất) được
  **+6,3 điểm** ngay ở epoch thứ 5. Bản đang dùng là max-pool.
- **Jitter không phải thuốc tức thì.** Ở epoch 5 nó còn làm mọi thứ tệ đi: MNIST sạch
  90,87 → 90,51, nét vẽ tay 12/19 → 9/19, và chữ 1 vẽ thật bị đọc thành 4. Phải train đủ dài
  thì jitter mới phát huy: bản commit 40 epoch có jitter đạt 13/19 và đọc chữ 1 thật đúng
  với 98%. Đừng nhìn một epoch rồi kết luận augmentation vô dụng.

## Ảnh cho slide

`make_figures.py` in hai PNG, đọc thẳng từ weights đã commit:

- `out/attention_vung.png` — 5 chữ số (0, 1, 3, 5, 8), mỗi chữ một hàng: ảnh gốc → 196 ô
  model nhìn → 50% vùng được chú ý nhiều nhất tô lên ảnh.
- `out/attention_mot_o.png` — một ô token cụ thể: nó ở đâu, nó nhìn đi đâu, và hàng attention
  của nó dưới dạng bản đồ nhiệt.