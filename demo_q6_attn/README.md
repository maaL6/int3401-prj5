# Demo Q6: attention nhìn vào đâu trên chữ số và ký tự

Thư mục **tách rời**, chỉ ĐỌC `models.py`, `backend.py`, `data/`, `demo/weights/q5_conv.pt`
và `enhancement/emnist/` (bản nhận dạng 47 ký tự của bạn trong nhóm).
Không sửa và không ghi vào bất kỳ thư mục nào khác.

Năm file: `attn_vit.py` (model + train, cả hai chế độ ảnh gốc/feature map), `char_vit.py`
(cùng kiến trúc nhưng trên 47 ký tự EMNIST), `gui.py` (cửa sổ vẽ, chọn nhiệm vụ + model),
`make_figures.py` (PNG cho slide), `hybrid_q5.py` (phương án "Q5 quyết định").

## Ý tưởng

Q5 biến ảnh 28×28 thành feature map 26×26 bằng kernel 3×3.
Ở đây ta coi **mỗi ô 2×2 của feature map là một "từ"** → được 13×13 = 169 token.
`Attention` của Q6 (dùng nguyên code trong `models.py`) quyết định: khi phân loại chữ số,
model dồn sự chú ý vào vùng nét nào. Đây là bản thu nhỏ của Vision Transformer.

Cũng có bản **không qua Q5**: cắt thẳng ảnh 28×28 thành 14×14 = 196 từ 2×2
(`--train-anh`, `weights/tiny_vit_raw.pt`). Cùng một kiến trúc, chỉ khác lưới token.

Và bản **47 ký tự** (`char_vit.py`): vẫn 196 từ 2×2 của ảnh gốc, vẫn đúng một lớp
`Attention` của Q6, chỉ đổi head thành 47 lớp và dữ liệu thành EMNIST balanced
(0-9, A-Z, 11 chữ thường) của bạn trong nhóm. Đây là chỗ chứng minh **Q6 không phải
mẹo riêng cho chữ số**: cùng code, thêm chữ cái chỉ mất thêm tham số `n_classes`
trong `TinyViT` (head + chỗ nạp weights), không phải viết model mới.

## Chạy

Từ thư mục gốc của project, với môi trường `cs188`:

    python demo_q6_attn/gui.py                 # demo tương tác, 2 nhiệm vụ 1 cửa sổ
    python demo_q6_attn/attn_vit.py            # in accuracy của cả hai bản ViT
    python demo_q6_attn/attn_vit.py --train    # train lại bản tren feature map, ~5 phút
    python demo_q6_attn/attn_vit.py --train-anh  # train ban an anh goc 28x28, ~22 phút
    python demo_q6_attn/attn_vit.py --ve-tay   # đo 19 nét vẽ tay, so 5 model
    python demo_q6_attn/char_vit.py            # do CharViT + so với CNN mốc, in cặp hay nhầm
    python demo_q6_attn/char_vit.py --ve-tay   # 11 net ve tay, so CharViT / CNN / MLP
    python demo_q6_attn/char_vit.py --train --n-train 112800 --d-model 64   # ban dang dung, ~45 phut
    python demo_q6_attn/make_figures.py        # in PNG vào demo_q6_attn/out/
    python demo_q6_attn/hybrid_q5.py --train   # phương án Q5 quyết định

## Kết quả đo được

Trên đủ 10000 ảnh test của MNIST:

| model | accuracy | khi test bị xoay/lệch |
|---|---|---|
| Q3 MLP | 98.40% | — |
| Q5 convolution | 94.36% | — |
| **TinyViT (Q5 feature map + Q6 attention)** | **97.34%** | 96.07% |
| **TinyViT (ăn ảnh gốc, bỏ Q5)** | **96.72%** | 96.12% |

Cấu hình: `pool="max"`, 20000 ảnh train, 40 epoch, 1 lớp attention 32 chiều,
augmentation `jitter()` (xoay ±15°, co giãn ±15%, lệch 7% áp lên bản đồ 2 chiều).

## Case study: chữ 1 vẽ tay bị đọc thành 4

Một bạn vẽ chữ 1 (nét thẳng hơi nghiêng + "cờ" chéo dài xuống tận giữa ô) thì GUI báo
`4 (58.3%)`. Ảnh vẽ thật được cắt lại từ screenshot, lưu ở `out/chu1_ve_tay.png`, và chạy
lại trên **cùng một ảnh** cho cả 4 model:

| model | đáp án trên đúng ảnh đó (trước augmentation) |
|---|---|
| Q3 MLP | 1 = 83% (đúng) |
| Q5 convolution | **4 = 51%**, 1 = 41% (sai) |
| TinyViT | **4 = 62%**, 1 = 29% (sai) |
| hybrid (Q5 quyết) | 1 = 63% (đúng) |

Kết luận: **không phải lỗi Q6** — Q5 thuần cũng sai trên đúng ảnh đó. Nguyên nhân là hình
dạng nét, so với 10000 ảnh MNIST thì nét này gần chữ 7 (cos 0,793) và chữ 4 (cos 0,791)
hơn gần chữ 1 (cos 0,788): MNIST không có chữ 1 nào cờ dài chéo như vậy (cờ của chữ 1
rộng trung bình 8,6 px, nét này 11 px; chiều cao thì đã đúng chuẩn 20 px).

Cách sửa: thêm augmentation hình học (`jitter`) khi train. Sau đó TinyViT đọc ảnh này là
**1 với 96%** và accuracy MNIST cũng tăng 96.63% → 97.34%.

## Độ robust trên nét vẽ tay (không phải ảnh MNIST)

`python demo_q6_attn/attn_vit.py --ve-tay` dựng 18 chữ số bằng bút tròn (như vẽ trong GUI)
cộng với chữ 1 thật ở trên, rồi chạy cả 5 model trên cùng tập nét:

| model | MNIST | 19 nét vẽ tay |
|---|---|---|
| Q3 MLP | 98.40% | 12/19 = 63% |
| Q5 convolution | 94.36% | 11/19 = 58% |
| hybrid (Q5 quyết + Q6 gợi ý) | 95.37% | 12/19 = 63% |
| **TinyViT (Q6 tự quyết, trên feature map)** | **97.34%** | **13/19 = 68%** |
| **TinyViT (ăn ảnh gốc, không qua Q5)** | 96.72% | **13/19 = 68%** |

Conv của Q5 **không** giúp model robust hơn với nét vẽ tay: hai bản hòa nhau 68%, và trên
đúng chữ 1 vẽ thật thì bản ảnh gốc còn tự tin hơn (1 = 98% so với 1 = 96%). Nó chỉ giúp
hội tụ nhanh hơn một chút và cho thêm 0,6 điểm trên MNIST sạch. Đổi lại, bản ảnh gốc có
bản đồ attention ánh xạ **thẳng lên nét vẽ**, dễ kể chuyện hơn khi chiếu.

Nghĩa là khi vẽ tay, **model nào cũng sai khoảng 1/3 số nét**, kể cả Q3 của cả nhóm —
đó là khoảng cách phân phối giữa ảnh MNIST và nét vẽ, không phải Q6 làm model tệ đi.
Vài nét trong bộ này chính chủ còn mơ hồ (chữ 2 vẽ thiếu chân bị cả 5 model đọc thành 3).

## Ký tự: CharViT (47 lớp, vẫn không dùng Q5)

`char_vit.py` dùng **đúng lớp `Attention` của Q6 và đúng lớp `TinyViT` ở trên**, chỉ thêm
tham số `n_classes=47` và đổi dữ liệu sang EMNIST balanced của bạn trong nhóm
(`enhancement/emnist/data/emnist_balanced.npz`, 112.800 ảnh train / 18.800 ảnh test).
Cấu hình: 196 từ 2×2 cắt thẳng từ ảnh gốc, `pool="max"`, `d_model=64`, **112.800 ảnh train**
(dùng hết file npz), 30 epoch, jitter — tổng cộng **45.231 tham số**.
Lệnh sinh lại: `python demo_q6_attn/char_vit.py --train --n-train 112800 --epochs 30 --d-model 64`
(khoảng 45 phút CPU thuần; lần chạy thật mất 81 phút vì máy slept ~7 giờ giữa chừng).

| model | tham số | ảnh train | 18.800 ảnh test | khi bị xoay/lệch |
|---|---|---|---|---|
| **CharViT (Q6 attention)** | 45.231 | 112.800 | **84.44%** | 84.30% |
| CharViT bản nhỏ (d=32, 40k ảnh) | 15.471 | 40.000 | 79.06% | 78.18% |
| CharCNN (của bạn) | 446.000 | 112.800 | 90.14% | — |
| MLP (của bạn) | 545.000 | 112.800 | 86.82% | — |

8 cặp CharViT nhầm nhiều nhất: `L→1` (148), `q→9` (143), `f→F` (136), `O→0` (122),
`F→f` (122), `I→1` (100), `0→O` (87), `1→L` (80) — đúng những cặp bạn ấy đã liệt kê
trong README của `enhancement/emnist/`. Lớp tệ nhất vẫn là `L` (45%) và `q` (48%).

Cái được mua bằng 6 lần dữ liệu: **+5,4 điểm** (79,06 → 84,44) và độ bền — bản cũ rớt
0,9 điểm khi test bị xoay/lệch, bản mới chỉ rớt **0,14 điểm** (84,44 → 84,30), vì nó
thực sự nhìn đủ 112.800 nét khác nhau chứ không phải 40.000.

**Nhưng trên nét vẽ bằng chuột thì khoảng cách biến mất** (`--ve-tay`, 11 ký tự dựng bằng
bút tròn, cả ba model chạy trên cùng một ảnh):

| model | 11 nét vẽ tay |
|---|---|
| **CharViT** | **9/11** |
| CharCNN | 8/11 |
| MLP | 8/11 |

Cả ba cùng sai đúng 2 nét: `O`→`0` và `S`→`5` (chủ nhân bộ nét cũng mơ hồ hai ký tự này).
Nét quyết định là `q`: CharViT đọc ra `q` với 54,0% độ tin cậy, còn CNN và MLP cùng khẳng
định đó là `9`. Điểm `2` cũng vậy — CharViT 73,0% so với 46,3% của CNN.
Nghĩa là 5,7 điểm accuracy chênh lệch trên ảnh scan của EMNIST **không tái hiện khi vẽ thật**:
trên đúng loại đầu vào mà demo này sinh ra, model 45k tham số không thua model 446k tham số.

## Demo tương tác (gui.py)

Đầu cửa sổ có **2 hàng nút**. Hàng trên chọn nhiệm vụ, hàng dưới chọn model trong nhiệm vụ đó.

**Chữ số · MNIST** — 3 nút, mỗi nút ghi accuracy MNIST:

| nút | model | lưới token | ai ra quyết định |
|---|---|---|---|
| **Q6 ăn ảnh gốc** | TinyViT trên ảnh 28×28 | 14×14 = 196 | attention (head Q6) |
| **Q6 tự quyết** | TinyViT trên feature map Q5 | 13×13 = 169 | attention (head Q6) |
| **Q5 quyết, Q6 gợi ý** | hybrid, head Q5 đóng băng | 13×13 = 169 | Linear của Q5 |

**Ký tự · EMNIST** — 1 nút `Q6 attention · 47 ký tự` (CharViT, `char_vit.py`), kèm
**CNN của bạn (mốc)** trong bảng so sánh. Đổi sang đây thì cọ vẽ tự dày lên
(11 → 14 px) và ảnh vẽ được căn theo **hộp bao, cao 24/28 px** đúng chuẩn EMNIST —
dùng nguyên `enhancement/emnist/preprocess.py`, không sửa file của bạn ấy.

Vẽ một chữ bên trái, các bảng lần lượt hiện:

- **Ảnh 28×28** sau khi căn chuẩn (MNIST hay EMNIST tùy nhiệm vụ, caption đổi theo).
- **Bản đồ các "từ"** mà model thực sự nhìn: giá trị trung bình của mỗi khối 2×2
  (ảnh gốc ở chế độ "ăn ảnh gốc"/"CharViT", feature map ở hai chế độ kia; riêng hybrid là feature map
  **sau khi** đã nhân `w = 1 + α·gate`, tức đúng cái rơi vào head Q5). Ô đang chọn có viền.
- **Vùng được nhìn nhiều nhất** — trung bình cột của ma trận attention.
- **Ô đang chọn nhìn vào đâu** — hàng của ma trận attention. Bấm vào một ô để đổi ô được chọn.

Card dưới cùng: dự đoán + 5 lớp điểm cao nhất của model đang chọn (47 lớp thì nhãn là ký tự,
không phải chữ số), và bảng **"cả N model trên cùng nét vẽ"** để xem chúng có đồng ý nhau
không (mũi tên chỉ model đang chọn).

## Những gì đã học được khi làm demo này

- **Mean-pool là lỗi thiết kế, không phải lỗi train.** Bản đầu gộp 169 token bằng trung bình
  cộng, nên "vòng khép nằm ở đâu" bị xoá mất; model chỉ đạt 91.30% và nhận diện sai chữ 9
  vẽ tay (đọc thành 3 hoặc 8). Đổi sang `pool="max"` (giữ token mạnh nhất) lên 95.10% và
  đúng cả 6 chữ vẽ tay.
- **Tăng dữ liệu có hiệu quả rõ:** 8000 → 20000 ảnh, cùng kiến trúc, từ 89.10% lên 93.05%.
- **Augmentation hình học là thuốc đúng bệnh cho nét vẽ tay**, và không làm giảm accuracy
  MNIST: 96.63% → 97.34%. Xoay ±15° đủ để model không còn bám vào một kiểu viết duy nhất;
  riêng ca "vẽ 1 ra 4" ở trên khỏi luôn (4 = 62% → 1 = 96%).
- **Weight decay + label smoothing + OneCycle làm model TỆ đi** (91.30% → 75.25%) khi áp cho
  cả LayerNorm và vector vị trí trong model một lớp. Đừng thêm "cho đủ".
- Mặc định attention nhìn hai chiều (đã tắt mask tam giác) vì ảnh không có thứ tự trước sau.
  Train với `causal=True` trong `attn_vit.py` để so sánh: đó là khác biệt ViT vs GPT.
- Ma trận attention lấy ra bằng cách tính lại đúng công thức trong `models.Attention.forward`,
  đối chiếu được từng số.
- **Attention chọn vị trí để hỏi, không chọn chỗ sáng.** Ô nó nhìn thường có giá trị 0.000;
  thông tin đi về là *giá trị tại ô đó*, nên "ở đó trống" cũng là một câu trả lời có giá trị
  phân loại. Đo trên 600 ảnh: pattern attention của một ô gần như không đổi (lệch 0.0099),
  tức phần lớn là thói quen vị trí học được, phần còn lại mới theo nội dung.
- Ảnh có một **ô "attention sink"**: một ô trống ở góc trên bên phải luôn nhận lượng chú ý
  cao nhất dù không có nét nào (trung bình ~4,9% trên 300 ảnh test, so với mức đều 0,6%).
  Đây là hiện tượng có thật trong Transformer, không phải lỗi vẽ. Khi đọc bản đồ attention
  thì bỏ qua ô đó; `make_figures.py` đã chú thích sẵn trong ảnh.

## Phương án "Q5 quyết định" (hybrid_q5.py)

Không để TinyViT tự phân loại, mà cho attention **chỉ được chỉnh lại feature map** rồi đưa vào
`Linear` gốc của Q5:

    feature map -> 169 token -> Attention -> tanh(gate) -> w = 1 + alpha * g -> nhân vào feature map
    -> Linear(676-100-10) của Q5 (đóng băng) -> logits

`alpha` khởi tạo bằng 0, nên lúc bắt đầu model cho đáp án **đúng bằng Q5** (đã kiểm chứng:
93.20% = 93.20% trên cùng tập ảnh) và attention chỉ có thể giúp thêm.

Đã train và đo: hybrid đạt **95.37%** trên 10000 ảnh test, đi lên đều theo từng epoch
(94.36 → 94.47 → 94.82 → 95.37) và `|alpha|` lớn dần 0 → 0.63, tức model **tự chọn** dùng
attention. Đổi lại nó không mạnh bằng TinyViT vì head của Q5 bị đóng băng.
Xem bảng "Độ robust trên nét vẽ tay" ở trên để so cả 5 model.

Chọn để chiếu trực tiếp: hybrid an toàn hơn (sàn bảo đảm = đúng bằng Q5 cả nhóm đã tin),
TinyViT có số đẹp hơn và kể chuyện gọn hơn ("attention tự phân loại").
