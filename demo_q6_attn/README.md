# Demo Q6: attention nhìn vào đâu trên chữ số

Thư mục **tách rời**, chỉ ĐỌC `models.py`, `backend.py`, `data/`, `demo/weights/q5_conv.pt`.
Không sửa và không ghi vào bất kỳ thư mục nào khác.

Bốn file: `attn_vit.py` (model + train), `gui.py` (cửa sổ vẽ), `make_figures.py` (PNG cho slide),
`hybrid_q5.py` (phương án "Q5 quyết định").

## Ý tưởng

Q5 biến ảnh 28×28 thành feature map 26×26 bằng kernel 3×3.
Ở đây ta coi **mỗi ô 2×2 của feature map là một "từ"** → được 13×13 = 169 token.
`Attention` của Q6 (dùng nguyên code trong `models.py`) quyết định: khi phân loại chữ số,
model dồn sự chú ý vào vùng nét nào. Đây là bản thu nhỏ của Vision Transformer.

## Chạy

Từ thư mục gốc của project, với môi trường `cs188`:

    python demo_q6_attn/gui.py                 # demo tương tác (weights đã train sẵn)
    python demo_q6_attn/attn_vit.py            # in accuracy hiện tại
    python demo_q6_attn/attn_vit.py --train    # train lại, ~5 phút
    python demo_q6_attn/attn_vit.py --ve-tay   # đo 19 nét vẽ tay, so 4 model
    python demo_q6_attn/make_figures.py        # in PNG vào demo_q6_attn/out/
    python demo_q6_attn/hybrid_q5.py --train   # phương án Q5 quyết định

## Kết quả đo được

Trên đủ 10000 ảnh test của MNIST:

| model | accuracy |
|---|---|
| Q3 MLP | 98.40% |
| Q5 convolution | 94.36% |
| **TinyViT (Q5 feature map + Q6 attention)** | **97.34%** |

Cấu hình: `pool="max"`, 20000 ảnh train, 40 epoch, 1 lớp attention 32 chiều,
augmentation `jitter()` (xoay ±15°, co giãn ±15%, lệch 7% áp lên feature map).
Khi đo ngay trên tập test nhưng bị xoay/lệch ngẫu nhiên: **96.07%**.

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
cộng với chữ 1 thật ở trên, rồi chạy cả 4 model trên cùng tập nét:

| model | MNIST | 19 nét vẽ tay |
|---|---|---|
| Q3 MLP | 98.40% | 12/19 = 63% |
| Q5 convolution | 94.36% | 11/19 = 58% |
| hybrid (Q5 quyết + Q6 gợi ý) | 95.37% | 12/19 = 63% |
| **TinyViT (Q6 tự quyết)** | **97.34%** | **13/19 = 68%** |

Nghĩa là khi vẽ tay, **model nào cũng sai khoảng 1/3 số nét**, kể cả Q3 của cả nhóm —
đó là khoảng cách phân phối giữa ảnh MNIST và nét vẽ, không phải Q6 làm model tệ đi.
Vài nét trong bộ này chính chủ còn mơ hồ (chữ 2 vẽ thiếu chân bị cả 4 model đọc thành 3).

## Demo tương tác (gui.py)

Vẽ một chữ số bên trái. Ba bảng bên phải hiện lần lượt:

- **Ảnh 28×28** đã căn trọng tâm, đúng chuẩn MNIST.
- **Feature map 26×26** của Q5 (đỏ = dương, lục = âm), có viền trắng quanh ô đang được chọn.
- **Vùng nào ĐƯỢC nhìn nhiều nhất** — trung bình cột của ma trận attention,
  tức là vùng nét nào nhận sự chú ý từ cả 169 ô.

Bấm vào một ô trên feature map: bảng thứ tư hiện **ô đó đang NHIN những vùng nào**
(hàng của ma trận attention). Đây chính là câu hỏi "it nhìn cat 99%" nhưng bằng ảnh.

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
Xem bảng "Độ robust trên nét vẽ tay" ở trên để so cả 4 model.

Chọn để chiếu trực tiếp: hybrid an toàn hơn (sàn bảo đảm = đúng bằng Q5 cả nhóm đã tin),
TinyViT có số đẹp hơn và kể chuyện gọn hơn ("attention tự phân loại").
