# Demo: vẽ số và dự đoán (Q3 vs Q5)

Chạy từ thư mục gốc của project:

    python demo/demo.py

- Lần đầu chạy sẽ train 2 model (~1,5 phút) và lưu vào `demo/weights/`; các lần sau mở ngay.
- `python demo/demo.py --retrain` để train lại từ đầu.
- Cần `tkinter` (có sẵn trong Python), `torch`, `numpy`.

Vẽ một chữ số vào khung bên trái; kết quả của Q3 (MLP) và Q5 (convolution) hiện bên phải,
kèm kernel và feature map của Q5 ở phía dưới.
