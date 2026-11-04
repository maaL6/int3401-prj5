"""
Hai mô hình nhận dạng ký tự 28x28:

  - CharCNN: CNN thật sự (Conv-BN-ReLU x5, MaxPool, Dropout). Mạng chính.
  - MLPBaseline: MLP kiểu Q3, dùng làm mốc so sánh.

Cả hai nhận ảnh trong [0, 1] với shape (N, 1, 28, 28) hoặc (N, 784) và tự chuẩn hóa
bên trong, nên lúc demo chỉ cần đưa ảnh [0, 1] vào. Đầu ra là logit (N, num_classes).
"""
import torch
from torch import nn

# trung bình / độ lệch chuẩn pixel của EMNIST
MEAN, STD = 0.1751, 0.3332


def _block(cin, cout):
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]


class CharCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            *_block(1, 32), *_block(32, 32), nn.MaxPool2d(2),     # 28 -> 14
            *_block(32, 64), *_block(64, 64), nn.MaxPool2d(2),    # 14 -> 7
            *_block(64, 128), nn.MaxPool2d(2),                    # 7 -> 3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = x.reshape(-1, 1, 28, 28)
        return self.classifier(self.features((x - MEAN) / STD))


class MLPBaseline(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net((x.reshape(-1, 784) - MEAN) / STD)


ARCHS = {"cnn": CharCNN, "mlp": MLPBaseline}


def build(arch, num_classes):
    return ARCHS[arch](num_classes)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def save(path, model, arch, chars, test_acc, extra=None):
    torch.save({"arch": arch, "state": model.state_dict(), "chars": list(chars),
                "test_acc": test_acc, **(extra or {})}, path)


def load(path, map_location="cpu"):
    """Trả về (model ở chế độ eval, chars, test_acc)."""
    saved = torch.load(path, map_location=map_location)
    model = build(saved["arch"], len(saved["chars"]))
    model.load_state_dict(saved["state"])
    return model.eval(), saved["chars"], saved["test_acc"]
