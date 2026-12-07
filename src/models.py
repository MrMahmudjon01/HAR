"""Uchta asosiy model (CNN, LSTM, CNN-LSTM) va qo'shimcha GRU.

Hamma modellar kirishni (batch, 128, C) shaklida oladi.
CNN qismlari uni o'zi (batch, C, 128) ga o'giradi: Conv1d kanallarni birinchi kutadi.
"""
import torch
from torch import nn


def conv_block(c_in, c_out, k):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, k, padding=k // 2),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
    )


class CNN1D(nn.Module):
    """A. 1D-CNN: qisqa lokal naqshlarni topadi, to'liq parallel."""

    def __init__(self, in_ch=9, n_classes=6, width=64):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            conv_block(in_ch, w, 5),
            conv_block(w, w, 5),
            nn.MaxPool1d(2),
            conv_block(w, 2 * w, 3),
            nn.AdaptiveAvgPool1d(1),  # Global Average Pooling
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(2 * w, n_classes))

    def forward(self, x):                # x: (B, 128, C)
        x = x.transpose(1, 2)            # → (B, C, 128)
        return self.head(self.features(x))


class RNNClassifier(nn.Module):
    """B. LSTM (yoki GRU): signalni qadam-baqadam o'qiydi, oxirgi holatdan tasniflaydi."""

    def __init__(self, in_ch=9, n_classes=6, hidden=64, layers=2, cell="lstm"):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(in_ch, hidden, num_layers=layers, batch_first=True, dropout=0.3)
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(hidden, n_classes))

    def forward(self, x):                # x: (B, 128, C)
        out, _ = self.rnn(x)
        return self.head(out[:, -1])     # oxirgi qadam holati h_128


class CNNLSTM(nn.Module):
    """C. CNN-LSTM: CNN naqshlarni ajratib, ketma-ketlikni 2 marta qisqartiradi,
    LSTM ularning tartibini o'rganadi."""

    def __init__(self, in_ch=9, n_classes=6, hidden=64):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_ch, 64, 5),
            conv_block(64, 64, 5),
            nn.MaxPool1d(2),             # 128 → 64 qadam
        )
        self.lstm = nn.LSTM(64, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(hidden, n_classes))

    def forward(self, x):                # x: (B, 128, C)
        f = self.features(x.transpose(1, 2))   # (B, 64, 64)
        out, _ = self.lstm(f.transpose(1, 2))  # (B, 64 qadam, 64 belgi)
        return self.head(out[:, -1])


MODELS = {
    "CNN": lambda c: CNN1D(c),
    "LSTM": lambda c: RNNClassifier(c, cell="lstm"),
    "CNN-LSTM": lambda c: CNNLSTM(c),
    "GRU": lambda c: RNNClassifier(c, cell="gru"),
    "CNN-wide": lambda c: CNN1D(c, width=128),   # v2: telefon uchun kattaroq CNN
}


def build(name, in_ch=9):
    return MODELS[name](in_ch)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for n in MODELS:
        m = build(n)
        out = m(torch.randn(2, 128, 9))
        print(f"{n:9s} parametrlar: {count_params(m):6d}  chiqish: {tuple(out.shape)}")
