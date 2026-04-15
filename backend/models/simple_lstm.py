import torch
import torch.nn as nn

HYPERPARAMS = [
    {"key": "hidden_size", "type": "int",   "label": "Hidden size",    "default": 64,   "min": 16,   "max": 512},
    {"key": "num_layers",  "type": "int",   "label": "LSTM layers",    "default": 2,    "min": 1,    "max": 4},
    {"key": "dropout",     "type": "float", "label": "Dropout",        "default": 0.2,  "min": 0.0,  "max": 0.5},
    {"key": "epochs",      "type": "int",   "label": "Epochs",         "default": 50,   "min": 10,   "max": 500},
    {"key": "lr",          "type": "float", "label": "Learning rate",  "default": 1e-3, "min": 1e-5, "max": 0.1},
    {"key": "batch_size",  "type": "int",   "label": "Batch size",     "default": 64,   "min": 16,   "max": 1024},
]


class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (batch, seq_len, input_size)  OR  (batch, input_size) — see note below
        if x.dim() == 2:
            x = x.unsqueeze(1)  # treat flat features as seq_len=1
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])  # last timestep