import torch
import torch.nn as nn

HYPERPARAMS = [
    {"key": "window_size",   "type": "int",   "label": "Window size",    "default": 30,   "min": 10,   "max": 100},
    {"key": "hidden_size_1", "type": "int",   "label": "Hidden size 1",  "default": 128,  "min": 16,   "max": 512},
    {"key": "hidden_size_2", "type": "int",   "label": "Hidden size 2",  "default": 64,   "min": 16,   "max": 512},
    {"key": "dropout",       "type": "float", "label": "Dropout",        "default": 0.2,  "min": 0.0,  "max": 0.5},
    {"key": "epochs",        "type": "int",   "label": "Epochs",         "default": 50,   "min": 10,   "max": 500},
    {"key": "lr",            "type": "float", "label": "Learning rate",  "default": 1e-3, "min": 1e-5, "max": 0.1},
    {"key": "batch_size",    "type": "int",   "label": "Batch size",     "default": 64,   "min": 16,   "max": 1024},
    {"key": "weight_decay",  "type": "float", "label": "Weight decay",   "default": 1e-4, "min": 0.0,  "max": 0.1},
    {"key": "grad_clip",     "type": "float", "label": "Grad clip",      "default": 1.0,  "min": 0.0,  "max": 10.0},
]


class StackLSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size_1=128, hidden_size_2=64, dropout=0.2):
        super().__init__()
        
        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size_1,
            batch_first=True
        )
        self.lstm2 = nn.LSTM(
            input_size=hidden_size_1,
            hidden_size=hidden_size_2,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size_2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        
        x, _ = self.lstm1(x)
        x, (h_n, c_n) = self.lstm2(x)
        last_hidden_state = h_n[-1]
        out = self.dropout(last_hidden_state)
        
        return self.fc(out)  # last timestep