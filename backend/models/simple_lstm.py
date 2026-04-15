import torch
import torch.nn as nn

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