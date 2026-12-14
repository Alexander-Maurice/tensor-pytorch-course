from torch import nn


class ForecastModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        _, hidden = self.gru(x)
        return self.head(hidden[-1])
