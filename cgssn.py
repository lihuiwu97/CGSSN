
import torch
from torch import nn
from .spike_layers import SNNStack

class PureSNNPath(nn.Module):
    def __init__(self, d_model, hidden):
        super().__init__()
        self.proj = nn.Linear(d_model, hidden)
        self.snn = SNNStack(hidden, hidden, d_model)

    def forward(self, H):
        x = H.mean(dim=2)
        x = self.proj(x)
        S, rate = self.snn(x)
        z_s = S.mean(dim=1)
        return z_s, rate
