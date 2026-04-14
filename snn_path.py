
import torch
from torch import nn

class GraphPath(nn.Module):
    def __init__(self, d_model, hidden):
        super().__init__()
        self.proj = nn.Linear(d_model, hidden)
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, hidden, bias=False)
        self.out = nn.Linear(hidden, d_model)

    def forward(self, H):
        X = self.proj(H)
        Q, K, V = self.q(X), self.k(X), self.v(X)
        attn = torch.einsum('btnd,btmd->btnm', Q, K) / (X.shape[-1] ** 0.5)
        A = torch.softmax(attn, dim=-1)
        Y = torch.einsum('btnm,btmd->btnd', A, V)
        Y = self.out(Y)
        z_g = Y.mean(dim=2).mean(dim=1)
        return z_g, A
