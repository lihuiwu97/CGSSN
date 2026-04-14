
import torch
from torch import nn

class LIF(nn.Module):
    def __init__(self, beta=0.9, v_th=1.0):
        super().__init__()
        self.beta = beta
        self.v_th = nn.Parameter(torch.tensor(float(v_th)))

    def forward(self, x):
        B,T,D = x.shape
        u = x.new_zeros(B, D)
        spikes = []
        for t in range(T):
            u = self.beta*u + x[:,t,:]
            s = torch.sigmoid(5*(u - self.v_th))
            u = u - self.v_th*s
            spikes.append(s)
        S = torch.stack(spikes, dim=1)
        rate = S.mean(dim=1)
        return S, rate

class SNNStack(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.lif1 = LIF(beta=0.9, v_th=1.0)
        self.lif2 = LIF(beta=0.9, v_th=1.0)

    def forward(self, x):
        h1 = self.fc1(x)
        s1, r1 = self.lif1(h1)
        h2 = self.fc2(s1)
        s2, r2 = self.lif2(h2)
        return s2, (r1+r2)/2
