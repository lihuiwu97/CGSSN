
import torch
from torch import nn

def robust_kernel(dt, kind='huber', c=2.0, b=2.0, sigma=2.0):
    t = torch.abs(dt)
    if kind == 'huber':
        w = torch.where(t < c, 1.0 - (t*t)/(2*(c**2)+1e-6), (c/(t+1e-6)))
        return torch.clamp(w, 0.0, 1.0)
    elif kind == 'laplace':
        return torch.exp(-t / b)
    else:
        return torch.exp(-(t*t)/(2*sigma*sigma))

class UPPTE(nn.Module):
    def __init__(self, d_model, cfg):
        super().__init__()
        self.kernel = cfg.get('kernel','huber')
        self.huber_c = float(cfg.get('huber_c',2.0))
        self.laplace_b = float(cfg.get('laplace_b',2.0))
        self.sigma = float(cfg.get('sigma',2.0))
        self.gate = nn.Parameter(torch.tensor(float(cfg.get('gate_init',0.5))))
        self.srn_eps = float(cfg.get('srn_eps',1e-6))
        self.embed = nn.Linear(2, d_model)

    def forward(self, x):
        B,T,N,_ = x.shape
        x = torch.clamp(x, 0.0, 2.0)
        x = x / (x.amax(dim=(1,2,3), keepdim=True) + 1e-6)  # UP-Norm

        g = torch.sigmoid(self.gate)  # P-Gate scalar
        uni = g * x[...,0:1] + (1.0-g) * x[...,1:2]  # [B,T,N,1]

        t_idx = torch.arange(T, device=x.device).float()
        dt = t_idx[None,:,None] - t_idx[:,None,None]  # [T,T,1]
        kern = robust_kernel(dt, self.kernel, self.huber_c, self.laplace_b, self.sigma).squeeze(-1)
        kern = kern / (kern.sum(dim=-1, keepdim=True) + 1e-6)

        lam = torch.einsum('btn1,tt->btn1', uni, kern)
        p = 1.0 - torch.exp(-lam)
        spikes = torch.bernoulli(p.clamp(0.0, 0.95)).detach()

        feat = self.embed(x) * spikes
        rate = spikes.mean(dim=1).squeeze(-1)  # [B,N]
        rate_norm = rate / (rate.mean(dim=-1, keepdim=True) + self.srn_eps)  # SRN stats
        return feat, {'spikes': spikes, 'rate': rate, 'rate_norm': rate_norm, 'gate': g}
