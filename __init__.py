
import torch
from torch import nn
from .uppte import UPPTE
from .graph_path import GraphPath
from .snn_path import PureSNNPath

class CGSSN(nn.Module):
    def __init__(self, num_nodes, num_classes, seq_len,
                 d_model=64, snn_hidden=64, graph_hidden=64,
                 time_anchors=8, uppte_cfg=None, fusion='gated'):
        super().__init__()
        uppte_cfg = uppte_cfg or {}
        self.uppte = UPPTE(d_model=d_model, cfg=uppte_cfg)
        self.graph_path = GraphPath(d_model=d_model, hidden=graph_hidden)
        self.snn_path = PureSNNPath(d_model=d_model, hidden=snn_hidden)

        self.fusion = fusion
        if fusion == 'gated':
            self.gate = nn.Linear(2*d_model, d_model)
        self.cls = nn.Linear(d_model, num_classes)

    def forward(self, x):
        feat, stats = self.uppte(x)
        z_g, A = self.graph_path(feat)
        z_s, rate_s = self.snn_path(feat)

        if self.fusion == 'gated':
            h = torch.cat([z_g, z_s], dim=-1)
            w = torch.sigmoid(self.gate(h))
            z = w*z_g + (1.0-w)*z_s
        else:
            z = (z_g + z_s) / 2.0

        logits = self.cls(z)
        rate_g = stats['rate']                  # [B,N]
        rate_s_scalar = rate_s.mean(dim=-1)     # [B]

        return {
            'logits': logits,
            'z_g': z_g,
            'z_s': z_s,
            'attn': A,
            'rate_g': rate_g,
            'rate_s': rate_s_scalar,
            'gate': stats['gate'],
            'rate_norm': stats['rate_norm'],
        }
