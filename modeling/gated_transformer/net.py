"""Two independent temporal Transformers and a learned, two-expert gate."""
from __future__ import annotations
import math
import torch
from torch import nn
from .data import INTRA_DIM, INTER_DIM


class TemporalExpert(nn.Module):
    def __init__(self, input_dim: int, d_model: int=32, heads: int=4,
                 layers: int=1, dropout: float=0.15):
        super().__init__()
        if d_model % heads != 0:
            raise ValueError('d_model must divide heads')
        self.input = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        block = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads,
                                            dim_feedforward=2*d_model,
                                            dropout=dropout, activation='gelu',
                                            batch_first=True, norm_first=False)
        self.time_encoder = nn.TransformerEncoder(block, num_layers=layers,
                                                   enable_nested_tensor=False)
        self.output = nn.Linear(d_model, 1)
        self.d_model = d_model

    def forward(self, x, valid):
        if not torch.all(valid.any(dim=1)):
            raise ValueError('Every trial must have a valid window')
        _, steps, _ = x.shape
        h = self.input(x)
        positions = torch.arange(steps, dtype=h.dtype, device=h.device).unsqueeze(1)
        half = torch.arange(0, self.d_model, 2, dtype=h.dtype, device=h.device)
        freqs = torch.exp(-math.log(10000.0)*half/self.d_model)
        positional = torch.zeros((steps, self.d_model), device=h.device, dtype=h.dtype)
        positional[:, 0::2] = torch.sin(positions*freqs)
        positional[:, 1::2] = torch.cos(positions*freqs[:self.d_model//2])
        h = self.time_encoder(h + positional.unsqueeze(0), src_key_padding_mask=~valid)
        pooled = (h * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True)
        return pooled, self.output(pooled).squeeze(-1)


class GatedTwoTransformer(nn.Module):
    def __init__(self, d_model: int=32, heads: int=4, layers: int=1, dropout:float=0.15):
        super().__init__()
        self.intra = TemporalExpert(INTRA_DIM, d_model, heads, layers, dropout)
        self.inter = TemporalExpert(INTER_DIM, d_model, heads, layers, dropout)
        self.gate = nn.Sequential(nn.Linear(2*d_model, 16), nn.GELU(),
                                  nn.Linear(16, 2))

    def forward(self, intra, inter, mask):
        embedding_a, pred_a = self.intra(intra, mask)
        embedding_b, pred_b = self.inter(inter, mask)
        gate = torch.softmax(self.gate(torch.cat([embedding_a, embedding_b], dim=-1)), dim=-1)
        experts = torch.stack([pred_a, pred_b], dim=-1)
        pred = (gate*experts).sum(dim=-1)
        return {'prediction': pred, 'expert_intra': pred_a,
                'expert_inter': pred_b, 'gate': gate}
