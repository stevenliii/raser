from __future__ import annotations

from torch import Tensor, nn


class CrossAttentionFusion(nn.Module):
    def __init__(self, input_dim: int, attention_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = attention_dim // heads
        self.w_q = nn.Linear(input_dim, attention_dim, bias=False)
        self.w_k = nn.Linear(input_dim, attention_dim, bias=False)
        self.w_v = nn.Linear(input_dim, attention_dim, bias=False)

    def split_heads(self, x: Tensor) -> Tensor:
        return x.view(-1, self.heads, self.head_dim).transpose(0, 1)

    def forward(self, context: Tensor, repository: Tensor) -> tuple[Tensor, Tensor]:
        values = self.w_v(repository)
        q = self.split_heads(self.w_q(context))
        k = self.split_heads(self.w_k(repository))
        v = self.split_heads(values)
        weights = (q @ k.transpose(1, 2) / self.head_dim**0.5).softmax(-1)
        z_attn = (weights @ v).transpose(0, 1).flatten(1)
        return z_attn, values
