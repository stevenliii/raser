from __future__ import annotations

from torch import Tensor, nn

from .cross_attention import CrossAttentionFusion
from .inputs import FusionInputs, segment_mean


class ContextSelector(nn.Module):
    def __init__(self, input_dim: int, attention_dim: int = 256, heads: int = 4):
        super().__init__()
        self.fusion = CrossAttentionFusion(input_dim, attention_dim, heads)
        self.w_score = nn.Linear(attention_dim, 1)

    def forward(self, inputs: FusionInputs) -> Tensor:
        z_attn, values = self.fusion(inputs.context, inputs.repository)
        candidates = segment_mean(values, inputs.segments, len(inputs.candidates))
        return self.w_score(candidates * z_attn.mean(0)).squeeze(-1)
