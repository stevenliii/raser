"""The Exp. 4 fusion encoder E_phi: heterogeneous agent state in, a score per code entity out.

Context side (the attention queries), one vector per item, each tagged with its source:
  task         the issue text, in chunks
  code         code the agent has viewed or edited
  history      its recent actions
  observation  the latest tool output

Repository side (keys and values): candidate code entities from the task's code index, each
tagged with binary structural flags (in a file the agent has opened, a graph neighbour of
code it has opened, named in the issue, already shown to the model).

ContextSelector (cross_attention.py, selector.py) fuses the two with cross-attention and
scores every candidate. The top-k entities become the text block Gemma sees, so z_t reaches
the policy through what it reads rather than as soft-prompt vectors (vLLM can't take those
alongside chat, tools and prefix caching).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from .inputs import FusionInputs
from .selector import ContextSelector

CONTEXT_TYPES = ('task', 'code', 'history', 'observation')
CANDIDATE_FLAGS = ('in_viewed_file', 'graph_neighbor', 'named_in_issue', 'shown_before')


class FusionEncoder(nn.Module):
    def __init__(self, input_dim: int, attention_dim: int = 256, heads: int = 4):
        super().__init__()
        self.config = {'input_dim': input_dim, 'attention_dim': attention_dim, 'heads': heads}
        # Mean-pooled token embeddings have very different norms for short and long texts.
        self.context_norm = nn.LayerNorm(input_dim)
        self.candidate_norm = nn.LayerNorm(input_dim)
        self.context_type = nn.Embedding(len(CONTEXT_TYPES), input_dim)
        self.candidate_flags = nn.Linear(len(CANDIDATE_FLAGS), input_dim, bias=False)
        nn.init.normal_(self.context_type.weight, std=0.02)
        nn.init.normal_(self.candidate_flags.weight, std=0.02)
        self.selector = ContextSelector(input_dim, attention_dim, heads)

    def forward(self, context: Tensor, context_types: Tensor, candidates: Tensor, flags: Tensor) -> Tensor:
        """Scores for each candidate. context [n, d], context_types [n], candidates [m, d], flags [m, F]."""
        context = self.context_norm(context.float()) + self.context_type(context_types)
        candidates = self.candidate_norm(candidates.float()) + self.candidate_flags(flags.float())
        inputs = FusionInputs(
            context=context,
            repository=candidates,
            segments=torch.arange(len(candidates), device=candidates.device),
            candidates=[''] * len(candidates),
        )
        return self.selector(inputs)

    def save(self, path: Path, **metadata) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'config': self.config, 'state_dict': self.state_dict(), 'metadata': metadata}, path)

    @classmethod
    def load(cls, path: Path, map_location: str = 'cpu') -> tuple['FusionEncoder', dict]:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(**checkpoint['config'])
        model.load_state_dict(checkpoint['state_dict'])
        return model, checkpoint.get('metadata', {})
