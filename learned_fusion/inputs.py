from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class RepositoryPart:
    features: Tensor
    segments: Tensor
    texts: list[str]


@dataclass
class FusionInputs:
    context: Tensor
    repository: Tensor
    segments: Tensor
    candidates: list[str]


def build_inputs(context_parts: list[Tensor], repository_parts: list[RepositoryPart]) -> FusionInputs:
    segments = []
    candidates: list[str] = []
    for part in repository_parts:
        segments.append(part.segments + len(candidates))
        candidates += part.texts
    return FusionInputs(
        context=torch.cat(context_parts),
        repository=torch.cat([part.features for part in repository_parts]),
        segments=torch.cat(segments),
        candidates=candidates,
    )


def segment_mean(features: Tensor, segments: Tensor, num_segments: int) -> Tensor:
    sums = features.new_zeros(num_segments, features.size(1)).index_add_(0, segments, features)
    counts = features.new_zeros(num_segments).index_add_(0, segments, features.new_ones(len(segments)))
    return sums / counts.clamp(min=1)[:, None]
