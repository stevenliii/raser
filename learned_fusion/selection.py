from __future__ import annotations

import torch
from torch import Tensor


def greedy_top_k(logits: Tensor, k: int) -> Tensor:
    return logits.detach().topk(min(k, logits.numel())).indices


def sample_top_k(logits: Tensor, k: int) -> Tensor:
    gumbel = -torch.empty_like(logits).exponential_().log()
    return greedy_top_k(logits + gumbel, k)


def selection_log_prob(logits: Tensor, indices: Tensor) -> Tensor:
    chosen = logits[indices]
    unchosen = torch.ones_like(logits, dtype=torch.bool)
    unchosen[indices] = False
    remaining = torch.logcumsumexp(chosen.flip(0), 0).flip(0)
    denominators = torch.logaddexp(remaining, logits[unchosen].logsumexp(0))
    return (chosen - denominators).sum()


def assemble_context(candidates: list[str], indices: Tensor) -> str:
    return '\n\n'.join(candidates[i] for i in indices.tolist())


def group_advantages(rewards: Tensor, eps: float = 1e-6) -> Tensor:
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + eps)


def reinforce_loss(log_probs: Tensor, rewards: Tensor) -> Tensor:
    return -(group_advantages(rewards) * log_probs).mean()
