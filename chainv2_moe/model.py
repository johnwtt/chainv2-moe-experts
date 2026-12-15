"""Mixture of experts over an existing telemetry encoder's pooled output."""

import torch
from torch import nn
from torch.nn import functional as F

CLASSES = (
    "benign", "brute_force", "c2_tasking_beacon", "exfiltration",
    "exploitation", "l2_attack", "lateral_movement", "recon_scan",
)
EXPERTS = CLASSES[1:]
SPECIALISTS = ("c2_tasking_beacon", "exfiltration", "lateral_movement")


class ChainMoE(nn.Module):
    """Shared representation with one independently parameterized head per attack family."""

    def __init__(self, hidden_size: int, expert_width: int = 128, specialists=None):
        super().__init__()
        self.specialists = tuple(specialists) if specialists is not None else None
        self.gate = nn.Linear(hidden_size, len(EXPERTS))
        self.experts = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(hidden_size, expert_width), nn.GELU(),
                nn.Linear(expert_width, len(CLASSES)),
            )
            for name in EXPERTS
        })

    def forward(self, pooled: torch.Tensor):
        gate_logits = self.gate(pooled)
        weights = gate_logits.softmax(dim=-1)
        expert_logits = torch.stack([self.experts[name](pooled) for name in EXPERTS], dim=1)
        logits = (weights.unsqueeze(-1) * expert_logits).sum(dim=1)
        return logits, gate_logits, expert_logits

    def training_loss(self, outputs, labels: torch.Tensor):
        """Train the mixture, supervise attack routing, and fit the three specialist heads."""
        logits, gate_logits, expert_logits = outputs
        loss = F.cross_entropy(logits, labels)
        # Benign contributes to the final classifier and every specialist's negatives.
        attacks = labels.ne(0)
        if attacks.any():
            loss = loss + 0.3 * F.cross_entropy(gate_logits[attacks], labels[attacks] - 1)

        specialist_losses = []
        active_specialists = self.specialists if self.specialists is not None else SPECIALISTS
        for family in active_specialists:
            index = CLASSES.index(family)
            expert = expert_logits[:, index - 1, :]
            others = torch.cat((expert[:, :index], expert[:, index + 1:]), dim=1)
            log_odds = expert[:, index] - others.logsumexp(dim=1)
            positive = labels.eq(index)
            per_row = F.binary_cross_entropy_with_logits(
                log_odds, positive.to(log_odds.dtype), reduction="none"
            )
            # When both labels occur, weigh the loss equally across positives and negatives
            # so a large benign class cannot drown out the specialist's positives.
            groups = [per_row[mask].mean() for mask in (positive, ~positive) if mask.any()]
            specialist_losses.append(torch.stack(groups).mean())
        load = gate_logits.softmax(dim=-1).mean(dim=0)
        balance = load.var(unbiased=False) / load.mean().square()
        return loss + 0.3 * torch.stack(specialist_losses).mean() + 0.05 * balance
