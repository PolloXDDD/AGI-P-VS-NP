"""S2: entity slots, causal temporal hierarchy and latent predictive learning."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

WIDTH = 24
SLOTS = 4
HORIZONS = (1, 4, 16)
HISTORY = 16
ACTIONS = 9
CHANNELS = 8


class SlotAttention(nn.Module):
    """Iterative competitive binding with learned queries and spatial priors."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(CHANNELS, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH)
        )
        self.seeds = nn.Parameter(0.2 * torch.randn(SLOTS, WIDTH))
        self.centres = nn.Parameter(
            torch.tensor([[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]])
        )
        self.keys = nn.Linear(WIDTH, WIDTH, bias=False)
        self.queries = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH, bias=False))
        self.values = nn.Linear(WIDTH, WIDTH, bias=False)
        self.cell = nn.GRUCell(WIDTH, WIDTH)
        self.refine = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH * 2), nn.GELU(), nn.Linear(WIDTH * 2, WIDTH)
        )

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        batch = len(obs)
        x = self.embed(obs)
        k, v = self.keys(x), self.values(x)
        slots = self.seeds.expand(batch, -1, -1)
        prior = -1.4 * (obs[:, :, None, :2] - self.centres).square().sum(-1)
        for _ in range(3):
            logits = (k @ self.queries(slots).transpose(1, 2)) * WIDTH**-0.5 + prior
            binding = logits.softmax(-1)
            weights = F.normalize(binding + 1e-8, p=1, dim=1)
            updates = weights.transpose(1, 2) @ v
            slots = self.cell(updates.flatten(0, 1), slots.flatten(0, 1)).view(batch, SLOTS, WIDTH)
            slots = slots + self.refine(slots)
        return slots, binding


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.slots = SlotAttention()
        self.frame = nn.Sequential(nn.Linear(SLOTS * WIDTH, WIDTH), nn.LayerNorm(WIDTH))
        self.temporal = nn.ModuleList(
            nn.Sequential(nn.Linear(4 * WIDTH, WIDTH), nn.LayerNorm(WIDTH), nn.GELU())
            for _ in range(2)
        )

    def forward(self, obs: Tensor) -> tuple[list[Tensor], Tensor]:
        # B × frames × sensor sites × channels. Only the past can enter z_t.
        batch, length = obs.shape[:2]
        slots, _ = self.slots(obs.flatten(0, 1))
        z = self.frame(slots.flatten(1)).reshape(batch, length, WIDTH)
        levels = [z]
        for stride, layer in zip((1, 4), self.temporal, strict=True):
            past = torch.cat([z[:, :1].expand(-1, 3 * stride, -1), z], dim=1)
            windows = torch.cat(
                [past[:, i * stride : i * stride + length] for i in range(4)], dim=-1
            )
            z = layer(windows)
            levels.append(z)
        return levels, slots.view(batch, length, SLOTS, WIDTH)


def spread(z: Tensor) -> Tensor:
    """Variance floor and off-diagonal covariance penalty (VICReg style)."""
    centered = z.flatten(0, -2) - z.flatten(0, -2).mean(0)
    cov = centered.T @ centered / max(len(centered) - 1, 1)
    variance = torch.relu(0.55 - (cov.diagonal() + 1e-4).sqrt()).mean()
    off_diagonal = cov - torch.diag(cov.diagonal())
    return variance + 0.025 * off_diagonal.square().sum() / cov.size(0)


@dataclass
class Loss:
    objective: Tensor
    errors: Tensor
    penalty: Tensor
    std: Tensor


class JEPA(nn.Module):
    """Multi-horizon Gaussian latent prediction with a stop-gradient EMA target."""

    def __init__(self):
        super().__init__()
        self.online = Encoder()
        self.target = deepcopy(self.online).requires_grad_(False)
        self.predictors = nn.ModuleList(
            nn.Sequential(nn.Linear(WIDTH + ACTIONS * h, 96), nn.GELU(), nn.Linear(96, WIDTH))
            for h in HORIZONS
        )

    @torch.no_grad()
    def update_target(self, rate: float = 0.025) -> None:
        for target, online in zip(self.target.parameters(), self.online.parameters(), strict=True):
            target.lerp_(online, rate)

    def loss(self, observations: Tensor, actions: Tensor) -> Loss:
        batch, length = observations.shape[:2]
        if length < HISTORY + max(HORIZONS) or actions.shape != (batch, length - 1, ACTIONS):
            raise ValueError("need contiguous sequences and one action per transition")
        levels, _ = self.online(observations)
        with torch.no_grad():
            future, _ = self.target(observations)
        errors = []
        for i, h in enumerate(HORIZONS):
            # Higher levels predict the next finer level. Level zero predicts itself.
            t = HISTORY - 1
            a = actions[:, t:].unfold(1, h, 1).transpose(-1, -2).flatten(2)
            src = torch.cat([levels[i][:, t:-h], a], dim=-1)
            predicted = self.predictors[i](src)
            goal = future[max(0, i - 1)][:, t + h :]
            errors.append((predicted - goal).square().mean((1, 2)))
        mse = torch.stack(errors, dim=-1)
        penalty = torch.stack([spread(z) for z in levels]).mean()
        std = levels[0].flatten(0, 1).std(0, unbiased=False).mean()
        return Loss(mse.mean() + 1.8 * penalty, mse, penalty, std)

    @torch.no_grad()
    def sense(self, frame: Tensor) -> tuple[Tensor, Tensor]:
        slots, _ = self.online.slots(frame.unsqueeze(0))
        return self.online.frame(slots.flatten(1))[0], slots[0]

    @torch.no_grad()
    def error(self, z: Tensor, action: Tensor, following: Tensor) -> float:
        guess = self.predictors[0](torch.cat((z, action)))
        target, _ = self.target(following[None, None])
        return float((guess - target[0][0, 0]).square().mean())
