"""AquaPatch A4 forecasting model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .components import Branch, SmallTargetHead, coarse_history
from .revin import RevIN

TARGET_NAMES = ("Temperature", "pH", "DO")
TARGET_INDICES = (0, 1, 4)
POND_INPUT_NAMES = ("Temperature", "pH", "EC", "ORP", "DO", "TU", "TAN")
NEON_INPUT_NAMES = ("Temperature", "pH", "EC", "Chlorophyll", "DO", "fDOM", "TU")
JOINT_HORIZONS_MINUTES = (15, 30, 60, 90)


@dataclass(frozen=True)
class AquaPatchConfig:
    lookback: int = 72
    mode: str = "full"
    dropout: float = 0.05


class _Expert(nn.Module):
    """One prediction branch with its own normalization and target heads."""

    def __init__(self, lookback: int, dropout: float, *, fast: bool):
        super().__init__()
        self.lookback = lookback
        self.fast = fast
        self.revin = RevIN(7, affine=True, eps=1e-5)
        if fast:
            self.local_embedding = nn.Embedding(7, 24)
            self.local_branch = Branch(24, 4, 2, (1, 2), False, dropout)
        else:
            self.context_embedding = nn.Embedding(7, 16)
            self.context_branch = Branch(16, 2, 1, (1, 4), True, dropout)

        self.horizon_embedding = nn.Embedding(4, 8)
        self.time_projection = nn.Sequential(nn.Linear(2, 4), nn.SiLU())
        nn.init.zeros_(self.time_projection[0].weight)
        nn.init.zeros_(self.time_projection[0].bias)
        if fast:
            self.local_heads = nn.ModuleDict(
                {target: SmallTargetHead(36) for target in TARGET_NAMES}
            )
        else:
            self.context_heads = nn.ModuleDict(
                {target: SmallTargetHead(28) for target in TARGET_NAMES}
            )

    def forward(self, history: Tensor, time_marks: Tensor | None = None) -> Tensor:
        if history.ndim != 3 or history.shape[1:] != (self.lookback, 7):
            raise ValueError(f"Expected history with shape [batch, {self.lookback}, 7]")

        normalized, _, std = self.revin.norm_with_stats(history)
        slots = torch.arange(4, device=history.device)
        horizon = self.horizon_embedding(slots)[None].expand(len(history), -1, -1)
        if time_marks is None:
            last_phase = history.new_zeros((len(history), 2))
        else:
            last_phase = time_marks[:, -1, :2].to(history)
        phase = self.time_projection(last_phase)[:, None, :].expand(-1, 4, -1)

        if self.fast:
            summary = self.local_branch(normalized, self.local_embedding.weight)
            heads = self.local_heads
        else:
            summary = self.context_branch(coarse_history(normalized), self.context_embedding.weight)
            heads = self.context_heads

        estimates = []
        for target, column in zip(TARGET_NAMES, TARGET_INDICES):
            features = summary[:, column, None, :].expand(-1, 4, -1)
            estimates.append(heads[target](torch.cat([features, horizon, phase], dim=-1)))

        indices = list(TARGET_INDICES)
        inverse_affine = 1 / self.revin.weight[:, :, indices].clamp_min(1e-6)
        delta = torch.stack(estimates, dim=-1) * inverse_affine
        anchor = history[:, -1, indices][:, None, :]
        return anchor + delta * std[:, :, indices]


class AquaPatch(nn.Module):
    """Predict four horizon slots in the order Temperature, pH, DO."""

    def __init__(self, config: AquaPatchConfig | None = None):
        super().__init__()
        self.cfg = config if config is not None else AquaPatchConfig()
        if self.cfg.lookback not in (72, 180):
            raise ValueError("lookback must be 72 or 180")
        if self.cfg.mode not in ("full", "local_only", "context_only"):
            raise ValueError("mode must be full, local_only, or context_only")

        if self.cfg.mode != "context_only":
            self.local_expert = _Expert(self.cfg.lookback, self.cfg.dropout, fast=True)
        if self.cfg.mode != "local_only":
            self.context_expert = _Expert(self.cfg.lookback, self.cfg.dropout, fast=False)
        if self.cfg.mode == "full":
            self.gate_bias = nn.Parameter(torch.zeros(4, 3))
            self.gate_projection = nn.Linear(4, 1, bias=False)
            nn.init.zeros_(self.gate_projection.weight)
            self.local_expert.requires_grad_(False).eval()
            self.context_expert.requires_grad_(False).eval()

    def train(self, mode: bool = True) -> AquaPatch:
        super().train(mode)
        if self.cfg.mode == "full":
            self.local_expert.eval()
            self.context_expert.eval()
        return self

    @torch.no_grad()
    def expert_cache(self, history: Tensor, time_marks: Tensor | None = None) -> Tensor:
        """Return the fixed expert forecasts and inputs to the gate."""
        if self.cfg.mode != "full":
            raise ValueError("expert_cache requires full mode")
        local = self.local_expert(history, time_marks)
        context = self.context_expert(history, time_marks)
        indices = list(TARGET_INDICES)
        anchor = history[:, -1, indices][:, None].expand(-1, 4, -1)
        std = torch.sqrt(history[:, :, indices].var(1, unbiased=False, keepdim=True) + 1e-5)
        slope = (history[:, -1, indices] - history[:, -6, indices])[:, None] / std
        volatility = history[:, -6:, indices].std(1, unbiased=False)[:, None] / std
        features = torch.stack(
            [
                ((local - anchor) / std).tanh(),
                ((context - anchor) / std).tanh(),
                slope.tanh().expand(-1, 4, -1),
                volatility.tanh().expand(-1, 4, -1),
            ],
            dim=-1,
        )
        return torch.cat([local[..., None], context[..., None], anchor[..., None], features], dim=-1)

    def forward(
        self, history: Tensor, time_marks: Tensor | None = None, return_details: bool = False
    ) -> Tensor | dict[str, Tensor]:
        if self.cfg.mode == "full":
            cache = history if history.ndim == 4 else self.expert_cache(history, time_marks)
            if cache.shape[1:] != (4, 3, 7):
                raise ValueError("Expected expert cache with shape [batch, 4, 3, 7]")
            local, context, anchor = cache[..., 0], cache[..., 1], cache[..., 2]
            gate = torch.sigmoid(self.gate_bias[None] + self.gate_projection(cache[..., 3:]).squeeze(-1))
            prediction = anchor + gate * (local - anchor) + (1 - gate) * (context - anchor)
            if return_details:
                return {
                    "prediction": prediction,
                    "local_prediction": local,
                    "context_prediction": context,
                    "gate": gate,
                }
            return prediction

        if self.cfg.mode == "local_only":
            key, expert = "local_prediction", self.local_expert
        else:
            key, expert = "context_prediction", self.context_expert
        prediction = expert(history, time_marks)
        return {"prediction": prediction, key: prediction} if return_details else prediction


def forecast_loss(
    prediction: Tensor, truth: Tensor, train_target_scale: Tensor | tuple[float, float, float]
) -> Tensor:
    """Compute weighted Huber loss in training-set standard deviation units."""
    scale = torch.as_tensor(train_target_scale, device=truth.device, dtype=truth.dtype).view(1, 1, 3)
    weights = truth.new_tensor([1.0, 1.0, 1.5])
    residual = (prediction - truth) / scale
    per_entry = nn.functional.huber_loss(
        residual, torch.zeros_like(residual), reduction="none", delta=1.0
    )
    return (per_entry.mean((0, 1)) * weights).sum() / weights.sum()
