"""Instance normalization and inverse transformation used by AquaPatch."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RevIN(nn.Module):
    def __init__(self, num_features: int, affine: bool = True, eps: float = 1e-5):
        super().__init__()
        self.num_features = int(num_features)
        self.affine = bool(affine)
        self.eps = float(eps)
        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, 1, self.num_features))
            self.bias = nn.Parameter(torch.zeros(1, 1, self.num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
        self._last_stats: tuple[Tensor, Tensor] | None = None

    def norm_with_stats(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean = x.mean(dim=1, keepdim=True)
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        value = (x - mean) / std
        if self.affine:
            value = value * self.weight + self.bias
        return value, mean, std

    def norm(self, x: Tensor) -> Tensor:
        value, mean, std = self.norm_with_stats(x)
        self._last_stats = (mean, std)
        return value

    def denorm(
        self,
        y: Tensor,
        mean: Tensor | None = None,
        std: Tensor | None = None,
        feature_indices=None,
    ) -> Tensor:
        if mean is None or std is None:
            if self._last_stats is None:
                raise RuntimeError("denorm requires stats from a preceding norm call")
            mean, std = self._last_stats
        value = y
        if self.affine:
            if feature_indices is None:
                weight, bias = self.weight, self.bias
            else:
                weight = self.weight[..., list(feature_indices)]
                bias = self.bias[..., list(feature_indices)]
            value = (value - bias) / weight.clamp_min(1e-6)
        return value * std + mean
