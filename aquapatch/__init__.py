"""Core PyTorch implementation of AquaPatch A4."""

from .model import (
    JOINT_HORIZONS_MINUTES,
    NEON_INPUT_NAMES,
    POND_INPUT_NAMES,
    TARGET_NAMES,
    AquaPatch,
    AquaPatchConfig,
    forecast_loss,
)

__all__ = [
    "AquaPatch",
    "AquaPatchConfig",
    "JOINT_HORIZONS_MINUTES",
    "NEON_INPUT_NAMES",
    "POND_INPUT_NAMES",
    "TARGET_NAMES",
    "forecast_loss",
]
