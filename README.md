# AquaPatch

AquaPatch is a lightweight dual-channel Patch-TCN for multi-horizon water quality forecasting. The Fast branch encodes patches at the input sampling rate. The Slow branch first averages non-overlapping groups of six samples, then encodes patches at the coarser resolution. Each branch uses its own reversible instance normalization, depthwise separable causal convolutions, and target-specific heads. Forecast increments are added to the latest observation and the two forecasts are combined by a learned gate. The full A4 model contains 7,314 parameters, of which 16 belong to the gate.

Paper：CEA

## Quick start

Requires Python 3.10 or newer and PyTorch 2.6 or newer. From the repository root, run `python -m pip install -e .`.

```python
import torch
from aquapatch import AquaPatch, AquaPatchConfig

model = AquaPatch(AquaPatchConfig(lookback=72)).eval()
history = torch.randn(2, 72, 7)  # Synthetic input for a shape check.
with torch.inference_mode():
    forecast = model(history)
print(forecast.shape)  # torch.Size([2, 4, 3])
```

The quick start uses randomly initialized weights. This repository contains the model and loss. Trained checkpoints and datasets are distributed separately, if available.

## Inputs and outputs

- Pass FP32 history in physical units with shape `[batch, lookback, 7]`, in chronological order at five-minute intervals. The pond configuration uses 72 steps and the NEON configuration uses 180.
- Pond feature order is temperature, pH, electrical conductivity, oxidation-reduction potential, dissolved oxygen, turbidity, and total ammonia nitrogen. NEON uses temperature, pH, electrical conductivity, chlorophyll, dissolved oxygen, fluorescent dissolved organic matter, and turbidity. The package exposes these orders as `POND_INPUT_NAMES` and `NEON_INPUT_NAMES`.
- Optionally pass `time_marks` with shape `[batch, lookback, 2]`. For minute-of-day `m`, the two entries are `sin(2πm/1440)` and `cos(2πm/1440)`. The model uses the phase of the last observation. Omitting the tensor supplies zero-valued phase inputs.
- The output tensor is `[batch, horizon_slot, target]`. Target order is temperature, pH, dissolved oxygen. The original jointly trained checkpoint uses slots 0–3 for 15, 30, 60, and 90 minutes. The separately trained 45-minute checkpoint uses slot 2 for its supervised 45-minute forecast. Use the horizon mapping for the checkpoint you load.

## Training the model

Train the two branches separately using `AquaPatchConfig(mode="local_only")` (Fast) and `AquaPatchConfig(mode="context_only")` (Slow). The provided `forecast_loss` computes Huber loss from errors divided by the training-set standard deviations of the three targets. The corresponding weights are 1, 1, and 1.5. Select each branch checkpoint on the validation split.

Load the two branch states into the full model's `local_expert` and `context_expert` modules. In full mode those modules are frozen and run in evaluation mode, and the gate is optimized on their forecasts. For a complete A4 checkpoint, pass its parameter mapping to `model.load_state_dict(state)`. The parameter names match the original A4 implementation.
