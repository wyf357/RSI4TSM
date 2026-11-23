"""Paper defaults. Smaller values in the demo are explicitly diagnostic only."""

from __future__ import annotations

from dataclasses import dataclass
import math

PAPER_MODELS = ("seasonal_naive", "chronos2", "timesfm2_5", "moirai2", "tirex2", "toto2")

MODEL_CARDS = {
    "seasonal_naive": "Repeat the latest seasonal cycle; inexpensive reference tool.",
    "chronos2": "Chronos-2; target-only, maximum context 8192 in the paper protocol.",
    "timesfm2_5": "TimesFM 2.5; target-only, context 15360; interpolate historical gaps.",
    "moirai2": "Moirai-2.0-R-Small; target-only, maximum context 4000.",
    "tirex2": "TiRex-2; maximum context 8192; supports covariates through a custom adapter.",
    "toto2": "Toto-2.0-313m; maximum context 4096; supports past covariates through a custom adapter.",
    "last_value": "Diagnostic local tool: repeat the most recent observed value.",
    "linear_trend": "Diagnostic local tool: extrapolate a least-squares line fitted to at most 64 points.",
}


@dataclass(frozen=True)
class FASEConfig:
    recent_capacity: int = 100
    long_capacity: int = 900
    top_k: int = 10
    hidden_sizes: tuple[int, ...] = (2048, 128)
    buffer_capacity: int = 3000
    warmup: int = 100
    initial_epochs: int = 10
    update_every: int = 25
    update_batches: int = 25
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    seed: int = 7
    device: str = "cpu"

    def __post_init__(self):
        for name in ("recent_capacity", "top_k", "buffer_capacity", "warmup", "initial_epochs",
                     "update_every", "update_batches", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.long_capacity, bool) or not isinstance(self.long_capacity, int) or self.long_capacity < 0:
            raise ValueError("long_capacity must be a nonnegative integer")
        if not self.hidden_sizes or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain positive integers")
        if self.buffer_capacity < self.warmup:
            raise ValueError("buffer_capacity must be at least warmup")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not self.device:
            raise ValueError("device is required")
