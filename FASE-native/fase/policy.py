"""Native 8H history + observation mask, PyTorch MLP and weighted pair loss.

Scores are costs: smaller is better. No interpolation/resampling across horizons
is done here. Construct a new ranker for every forecasting configuration.
"""

from __future__ import annotations

from collections import deque
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import FASEConfig


def encode_history(history: Sequence[float | None], horizon: int) -> np.ndarray:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    x = np.asarray([np.nan if v is None else v for v in history], dtype=np.float64)
    if x.ndim != 1 or not len(x) or np.isinf(x).any():
        raise ValueError("history must be nonempty, univariate and finite-or-missing")
    n = 8 * horizon
    x = x[-n:]
    valid = np.isfinite(x)
    normalized = np.zeros(n, dtype=np.float32)
    mask = np.zeros(n, dtype=np.float32)
    # Scaling first prevents overflow when estimating location/scale. It cancels
    # algebraically in (x - median) / std. Missing values/padding have mask zero.
    if valid.any():
        observed = x[valid]
        magnitude = float(np.max(np.abs(observed))) or 1.0
        y = observed / magnitude
        scale = float(np.std(y, ddof=0))
        encoded = (y - np.median(y)) / scale if scale > 0 else np.zeros_like(y)
        tail = np.zeros(len(x), dtype=np.float32)
        tail[valid] = encoded.astype(np.float32)
        normalized[-len(x):] = tail
        mask[-len(x):] = valid.astype(np.float32)
    return np.concatenate((normalized, mask))


def pairwise_ranking_loss(scores: torch.Tensor, losses: torch.Tensor) -> torch.Tensor:
    """Equation (3), averaged over examples and unordered candidate pairs.

    All-zero errors and ties contribute zero. Row-wise scaling of errors avoids
    overflow and leaves |loss_p-loss_q|/mean(loss) mathematically unchanged.
    """
    if scores.ndim != 2 or scores.shape != losses.shape or not scores.shape[0] or scores.shape[1] < 2:
        raise ValueError("scores and losses must have equal (batch, models>=2) shape")
    if not scores.is_floating_point() or not losses.is_floating_point():
        raise ValueError("scores and losses must be floating-point tensors")
    if not torch.isfinite(scores).all() or not torch.isfinite(losses).all() or (losses < 0).any():
        raise ValueError("scores must be finite and losses finite/nonnegative")
    scaled = losses / losses.amax(dim=1, keepdim=True).clamp_min(torch.finfo(losses.dtype).tiny)
    p, q = torch.triu_indices(scores.shape[1], scores.shape[1], offset=1, device=scores.device)
    gap = scaled[:, p] - scaled[:, q]
    weight = gap.abs() / scaled.mean(dim=1, keepdim=True).clamp_min(torch.finfo(losses.dtype).tiny)
    orientation = -gap.sign()  # sign(loss_q - loss_p)
    margin = orientation * (scores[:, p] - scores[:, q])
    return (weight * F.softplus(margin)).mean()


class OnlineRanker:
    def __init__(self, horizon: int, model_ids: Sequence[str], config: FASEConfig | None = None):
        self.config = config or FASEConfig()
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        ids = tuple(model_ids)
        if len(ids) < 2 or len(ids) != len(set(ids)) or any(not isinstance(m, str) or not m for m in ids):
            raise ValueError("model_ids must contain at least two distinct nonempty names")
        self.horizon, self.model_ids = horizon, ids
        self.input_points = 8 * horizon
        self.device = torch.device(self.config.device)
        # Initialization is reproducible without altering the caller's CPU RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.config.seed)
            dimensions = (2 * self.input_points, *self.config.hidden_sizes, len(ids))
            layers = []
            for i, (n_in, n_out) in enumerate(zip(dimensions, dimensions[1:])):
                layers.append(nn.Linear(n_in, n_out))
                if i < len(dimensions) - 2:
                    layers.append(nn.ReLU())
            self.network = nn.Sequential(*layers).to(self.device)
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.config.learning_rate,
                                          weight_decay=self.config.weight_decay)
        self.rng = np.random.default_rng(self.config.seed)
        self.buffer: deque = deque(maxlen=self.config.buffer_capacity)
        self.observed_count = 0
        self.training_runs = 0
        self.optimizer_steps = 0
        self.last_training_count = 0

    @property
    def trained(self) -> bool:
        return self.optimizer_steps > 0

    def encode(self, history: Sequence[float | None]) -> np.ndarray:
        return encode_history(history, self.horizon)

    def _encoded(self, encoded) -> np.ndarray:
        x = np.asarray(encoded, dtype=np.float32)
        if x.shape != (2 * self.input_points,) or not np.isfinite(x).all():
            raise ValueError(f"encoded history must have {2 * self.input_points} finite values")
        if not np.isin(x[self.input_points:], (0, 1)).all():
            raise ValueError("observation mask must be binary")
        return x

    def scores(self, encoded) -> dict[str, float] | None:
        x = self._encoded(encoded)
        if not self.trained:
            return None
        self.network.eval()
        with torch.no_grad():
            output = self.network(torch.as_tensor(x.copy(), device=self.device)[None])[0].cpu().tolist()
        return dict(zip(self.model_ids, map(float, output)))

    def rank(self, encoded) -> list[str] | None:
        scores = self.scores(encoded)
        return None if scores is None else sorted(self.model_ids, key=scores.__getitem__)

    def observe(self, encoded, losses: Mapping[str, float]) -> bool:
        """Store a completed full-pool example; incomplete failures are skipped."""
        x = self._encoded(encoded)
        try:
            y = np.asarray([losses[m] for m in self.model_ids], dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            return False
        if not np.isfinite(y).all() or (y < 0).any():
            return False
        self.buffer.append((x.copy(), y.copy()))
        self.observed_count += 1
        c = self.config
        if self.observed_count < c.warmup:
            return False
        initial = self.training_runs == 0
        if not initial and self.observed_count - self.last_training_count < c.update_every:
            return False
        before = self.optimizer_steps
        if initial:
            for _ in range(c.initial_epochs):
                order = self.rng.permutation(len(self.buffer))
                for start in range(0, len(order), c.batch_size):
                    self._step(order[start:start + c.batch_size])
        else:
            for _ in range(c.update_batches):
                self._step(self.rng.integers(0, len(self.buffer), size=c.batch_size))
        self.training_runs += 1
        self.last_training_count = self.observed_count
        return self.optimizer_steps > before

    def _step(self, indices):
        x = torch.as_tensor(np.stack([self.buffer[int(i)][0] for i in indices]), device=self.device)
        # Normalize in float64 before conversion, preserving the relative-gap
        # loss for large errors which would overflow float32 on their own.
        y = np.stack([self.buffer[int(i)][1] for i in indices])
        scale = np.max(y, axis=1, keepdims=True)
        y = np.divide(y, scale, out=np.zeros_like(y), where=scale > 0)
        target = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        if not (target.max(dim=1).values != target.min(dim=1).values).any():
            return  # no informative pairs; do not mark an untrained network ready
        self.network.train()
        self.optimizer.zero_grad(set_to_none=True)
        objective = pairwise_ranking_loss(self.network(x), target)
        objective.backward()
        if not torch.isfinite(objective) or any(p.grad is not None and not torch.isfinite(p.grad).all()
                                               for p in self.network.parameters()):
            raise FloatingPointError("nonfinite ranker loss or gradients")
        self.optimizer.step()
        self.optimizer_steps += 1
