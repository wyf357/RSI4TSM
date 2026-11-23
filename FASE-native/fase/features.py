"""History-only statistical context reconstructed from FASE, Appendices D/E.

This is an independent implementation, not the authors' unpublished code.  The
paper leaves some estimator details open: we use population standard deviations,
OLS with an intercept, natural-log entropy, and all integer change-point splits
in the middle 20--80% of the history.  A recent-period candidate must contain at
least two observed cycles (dominant FFT bin >= 2); we make no significance claim.

Unavailable measurements are ``None``. Missing observations are never filled
for feature extraction: pairwise calculations use observed pairs/triples and
spectral/block features require a complete target channel, as in the paper.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

MAX_HISTORY = 15_360

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "quality_profile": (
        "quality_profile.missing_ratio",
        "quality_profile.zero_ratio",
    ),
    "global_recent_dynamics": (
        "global_recent_dynamics.global_trend_strength",
        "global_recent_dynamics.recent_trend_strength",
        "global_recent_dynamics.recent_level_shift_strength",
        "global_recent_dynamics.recent_scale_change_strength",
    ),
    "structural_change_and_complexity": (
        "change_regime_analysis.change_strength",
        "nonlinear_complexity.linear_fit_error_ratio",
        "nonlinear_complexity.turning_behavior_ratio",
        "nonlinear_complexity.direction_entropy",
    ),
    "spectral_structure": (
        "dependence_screen.spectral_concentration", "background.entropy", "background.stability",
    ),
    "missingness_structure": ("missingness_structure.longest_missing_block",),
    "time_varying_periodicity": ("time_varying_periodicity.recent_period_strength",),
    "covariate_relationship": (
        "covariate_relationship.strongest_covariate_relation",
        "covariate_relationship.covariate_relation_stability",
    ),
    "intermittent_structure": ("intermittent_structure.recent_event_rate_change",),
}
FEATURE_NAMES: tuple[str, ...] = tuple(
    name for names in FEATURE_GROUPS.values() for name in names
)


def _number(value: float | np.floating | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _mean(values: np.ndarray) -> float | None:
    return _number(np.mean(values)) if values.size else None


def _slope(values: np.ndarray, scale: float | None) -> float | None:
    valid = np.isfinite(values)
    if np.sum(valid) < 2 or scale is None or scale <= 0:
        return None
    t = np.flatnonzero(valid).astype(float)
    t -= t.mean()
    y = values[valid]
    denominator = float(t @ t)
    return _number(float(t @ (y - y.mean())) / denominator * len(values) / scale)


def _corr(x: np.ndarray, y: np.ndarray) -> float | None:
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 3:
        return None
    a = x[valid] - x[valid].mean()
    b = y[valid] - y[valid].mean()
    denominator = float(np.sqrt((a @ a) * (b @ b)))
    if denominator <= 0:
        return None
    value = _number(float(a @ b) / denominator)
    return None if value is None else float(np.clip(value, -1, 1))


def _power(values: np.ndarray, *, detrend: bool = False) -> np.ndarray | None:
    if len(values) < 4 or not np.all(np.isfinite(values)):
        return None
    scale = float(np.std(values))
    if scale <= 0 or not math.isfinite(scale):
        return None
    z = (values - values.mean()) / scale
    if detrend:
        t = np.linspace(-1.0, 1.0, len(z))
        design = np.column_stack((np.ones_like(t), t, t * t))
        z = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
        # Reject floating-point residuals of a perfectly fitted polynomial.
        if float(z @ z) <= len(z) * 1e-20:
            return None
    power = np.abs(np.fft.rfft(z)[1:]) ** 2
    return power if np.isfinite(power).all() and power.sum() > 0 else None


def extract_features(
    values: Sequence[float | None],
    *,
    horizon: int,
    freq: str = "D",
    seasonal_period: int = 1,
    covariates: Sequence[Sequence[float | None]] | None = None,
) -> dict[str, float | None]:
    """Return the paper's 18 features for one univariate, visible history.

    ``covariates`` is a time-major matrix of historical values only, with shape
    ``(len(values), n_covariates)``; longer matrices (including future values)
    are rejected. All channels are cut to the same final ``MAX_HISTORY`` rows.
    NaN/inf are treated as missing. ``horizon`` and ``freq`` are task metadata;
    they are validated but deliberately do not enter the 18-feature vector.
    Empty/short/all-missing histories return available quality measurements and
    ``None`` for statistics that cannot be estimated.
    """
    if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError("freq must be a nonempty sampling-frequency string")
    if isinstance(seasonal_period, bool) or int(seasonal_period) != seasonal_period or seasonal_period < 1:
        raise ValueError("seasonal_period must be a positive integer")
    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        raise ValueError("values must be a univariate history")
    full_length = len(x)
    cov = None
    if covariates is not None:
        cov = np.asarray(covariates, dtype=float)
        if cov.ndim != 2 or cov.shape[0] != full_length:
            raise ValueError("covariates must be time-major and match visible history length")
        cov = cov[-MAX_HISTORY:]
    x = x[-MAX_HISTORY:]
    out: dict[str, float | None] = dict.fromkeys(FEATURE_NAMES)
    n = len(x)
    if not n:
        return out
    observed = np.isfinite(x)
    y = x[observed]
    out["quality_profile.missing_ratio"] = float(1 - observed.mean())
    out["quality_profile.zero_ratio"] = float(np.mean(y == 0)) if y.size else None
    if not observed.all():
        longest = run = 0
        for is_observed in observed:
            run = 0 if is_observed else run + 1
            longest = max(longest, run)
        out["missingness_structure.longest_missing_block"] = float(longest)

    # Unknown numeric results are never serialised as NaN/inf to an LLM.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scale = _number(np.std(y)) if len(y) else None
        recent_length = min(n, max(4, n // 4))
        recent = x[-recent_length:]
        prior = x[:-recent_length]
        recent_observed = recent[np.isfinite(recent)]
        prior_observed = prior[np.isfinite(prior)]
        out["global_recent_dynamics.global_trend_strength"] = _slope(x, scale)
        out["global_recent_dynamics.recent_trend_strength"] = _slope(recent, scale)
        if scale is not None and scale > 0 and recent_observed.size and prior_observed.size:
            out["global_recent_dynamics.recent_level_shift_strength"] = _number(
                abs(float(recent_observed.mean() - prior_observed.mean())) / scale
            )
        if recent_observed.size >= 2 and prior_observed.size >= 2:
            a, b = float(recent_observed.std()), float(prior_observed.std())
            if a + b > 0:
                out["global_recent_dynamics.recent_scale_change_strength"] = _number(abs(a - b) / (a + b))

        if n >= 3 and scale is not None and scale > 0:
            # Prefix sums preserve position and missingness without imputing.
            z = np.where(observed, (x - float(y.mean())) / scale, 0.0)
            sums = np.r_[0.0, np.cumsum(z)]
            counts = np.r_[0, np.cumsum(observed)]
            changes = []
            lo = max(1, math.ceil(0.2 * n))
            hi = min(n - 1, math.floor(0.8 * n))
            for split in range(lo, hi + 1):
                left, right = counts[split], counts[-1] - counts[split]
                if left and right:
                    changes.append(abs(sums[split] / left - (sums[-1] - sums[split]) / right))
            out["change_regime_analysis.change_strength"] = _number(max(changes)) if changes else None

        if n >= 2:
            adjacent = observed[:-1] & observed[1:]
            before, after = x[:-1][adjacent], x[1:][adjacent]
            if len(before):
                p = float(np.mean(after > before))
                out["nonlinear_complexity.direction_entropy"] = float(
                    -sum(v * math.log(v) for v in (p, 1 - p) if v > 0)
                )
            if len(before) >= 3:
                persistence_mse = float(np.mean((after - before) ** 2))
                if persistence_mse > 0 and np.std(before) > 0:
                    a = before - before.mean()
                    slope = float(a @ (after - after.mean())) / float(a @ a)
                    fitted = after.mean() + slope * a
                    out["nonlinear_complexity.linear_fit_error_ratio"] = _number(
                        float(np.mean((after - fitted) ** 2)) / persistence_mse
                    )
        if n >= 3:
            triple = observed[:-2] & observed[1:-1] & observed[2:]
            if np.any(triple):
                first = np.sign(x[1:-1][triple] - x[:-2][triple])
                second = np.sign(x[2:][triple] - x[1:-1][triple])
                out["nonlinear_complexity.turning_behavior_ratio"] = float(np.mean(first != second))

        power = _power(x, detrend=True)
        if power is not None:
            out["dependence_screen.spectral_concentration"] = _number(
                float(np.partition(power, -min(3, len(power)))[-3:].sum()) / float(power.sum())
            )
        raw_power = _power(x)
        if raw_power is not None:
            probabilities = raw_power / raw_power.sum()
            positive = probabilities[probabilities > 0]
            out["background.entropy"] = _number(
                -float(np.sum(positive * np.log(positive))) / math.log(len(probabilities))
            ) if len(probabilities) > 1 else 0.0
        if observed.all() and scale is not None and scale > 0:
            width = int(seasonal_period) if seasonal_period > 1 else 10
            blocks = n // width
            if blocks >= 2:
                z = (x - x.mean()) / scale
                means = z[:blocks * width].reshape(blocks, width).mean(axis=1)
                out["background.stability"] = _number(np.var(means, ddof=1))
        if n >= 36:
            recent_period_length = min(n, max(12, n // 3))
            period_power = _power(x[-recent_period_length:], detrend=True)
            if period_power is not None and int(np.argmax(period_power)) + 1 >= 2:
                out["time_varying_periodicity.recent_period_strength"] = _number(
                    float(period_power.max()) / float(period_power.sum())
                )

        if cov is not None and cov.shape[1]:
            correlations = []
            stable = []
            midpoint = n // 2
            for column in cov.T:
                corr = _corr(x, column)
                if corr is not None:
                    correlations.append(abs(corr))
                first = _corr(x[:midpoint], column[:midpoint])
                second = _corr(x[midpoint:], column[midpoint:])
                if first is not None and second is not None:
                    stable.append(max(0.0, 1 - abs(first - second)))
            out["covariate_relationship.strongest_covariate_relation"] = max(correlations) if correlations else None
            out["covariate_relationship.covariate_relation_stability"] = _mean(np.asarray(stable))
        if n >= 8 and y.size and float(np.mean(y == 0)) >= 0.45:
            event_length = min(n, max(8, n // 4))
            events = x[-event_length:]
            events = events[np.isfinite(events)]
            if events.size:
                out["intermittent_structure.recent_event_rate_change"] = _number(
                    abs(float(np.mean(events != 0)) - float(np.mean(y != 0)))
                )
    return {name: _number(value) for name, value in out.items()}
