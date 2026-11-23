"""Point metrics and nine-quantile WQL; never invent missing quantiles."""

from __future__ import annotations

import math
import numpy as np

QUANTILE_LEVELS = tuple(i / 10 for i in range(1, 10))


def values(sequence, *, missing=False) -> list:
    if isinstance(sequence, (str, bytes)):
        raise ValueError("expected a numeric sequence")
    result = []
    for v in sequence:
        if missing and (v is None or math.isnan(float(v))):
            result.append(None)
        else:
            number = float(v)
            if not math.isfinite(number):
                raise ValueError("infinite values and nonfinite forecasts are unsupported")
            result.append(number)
    return result


def validate_forecast(payload: dict, horizon: int, model: str) -> dict:
    if not isinstance(payload, dict) or "point" not in payload:
        raise ValueError("backend must return a forecast dict containing point")
    point = values(payload["point"])
    if len(point) != horizon:
        raise ValueError("point forecast length must match horizon")
    result = {"model": model, "point": point, "quantiles": {}}
    raw = payload.get("quantiles") or {}
    if not isinstance(raw, dict):
        raise ValueError("quantiles must be a dict keyed by quantile level")
    for level, array in raw.items():
        q = float(level)
        if not math.isfinite(q) or not 0 < q < 1:
            raise ValueError("quantile levels must be between zero and one")
        result["quantiles"][f"{q:g}"] = values(array)
    # Two-sided legacy payloads remain usable for point scores. No fabricated
    # q0.2...q0.8 values and no fabricated median are added to them.
    for name, q in (("q10", "0.1"), ("q90", "0.9")):
        if payload.get(name) is not None:
            result["quantiles"].setdefault(q, values(payload[name]))
    if any(len(a) != horizon for a in result["quantiles"].values()):
        raise ValueError("quantile forecast length must match horizon")
    result["quantile_origin"] = payload.get("quantile_origin", "backend")
    return result


def score_forecast(forecast: dict, actual, history, season: int) -> dict:
    truth = np.asarray([np.nan if v is None else v for v in actual], dtype=np.float64)
    valid = np.isfinite(truth)
    if not valid.any():
        raise ValueError("target contains no observed values")
    point = np.asarray(forecast["point"], dtype=np.float64)
    if point.shape != truth.shape:
        raise ValueError("forecast and actual must have equal shape")
    amplitude = max(float(np.max(np.abs(point[valid]))), float(np.max(np.abs(truth[valid])))) or 1.0
    error = np.abs(point[valid] / amplitude - truth[valid] / amplitude)
    mae = float(error.mean()) * amplitude
    if not math.isfinite(mae):
        raise FloatingPointError("point error cannot be represented as a finite float")
    rmse = float(np.sqrt(np.mean(error ** 2))) * amplitude
    if not math.isfinite(rmse):
        raise FloatingPointError("RMSE cannot be represented as a finite float")
    past = np.asarray([np.nan if v is None else v for v in history], dtype=np.float64)
    pairs = np.isfinite(past[season:]) & np.isfinite(past[:-season])
    a, b = past[season:][pairs], past[:-season][pairs]
    magnitude = max(float(np.max(np.abs(a))), float(np.max(np.abs(b)))) if len(a) else 0.0
    scale = float(np.abs(a / magnitude - b / magnitude).mean()) * magnitude if magnitude else 0.0
    if not math.isfinite(scale):
        scale = 0.0  # the MASE denominator is not representable
    mase = mae / scale if scale > 0 else None
    result = {"mae": mae, "rmse": rmse, "mase": mase if mase is None or math.isfinite(mase) else None,
              "wql": None, "crps_quantile": None, "n_observed": int(valid.sum()),
              "quantile_origin": forecast.get("quantile_origin", "backend"),
              "quantiles_complete": False}
    raw = forecast.get("quantiles", {})
    if all(f"{q:g}" in raw for q in QUANTILE_LEVELS):
        quantiles = np.asarray([raw[f"{q:g}"] for q in QUANTILE_LEVELS])[:, valid]
        amplitude = max(float(np.max(np.abs(truth[valid]))), float(np.max(np.abs(quantiles)))) or 1.0
        scaled_truth = truth[valid] / amplitude
        delta = scaled_truth[None, :] - quantiles / amplitude
        tau = np.asarray(QUANTILE_LEVELS)[:, None]
        pinball = np.maximum(tau * delta, (tau - 1) * delta)
        result["crps_quantile"] = float(2 * pinball.mean()) * amplitude
        denominator = float(np.abs(scaled_truth).sum())
        result["wql"] = float(2 * pinball.sum(axis=1).mean() / denominator) if denominator else None
        result["quantiles_complete"] = True
        if any(v is not None and not math.isfinite(v) for v in (result["crps_quantile"], result["wql"])):
            raise FloatingPointError("quantile score cannot be represented as a finite float")
    return result


def ranks(losses: dict) -> dict:
    """Competition ranks: all ties receive the same best applicable rank."""
    valid = {m: float(v) for m, v in losses.items() if v is not None and math.isfinite(v)}
    return {m: 1 + sum(v < loss for v in valid.values()) for m, loss in valid.items()}
