"""Independent model adapters for the paper-based FASE reproduction.

Local tools are diagnostic statistical models, not replacements for the paper's
six-tool experiment. MCP uses the optional official SDK v2 (Python 3.11+).
"""

from __future__ import annotations

import json
from typing import Any, Callable, Mapping, Sequence

import numpy as np


LOCAL_MODELS = ("seasonal_naive", "last_value", "linear_trend")
PAPER_MODELS = ("seasonal_naive", "chronos2", "timesfm2_5", "moirai2", "tirex2", "toto2")
MAX_CONTEXT = {"chronos2": 8192, "timesfm2_5": 15360,
               "moirai2": 4000, "tirex2": 8192, "toto2": 4096}


def _history(values: Sequence[float | None]) -> np.ndarray:
    array = np.asarray([np.nan if v is None else v for v in values], dtype=float)
    if array.ndim != 1 or not len(array) or np.isinf(array).any():
        raise ValueError("history must be a nonempty one-dimensional finite-or-missing sequence")
    return array


def interpolate_history(values: Sequence[float | None]) -> np.ndarray:
    """Linear interpolation within visible history; nearest edges, all-missing=0."""
    array = _history(values)
    observed = np.flatnonzero(np.isfinite(array))
    if not len(observed):
        return np.zeros_like(array)
    return np.interp(np.arange(len(array)), observed, array[observed])


class LocalBackend:
    """CPU-only protocol-check tools with illustrative empirical quantiles."""

    async def __call__(self, model: str, history: Sequence[float | None], horizon: int,
                       freq: str = "D", seasonal_period: int = 1) -> dict:
        if model not in LOCAL_MODELS:
            raise ValueError(f"LocalBackend supports only {LOCAL_MODELS}; received {model!r}")
        if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if isinstance(seasonal_period, bool) or int(seasonal_period) != seasonal_period or seasonal_period < 1:
            raise ValueError("seasonal_period must be a positive integer")
        x = interpolate_history(history)
        season = int(seasonal_period)
        if model == "seasonal_naive":
            pattern = x[-season:] if len(x) >= season else x[-1:]
            point = np.resize(pattern, int(horizon))
            residuals = x[season:] - x[:-season] if len(x) > season else np.diff(x)
        elif model == "last_value" or len(x) == 1:
            point = np.repeat(x[-1], int(horizon))
            residuals = np.diff(x)
        else:
            tail = x[-min(64, len(x)):]
            t = np.arange(len(tail), dtype=float)
            slope, intercept = np.polyfit(t, tail, 1)
            point = intercept + slope * (len(tail) + np.arange(int(horizon)))
            residuals = tail - (intercept + slope * t)
        if not len(residuals):
            residuals = np.zeros(1)
        residuals = residuals - np.median(residuals)
        levels = np.arange(1, 10) / 10
        offsets = np.quantile(residuals, levels)
        quantiles = {f"{q:g}": (point + offset).tolist() for q, offset in zip(levels, offsets)}
        if not np.isfinite(point).all() or not all(np.isfinite(v).all() for v in quantiles.values()):
            raise FloatingPointError("local forecast overflowed")
        return {"model": model, "point": point.tolist(), "quantiles": quantiles,
                "q10": quantiles["0.1"], "q90": quantiles["0.9"], "freq": freq,
                "context_used": len(x), "quantile_origin": "empirical_residual_demo"}


def _decode_mcp_result(result: Any) -> dict:
    if isinstance(result, Mapping):
        failed = result.get("is_error", result.get("isError", False))
        structured = result.get("structured_content", result.get("structuredContent"))
        content = result.get("content")
    else:
        failed = getattr(result, "is_error", getattr(result, "isError", False))
        structured = getattr(result, "structured_content", getattr(result, "structuredContent", None))
        content = getattr(result, "content", None)
    if failed:
        raise RuntimeError("MCP forecast tool reported an error")
    if isinstance(structured, Mapping):
        return dict(structured)
    if isinstance(result, Mapping) and "point" in result:
        return dict(result)
    blocks = content if isinstance(content, list) else []
    texts = [block.get("text", "") if isinstance(block, Mapping) else getattr(block, "text", "")
             for block in blocks]
    try:
        parsed = json.loads("".join(texts))
    except (ValueError, TypeError) as exc:
        raise ValueError("MCP forecast result has no JSON object payload") from exc
    if not isinstance(parsed, dict):
        raise ValueError("MCP forecast result must be a JSON object")
    return parsed


class MCPBackend:
    """Call an existing ``forecast(model, values, horizon, freq)`` MCP tool.

    Aliases must be explicit: TimesFM 3 is not automatically treated as the
    paper's TimesFM 2.5. For tools that natively support missingness, None is
    preserved; the server must support it. Only TimesFM is interpolated here.
    SeasonalNaive is local so its period follows the evaluation configuration.
    Its empirical diagnostic quantiles are flagged in the returned payload.
    Missing quantiles from a remote tool are never synthesized.
    """

    def __init__(self, url: str = "http://127.0.0.1:8765/mcp",
                 aliases: Mapping[str, str] | None = None,
                 client_factory: Callable | None = None):
        self.url = str(url)
        self.aliases = dict(aliases or {})
        self._client_factory = client_factory

    def _factory(self):
        if self._client_factory is not None:
            return self._client_factory
        try:
            from mcp import Client
        except ImportError as exc:
            raise ImportError("MCPBackend requires Python 3.11+ and pip install 'mcp>=2,<3'") from exc
        return Client

    async def __call__(self, model: str, history: Sequence[float | None], horizon: int,
                       freq: str = "D", seasonal_period: int = 1) -> dict:
        if model == "seasonal_naive":
            return await LocalBackend()(model, history, horizon, freq, seasonal_period)
        if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        values = _history(history)
        if model in MAX_CONTEXT:
            values = values[-MAX_CONTEXT[model]:]
        if model == "timesfm2_5" or self.aliases.get(model, model) == "timesfm3":
            values = interpolate_history(values)
        payload = {"model": self.aliases.get(model, model),
                   "values": [float(v) if np.isfinite(v) else None for v in values],
                   "horizon": int(horizon), "freq": str(freq)}
        async with self._factory()(self.url) as client:
            raw = await client.call_tool("forecast", payload)
        result = _decode_mcp_result(raw)
        result["model"] = model
        result["backend_model"] = payload["model"]
        return result


def create_backend(name: str = "local", model_ids: Sequence[str] | None = None,
                   mcp_url: str = "http://127.0.0.1:8765/mcp", **kwargs):
    if name == "local":
        if model_ids is not None and set(model_ids) - set(LOCAL_MODELS):
            raise ValueError(f"LocalBackend supports only {LOCAL_MODELS}")
        return LocalBackend()
    if name == "mcp":
        return MCPBackend(mcp_url, **kwargs)
    raise ValueError(f"unknown backend {name!r}")
