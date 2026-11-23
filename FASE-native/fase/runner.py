"""Configuration-local, series-major replay without dataset/transfer machinery.

The replay file owns labels. Only the history and task metadata are sent to the
agent's prediction call; a full H-step label is released afterwards. This is an
offline replay protocol, not an assumption that real future values arrive early.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from typing import Any, Iterable

from .config import FASEConfig, PAPER_MODELS


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _values(value: Any, name: str, length: int | None = None) -> list[float | None]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name} must be a nonempty univariate list")
    if length is not None and len(value) != length:
        raise ValueError(f"{name} must contain exactly {length} values")
    output = []
    for item in value:
        if item is None:
            output.append(None)
        elif isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError(f"{name} values must be finite numbers or null")
        else:
            output.append(float(item))
    return output


def validate_records(records: Iterable[dict], *, horizon: int, freq: str,
                     seasonal_period: int) -> list[dict]:
    """Validate the entire replay before making any tool/API calls.

    A configuration fixes H, frequency and reference season. Series are visited
    in input order; each series must form one contiguous block, with successive
    origins at least H apart. No global time order is imposed across series.
    """
    _integer(horizon, "horizon", 1)
    _integer(seasonal_period, "seasonal_period", 1)
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError("freq must be nonempty")
    result, seen_ids, closed_series = [], set(), set()
    current_series = None
    previous_origin = None
    for index, row in enumerate(records):
        prefix = f"record {index + 1}"
        if not isinstance(row, dict):
            raise ValueError(f"{prefix} must be an object")
        for key, expected in (("horizon", horizon), ("freq", freq), ("seasonal_period", seasonal_period)):
            if key in row and (row[key] != expected or isinstance(row[key], bool)):
                raise ValueError(f"{prefix}: {key} differs from this configuration")
        history = _values(row.get("history"), f"{prefix} history")
        actual = _values(row.get("actual"), f"{prefix} actual", horizon)
        origin = _integer(row.get("origin", len(history)), f"{prefix} origin")
        if origin < len(history):
            raise ValueError(f"{prefix}: origin must cover the supplied historical context")
        series_id = row.get("series_id", "series-0")
        if not isinstance(series_id, str) or not series_id:
            raise ValueError(f"{prefix}: series_id must be nonempty")
        if series_id != current_series:
            if series_id in closed_series:
                raise ValueError("records must be series-major; a completed series reappeared")
            if current_series is not None:
                closed_series.add(current_series)
            current_series, previous_origin = series_id, None
        if previous_origin is not None and origin < previous_origin + horizon:
            raise ValueError(f"{prefix}: origins must increase by at least H (overlapping labels are forbidden)")
        previous_origin = origin
        instance_id = row.get("instance_id", f"{series_id}:{origin}")
        if not isinstance(instance_id, str) or not instance_id or instance_id in seen_ids:
            raise ValueError(f"{prefix}: instance_id must be nonempty and unique")
        seen_ids.add(instance_id)
        covariates = row.get("covariates")
        if covariates is not None:
            if not isinstance(covariates, list) or len(covariates) != len(history):
                raise ValueError(f"{prefix}: covariates must have exactly one row per historical point")
            covariates = [_values(v, f"{prefix} covariates") for v in covariates]
            if len({len(v) for v in covariates}) != 1:
                raise ValueError(f"{prefix}: covariates must be a rectangular time-major matrix")
        result.append(dict(history=history, actual=actual, origin=origin, series_id=series_id,
                           instance_id=instance_id, covariates=covariates))
    if not result:
        raise ValueError("input must contain at least one forecasting instance")
    return result


def read_records(path: str | Path) -> list[dict]:
    def reject_constant(value):
        raise ValueError(f"JSON cannot contain {value}; use null for missing observations")
    rows = []
    with Path(path).open("r", encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line, parse_constant=reject_constant))
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return rows


async def replay(agent, records: list[dict], *, horizon: int, output, manifest: dict) -> dict:
    """Replay already validated records; useful for embedding or protocol tests."""
    output.write(json.dumps({"type": "configuration", **manifest}, allow_nan=False) + "\n")
    maes, failures = [], 0
    for row in records:
        prediction = await agent.predict(
            row["history"], instance_id=row["instance_id"], series_id=row["series_id"],
            origin=row["origin"], covariates=row["covariates"],
        )
        # actual is intentionally absent from the call above. Its whole horizon
        # becomes visible only at this per-series maturity boundary.
        feedback = agent.feedback(prediction["run_id"], row["actual"],
                                  observed_until=row["origin"] + horizon)
        selected = feedback.get("selected_metrics") or {}
        mae = selected.get("mae")
        if mae is not None and math.isfinite(mae):
            maes.append(float(mae))
        failures += bool(prediction.get("errors"))
        result = {"type": "instance", "instance_id": row["instance_id"],
                  "series_id": row["series_id"], "origin": row["origin"],
                  "feedback_at": row["origin"] + horizon,
                  "prediction": prediction, "feedback": feedback}
        output.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
        output.flush()
    return {"instances": len(records), "scored_instances": len(maes),
            "mean_selected_mae": sum(maes) / len(maes) if maes else None,
            "instances_with_errors": failures,
            "ranker_training_runs": agent.ranker.training_runs,
            "ranker_optimizer_steps": agent.ranker.optimizer_steps}


def demo_records() -> list[dict]:
    """Two series, 16 windows each, one common H=4/daily/period=8 configuration."""
    import numpy as np
    rng = np.random.default_rng(7)
    t = np.arange(128, dtype=float)
    first = 10 + 2 * np.sin(2 * np.pi * t / 8) + rng.normal(0, 0.15, len(t))
    first[96:] += 4  # level regime change visible only after it occurs
    second = 20 + 0.12 * t + rng.normal(0, 0.12, len(t))
    second[96:] = second[95] - 0.25 * np.arange(1, 33) + rng.normal(0, 0.12, 32)
    rows = []
    for series_id, values in (("seasonal", first), ("trend", second)):
        for origin in range(64, 128, 4):
            rows.append({"series_id": series_id, "origin": origin,
                         "history": values[:origin].tolist(), "actual": values[origin:origin + 4].tolist()})
    return rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Independent original-FASE paper reproduction")
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="CPU diagnostic with synthetic series and cheap local tools")
    demo.add_argument("--output", default="runs/demo.jsonl")
    run = subparsers.add_parser("run", help="One configuration from a series-major JSONL replay")
    run.add_argument("--input", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--horizon", type=int, required=True)
    run.add_argument("--freq", default="D")
    run.add_argument("--seasonal-period", type=int, default=1)
    run.add_argument("--models", default=",".join(PAPER_MODELS))
    run.add_argument("--backend", choices=("local", "mcp"), default="mcp")
    run.add_argument("--controller", choices=("deterministic", "llm"), default="llm")
    run.add_argument("--mcp-url", default="http://127.0.0.1:8765/mcp")
    run.add_argument("--device", default="cpu", help="Ranker device; model-server devices are configured separately")
    return parser


async def _run(args) -> dict:
    from .backends import LocalBackend, MCPBackend
    from .engine import FASEAgent
    from .selectors import LLMSelector, deterministic_selector
    if args.command == "demo":
        import torch
        torch.set_num_threads(1)
        horizon, freq, seasonal_period = 4, "D", 8
        backend_name, controller_name = "local", "deterministic"
        models = ("seasonal_naive", "last_value", "linear_trend")
        config = replace(FASEConfig(), hidden_sizes=(32, 16), recent_capacity=8, long_capacity=12,
                         top_k=4, warmup=4, initial_epochs=2, update_every=4, update_batches=2,
                         batch_size=8, buffer_capacity=64)
        rows = demo_records()
        backend, selector = LocalBackend(), deterministic_selector
    else:
        horizon, freq, seasonal_period = args.horizon, args.freq, args.seasonal_period
        backend_name, controller_name = args.backend, args.controller
        models = tuple(v.strip() for v in args.models.split(","))
        config = FASEConfig(device=args.device)
        rows = read_records(args.input)
        backend = LocalBackend() if args.backend == "local" else MCPBackend(args.mcp_url)
        selector = deterministic_selector if args.controller == "deterministic" else LLMSelector()
    rows = validate_records(rows, horizon=horizon, freq=freq, seasonal_period=seasonal_period)
    if len(models) < 2 or len(set(models)) != len(models) or any(not v for v in models):
        raise ValueError("--models requires at least two distinct, nonempty model IDs")
    if backend_name == "local" and set(models) - {"seasonal_naive", "last_value", "linear_trend"}:
        raise ValueError("local backend only supports seasonal_naive,last_value,linear_trend; specify --models")
    path = Path(args.output)
    if path.exists():
        raise FileExistsError(f"output already exists: {path}; choose another output filename")
    agent = FASEAgent(horizon, models, backend, selector, freq=freq, seasonal_period=seasonal_period, config=config)
    manifest = {"implementation": "independent-paper-reproduction", "configuration_reset": True,
                "horizon": horizon, "freq": freq, "seasonal_period": seasonal_period,
                "model_ids": models, "backend": backend_name, "controller": controller_name,
                "diagnostic": args.command == "demo" or backend_name == "local" or controller_name == "deterministic",
                "paper_model_pool": models == PAPER_MODELS, "config": asdict(config),
                "protocol": "series-major; full-horizon feedback; memory/ranker shared only inside this configuration"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as output:
        summary = await replay(agent, rows, horizon=horizon, output=output, manifest=manifest)
    return {"output": str(path.resolve()), **summary, "diagnostic": manifest["diagnostic"]}


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = asyncio.run(_run(args))
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"FASE: {exc}") from exc
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0
