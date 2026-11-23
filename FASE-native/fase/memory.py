"""Paper-based native FASE episodic memory, without dataset transfer rules.

Equations (1) and (2) define statistical distance and retention. This is an
independent implementation, not the authors' source code. Each feature group
has equal weight. Missing values are omitted from feature and group averages;
no comparable features gives distance one. A zero population standard
deviation gives distance zero for equal values and one otherwise. The paper
does not specify those numerical edge cases or pool tie-breaking, so these
conventions are explicit and deterministic.

Only completed cases enter memory. Call ``update_retention`` after feedback,
using IDs saved by the original prediction-time retrieval, then ``add`` the
completed experience. Future labels and raw histories are not required here.
"""

from __future__ import annotations

import math
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import numpy as np

from .features import FEATURE_GROUPS


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class Experience:
    """One completed forecasting case with observable statistics and feedback."""

    id: str
    features: dict[str, float | None]
    losses: dict[str, float]
    selected_model: str
    task: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Experience requires a nonempty string id")
        if not isinstance(self.task, dict):
            raise ValueError("task must contain horizon and freq")
        _integer(self.task.get("horizon"), "task.horizon", 1)
        if not isinstance(self.task.get("freq"), str) or not self.task["freq"].strip():
            raise ValueError("task.freq must be a nonempty string")
        if not self.losses:
            raise ValueError("Completed candidate losses are required")
        losses: dict[str, float] = {}
        for model, value in self.losses.items():
            number = _finite(value)
            if not isinstance(model, str) or not model or number is None or number < 0:
                raise ValueError("Candidate losses must have names and finite nonnegative values")
            losses[model] = number
        if self.selected_model not in losses:
            raise ValueError("selected_model must have a completed loss")
        object.__setattr__(self, "features", {str(k): _finite(v) for k, v in self.features.items()})
        object.__setattr__(self, "losses", losses)
        object.__setattr__(self, "task", deepcopy(self.task))
        object.__setattr__(self, "metrics", deepcopy(self.metrics))

    @property
    def best_models(self) -> tuple[str, ...]:
        """All tied minimizers; selected and optimal models are distinct roles."""
        minimum = min(self.losses.values())
        return tuple(sorted(model for model, loss in self.losses.items() if loss == minimum))

    def as_dict(self) -> dict[str, Any]:
        """Return a fully detached representation, including nested metadata."""
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Experience:
        return cls(
            id=value["id"], features=value["features"], losses=value["losses"],
            selected_model=value["selected_model"], task=value["task"],
            metrics=value.get("metrics", {}),
        )


def statistical_distance(
    left: Mapping[str, float | None],
    right: Mapping[str, float | None],
    scales: Mapping[str, float],
) -> float:
    """Equation (1): mean over groups of mean rho(|a-b|/scale), rho(z)=z/(1+z)."""
    group_distances: list[float] = []
    for names in FEATURE_GROUPS.values():
        distances: list[float] = []
        for name in names:
            a, b = _finite(left.get(name)), _finite(right.get(name))
            if a is None or b is None:
                continue
            scale = _finite(scales.get(name))
            difference = abs(a - b)
            if difference == 0:
                distances.append(0.0)
            elif scale is None or scale <= 0 or not math.isfinite(difference):
                distances.append(1.0)
            else:
                # Algebraically rho(difference / scale), without that quotient's
                # overflow for small scales or large finite feature values.
                total = difference + scale
                distances.append(
                    difference / total if math.isfinite(total)
                    else 1.0 / (1.0 + scale / difference)
                )
        if distances:
            group_distances.append(sum(distances) / len(distances))
    return sum(group_distances) / len(group_distances) if group_distances else 1.0


class EpisodicMemory:
    """Recent FIFO pool and a long-term pool selected by average retention."""

    def __init__(self, recent_capacity: int = 100, long_capacity: int = 900, top_k: int = 10):
        self.recent_capacity = _integer(recent_capacity, "recent_capacity", 1)
        self.long_capacity = _integer(long_capacity, "long_capacity")
        self.top_k = _integer(top_k, "top_k")
        self._recent: list[Experience] = []
        self._long: list[Experience] = []
        self._retention_sum: dict[str, float] = {}
        self._retention_count: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._recent) + len(self._long)

    def _active(self) -> list[Experience]:
        return self._recent + self._long

    def entries(self) -> list[Experience]:
        """Return detached experiences in recent-then-long pool order."""
        return deepcopy(self._active())

    def retention(self, entry_id: str) -> float:
        count = self._retention_count.get(entry_id, 0)
        return self._retention_sum.get(entry_id, 0.0) / count if count else 0.0

    def _scales(self) -> dict[str, float]:
        active = self._active()
        scales: dict[str, float] = {}
        for names in FEATURE_GROUPS.values():
            for name in names:
                values = [_finite(entry.features.get(name)) for entry in active]
                observed = [value for value in values if value is not None]
                with np.errstate(over="ignore", invalid="ignore"):
                    scales[name] = float(np.std(observed)) if observed else 0.0
        return scales

    def distance(self, left: Mapping[str, float | None], right: Mapping[str, float | None]) -> float:
        return statistical_distance(left, right, self._scales())

    def retrieve(self, features: Mapping[str, float | None], k: int | None = None) -> list[dict]:
        """Retrieve nearest experiences from both pools, with no dataset filter."""
        limit = self.top_k if k is None else _integer(k, "k")
        if limit == 0:
            return []
        scales = self._scales()
        records = [
            {**entry.as_dict(),
             "distance": statistical_distance(features, entry.features, scales),
             "retention": self.retention(entry.id)}
            for entry in self._active()
        ]
        # Stable pool order breaks distance ties deterministically.
        return sorted(records, key=lambda record: record["distance"])[:limit]

    def update_retention(self, features: Mapping[str, float | None], retrieved_ids: list[str]) -> None:
        """Equation (2), using IDs recorded at prediction time.

        Partition by (selected model, entire tied-best model set). Only a
        partition's nearest entry can contribute: second distance minus first,
        or 1 minus first for a singleton. It contributes only if retrieved.
        Every active entry receives an update, including a zero contribution.
        """
        included = set(retrieved_ids)
        scales = self._scales()
        active = self._active()
        partitions: dict[tuple[str, tuple[str, ...]], list[tuple[float, Experience]]] = defaultdict(list)
        for entry in active:
            distance = statistical_distance(features, entry.features, scales)
            partitions[(entry.selected_model, entry.best_models)].append((distance, entry))
        contributions: dict[str, float] = {}
        for partition in partitions.values():
            partition.sort(key=lambda pair: pair[0])
            nearest_distance, nearest = partition[0]
            if nearest.id in included:
                contributions[nearest.id] = (
                    partition[1][0] - nearest_distance if len(partition) > 1
                    else 1.0 - nearest_distance
                )
        for entry in active:
            self._retention_sum[entry.id] += contributions.get(entry.id, 0.0)
            self._retention_count[entry.id] += 1

    def _forget(self, entry: Experience) -> None:
        self._retention_sum.pop(entry.id, None)
        self._retention_count.pop(entry.id, None)

    def add(self, entry: Experience) -> None:
        if not isinstance(entry, Experience):
            raise TypeError("add requires an Experience")
        if any(existing.id == entry.id for existing in self._active()):
            raise ValueError(f"Duplicate experience id: {entry.id}")
        # Frozen dataclasses still contain mutable dictionaries.
        self._recent.append(deepcopy(entry))
        self._retention_sum[entry.id] = 0.0
        self._retention_count[entry.id] = 0
        if len(self._recent) <= self.recent_capacity:
            return
        candidate = self._recent.pop(0)
        if len(self._long) < self.long_capacity:
            self._long.append(candidate)
        elif self.long_capacity:
            worst_index = min(range(len(self._long)), key=lambda index: self.retention(self._long[index].id))
            worst = self._long[worst_index]
            # Equal retention preserves the incumbent.
            if self.retention(candidate.id) > self.retention(worst.id):
                self._long[worst_index] = candidate
                self._forget(worst)
            else:
                self._forget(candidate)
        else:
            self._forget(candidate)

    def clear(self) -> None:
        self._recent.clear()
        self._long.clear()
        self._retention_sum.clear()
        self._retention_count.clear()

    def to_state(self) -> dict:
        return {
            "version": 1,
            "recent_capacity": self.recent_capacity,
            "long_capacity": self.long_capacity,
            "top_k": self.top_k,
            "recent": [entry.as_dict() for entry in self._recent],
            "long": [entry.as_dict() for entry in self._long],
            "retention_sum": dict(self._retention_sum),
            "retention_count": dict(self._retention_count),
        }

    def snapshot(self) -> dict:
        return self.to_state()

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> EpisodicMemory:
        if state.get("version") != 1:
            raise ValueError("Unsupported episodic memory state version")
        memory = cls(state["recent_capacity"], state["long_capacity"], state["top_k"])
        memory._recent = [Experience.from_dict(entry) for entry in state["recent"]]
        memory._long = [Experience.from_dict(entry) for entry in state["long"]]
        if len(memory._recent) > memory.recent_capacity or len(memory._long) > memory.long_capacity:
            raise ValueError("Saved episodic memory exceeds configured capacities")
        ids = [entry.id for entry in memory._active()]
        if len(set(ids)) != len(ids):
            raise ValueError("Saved episodic memory has duplicate ids")
        for entry_id in ids:
            count = _integer(state["retention_count"].get(entry_id, 0), "retention_count")
            total = _finite(state["retention_sum"].get(entry_id, 0.0))
            if total is None or total < 0 or total > count:
                raise ValueError("Invalid saved retention statistic")
            memory._retention_count[entry_id] = count
            memory._retention_sum[entry_id] = total
        return memory
