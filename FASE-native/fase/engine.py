"""One independent FASE configuration, with explicit full-horizon feedback.

There is no Source/Target role, Dataset inheritance or transfer gate. Instantiate
a new agent for each (dataset, frequency, term/horizon) configuration externally.
One prediction is pending at a time, matching the paper's sequential replay.
"""

from __future__ import annotations

from copy import deepcopy
import inspect
from typing import Sequence

from .config import FASEConfig, MODEL_CARDS
from .features import extract_features
from .memory import EpisodicMemory, Experience
from .metrics import values, validate_forecast, score_forecast, ranks
from .policy import OnlineRanker


async def _call(function, *args, **kwargs):
    result = function(*args, **kwargs)
    return await result if inspect.isawaitable(result) else result


class FASEAgent:
    def __init__(self, horizon: int, model_ids: Sequence[str], backend, selector, *,
                 freq="D", seasonal_period=1, config: FASEConfig | None = None, model_cards=None):
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if not isinstance(freq, str) or not freq.strip():
            raise ValueError("freq must be a nonempty string")
        if isinstance(seasonal_period, bool) or not isinstance(seasonal_period, int) or seasonal_period < 1:
            raise ValueError("seasonal_period must be a positive integer")
        self.horizon, self.freq, self.seasonal_period = horizon, freq, seasonal_period
        self.model_ids = tuple(model_ids)
        if "seasonal_naive" not in self.model_ids:
            raise ValueError("include seasonal_naive as the reference/failure fallback tool")
        if not callable(backend) or not callable(selector):
            raise ValueError("backend and selector must be callable")
        self.backend, self.selector = backend, selector
        self.config = config or FASEConfig()
        self.model_cards = {m: (model_cards or {}).get(m, MODEL_CARDS.get(m, "User-supplied frozen forecasting tool."))
                            for m in self.model_ids}
        self.memory = EpisodicMemory(self.config.recent_capacity, self.config.long_capacity, self.config.top_k)
        self.ranker = OnlineRanker(horizon, self.model_ids, self.config)
        self.feedback_count = 0
        self._counter = 0
        self._pending = None
        self._inflight = False
        self._used_ids = set()
        self._observed_until = {}  # separate clocks: series have no common timestamp

    @property
    def pending_count(self):
        return int(self._pending is not None)

    async def predict(self, history, *, instance_id=None, series_id="series-0", origin=None, covariates=None):
        """Select, then forecast with every tool. No target argument is accepted.

        Historical covariates enter statistics only in this target-only adapter
        implementation. To pass them to forecasting tools, supply an extended
        backend; do not claim covariate-enabled paper results from this API.
        """
        if self._pending is not None or self._inflight:
            raise ValueError("release the previous full-horizon feedback before predicting again")
        history = values(history, missing=True)
        if not history:
            raise ValueError("history cannot be empty")
        if not isinstance(series_id, str) or not series_id:
            raise ValueError("series_id must be a nonempty string")
        origin = len(history) if origin is None else origin
        if isinstance(origin, bool) or not isinstance(origin, int) or origin < 0:
            raise ValueError("origin must be a nonnegative integer index")
        if origin < len(history):
            raise ValueError("origin cannot precede the supplied historical context length")
        if origin < self._observed_until.get(series_id, 0):
            raise ValueError("origin precedes feedback already revealed for this series")
        run_id = instance_id if instance_id is not None else f"case-{self._counter + 1:06d}"
        if not isinstance(run_id, str) or not run_id or run_id in self._used_ids:
            raise ValueError("instance_id must be a distinct nonempty string")
        features = extract_features(history, horizon=self.horizon, freq=self.freq,
                                    seasonal_period=self.seasonal_period, covariates=covariates)
        encoded = self.ranker.encode(history)
        retrieved = self.memory.retrieve(features)
        policy_ranking = self.ranker.rank(encoded)
        task = {"horizon": self.horizon, "freq": self.freq, "seasonal_period": self.seasonal_period,
                "history_length": len(history)}
        context = {"task": task, "features": features, "retrieved": retrieved,
                   "policy_ranking": policy_ranking, "candidate_ids": list(self.model_ids),
                   "baseline_model": "seasonal_naive", "model_cards": self.model_cards}
        self._inflight = True
        try:
            # Controller sees neither current forecasts nor labels. A bad/failed
            # LLM response is explicit; it is never silently called an LLM run.
            requested = await _call(self.selector, deepcopy(context))
            if requested not in self.model_ids:
                raise ValueError(f"controller returned an unsupported tool: {requested!r}")
            forecasts, errors = {}, []
            # Sequential tool execution avoids loading several large tools onto
            # the GPU concurrently. All executions precede feedback release.
            for model in self.model_ids:
                try:
                    raw = await _call(self.backend, model, list(history), self.horizon,
                                      freq=self.freq, seasonal_period=self.seasonal_period)
                    forecasts[model] = validate_forecast(raw, self.horizon, model)
                except Exception as exc:
                    errors.append({"model": model, "type": type(exc).__name__, "message": str(exc)})
            selected = requested
            fallback = False
            if selected not in forecasts and "seasonal_naive" in forecasts:
                selected, fallback = "seasonal_naive", True
            result = {"run_id": run_id, "series_id": series_id, "origin": origin,
                      "feedback_at": origin + self.horizon, "task": task,
                      "requested_model": requested, "selected_model": selected,
                      "fallback": fallback, "forecast": forecasts.get(selected),
                      "candidate_forecasts": forecasts, "features": features,
                      "retrieved_ids": [item["id"] for item in retrieved],
                      "policy_ranking": policy_ranking, "errors": errors}
            # Freeze prediction-time evidence. Mutating the public prediction
            # or controller context cannot change later labels or retention.
            self._pending = {"prediction": deepcopy(result), "history": list(history), "encoded": encoded.copy()}
            self._counter += 1
            self._used_ids.add(run_id)
            return deepcopy(result)
        finally:
            self._inflight = False

    def feedback(self, run_id: str, actual, *, observed_until: int) -> dict:
        """Release an entire H-point target at or after its maturity index.

        There are no partial-prefix rewards. Missing observations may be null,
        but the entire target interval must have elapsed. Invalid calls leave
        the pending prediction available for a corrected feedback call.
        """
        if self._pending is None or self._pending["prediction"]["run_id"] != run_id:
            raise ValueError("run_id is not the pending prediction (or feedback was already consumed)")
        pending = self._pending
        prediction = pending["prediction"]
        if isinstance(observed_until, bool) or not isinstance(observed_until, int) or observed_until < prediction["feedback_at"]:
            raise ValueError("full-horizon feedback has not matured at observed_until")
        actual = values(actual, missing=True)
        if len(actual) != self.horizon:
            raise ValueError("actual must contain exactly horizon observations")
        observed = any(v is not None for v in actual)
        metrics = {m: score_forecast(f, actual, pending["history"], self.seasonal_period)
                   for m, f in prediction["candidate_forecasts"].items()} if observed else {}
        losses = {m: result["mae"] for m, result in metrics.items()}
        complete = observed and set(losses) == set(self.model_ids)
        updated = False
        if complete:
            evidence = {"by_model": metrics, "point_ranks": ranks(losses),
                        "wql_ranks": ranks({m: v["wql"] for m, v in metrics.items()}),
                        "point_loss": "mae"}
            experience = Experience(id=run_id, features=prediction["features"], losses=losses,
                                    selected_model=prediction["selected_model"], task=prediction["task"], metrics=evidence)
            # The ratio in Eq. (3) is invariant under the common MASE denominator.
            # Raw MAE therefore gives identical ranks/weights where MASE exists,
            # and keeps the constant-history edge case explicitly well-defined.
            updated = self.ranker.observe(pending["encoded"], losses)
            self.memory.update_retention(prediction["features"], prediction["retrieved_ids"])
            self.memory.add(experience)
        self.feedback_count += 1
        self._observed_until[prediction["series_id"]] = observed_until
        self._pending = None
        status = "unscored" if not observed else ("scored" if prediction["selected_model"] in metrics else "failed")
        return {"run_id": run_id, "status": status,
                "selected_model": prediction["selected_model"], "metrics": metrics,
                "selected_metrics": metrics.get(prediction["selected_model"]),
                "complete_candidate_feedback": bool(complete), "memory_added": bool(complete),
                "ranker_updated": updated, "memory_size": len(self.memory),
                "ranker_observed_count": self.ranker.observed_count,
                "training_runs": self.ranker.training_runs, "optimizer_steps": self.ranker.optimizer_steps,
                "skip_reason": None if complete else ("all targets missing" if not observed else "candidate failure")}
