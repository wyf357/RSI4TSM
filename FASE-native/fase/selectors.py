"""History-only controllers; no current candidate outputs or target labels."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
from typing import Any, Mapping
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


# Compact descriptions accompany the definitions implemented by features.py.
FEATURE_DESCRIPTIONS = {
    "quality_profile.missing_ratio": "Fraction of missing target observations.",
    "quality_profile.zero_ratio": "Fraction of observed target values equal to zero.",
    "global_recent_dynamics.global_trend_strength": "OLS slope times full length divided by target standard deviation.",
    "global_recent_dynamics.recent_trend_strength": "Recent OLS slope times recent length divided by full standard deviation.",
    "global_recent_dynamics.recent_level_shift_strength": "Absolute recent-versus-earlier mean difference divided by full standard deviation.",
    "global_recent_dynamics.recent_scale_change_strength": "Absolute difference between recent and earlier standard deviations divided by their sum.",
    "change_regime_analysis.change_strength": "Largest standardized mean shift over central candidate splits.",
    "nonlinear_complexity.linear_fit_error_ratio": "One-step linear-fit error relative to persistence error.",
    "nonlinear_complexity.turning_behavior_ratio": "Fraction of observed adjacent increments with changing direction.",
    "nonlinear_complexity.direction_entropy": "Binary entropy of upward versus non-upward changes in adjacent observed pairs.",
    "dependence_screen.spectral_concentration": "Share of detrended spectral energy in the three strongest nonzero frequencies.",
    "background.entropy": "Normalized entropy of spectral power.",
    "background.stability": "Variance of standardized block means.",
    "missingness_structure.longest_missing_block": "Longest consecutive missing run; null if inapplicable.",
    "time_varying_periodicity.recent_period_strength": "Dominant recent-period energy strength when estimable.",
    "covariate_relationship.strongest_covariate_relation": "Strongest absolute contemporaneous correlation with historical covariates.",
    "covariate_relationship.covariate_relation_stability": "Agreement between first-half and second-half target-covariate correlations, averaged over valid pairs.",
    "intermittent_structure.recent_event_rate_change": "Change in nonzero-event rate for intermittent series.",
}


def _allowed(context: Mapping[str, Any]) -> list[str]:
    candidates = list(context.get("candidate_ids", []))
    if not candidates or len(set(candidates)) != len(candidates) or any(not isinstance(v, str) or not v for v in candidates):
        raise ValueError("context requires unique nonempty candidate_ids")
    return candidates


def deterministic_selector(context: Mapping[str, Any]) -> str:
    """Diagnostic controller: online ranker, then memory mean ranks, then baseline.

    This is a reproducible CPU smoke-test controller, not the paper's LLM.
    """
    candidates = _allowed(context)
    for model in context.get("policy_ranking") or []:
        if model in candidates:
            return model
    ranks = {model: [] for model in candidates}
    for case in context.get("retrieved") or []:
        observed = {}
        for model, value in (case.get("losses") or {}).items():
            if model not in candidates:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number) and number >= 0:
                observed[model] = number
        if len(observed) < 2:
            continue
        for model, value in observed.items():
            smaller = sum(v < value for v in observed.values())
            equal = sum(v == value for v in observed.values())
            ranks[model].append((smaller + (equal - 1) / 2) / (len(observed) - 1))
    available = [model for model in candidates if ranks[model]]
    if available:
        return min(available, key=lambda model: (sum(ranks[model]) / len(ranks[model]), candidates.index(model)))
    baseline = context.get("baseline_model")
    return baseline if baseline in candidates else candidates[0]


def _parse_choice(content: str, candidates: list[str]) -> str:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        result = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise ValueError("LLM must return one JSON object with selected_model_id") from exc
    selected = result.get("selected_model_id") if isinstance(result, dict) else None
    if selected not in candidates:
        raise ValueError("LLM selected_model_id is outside candidate_ids")
    return selected


class LLMSelector:
    """Generic OpenAI-compatible HTTP chat endpoint, without an SDK dependency.

    Configuration is explicit or taken from FASE_LLM_BASE_URL,
    FASE_LLM_API_KEY, FASE_LLM_MODEL. Project .env files are never auto-loaded.
    A provider-specific reasoning payload can be supplied in extra_body.
    """

    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, timeout: float = 120.0,
                 extra_body: Mapping[str, Any] | None = None):
        self.base_url = (base_url if base_url is not None else os.environ.get("FASE_LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("FASE_LLM_API_KEY", "")
        self.model = model if model is not None else os.environ.get("FASE_LLM_MODEL", "")
        if not self.base_url or not self.api_key or not self.model:
            raise ValueError("LLMSelector requires FASE_LLM_BASE_URL, FASE_LLM_API_KEY and FASE_LLM_MODEL (or explicit arguments)")
        if urlsplit(self.base_url).scheme not in ("http", "https"):
            raise ValueError("LLM base_url must be an HTTP or HTTPS endpoint")
        if not math.isfinite(float(timeout)) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        self.timeout = float(timeout)
        self.extra_body = dict(extra_body or {})
        protected = {"model", "messages", "stream"}
        if protected.intersection(self.extra_body):
            raise ValueError("extra_body must not override model, messages or stream")

    def _complete(self, payload: dict) -> str:
        endpoint = self.base_url if self.base_url.endswith("/chat/completions") else self.base_url + "/chat/completions"
        request = Request(endpoint, data=json.dumps(payload, allow_nan=False).encode("utf-8"),
                          headers={"Authorization": "Bearer " + self.api_key,
                                   "Content-Type": "application/json"}, method="POST")
        with urlopen(request, timeout=self.timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("LLM endpoint returned no chat completion content") from exc
        if not isinstance(content, str):
            raise ValueError("LLM completion content must be a string")
        return content

    async def __call__(self, context: Mapping[str, Any]) -> str:
        candidates = _allowed(context)
        # Whitelist the public prompt fields. Even an accidental caller field
        # named actual or forecasts is not transmitted to the LLM endpoint.
        visible = {key: context[key] for key in (
            "candidate_ids", "baseline_model", "task", "features", "retrieved",
            "policy_ranking", "model_cards", "recent_history") if key in context}
        visible["feature_definitions"] = FEATURE_DESCRIPTIONS
        system = (
            "Select one forecasting tool from candidate_ids for the current task. "
            "You are given only visible historical statistics, completed historical "
            "cases, model cards and optional online ranking guidance. null means "
            "unavailable, not zero. Compare candidate metrics and ranks within each "
            "historical case. Lower point loss/MASE/WQL and lower policy scores are "
            "better. Current candidate predictions and future target labels are not "
            "available. Return only one JSON object with selected_model_id and reason. "
            'Example: {"selected_model_id":"seasonal_naive","reason":"..."}.'
        )
        payload = {"model": self.model, "temperature": 0.1, "top_p": 1.0,
                   **self.extra_body, "stream": False,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": json.dumps(visible, allow_nan=False)}]}
        content = await asyncio.to_thread(self._complete, payload)
        return _parse_choice(content, candidates)


def create_selector(name: str = "deterministic", **kwargs):
    if name == "deterministic":
        return deterministic_selector
    if name == "llm":
        return LLMSelector(**kwargs)
    raise ValueError(f"unknown selector {name!r}")
