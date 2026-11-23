import asyncio
import json

import numpy as np
import pytest

from fase.backends import LocalBackend, MCPBackend, _decode_mcp_result, interpolate_history
from fase.selectors import LLMSelector, _parse_choice, deterministic_selector


def run(awaitable):
    return asyncio.run(awaitable)


def context():
    return {"candidate_ids": ["seasonal_naive", "chronos2"],
            "baseline_model": "seasonal_naive", "task": {"horizon": 2},
            "features": {}, "retrieved": [], "policy_ranking": None,
            "model_cards": {}}


def test_interpolation_uses_only_visible_history_and_handles_boundaries():
    np.testing.assert_allclose(interpolate_history([None, 1, None, 5, None]), [1, 1, 3, 5, 5])
    np.testing.assert_allclose(interpolate_history([None, None]), [0, 0])
    with pytest.raises(ValueError):
        interpolate_history([1, float("inf")])


def test_local_season_and_demo_quantiles():
    result = run(LocalBackend()("seasonal_naive", [1, 2, 3, 1, 2, 3], 4, "D", 3))
    assert result["point"] == [1, 2, 3, 1]
    assert set(result["quantiles"]) == {f"{i / 10:g}" for i in range(1, 10)}
    assert result["quantile_origin"] == "empirical_residual_demo"
    assert run(LocalBackend()("linear_trend", [None], 2))["point"] == [0, 0]
    with pytest.raises(ValueError):
        run(LocalBackend()("chronos2", [1, 2], 2))


def test_mcp_preserves_native_missing_and_never_synthesizes_quantiles():
    calls = []

    class Client:
        def __init__(self, url):
            assert url == "http://example.test/mcp"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def call_tool(self, name, arguments):
            calls.append((name, arguments))
            return {"structured_content": {"point": [3, 4], "q10": [2, 3], "q90": [4, 5]}}

    backend = MCPBackend("http://example.test/mcp", client_factory=Client)
    result = run(backend("chronos2", [1, None, 3], 2))
    assert calls[0][1]["values"] == [1, None, 3]
    assert calls[0][1]["model"] == "chronos2"
    assert "quantiles" not in result
    run(backend("timesfm2_5", [1, None, 3], 2))
    assert calls[-1][1]["values"] == [1, 2, 3]
    assert calls[-1][1]["model"] == "timesfm2_5"
    alias = MCPBackend("http://example.test/mcp", aliases={"timesfm2_5": "timesfm3"}, client_factory=Client)
    assert run(alias("timesfm2_5", [1, 2], 2))["backend_model"] == "timesfm3"


def test_mcp_errors_and_text_payloads():
    assert _decode_mcp_result({"content": [{"type": "text", "text": '{"point":[1]}'}]}) == {"point": [1]}
    with pytest.raises(RuntimeError):
        _decode_mcp_result({"is_error": True, "content": []})
    with pytest.raises(ValueError):
        _decode_mcp_result({"content": [{"text": "[]"}]})


def test_diagnostic_selector_uses_ranks_not_cross_case_error_scale():
    ctx = context()
    assert deterministic_selector(ctx) == "seasonal_naive"
    ctx["retrieved"] = [{"losses": {"seasonal_naive": 10000, "chronos2": 9000}},
                        {"losses": {"seasonal_naive": 1, "chronos2": 2}},
                        {"losses": {"seasonal_naive": 4, "chronos2": 3}}]
    assert deterministic_selector(ctx) == "chronos2"
    ctx["policy_ranking"] = ["unknown", "seasonal_naive", "chronos2"]
    assert deterministic_selector(ctx) == "seasonal_naive"


def test_llm_prompt_excludes_accidental_current_labels_and_forecasts(monkeypatch):
    monkeypatch.delenv("FASE_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("FASE_LLM_API_KEY", raising=False)
    monkeypatch.delenv("FASE_LLM_MODEL", raising=False)
    with pytest.raises(ValueError):
        LLMSelector()
    selector = LLMSelector("http://example.test/v1", "fake-test-key", "test-model")
    captured = []

    def complete(payload):
        captured.append(payload)
        return '```json\n{"selected_model_id":"chronos2","reason":"test"}\n```'

    monkeypatch.setattr(selector, "_complete", complete)
    ctx = context()
    ctx["actual"] = [1234567]
    ctx["forecasts"] = {"chronos2": [1234567]}
    assert run(selector(ctx)) == "chronos2"
    transmitted = json.loads(captured[0]["messages"][1]["content"])
    assert "actual" not in transmitted and "forecasts" not in transmitted
    assert len(transmitted["feature_definitions"]) == 18
    assert captured[0]["temperature"] == 0.1 and captured[0]["top_p"] == 1.0
    with pytest.raises(ValueError):
        _parse_choice('{"selected_model_id":"other"}', ctx["candidate_ids"])


def test_llm_http_envelope(monkeypatch):
    seen = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b'{"choices":[{"message":{"content":"{\\"selected_model_id\\":\\"chronos2\\"}"}}]}'

    def fake_urlopen(request, timeout):
        seen.append(request)
        assert timeout == 3
        return Response()

    monkeypatch.setattr("fase.selectors.urlopen", fake_urlopen)
    selector = LLMSelector("http://example.test/v1/", "fake-test-key", "test-model", timeout=3)
    assert run(selector(context())) == "chronos2"
    assert seen[0].full_url == "http://example.test/v1/chat/completions"
    assert seen[0].get_header("Authorization") == "Bearer fake-test-key"
