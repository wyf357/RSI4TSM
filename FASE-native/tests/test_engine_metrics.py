import asyncio
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from fase.config import FASEConfig
from fase.engine import FASEAgent
from fase.metrics import validate_forecast, score_forecast


MODELS = ("seasonal_naive", "exact")


def make_agent(backend=None, selector=None):
    async def default_backend(model, history, horizon, **kwargs):
        point = [2., 3.] if model == "exact" else [0., 0.]
        return {"point": point}
    return FASEAgent(2, MODELS, backend or default_backend, selector or (lambda _: "exact"),
                     config=replace(FASEConfig(), hidden_sizes=(8,), warmup=2, initial_epochs=1,
                                    batch_size=2, update_every=2, update_batches=1))


def test_selection_precedes_every_tool_and_labels_only_enter_feedback():
    async def scenario():
        events, contexts = [], []
        def selector(context):
            events.append("select")
            contexts.append(deepcopy(context))
            assert "actual" not in context and "candidate_forecasts" not in context
            assert "recent_history" not in context
            return "exact"
        async def backend(model, history, horizon, **kwargs):
            events.append(model)
            assert history == [1, 2, 3, 4]
            return {"point": [2., 3.]}
        a = make_agent(backend, selector)
        p = await a.predict([1, 2, 3, 4], instance_id="first")
        assert events == ["select", *MODELS]
        assert not contexts[0]["retrieved"] and a.ranker.observed_count == 0 and len(a.memory) == 0
        a.feedback(p["run_id"], [2, 3], observed_until=6)
        await a.predict([1, 2, 3, 4], instance_id="next-series", series_id="second")
        assert len(contexts[1]["retrieved"]) == 1
        assert "history" not in contexts[1]["retrieved"][0] and "actual" not in contexts[1]["retrieved"][0]
    asyncio.run(scenario())


def test_maturity_shape_duplicate_feedback_and_no_backward_clock():
    async def scenario():
        a = make_agent()
        p = await a.predict([1, 2, 3, 4])
        with pytest.raises(ValueError, match="previous"):
            await a.predict([1, 2, 3, 4])
        with pytest.raises(ValueError, match="matured"):
            a.feedback(p["run_id"], [2, 3], observed_until=5)
        with pytest.raises(ValueError, match="exactly"):
            a.feedback(p["run_id"], [2], observed_until=6)
        assert len(a.memory) == 0 and a.pending_count == 1 and a.ranker.observed_count == 0
        f = a.feedback(p["run_id"], [2, 3], observed_until=6)
        assert f["memory_added"] and a.pending_count == 0
        with pytest.raises(ValueError, match="already consumed"):
            a.feedback(p["run_id"], [2, 3], observed_until=6)
        with pytest.raises(ValueError, match="already revealed"):
            await a.predict([1, 2, 3, 4], origin=4)
        await a.predict([1, 2, 3, 4, 2, 3], origin=6)
    asyncio.run(scenario())


def test_public_mutation_cannot_change_pending_forecasts_or_features():
    async def scenario():
        def selector(context):
            context["features"].clear()
            context["candidate_ids"].clear()
            return "exact"
        a = make_agent(selector=selector)
        history = [1, 2, 3, 4]
        p = await a.predict(history)
        assert len(p["features"]) == 18
        p["candidate_forecasts"]["exact"]["point"][0] = 1000
        p["features"].clear()
        history[:] = [999]
        result = a.feedback(p["run_id"], [2, 3], observed_until=6)
        assert result["selected_metrics"]["mae"] == 0
        assert len(a.memory.entries()[0].features) == 18
    asyncio.run(scenario())


def test_each_configuration_is_independent_but_series_share_experience():
    async def scenario():
        a, b = make_agent(), make_agent()
        for series in ("series-a", "series-b"):
            p = await a.predict([1, 2, 3, 4], series_id=series)
            if series == "series-b":
                assert p["retrieved_ids"]
            a.feedback(p["run_id"], [2, 3], observed_until=6)
        assert len(a.memory) == 2 and a.ranker.trained
        assert len(b.memory) == 0 and b.ranker.observed_count == 0 and not b.ranker.trained
        assert not hasattr(a, "start_dataset")
    asyncio.run(scenario())


def test_failed_tool_fallback_is_logged_and_incomplete_pool_does_not_train():
    async def scenario():
        async def backend(model, history, horizon, **kwargs):
            if model == "exact":
                raise RuntimeError("offline model")
            return {"point": [2., 3.]}
        a = make_agent(backend)
        p = await a.predict([1, 2, 3, 4])
        assert p["requested_model"] == "exact" and p["selected_model"] == "seasonal_naive" and p["fallback"]
        assert p["errors"][0]["model"] == "exact"
        f = a.feedback(p["run_id"], [2, 3], observed_until=6)
        assert f["selected_metrics"]["mae"] == 0
        assert not f["memory_added"] and not f["complete_candidate_feedback"]
        assert not f["ranker_updated"] and a.ranker.observed_count == 0 and len(a.memory) == 0
    asyncio.run(scenario())


def test_all_missing_target_skips_learning_and_covariates_cannot_include_future():
    async def scenario():
        a = make_agent()
        with pytest.raises(ValueError, match="visible history"):
            await a.predict([1, 2, 3, 4], covariates=[[1]] * 6)
        p = await a.predict([1, 2, 3, 4])
        f = a.feedback(p["run_id"], [None, None], observed_until=6)
        assert f["status"] == "unscored" and not f["memory_added"] and a.pending_count == 0
    asyncio.run(scenario())


def test_invalid_controller_response_is_explicit_and_retryable():
    async def scenario():
        a = make_agent(selector=lambda _: "unknown")
        with pytest.raises(ValueError, match="unsupported tool"):
            await a.predict([1, 2, 3, 4])
        assert not a.pending_count and not a._inflight
        a.selector = lambda _: "exact"
        await a.predict([1, 2, 3, 4])
    asyncio.run(scenario())


def test_nine_quantile_metrics_and_missing_quantiles_are_not_interpolated():
    full = validate_forecast({"point": [2, 4], "quantiles": {str(i / 10): [2, 4] for i in range(1, 10)}}, 2, "x")
    score = score_forecast(full, [1, 3], [1, 2, 3, 4], 1)
    assert score["mae"] == pytest.approx(1)
    assert score["rmse"] == pytest.approx(1) and score["mase"] == pytest.approx(1)
    assert score["wql"] == pytest.approx(.5) and score["crps_quantile"] == pytest.approx(1)
    legacy = validate_forecast({"point": [2, 4], "q10": [1, 3], "q90": [3, 5]}, 2, "x")
    score = score_forecast(legacy, [1, 3], [1, 2, 3, 4], 1)
    assert score["wql"] is None and score["crps_quantile"] is None
    assert not score["quantiles_complete"]
    assert score_forecast(full, [None, 3], [5, 5, 5], 1)["mase"] is None
    assert score_forecast(full, [0, 0], [1, 2, 3], 1)["wql"] is None
    with pytest.raises(ValueError):
        validate_forecast({"point": [1, float("nan")]}, 2, "x")


def test_wql_large_values_do_not_overflow_to_false_zero():
    f = validate_forecast({"point": [1e308, 1e308],
                           "quantiles": {str(i / 10): [9e307, 9e307] for i in range(1, 10)}}, 2, "x")
    metrics = score_forecast(f, [1e308, 1e308], [1., 2.], 1)
    assert metrics["wql"] == pytest.approx(.1)
    assert metrics["crps_quantile"] == pytest.approx(1e307)


def test_all_failed_tools_are_not_reported_as_scored():
    async def scenario():
        def backend(*args, **kwargs):
            raise RuntimeError("offline")
        a = make_agent(backend)
        p = await a.predict([1, 2, 3, 4])
        f = a.feedback(p["run_id"], [2, 3], observed_until=6)
        assert f["status"] == "failed" and f["selected_metrics"] is None
        assert not f["memory_added"]
    asyncio.run(scenario())
