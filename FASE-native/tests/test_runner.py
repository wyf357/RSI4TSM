import asyncio
from io import StringIO
import json
from types import SimpleNamespace

import pytest

from fase.runner import demo_records, read_records, replay, validate_records


def rows():
    return [{"series_id": "a", "history": [1, 2, 3, 4], "actual": [5, 6]},
            {"series_id": "a", "history": [1, 2, 3, 4, 5, 6], "actual": [7, 8]},
            {"series_id": "b", "history": [10, 20, 30, 40], "actual": [50, 60]}]


def validate(value):
    return validate_records(value, horizon=2, freq="D", seasonal_period=1)


def test_series_major_has_independent_clocks_and_unique_ids():
    result = validate(rows())
    assert [r["origin"] for r in result] == [4, 6, 4]
    assert [r["instance_id"] for r in result] == ["a:4", "a:6", "b:4"]
    assert all("dataset_id" not in r and "family" not in r for r in result)


def test_overlap_and_reappearing_series_rejected():
    data = rows()
    data[1]["origin"] = 5
    data[1]["history"] = [1, 2, 3, 4, 5]
    with pytest.raises(ValueError, match="overlapping"):
        validate(data)
    data = rows()
    data.append({"series_id": "a", "origin": 8, "history": [1, 2], "actual": [9, 10]})
    with pytest.raises(ValueError, match="series-major"):
        validate(data)


@pytest.mark.parametrize("mutation", [
    lambda x: x[0].update(horizon=3),
    lambda x: x[0].update(freq="H"),
    lambda x: x[0].update(seasonal_period=True),
    lambda x: x[0].update(actual=[1]),
    lambda x: x[0].update(history=[[1, 2]]),
    lambda x: x[0].update(origin=True),
    lambda x: x[0].update(history=[1, float("inf")]),
    lambda x: x[0].update(covariates=[[1], [2]]),
    lambda x: x[1].update(instance_id="a:4"),
])
def test_input_failures_are_rejected_before_replay(mutation):
    data = rows()
    mutation(data)
    with pytest.raises(ValueError):
        validate(data)


def test_empty_input_and_nonstandard_json_rejected(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        validate([])
    path = tmp_path / "invalid.jsonl"
    path.write_text('{"history":[NaN]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="use null"):
        read_records(path)


def test_replay_keeps_labels_out_of_prediction_and_releases_full_horizon():
    class Agent:
        ranker = SimpleNamespace(training_runs=2, optimizer_steps=4)

        def __init__(self):
            self.events = []

        async def predict(self, history, **kwargs):
            assert "actual" not in kwargs
            self.events.append(("predict", kwargs["series_id"], kwargs["origin"], list(history)))
            return {"run_id": kwargs["instance_id"], "errors": []}

        def feedback(self, run_id, actual, observed_until):
            self.events.append(("feedback", run_id, observed_until, list(actual)))
            return {"selected_metrics": {"mae": 0.25}}

    data, agent, output = validate(rows()), Agent(), StringIO()
    summary = asyncio.run(replay(agent, data, horizon=2, output=output, manifest={"diagnostic": True}))
    assert [e[0] for e in agent.events] == ["predict", "feedback"] * 3
    assert [e[2] for e in agent.events if e[0] == "feedback"] == [6, 8, 6]
    assert summary["instances"] == 3 and summary["mean_selected_mae"] == 0.25
    emitted = [json.loads(line) for line in output.getvalue().splitlines()]
    assert emitted[0]["type"] == "configuration"
    assert len(emitted) == 4


def test_demo_has_32_instances_one_configuration():
    data = validate_records(demo_records(), horizon=4, freq="D", seasonal_period=8)
    assert len(data) == 32
    assert len({r["series_id"] for r in data}) == 2
    assert all(len(r["actual"]) == 4 for r in data)
