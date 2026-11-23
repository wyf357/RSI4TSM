"""Behavioral checks for the paper-derived native features and memory."""

from __future__ import annotations

import json
import math
import unittest

import numpy as np

from fase.features import FEATURE_GROUPS, FEATURE_NAMES, MAX_HISTORY, extract_features
from fase.memory import EpisodicMemory, Experience, statistical_distance


TREND = "global_recent_dynamics.global_trend_strength"


def case(entry_id, value, *, losses=None, selected_model="a"):
    return Experience(
        id=entry_id,
        features={TREND: value},
        losses={"a": 1.0, "b": 2.0} if losses is None else losses,
        selected_model=selected_model,
        task={"horizon": 3, "freq": "D"},
        metrics={"a": {"mae": 1.0}},
    )


class DistanceTests(unittest.TestCase):
    def test_groups_have_equal_weight_instead_of_feature_count_weight(self):
        quality = FEATURE_GROUPS["quality_profile"]
        dynamics = FEATURE_GROUPS["global_recent_dynamics"]
        left = {name: 0.0 for name in quality + dynamics}
        right = {name: (1.0 if name in quality else 3.0) for name in left}
        scales = {name: 1.0 for name in left}
        # Two features have distance .5, four have .75: groups average to .625.
        self.assertAlmostEqual(statistical_distance(left, right, scales), 0.625)

    def test_missing_features_and_empty_groups_are_omitted(self):
        missing, valid = FEATURE_GROUPS["quality_profile"]
        left = {missing: None, valid: 0.0, TREND: float("nan")}
        right = {missing: 999.0, valid: 1.0, TREND: 99.0}
        self.assertEqual(statistical_distance(left, right, {valid: 1.0}), 0.5)
        self.assertEqual(statistical_distance({missing: None}, {missing: 0}, {}), 1.0)
        self.assertEqual(statistical_distance({}, {}, {}), 1.0)

    def test_zero_scale_equal_and_different_values(self):
        self.assertEqual(statistical_distance({TREND: 2}, {TREND: 2}, {TREND: 0}), 0.0)
        self.assertEqual(statistical_distance({TREND: 2}, {TREND: 3}, {TREND: 0}), 1.0)
        memory = EpisodicMemory()
        memory.add(case("one", 2))
        self.assertEqual(memory.retrieve({TREND: 2})[0]["distance"], 0.0)
        self.assertEqual(memory.retrieve({TREND: 3})[0]["distance"], 1.0)

    def test_scales_are_population_standard_deviations_of_active_memory(self):
        memory = EpisodicMemory()
        memory.add(case("zero", 0))
        memory.add(case("two", 2))
        distances = {item["id"]: item["distance"] for item in memory.retrieve({TREND: 0})}
        self.assertEqual(distances["zero"], 0.0)
        self.assertAlmostEqual(distances["two"], 2.0 / 3.0)


class MemoryTests(unittest.TestCase):
    def test_entire_tied_best_set_and_selected_model_define_partitions(self):
        memory = EpisodicMemory()
        tied = case("tied-near", 0, losses={"a": 1, "b": 1})
        memory.add(tied)
        memory.add(case("tied-far", 2, losses={"b": 1, "a": 1}))
        memory.add(case("solo-best", 0))
        memory.add(case("different-selection", 0, losses={"a": 1, "b": 1}, selected_model="b"))
        memory.update_retention({TREND: 0}, [entry.id for entry in memory.entries()])
        self.assertEqual(tied.best_models, ("a", "b"))
        self.assertGreater(memory.retention("tied-near"), 0)
        self.assertLess(memory.retention("tied-near"), 1)
        self.assertEqual(memory.retention("tied-far"), 0)
        self.assertEqual(memory.retention("solo-best"), 1)
        self.assertEqual(memory.retention("different-selection"), 1)

    def test_only_prediction_time_retrieved_ids_receive_contributions(self):
        memory = EpisodicMemory(top_k=1)
        memory.add(case("near", 0))
        memory.add(case("far", 2))
        retrieved = memory.retrieve({TREND: 0})
        ids = [entry["id"] for entry in retrieved]
        self.assertEqual(ids, ["near"])
        memory.update_retention({TREND: 0}, ids)
        contribution = memory.retention("near")
        self.assertGreater(contribution, 0)
        self.assertEqual(memory.retention("far"), 0)
        # A retrieval-free prediction does not reward a freshly recomputed NN.
        memory.update_retention({TREND: 0}, [])
        self.assertAlmostEqual(memory.retention("near"), contribution / 2)
        # Retrieving only a redundant, non-nearest member rewards neither.
        memory.update_retention({TREND: 0}, ["far"])
        self.assertAlmostEqual(memory.retention("near"), contribution / 3)
        self.assertEqual(memory.retention("far"), 0)

    def test_recent_fifo_promotes_by_retention_and_forgets_evicted_statistics(self):
        memory = EpisodicMemory(recent_capacity=1, long_capacity=1)
        memory.add(case("old", 0))
        memory.update_retention({TREND: 0}, ["old"])
        memory.add(case("useful", 2))
        state = memory.to_state()
        self.assertEqual([entry["id"] for entry in state["recent"]], ["useful"])
        self.assertEqual([entry["id"] for entry in state["long"]], ["old"])
        memory.update_retention({TREND: 2}, ["useful"])
        self.assertGreater(memory.retention("useful"), memory.retention("old"))
        memory.add(case("latest", 3))
        self.assertEqual({entry.id for entry in memory.entries()}, {"useful", "latest"})
        self.assertNotIn("old", memory.to_state()["retention_count"])
        self.assertEqual(len(memory), 2)

    def test_equal_retention_preserves_long_term_incumbent(self):
        memory = EpisodicMemory(recent_capacity=1, long_capacity=1)
        for entry_id in ("first", "second", "third"):
            memory.add(case(entry_id, 0))
        self.assertEqual({entry.id for entry in memory.entries()}, {"first", "third"})

    def test_native_records_are_defensive_and_have_no_dataset_fields(self):
        features = {TREND: 1}
        task = {"horizon": 3, "freq": "D", "description": {"unit": "count"}}
        metrics = {"a": {"mae": 1}}
        entry = Experience("e", features, {"a": 1}, "a", task, metrics)
        features[TREND] = 99
        task["description"]["unit"] = "changed"
        metrics["a"]["mae"] = 99
        detached = entry.as_dict()
        self.assertEqual(detached["features"][TREND], 1)
        self.assertEqual(detached["task"]["description"]["unit"], "count")
        self.assertEqual(detached["metrics"]["a"]["mae"], 1)
        detached["metrics"]["a"]["mae"] = 77
        self.assertEqual(entry.metrics["a"]["mae"], 1)
        memory = EpisodicMemory()
        memory.add(entry)
        entry.features[TREND] = 88
        memory.entries()[0].features[TREND] = 66
        record = memory.retrieve({TREND: 1})[0]
        self.assertEqual(record["features"][TREND], 1)
        self.assertEqual(set(record), {
            "id", "features", "losses", "selected_model", "task", "metrics", "distance", "retention",
        })
        self.assertNotIn("dataset", json.dumps(record))
        self.assertNotIn("family", record)
        self.assertNotIn("window", record)

    def test_state_round_trip_preserves_retention_and_retrieval(self):
        memory = EpisodicMemory(recent_capacity=1, long_capacity=1, top_k=2)
        memory.add(case("a", 0))
        memory.update_retention({TREND: 0}, ["a"])
        memory.add(case("b", 2))
        state = json.loads(json.dumps(memory.to_state(), allow_nan=False))
        restored = EpisodicMemory.from_state(state)
        self.assertEqual(restored.to_state(), state)
        self.assertEqual(memory.retrieve({TREND: 1}), restored.retrieve({TREND: 1}))

    def test_duplicate_and_incomplete_cases_are_rejected(self):
        memory = EpisodicMemory()
        memory.add(case("same", 0))
        with self.assertRaises(ValueError):
            memory.add(case("same", 2))
        with self.assertRaises(ValueError):
            Experience("x", {}, {}, "a", {"horizon": 3, "freq": "D"})
        with self.assertRaises(ValueError):
            Experience("x", {}, {"a": math.nan}, "a", {"horizon": 3, "freq": "D"})
        with self.assertRaises(ValueError):
            Experience("x", {}, {"a": 1}, "a", {"horizon": 0, "freq": "D"})


class FeatureTests(unittest.TestCase):
    def test_exactly_18_history_features_and_no_horizon_or_freq_encoding(self):
        history = np.sin(np.arange(96) * 2 * np.pi / 8) + np.arange(96) * 0.03
        one = extract_features(history, horizon=3, freq="D", seasonal_period=8)
        other = extract_features(history, horizon=24, freq="h", seasonal_period=8)
        self.assertEqual(len(FEATURE_NAMES), 18)
        self.assertEqual(set(one), set(FEATURE_NAMES))
        self.assertEqual(one, other)
        self.assertTrue(all(value is None or math.isfinite(value) for value in one.values()))
        self.assertIsNone(one["covariate_relationship.strongest_covariate_relation"])
        self.assertIsNotNone(one["dependence_screen.spectral_concentration"])

    def test_covariates_require_visible_history_and_are_capped_with_target(self):
        visible = np.sin(np.arange(48))
        covariates = np.column_stack((visible, -visible))
        output = extract_features(visible, horizon=3, covariates=covariates)
        self.assertAlmostEqual(output["covariate_relationship.strongest_covariate_relation"], 1)
        with self.assertRaisesRegex(ValueError, "visible history"):
            extract_features(visible, horizon=3, covariates=np.vstack((covariates, [[1, 2]])))
        suffix = np.sin(np.arange(MAX_HISTORY) / 3)
        with_prefix = np.r_[np.full(8, 1e9), suffix]
        all_covariates = np.column_stack((with_prefix, with_prefix * 2))
        actual = extract_features(with_prefix, horizon=3, covariates=all_covariates)
        expected = extract_features(suffix, horizon=3, covariates=all_covariates[-MAX_HISTORY:])
        self.assertEqual(actual, expected)

    def test_missing_observations_are_not_imputed_for_spectral_features(self):
        values = [0, None, None, 3, 4, 5, 6, 7]
        output = extract_features(values, horizon=3)
        self.assertEqual(output["quality_profile.missing_ratio"], 0.25)
        self.assertEqual(output["quality_profile.zero_ratio"], 1 / 6)
        self.assertEqual(output["missingness_structure.longest_missing_block"], 2)
        self.assertIsNone(output["dependence_screen.spectral_concentration"])
        self.assertIsNone(output["background.entropy"])
        self.assertIsNone(output["background.stability"])
        json.dumps(output, allow_nan=False)
        self.assertEqual(set(extract_features([], horizon=1).values()), {None})


if __name__ == "__main__":
    unittest.main()
