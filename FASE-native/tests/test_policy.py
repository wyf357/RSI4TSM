from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from fase.config import FASEConfig, PAPER_MODELS
from fase.policy import OnlineRanker, encode_history, pairwise_ranking_loss


def small(**kwargs):
    return replace(FASEConfig(), hidden_sizes=(12, 6), warmup=3, initial_epochs=2,
                   update_every=2, update_batches=3, batch_size=2, buffer_capacity=5, **kwargs)


def test_native_exact_8h_input_and_mask_without_resampling():
    encoded = encode_history([1, None, 3], horizon=2)
    assert encoded.shape == (32,)
    assert encoded[16:].tolist() == [0] * 13 + [1, 0, 1]
    np.testing.assert_array_equal(encoded[:13], 0)
    np.testing.assert_allclose(encoded[13:16], [-1, 0, 1])
    np.testing.assert_array_equal(encode_history([5, 5], 1)[:8], 0)
    np.testing.assert_array_equal(encode_history([None, None], 1), 0)
    np.testing.assert_array_equal(encode_history([-999] * 20 + list(range(16)), 2),
                                  encode_history(list(range(16)), 2))


def test_input_affine_invariance_and_large_values():
    x = [1, 2, None, 4, 6]
    y = [None if v is None else 10 * v + 13 for v in x]
    np.testing.assert_allclose(encode_history(x, 1), encode_history(y, 1), atol=1e-6)
    assert np.isfinite(encode_history([1e308, -1e308, None], 1)).all()


def test_paper_network_dimensions():
    ranker = OnlineRanker(4, PAPER_MODELS)
    layers = [m for m in ranker.network if isinstance(m, nn.Linear)]
    assert [(m.in_features, m.out_features) for m in layers] == [(64, 2048), (2048, 128), (128, 6)]
    assert ranker.rank(ranker.encode([1, 2, 3])) is None


def test_equation_three_and_gradients_match_direct_formula():
    scores = torch.tensor([[.1, -.3, .9], [.7, .2, -.1]], dtype=torch.float64, requires_grad=True)
    losses = torch.tensor([[1., 4., 2.], [0., 0., 0.]], dtype=torch.float64)
    terms = []
    for p in range(3):
        for q in range(p + 1, 3):
            delta = losses[0, p] - losses[0, q]
            terms.append(delta.abs() / losses[0].mean() *
                         torch.nn.functional.softplus(-delta.sign() * (scores[0, p] - scores[0, q])))
    expected = torch.stack(terms).mean() / 2
    measured = pairwise_ranking_loss(scores, losses)
    torch.testing.assert_close(measured, expected)
    direct_gradient = torch.autograd.grad(expected, scores, retain_graph=True)[0]
    torch.testing.assert_close(torch.autograd.grad(measured, scores)[0], direct_gradient)
    torch.testing.assert_close(pairwise_ranking_loss(scores, losses * 100), measured)
    assert pairwise_ranking_loss(torch.tensor([[-2., 0., 2.]]), torch.tensor([[1., 2., 3.]])) < \
        pairwise_ranking_loss(torch.tensor([[2., 0., -2.]]), torch.tensor([[1., 2., 3.]]))


def test_zero_errors_and_ties_have_zero_gradient():
    scores = torch.randn(2, 3, requires_grad=True)
    loss = pairwise_ranking_loss(scores, torch.tensor([[0., 0., 0.], [2., 2., 2.]]))
    assert loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(scores.grad) == 0


def test_full_feedback_training_schedule_and_fifo():
    ranker = OnlineRanker(1, ("a", "b"), small())
    x = ranker.encode([1, 2, 4])
    assert not ranker.observe(x, {"a": 1})
    assert ranker.observed_count == 0
    for _ in range(2):
        assert not ranker.observe(x, {"a": 1, "b": 4})
    assert ranker.observe(x, {"a": 1, "b": 4})
    assert (ranker.training_runs, ranker.optimizer_steps) == (1, 4)
    assert not ranker.observe(x, {"a": 1, "b": 4})
    assert ranker.observe(x, {"a": 1, "b": 4})
    assert (ranker.training_runs, ranker.optimizer_steps) == (2, 7)
    ranker.observe(x, {"a": 1, "b": 4})
    assert len(ranker.buffer) == 5 and ranker.observed_count == 6


def test_no_ranking_until_an_informative_optimization_step():
    ranker = OnlineRanker(1, ("a", "b"), small())
    x = ranker.encode([2, 3])
    for _ in range(3):
        ranker.observe(x, {"a": 0, "b": 0})
    assert ranker.training_runs == 1 and not ranker.trained
    assert ranker.rank(x) is None


def test_ranker_learns_lower_error_tool_reproducibly():
    c = replace(small(), warmup=3, initial_epochs=40, learning_rate=.02)
    left = OnlineRanker(1, ("bad", "good"), c)
    right = OnlineRanker(1, ("bad", "good"), c)
    for history in ([1, 2], [2, 3], [4, 5]):
        left.observe(left.encode(history), {"bad": 5, "good": 1})
        right.observe(right.encode(history), {"bad": 5, "good": 1})
    assert left.rank(left.encode([3, 4])) == ["good", "bad"]
    assert left.scores(left.encode([3, 4])) == right.scores(right.encode([3, 4]))


def test_invalid_configuration_and_encoding():
    with pytest.raises(ValueError):
        FASEConfig(buffer_capacity=99)
    with pytest.raises(ValueError):
        OnlineRanker(4, ("a", "a"))
    with pytest.raises(ValueError):
        encode_history([1, float("inf")], 1)
    r = OnlineRanker(1, ("a", "b"), small())
    with pytest.raises(ValueError):
        r.observe(np.zeros(17), {"a": 1, "b": 3})
