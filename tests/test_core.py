import numpy as np
import torch
from torch import nn

from adaptive_norm.data import class_imbalanced_order
from adaptive_norm.normalization import AdaptiveBatchNorm2d, NormSettings, label_diversity, pseudo_label_diversity
from adaptive_norm.tema import TEMA
from adaptive_norm.ttn import install_ttn


def test_stream_is_deterministic_permutation():
    labels = np.repeat(np.arange(10), 20)
    a = class_imbalanced_order(labels, chunk_size=16, dirichlet_alpha=0.1, seed=7)
    b = class_imbalanced_order(labels, chunk_size=16, dirichlet_alpha=0.1, seed=7)
    assert a == b
    assert sorted(a) == list(range(len(labels)))


def test_source_mode_matches_batchnorm_eval():
    bn = nn.BatchNorm2d(3)
    bn.running_mean.copy_(torch.tensor([0.2, -0.1, 0.5]))
    bn.running_var.copy_(torch.tensor([0.8, 1.2, 0.7]))
    bn.eval()
    adaptive = AdaptiveBatchNorm2d(bn)
    adaptive.configure(NormSettings(mode="source"))
    x = torch.randn(4, 3, 8, 8)
    torch.testing.assert_close(adaptive(x), bn(x))


def test_tbn_is_finite_for_batch_one():
    adaptive = AdaptiveBatchNorm2d(nn.BatchNorm2d(3))
    adaptive.configure(NormSettings(mode="tbn"))
    assert torch.isfinite(adaptive(torch.randn(1, 3, 4, 4))).all()


def test_pseudo_label_diversity_bounds():
    one_class = torch.tensor([[10.0, 0.0]]).repeat(8, 1)
    two_class = torch.tensor([[10.0, 0.0], [0.0, 10.0]]).repeat(4, 1)
    assert pseudo_label_diversity(one_class, 2) == 0.0
    assert 0.99 < pseudo_label_diversity(two_class, 2) <= 1.0


def test_rolling_label_diversity_distinguishes_history_at_batch_one():
    assert label_diversity(torch.tensor([0]), 3) == 0.0
    assert label_diversity(torch.tensor([0, 1, 2, 0, 1, 2]), 3) > 0.99


def test_shift_gate_closes_below_threshold_and_preserves_v2_above_it():
    bn = nn.BatchNorm2d(2).eval()
    x = torch.randn(1, 2, 8, 8) + 2.0
    v2 = AdaptiveBatchNorm2d(bn)
    v2.configure(NormSettings(mode="uncertainty", class_reliability=1.0))
    v2(x)
    expected_alpha = v2.last_alpha
    shift = v2.last_shift

    closed = AdaptiveBatchNorm2d(bn)
    closed.configure(NormSettings(mode="uncertainty_gated", class_reliability=1.0,
                                  shift_gate_threshold=shift + 1e-6))
    closed(x)
    assert closed.last_alpha == 0.0
    assert closed.last_gate_open == 0.0

    opened = AdaptiveBatchNorm2d(bn)
    opened.configure(NormSettings(mode="uncertainty_gated", class_reliability=1.0,
                                  shift_gate_threshold=max(0.0, shift - 1e-6)))
    opened(x)
    assert opened.last_gate_open == 1.0
    assert abs(opened.last_alpha - expected_alpha) < 1e-7


def test_tema_resets_on_new_stream_and_keeps_source_stats():
    def new_model():
        return TEMA(nn.Sequential(nn.BatchNorm2d(2), nn.BatchNorm2d(2)), batch_size=1).eval()

    model, fresh = new_model(), new_model()
    x = torch.arange(32, dtype=torch.float32).reshape(1, 2, 4, 4)
    with torch.inference_mode():
        first = model(x)
        model(x + 50)
        torch.testing.assert_close(first, fresh(x))
    assert model.layers[0].mean.abs().sum() > 0
    torch.testing.assert_close(model.layers[0].source.running_mean, torch.zeros(2))


def test_ttn_channel_weights_reproduce_source_and_target_endpoints():
    source = nn.BatchNorm2d(2).eval()
    model = nn.Sequential(source)
    prior = torch.tensor([0.0, 1.0])
    install_ttn(model, [prior])
    x = torch.randn(1, 2, 8, 8)
    got = model(x)
    torch.testing.assert_close(got[:, 0], source(x)[:, 0])
    var, mean = torch.var_mean(x[:, 1], correction=0)
    torch.testing.assert_close(got[:, 1], (x[:, 1] - mean) / (var + source.eps).sqrt())

