import numpy as np
import pytest
from torch import nn

from atlas_hybrid.mlp import (
    MLPConfig,
    TrainConfig,
    build_mlp,
    n_parameters,
    predict_proba,
    train_mlp,
)


def _toy(n=200, seed=0, separable=True):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3)).astype(np.float32)
    y = (x[:, 0] > 0).astype(int) if separable else rng.integers(0, 2, n)
    return x, y


def _train(seed=1, separable=True, max_epochs=5, patience=2, cfg=None):
    x, y = _toy(separable=separable)
    xv, yv = _toy(seed=9, separable=separable)
    cfg = cfg or MLPConfig(hidden=(8,))
    res = train_mlp(x, y, xv, yv, cfg, TrainConfig(max_epochs, patience), seed)
    return res, xv, yv


def test_build_mlp_layer_structure():
    model = build_mlp(3, MLPConfig(hidden=(8, 4)))
    linears = [m for m in model if isinstance(m, nn.Linear)]
    assert len(linears) == 3
    assert linears[-1].out_features == 1
    assert not any(isinstance(m, nn.Dropout) for m in model)


def test_dropout_present_only_when_positive():
    model = build_mlp(3, MLPConfig(hidden=(8, 4), dropout=0.3))
    assert sum(isinstance(m, nn.Dropout) for m in model) == 2


def test_n_parameters_hand_count():
    assert n_parameters(build_mlp(3, MLPConfig(hidden=(4,)))) == 3 * 4 + 4 + 4 * 1 + 1


def test_same_seed_is_deterministic_and_other_seed_differs():
    a, xv, _ = _train(seed=1)
    b, _, _ = _train(seed=1)
    c, _, _ = _train(seed=2)
    assert np.array_equal(a.history.to_numpy(), b.history.to_numpy())
    assert np.array_equal(predict_proba(a.model, xv), predict_proba(b.model, xv))
    assert not np.array_equal(predict_proba(a.model, xv), predict_proba(c.model, xv))


def test_early_stopping_on_noise():
    res, _, _ = _train(separable=False, max_epochs=200, patience=2)
    h = res.history
    assert len(h) < 200
    assert res.best_epoch == int(np.argmin(h["val_loss"].to_numpy())) + 1
    assert len(h) - res.best_epoch <= 2


def test_predict_proba_range_and_shape():
    res, xv, _ = _train()
    p = predict_proba(res.model, xv)
    assert p.shape == (len(xv),)
    assert ((p >= 0) & (p <= 1)).all()


def test_separable_problem_is_learned():
    res, xv, yv = _train(max_epochs=60, patience=10, cfg=MLPConfig(hidden=(8,), lr=1e-2))
    acc = ((predict_proba(res.model, xv) >= 0.5).astype(int) == yv).mean()
    assert acc > 0.9


@pytest.mark.parametrize("act", ["relu", "tanh", "gelu"])
def test_activations_build(act):
    assert n_parameters(build_mlp(3, MLPConfig(hidden=(4,), activation=act))) == 21


def test_residual_mlp_shape_and_training():
    from atlas_hybrid.mlp import build_residual_mlp

    cfg = MLPConfig(hidden=(8, 8))
    model = build_residual_mlp(3, cfg)
    assert sum(isinstance(m, nn.LayerNorm) for m in model.modules()) == 3
    x, y = _toy()
    res = train_mlp(x, y, x, y, cfg, TrainConfig(3, 2), 0, build=build_residual_mlp)
    p = predict_proba(res.model, x)
    assert p.shape == (len(x),) and ((p >= 0) & (p <= 1)).all()


def test_residual_mlp_needs_one_width():
    from atlas_hybrid.mlp import build_residual_mlp

    with pytest.raises(ValueError, match="one width"):
        build_residual_mlp(3, MLPConfig(hidden=(8, 4)))


def test_pos_weight_raises_predicted_signal():
    x, y = _toy(n=400, separable=False)
    cfg, tc = MLPConfig(hidden=(8,)), TrainConfig(20, 20)
    plain = predict_proba(train_mlp(x, y, x, y, cfg, tc, 0).model, x).mean()
    heavy = predict_proba(train_mlp(x, y, x, y, cfg, tc, 0, pos_weight=4.0).model, x).mean()
    assert heavy > plain


def test_pos_weight_none_matches_default():
    x, y = _toy()
    tc = TrainConfig(3, 2)
    a = train_mlp(x, y, x, y, MLPConfig(hidden=(8,)), tc, 0)
    b = train_mlp(x, y, x, y, MLPConfig(hidden=(8,)), tc, 0, pos_weight=None)
    assert a.history.equals(b.history)
