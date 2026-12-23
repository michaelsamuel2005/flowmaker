"""pytest tests for the Python layer: no look-ahead in features, walk-forward hygiene, metrics."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from flowmaker.features import FEATURES, WARMUP, _trailing_sum, build  # noqa: E402
from flowmaker.models import Ridge, hit_rate, oos_r2  # noqa: E402


def fake_buckets(n=1200, seed=0):
    r = np.random.default_rng(seed)
    bid = 10000 + np.cumsum(r.choice([-1, 0, 1], n)).astype(np.int32)
    return {"bid": bid, "ask": bid + 1, "bq": r.uniform(1, 5, n).astype(np.float32),
            "aq": r.uniform(1, 5, n).astype(np.float32), "has_state": np.ones(n, np.uint8),
            "ofi": r.normal(0, 1, n), "buy_vol": r.uniform(0, 1, n), "sell_vol": r.uniform(0, 1, n),
            "n_trades": r.integers(0, 9, n).astype(np.int32), "n_quotes": r.integers(0, 9, n).astype(np.int32)}


def test_features_do_not_look_ahead():
    b = fake_buckets()
    base = build(b, "BTCUSDT")
    cut = 900
    b2 = {k: v.copy() for k, v in b.items()}
    for k in ("bid", "ask"):
        b2[k][cut + 1:] += 50          # change the future only
    b2["ofi"][cut + 1:] *= -3
    b2["buy_vol"][cut + 1:] += 10
    alt = build(b2, "BTCUSDT")
    np.testing.assert_array_equal(base["X"][: cut + 1], alt["X"][: cut + 1])
    assert not np.allclose(base["y"][5][cut - 5: cut + 1], alt["y"][5][cut - 5: cut + 1])  # targets do see it


def test_targets_are_forward_returns_in_bp():
    b = fake_buckets()
    x = build(b, "BTCUSDT")
    mid = 0.5 * (b["bid"] + b["ask"]).astype(float)
    i = 700
    assert np.isclose(x["y"][5][i], (mid[i + 5] - mid[i]) / mid[i] * 1e4)
    assert not x["valid"][: WARMUP].any()
    assert x["X"].shape[1] == len(FEATURES)


def test_trailing_sum_gap_does_not_poison_later_rows():
    v = np.ones(20)
    v[3] = np.nan
    s = _trailing_sum(v, 5)
    assert np.isnan(s[3:8]).all() and s[8] == 5.0


def test_ridge_uses_training_scale_only():
    r = np.random.default_rng(1)
    X = r.normal(5, 2, (5000, 3))
    y = X @ np.array([1.0, 0.0, -0.5]) + r.normal(0, 0.1, 5000)
    m = Ridge(1e-6).fit(X, y)
    A = np.column_stack([np.ones(len(X)), X])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    Xt = r.normal(50, 20, (100, 3))        # a very different test scale must not change the fit
    np.testing.assert_allclose(m.predict(Xt), coef[0] + Xt @ coef[1:], rtol=1e-6, atol=1e-6)


def test_metrics():
    y = np.array([1.0, -1.0, 0.0, 2.0])
    assert oos_r2(y, np.zeros(4)) == 0.0
    assert oos_r2(y, y) == 1.0
    assert hit_rate(y, np.array([1.0, -1.0, 5.0, -1.0])) == 2 / 3
