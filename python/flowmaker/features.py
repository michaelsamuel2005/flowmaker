"""Features and targets on a 1-second grid. Row i uses only data up to the end of second i."""
from __future__ import annotations

import numpy as np

from flowmaker.data import TICK

HORIZONS = (1, 5, 30)          # seconds ahead
WARMUP = 300                   # seconds of history needed by the depth and volatility windows

FEATURES = (
    "qi",          # queue imbalance at the best: (bid size - ask size) / (bid size + ask size)
    "micro_bp",    # microprice minus mid, basis points
    "spread_bp",   # quoted spread, basis points
    "ofi_1", "ofi_5", "ofi_30",   # order-flow imbalance over the last 1/5/30 s, in units of average depth
    "tfi_1", "tfi_5", "tfi_30",   # signed trade volume over the last 1/5/30 s, in units of average depth
    "ret_1", "ret_5", "ret_30",   # past mid return, basis points
    "vol_60",      # realised volatility of 1-s returns over the last 60 s, basis points
    "act_5",       # log(1 + trades in the last 5 s)
)


def _trailing_sum(x: np.ndarray, w: int) -> np.ndarray:
    """Sum over the last w rows; NaN where any of them is missing (a gap never poisons later rows)."""
    bad = ~np.isfinite(x)
    c = np.concatenate([[0.0], np.cumsum(np.where(bad, 0.0, x), dtype=np.float64)])
    nb = np.concatenate([[0], np.cumsum(bad)])
    out = np.full(len(x), np.nan)
    out[w - 1:] = c[w:] - c[:-w]
    out[w - 1:][(nb[w:] - nb[:-w]) > 0] = np.nan
    return out


def _trailing_mean(x: np.ndarray, w: int) -> np.ndarray:
    return _trailing_sum(x, w) / w


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    out[k:] = x[:-k]
    return out


def _lead(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    out[:-k] = x[k:]
    return out


def build(b: dict, symbol: str) -> dict:
    """Bucket arrays from the C++ core -> features X (n x k), targets y_h (bp), mid (ticks), valid mask."""
    bid = b["bid"].astype(np.float64)
    ask = b["ask"].astype(np.float64)
    bq = b["bq"].astype(np.float64)
    aq = b["aq"].astype(np.float64)
    ok_book = (b["has_state"] == 1) & (bid > 0) & (ask > bid)
    mid = np.where(ok_book, 0.5 * (bid + ask), np.nan)
    depth = _trailing_mean(np.where(ok_book, 0.5 * (bq + aq), np.nan), WARMUP)

    with np.errstate(invalid="ignore", divide="ignore"):
        qi = (bq - aq) / (bq + aq)
        micro = (bid * aq + ask * bq) / (bq + aq)
        f = {
            "qi": qi,
            "micro_bp": (micro - mid) / mid * 1e4,
            "spread_bp": (ask - bid) / mid * 1e4,
        }
        ofi = b["ofi"].astype(np.float64)
        tf = (b["buy_vol"] - b["sell_vol"]).astype(np.float64)
        for w in (1, 5, 30):
            f[f"ofi_{w}"] = _trailing_sum(ofi, w) / depth
            f[f"tfi_{w}"] = _trailing_sum(tf, w) / depth
            f[f"ret_{w}"] = (mid - _lag(mid, w)) / _lag(mid, w) * 1e4
        r1 = (mid - _lag(mid, 1)) / _lag(mid, 1) * 1e4
        f["vol_60"] = np.sqrt(_trailing_sum(np.nan_to_num(r1) ** 2, 60))
        f["act_5"] = np.log1p(_trailing_sum(b["n_trades"].astype(np.float64), 5))
        y = {h: (_lead(mid, h) - mid) / mid * 1e4 for h in HORIZONS}
        dmid_now = r1                      # same-second return, for the contemporaneous fit

    X = np.column_stack([f[k] for k in FEATURES])
    idx = np.arange(len(mid))
    valid = (idx >= WARMUP) & np.isfinite(X).all(axis=1) & np.isfinite(mid)
    for h in HORIZONS:
        valid &= np.isfinite(y[h])
    return {"X": X, "y": y, "mid": mid, "valid": valid, "dmid_now": dmid_now,
            "ofi_now": f["ofi_1"], "tick": TICK[symbol]}
