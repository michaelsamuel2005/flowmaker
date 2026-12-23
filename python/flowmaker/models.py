"""Walk-forward prediction of short-horizon mid moves: ridge baseline, LightGBM, and controls."""
from __future__ import annotations

import numpy as np

from flowmaker.features import FEATURES

LGB_PARAMS = dict(objective="regression", learning_rate=0.1, num_leaves=31, min_data_in_leaf=2000,
                  feature_fraction=0.9, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0,
                  num_threads=2, verbose=-1, seed=7, deterministic=True, force_row_wise=True)
LGB_ROUNDS = 300
LGB_EARLY_STOP = 30
LGB_SUBSAMPLE = 5       # LightGBM trains on every 5th second (neighbouring rows overlap heavily)
RIDGE_ALPHAS = (1e-2, 1.0, 1e2, 1e4)


class Ridge:
    """Ridge regression on standardised features; scaling uses training data only."""

    def __init__(self, alpha: float = 1.0, cols: tuple[int, ...] | None = None):
        self.alpha, self.cols = alpha, cols

    def fit(self, X, y):
        X = X if self.cols is None else X[:, self.cols]
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        Z = (X - self.mu) / self.sd
        self.b0 = y.mean()
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.beta = np.linalg.solve(A, Z.T @ (y - self.b0))
        return self

    def predict(self, X):
        X = X if self.cols is None else X[:, self.cols]
        return self.b0 + ((X - self.mu) / self.sd) @ self.beta


def oos_r2(y, yhat) -> float:
    """Out-of-sample R^2 against a zero forecast (no predictability)."""
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum(y ** 2)


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def hit_rate(y, yhat) -> float:
    m = y != 0
    return float(np.mean(np.sign(yhat[m]) == np.sign(y[m])))


def fit_ridge(train_days: list[dict], h: int, cols=None, shuffle_seed: int | None = None) -> Ridge:
    """Pick alpha on the most recent training day, then refit on all training days."""
    def stack(days):
        X = np.concatenate([d["X"][d["valid"]] for d in days])
        y = np.concatenate([d["y"][h][d["valid"]] for d in days])
        return X, y

    def labels(days):
        out = []
        for j, d in enumerate(days):
            y = d["y"][h][d["valid"]].copy()
            if shuffle_seed is not None:
                np.random.default_rng(shuffle_seed + j).shuffle(y)
            out.append(y)
        return np.concatenate(out)

    best = (np.inf, RIDGE_ALPHAS[0])
    if len(train_days) > 1:
        Xa, _ = stack(train_days[:-1])
        ya = labels(train_days[:-1])
        Xv, yv = stack(train_days[-1:])
        for a in RIDGE_ALPHAS:
            m = Ridge(a, cols).fit(Xa, ya)
            sse = np.sum((yv - m.predict(Xv)) ** 2)
            best = min(best, (sse, a))
    X, _ = stack(train_days)
    return Ridge(best[1], cols).fit(X, labels(train_days))


def fit_lgbm(train_days: list[dict], h: int):
    import lightgbm as lgb
    fit_days, val_day = train_days[:-1], train_days[-1]
    X = np.concatenate([d["X"][d["valid"]][::LGB_SUBSAMPLE] for d in fit_days])
    y = np.concatenate([d["y"][h][d["valid"]][::LGB_SUBSAMPLE] for d in fit_days])
    Xv = val_day["X"][val_day["valid"]][::LGB_SUBSAMPLE]
    yv = val_day["y"][h][val_day["valid"]][::LGB_SUBSAMPLE]
    dtr = lgb.Dataset(X, y, feature_name=list(FEATURES), free_raw_data=True)
    dva = lgb.Dataset(Xv, yv, reference=dtr)
    booster = lgb.train(LGB_PARAMS, dtr, num_boost_round=LGB_ROUNDS, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(LGB_EARLY_STOP, verbose=False)])
    return booster


def day_metrics(y, yhat) -> dict:
    return {"r2": oos_r2(y, yhat), "ic": spearman(yhat, y), "hit": hit_rate(y, yhat),
            "sse": float(np.sum((y - yhat) ** 2)), "sst": float(np.sum(y ** 2)), "n": int(len(y))}


def contemporaneous_r2(d: dict, agg: int = 10) -> float:
    """Cont-Kukanov-Stoikov style fit: mid change over a window on OFI over the same window."""
    v = d["valid"] & np.isfinite(d["dmid_now"]) & np.isfinite(d["ofi_now"])
    idx = np.where(v)[0]
    if len(idx) < 1000:
        return float("nan")
    k = len(idx) // agg * agg
    dm = d["dmid_now"][idx[:k]].reshape(-1, agg).sum(axis=1)
    of = d["ofi_now"][idx[:k]].reshape(-1, agg).sum(axis=1)
    A = np.column_stack([np.ones_like(of), of])
    coef, *_ = np.linalg.lstsq(A, dm, rcond=None)
    res = dm - A @ coef
    return float(1.0 - res.var() / dm.var())
