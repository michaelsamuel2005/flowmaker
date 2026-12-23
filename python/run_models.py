"""Walk-forward signal research. Usage: python run_models.py DATA_ROOT OUT_DIR

For each symbol and each test day d (days 4..21), every model is fitted only on days before d.
Writes metrics.csv, contemporaneous.csv, signals/<SYM>_<day>.npz and model_detail.json.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from flowmaker.data import N_TRAIN_ONLY, SYMBOLS, Paths, all_days, bucket_day
from flowmaker.features import FEATURES, HORIZONS, WARMUP, build
from flowmaker.models import contemporaneous_r2, day_metrics, fit_lgbm, fit_ridge

P = Paths(sys.argv[1])
OUT = Path(sys.argv[2])
(OUT / "signals").mkdir(parents=True, exist_ok=True)
days = all_days()

rows, contemp, detail = [], [], {}
for sym in SYMBOLS:
    t0 = time.time()
    data = [build(bucket_day(P, sym, d), sym) for d in days]
    for d, x in zip(days, data):
        contemp.append({"symbol": sym, "day": d.iso, "block": d.block,
                        "r2_10s": contemporaneous_r2(x, 10), "r2_1s": contemporaneous_r2(x, 1)})
    print(f"{sym}: features built in {time.time() - t0:.0f}s", flush=True)
    for k in range(N_TRAIN_ONLY, len(days)):
        d, test, train = days[k], data[k], data[:k]
        m = test["valid"]
        has_x = np.isfinite(test["X"]).all(axis=1) & (np.arange(len(test["mid"])) >= WARMUP)
        sig = {}
        for h in HORIZONS:
            y = test["y"][h][m]
            models = {
                "ridge": fit_ridge(train, h),
                "qi_only": fit_ridge(train, h, cols=(FEATURES.index("qi"),)),
                "placebo": fit_ridge(train, h, shuffle_seed=1000 * k + h),
            }
            for name, mod in models.items():
                rows.append({"symbol": sym, "day": d.iso, "block": d.block, "model": name, "h": h,
                             **day_metrics(y, mod.predict(test["X"][m]))})
            t1 = time.time()
            booster = fit_lgbm(train, h)
            rows.append({"symbol": sym, "day": d.iso, "block": d.block, "model": "lightgbm", "h": h,
                         **day_metrics(y, booster.predict(test["X"][m]))})
            if h in (1, 5):
                for name, mod in (("ridge", models["ridge"]), ("lightgbm", booster)):
                    pred = np.full(len(test["mid"]), np.nan)
                    pred[has_x] = mod.predict(test["X"][has_x])
                    sig[f"{name}_{h}s_ticks"] = pred / 1e4 * test["mid"]   # bp -> ticks of the mid
            if k == len(days) - 1:
                detail[f"{sym}_h{h}"] = {
                    "ridge_alpha": models["ridge"].alpha,
                    "ridge_beta_std": dict(zip(FEATURES, map(float, models["ridge"].beta))),
                    "lgbm_rounds": int(booster.best_iteration or booster.current_iteration()),
                    "lgbm_gain": dict(zip(FEATURES, map(float, booster.feature_importance("gain")))),
                }
            print(f"  {sym} {d.iso} h={h:>2}s  ridge r2={rows[-4]['r2']:+.4f}  lgbm r2={rows[-1]['r2']:+.4f}"
                  f"  ({time.time() - t1:.0f}s lgbm)", flush=True)
        np.savez_compressed(OUT / "signals" / f"{sym}_{d.iso}.npz", **sig)

with open(OUT / "metrics.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
with open(OUT / "contemporaneous.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(contemp[0]))
    w.writeheader(); w.writerows(contemp)
(OUT / "model_detail.json").write_text(json.dumps(detail, indent=1))
print("done")
