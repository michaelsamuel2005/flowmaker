"""Market-making simulations on every test day. Usage: python run_sim.py DATA_ROOT RESULTS_DIR

Needs RESULTS_DIR/signals from run_models.py. Writes RESULTS_DIR/runs.csv, one row per simulated day.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _flowmaker as core
from flowmaker.data import LOT, N_TRAIN_ONLY, SYMBOLS, TICK, Paths, all_days

P = Paths(sys.argv[1])
RES = Path(sys.argv[2])
days = all_days()[N_TRAIN_ONLY:]

STRAT = {"symmetric": core.SYMMETRIC, "inventory": core.INVENTORY,
         "signal": core.SIGNAL, "signal_inventory": core.SIGNAL_INVENTORY}
CANCEL = {"pessimistic": core.PESSIMISTIC, "proportional": core.PROPORTIONAL, "optimistic": core.OPTIMISTIC}


def cfg(sym, strategy, latency=20, cancel="proportional", theta=0.5):
    c = core.SimConfig()
    c.strategy = STRAT[strategy]
    c.latency_ms = latency
    c.lot = LOT[sym]
    c.max_inv_lots = 10
    c.inv_skew_lots = 2
    c.theta_ticks = theta
    c.cancel_model = CANCEL[cancel]
    c.start_ms, c.end_ms = 600_000, 86_340_000
    return c


def plan(sym):
    """(signal name, [(label dict, config)]) per simulate() call."""
    main = [dict(strategy=s, latency=20, cancel="proportional", theta=0.5) for s in STRAT]
    robust = ([dict(strategy=s, latency=l, cancel="proportional", theta=0.5)
               for s in ("symmetric", "signal_inventory") for l in (5, 50)]
              + [dict(strategy=s, latency=20, cancel=c, theta=0.5)
                 for s in ("symmetric", "signal_inventory") for c in ("pessimistic", "optimistic")]
              + [dict(strategy="signal_inventory", latency=20, cancel="proportional", theta=t) for t in (2.0, 5.0)])
    alt = [dict(strategy="signal_inventory", latency=20, cancel="proportional", theta=0.5)]
    calls = [("ridge_5s", main + robust), ("lightgbm_5s", alt), ("ridge_1s", alt)]
    return [(name, [(lab, cfg(sym, **lab)) for lab in labs]) for name, labs in calls]


def summarise(sym, r, window_ms):
    tick = TICK[sym]
    side, px, qty = r["side"].astype(float), r["px"].astype(float), r["qty"].astype(float)
    mid = r["mid"]
    notional = float(np.sum(px * qty) * tick)
    out = {
        "fills": int(len(side)), "buys": int(np.sum(side > 0)), "sells": int(np.sum(side < 0)),
        "volume": float(qty.sum()), "notional": notional,
        "spread": float(np.sum(side * (mid - px) * qty) * tick),
        "as_1s": float(np.sum(side * (r["mid_1s"] - mid) * qty) * tick),
        "as_5s": float(np.sum(side * (r["mid_5s"] - mid) * qty) * tick),
        "as_30s": float(np.sum(side * (r["mid_30s"] - mid) * qty) * tick),
        "gross": float((r["cash_ticks"] + r["inventory"] * r["final_mid"]) * tick),
        "final_inv_lots": float(r["inventory"] / LOT[sym]),
        "orders": int(r["n_orders"]), "cancels": int(r["n_cancels"]), "rejects": int(r["n_rejects"]),
        "quoted_bid": r["quoted_ms_bid"] / window_ms, "quoted_ask": r["quoted_ms_ask"] / window_ms,
        "events": int(r["events"]),
    }
    out["inventory_pnl"] = out["gross"] - out["spread"] - out["as_30s"]
    return out


rows = []
for sym in SYMBOLS:
    for d in days:
        sig_file = RES / "signals" / f"{sym}_{d.iso}.npz"
        with np.load(sig_file) as z:
            sigs = {k: z[k] for k in z.files}
        t0 = time.time()
        n_runs = 0
        for sig_name, items in plan(sym):
            res = core.simulate(str(P.qbin(sym, d)), str(P.tbin(sym, d)), [c for _, c in items],
                                sigs[f"{sig_name}_ticks"])
            for (lab, c), r in zip(items, res):
                s = summarise(sym, r, c.end_ms - c.start_ms)
                rows.append({"symbol": sym, "day": d.iso, "block": d.block, "signal": sig_name, **lab, **s})
                n_runs += 1
        last = [x for x in rows[-n_runs:] if x["signal"] == "ridge_5s" and x["latency"] == 20
                and x["cancel"] == "proportional" and x["theta"] == 0.5]
        brief = "  ".join(f"{x['strategy'][:6]}:{x['fills']}f {1e4 * x['gross'] / max(x['notional'], 1):+.2f}bp"
                          for x in last)
        print(f"{sym} {d.iso} {n_runs} runs {time.time() - t0:5.1f}s  {brief}", flush=True)

with open(RES / "runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print("done")
