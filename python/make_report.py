"""Tables, figures and results.json from metrics.csv, contemporaneous.csv and runs.csv.
Usage: python make_report.py RESULTS_DIR"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path(sys.argv[1])
FIG = RES / "figures"
FIG.mkdir(exist_ok=True)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # validated categorical slots 1-4
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
rng = np.random.default_rng(11)
B = 2000
out = {}

# ---------------------------------------------------------------- signal research
met = pd.read_csv(RES / "metrics.csv")
days = sorted(met.day.unique())


def pooled_r2(g):
    return 1 - g.sse.sum() / g.sst.sum()


def boot_ratio(num, den):
    """95% interval of sum(num)/sum(den) when whole days are resampled with replacement."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = rng.integers(0, len(num), (B, len(num)))
    return np.percentile(num[idx].sum(1) / den[idx].sum(1), [2.5, 97.5])


sig_rows = []
for (sym, model, h), g in met.groupby(["symbol", "model", "h"]):
    q = np.asarray(boot_ratio(g.sse, g.sst)); lo, hi = 1 - q[1], 1 - q[0]
    sig_rows.append({"symbol": sym, "model": model, "h": h, "r2": pooled_r2(g), "r2_lo": lo, "r2_hi": hi,
                     "ic": g.ic.mean(), "hit": g.hit.mean(), "days_r2_pos": int((g.r2 > 0).sum()), "days": len(g)})
sig = pd.DataFrame(sig_rows)
sig.to_csv(RES / "signal_summary.csv", index=False)
out["signal"] = sig.round(5).to_dict("records")

con = pd.read_csv(RES / "contemporaneous.csv")
out["contemporaneous_r2_10s_median"] = con.groupby("symbol").r2_10s.median().round(3).to_dict()
out["contemporaneous_r2_1s_median"] = con.groupby("symbol").r2_1s.median().round(3).to_dict()

# Figure 1: out-of-sample R^2 by horizon
models = [("ridge", "Ridge, all features"), ("lightgbm", "LightGBM"), ("qi_only", "Queue imbalance only"),
          ("placebo", "Placebo (shuffled labels)")]
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), sharey=True)
for ax, sym in zip(axes, ["BTCUSDT", "ETHUSDT"]):
    x = np.arange(3)
    w = 0.2
    for j, (m, lab) in enumerate(models):
        s = sig[(sig.symbol == sym) & (sig.model == m)].sort_values("h")
        ax.bar(x + (j - 1.5) * w, 100 * s.r2, w * 0.9, color=SERIES[j], label=lab, zorder=2)
        ax.errorbar(x + (j - 1.5) * w, 100 * s.r2, yerr=[100 * (s.r2 - s.r2_lo), 100 * (s.r2_hi - s.r2)],
                    fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, ["1 s", "5 s", "30 s"])
    ax.set_title(sym, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("Forecast horizon")
axes[0].set_ylabel("Out-of-sample R\u00b2 (%)")
axes[0].legend(loc="upper right", fontsize=7.5)
fig.suptitle("Order flow predicts the next few seconds, and the edge fades by 30 s", x=0.01, y=1.07, ha="left",
             fontsize=11, color=INK)
fig.text(0.01, -0.04, "18 walk-forward test days per symbol; bars pool all test days; whiskers are 95% intervals "
         "from resampling days.", fontsize=7.5, color=INK2)
fig.savefig(FIG / "fig1_oos_r2.png")
plt.close(fig)

# Figure 2: daily R^2, 5 s horizon, by regime
fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9), sharey=True)
blocks = {"calm": "Calm\nOct 2023", "etf": "ETF week\nJan 2024", "record": "Record highs\nMar 2024"}
for ax, sym in zip(axes, ["BTCUSDT", "ETHUSDT"]):
    for j, m in enumerate(["ridge", "lightgbm"]):
        g = met[(met.symbol == sym) & (met.model == m) & (met.h == 5)].sort_values("day")
        ax.plot(range(len(g)), 100 * g.r2, marker="o", ms=4, lw=1.6, color=SERIES[j],
                label={"ridge": "Ridge", "lightgbm": "LightGBM"}[m])
    g = met[(met.symbol == sym) & (met.model == "ridge") & (met.h == 5)].sort_values("day").reset_index(drop=True)
    edges = [i for i in range(1, len(g)) if g.block[i] != g.block[i - 1]]
    for e in edges:
        ax.axvline(e - 0.5, color=INK2, lw=0.7, ls=(0, (3, 3)))
    starts = [0] + edges
    ends = edges + [len(g)]
    for s0, e0 in zip(starts, ends):
        ax.text((s0 + e0 - 1) / 2, 1.02, blocks[g.block[s0]], transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(g)), [d[5:] for d in g.day], rotation=90, fontsize=6.5)
    ax.set_title(sym, loc="left", fontsize=10, color=INK, pad=24)
axes[0].set_ylabel("5-s out-of-sample R\u00b2 (%)")
axes[0].legend(loc="lower left", fontsize=7.5)
fig.savefig(FIG / "fig2_daily_r2.png")
plt.close(fig)

# ---------------------------------------------------------------- market making
runs = pd.read_csv(RES / "runs.csv")
key = ["symbol", "signal", "strategy", "latency", "cancel", "theta"]
SUMS = ["fills", "notional", "spread", "as_1s", "as_5s", "as_30s", "gross", "inventory_pnl", "orders",
        "cancels", "rejects"]


def bp(x, n):
    return 1e4 * x / n


agg_rows = []
for k, g in runs.groupby(key):
    s = g[SUMS].sum()
    daily_bp = bp(g.gross, g.notional)

    lo, hi = 1e4 * boot_ratio(g.gross, g.notional)
    agg_rows.append({**dict(zip(key, k)), **s.to_dict(), "days": len(g),
                     "spread_bp": bp(s.spread, s.notional), "as1_bp": bp(s.as_1s, s.notional),
                     "as5_bp": bp(s.as_5s, s.notional), "as30_bp": bp(s.as_30s, s.notional),
                     "inv_bp": bp(s.inventory_pnl, s.notional), "gross_bp": bp(s.gross, s.notional),
                     "gross_bp_lo": lo, "gross_bp_hi": hi, "days_gross_pos": int((g.gross > 0).sum()),
                     "net_at_2bp_usd": s.gross - 2e-4 * s.notional,
                     "fills_per_day": s.fills / len(g), "notional_per_day": s.notional / len(g),
                     "quoted_bid": g.quoted_bid.mean(), "quoted_ask": g.quoted_ask.mean(),
                     "msgs_per_fill": (s.orders + s.cancels) / max(s.fills, 1)})
agg = pd.DataFrame(agg_rows)
agg.to_csv(RES / "mm_summary.csv", index=False)
main = agg[(agg.signal == "ridge_5s") & (agg.latency == 20) & (agg.cancel == "proportional") & (agg.theta == 0.5)]
out["mm_main"] = main.round(4).to_dict("records")
out["mm_all"] = agg.round(4).to_dict("records")

order = ["symmetric", "inventory", "signal", "signal_inventory"]
names = {"symmetric": "Symmetric", "inventory": "Inventory skew", "signal": "Signal-aware",
         "signal_inventory": "Signal + inventory"}

# Figure 3: markout curves
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), sharey=False)
for ax, sym in zip(axes, ["BTCUSDT", "ETHUSDT"]):
    for j, st in enumerate(order):
        r = main[(main.symbol == sym) & (main.strategy == st)].iloc[0]
        ys = [r.spread_bp, r.spread_bp + r.as1_bp, r.spread_bp + r.as5_bp, r.spread_bp + r.as30_bp]
        ax.plot([0, 1, 2, 3], ys, marker="o", ms=4.5, lw=2, color=SERIES[j], label=names[st])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks([0, 1, 2, 3], ["At fill", "1 s", "5 s", "30 s"])
    ax.set_title(sym, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("Time after the fill")
axes[0].set_ylabel("Markout per $ traded (bp)")
axes[1].legend(loc="lower left", fontsize=7.5)
fig.suptitle("Passive fills lose value within a second: adverse selection dwarfs the half-spread",
             x=0.01, y=1.07, ha="left", fontsize=11, color=INK)
fig.text(0.01, -0.04, "Markout = fill price versus the later mid, signed so positive is a gain; before fees. "
         "Latency 20 ms, proportional cancellation rule, 18 test days.", fontsize=7.5, color=INK2)
fig.savefig(FIG / "fig3_markouts.png")
plt.close(fig)

# Figure 4: break-even maker fee
fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9), sharey=True)
for ax, sym in zip(axes, ["BTCUSDT", "ETHUSDT"]):
    sub = main[main.symbol == sym].set_index("strategy").loc[order]
    y = np.arange(len(order))[::-1]
    ax.barh(y, sub.gross_bp, 0.55, color=SERIES[0], zorder=2)
    ax.errorbar(sub.gross_bp, y, xerr=[sub.gross_bp - sub.gross_bp_lo, sub.gross_bp_hi - sub.gross_bp],
                fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, [names[s] for s in order])
    for yy, v, l0 in zip(y, sub.gross_bp, sub.gross_bp_lo):
        ax.text(min(v, l0) - 0.03, yy, f"{v:+.2f}", va="center", ha="right", fontsize=7.5, color=INK)
    ax.set_title(sym, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("Break-even maker fee (bp)")
    lo = min(sub.gross_bp_lo.min(), 0)
    ax.set_xlim(lo * 1.45, max(0.3, sub.gross_bp_hi.max() * 1.3))
fig.suptitle("Even before fees every strategy loses; break-even needs a 0.7-0.9 bp rebate",
             x=0.01, y=1.07, ha="left", fontsize=11, color=INK)
fig.text(0.01, -0.06, "Break-even fee = P&L before fees / dollar volume; negative means a rebate is needed. Whiskers: 95% intervals from "
         "resampling test days.", fontsize=7.5, color=INK2)
fig.savefig(FIG / "fig4_breakeven_fee.png")
plt.close(fig)

# Figure 5: robustness, symmetric vs signal + inventory
rob = agg[agg.signal == "ridge_5s"]
cases = [("latency", 5, "Latency 5 ms"), ("latency", 20, "Latency 20 ms (base)"), ("latency", 50, "Latency 50 ms"),
         ("cancel", "pessimistic", "Cancels behind us"), ("cancel", "optimistic", "Cancels ahead of us")]
fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9), sharey=True)
for ax, sym in zip(axes, ["BTCUSDT", "ETHUSDT"]):
    for j, st in enumerate(["symmetric", "signal_inventory"]):
        vals = []
        for field, v, _ in cases:
            q = rob[(rob.symbol == sym) & (rob.strategy == st) & (rob.theta == 0.5)]
            if field == "latency":
                q = q[(q.latency == v) & (q.cancel == "proportional")]
            else:
                q = q[(q.latency == 20) & (q.cancel == v)]
            vals.append(q.gross_bp.iloc[0])
        yy = np.arange(len(cases))[::-1] + (0.17 if j == 0 else -0.17)
        ax.barh(yy, vals, 0.32, color=SERIES[j], label=names[st], zorder=2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(np.arange(len(cases))[::-1], [c[2] for c in cases])
    ax.set_title(sym, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("Break-even maker fee (bp)")
axes[0].legend(loc="upper left", bbox_to_anchor=(-0.45, -0.2), ncol=2, fontsize=7.5)
fig.suptitle("Every variant still needs a rebate: 0.4 to 0.9 bp under the queue bounds", x=0.01, y=1.07, ha="left",
             fontsize=11, color=INK)
fig.savefig(FIG / "fig5_robustness.png")
plt.close(fig)

(RES / "results.json").write_text(json.dumps(out, indent=1, default=float))
print(sig[sig.h == 5].round(4).to_string(index=False))
print(main[["symbol", "strategy", "fills_per_day", "spread_bp", "as1_bp", "as5_bp", "as30_bp", "inv_bp",
            "gross_bp", "gross_bp_lo", "gross_bp_hi", "quoted_bid", "msgs_per_fill"]].round(3).to_string(index=False))
