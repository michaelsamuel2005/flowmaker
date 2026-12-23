"""Builds report/flowmaker_research_note.pdf from results/. Usage: python make_note.py REPO_ROOT"""
import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, KeepTogether

ROOT = Path(sys.argv[1])
R = ROOT / "results"
sig = pd.read_csv(R / "signal_summary.csv")
mm_ = pd.read_csv(R / "mm_summary.csv")
con = pd.read_csv(R / "contemporaneous.csv")
conv = json.load(open(R / "conversion_summary.json"))
main = mm_[(mm_.signal == "ridge_5s") & (mm_.latency == 20) & (mm_.cancel == "proportional") & (mm_.theta == 0.5)]

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, leading=13.2, spaceAfter=5)
h1 = ParagraphStyle("h1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=15, leading=19, alignment=TA_LEFT, spaceAfter=4)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11, leading=14, spaceBefore=8, spaceAfter=4)
cap = ParagraphStyle("c", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#555555"))
small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=11)


def P(t, s=body):
    return Paragraph(t, s)


def fig(name, caption, w=170):
    from PIL import Image as PILImage
    pw, ph = PILImage.open(R / "figures" / name).size
    img = Image(str(R / "figures" / name), width=w * mm, height=w * mm * ph / pw)
    return KeepTogether([img, P(caption, cap), Spacer(1, 4)])


def g(sym, model, h):
    return sig[(sig.symbol == sym) & (sig.model == model) & (sig.h == h)].iloc[0]


nq = sum(x["quote_rows"] for x in conv)
nt = sum(x["trade_rows"] for x in conv)
c10 = con.groupby("symbol").r2_10s.median()
story = [
    P("flowmaker: do order-flow signals pay for a passive market maker?", h1),
    P("Michael Samuel &middot; research note &middot; real Binance USD-M perpetual data, BTCUSDT and ETHUSDT", cap),
    Spacer(1, 6),
    P(f"<b>Summary.</b> On {nq:,} best bid/ask updates and {nt:,} trades over 21 days, order flow explains "
      f"about half of a 10-second price move in the same interval (median R<super>2</super> {c10['BTCUSDT']:.2f} BTC, "
      f"{c10['ETHUSDT']:.2f} ETH) but only {100 * g('BTCUSDT', 'lightgbm', 1).r2:.1f}% and "
      f"{100 * g('ETHUSDT', 'lightgbm', 1).r2:.1f}% of the next second out of sample. A queue-aware simulator "
      "shows why that edge does not become revenue at the best price: the one-tick spread pays about 0.03 bp per "
      "dollar, while fills lose over 20 times that to adverse selection within a second. No quoting rule tested "
      "made money before fees on any of 18 test days; breaking even would need a maker rebate of 0.7-0.85 bp."),
    P("1. Data", h2),
    P("Binance's public data site publishes daily USD-M futures files: <i>bookTicker</i> (every change in best bid "
      "or ask price or size) and <i>trades</i> (every trade with aggressor side). Each zip was verified against "
      "Binance's SHA-256 checksum. The sample has three seven-day blocks: a calm week (2-8 Oct 2023), the US spot "
      "bitcoin ETF approval week (8-14 Jan 2024) and the run to record highs (4-10 Mar 2024). Binance stopped "
      "publishing bookTicker files after 30 March 2024. A C++ converter turns the 10 GB of zipped CSV into "
      "fixed-width binary events; it found no malformed rows or out-of-order timestamps, and 0.0006% of prices "
      "off BTCUSDT's 0.10 tick, which were rounded."),
    P("2. Signals", h2),
    P("Features are built on a 1-second grid from data up to the end of each second: queue imbalance "
      "(bid size minus ask size over their sum), microprice offset, spread, order-flow imbalance (OFI; Cont, "
      "Kukanov and Stoikov 2014) and signed trade volume over 1, 5 and 30 s scaled by trailing depth, past "
      "returns, realised volatility and activity. Days 1-3 only train; every later day is forecast by models "
      "fitted on all earlier days (ridge with alpha chosen on the latest training day; LightGBM with early "
      "stopping on it). R<super>2</super> is measured against a zero forecast and pooled over days, with 95% intervals from "
      "resampling whole days. A placebo trained on shuffled labels scores zero, as it should."),
    fig("fig1_oos_r2.png", "Figure 1. Out-of-sample R<super>2</super> by horizon, pooled over 18 test days per symbol."),
    P(f"Queue imbalance alone reaches {100 * g('BTCUSDT', 'qi_only', 1).r2:.1f}% (BTC) and "
      f"{100 * g('ETHUSDT', 'qi_only', 1).r2:.1f}% (ETH) at one second, about three quarters of LightGBM. The "
      "14-feature ridge is the least stable model: one regime shift (8 March 2024) sent its BTC R<super>2</super> to -9%, while "
      "LightGBM stayed positive (Figure 2). The edge decays fast: at 30 s every model is within 0.3 points of zero."),
    fig("fig2_daily_r2.png", "Figure 2. Daily 5-second out-of-sample R<super>2</super>. Each day is forecast by a model trained only on earlier days."),
    P("3. Simulator", h2),
    P("The simulator (C++, about 50 million events per second) replays every quote and trade. Our orders are "
      "post-only and small (0.01 BTC, 0.1 ETH). They join the back of the queue, and trades at our price use up "
      "the queue ahead before reaching us. A trade through our price fills us in full. Size that leaves without "
      "trading is a cancellation, and its position in the queue is unknown, so three rules bound it: all behind "
      "us, spread evenly (the base case), or all ahead of us. Every message takes 20 ms in the base case. In the same "
      "millisecond, trades are processed before quotes, and both before our messages. Strategies: symmetric quoting at the "
      "best bid and ask; inventory skew (beyond 2 lots, quote only the side that reduces inventory); "
      "signal-aware (pull the side the 5-s forecast says will be picked off when the forecast exceeds half a "
      "tick); and both. P&L splits into the half-spread at fill, adverse selection (the mid 1, 5 and 30 s "
      "later) and inventory."),
    fig("fig3_markouts.png", "Figure 3. Average markout per dollar traded after each passive fill."),
]
rows = [["Strategy", "Symbol", "Fills/day", "Half-spread", "Adverse sel. 5 s", "Break-even fee", "95% interval"]]
names = {"symmetric": "Symmetric", "inventory": "Inventory skew", "signal": "Signal-aware", "signal_inventory": "Signal + inventory"}
for st in names:
    for sym in ("BTCUSDT", "ETHUSDT"):
        r = main[(main.symbol == sym) & (main.strategy == st)].iloc[0]
        rows.append([names[st], sym, f"{r.fills_per_day:,.0f}", f"{r.spread_bp:+.3f} bp", f"{r.as5_bp:+.2f} bp",
                     f"{r.gross_bp:+.2f} bp", f"{r.gross_bp_lo:+.2f} to {r.gross_bp_hi:+.2f}"])
t = Table(rows, hAlign="LEFT", colWidths=[33 * mm, 21 * mm, 20 * mm, 22 * mm, 27 * mm, 24 * mm, 26 * mm])
t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", 8), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
                       ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#888888")),
                       ("ALIGN", (2, 0), (-1, -1), "RIGHT"), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                       ("TOPPADDING", (0, 0), (-1, -1), 2.5)]))
bs = main[(main.symbol == "BTCUSDT") & (main.strategy == "symmetric")].iloc[0]
bsi = main[(main.symbol == "BTCUSDT") & (main.strategy == "signal_inventory")].iloc[0]
story += [
    P("4. Results", h2),
    t, P("Table 1. Base case: latency 20 ms, proportional cancellation rule, 18 test days. Break-even fee = P&L before fees / dollar volume.", cap),
    P(f"Every strategy lost money before fees on every test day. Signal-aware quoting cut BTC's dollar loss by "
      f"{100 * (1 - bsi.gross / bs.gross):.0f}% (${-bsi.gross:,.0f} against ${-bs.gross:,.0f} over 18 days) "
      f"because it filled {100 * (1 - bsi.fills / bs.fills):.0f}% less, not because each fill was better: the loss "
      "per dollar traded is unchanged. The forecasts are right about direction, but a fill happens exactly when "
      "the price is moving through our quote, which is likely where a short-horizon forecast helps least."),
    fig("fig4_breakeven_fee.png", "Figure 4. Break-even maker fee per strategy; Binance's regular maker fee is +2 bp."),
    fig("fig5_robustness.png", "Figure 5. Sensitivity to latency and to where cancellations sat in the queue."),
    P("The conclusion survives every variation tested: 5 or 50 ms latency, all three cancellation rules, signal "
      "thresholds of 0.5, 2 and 5 ticks, and LightGBM or 1-second signals. The break-even fee stays between "
      "-0.44 and -0.95 bp. Faster messaging helps a little; the optimistic queue rule helps most, which shows "
      "that queue priority is the scarce resource at a one-tick spread."),
    P("5. Limits", h2),
    P("Binance publishes only the top of the book, so queue position is inferred and bounded, not observed. "
      "Our orders are assumed not to change other traders' behaviour. Three weeks in three regimes is a sample, "
      "not a cycle. Rebate programmes, funding payments and hedging costs are not modelled. A natural next step "
      "is order-level (L3) data, where queue position is known exactly."),
    P("References", h2),
    P("Avellaneda and Stoikov (2008), <i>Quantitative Finance</i>. Cont, Kukanov and Stoikov (2014), "
      "<i>Journal of Financial Econometrics</i>. Gould and Bonart (2016), <i>Market Microstructure and "
      "Liquidity</i>. Stoikov (2018), <i>Quantitative Finance</i>. Data: Binance public data, data.binance.vision.", small),
]
out = ROOT / "report" / "flowmaker_research_note.pdf"
out.parent.mkdir(exist_ok=True)
SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                  bottomMargin=16 * mm, title="flowmaker research note", author="Michael Samuel").build(story)
print(out)
