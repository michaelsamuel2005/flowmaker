# flowmaker

**Do short-horizon order-flow signals pay for themselves once a market maker has to queue for fills, live with latency and pay fees?**

flowmaker answers that question on real Binance USD-M perpetual data. It covers every best bid/ask change and every trade for BTCUSDT and ETHUSDT over 21 days in three market regimes. That is **800,454,868 quote updates and 191,566,689 trades**.

## Results (18 walk-forward test days per symbol)

| | BTCUSDT | ETHUSDT |
|---|---|---|
| Same-interval fit, 10 s mid change on OFI (median R²) | 0.57 | 0.49 |
| Next-second forecast, out-of-sample R², LightGBM | 3.4% | 4.4% |
| Next-second forecast, queue imbalance alone | 2.6% | 3.3% |
| 5-second forecast, LightGBM | 1.2% | 1.5% |
| Placebo (shuffled training labels), 5 s | 0.0% | 0.0% |
| Half-spread earned per $ traded, symmetric quoting | +0.03 bp | +0.03 bp |
| Lost to adverse selection within 1 s | −0.66 bp | −0.77 bp |
| Break-even maker fee, best strategy | −0.68 bp | −0.79 bp |
| Test days with positive P&L before fees, any strategy | 0 of 18 | 0 of 18 |

1. **Order flow explains price moves far better than it predicts them.** OFI explains about half of a 10-second mid move in the same interval, but only 3-4% of the next second out of sample. By 30 seconds the edge is near zero.
2. **Queue imbalance carries most of the edge.** In the final 1-second LightGBM models it accounts for 65% (BTC) and 52% (ETH) of split gain, and on its own it reaches about three quarters of LightGBM's 1-second R². The 14-feature ridge was unstable: on 8 March 2024 its BTC R² fell to −9%, while LightGBM's stayed positive.
3. **Passive quoting at the best price loses money before fees.** The 1-tick spread pays about 0.03 bp per dollar, and fills lose more than 20 times that within a second. No strategy was profitable on any test day. Breaking even would take a maker rebate of 0.7-0.85 bp, against Binance's regular fee of +2 bp ([Binance fee FAQ](https://www.binance.com/support/faq/360033544231)).
4. **The signal reduced the losses by trading less, not by trading better.** Signal-aware quoting cut BTC's dollar loss by 78% (−$22.7k versus −$104.9k over 18 days) because it filled 80% less. Its loss per dollar traded was no better (−0.74 versus −0.72 bp).
5. **The result holds under every assumption tested.** That covers latency of 5, 20 or 50 ms; cancellations assumed all behind us, spread evenly, or all ahead of us; three signal thresholds; and LightGBM or ridge signals at 1 s or 5 s. The break-even fee stays between −0.44 and −0.95 bp.

Figures are in `results/figures`, every number is in `results/*.csv` and `results/results.json`, and the method is written up in `report/flowmaker_research_note.pdf`.

## Data

All data comes from Binance's public data site (`data.binance.vision`), USD-M futures daily files. Every zip is checked against Binance's SHA-256 checksum, and `results/MANIFEST.csv` lists each file with its hash.

- `bookTicker`: every change in best bid or ask price or size. Binance stopped publishing these after 30 March 2024, which is why the sample ends in March 2024.
- `trades`: every trade with price, size and aggressor side.
- **Days:** calm, 2-8 October 2023; ETF week, 8-14 January 2024 (US spot bitcoin ETFs approved on 10 January); record highs, 4-10 March 2024.

Data quality: no malformed rows and no out-of-order timestamps. 2,288 quotes and 3,519 trades (0.0006%) carried two-decimal prices off BTCUSDT's 0.10 tick, all tiny orders of 0.001-0.002 BTC. They were rounded to the nearest tick.

## Method

- **Features** (1-second grid, row *i* uses only data up to the end of second *i*): queue imbalance, microprice offset, spread, order-flow imbalance (Cont, Kukanov & Stoikov 2014) and signed trade volume over 1/5/30 s scaled by trailing depth, past returns, 60-s realised volatility, and trade activity.
- **Walk-forward:** days 1-3 only train. Each later day is predicted by models fitted on all earlier days. Ridge alpha and LightGBM early stopping are tuned on the most recent training day only.
- **Scoring:** out-of-sample R² against a zero forecast, rank IC, hit rate, and 95% intervals from resampling whole days.
- **Simulator** (`cpp/include/flowmaker/sim.hpp`): event-driven and post-only. Orders join the back of the queue. Trades at our price use up the queue ahead first, and a trade through our price fills us in full. Cancellations are bounded three ways. Every message takes a fixed latency, and events in the same millisecond run trades first, then quotes, then our messages. Each order is 0.01 BTC or 0.1 ETH, with a 10-lot inventory limit.
- **Strategies:** symmetric best bid and ask; inventory skew, which quotes only the reducing side beyond 2 lots; signal-aware, which pulls the side the 5-s forecast says will be picked off when the forecast exceeds half a tick; and signal plus inventory.
- **P&L split:** half-spread at fill, adverse selection measured by the mid 1, 5 and 30 s later, and inventory P&L. Break-even fee = P&L before fees / dollar volume.

## Limits

- Binance publishes only the top of the book, so queue position is inferred, not observed. The three cancellation rules bound the effect.
- Our orders are assumed too small to change anyone else's behaviour.
- 21 days in three regimes is a sample, not a full market cycle.
- The simulator does not model exchange rebate programmes, funding payments or hedging costs.

## Reproduce

```bash
pip install pybind11 numpy pandas lightgbm matplotlib reportlab pytest
cmake -S cpp -B cpp/build && cmake --build cpp/build -j     # builds python/_flowmaker*.so and the C++ tests
./cpp/build/flowmaker_tests                                 # 12 C++ test cases
python -m pytest -q tests                                   # 5 Python tests
python data/fetch_binance.py DATA/raw                       # ~10 GB, checksummed
cd python
python convert_all.py DATA                                  # zips -> 18 GB of binary events + 1-s buckets
python run_models.py DATA ../results_run                    # walk-forward models and signals
python run_sim.py DATA ../results_run                       # 576 simulated days
python make_report.py ../results_run                        # tables and figures
```

The full run takes about 25 minutes on 2 CPU cores. The simulator processes about 50 million events per second.

## Layout

```
cpp/include/flowmaker/  data.hpp (CSV -> binary, mmap)  buckets.hpp (OFI buckets)  sim.hpp (simulator)
cpp/src/bindings.cpp    pybind11 module _flowmaker
cpp/tests/              doctest unit tests
python/flowmaker/       data.py  features.py  models.py
python/                 convert_all.py  run_models.py  run_sim.py  make_report.py  make_note.py
data/fetch_binance.py   checksummed downloader
results/                tables, figures, manifest
report/                 research note (PDF)
```
