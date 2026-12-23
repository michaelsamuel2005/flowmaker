"""Days, symbols and paths, plus conversion of the raw Binance zips into the C++ binary format."""
from __future__ import annotations

import json
import subprocess
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import _flowmaker as core

SYMBOLS = ("BTCUSDT", "ETHUSDT")
TICK = {"BTCUSDT": 0.1, "ETHUSDT": 0.01}          # USD-M perpetual tick sizes
LOT = {"BTCUSDT": 0.01, "ETHUSDT": 0.1}           # our order size, base units
BLOCKS = {"calm": date(2023, 10, 2), "etf": date(2024, 1, 8), "record": date(2024, 3, 4)}
BLOCK_LABEL = {"calm": "Calm (Oct 2023)", "etf": "ETF week (Jan 2024)", "record": "Record highs (Mar 2024)"}
DAYS_PER_BLOCK = 7
N_TRAIN_ONLY = 3                                  # first three days are only ever used for training

QUOTE_DTYPE = np.dtype([("t", "<i4"), ("bid", "<i4"), ("ask", "<i4"), ("bq", "<f4"), ("aq", "<f4")])
TRADE_DTYPE = np.dtype([("t", "<i4"), ("px", "<i4"), ("qty", "<f4"), ("side", "<i4")])


@dataclass(frozen=True)
class Day:
    block: str
    day: date

    @property
    def iso(self) -> str:
        return self.day.isoformat()

    @property
    def start_ms(self) -> int:
        return int(datetime(self.day.year, self.day.month, self.day.day, tzinfo=timezone.utc).timestamp() * 1000)


def all_days() -> list[Day]:
    out = []
    for name, start in BLOCKS.items():
        out += [Day(name, start + timedelta(days=i)) for i in range(DAYS_PER_BLOCK)]
    return out


class Paths:
    def __init__(self, data_root: Path):
        self.root = Path(data_root)
        self.raw = self.root / "raw"
        self.bin = self.root / "bin"
        self.buckets = self.root / "buckets"

    def zip(self, kind: str, sym: str, d: Day) -> Path:
        return self.raw / kind / sym / f"{sym}-{kind}-{d.iso}.zip"

    def qbin(self, sym: str, d: Day) -> Path:
        return self.bin / sym / f"{d.iso}_quotes.bin"

    def tbin(self, sym: str, d: Day) -> Path:
        return self.bin / sym / f"{d.iso}_trades.bin"

    def bucket(self, sym: str, d: Day) -> Path:
        return self.buckets / sym / f"{d.iso}.npz"


def _convert_from_zip(zip_path: Path, dst: Path, fn, tick_e8: int, day_ms: int) -> dict:
    proc = subprocess.Popen(["unzip", "-p", str(zip_path)], stdout=subprocess.PIPE)
    try:
        stats = fn(f"/dev/fd/{proc.stdout.fileno()}", str(dst), tick_e8, day_ms)
    finally:
        proc.stdout.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"unzip failed on {zip_path}")
    return stats


def convert_day(paths: Paths, sym: str, d: Day, force: bool = False) -> dict:
    """bookTicker and trades zips -> binary files, converted side by side."""
    q, t = paths.qbin(sym, d), paths.tbin(sym, d)
    meta_path = q.with_suffix(".json")
    if meta_path.exists() and q.exists() and t.exists() and not force:
        return json.loads(meta_path.read_text())
    q.parent.mkdir(parents=True, exist_ok=True)
    tick_e8 = int(round(TICK[sym] * 1e8))
    res: dict = {}

    def run(kind, dst, fn):
        res[kind] = _convert_from_zip(paths.zip(kind, sym, d), dst, fn, tick_e8, d.start_ms)

    th = [threading.Thread(target=run, args=("bookTicker", q, core.convert_quotes)),
          threading.Thread(target=run, args=("trades", t, core.convert_trades))]
    for x in th:
        x.start()
    for x in th:
        x.join()
    if set(res) != {"bookTicker", "trades"}:
        raise RuntimeError(f"conversion failed for {sym} {d.iso}")
    meta = {"symbol": sym, "day": d.iso, "quotes": res["bookTicker"], "trades": res["trades"]}
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta


def load_quotes(paths: Paths, sym: str, d: Day) -> np.memmap:
    return np.memmap(paths.qbin(sym, d), dtype=QUOTE_DTYPE, mode="r")


def load_trades(paths: Paths, sym: str, d: Day) -> np.memmap:
    return np.memmap(paths.tbin(sym, d), dtype=TRADE_DTYPE, mode="r")


def bucket_day(paths: Paths, sym: str, d: Day, bucket_ms: int = 1000, force: bool = False) -> dict:
    out = paths.bucket(sym, d)
    if out.exists() and not force:
        with np.load(out) as z:
            return {k: z[k] for k in z.files}
    b = core.bucketize(str(paths.qbin(sym, d)), str(paths.tbin(sym, d)), bucket_ms)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in b.items() if isinstance(v, np.ndarray)}
    arrays["n_quote_rows"] = np.array(b["n_quote_rows"])
    arrays["n_trade_rows"] = np.array(b["n_trade_rows"])
    np.savez_compressed(out, **arrays)
    return arrays
