"""Convert every raw zip to binary and bucket it (1 s). Usage: python convert_all.py DATA_ROOT"""
import json, sys, time
sys.path.insert(0, ".")
from flowmaker.data import Paths, all_days, SYMBOLS, convert_day, bucket_day
P = Paths(sys.argv[1])
summary = []
for d in all_days():
    for s in SYMBOLS:
        t0 = time.time()
        m = convert_day(P, s, d)
        b = bucket_day(P, s, d)
        summary.append({"symbol": s, "day": d.iso, "block": d.block, "quote_rows": m["quotes"]["rows"],
                        "trade_rows": m["trades"]["rows"], "quote_off_tick": m["quotes"]["off_tick"],
                        "trade_off_tick": m["trades"]["off_tick"], "quote_time_clamped": m["quotes"]["time_clamped"],
                        "trade_time_clamped": m["trades"]["time_clamped"], "bad_rows": m["quotes"]["bad_rows"] + m["trades"]["bad_rows"]})
        print(f"{s} {d.iso} {m['quotes']['rows']:>11,} quotes {m['trades']['rows']:>10,} trades  {time.time()-t0:5.1f}s", flush=True)
json.dump(summary, open(P.root / "conversion_summary.json", "w"), indent=1)
print("done")
