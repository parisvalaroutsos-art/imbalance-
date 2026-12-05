"""Walk-forward backtest της πρόβλεψης 4 ωρών: μηνιαία επανεκπαίδευση με ό,τι ήταν γνωστό πριν τον μήνα.

Ως στον πραγματικό χρόνο (forecast_now): use_mfrr=True, εκπαίδευση από 2025-07-01. Για αξιοπιστία κρατούνται
μόνο τα τ των προγραμματισμένων εκτελέσεων (07:40, 10:40, 14:40, 18:40, 21:40 CET -> τελευταίο γνωστό
15λεπτο ENTSO-E 30' πριν, δηλ. τ = 07:45, 10:45, 14:45, 18:45, 21:45).

Χρήση: PYTHONPATH=. python scripts/backtest_nowcast.py <έξοδος.csv> [από] [έως]
"""
import sys
import warnings

import pandas as pd

from imbalance_forecast.nowcast import TZ, build_frame
from imbalance_forecast.realtime import RealtimeModel, build_panel

warnings.filterwarnings("ignore")
out_csv = sys.argv[1]
start = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2026-01-01", tz=TZ)
end = pd.Timestamp(sys.argv[3] if len(sys.argv) > 3 else "2026-12-01", tz=TZ)
RUNS = {(7, 45), (10, 45), (14, 45), (18, 45), (21, 45)}

m = build_frame()
train_all = build_panel(m, 30, every=2, since="2025-07-01")
res = []
for ms in pd.date_range(start, end, freq="MS"):
    me = ms + pd.offsets.MonthBegin(1)
    # imbalance δημοσιεύεται εβδομαδιαία: στην αρχή του μήνα γνωστό ~έως 7 ημέρες πριν
    tr = train_all[(train_all["t"] < (ms - pd.Timedelta(days=7)).tz_convert("UTC")) & train_all["spread"].notna()]
    te = build_panel(m, 30, every=1, since=ms, until=me)
    loc = te["tau"].dt.tz_convert(TZ)
    te = te[[(h, mi) in RUNS for h, mi in zip(loc.dt.hour, loc.dt.minute)]]
    if te.empty:
        continue
    model = RealtimeModel(use_mfrr=True).fit(tr)
    o = model.predict(te)
    for c in ("imbalance", "spread", "ida_m_dam_t", "isp_stab_t"):
        o[c] = te[c].values
    res.append(o)
    print(f"{ms:%Y-%m}: εκπαίδευση έως {model.trained_through:%d/%m}, {len(o)} γραμμές", flush=True)
pd.concat(res).to_csv(out_csv, index=False)
print("done", out_csv)
