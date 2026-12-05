"""Ιστορικό XBID (συνεχής ενδοημερήσια αγορά) από το ΕΧΕ.

Πηγή: www.enexgroup.gr/web/guest/xbid-results -> ημερήσια αρχεία YYYYMMDD_EL-XBID_Results_EN_vNN.xlsx
(ενότητα 5.16 του Κανονισμού). Κάθε γραμμή: πλευρά (Buy/Sell), τύπος συμμετέχοντα (ASSET_DESCR/
CLASSIFICATION), προϊόν παράδοσης (DELIVERY_DATETIME, 15'/60'), VWAP, MIN_PRICE, MAX_PRICE, όγκος
(TOTAL_TRADES, MWh). Μια εγχώρια συναλλαγή εμφανίζεται και στις δύο πλευρές, μια διασυνοριακή μόνο στη μία·
το VWAP υπολογίζεται από όλες τις γραμμές (ο όγκος xbid_mwh είναι άρα «ελληνικές πλευρές», όχι καθαρός όγκος).
Στην αλλαγή ώρας του Οκτωβρίου η διπλή ώρα 02:00–03:00 έρχεται ενωμένη· αντιστοιχίζεται στην πρώτη (CEST).

Έξοδος (data/xbid.csv), ανά 15λεπτο παράδοσης σε CET: xbid_vwap, xbid_min, xbid_max, xbid_mwh.
Οι ώρες του αρχείου είναι ώρα αγοράς (CET), όπως και τα αρχεία DAM/IDA (ελέγχεται στο check_tz).
"""
from __future__ import annotations

import io
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .enex import BASE, PORTLET, TZ, _get, _links

PAGE = "/web/guest/xbid-results"
RX = re.compile(r"(\d{8})_EL-XBID_Results_EN_v(\d+)")


def list_files(start: pd.Timestamp, sleep: float = 1.0, max_pages: int = 120) -> dict[pd.Timestamp, tuple[int, str]]:
    first = _get(PAGE).decode("utf-8", "replace")
    inst = re.search(rf'{PORTLET}([A-Za-z0-9]+)_cur=', first).group(1)
    out: dict[pd.Timestamp, tuple[int, str]] = {}
    html = first
    for cur in range(1, max_pages + 1):
        if cur > 1:
            time.sleep(sleep)
            q = f"?p_p_id={PORTLET}{inst}&p_p_lifecycle=0&_{PORTLET}{inst}_delta=10&_{PORTLET}{inst}_cur={cur}"
            html = _get(PAGE + q).decode("utf-8", "replace")
        got = [(u, RX.search(t)) for u, t in _links(html) if RX.search(t)]
        if not got:
            break
        for u, m in got:
            d, v = pd.Timestamp(m[1]), int(m[2])
            if d not in out or v > out[d][0]:
                out[d] = (v, u)
        if min(pd.Timestamp(m[1]) for _, m in got) < start:
            break
    return {d: x for d, x in out.items() if d >= start}


def parse(data: bytes) -> pd.DataFrame:
    x = pd.read_excel(io.BytesIO(data))
    x.columns = [str(c).strip() for c in x.columns]
    x = x.rename(columns={"VWAP (€/MWh)": "vwap", "MIN_PRICE": "pmin", "MAX_PRICE": "pmax",
                          "TOTAL_TRADES": "mwh", "DELIVERY_DATETIME": "t", "DELIVERY_DURATION": "dur",
                          "SIDE_DESCR": "side", "ASSET_DESCR": "asset", "CLASSIFICATION": "cls"})
    x["t"] = pd.to_datetime(x["t"])
    return x[["t", "dur", "side", "asset", "cls", "vwap", "pmin", "pmax", "mwh"]]


def aggregate(raw: pd.DataFrame) -> pd.DataFrame:
    """Ανά 15λεπτο: VWAP (σταθμισμένο), min, max, όγκος — από όλες τις γραμμές. Ωριαία προϊόντα
    απλώνονται στα 4 15λεπτα (με τον όγκο μοιρασμένο)."""
    b = raw.copy()  # και οι δύο πλευρές: οι διασυνοριακές συναλλαγές έχουν μόνο μία ελληνική πλευρά
    rows = []
    for _, r in b.iterrows():
        n = max(int(r["dur"]) // 15, 1)
        for k in range(n):
            rows.append((r["t"] + pd.Timedelta(minutes=15 * k), r["vwap"], r["pmin"], r["pmax"], r["mwh"] / n))
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows, columns=["t", "vwap", "pmin", "pmax", "mwh"])
    d["pv"] = d["vwap"] * d["mwh"]
    g = d.groupby("t").agg(pv=("pv", "sum"), xbid_mwh=("mwh", "sum"), xbid_min=("pmin", "min"),
                           xbid_max=("pmax", "max"))
    g["xbid_vwap"] = g["pv"] / g["xbid_mwh"].replace(0, np.nan)
    g = g.drop(columns="pv")
    g.index = g.index.tz_localize(TZ, ambiguous=True, nonexistent="shift_forward")
    g.index.name = "timestamp"
    return g[["xbid_vwap", "xbid_min", "xbid_max", "xbid_mwh"]]


def fetch(start="2024-11-01", out_csv="data/xbid.csv", raw_dir="data/raw/xbid", sleep: float = 1.0):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = list_files(pd.Timestamp(start), sleep=sleep)
    print(f"{len(files)} αρχεία XBID", flush=True)
    parts = []
    for d, (v, url) in sorted(files.items()):
        f = raw_dir / f"{d:%Y%m%d}_v{v:02d}.xlsx"
        if not f.exists():
            time.sleep(sleep)
            f.write_bytes(_get(url))
        try:
            parts.append(parse(f.read_bytes()))
        except Exception as e:  # noqa: BLE001
            print(f"  {f.name}: {e}", flush=True)
    raw = pd.concat(parts, ignore_index=True)
    raw.to_csv(raw_dir / "all_rows.csv", index=False)
    out = aggregate(raw.drop_duplicates())
    out.round(2).to_csv(out_csv)
    print(f"-> {out_csv}: {len(out)} 15λεπτα, {out.index.min()} .. {out.index.max()}", flush=True)
    return out


if __name__ == "__main__":
    fetch(*(sys.argv[1:2] or []))
