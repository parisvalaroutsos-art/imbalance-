"""Βελτιστοποίηση αγορών προμηθευτή σε DAM / IDA1 / IDA2 / IDA3 / XBID (backtest).

Ο προμηθευτής χρειάζεται το φορτίο του L (εδώ: = πρόβλεψη, χωρίς σφάλμα φορτίου). Βάση: 100% στη DAM.
Σε κάθε σημείο απόφασης ορίζει στόχο θέσης x ∈ [−5%, +5%] του φορτίου (long = αγορά πάνω από το φορτίο)
και συναλλάσσεται τη διαφορά δ στην αγορά του σημείου. Η επιπλέον/ελλείπουσα ενέργεια εκκαθαρίζεται στο
imbalance. Κόστος − κόστος βάσης = −Σ δ·(imb − p), δηλαδή κάθε συναλλαγή κερδίζει δ·(imb − p) − κόστος.

Σημεία (ώρες CET):
  P0 πριν τη DAM (≤12:00 D−1): μόνο ιστορικό → στατικός κανόνας ανά ώρα (κυλιόμενος, walk-forward)· αγορά: DAM
  P1 μετά τη DAM (13:00–15:00 D−1): μοντέλο «μετά τη DAM» (pre_dam) → IDA1
  P2 μετά την IDA1 και το ISP1 (18:45–22:00 D−1): μοντέλο ISP1 → IDA2 (ή XBID)
  P3 μετά την IDA2 και το ISP2 (00:47–10:00 D): μοντέλο ISP2 → IDA3 για 12–24, XBID για 00–12 (ή XBID παντού)

Χρήση: PYTHONPATH=. python scripts/ida_xbid_opt.py <κατάλογος με bt_pre_dam.csv, bt_isp1.csv, bt_isp2.csv> [έξοδος]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from imbalance_forecast.report import sized_suggestion

BT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else BT
CAP = 0.05          # μέγιστη απόκλιση από το φορτίο
FEE = 0.10          # €/MWh ανά συναλλαγή (χρηματιστήριο + εκκαθάριση, εκτίμηση)
LOAD_MW = 100       # για μετατροπή σε € ανά έτος (χαρτοφυλάκιο 100 MW μέσο φορτίο)
TZ = "Europe/Berlin"


def size(p_up, spike, stab, stage):
    s, _ = sized_suggestion(p_up, spike, stab, stage)
    if not s or "Ουδέτερα" in s:
        return 0.0
    v = float(s.split()[-1].rstrip("%")) / 100 if s.split()[-1].endswith("%") else 0.0
    return v if "Συμπλήρωσε" in s else -v


def stage_target(r: pd.DataFrame, stage: str, rule: str = "sized") -> pd.Series:
    p_up = 1 - r["p_imb_lt_dam"]
    spike = r.get("p_spike_up", pd.Series(0.0, index=r.index))
    stab = r.get("stab_prob", pd.Series(0.0, index=r.index))
    if rule == "sized":
        f = [size(a, b, c, stage) for a, b, c in zip(p_up, spike, stab)]
        return pd.Series(f, index=r.index) * CAP
    if rule == "long_only":
        f = [max(size(a, b, c, stage), 0) for a, b, c in zip(p_up, spike, stab)]
        return pd.Series(f, index=r.index) * CAP
    raise ValueError(rule)


def load_bt(stage):
    r = pd.read_csv(f"{BT}/bt_{stage}.csv", index_col=0)
    r.index = pd.to_datetime(r.index, utc=True)
    return r


def static_p0(px: pd.DataFrame, window=60, lag=10, thr=0.60) -> pd.Series:
    """Στόχος P0 πριν τη DAM: ανά ώρα, συχνότητα imb>DAM στις προηγούμενες `window` μέρες με γνωστό imbalance
    (καθυστέρηση `lag` ημερών λόγω εβδομαδιαίας δημοσίευσης). ≥thr → +50%, ≤1−thr → −50%."""
    d = px[["dam", "imbalance"]].copy()
    loc = d.index.tz_convert(TZ)
    d["h"], d["day"] = loc.hour, loc.normalize()
    up = (d.imbalance > d.dam).astype(float).where(d.imbalance.notna())
    g = up.groupby([d.day, d.h]).mean().unstack()           # μέρα × ώρα
    freq = g.rolling(window, min_periods=30).mean().shift(lag)
    tgt = pd.DataFrame(np.where(freq >= thr, 0.5, np.where(freq <= 1 - thr, -0.5, 0.0)),
                       index=freq.index, columns=freq.columns).stack()
    t = pd.Series([tgt.get((a, b), 0.0) for a, b in zip(d.day, d.h)], index=d.index)
    return t * CAP


def run(px, targets: list[tuple[str, pd.Series, str]], xbid_exec="vwap"):
    """targets: [(όνομα, στόχος x ανά 15', στήλη τιμής)], με τη σειρά των σημείων. Επιστρέφει P&L ανά 15'
    (€ ανά MWh φορτίου του 15λέπτου) και όγκο συναλλαγών."""
    x_prev = pd.Series(0.0, index=px.index)
    pl = pd.Series(0.0, index=px.index)
    vol = pd.Series(0.0, index=px.index)
    parts = {}
    for name, tgt, col in targets:
        tgt = tgt.reindex(px.index)
        price = px[col]
        ok = tgt.notna() & price.notna()
        new = x_prev.where(~ok, tgt)
        delta = new - x_prev
        if xbid_exec == "adverse" and col in ("xbid", "ida3_or_xbid"):
            # αγορά στο μέσο VWAP–max, πώληση στο μέσο VWAP–min (μόνο όπου εκτελείται στο XBID)
            adv = pd.Series(np.where(delta > 0, (px.xbid + px.xbid_max) / 2, (px.xbid + px.xbid_min) / 2), index=px.index)
            use = px["is_xbid"] if col == "ida3_or_xbid" else pd.Series(True, index=px.index)
            price = price.where(~use, adv)
        p = (delta * (px.imbalance - price)).fillna(0) - delta.abs() * FEE
        parts[name] = p
        pl += p
        vol += delta.abs()
        x_prev = new
    return pl, vol, parts


def summary(pl: pd.Series, vol: pd.Series) -> dict:
    loc = pl.index.tz_convert(TZ)
    day = pl.groupby(loc.normalize()).sum()
    mon = pl.groupby(loc.strftime("%Y-%m")).sum()
    cum = day.cumsum()
    q = 1 / 4  # 1 MW για 15' = 0,25 MWh
    k = LOAD_MW * q                    # € για χαρτοφυλάκιο LOAD_MW
    n_days = day.size
    return {
        "€/MWh φορτίου": pl.mean(),
        "€/έτος (100 MW)": pl.sum() * k * 365 / n_days,
        "χειρ. μέρα €": day.min() * k,
        "χειρ. μήνας €": mon.min() * k,
        "κερδ. μήνες": f"{(mon > 0).sum()}/{len(mon)}",
        "max DD €": (cum - cum.cummax()).min() * k,
        "χειρ. 15' €": pl.min() * k,
        "όγκος % φορτίου": vol.mean() * 100,
    }


def main():
    px = pd.read_csv("data/prices.csv", index_col=0)
    px.index = pd.to_datetime(px.index, utc=True)
    im = pd.read_csv("data/admie.csv", index_col=0, usecols=["timestamp", "imbalance"])
    im.index = pd.to_datetime(im.index, utc=True)
    xb = pd.read_csv("data/xbid.csv", index_col=0)
    xb.index = pd.to_datetime(xb.index, utc=True)
    px = px.join(im).join(xb.rename(columns={"xbid_vwap": "xbid"}))
    p0 = static_p0(px)
    st = {s: load_bt(s) for s in ("pre_dam", "isp1", "isp2")}
    common = st["pre_dam"].index.intersection(st["isp1"].index).intersection(st["isp2"].index)
    px = px.loc[px.index.intersection(common)]
    px = px[px.imbalance.notna() & px.dam.notna()]
    print(f"Περίοδος {px.index.min().tz_convert(TZ):%d/%m/%Y}–{px.index.max().tz_convert(TZ):%d/%m/%Y}, "
          f"{len(px)} 15λεπτα· XBID διαθέσιμο {px.xbid.notna().mean():.0%}")
    t1 = stage_target(st["pre_dam"], "pre_dam")
    t2 = stage_target(st["isp1"], "isp1")
    t3 = stage_target(st["isp2"], "isp2")
    h = px.index.tz_convert(TZ).hour
    px["ida3_or_xbid"] = np.where(h >= 12, px.ida3, px.xbid)
    px["is_xbid"] = (h < 12) | px.ida3.isna()
    px["ida3_or_xbid"] = px["ida3_or_xbid"].fillna(px.xbid)

    S = {
        "0. Μόνο DAM 100%": [],
        "A. P0 μόνο (στατικός κανόνας, DAM)": [("P0", p0, "dam")],
        "B. P1 μόνο (μετά DAM → IDA1)": [("P1", t1, "ida1")],
        "C. P2 μόνο (μετά IDA1/ISP1 → IDA2)": [("P2", t2, "ida2")],
        "C'. P2 μόνο → XBID": [("P2", t2, "xbid")],
        "D. P3 μόνο (μετά IDA2/ISP2 → IDA3/XBID)": [("P3", t3, "ida3_or_xbid")],
        "D'. P3 μόνο → XBID παντού": [("P3", t3, "xbid")],
        "E. P1→P2→P3 (αναθεώρηση σε κάθε σημείο)": [("P1", t1, "ida1"), ("P2", t2, "ida2"), ("P3", t3, "ida3_or_xbid")],
        "F. P0→P1→P2→P3": [("P0", p0, "dam"), ("P1", t1, "ida1"), ("P2", t2, "ida2"), ("P3", t3, "ida3_or_xbid")],
        "G. P2→P3": [("P2", t2, "ida2"), ("P3", t3, "ida3_or_xbid")],
    }
    rows, parts_all = [], {}
    for name, tg in S.items():
        if not tg:
            rows.append({"σενάριο": name, **summary(pd.Series(0.0, index=px.index), pd.Series(0.0, index=px.index))})
            continue
        for ex in (("vwap", "adverse") if any(c == "xbid" or c == "ida3_or_xbid" for _, _, c in tg) else ("vwap",)):
            pl, vol, parts = run(px, tg, ex)
            lab = name + (" [XBID δυσμενής εκτέλεση]" if ex == "adverse" else "")
            rows.append({"σενάριο": lab, **summary(pl, vol)})
            parts_all[lab] = {k: v.mean() for k, v in parts.items()}
    t = pd.DataFrame(rows).set_index("σενάριο")
    pd.set_option("display.width", 250)
    print(t.round(2).to_string())
    print("\nΣυνεισφορά ανά σημείο (€/MWh φορτίου):")
    print(pd.DataFrame(parts_all).T.round(3).to_string())
    t.to_csv(f"{OUT}/opt_summary.csv")


if __name__ == "__main__":
    main()
