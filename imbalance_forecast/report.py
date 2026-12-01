"""Αναφορά πρόβλεψης για αποστολή (π.χ. email): έλεγχος διαθεσιμότητας δεδομένων και ωριαίος πίνακας
σε ώρα αγοράς CET (όπως τα αρχεία ΑΔΜΗΕ/ΕΧΕ)."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd

from .config import Config

LOCAL_TZ = "Europe/Berlin"  # ώρα αγοράς CET/CEST, όπως στα αρχεία ΑΔΜΗΕ

# Τι πρέπει να έχει δημοσιευθεί για την ημέρα-στόχο D σε κάθε στάδιο (στήλη: ελάχιστα μη κενά 15λεπτα)
REQUIRED = {
    "pre_dam": {"dam": 92, "res_forecast": 92, "load_forecast": 92},
    "isp1": {"dam": 92, "ida1": 92, "stability": 92},
    "isp2": {"dam": 92, "ida2": 92, "stab_isp2": 92},
    "isp3": {"ida3": 40, "stab_isp3": 40},
}
STAGE_TITLE = {
    "pre_dam": "Πριν τη DAM / μετά τη DAM",
    "isp1": "Μετά τα αποτελέσματα ISP1 (D-1 βράδυ)",
    "isp2": "Μετά το ISP2 (D ~00:30)",
    "isp3": "Μετά το ISP3 (D ~12:30, ώρες 12-24 CET)",
}
COLS = [
    ("dam", "DAM", "{:.1f}"),
    ("imb_point", "Imbalance (εκτίμηση)", "{:.1f}"),
    ("imb_q10", "q10", "{:.0f}"),
    ("imb_q90", "q90", "{:.0f}"),
    ("p_imb_lt_dam", "Imbalance vs DAM (πιθανότητα)", "{}"),
    ("stab_prob", "Πιθ. ευστάθειας", "{:.0%}"),
    ("p_curt", "Πιθ. περικοπής", "{:.0%}"),
    ("p_spike_up", "Πιθ. spike >DAM+100", "{:.0%}"),
    ("p_spike_up2", "Πιθ. spike >DAM+250", "{:.0%}"),
    ("isp_activation", "Ενεργοποίηση ISP (MW)", "{:+.0f}"),
    ("isp_pup", "ISP Price Up", "{:.0f}"),
    ("isp_pdn", "ISP Price Down", "{:.0f}"),
]


def missing(df: pd.DataFrame, stage: str, target_date, tz: str) -> dict[str, int]:
    """Στήλες που δεν έχουν ακόμα δημοσιευθεί για την ημέρα-στόχο -> {στήλη: πλήθος τιμών}."""
    d = pd.Timestamp(target_date).normalize()
    loc = df.index.tz_convert(tz).tz_localize(None).normalize()
    day = df[loc == d]
    out = {}
    for c, need in REQUIRED[stage].items():
        n = int(day[c].notna().sum()) if c in day else 0
        if n < need:
            out[c] = n
    return out


def hourly_table(out: pd.DataFrame) -> pd.DataFrame:
    """Ωριαίοι μέσοι όροι σε ώρα αγοράς CET (στήλη «ώρα» = έναρξη ώρας)."""
    cols = [c for c, _, _ in COLS if c in out]
    loc = out.index.tz_convert(LOCAL_TZ)
    h = out[cols].groupby(loc.floor("h")).mean()
    h.index = [f"{t:%H}-{(t + pd.Timedelta(hours=1)):%H}" for t in h.index]
    return h


def _cell_style(col: str, v) -> str:
    if isinstance(v, str):
        return ""
    if pd.isna(v):
        return ""
    if col == "p_curt" and v >= 0.3 or col == "stab_prob" and v >= 0.9:
        return "background:#dbe9ff"
    if col == "isp_activation" and v >= 100:  # σημαντική ενεργοποίηση προς τα πάνω
        return "background:#ffe1d6"
    if col == "p_spike_up" and v >= 0.2 or col == "p_spike_up2" and v >= 0.1:
        return "background:#ffe1d6"
    if col == "imb_point" and v < 0:
        return "background:#dbe9ff;font-weight:bold"
    return ""


def to_html(out: pd.DataFrame, cfg: Config, target_date, run_label: str, notes: list[str]) -> str:
    h = hourly_table(out)
    names = {c: n for c, n, _ in COLS}
    fmts = {c: f for c, _, f in COLS}
    if {"isp_pup", "isp_pdn"} <= set(h.columns):  # μία στήλη «Up / Down (μέσο)»
        from .nowcast import isp_prices

        h["isp_prices"] = [isp_prices(u, d) for u, d in zip(h["isp_pup"], h["isp_pdn"])]
        h = h.drop(columns=["isp_pup", "isp_pdn"])
        names["isp_prices"], fmts["isp_prices"] = "ISP Price Up / Down (μέσο)", "{}"
    bg = {}  # (στήλη, ώρα) -> χρώμα φόντου για τις στήλες κειμένου
    if "p_imb_lt_dam" in h.columns:  # βελάκι κατεύθυνσης με την πιθανότητα αυτής της κατεύθυνσης
        from .nowcast import direction_label, suggestion

        p_up = 1 - h["p_imb_lt_dam"]
        spk = h["p_spike_up"] if "p_spike_up" in h.columns else pd.Series(np.nan, index=h.index)
        lab = {i: direction_label(p) if pd.notna(p) else ("", "") for i, p in p_up.items()}
        # όριο spike για «Μείωσε»: 15% στη βαθμονομημένη πιθανότητα (backtest 2026: ίδιο ή καλύτερο P&L από το
        # παλιό 5% στη μη βαθμονομημένη). Το short με αυτό το φίλτρο απέδωσε θετικά και στις προβλέψεις επόμενης μέρας.
        sug = {i: suggestion(p, None if pd.isna(spk[i]) else bool(spk[i] >= 0.15)) for i, p in p_up.items()}
        # Backtest 2026: με πιθανότητα ευστάθειας ≥ 90% το ↑ ≥ 60% βγήκε σωστό μόνο 32% (μετά τη DAM) και 52% (ISP1)
        # — 33% / 16% των 15λέπτων στο κατώτατο όριο. Μετά το ISP2 60%. Άρα πριν το ISP2 όχι long σε αυτές τις ώρες.
        if cfg.stage in ("pre_dam", "isp1") and "stab_prob" in h.columns:
            for i in h.index:
                if pd.notna(h.at[i, "stab_prob"]) and h.at[i, "stab_prob"] >= 0.9 and sug[i][0].startswith("▲"):
                    sug[i] = ("■ Ουδέτερα (ευστάθεια)", "#f2f2f2")
        h["p_imb_lt_dam"] = [lab[i][0] for i in h.index]
        h["suggest"] = [sug[i][0] for i in h.index]
        bg.update({("p_imb_lt_dam", i): lab[i][1] for i in h.index})
        bg.update({("suggest", i): sug[i][1] for i in h.index})
        names["suggest"], fmts["suggest"] = "Προτεινόμενη ενέργεια (προμηθευτής)", "{}"
    text_cols = ("p_imb_lt_dam", "suggest")
    th = "".join(f"<th style='padding:4px 8px;border-bottom:2px solid #555'>{html.escape(names[c])}</th>"
                 for c in h.columns)

    def td(c, idx, v):
        style = _cell_style(c, v)
        if not style and bg.get((c, idx)):
            style = f"background:{bg[(c, idx)]}" + (";font-weight:bold" if c == "suggest" else "")
        align = "left" if c in text_cols else "right"
        txt = v if isinstance(v, str) else ("" if pd.isna(v) else fmts[c].format(v))
        return f"<td style='padding:3px 8px;text-align:{align};{style}'>{txt}</td>"

    rows = [f"<tr><td style='padding:3px 8px'>{idx}</td>{''.join(td(c, idx, r[c]) for c in h.columns)}</tr>"
            for idx, r in h.iterrows()]
    d = pd.Timestamp(target_date)
    info = (f"Issue: {out.attrs.get('issue_date')} | imbalance γνωστό έως {out.attrs.get('imbalance_known_through')}"
            f" | IDA: {', '.join(cfg.ida_available) or 'καμία'}")
    notes_html = "".join(f"<li>{html.escape(n)}</li>" for n in notes)
    act_note = ("<br>Ενεργοποίηση ISP: σχεδιασμένη καθαρή ενεργοποίηση εξισορρόπησης του ΑΔΜΗΕ (Cleared Energy Up − Down,"
                " πιο πρόσφατο ISP). Θετική = το σύστημα χρειάζεται ενέργεια προς τα πάνω· με ευστάθεια ταυτόχρονα,"
                " ο κίνδυνος spike είναι ο υψηλότερος." if "isp_activation" in h.columns else "")
    return f"""<div style="font-family:Arial,sans-serif;font-size:13px">
<h3 style="margin:0 0 4px">Πρόβλεψη imbalance {d:%d/%m/%Y} — {html.escape(run_label)}</h3>
<p style="margin:0 0 8px;color:#555">{html.escape(STAGE_TITLE.get(cfg.stage, cfg.stage))}. {html.escape(info)}</p>
<table style="border-collapse:collapse;font-size:12px">
<tr><th style='padding:4px 8px;border-bottom:2px solid #555'>Ώρα CET</th>{th}</tr>
{''.join(rows)}
</table>
<p style="color:#555;margin:8px 0 2px">€/MWh, ωριαίοι μέσοι όροι των 15λέπτων. Μπλε: πιθανή ευστάθεια/περικοπή
(imbalance προς το κατώτατο όριο). Πορτοκαλί: αυξημένος κίνδυνος ανοδικού spike (DAM+100 από 20%, DAM+250 από 10%).
<br>«Imbalance vs DAM»: ↑ = πιθανότερα πάνω από τη DAM (σύστημα κοντό), ↓ = κάτω (σύστημα μακρύ), με την πιθανότητα
αυτής της κατεύθυνσης· «αβέβαιο» όταν είναι μεταξύ 40% και 60%. Οι πιθανότητες είναι βαθμονομημένες στις τελευταίες 56 ημέρες.
<br>«Προτεινόμενη ενέργεια (προμηθευτής)»: ▲ Συμπλήρωσε = αγορά λίγο παραπάνω από την πρόβλεψη φορτίου (↑ ≥ 60%)·
▼ Μείωσε = λίγο λιγότερο (↓ ≥ 60% και πιθανότητα spike &lt; 15%)· ■ Ουδέτερα = αγορά ακριβώς της πρόβλεψης φορτίου.
Στις προβλέψεις πριν το ISP2, όταν η πιθανότητα ευστάθειας είναι ≥ 90%, δεν προτείνεται long (backtest 2026: το ↑ βγήκε σωστό μόνο 32–52%, με συχνό imbalance στο κατώτατο όριο).
Οι πιθανότητες spike (imbalance &gt; DAM + 100 και &gt; DAM + 250) είναι βαθμονομημένες στις τελευταίες 56 ημέρες: στο backtest 2026 η πραγματική συχνότητα ήταν εντός ±3–4 μονάδων από την ένδειξη (π.χ. «15%» ≈ 15 στις 100, «30%» ≈ 30 στις 100).
Τα υψηλά ποσοστά ↓ είναι κατά κανόνα 5–15 μονάδες αισιόδοξα (π.χ. «↓ 85%» ≈ 70–75% στην πράξη)· τα ↑ ανταποκρίνονται καλύτερα.
Κανόνας από το backtest 2026 (IDA2 μετά το ISP1: +253 χιλ. € ανά 1 MWh/15')· μέγεθος διόρθωσης έως 5–10% του φορτίου.
{act_note}</p>
<ul style="color:#555;margin:2px 0">{notes_html}</ul>
</div>"""


def fill_dam_proxy(df: pd.DataFrame, target_date, tz: str) -> tuple[pd.DataFrame, list[str]]:
    """Αν λείπει η DAM της ημέρας-στόχου, βάλε τη DAM της προηγούμενης ημέρας (ίδια ώρα αγοράς)."""
    d = pd.Timestamp(target_date).normalize()
    loc = df.index.tz_convert(tz).tz_localize(None)
    day = loc.normalize() == d
    if df.loc[day, "dam"].notna().sum() >= 92:
        return df, []
    prev = df.loc[loc.normalize() == d - pd.Timedelta(days=1), "dam"]
    key = pd.Series(prev.values, index=loc[loc.normalize() == d - pd.Timedelta(days=1)] + pd.Timedelta(days=1))
    key = key[~key.index.duplicated()]
    df = df.copy()
    df.loc[day, "dam"] = key.reindex(loc[day]).values
    return df, [f"Η DAM της {d:%d/%m} δεν είχε δημοσιευθεί: χρησιμοποιήθηκε ως εκτίμηση η DAM της "
                f"{d - pd.Timedelta(days=1):%d/%m} (ίδια ώρα). Τα ποσά σε €/MWh είναι ενδεικτικά."]
