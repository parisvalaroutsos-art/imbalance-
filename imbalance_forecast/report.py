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
    ("isp_curtail", "Περικοπή ευστάθειας ISP (MW)", "{:+.0f}"),
    ("isp_net", "Θέση συστήματος (ενεργ. + περικοπή, MW)", "{:+.0f}"),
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
    if col == "isp_net" and v >= 100:  # σύστημα κοντό ακόμα και μετρώντας την περικοπή για ευστάθεια
        return "background:#ffe1d6"
    if col == "isp_net" and v <= -300:  # μεγάλο πλεόνασμα
        return "background:#dbe9ff"
    if col == "p_spike_up" and v >= 0.2 or col == "p_spike_up2" and v >= 0.1:
        return "background:#ffe1d6"
    if col == "imb_point" and v < 0:
        return "background:#dbe9ff;font-weight:bold"
    return ""



def sized_suggestion(p_up, spike, stab, stage: str = "isp2") -> tuple[str, str]:
    """Προτεινόμενη ενέργεια με μέγεθος θέσης (ζήτηση χρήστη: όχι «όλα ή τίποτα», λαμβάνει υπόψη το spike).

    Ποσοστό = μέρος της συνηθισμένης διόρθωσης (5–10% του φορτίου). Backtest ISP2 2026 έναντι του παλιού κανόνα
    (πλήρης θέση σε κάθε ↑≥60% / ↓≥60%): Sharpe ημέρας 0,46 έναντι 0,42, χειρότερη μέρα −1,0 έναντι −2,7 χιλ. €,
    απόδοση ανά MWh 30,6 έναντι 26,4 €.
    - long: ↑ ≥ 80% → 100%· ↑ 60–80% → 50%· με ευστάθεια ≥ 90% → 0, εκτός αν spike(DAM+100) ≥ 30% στα ISP2/ISP3 → 25%
      (backtest: ISP2 63% σωστό, μέσο +88 €/MWh· μετά τη DAM μόνο 34%, μέσο +10 → εκεί ουδέτερα)
    - short: ↓ ≥ 80% και spike < 10% → 100%· ↓ ≥ 60% και spike < 15% → 50%· με spike ≥ 10% το short μισό
    """
    if pd.isna(p_up):
        return "", ""
    spike = 0.0 if pd.isna(spike) else float(spike)
    stab = 0.0 if pd.isna(stab) else float(stab)
    if p_up >= 0.6:
        if stab >= 0.9:
            if spike >= 0.3 and stage in ("isp2", "isp3"):
                return "▲ Συμπλήρωσε 25% (ευστάθεια, κίνδυνος spike)", "#fff0e8"
            return "■ Ουδέτερα (ευστάθεια)", "#f2f2f2"
        return ("▲ Συμπλήρωσε 100%", "#ffe1d6") if p_up >= 0.8 else ("▲ Συμπλήρωσε 50%", "#fff0e8")
    if p_up <= 0.4:
        size = 1.0 if (p_up <= 0.2 and spike < 0.10) else (0.5 if spike < 0.15 else 0.0)
        if size and spike >= 0.10:
            size /= 2
        if not size:
            return "■ Ουδέτερα (κίνδυνος spike)", "#f2f2f2"
        return f"▼ Μείωσε {size:.0%}", "#dbe9ff" if size == 1 else "#eef5ff"
    return "■ Ουδέτερα", ""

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
        from .nowcast import direction_label

        p_up = 1 - h["p_imb_lt_dam"]
        spk = h["p_spike_up"] if "p_spike_up" in h.columns else pd.Series(np.nan, index=h.index)
        lab = {i: direction_label(p) if pd.notna(p) else ("", "") for i, p in p_up.items()}
        stab = h["stab_prob"] if "stab_prob" in h.columns else pd.Series(np.nan, index=h.index)
        sug = {i: sized_suggestion(p, spk[i], stab[i], cfg.stage) for i, p in p_up.items()}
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
    act_note = ("<br>Ενεργοποίηση ISP: σχεδιασμένη ενεργοποίηση εξισορρόπησης του ΑΔΜΗΕ (Cleared Energy Up − Down, πιο πρόσφατο ISP),"
                " ΧΩΡΙΣ την περικοπή ΑΠΕ για ευστάθεια. Περικοπή ευστάθειας: Energy Surplus του ISP (ΑΠΕ που κόβονται). Θέση συστήματος ="
                " ενεργοποίηση + περικοπή: εκτίμηση του πώς είναι τοποθετημένοι οι συμμετέχοντες αν δεν υπήρχε θέμα ευστάθειας"
                " (για ευστάθεια ο ΑΔΜΗΕ ανεβάζει θερμικές και κόβει ΑΠΕ, που ενεργειακά σχεδόν αλληλοαναιρούνται). Θετική = κοντό."
                " Σε ώρες ευστάθειας η ενεργοποίηση προς τα πάνω ΔΕΝ δείχνει έλλειμμα: στο backtest 2026 με ενεργοποίηση > +200 το ↑"
                " βγήκε μόνο 18% (spike >DAM+100: 14%), ενώ χωρίς ευστάθεια με ενεργοποίηση > +100 το ↑ βγήκε 81%. Θέση συστήματος"
                " < −300 με ευστάθεια: ↑ 25%· −300 έως 0: ↑ 41–44%. Πορτοκαλί ≥ +100, μπλε ≤ −300."
                if "isp_activation" in h.columns else "")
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
<br>«Προτεινόμενη ενέργεια (προμηθευτής)»: το ποσοστό είναι μέρος της συνηθισμένης διόρθωσης (5–10% του φορτίου). ▲ Συμπλήρωσε 100% όταν ↑ ≥ 80%, 50% όταν ↑ 60–80%· με ευστάθεια ≥ 90% ουδέτερα (μετά το ISP2/ISP3: 25% αν ο κίνδυνος spike είναι ≥ 30%). ▼ Μείωσε 100% όταν ↓ ≥ 80% και spike &lt; 10%, 50% όταν ↓ ≥ 60% και spike &lt; 15%· με spike ≥ 10% το short μειώνεται στο μισό. ■ Ουδέτερα = αγορά ακριβώς της πρόβλεψης φορτίου. (Backtest 2026: λιγότερο ρίσκο — χειρότερη μέρα −1,0 αντί −2,7 χιλ. € ανά 1 MWh/15'.)
Με ευστάθεια ≥ 90% το ↑ βγήκε σωστό μόνο 32–60% στο backtest 2026, με συχνό imbalance στο κατώτατο όριο.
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
