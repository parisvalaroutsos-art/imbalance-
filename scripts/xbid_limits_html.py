"""Πίνακας «Όρια XBID για κλείσιμο θέσης» από την πρόβλεψη 4 ωρών (<ημέρα>_realtime.csv του nowcast --realtime).

Για κάθε 15λεπτο:
  E   = P(short)·ISP Up + (1 − P(short))·ISP Down   (μεσοσταθμική αναμενόμενη τιμή imbalance)
  q50 = διάμεση πρόβλεψη imbalance του μοντέλου 4 ωρών (χωρίς ευθυγράμμιση με το βελάκι, όπως στο backtest)
  Πούλησε (αν είσαι long) αν XBID ≥ max(E, q50) + 10
  Αγόρασε (αν είσαι short) αν XBID ≤ min(E, q50)
Backtest 1/1–15/11/2026 (scripts/xbid_limits.py): πώληση +2,5..+6,2 €/MWh θέσης, σωστή 62–63%·
αγορά +4,9..+12,9 €/MWh, σωστή 63–64% (εύρος = συντηρητική/αισιόδοξη υπόθεση εκτέλεσης).

Χρήση: python scripts/xbid_limits_html.py <realtime.csv> > limits.html
"""
import sys

import numpy as np
import pandas as pd

TZ = "Europe/Berlin"
MARGIN_SELL = 10.0

r = pd.read_csv(sys.argv[1], parse_dates=["tau", "t"])
r["E"] = r.p_short * r.pup_t + (1 - r.p_short) * r.pdn_t
r["sell"] = np.maximum(r.E, r.imb_q50) + MARGIN_SELL
r["buy"] = np.minimum(r.E, r.imb_q50)
tau = r.tau.iloc[0].tz_convert(TZ)

TD = "padding:3px 8px;border-bottom:1px solid #ddd;white-space:nowrap"
NUM = TD + ";text-align:right"


def f(v, d=0):
    return "–" if pd.isna(v) else f"{v:,.{d}f}".replace(",", " ")


rows = []
for _, x in r.iterrows():
    t = x.t.tz_convert(TZ)
    rows.append(
        f"<tr><td style='{TD}'>{t:%H:%M}</td>"
        f"<td style='{NUM}'>{f(x.dam_t, 1)}</td>"
        f"<td style='{NUM}'>{f(x.ida_t, 1)}</td>"
        f"<td style='{NUM}'>{x.p_short:.0%}</td>"
        f"<td style='{NUM}'>{f(x.pup_t)} / {f(x.pdn_t)}</td>"
        f"<td style='{NUM}'>{f(x.E)}</td>"
        f"<td style='{NUM}'>{f(x.imb_q50)}</td>"
        f"<td style='{NUM};font-weight:bold;background:#fff0e8'>≥ {f(x.sell)}</td>"
        f"<td style='{NUM};font-weight:bold;background:#eef5ff'>≤ {f(x.buy)}</td></tr>")
heads = ["15λεπτο CET", "DAM", "Τελευταία IDA", "P(short)", "ISP Up / Down", "E (μεσοσταθμική)", "q50 (διάμεση)",
         "Long: πούλησε αν XBID", "Short: αγόρασε αν XBID"]
th = "".join(f"<th style='padding:4px 8px;border-bottom:2px solid #555;text-align:{'left' if i == 0 else 'right'}'>{h}</th>"
             for i, h in enumerate(heads))
print(f"""<div style="font-family:Arial,sans-serif;font-size:13px">
<h3 style="margin:0 0 4px">Όρια XBID για κλείσιμο θέσης — επόμενες 4 ώρες (ώρες CET)</h3>
<p style="margin:0 0 8px;color:#555">Υπολογισμός {tau:%d/%m %H:%M} CET. Αν είσαι <b>long</b> (περίσσεια), πούλησε στο XBID
μόνο σε τιμή ≥ του ορίου· αλλιώς άφησε την ενέργεια στο imbalance. Αν είσαι <b>short</b> (έλλειμμα), αγόρασε μόνο σε τιμή ≤
του ορίου· αλλιώς άφησέ το στο imbalance. Τα όρια μπαίνουν ως εντολές ορίου (limit).</p>
<table style="border-collapse:collapse;font-size:12px"><tr>{th}</tr>{''.join(rows)}</table>
<p style="color:#555;margin:8px 0 2px"><b>Τύποι.</b> E = P(short) × ISP Price Up + P(long) × ISP Price Down· q50 = διάμεση
πρόβλεψη imbalance του μοντέλου 4 ωρών. Πούλησε αν XBID ≥ max(E, q50) + 10· αγόρασε αν XBID ≤ min(E, q50). Το E μόνο του
δεν αρκεί: στο backtest, όταν το XBID έφτανε πάνω από το E το imbalance έβγαινε συνήθως ακόμη ψηλότερα (−7 €/MWh για την
πώληση)· ο συνδυασμός με τη διάμεση πρόβλεψη το διορθώνει.</p>
<p style="color:#555;margin:4px 0 2px"><b>Δεδομένα.</b> P(short) και q50: μοντέλο πραγματικού χρόνου με πραγματική παραγωγή
ENTSO-E έως 30' πριν (μονάδες, ΑΠΕ, μπαταρίες) και η απόκλισή της από το πρόγραμμα του ISP, πραγματικό φορτίο ENTSO-E,
τιμές ενεργοποίησης mFRR, και το τελευταίο ISP του ΑΔΜΗΕ για το 15λεπτο (ευστάθεια, σχεδιασμένη ενεργοποίηση, πρόγραμμα μονάδων/ΑΠΕ,
πρόβλεψη φορτίου), DAM και τελευταία IDA του ΕΧΕ. ISP Up / Down: οριακές τιμές ενέργειας του τελευταίου ISP results
(ISP3 > ISP2 > ISP1). Τα όρια ελέγχθηκαν με το ιστορικό XBID του ΕΧΕ (μέση/ελάχιστη/μέγιστη τιμή ανά 15λεπτο).</p>
<p style="color:#555;margin:4px 0 2px"><b>Backtest 1/1–15/11/2026</b> (εκτός εκπαίδευσης, κέρδος έναντι του να μείνει η θέση στο
imbalance): πώληση +2,5 έως +6,2 €/MWh θέσης, σωστή απόφαση 62–63%· αγορά +4,9 έως +12,9 €/MWh, σωστή 63–64%. Το εύρος
αντιστοιχεί σε συντηρητική/αισιόδοξη υπόθεση εκτέλεσης, γιατί τα δημόσια στοιχεία XBID δεν δίνουν ώρα συναλλαγής.</p></div>""")
