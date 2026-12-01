"""Μετατροπή HTML αναφοράς σε συμπαγές HTML για email με ομοιόμορφη στοίχιση.

Χρήση: python scripts/email_html.py reports/X.html [note.html] > out.html
- Αριθμητικές στήλες (αριθμοί, ποσοστά, «a – b», «a / b (c)») στοιχίζονται δεξιά, κείμενο αριστερά.
- Κάθε γραμμή έχει λεπτή διαχωριστική γραμμή και τα κελιά δεν αναδιπλώνονται (nowrap), ώστε οι στήλες να
  μένουν ευθυγραμμισμένες· οι επικεφαλίδες στοιχίζονται όπως η στήλη τους.
- Αν δοθεί note.html, μπαίνει πριν από τον πρώτο πίνακα.
"""
import re
import sys

NUM = re.compile(r"^\s*([-+]?\d[\d.,]*%?|[-+]?\d[\d.,]*\s*–\s*[-+]?\d[\d.,]*|"
                 r"[-+–\d.,]+\s*/\s*[-+–\d.,]+(\s*\([-+\d.,]+\))?|–|)\s*$")
TD = "border-bottom:1px solid #ddd"
TH = "border-bottom:2px solid #555;vertical-align:bottom"


def _style(attrs: str) -> str:
    m = re.search(r"style=['\"]([^'\"]*)['\"]", attrs)
    st = m.group(1) if m else ""
    st = re.sub(r"padding:[^;]*;?", "", st)
    st = re.sub(r"text-align:[^;]*;?", "", st)
    st = re.sub(r"background:\s*(;|$)", "", st)
    return st.strip("; ")


def convert(html: str, note: str = "") -> str:
    if note:
        i = html.find("<table")
        html = html[:i] + note + html[i:]

    def table(m):
        t = m.group(0)
        rows = re.findall(r"<tr>.*?</tr>", t, flags=re.S)
        if not rows:
            return t
        cells = [re.findall(r"<(td|th)([^>]*)>(.*?)</\1>", r, flags=re.S) for r in rows]
        ncol = max(len(c) for c in cells)
        numeric = []
        for j in range(ncol):
            vals = [re.sub("<[^>]+>", "", c[j][2]) for c in cells[1:] if len(c) > j]
            vals = [v for v in vals if v.strip()]
            numeric.append(bool(vals) and all(NUM.match(v) for v in vals))
        out = []
        for c in cells:
            tds = []
            for j, (tag, attrs, body) in enumerate(c):
                al = "right" if numeric[j] else "left"
                if tag == "th":
                    tds.append(f"<th align={al} valign=bottom style='border-bottom:2px solid #555'>{body}</th>")
                else:
                    st = ";".join(x for x in (TD, _style(attrs)) if x)
                    # το Gmail API αφαιρεί το «background:» — κρατά μόνο background-color και bgcolor
                    m = re.search(r"background(?:-color)?:\s*(#[0-9a-fA-F]{3,6})", st)
                    st = re.sub(r"background(?:-color)?:\s*#[0-9a-fA-F]{3,6};?", "", st).strip("; ")
                    bg = f" bgcolor='{m.group(1)}'" if m else ""
                    if m:
                        st += f";background-color:{m.group(1)}"
                    tds.append(f"<td align={al}{bg} nowrap style='{st}'>{body}</td>")
            out.append("<tr>" + "".join(tds) + "</tr>")
        return ("<table cellpadding=4 cellspacing=0 style=\"border-collapse:collapse;font-size:12px\">"
                + "\n".join(out) + "</table>")

    html = re.sub(r"<table.*?</table>", table, html, flags=re.S)
    html = html.replace('<ul style="color:#555;margin:2px 0"></ul>', "")
    html = re.sub(r"background:\s*(#[0-9a-fA-F]{3,6})", r"background-color:\1", html)  # και εκτός πινάκων
    return re.sub(r"\s+\n", "\n", html)


if __name__ == "__main__":
    src = open(sys.argv[1], encoding="utf-8").read()
    note = open(sys.argv[2], encoding="utf-8").read() if len(sys.argv) > 2 else ""
    sys.stdout.write(convert(src, note))
