#!/usr/bin/env python3
"""Πρόβλεψη ημερήσιας κατανάλωσης φυσικού αερίου ανά city gate ΔΕΣΦΑ.

Πόλεις: Αθήνα, Θεσσαλονίκη, Λάρισα, Βόλος, Καρδίτσα, Τρίκαλα.
Gas day: 07:00 έως 07:00 ώρα Ελλάδας (Europe/Athens).

Τρέχει στον υπολογιστή του χρήστη: το site του ΔΕΣΦΑ μπλοκάρει IP από cloud servers και το δωρεάν
όριο του Open-Meteo μετριέται ανά IP.

Στις 14:10 της ημέρας D βγάζει δύο προβλέψεις:
  * intraday:  gas day D   (γνωστές ροές έως και τη gas day D-1)
  * next day:  gas day D+1 (γνωστές ροές έως και τη gas day D-1)

Εντολές (με τη σειρά που τις τρέχεις την πρώτη φορά):
  discover   βρίσκει στο desfa.gr συνδέσμους προς αρχεία ροών (xlsx/xls/csv) -> gas_data/desfa_links.txt
  download   κατεβάζει τα αρχεία του desfa_links.txt -> gas_data/desfa_raw/
             (μπορείς και να βάλεις εκεί χειροκίνητα αρχεία που κατέβασες από τον browser)
  points     δείχνει όλα τα ονόματα σημείων εξόδου που βρέθηκαν και σε ποια πόλη αντιστοιχίζονται
  build      διαβάζει τα αρχεία -> gas_data/citygates_daily.csv (MWh ανά gas day και πόλη)
  weather    κατεβάζει ιστορικό προβλέψεων θερμοκρασίας Open-Meteo -> gas_data/weather_hist.csv
  backtest   backtest χωρίς διαρροή πληροφορίας -> gas_data/backtest.csv και backtest_report.md
  forecast   πρόβλεψη για σήμερα (intraday) και αύριο -> gas_data/forecast_YYYY-MM-DD.csv/.html
  daily      download + build + weather + forecast (+ email αν έχουν οριστεί οι ρυθμίσεις SMTP_*)
  selftest   έλεγχος του μοντέλου/backtest με συνθετικά δεδομένα (χωρίς δίκτυο)

Spyder: άλλαξε τη μεταβλητή RUN παρακάτω και πάτα F5. Από γραμμή εντολών: python gas_citygates.py <εντολή>
Εγκατάσταση (Anaconda Prompt):  pip install pandas numpy scikit-learn openpyxl xlrd
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import re
import smtplib
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

# ----------------------------------------------------------------------------------------------
# Ρυθμίσεις
# ----------------------------------------------------------------------------------------------
# ======== ΓΙΑ SPYDER: διάλεξε τι θα τρέξει με F5 ========
# "selftest" | "discover" | "download" | "points" | "build" | "weather" | "backtest" | "forecast" | "daily"
RUN = "selftest"
EXTRA_DISCOVER_URLS: list[str] = []  # σελίδες desfa.gr με τα αρχεία ροών, αν το discover δεν τις βρει μόνο του

# Email (για RUN = "daily" ή "forecast"). Για Gmail: SMTP_HOST = "smtp.gmail.com" και App Password
# (Λογαριασμός Google -> Ασφάλεια -> Κωδικοί πρόσβασης εφαρμογών), όχι ο κανονικός κωδικός.
SMTP_HOST = os.environ.get("GAS_SMTP_HOST", "")
SMTP_PORT = int(os.environ.get("GAS_SMTP_PORT", "465"))
SMTP_USER = os.environ.get("GAS_SMTP_USER", "")
SMTP_PASS = os.environ.get("GAS_SMTP_PASS", "")  # καλύτερα ως μεταβλητή περιβάλλοντος παρά γραμμένο εδώ
MAIL_TO = os.environ.get("GAS_MAIL_TO", "")      # πολλοί παραλήπτες: χωρισμένοι με κόμμα
# =========================================================

try:
    _HERE = Path(__file__).resolve().parent
except NameError:  # εκτέλεση κελιού στην κονσόλα του Spyder
    _HERE = Path.cwd()
# Τα δεδομένα αποθηκεύονται στον φάκελο gas_data δίπλα στο script.
DATA = Path(os.environ.get("GAS_DATA_DIR", _HERE / "gas_data"))
RAW = DATA / "desfa_raw"
TZ = "Europe/Athens"
GAS_DAY_START_HOUR = 7
UA = {"User-Agent": "gas-citygates research script (python urllib)"}
REQUEST_PAUSE_S = 1.5  # παύση ανάμεσα στα αιτήματα προς desfa.gr

# Αρχικές σελίδες για το discover. Αν το discover δεν βρει αρχεία, άνοιξε στον browser τη σελίδα
# του ΔΕΣΦΑ με τις ημερήσιες ροές ανά σημείο εξόδου και πρόσθεσέ τη εδώ (ή δώσ' τη με --url).
DESFA_START_URLS = [
    "https://www.desfa.gr/",
    "https://www.desfa.gr/en/",
]
LINK_KEYWORDS = ("flow", "ροε", "ροη", "exit", "εξοδ", "offtake", "παραδοσ", "delivery",
                 "operation", "λειτουργ", "data", "δεδομεν", "transmission", "μεταφορ", "historical",
                 "ιστορικ", "quantit", "ποσοτητ", "allocation", "κατανομ")
FILE_EXT = (".xlsx", ".xls", ".csv")

# Αντιστοίχιση ονομάτων σημείων εξόδου -> πόλη. Σύγκριση σε κεφαλαία χωρίς τόνους.
# Η Αθήνα έχει πολλά city gates: πρόσθεσε εδώ όλα τα ονόματα που δείχνει η εντολή `points`.
# Τα EXCLUDE κρατούν έξω σταθμούς ηλεκτροπαραγωγής, βιομηχανίες κ.λπ. με το ίδιο όνομα πόλης.
CITY_PATTERNS: dict[str, list[str]] = {
    "athens": ["ΑΘΗΝ", "ATHEN", "ΑΤΤΙΚ", "ATTIK"],
    "thessaloniki": ["ΘΕΣΣΑΛΟΝΙΚ", "THESSALONIK"],
    "larisa": ["ΛΑΡΙΣ", "LARIS"],
    "volos": ["ΒΟΛΟ", "VOLOS"],
    "karditsa": ["ΚΑΡΔΙΤΣ", "KARDITS"],
    "trikala": ["ΤΡΙΚΑΛ", "TRIKAL"],
}
EXCLUDE_PATTERNS = ["ΗΛΕΚΤΡΟΠΑΡ", "ΣΤΑΘΜ", "POWER", "PLANT", "ΔΕΗ", "PPC", "ΔΙΥΛΙΣΤ", "REFIN",
                    "ΒΙΠΕ", "INDUSTR", "ΣΥΝΟΛ", "TOTAL", "CNG", "LNG"]
# Μονάδα στα αρχεία ΔΕΣΦΑ. Συνήθως kWh -> διαιρούμε με 1000 για MWh. Έλεγξε με την εντολή `build`
# (τυπωμένες μέσες τιμές): η Αθήνα τον χειμώνα είναι της τάξης δεκάδων GWh/ημέρα.
UNIT_DIVISOR = 1000.0

CITY_COORDS = {  # lat, lon
    "athens": (37.98, 23.73),
    "thessaloniki": (40.64, 22.94),
    "larisa": (39.64, 22.42),
    "volos": (39.36, 22.94),
    "karditsa": (39.36, 21.92),
    "trikala": (39.56, 21.77),
}
CITY_GR = {"athens": "Αθήνα", "thessaloniki": "Θεσσαλονίκη", "larisa": "Λάρισα", "volos": "Βόλος",
           "karditsa": "Καρδίτσα", "trikala": "Τρίκαλα"}
CITIES = list(CITY_COORDS)
HDD_BASE = 18.0
HORIZONS = {0: "intraday (gas day D)", 1: "next day (gas day D+1)"}


# ----------------------------------------------------------------------------------------------
# Βοηθητικά
# ----------------------------------------------------------------------------------------------
def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s.upper()).strip()


def city_of(label: str) -> str | None:
    n = norm(label)
    if any(norm(x) in n for x in EXCLUDE_PATTERNS):
        return None
    for city, pats in CITY_PATTERNS.items():
        if any(norm(p) in n for p in pats):
            return city
    return None


def http_get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def orthodox_easter(year: int) -> dt.date:
    a, b, c = year % 4, year % 7, year % 19
    d = (19 * c + 15) % 30
    e = (2 * a + 4 * b - d + 34) % 7
    month, day = divmod(d + e + 114, 31)
    julian = dt.date(year, month, day + 1)
    return julian + dt.timedelta(days=13)  # Ιουλιανό -> Γρηγοριανό (1900-2099)


def greek_holidays(years) -> set[dt.date]:
    out = set()
    for y in years:
        for m, d in [(1, 1), (1, 6), (3, 25), (5, 1), (8, 15), (10, 28), (12, 25), (12, 26)]:
            out.add(dt.date(y, m, d))
        e = orthodox_easter(y)
        for k in (-48, -2, 0, 1, 50):  # Καθαρά Δευτέρα, Μ. Παρασκευή, Πάσχα, Δευτέρα Πάσχα, Αγ. Πνεύματος
            out.add(e + dt.timedelta(days=k))
    return out


def now_athens() -> pd.Timestamp:
    return pd.Timestamp.now(tz=TZ)


# ----------------------------------------------------------------------------------------------
# ΔΕΣΦΑ: εντοπισμός και λήψη αρχείων
# ----------------------------------------------------------------------------------------------
class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href = None
        self._text = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._href:
            self.links.append((self._href, " ".join(self._text).strip()))
            self._href = None


def cmd_discover(args):
    DATA.mkdir(parents=True, exist_ok=True)
    start = list(args.url or []) + EXTRA_DISCOVER_URLS + DESFA_START_URLS
    seen, queue, files = set(), [(u, 0) for u in start], {}
    while queue and len(seen) < args.max_pages:
        url, depth = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        try:
            body = http_get(url).decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            print(f"  ! {url}: {e}")
            continue
        time.sleep(REQUEST_PAUSE_S)
        p = _Links()
        p.feed(body)
        for href, text in p.links:
            full = urllib.parse.urljoin(url, href).split("#")[0]
            host = urllib.parse.urlparse(full).netloc
            if "desfa.gr" not in host:
                continue
            low = norm(full + " " + text).lower()
            if urllib.parse.urlparse(full).path.lower().endswith(FILE_EXT):
                if any(norm(k).lower() in low for k in LINK_KEYWORDS):
                    files[full] = text
            elif depth < args.depth and any(norm(k).lower() in low for k in LINK_KEYWORDS):
                queue.append((full, depth + 1))
        print(f"  σελίδα {len(seen)}: {url}  (αρχεία έως τώρα: {len(files)})")
    out = DATA / "desfa_links.txt"
    out.write_text("".join(f"{u}\t{t}\n" for u, t in sorted(files.items())), encoding="utf-8")
    print(f"\n{len(files)} σύνδεσμοι αρχείων -> {out}")
    print("Άνοιξε το αρχείο, κράτησε μόνο τα αρχεία ημερήσιων ροών ανά σημείο εξόδου, και τρέξε `download`.")


def cmd_download(args):
    RAW.mkdir(parents=True, exist_ok=True)
    links_file = DATA / "desfa_links.txt"
    if not links_file.exists():
        sys.exit("Δεν υπάρχει gas_data/desfa_links.txt: τρέξε πρώτα `discover` ή βάλε αρχεία στο gas_data/desfa_raw/.")
    year, ym = str(now_athens().year), now_athens().strftime("%Y%m")
    for line in links_file.read_text(encoding="utf-8").splitlines():
        url = line.split("\t")[0].strip()
        if not url or url.startswith("#"):
            continue
        name = urllib.parse.unquote(Path(urllib.parse.urlparse(url).path).name)
        dest = RAW / name
        # Ξανακατεβάζουμε μόνο ό,τι μπορεί να έχει αλλάξει: τρέχον έτος/μήνας ή αρχεία χωρίς έτος στο όνομα.
        stale = year in name or ym in name or not re.search(r"20\d\d", name)
        if dest.exists() and not (args.refresh or stale):
            continue
        try:
            dest.write_bytes(http_get(url))
            print(f"  ok {name}")
        except Exception as e:  # noqa: BLE001
            print(f"  ! {url}: {e}")
        time.sleep(REQUEST_PAUSE_S)


# ----------------------------------------------------------------------------------------------
# ΔΕΣΦΑ: ανάγνωση αρχείων (γενικός parser για τρεις διατάξεις)
# ----------------------------------------------------------------------------------------------
def _as_date(v):
    if isinstance(v, (pd.Timestamp, dt.datetime, dt.date)):
        ts = pd.Timestamp(v)
        return ts.normalize() if 2000 <= ts.year <= 2100 else None
    if isinstance(v, str) and re.search(r"\d{1,4}[./-]\d{1,2}[./-]\d{1,4}", v):
        ts = pd.to_datetime(v.strip(), dayfirst=True, errors="coerce")
        if pd.notna(ts) and 2000 <= ts.year <= 2100:
            return ts.normalize()
    return None


def _num(v):
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, str):
        s = v.strip().replace(" ", "")
        if re.fullmatch(r"-?[\d.,]+", s):
            if "," in s and "." in s:
                s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
            elif "," in s:
                s = s.replace(",", ".") if len(s.split(",")[-1]) != 3 else s.replace(",", "")
            try:
                return float(s)
            except ValueError:
                return None
    return None


def _is_text(v):
    return isinstance(v, str) and v.strip() and _num(v) is None and _as_date(v) is None


def parse_sheet(df: pd.DataFrame) -> pd.DataFrame:
    """-> long DataFrame [date, label, value] από ένα φύλλο, όποια διάταξη κι αν έχει."""
    vals = df.values
    nr, nc = vals.shape
    dmask = np.vectorize(lambda v: _as_date(v) is not None, otypes=[bool])(vals) if vals.size else np.zeros((0, 0), bool)
    rows = []
    col_counts, row_counts = dmask.sum(axis=0), dmask.sum(axis=1)
    if nc and col_counts.max(initial=0) >= 5 and col_counts.max() >= row_counts.max(initial=0):
        j = int(col_counts.argmax())
        drows = np.where(dmask[:, j])[0]
        r0 = drows[0]
        # Διάταξη "long": μια στήλη με ονόματα σημείων ανά γραμμή
        label_col = None
        for k in range(nc):
            if k == j:
                continue
            labels = [vals[r, k] for r in drows if _is_text(vals[r, k])]
            if len(labels) >= 0.5 * len(drows) and len(set(labels)) >= 2:
                label_col = k
                break
        if label_col is not None:
            num_cols = [k for k in range(nc) if k not in (j, label_col)]
            counts = {k: sum(_num(vals[r, k]) is not None for r in drows) for k in num_cols}
            vcol = max(counts, key=counts.get) if counts else None
            if vcol is not None:
                for r in drows:
                    v = _num(vals[r, vcol])
                    if v is not None and _is_text(vals[r, label_col]):
                        rows.append((_as_date(vals[r, j]), str(vals[r, label_col]).strip(), v))
        else:  # "wide": ημερομηνίες σε γραμμές, σημεία σε στήλες
            header = pd.DataFrame(vals[:r0]).ffill(axis=1).values if r0 else np.empty((0, nc), object)
            for k in range(nc):
                if k == j:
                    continue
                label = " ".join(str(header[r, k]).strip() for r in range(r0) if _is_text(header[r, k]))
                if not label:
                    continue
                for r in drows:
                    v = _num(vals[r, k])
                    if v is not None:
                        rows.append((_as_date(vals[r, j]), label, v))
    elif nr and row_counts.max(initial=0) >= 5:  # ημερομηνίες σε στήλες, σημεία σε γραμμές
        i = int(row_counts.argmax())
        dcols = np.where(dmask[i])[0]
        c0 = dcols[0]
        for r in range(nr):
            if r == i:
                continue
            label = " ".join(str(vals[r, k]).strip() for k in range(c0) if _is_text(vals[r, k]))
            if not label:
                continue
            for k in dcols:
                v = _num(vals[r, k])
                if v is not None:
                    rows.append((_as_date(vals[i, k]), label, v))
    return pd.DataFrame(rows, columns=["date", "label", "value"])


def read_raw_files() -> pd.DataFrame:
    parts = []
    files = sorted(p for p in RAW.glob("*") if p.suffix.lower() in FILE_EXT)
    if not files:
        sys.exit(f"Δεν βρέθηκαν αρχεία στο {RAW}")
    for f in files:
        try:
            if f.suffix.lower() == ".csv":
                sheets = {"csv": pd.read_csv(f, header=None, sep=None, engine="python", dtype=object)}
            else:
                sheets = pd.read_excel(f, sheet_name=None, header=None)
        except Exception as e:  # noqa: BLE001
            print(f"  ! {f.name}: {e}")
            continue
        for sh, df in sheets.items():
            long = parse_sheet(df)
            if len(long):
                long["file"], long["sheet"] = f.name, sh
                parts.append(long)
    if not parts:
        sys.exit("Δεν αναγνωρίστηκαν ημερήσιες ροές στα αρχεία. Στείλε ένα δείγμα αρχείου για να προσαρμοστεί ο parser.")
    out = pd.concat(parts, ignore_index=True)
    out["city"] = out["label"].map(city_of)
    return out


def cmd_points(args):
    raw = read_raw_files()
    g = (raw.groupby("label").agg(city=("city", "first"), days=("date", "nunique"), mean=("value", "mean"),
                                  first=("date", "min"), last=("date", "max"), files=("file", "nunique"))
         .sort_values(["city", "label"], na_position="last"))
    pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_colwidth", 60)
    print(g.to_string())
    g.to_csv(DATA / "desfa_points.csv", encoding="utf-8-sig")
    print(f"\n-> {DATA / 'desfa_points.csv'}")
    print("Έλεγξε τη στήλη city. Διόρθωσε CITY_PATTERNS / EXCLUDE_PATTERNS στην αρχή του script αν χρειάζεται.")


def cmd_build(args):
    raw = read_raw_files()
    raw = raw[raw["city"].notna()]
    # Ίδια (ημέρα, σημείο) σε πολλά αρχεία (π.χ. μηνιαίο και ετήσιο): κρατάμε την τελευταία τιμή.
    raw = raw.sort_values(["file", "sheet"]).drop_duplicates(["date", "label"], keep="last")
    daily = raw.groupby(["date", "city"])["value"].sum().unstack("city") / UNIT_DIVISOR
    daily.index = pd.to_datetime(daily.index).date
    daily.index.name = "gas_day"
    daily = daily.reindex(columns=[c for c in CITIES if c in daily.columns]).sort_index()
    DATA.mkdir(parents=True, exist_ok=True)
    daily.to_csv(DATA / "citygates_daily.csv")
    print(f"{len(daily)} gas days, {daily.index.min()} έως {daily.index.max()} -> {DATA / 'citygates_daily.csv'}")
    print("Μέση ημερήσια ποσότητα (MWh):")
    print(daily.mean().round(0).to_string())
    missing = [c for c in CITIES if c not in daily.columns]
    if missing:
        print(f"Δεν βρέθηκαν σημεία για: {missing}. Τρέξε `points` και διόρθωσε CITY_PATTERNS.")


def load_flows() -> pd.DataFrame:
    df = pd.read_csv(DATA / "citygates_daily.csv", parse_dates=["gas_day"]).set_index("gas_day")
    return df.asfreq("D")


# ----------------------------------------------------------------------------------------------
# Καιρός: Open-Meteo
# ----------------------------------------------------------------------------------------------
def _om_hourly(host: str, var: str, params: dict) -> pd.DataFrame:
    lats = ",".join(str(CITY_COORDS[c][0]) for c in CITIES)
    lons = ",".join(str(CITY_COORDS[c][1]) for c in CITIES)
    q = dict(latitude=lats, longitude=lons, hourly=var, timezone=TZ, **params)
    url = f"https://{host}/v1/forecast?" + urllib.parse.urlencode(q)
    data = json.loads(http_get(url, timeout=120))
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(f"Open-Meteo: {data.get('reason')}")
    data = data if isinstance(data, list) else [data]
    frames = []
    for city, d in zip(CITIES, data):
        h = d["hourly"]
        frames.append(pd.DataFrame({"time": pd.to_datetime(h["time"]), "city": city, "temp": h[var]}))
    return pd.concat(frames, ignore_index=True)


def to_gas_days(hourly: pd.DataFrame) -> pd.DataFrame:
    """Ωριαία θερμοκρασία (τοπική ώρα) -> ανά gas day 07:00-07:00: t_mean, t_min, t_max, hdd."""
    h = hourly.dropna(subset=["temp"]).copy()
    h["gas_day"] = (h["time"] - pd.Timedelta(hours=GAS_DAY_START_HOUR)).dt.normalize()
    g = h.groupby(["gas_day", "city"])["temp"].agg(t_mean="mean", t_min="min", t_max="max", n="count")
    g = g[g["n"] >= 20].drop(columns="n")
    g["hdd"] = (HDD_BASE - g["t_mean"]).clip(lower=0)
    return g.reset_index()


def fetch_weather_hist(start: dt.date, end: dt.date) -> pd.DataFrame:
    """Ιστορικό ΠΡΟΒΛΕΨΕΩΝ (όχι μετρήσεων), ώστε το backtest να βλέπει ό,τι θα έβλεπε στις 14:10.

    lead 1: πρόβλεψη που εκδόθηκε ~24 ώρες πριν (previous-runs API, temperature_2m_previous_day1)
            -> για την πρόβλεψη της επόμενης gas day.
    lead 0: η πιο πρόσφατη πρόβλεψη για κάθε ώρα (previous-runs, temperature_2m) -> για την intraday.
    """
    out = []
    for lead, var in ((0, "temperature_2m"), (1, "temperature_2m_previous_day1")):
        cur = start
        while cur <= end:
            stop = min(end, dt.date(cur.year, 12, 31))
            print(f"  Open-Meteo previous-runs {var} {cur}..{stop}")
            hourly = _om_hourly("previous-runs-api.open-meteo.com", var,
                                dict(start_date=cur.isoformat(), end_date=(stop + dt.timedelta(days=1)).isoformat()))
            g = to_gas_days(hourly)
            g["lead"] = lead
            out.append(g[g["gas_day"].dt.date.between(cur, stop)])
            cur = stop + dt.timedelta(days=1)
            time.sleep(1)
    return pd.concat(out, ignore_index=True)


def cmd_weather(args):
    path = DATA / "weather_hist.csv"
    old = pd.read_csv(path, parse_dates=["gas_day"]) if path.exists() else None
    if args.start:
        start = dt.date.fromisoformat(args.start)
    elif old is not None and len(old):
        start = (old["gas_day"].max() - pd.Timedelta(days=3)).date()
    elif (DATA / "citygates_daily.csv").exists():
        start = load_flows().index.min().date()
    else:
        start = dt.date(2024, 1, 1)
    end = (now_athens() - pd.Timedelta(days=1)).date()
    new = fetch_weather_hist(start, end)
    allw = pd.concat([old, new]) if old is not None else new
    allw = allw.drop_duplicates(["gas_day", "city", "lead"], keep="last").sort_values(["lead", "city", "gas_day"])
    allw.to_csv(path, index=False)
    print(f"-> {path} ({allw['gas_day'].min().date()} έως {allw['gas_day'].max().date()})")


def fetch_weather_live() -> pd.DataFrame:
    """Τρέχουσα πρόβλεψη για σήμερα και αύριο (gas days), ως lead 0 και lead 1."""
    hourly = _om_hourly("api.open-meteo.com", "temperature_2m", dict(past_days=2, forecast_days=4))
    g = to_gas_days(hourly)
    today = pd.Timestamp(now_athens().date())
    g0 = g[g["gas_day"] == today].assign(lead=0)
    g1 = g[g["gas_day"] == today + pd.Timedelta(days=1)].assign(lead=1)
    gp = g[g["gas_day"] < today].assign(lead=0)  # πρόσφατες ημέρες (για features του τελευταίου γνωστού)
    return pd.concat([gp, g0, g1], ignore_index=True)


# ----------------------------------------------------------------------------------------------
# Χαρακτηριστικά και μοντέλο
# ----------------------------------------------------------------------------------------------
FEATURES = ["hdd", "t_mean", "t_min", "t_max", "dow", "is_hol", "is_hol_prev", "doy_sin", "doy_cos",
            "last", "last_hdd", "same_dow", "mean7", "ratio_last", "hdd_minus_last"]


def make_features(flows: pd.Series, wx: pd.DataFrame, city: str, horizon: int,
                  targets: pd.DatetimeIndex) -> pd.DataFrame:
    """Features για target gas days. Εκδοση στις 14:10 της ημέρας issue = target - horizon.

    Γνωστές ροές: έως και issue - 1. Καιρός target: πρόβλεψη lead=horizon. Καιρός τελευταίας
    γνωστής ημέρας: lead=0 (εκτίμηση της πιο πρόσφατης πρόβλεψης, όχι μέτρηση).
    """
    w_t = wx[(wx["city"] == city) & (wx["lead"] == horizon)].set_index("gas_day")
    w_0 = wx[(wx["city"] == city) & (wx["lead"] == 0)].set_index("gas_day")
    hol = greek_holidays(range(targets.min().year - 1, targets.max().year + 2))
    lag = horizon + 1  # απόσταση target από την τελευταία γνωστή ημέρα
    f = pd.DataFrame(index=targets)
    for c in ("hdd", "t_mean", "t_min", "t_max"):
        f[c] = w_t[c].reindex(targets).values
    f["dow"] = targets.dayofweek
    f["is_hol"] = [d.date() in hol for d in targets]
    f["is_hol_prev"] = [(d - pd.Timedelta(days=1)).date() in hol for d in targets]
    doy = targets.dayofyear
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    last_day = targets - pd.Timedelta(days=lag)
    f["last"] = flows.reindex(last_day).values
    f["last_hdd"] = w_0["hdd"].reindex(last_day).values
    f["same_dow"] = flows.reindex(targets - pd.Timedelta(days=7)).values  # 7 >= lag πάντα
    roll = flows.rolling(7, min_periods=5).mean()
    f["mean7"] = roll.reindex(last_day).values
    f["ratio_last"] = f["last"] / f["mean7"]
    f["hdd_minus_last"] = f["hdd"] - f["last_hdd"]
    f["is_hol"] = f["is_hol"].astype(int)
    f["is_hol_prev"] = f["is_hol_prev"].astype(int)
    return f


def new_model():
    return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
                                         min_samples_leaf=15, l2_regularization=1.0,
                                         categorical_features=[FEATURES.index("dow")], random_state=0)


def fit_predict(flows: pd.Series, wx: pd.DataFrame, city: str, horizon: int,
                train_days: pd.DatetimeIndex, pred_days: pd.DatetimeIndex):
    Xtr = make_features(flows, wx, city, horizon, train_days)
    ytr = flows.reindex(train_days)
    ok = ytr.notna() & Xtr[["hdd", "last"]].notna().all(axis=1)
    Xtr, ytr = Xtr[ok], ytr[ok]
    if len(Xtr) < 120:
        return None
    # Στόχος: απόκλιση από την τελευταία γνωστή τιμή (σταθερότερος από απόλυτη τιμή, λόγω τάσεων)
    # Εύρος 80%: σχετικά σφάλματα OUT-OF-SAMPLE στις τελευταίες CAL ημέρες (μοντέλο χωρίς αυτές).
    # Με υπόλοιπα της ίδιας της εκπαίδευσης το εύρος κάλυπτε μόνο ~40% στο selftest.
    cal = 60
    mc = new_model().fit(Xtr[FEATURES].iloc[:-cal], (ytr - Xtr["last"]).iloc[:-cal])
    pc = Xtr["last"].iloc[-cal:] + mc.predict(Xtr[FEATURES].iloc[-cal:])
    rel = (ytr.iloc[-cal:] / pc - 1).replace([np.inf, -np.inf], np.nan).dropna()
    lo, hi = rel.quantile(0.1), rel.quantile(0.9)
    m = new_model().fit(Xtr[FEATURES], ytr - Xtr["last"])
    Xp = make_features(flows, wx, city, horizon, pred_days)
    pred = Xp["last"] + m.predict(Xp[FEATURES])
    return pd.DataFrame({"pred": pred, "lo": pred * (1 + lo), "hi": pred * (1 + hi)}, index=pred_days)


def run_backtest(flows_df: pd.DataFrame, wx: pd.DataFrame, start: pd.Timestamp | None = None,
                 min_train: int = 180, retrain_days: int = 7) -> pd.DataFrame:
    rows = []
    first = flows_df.first_valid_index()
    last = flows_df.last_valid_index()
    start = start or (first + pd.Timedelta(days=min_train))
    for city in [c for c in CITIES if c in flows_df.columns]:
        fl = flows_df[city]
        for h in HORIZONS:
            block = start
            while block <= last:
                pred_days = pd.date_range(block, min(block + pd.Timedelta(days=retrain_days - 1), last))
                # Εκπαίδευση: μόνο target days με γνωστή ροή στην ΠΡΩΤΗ ημέρα έκδοσης του block
                first_issue = pred_days[0] - pd.Timedelta(days=h)
                train_days = pd.date_range(first, first_issue - pd.Timedelta(days=1))
                # Για τα features των pred_days κρύβουμε ροές >= ημέρα έκδοσης κάθε target (βλ. make_features:
                # χρησιμοποιούνται μόνο last_day = target-h-1 και target-7, που είναι < issue).
                res = fit_predict(fl, wx, city, h, train_days, pred_days)
                if res is not None:
                    res["city"], res["horizon"] = city, h
                    res["actual"] = fl.reindex(pred_days).values
                    Xp = make_features(fl, wx, city, h, pred_days)
                    res["base_last"] = Xp["last"].values
                    res["base_same_dow"] = Xp["same_dow"].values
                    rows.append(res)
                block = pred_days[-1] + pd.Timedelta(days=1)
    bt = pd.concat(rows).rename_axis("gas_day").reset_index()
    return bt.dropna(subset=["actual", "pred"])


def summarize(bt: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (city, h), g in bt.groupby(["city", "horizon"]):
        row = {"city": CITY_GR.get(city, city), "horizon": HORIZONS[h], "days": len(g),
               "mean_MWh": g["actual"].mean()}
        for name, col in (("model", "pred"), ("last_known", "base_last"), ("same_dow_last_week", "base_same_dow")):
            e = (g[col] - g["actual"]).dropna()
            a = g.loc[e.index, "actual"]
            row[f"MAE_{name}"] = e.abs().mean()
            row[f"MAPE%_{name}"] = 100 * (e.abs() / a.abs().clip(lower=1)).mean()
        row["cover80%"] = 100 * ((g["actual"] >= g["lo"]) & (g["actual"] <= g["hi"])).mean()
        out.append(row)
    return pd.DataFrame(out)


def cmd_backtest(args):
    flows = load_flows()
    wx = pd.read_csv(DATA / "weather_hist.csv", parse_dates=["gas_day"])
    bt = run_backtest(flows, wx, pd.Timestamp(args.start) if args.start else None)
    bt.to_csv(DATA / "backtest.csv", index=False)
    s = summarize(bt)
    pd.set_option("display.width", 250)
    print(s.round(1).to_string(index=False))
    rep = DATA / "backtest_report.md"
    rep.write_text(
        "# Backtest κατανάλωσης city gates\n\n"
        f"Περίοδος: {bt['gas_day'].min().date()} έως {bt['gas_day'].max().date()}. "
        "Επανεκπαίδευση κάθε 7 ημέρες. Καιρός: αρχειοθετημένες προβλέψεις Open-Meteo "
        "(lead 1 για την επόμενη ημέρα), όχι μετρήσεις. Baselines: τελευταία γνωστή ημέρα και ίδια "
        "ημέρα της προηγούμενης εβδομάδας.\n\n```\n" + s.round(1).to_string(index=False) + "\n```\n",
        encoding="utf-8")
    print(f"\n-> {DATA / 'backtest.csv'}, {rep}")


# ----------------------------------------------------------------------------------------------
# Παραγωγική πρόβλεψη (14:10)
# ----------------------------------------------------------------------------------------------
def make_forecast(flows_df: pd.DataFrame, wx_hist: pd.DataFrame, wx_live: pd.DataFrame,
                  today: pd.Timestamp) -> pd.DataFrame:
    # Ζωντανή πρόβλεψη καιρού υπερισχύει του ιστορικού για τις ίδιες (ημέρα, πόλη, lead)
    wx = pd.concat([wx_hist, wx_live]).drop_duplicates(["gas_day", "city", "lead"], keep="last")
    known_until = today - pd.Timedelta(days=1)
    rows = []
    for city in [c for c in CITIES if c in flows_df.columns]:
        fl = flows_df[city].loc[:known_until]
        if pd.isna(fl.get(known_until)):
            print(f"  ! {CITY_GR[city]}: λείπει η ροή της {known_until.date()} (δεν έχει δημοσιευθεί ακόμα;)")
        for h in HORIZONS:
            target = today + pd.Timedelta(days=h)
            train_days = pd.date_range(fl.first_valid_index(), today - pd.Timedelta(days=h + 1))
            res = fit_predict(fl, wx, city, h, train_days, pd.DatetimeIndex([target]))
            if res is None:
                continue
            r = res.iloc[0]
            t = wx[(wx["city"] == city) & (wx["lead"] == h) & (wx["gas_day"] == target)]
            rows.append({"city": CITY_GR[city], "gas_day": target.date(), "horizon": HORIZONS[h],
                         "forecast_MWh": r["pred"], "low80_MWh": r["lo"], "high80_MWh": r["hi"],
                         "t_mean_C": t["t_mean"].iloc[0] if len(t) else np.nan,
                         "last_known_MWh": fl.get(known_until, np.nan)})
    return pd.DataFrame(rows)


def to_html(fc: pd.DataFrame, issued: pd.Timestamp) -> str:
    head = "".join(f"<th style='padding:4px 8px;text-align:right'>{html.escape(c)}</th>" for c in fc.columns)
    body = ""
    for _, r in fc.iterrows():
        cells = ""
        for c, v in r.items():
            txt = f"{v:,.0f}" if isinstance(v, (float, np.floating)) and c.endswith("MWh") else (
                f"{v:.1f}" if isinstance(v, (float, np.floating)) else str(v))
            cells += f"<td style='padding:4px 8px;text-align:right'>{html.escape(txt)}</td>"
        body += f"<tr>{cells}</tr>"
    return (f"<p>Πρόβλεψη κατανάλωσης city gates ΔΕΣΦΑ, έκδοση {issued:%d/%m/%Y %H:%M}. "
            "Gas day 07:00-07:00. Εύρος 80% ενδεικτικό.</p>"
            f"<table border='1' cellspacing='0' style='border-collapse:collapse;font-family:Arial'>"
            f"<tr bgcolor='#e8eef7'>{head}</tr>{body}</table>")


def send_email(subject: str, body_html: str):
    host, user, pw, to = SMTP_HOST, SMTP_USER, SMTP_PASS, MAIL_TO
    if not all((host, user, pw, to)):
        print("  (χωρίς email: συμπλήρωσε SMTP_HOST/SMTP_USER/SMTP_PASS/MAIL_TO στην αρχή του script)")
        return
    msg = MIMEMultipart("alternative")
    msg["Subject"], msg["From"], msg["To"] = subject, user, to
    msg.attach(MIMEText(body_html, "html", "utf-8"))
    with smtplib.SMTP_SSL(host, SMTP_PORT) as s:
        s.login(user, pw)
        s.sendmail(user, [x.strip() for x in to.split(",")], msg.as_string())
    print(f"  email -> {to}")


def cmd_forecast(args):
    today = pd.Timestamp(args.date) if args.date else pd.Timestamp(now_athens().date())
    flows = load_flows()
    wx_hist = pd.read_csv(DATA / "weather_hist.csv", parse_dates=["gas_day"])
    fc = make_forecast(flows, wx_hist, fetch_weather_live(), today)
    issued = now_athens()
    base = DATA / f"forecast_{today.date()}"
    fc.to_csv(f"{base}.csv", index=False, encoding="utf-8-sig")
    page = to_html(fc, issued)
    Path(f"{base}.html").write_text(page, encoding="utf-8")
    pd.set_option("display.width", 200)
    print(fc.round(1).to_string(index=False))
    print(f"-> {base}.csv / .html")
    if args.email:
        send_email(f"Πρόβλεψη αερίου city gates {today:%d/%m} και {today + pd.Timedelta(days=1):%d/%m}", page)


def cmd_daily(args):
    if (DATA / "desfa_links.txt").exists():
        cmd_download(argparse.Namespace(refresh=False))
    cmd_build(args)
    cmd_weather(argparse.Namespace(start=None))
    cmd_forecast(argparse.Namespace(date=None, email=True))


# ----------------------------------------------------------------------------------------------
# Selftest με συνθετικά δεδομένα
# ----------------------------------------------------------------------------------------------
def synthetic(days: int = 700, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-11-01", periods=days, freq="D")
    doy = idx.dayofyear.values
    flows, wx = {}, []
    hol = greek_holidays(range(2024, 2028))
    for k, city in enumerate(CITIES):
        temp = 17 - 9 * np.cos(2 * np.pi * (doy - 20) / 365.25) + np.cumsum(rng.normal(0, 0.6, days)) * 0.3
        temp = temp - pd.Series(temp).rolling(60, min_periods=1).mean().values + (17 - 9 * np.cos(2 * np.pi * (doy - 20) / 365.25))
        hdd = np.clip(HDD_BASE - temp, 0, None)
        scale = [30000, 12000, 3000, 2000, 900, 1000][k]
        wk = np.where(idx.dayofweek >= 5, 0.85, 1.0) * np.where([d.date() in hol for d in idx], 0.8, 1.0)
        flows[city] = scale * (0.25 + 0.075 * hdd) * wk * (1 + rng.normal(0, 0.03, days))
        for lead, sd in ((0, 0.7), (1, 1.4)):
            t = temp + rng.normal(0, sd, days)
            wx.append(pd.DataFrame({"gas_day": idx, "city": city, "t_mean": t, "t_min": t - 4, "t_max": t + 4,
                                    "hdd": np.clip(HDD_BASE - t, 0, None), "lead": lead}))
    return pd.DataFrame(flows, index=idx).rename_axis("gas_day"), pd.concat(wx, ignore_index=True)


def cmd_selftest(args):
    flows, wx = synthetic()
    # Έλεγχος διαρροής: αν αλλάξουμε ροές από την ημέρα έκδοσης και μετά, τα features δεν αλλάζουν.
    t = pd.DatetimeIndex([pd.Timestamp("2025-12-10")])
    for h in HORIZONS:
        issue = t[0] - pd.Timedelta(days=h)
        f1 = make_features(flows["athens"], wx, "athens", h, t)
        mod = flows["athens"].copy()
        mod.loc[issue:] = mod.loc[issue:] * 10
        f2 = make_features(mod, wx, "athens", h, t)
        assert f1.equals(f2), f"διαρροή πληροφορίας στο horizon {h}"
    assert orthodox_easter(2025) == dt.date(2025, 4, 20) and orthodox_easter(2026) == dt.date(2026, 4, 12)
    # Parser: οι τρεις διατάξεις
    days = pd.date_range("2025-01-01", periods=6)
    wide = pd.DataFrame([["", "ΑΘΗΝΑ", "ΛΑΡΙΣΑ"]] + [[d, 100.0 + i, 50.0] for i, d in enumerate(days)])
    assert set(parse_sheet(wide)["label"]) == {"ΑΘΗΝΑ", "ΛΑΡΙΣΑ"}
    long = pd.DataFrame([["Ημερομηνία", "Σημείο", "kWh"]] +
                        [[d.strftime("%d/%m/%Y"), p, "1.234,5"] for d in days for p in ("ΒΟΛΟΣ", "ΤΡΙΚΑΛΑ")])
    pl = parse_sheet(long)
    assert len(pl) == 12 and pl["value"].iloc[0] == 1234.5, pl.head()
    rowsl = pd.DataFrame([["Σημείο"] + list(days), ["KARDITSA"] + [1.0] * 6, ["THESSALONIKI"] + [2.0] * 6])
    assert len(parse_sheet(rowsl)) == 12
    assert city_of("Α.Π. ΘΕΣΣΑΛΟΝΙΚΗΣ") == "thessaloniki" and city_of("ΗΣ ΘΕΣΣΑΛΟΝΙΚΗΣ (ΣΤΑΘΜΟΣ)") is None
    bt = run_backtest(flows, wx, pd.Timestamp("2025-10-01"))
    s = summarize(bt)
    print(s.round(1).to_string(index=False))
    assert (s["MAPE%_model"] < s["MAPE%_same_dow_last_week"]).all(), "το μοντέλο δεν κερδίζει το baseline"
    print("selftest OK")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("discover")
    p.add_argument("--url", action="append", help="επιπλέον αρχική σελίδα desfa.gr")
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--max-pages", type=int, default=60)
    p = sub.add_parser("download")
    p.add_argument("--refresh", action="store_true", help="ξανακατέβασε όλα τα αρχεία")
    sub.add_parser("points")
    sub.add_parser("build")
    p = sub.add_parser("weather")
    p.add_argument("--start", help="YYYY-MM-DD (προεπιλογή: από την πρώτη ημέρα ροών)")
    p = sub.add_parser("backtest")
    p.add_argument("--start", help="πρώτη ημέρα backtest (προεπιλογή: 180 ημέρες μετά την αρχή)")
    p = sub.add_parser("forecast")
    p.add_argument("--date", help="ημέρα έκδοσης YYYY-MM-DD (προεπιλογή: σήμερα)")
    p.add_argument("--email", action="store_true")
    sub.add_parser("daily")
    sub.add_parser("selftest")
    if argv is None and len(sys.argv) <= 1:  # Spyder (F5) ή διπλό κλικ: χωρίς ορίσματα -> RUN
        argv = [RUN]
        print(f"Εκτέλεση: {RUN}  (άλλαξε τη μεταβλητή RUN στην αρχή του script)")
    args = ap.parse_args(argv)
    {"discover": cmd_discover, "download": cmd_download, "points": cmd_points, "build": cmd_build,
     "weather": cmd_weather, "backtest": cmd_backtest, "forecast": cmd_forecast, "daily": cmd_daily,
     "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
