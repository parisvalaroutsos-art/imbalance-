# Πρόβλεψη κατανάλωσης αερίου ανά city gate (ΔΕΣΦΑ)

Script: `scripts/gas_citygates.py`. Πόλεις: Αθήνα, Θεσσαλονίκη, Λάρισα, Βόλος, Καρδίτσα, Τρίκαλα.
Gas day 07:00–07:00 ώρα Ελλάδας. Στις 14:10 βγάζει πρόβλεψη για τη σημερινή gas day (intraday) και
για την αυριανή, σε MWh, με εύρος 80%.

Τρέχει **στον υπολογιστή σου**: ο ΔΕΣΦΑ μπλοκάρει IP από cloud servers και το δωρεάν όριο του
Open-Meteo μετριέται ανά IP. Τα δεδομένα αποθηκεύονται στον φάκελο `gas_data/` (εκτός git).

## Πρώτη φορά

```
pip install pandas numpy scikit-learn openpyxl xlrd
python scripts/gas_citygates.py selftest     # ~5-10 λεπτά, χωρίς δίκτυο
python scripts/gas_citygates.py discover     # -> gas_data/desfa_links.txt
```

1. Άνοιξε το `gas_data/desfa_links.txt` και κράτησε μόνο τα αρχεία **ημερήσιων ροών ανά σημείο εξόδου**.
   Αν το discover δεν βρει τίποτα, βρες στον browser τη σελίδα του ΔΕΣΦΑ με τα αρχεία και τρέξε
   `discover --url <σελίδα>`, ή κατέβασε τα αρχεία χειροκίνητα στο `gas_data/desfa_raw/`.
2. `python scripts/gas_citygates.py download`
3. `python scripts/gas_citygates.py points`: ελέγχεις ποια σημεία αντιστοιχίστηκαν σε κάθε πόλη.
   Η Αθήνα έχει πολλά city gates: πρόσθεσε τα ονόματά τους στο `CITY_PATTERNS` στην αρχή του script.
   Σταθμοί ηλεκτροπαραγωγής και βιομηχανίες πρέπει να μείνουν έξω (`EXCLUDE_PATTERNS`).
4. `python scripts/gas_citygates.py build`: έλεγξε ότι οι μέσες τιμές σε MWh είναι λογικές
   (αν τα αρχεία δεν είναι σε kWh, άλλαξε το `UNIT_DIVISOR`).
5. `python scripts/gas_citygates.py weather`: ιστορικό προβλέψεων θερμοκρασίας (Open-Meteo).
6. `python scripts/gas_citygates.py backtest` -> `gas_data/backtest_report.md`

Αν ο parser δεν αναγνωρίσει τα αρχεία του ΔΕΣΦΑ, στείλε ένα δείγμα αρχείου για να προσαρμοστεί.

## Κάθε μέρα στις 14:10

`python scripts/gas_citygates.py daily` (download + build + weather + forecast + email).

Email (προαιρετικό): μεταβλητές περιβάλλοντος `GAS_SMTP_HOST` (π.χ. smtp.gmail.com),
`GAS_SMTP_USER`, `GAS_SMTP_PASS` (για Gmail: App Password, όχι ο κανονικός κωδικός), `GAS_MAIL_TO`.

* **Windows** (Task Scheduler, Command Prompt):
  `schtasks /create /tn GasCitygates /sc daily /st 14:10 /tr "python C:\path\imbalance-\scripts\gas_citygates.py daily"`
  (τις μεταβλητές GAS_* όρισέ τες με `setx`).
* **Mac/Linux** (`crontab -e`, ώρα Ελλάδας):
  `10 14 * * * cd /path/imbalance- && python3 scripts/gas_citygates.py daily >> gas_data/daily.log 2>&1`

## Μοντέλο

* Gradient boosting ανά πόλη και ορίζοντα, στόχος η μεταβολή από την τελευταία γνωστή ημέρα (D-1).
* Χαρακτηριστικά: πρόβλεψη θερμοκρασίας και βαθμοημέρες θέρμανσης (HDD, βάση 18 °C) της gas day,
  ημέρα εβδομάδας, ελληνικές αργίες (με ορθόδοξο Πάσχα), εποχή, τελευταία γνωστή ροή, ίδια ημέρα
  προηγούμενης εβδομάδας, μέσος όρος 7 ημερών.
* Χωρίς διαρροή: στις 14:10 της D θεωρούνται γνωστές ροές έως και τη D-1. Στο backtest ο καιρός
  είναι αρχειοθετημένη **πρόβλεψη** (previous-runs API: 1 ημέρα πριν για την αυριανή gas day),
  όχι μέτρηση.
* Εύρος 80% από σχετικά σφάλματα out-of-sample των τελευταίων 60 ημερών.
* Στο selftest με συνθετικά δεδομένα: MAPE ~4-5% έναντι ~9% για «ίδια μέρα προηγ. εβδομάδας» και
  κάλυψη εύρους 74-81%. Τα πραγματικά νούμερα θα βγουν από το `backtest` με δεδομένα ΔΕΣΦΑ.
* Η intraday πρόβλεψη χρησιμοποιεί μόνο νεότερο καιρό. Αν ο ΔΕΣΦΑ δημοσιεύει και ωριαίες ροές της
  ημέρας, μπορούν να προστεθούν.
