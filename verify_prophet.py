"""Reproducibility rerun of Prophet (the one part check.py cannot recompute): refit a spread of (store, origin) pairs and compare the three Prophet
columns with results/forecasts.csv.    ./venv/bin/python verify_prophet.py   -> results/prophet_rerun.csv  (about 10 seconds)
Pairs: four stores (the largest, one medium, one small, the smallest of the picked 60) at origins in January 2018, March 2020 (inside the break), December 2020 (after it) and September 2025."""
import csv, os
from datetime import date

import pandas as pd

import analyze as an

sw, sm, weeks = an.load()
elig, early, picked = an.choose(sm)
widx = {w: i for i, w in enumerate(weeks)}
mat = {s: __import__("numpy").zeros(len(weeks)) for s in picked}
for s, w, d in zip(sw[sw["store_no"].isin(picked)]["store_no"], sw[sw["store_no"].isin(picked)]["week"], sw[sw["store_no"].isin(picked)]["dollars"]):
    mat[s][widx[w.date()]] += d
start = {s: int(__import__("numpy").nonzero(mat[s])[0][0]) for s in picked}
fc = pd.read_csv(os.path.join(an.R, "forecasts.csv"), parse_dates=["origin", "week"])
rows = []
for s in (picked[0], picked[25], picked[45], picked[59]):
    for k in (0, 9, 12, 31):
        o = widx[an.ORIGIN0] + an.H * k
        _, _, out = an.one_task((s, o, mat[s], start[s], weeks))
        sub = fc[(fc["store_no"] == s) & (fc["origin"] == pd.Timestamp(weeks[o]))].sort_values("week")
        worst = 0.0
        for m in ("prophet", "prophet_hol", "prophet_hol_nomask"):
            for a, b in zip(out[m], sub[m]):
                worst = max(worst, abs(a - b) / max(abs(b), 1.0))
        rows.append([s, weeks[o], worst])
with open(os.path.join(an.R, "prophet_rerun.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["store_no", "origin", "max_rel_diff"]); w.writerows(rows)
print(len(rows), "refits; largest relative difference", max(r[2] for r in rows))
