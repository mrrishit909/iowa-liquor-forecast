"""Steps 3-4: audit, then a walk-forward test of store-level sales forecasts.   ./venv/bin/python analyze.py   (about 20 minutes, Prophet is the slow part)

Unit: a store's purchases (dollars) in a calendar week (Monday to Sunday) from data/agg/store_week.csv. Weeks 2012-01-02 to 2025-12-22 are used;
the last week of the data (29 to 31 December 2025) is partial and is dropped. A week in which a store ordered nothing is a zero.
Stores: those with a purchase in every month from January 2014 to December 2025 (so they can be forecast in every test year) are eligible; 60 are
picked at evenly spaced ranks of their 2014-2016 sales (large = the top 20, medium, small = the bottom 20). Size is judged from 2014-2016, before the
first forecast origin, but only stores that survived to 2025 can be picked (survivorship: closures are not forecast).
Walk-forward: 32 origins, every 13 weeks from Monday 2018-01-01; at each, every model is fitted only on weeks before the origin (from the store's
first purchase) and forecasts the next 13 weeks, so the test weeks tile 2018-01-01 to 2025-12-21 with no gap and no overlap.
Models (all untuned; fixed settings):
  snaive        same week one year earlier (52 weeks back; 104 if that week is in the spring-2020 break)
  reg_cal       OLS on intercept, linear trend, 10 yearly Fourier pairs (as many as Prophet's default) (calendar features only)
  reg_hol       reg_cal plus, for 9 holidays, an indicator for the week of the holiday and one for the week before it (New Year: week of only,
                because its week before is always Christmas week)
  prophet       Prophet 1.x, linear trend, yearly seasonality (multiplicative), no holidays
  prophet_hol   Prophet with the same 9 holidays (window: the week before and the week of)
  prophet_hol_nomask   as prophet_hol but trained on the 2020 break weeks too (the others leave them out)
Break handling: the weeks of 2020-03-16 to 2020-06-01 are left out of training (not replaced) for every origin after that window, which is
knowable at the time; origins inside the window cannot know it and train on everything.
Forecasts are not clipped when stored; scoring clips them at zero. Error measure: WAPE = sum |forecast - actual| / sum actual.
"""
import csv, math, os, pickle, sys, warnings
from datetime import date, timedelta
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
AGG, R = os.path.join(HERE, "data", "agg"), os.path.join(HERE, "results")
FIRST_MON, LAST_MON = date(2012, 1, 2), date(2025, 12, 22)
ORIGIN0, H, NORIG = date(2018, 1, 1), 13, 32
BREAK0, BREAK1 = date(2020, 3, 16), date(2020, 6, 1)
NSTORES, KF = 60, 10
HOLS = ["new_year", "super_bowl", "st_patrick", "easter", "memorial", "july4", "labor", "thanksgiving", "christmas"]
MODELS = ["snaive", "reg_cal", "reg_hol", "prophet", "prophet_hol", "prophet_hol_nomask"]


def monday(d):
    return d - timedelta(days=d.weekday())


def nth_weekday(y, m, wd, n):  # n-th (1-based) weekday wd (Mon=0) of a month; n=-1 is the last
    if n > 0:
        d = date(y, m, 1)
        d += timedelta(days=(wd - d.weekday()) % 7 + 7 * (n - 1))
        return d
    d = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - wd) % 7)


def easter(y):  # anonymous Gregorian algorithm
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mo, dy = divmod(h + l - 7 * m + 114, 31)
    return date(y, mo, dy + 1)


def holiday_dates(y):
    return {"new_year": date(y, 1, 1), "super_bowl": nth_weekday(y, 2, 6, 1 if y <= 2021 else 2), "st_patrick": date(y, 3, 17), "easter": easter(y),
            "memorial": nth_weekday(y, 5, 0, -1), "july4": date(y, 7, 4), "labor": nth_weekday(y, 9, 0, 1), "thanksgiving": nth_weekday(y, 11, 3, 4), "christmas": date(y, 12, 25)}


HOLCAL = {(h, y): d for y in range(2011, 2027) for h, d in holiday_dates(y).items()}
HOLCOLS = [(h, w) for h in HOLS for w in ("before", "of") if not (h == "new_year" and w == "before")]


def hol_week_sets():  # (holiday, 'of'/'before') -> set of Mondays
    s = {c: set() for c in HOLCOLS}
    for (h, y), d in HOLCAL.items():
        s[(h, "of")].add(monday(d))
        if (h, "before") in s:
            s[(h, "before")].add(monday(d) - timedelta(days=7))
    return s


HOLSET = hol_week_sets()


def features(weeks):
    """Design matrix (intercept, trend, Fourier, holidays) for a list of Mondays."""
    t = np.array([(w - FIRST_MON).days / 365.25 for w in weeks])
    cols = [np.ones(len(weeks)), t / 10]
    for k in range(1, KF + 1):
        cols += [np.sin(2 * math.pi * k * t), np.cos(2 * math.pi * k * t)]
    names = ["const", "trend"] + [f"{f}{k}" for k in range(1, KF + 1) for f in ("s", "c")]
    for c in HOLCOLS:
        cols.append(np.array([1.0 if w in HOLSET[c] else 0.0 for w in weeks])); names.append(c[0] + "_" + c[1])
    return np.column_stack(cols), names


def in_break(w):
    return BREAK0 <= w <= BREAK1


def load():
    sw = pd.read_csv(os.path.join(AGG, "store_week.csv"), parse_dates=["week"])
    sm = pd.read_csv(os.path.join(AGG, "store_month.csv"))
    weeks = [FIRST_MON + timedelta(days=7 * i) for i in range((LAST_MON - FIRST_MON).days // 7 + 1)]
    sw = sw[sw["week"] <= pd.Timestamp(LAST_MON)]
    return sw, sm, weeks


def choose(sm):
    months = [f"{y}-{m:02d}" for y in range(2014, 2026) for m in range(1, 13)]
    pos = sm[sm["dollars"] > 0].groupby("store_no")["month"].apply(lambda s: set(s))
    elig = [s for s, ms in pos.items() if all(m in ms for m in months)]
    early = sm[(sm["month"] >= "2014-01") & (sm["month"] <= "2016-12")].groupby("store_no")["dollars"].sum()
    rank = sorted(elig, key=lambda s: (-round(early[s], 2), s))
    idx = [round(i * (len(rank) - 1) / (NSTORES - 1)) for i in range(NSTORES)]
    picked = [rank[i] for i in idx]
    return elig, early, picked


def fit_reg(X, y, cols_keep):
    b = np.linalg.lstsq(X[:, cols_keep], y, rcond=None)[0]
    return b


def one_task(args):
    """All models for one store and origin. Returns forecast arrays (len H)."""
    store, o_idx, y, start, weeks = args
    import logging
    logging.getLogger("cmdstanpy").setLevel(logging.CRITICAL); logging.getLogger("prophet").setLevel(logging.CRITICAL)
    from prophet import Prophet
    o = weeks[o_idx]
    test = weeks[o_idx:o_idx + H]
    tr_idx = [i for i in range(start, o_idx)]
    tr_idx_mask = [i for i in tr_idx if not in_break(weeks[i])]
    use_mask = o > BREAK1
    out = {}
    hol_rows = []
    for (h, yy), d in HOLCAL.items():
        hol_rows.append({"holiday": h, "ds": pd.Timestamp(monday(d)), "lower_window": 0 if h == "new_year" else -7, "upper_window": 0})
    hdf = pd.DataFrame(hol_rows)
    fut = pd.DataFrame({"ds": [pd.Timestamp(w) for w in test]})
    for name, idxs, hol in (("prophet", tr_idx_mask if use_mask else tr_idx, None), ("prophet_hol", tr_idx_mask if use_mask else tr_idx, hdf), ("prophet_hol_nomask", tr_idx, hdf)):
        if name == "prophet_hol_nomask" and not use_mask:
            out[name] = out["prophet_hol"]; continue
        df = pd.DataFrame({"ds": [pd.Timestamp(weeks[i]) for i in idxs], "y": y[idxs]})
        m = Prophet(growth="linear", yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, seasonality_mode="multiplicative", holidays=hol)
        m.fit(df)
        out[name] = list(m.predict(fut)["yhat"].values)
    return store, o_idx, out


def simple_models(y, o_idx, start, weeks):
    """Seasonal naive and the two regressions for one store and origin (cheap, always recomputed)."""
    o = weeks[o_idx]
    tr_idx = list(range(start, o_idx))
    tr_idx_mask = [i for i in tr_idx if not in_break(weeks[i])]
    out = {}
    sn = []
    for j in range(H):
        k = o_idx + j - 52
        if in_break(weeks[k]):
            k -= 52
        sn.append(y[k])
    out["snaive"] = sn
    Xall, _ = features(weeks)
    use_mask = o > BREAK1
    ti = tr_idx_mask if use_mask else tr_idx
    ytr = y[ti]
    for name, cols in (("reg_cal", slice(0, 2 + 2 * KF)), ("reg_hol", slice(0, Xall.shape[1]))):
        Xs = Xall[:, cols]
        keep = [j for j in range(Xs.shape[1]) if np.abs(Xs[ti, j]).sum() > 0]
        b = fit_reg(Xs[ti][:, keep], ytr, list(range(len(keep))))
        out[name] = list(Xs[o_idx:o_idx + H][:, keep] @ b)
    return out


def wape(f, a):
    return float(np.abs(f - a).sum() / a.sum())


def main():
    os.makedirs(R, exist_ok=True)
    sw, sm, weeks = load()
    W = len(weeks)
    audit = []
    ya = pd.read_csv(os.path.join(AGG, "year_audit.csv"))
    audit += [("raw lines in the files, 2012-2025", int(ya["raw_lines"].sum())), ("lines left after removing repeated whole rows", int(ya["lines"].sum())), ("distinct invoice ids (in 2025 an id covers several lines)", int(ya["distinct_invoice_ids"].sum())),
              ("lines with dollars <= 0 (returns and credits, kept in the sums)", int(ya["dollars_le0"].sum())), ("lines dated outside their year's file", int(ya["rows_off_year"].sum())),
              ("lines with no store or item number", int(ya["no_store_or_item"].sum())), ("total dollars, 2012-2025", round(float(ya["dollars"].sum()), 2)),
              ("first order date", str(ya["first_date"].min())), ("last order date", str(ya["last_date"].max()))]
    stores_all = sm["store_no"].nunique()
    elig, early, picked = choose(sm)
    audit += [("stores that ever bought", int(stores_all)), ("stores active every month 2014-2025 (eligible)", len(elig)), ("stores picked", len(picked)),
              ("weeks used", W), ("test origins", NORIG), ("test weeks per store", NORIG * H)]
    # weekly matrix of the picked stores
    pk = sw[sw["store_no"].isin(picked)]
    mat = {s: np.zeros(W) for s in picked}
    widx = {w: i for i, w in enumerate(weeks)}
    for s, w, d in zip(pk["store_no"], pk["week"], pk["dollars"]):
        mat[s][widx[w.date()]] += d
    start = {s: int(np.nonzero(mat[s])[0][0]) for s in picked}
    size = {s: ("large" if i < 20 else "medium" if i < 40 else "small") for i, s in enumerate(picked)}
    test_weeks = NORIG * H
    zshare = np.mean([(mat[s][widx[ORIGIN0]:widx[ORIGIN0] + test_weeks] == 0).mean() for s in picked])
    audit += [("share of store-weeks with no purchase, test weeks, picked stores", round(float(zshare), 6)),
              ("sales of the 60 stores as a share of all stores, 2018-2025", round(float(sum(mat[s][widx[ORIGIN0]:].sum() for s in picked) / sw[sw["week"] >= pd.Timestamp(ORIGIN0)]["dollars"].sum()), 6))]
    # partial last week
    dt = pd.read_csv(os.path.join(AGG, "daily_total.csv"))
    audit += [("dollars in the dropped partial last week (29-31 Dec 2025)", round(float(dt[dt["date"] >= "2025-12-29"]["dollars"].sum()), 2))]
    act = sm[sm["dollars"] > 0].assign(year=lambda d: d["month"].str[:4].astype(int)).groupby("year")["store_no"].nunique()
    pd.DataFrame({"year": ya["year"], "raw_lines": ya["raw_lines"], "lines": ya["lines"], "dollars": ya["dollars"].round(2),
                  "active_stores": [int(act[y]) for y in ya["year"]],
                  "picked_dollars": [round(float(sum(mat[s][i] for s in picked for i, w in enumerate(weeks) if w.year == y)), 2) for y in ya["year"]]}).to_csv(os.path.join(R, "yearly.csv"), index=False)
    with open(os.path.join(R, "stores.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["store_no", "size", "sales_2014_2016", "sales_test_weeks", "first_week", "zero_week_share"])
        for s in picked:
            seg = mat[s][widx[ORIGIN0]:widx[ORIGIN0] + test_weeks]
            wr.writerow([s, size[s], round(float(early[s]), 2), round(float(seg.sum()), 2), weeks[start[s]], round(float((seg == 0).mean()), 6)])
    with open(os.path.join(R, "holidays.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["holiday", "date"])
        for y in range(2012, 2026):
            for h, d in holiday_dates(y).items():
                wr.writerow([h, d])
    # walk-forward
    cache = os.path.join(HERE, "data", "cache_forecasts.pkl")
    res = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    o_idxs = [widx[ORIGIN0] + H * k for k in range(NORIG)]
    tasks = [(s, o, mat[s], start[s], weeks) for s in picked for o in o_idxs if (s, o) not in res]
    print(len(tasks), "tasks to run", flush=True)
    warnings.filterwarnings("ignore")
    if tasks:
        with Pool(3) as p:
            for n, (s, o, out) in enumerate(p.imap_unordered(one_task, tasks, chunksize=4)):
                res[(s, o)] = out
                if n % 100 == 0:
                    print(n, flush=True)
                if n % 400 == 399:
                    pickle.dump(res, open(cache, "wb"))
        pickle.dump(res, open(cache, "wb"))
    rows = []
    for s in picked:
        for o in o_idxs:
            out = dict(res[(s, o)]); out.update(simple_models(mat[s], o, start[s], weeks))
            for j in range(H):
                rows.append([s, weeks[o], weeks[o + j], round(float(mat[s][o + j]), 2)] + [round(float(out[m][j]), 6) for m in MODELS])
    fc = pd.DataFrame(rows, columns=["store_no", "origin", "week", "actual"] + MODELS)
    fc.to_csv(os.path.join(R, "forecasts.csv"), index=False)
    score(fc, size, audit)


def hol_flags(wk):
    d = {}
    for h in HOLS:
        d[h] = np.array([any(w in HOLSET[c] for c in HOLCOLS if c[0] == h) for w in wk])
    return d


def period(w):
    if w < BREAK0:
        return "before the break"
    if w <= BREAK1:
        return "the break"
    if w <= date(2021, 6, 7):
        return "the year after"
    return "later"


def score(fc, size, audit):
    fc = fc.copy()
    fc["week"] = pd.to_datetime(fc["week"]).dt.date
    fc["origin"] = pd.to_datetime(fc["origin"]).dt.date
    for m in MODELS:
        fc[m] = fc[m].clip(lower=0)
    fc["size"] = fc["store_no"].map(size)
    fc["year"] = [o.year for o in fc["origin"]]
    fc["period"] = [period(w) for w in fc["week"]]
    fh = hol_flags(list(fc["week"]))
    fc["hol_any"] = np.any(np.column_stack(list(fh.values())), axis=1)
    fc["block"] = [(o - ORIGIN0).days // 91 for o in fc["origin"]]
    acc = []

    def add(cut, level, d, total13=True):
        a = d["actual"].values
        for m in MODELS:
            f = d[m].values
            sw_ = [wape(g[m].values, g["actual"].values) for _, g in d.groupby("store_no") if g["actual"].sum() > 0]
            t13 = ""
            if total13:
                g = d.groupby(["store_no", "block"])[["actual", m]].sum()
                t13 = float(np.abs(g[m] - g["actual"]).sum() / g["actual"].sum())
            acc.append([cut, level, m, len(d), wape(f, a), float((f - a).sum() / a.sum()), float(np.mean(sw_)), t13])

    add("all", "all", fc)
    for s in ("large", "medium", "small"):
        add("size", s, fc[fc["size"] == s])
    for y in sorted(fc["year"].unique()):
        add("year", str(y), fc[fc["year"] == y])
    add("holiday", "any holiday week", fc[fc["hol_any"]], False)
    add("holiday", "no holiday week", fc[~fc["hol_any"]], False)
    for h in HOLS:
        add("holiday", h, fc[fh[h]], False)
    for p in ("before the break", "the break", "the year after", "later"):
        add("period", p, fc[fc["period"] == p], False)
    pd.DataFrame(acc, columns=["cut", "level", "model", "n", "wape", "bias", "store_wape", "wape_13wk_total"]).to_csv(os.path.join(R, "accuracy.csv"), index=False)
    # head to head by store
    sw_all = {m: {s: wape(g[m].values, g["actual"].values) for s, g in fc.groupby("store_no")} for m in MODELS}
    h2h = []
    for a, b in (("prophet_hol", "snaive"), ("reg_hol", "snaive"), ("prophet", "snaive"), ("prophet_hol", "reg_hol"), ("prophet_hol", "prophet"), ("reg_hol", "reg_cal"), ("prophet_hol", "prophet_hol_nomask")):
        wins = sum(sw_all[a][s] < sw_all[b][s] for s in sw_all[a]); n = len(sw_all[a])
        k = max(wins, n - wins); p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)
        h2h.append([a, b, wins, n, p])
    pd.DataFrame(h2h, columns=["model_a", "model_b", "stores_a_better", "stores", "sign_test_p"]).to_csv(os.path.join(R, "h2h.csv"), index=False)
    # holiday effects from the regression with holidays fitted on all weeks (the break left out)
    sw, sm, weeks = load()
    stores = list(size)
    pk = sw[sw["store_no"].isin(stores)]
    W = len(weeks); widx = {w: i for i, w in enumerate(weeks)}
    mat = {s: np.zeros(W) for s in stores}
    for s, w, d in zip(pk["store_no"], pk["week"], pk["dollars"]):
        mat[s][widx[w.date()]] += d
    X, names = features(weeks)
    eff = {c: [] for c in HOLCOLS}
    ok = [i for i, w in enumerate(weeks) if not in_break(w)]
    for s in stores:
        y = mat[s]; st = int(np.nonzero(y)[0][0]); ti = [i for i in ok if i >= st]
        b = np.linalg.lstsq(X[ti], y[ti], rcond=None)[0]
        base = y[ti].mean()
        for j, c in enumerate(HOLCOLS):
            eff[c].append(b[2 + 2 * KF + j] / base)
    rows = []
    for c in HOLCOLS:
        v = np.array(eff[c])
        rows.append([c[0], c[1], float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v))), float((v > 0).mean()), len(v)])
    pd.DataFrame(rows, columns=["holiday", "window", "mean_effect", "se", "share_positive", "stores"]).to_csv(os.path.join(R, "holiday_effects.csv"), index=False)
    # summary
    chk = pd.DataFrame(audit, columns=["check", "value"])
    chk.to_csv(os.path.join(R, "audit.csv"), index=False)
    print(chk.to_string())
    print(pd.read_csv(os.path.join(R, "accuracy.csv")).query("cut in ['all','size']").pivot_table(index=["cut", "level"], columns="model", values="wape").round(3))


if __name__ == "__main__":
    main()
