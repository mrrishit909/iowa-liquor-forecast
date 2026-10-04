"""Step 5: the project's check. Recompute with different code, in plain Python (csv, zipfile, math and loops: no pandas, numpy, scipy or DuckDB), and compare with results/:

    ./venv/bin/python check.py        (about 5 to 10 minutes)

1. Spot recount of the aggregation: 2012 and 2025 are read again from the raw zips, repeated rows removed, and every store-week, store-month and daily
   row of that year, and the year's line of year_audit.csv, is compared with data/agg/.
2. The audit, the store choice (eligibility, ranks, size classes), the holiday calendar (Gauss's Easter rule instead of the anonymous one used in
   analyze.py), yearly.csv.
3. The seasonal naive and both regressions, refitted for every store and origin by normal equations solved by Gauss-Jordan elimination (the three of
   them are the benchmarks, so they are hand-coded here), against the forecasts stored in results/forecasts.csv; the actuals against store_week.csv.
   The three Prophet columns cannot be rebuilt without the library: they are taken as stored, every score of them is recomputed, and for origins up to the end of the break
   prophet_hol_nomask must equal prophet_hol (the same fit). verify_prophet.py refits 16 (store, origin) pairs with the library as a reproducibility check.
4. Every row of accuracy.csv (error by model, size, year, holiday, period), h2h.csv (store-by-store wins and the sign test) and holiday_effects.csv
   (the regression fitted on all weeks, per store) from the stored forecasts and the weekly aggregates.
Stored forecasts carry 6 decimals, so the regression forecasts are compared to within 2e-6 + 1e-6 relative; every other comparison is at 1e-8 relative.
"""
import csv
import math
import os
import zipfile
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
ORIGIN0, H, NORIG, KF = date(2018, 1, 1), 13, 32, 10
FIRST, LASTMON = date(2012, 1, 2), date(2025, 12, 22)
B0, B1 = date(2020, 3, 16), date(2020, 6, 1)
HOLS = ["new_year", "super_bowl", "st_patrick", "easter", "memorial", "july4", "labor", "thanksgiving", "christmas"]
MODELS = ["snaive", "reg_cal", "reg_hol", "prophet", "prophet_hol", "prophet_hol_nomask"]
n_ok = 0


def same(label, got, want, rel=1e-8, absol=1e-9):
    global n_ok
    n_ok += 1
    want = float(want)
    assert abs(got - want) <= rel * abs(want) + absol, f"{label}: recount {got} != results {want}"


def exact(label, got, want):
    global n_ok
    n_ok += 1
    assert str(got) == str(want), f"{label}: recount {got} != results {want}"


def table(path):
    return list(csv.DictReader(open(path)))


def mon(d):
    return d - timedelta(days=d.weekday())


# ---------------------------------------------------------------- calendar
def easter_gauss(y):  # Gauss's rule for 1900-2099
    a, b, c = y % 19, y % 4, y % 7
    d = (19 * a + 24) % 30
    e = (2 * b + 4 * c + 6 * d + 5) % 7
    n = 22 + d + e
    if n <= 31:
        return date(y, 3, n)
    day = n - 31
    if day == 26:
        day = 19
    elif day == 25 and d == 28 and e == 6 and a > 10:
        day = 18
    return date(y, 4, day)


def weekdays_of(y, m, wd):
    d, out = date(y, m, 1), []
    while d.month == m:
        if d.weekday() == wd:
            out.append(d)
        d += timedelta(days=1)
    return out


def holidays_of(y):
    return {"new_year": date(y, 1, 1), "super_bowl": weekdays_of(y, 2, 6)[0 if y <= 2021 else 1], "st_patrick": date(y, 3, 17), "easter": easter_gauss(y),
            "memorial": weekdays_of(y, 5, 0)[-1], "july4": date(y, 7, 4), "labor": weekdays_of(y, 9, 0)[0], "thanksgiving": weekdays_of(y, 11, 3)[3], "christmas": date(y, 12, 25)}


HCOLS = [(h, w) for h in HOLS for w in ("before", "of") if not (h == "new_year" and w == "before")]
HSET = {c: set() for c in HCOLS}
for yy in range(2011, 2027):
    for h, d in holidays_of(yy).items():
        HSET[(h, "of")].add(mon(d))
        if (h, "before") in HSET:
            HSET[(h, "before")].add(mon(d) - timedelta(days=7))


# ---------------------------------------------------------------- linear algebra
def solve(a, b):
    """Solve a x = b by Gauss-Jordan elimination with partial pivoting."""
    n = len(a)
    m = [a[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        piv = m[c][c]
        assert abs(piv) > 1e-12, "singular"
        m[c] = [v / piv for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0.0:
                f = m[r][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] for i in range(n)]


NF = 2 + 2 * KF
NC = NF + len(HCOLS)


def row_of(w):
    """Dense part (const, trend, Fourier) and the list of active holiday columns of the week starting w."""
    t = (w - FIRST).days / 365.25
    x = [1.0, t / 10]
    for k in range(1, KF + 1):
        x += [math.sin(2 * math.pi * k * t), math.cos(2 * math.pi * k * t)]
    return x, [NF + j for j, c in enumerate(HCOLS) if w in HSET[c]]


class Acc:
    """Running X'X and X'y over a growing set of rows (upper triangle in a full square)."""

    def __init__(self):
        self.xtx = [[0.0] * NC for _ in range(NC)]
        self.xty = [0.0] * NC

    def add(self, x, hs, y):
        idx = list(range(NF)) + hs
        val = x + [1.0] * len(hs)
        xtx, xty = self.xtx, self.xty
        for a, ia in enumerate(idx):
            va = val[a]
            if va == 0.0:
                continue
            xty[ia] += va * y
            ra = xtx[ia]
            for b in range(a, len(idx)):
                ra[idx[b]] += va * val[b]


def fit(acc, cols):
    """Coefficients on the columns of `cols` (those with no weight in training are dropped), as {column: value}."""
    keep = [j for j in cols if acc.xtx[min(j, j)][j] > 0]
    a = [[acc.xtx[min(i, j)][max(i, j)] for j in keep] for i in keep]
    b = solve(a, [acc.xty[j] for j in keep])
    return dict(zip(keep, b))


def predict(coef, x, hs):
    full = {j: v for j, v in enumerate(x)}
    for j in hs:
        full[j] = 1.0
    return sum(v * full.get(j, 0.0) for j, v in coef.items())


# ---------------------------------------------------------------- 1. raw recount
def recount_year(y):
    z = zipfile.ZipFile(D / "raw" / f"liquor_{y}.zip")
    want = ("invoice_id", "ordered_on", "store_no", "store_city", "county_name", "item_no", "im_desc", "category_name", "bottle_volume_ml", "pack", "sales_bottles", "sales_dollars")
    seen, ids = set(), set()
    raw = le0 = nb = 0
    tot = 0.0
    sw, sm, dd = {}, {}, {}
    for name in sorted(z.namelist()):
        with z.open(name) as f:
            rd = csv.reader((ln.decode("utf-8") for ln in f))
            head = next(rd)
            ix = [head.index(c) for c in want]
            for r in rd:
                raw += 1
                v = [r[i] for i in ix]
                k = hash("\x1f".join(v))
                if k in seen:
                    continue
                seen.add(k)
                ids.add(v[0])
                d = date.fromisoformat(v[1]); s, item = v[2].strip(), v[5].strip()
                try:
                    bt = float(v[10])
                except ValueError:
                    bt = 0.0
                try:
                    dl = float(v[11])
                except ValueError:
                    dl = 0.0
                le0 += dl <= 0; nb += bt <= 0; tot += dl
                for dic, key in ((sw, (s, mon(d))), (sm, (s, f"{d.year}-{d.month:02d}"))):
                    e = dic.setdefault(key, [0.0, 0.0, 0, set()])
                    e[0] += dl; e[1] += bt; e[2] += 1; e[3].add(d)
                e = dd.setdefault(d, [0.0, 0.0, 0, set()])
                e[0] += dl; e[1] += bt; e[2] += 1; e[3].add(s)
    return dict(raw=raw, lines=len(seen), ids=len(ids), le0=le0, nb=nb, total=tot, sw=sw, sm=sm, dd=dd)


def check_aggregation():
    ya = {int(r["year"]): r for r in table(D / "agg" / "year_audit.csv")}
    swr = {}
    for r in csv.DictReader(open(D / "agg" / "store_week.csv")):
        swr[(r["store_no"], date.fromisoformat(r["week"]))] = r
    smr = {(r["store_no"], r["month"]): r for r in csv.DictReader(open(D / "agg" / "store_month.csv"))}
    ddr = {date.fromisoformat(r["date"]): r for r in csv.DictReader(open(D / "agg" / "daily_total.csv"))}
    for y in (2012, 2025):
        c = recount_year(y)
        a = ya[y]
        same(f"{y} raw lines", c["raw"], a["raw_lines"]); same(f"{y} lines", c["lines"], a["lines"]); same(f"{y} ids", c["ids"], a["distinct_invoice_ids"])
        same(f"{y} le0", c["le0"], a["dollars_le0"]); same(f"{y} bottles le0", c["nb"], a["bottles_le0"]); same(f"{y} dollars", c["total"], a["dollars"], 1e-9)
        end = date(y, 12, 31)
        keys = {k for k in swr if k[1].year == y and k[1] + timedelta(days=6) <= end and k[1] >= date(y, 1, 1)}
        want_keys = {k for k in c["sw"] if k[1] + timedelta(days=6) <= end and k[1] >= date(y, 1, 1)}
        assert keys == want_keys, f"{y}: store-week keys differ"
        for k in keys:
            e, r = c["sw"][k], swr[k]
            same("sw dollars", e[0], r["dollars"], 1e-9, 1e-6); same("sw bottles", e[1], r["bottles"]); same("sw lines", e[2], r["lines"]); same("sw days", len(e[3]), r["order_days"])
        mk = {k for k in smr if k[1].startswith(str(y))}
        assert mk == set(c["sm"]), f"{y}: store-month keys differ"
        for k, e in c["sm"].items():
            r = smr[k]
            same("sm dollars", e[0], r["dollars"], 1e-9, 1e-6); same("sm bottles", e[1], r["bottles"]); same("sm lines", e[2], r["lines"]); same("sm days", len(e[3]), r["order_days"])
        dk = {k for k in ddr if k.year == y}
        assert dk == set(c["dd"]), f"{y}: dates differ"
        for k, e in c["dd"].items():
            r = ddr[k]
            same("day dollars", e[0], r["dollars"], 1e-9, 1e-6); same("day lines", e[2], r["lines"]); same("day stores", len(e[3]), r["stores"])
        del c


# ---------------------------------------------------------------- 2. audit, stores, calendar
def load_weeks():
    weeks = [FIRST + timedelta(days=7 * i) for i in range((LASTMON - FIRST).days // 7 + 1)]
    widx = {w: i for i, w in enumerate(weeks)}
    allw = {}
    tot2018 = 0.0
    for r in csv.DictReader(open(D / "agg" / "store_week.csv")):
        w = date.fromisoformat(r["week"])
        if w > LASTMON:
            continue
        allw[(int(r["store_no"]), w)] = float(r["dollars"])
        if w >= ORIGIN0:
            tot2018 += float(r["dollars"])
    return weeks, widx, allw, tot2018


def main():
    if not os.environ.get("CHECK_FAST"):  # CHECK_FAST=1 skips step 1 (about 2 minutes) while developing
        check_aggregation()
    weeks, widx, allw, tot2018 = load_weeks()
    W = len(weeks)
    # --- audit
    ya = table(D / "agg" / "year_audit.csv")
    A = {r["check"]: r["value"] for r in table(R / "audit.csv")}
    sm = {}
    for r in csv.DictReader(open(D / "agg" / "store_month.csv")):
        sm.setdefault(int(r["store_no"]), {})[r["month"]] = float(r["dollars"])
    exact("raw lines", sum(int(r["raw_lines"]) for r in ya), A["raw lines in the files, 2012-2025"])
    exact("lines", sum(int(r["lines"]) for r in ya), A["lines left after removing repeated whole rows"])
    exact("ids", sum(int(r["distinct_invoice_ids"]) for r in ya), A["distinct invoice ids (in 2025 an id covers several lines)"])
    exact("le0", sum(int(r["dollars_le0"]) for r in ya), A["lines with dollars <= 0 (returns and credits, kept in the sums)"])
    exact("off year", sum(int(r["rows_off_year"]) for r in ya), A["lines dated outside their year's file"])
    exact("no store", sum(int(r["no_store_or_item"]) for r in ya), A["lines with no store or item number"])
    same("total dollars", sum(float(r["dollars"]) for r in ya), A["total dollars, 2012-2025"], 1e-9, 0.01)
    exact("first", min(r["first_date"] for r in ya), A["first order date"]); exact("last", max(r["last_date"] for r in ya), A["last order date"])
    exact("stores ever", len(sm), A["stores that ever bought"])
    months = [f"{y}-{m:02d}" for y in range(2014, 2026) for m in range(1, 13)]
    elig = [s for s, ms in sm.items() if all(ms.get(m, 0) > 0 for m in months)]
    exact("eligible", len(elig), A["stores active every month 2014-2025 (eligible)"])
    early = {s: sum(v for m, v in sm[s].items() if "2014-01" <= m <= "2016-12") for s in elig}
    rank = sorted(elig, key=lambda s: (-round(early[s], 2), s))
    picked = [rank[round(i * (len(rank) - 1) / 59)] for i in range(60)]
    size = {s: ("large" if i < 20 else "medium" if i < 40 else "small") for i, s in enumerate(picked)}
    st = table(R / "stores.csv")
    assert [int(r["store_no"]) for r in st] == picked, "picked stores differ"
    exact("picked", len(picked), A["stores picked"])
    mat = {s: [allw.get((s, w), 0.0) for w in weeks] for s in picked}
    start = {s: next(i for i, v in enumerate(mat[s]) if v != 0) for s in picked}
    o0 = widx[ORIGIN0]
    for r in st:
        s = int(r["store_no"]); seg = mat[s][o0:o0 + NORIG * H]
        exact("size", size[s], r["size"]); same("early", early[s], r["sales_2014_2016"], 1e-9, 0.01); same("test sales", sum(seg), r["sales_test_weeks"], 1e-9, 0.01)
        exact("first week", weeks[start[s]], r["first_week"]); same("zero share", sum(v == 0 for v in seg) / len(seg), r["zero_week_share"], 1e-6, 1e-6)
    exact("weeks", W, A["weeks used"]); exact("origins", NORIG, A["test origins"]); exact("test weeks", NORIG * H, A["test weeks per store"])
    same("zero share all", sum(sum(v == 0 for v in mat[s][o0:o0 + NORIG * H]) for s in picked) / (60 * NORIG * H), A["share of store-weeks with no purchase, test weeks, picked stores"], 1e-6, 1e-6)
    same("share of sales", sum(sum(mat[s][o0:]) for s in picked) / tot2018, A["sales of the 60 stores as a share of all stores, 2018-2025"], 1e-6, 1e-6)
    last = sum(float(r["dollars"]) for r in csv.DictReader(open(D / "agg" / "daily_total.csv")) if r["date"] >= "2025-12-29")
    same("partial week", last, A["dollars in the dropped partial last week (29-31 Dec 2025)"], 1e-9, 0.01)
    # --- holidays
    hol = {}
    for r in table(R / "holidays.csv"):
        hol.setdefault(r["holiday"], {})[int(r["date"][:4])] = r["date"]
    for y in range(2012, 2026):
        for h, d in holidays_of(y).items():
            exact(f"{h} {y}", d, hol[h][y])
    # --- yearly
    for r in table(R / "yearly.csv"):
        y = int(r["year"]); a = next(q for q in ya if int(q["year"]) == y)
        exact("y raw", a["raw_lines"], r["raw_lines"]); exact("y lines", a["lines"], r["lines"]); same("y dollars", float(a["dollars"]), r["dollars"], 1e-9, 0.01)
        exact("y active", sum(1 for s in sm if any(m.startswith(str(y)) and v > 0 for m, v in sm[s].items())), r["active_stores"])
        same("y picked", sum(mat[s][i] for s in picked for i, w in enumerate(weeks) if w.year == y), r["picked_dollars"], 1e-9, 0.01)
    # ---------------------------------------------------------------- 3. forecasts
    fcs = list(csv.DictReader(open(R / "forecasts.csv")))
    stored = {}
    for r in fcs:
        stored[(int(r["store_no"]), date.fromisoformat(r["origin"]), date.fromisoformat(r["week"]))] = r
    exact("forecast rows", len(fcs), 60 * NORIG * H)
    for r in fcs:  # structural identity of the design: before the break ends nothing is left out, so the two Prophet variants are the same fit
        if date.fromisoformat(r["origin"]) <= B1:
            exact("nomask identity", r["prophet_hol_nomask"], r["prophet_hol"])
    feat = [row_of(w) for w in weeks]
    for s in picked:
        acc_all, acc_nb = Acc(), Acc()
        added = start[s]
        for k in range(NORIG):
            o = o0 + H * k
            for i in range(added, o):
                x, hs = feat[i]
                acc_all.add(x, hs, mat[s][i])
                if not (B0 <= weeks[i] <= B1):
                    acc_nb.add(x, hs, mat[s][i])
            added = o
            acc = acc_nb if weeks[o] > B1 else acc_all
            c_cal, c_hol = fit(acc, list(range(NF))), fit(acc, list(range(NC)))
            for j in range(H):
                wk = weeks[o + j]
                r = stored[(s, weeks[o], wk)]
                same("actual", mat[s][o + j], r["actual"], 1e-9, 0.006)
                kk = o + j - 52
                if B0 <= weeks[kk] <= B1:
                    kk -= 52
                same("snaive", mat[s][kk], r["snaive"], 1e-9, 0.006)
                x, hs = feat[o + j]
                same("reg_cal", predict(c_cal, x, []), r["reg_cal"], 1e-6, 2e-6)
                same("reg_hol", predict(c_hol, x, hs), r["reg_hol"], 1e-6, 2e-6)
    # ---------------------------------------------------------------- 4. scores from the stored forecasts
    rows = []
    for r in fcs:
        s, o, w = int(r["store_no"]), date.fromisoformat(r["origin"]), date.fromisoformat(r["week"])
        rows.append(dict(s=s, o=o, w=w, a=float(r["actual"]), f={m: max(float(r[m]), 0.0) for m in MODELS}))

    def per(w):
        return "before the break" if w < B0 else "the break" if w <= B1 else "the year after" if w <= date(2021, 6, 7) else "later"

    def holk(w, h):
        return any(w in HSET[c] for c in HCOLS if c[0] == h)
    for q in rows:
        q["year"] = q["o"].year; q["size"] = size[q["s"]]; q["per"] = per(q["w"]); q["hany"] = any(q["w"] in HSET[c] for c in HCOLS)
        q["block"] = (q["o"] - ORIGIN0).days // 91; q["hol"] = {h: holk(q["w"], h) for h in HOLS}

    def cut_rows(cut, level):
        if cut == "all":
            return rows
        if cut == "size":
            return [q for q in rows if q["size"] == level]
        if cut == "year":
            return [q for q in rows if str(q["year"]) == level]
        if cut == "period":
            return [q for q in rows if q["per"] == level]
        if level == "any holiday week":
            return [q for q in rows if q["hany"]]
        if level == "no holiday week":
            return [q for q in rows if not q["hany"]]
        return [q for q in rows if q["hol"][level]]

    def wape(sub, m):
        return sum(abs(q["f"][m] - q["a"]) for q in sub) / sum(q["a"] for q in sub)
    for r in table(R / "accuracy.csv"):
        sub, m = cut_rows(r["cut"], r["level"]), r["model"]
        exact("n", len(sub), r["n"])
        same(f"wape {r['cut']} {r['level']} {m}", wape(sub, m), r["wape"], 1e-9)
        same("bias", sum(q["f"][m] - q["a"] for q in sub) / sum(q["a"] for q in sub), r["bias"], 1e-9, 1e-12)
        by = {}
        for q in sub:
            by.setdefault(q["s"], []).append(q)
        sw_ = [wape(v, m) for v in by.values() if sum(q["a"] for q in v) > 0]
        same("store wape", sum(sw_) / len(sw_), r["store_wape"], 1e-9)
        if r["wape_13wk_total"] != "":
            g = {}
            for q in sub:
                e = g.setdefault((q["s"], q["block"]), [0.0, 0.0]); e[0] += q["a"]; e[1] += q["f"][m]
            same("13wk total", sum(abs(e[1] - e[0]) for e in g.values()) / sum(e[0] for e in g.values()), r["wape_13wk_total"], 1e-9)
        else:
            assert r["cut"] in ("holiday", "period")
    sw_all = {m: {} for m in MODELS}
    for m in MODELS:
        by = {}
        for q in rows:
            by.setdefault(q["s"], []).append(q)
        sw_all[m] = {s: wape(v, m) for s, v in by.items()}
    for r in table(R / "h2h.csv"):
        a, b = r["model_a"], r["model_b"]
        wins = sum(sw_all[a][s] < sw_all[b][s] for s in sw_all[a]); n = len(sw_all[a])
        k = max(wins, n - wins); p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)
        exact("wins", wins, r["stores_a_better"]); exact("stores", n, r["stores"]); same("sign p", p, r["sign_test_p"], 1e-9, 1e-30)
    # holiday effects: per-store regression with holidays on all non-break weeks
    eff = {c: [] for c in HCOLS}
    for s in picked:
        acc = Acc(); base = []
        for i in range(start[s], W):
            if B0 <= weeks[i] <= B1:
                continue
            acc.add(feat[i][0], feat[i][1], mat[s][i]); base.append(mat[s][i])
        coef = fit(acc, list(range(NC))); mean = sum(base) / len(base)
        for j, c in enumerate(HCOLS):
            eff[c].append(coef[NF + j] / mean)
    for r in table(R / "holiday_effects.csv"):
        v = eff[(r["holiday"], r["window"])]; m = sum(v) / len(v)
        same("effect", m, r["mean_effect"], 1e-6, 1e-9); same("se", math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) / math.sqrt(len(v)), r["se"], 1e-6, 1e-9)
        same("share positive", sum(x > 0 for x in v) / len(v), r["share_positive"]); exact("stores", len(v), r["stores"])
    print(f"check.py: {n_ok} recomputed numbers agree with results/ (raw spot recount of 2012 and 2025, benchmarks refitted by hand, all scores recounted)")


if __name__ == "__main__":
    main()
