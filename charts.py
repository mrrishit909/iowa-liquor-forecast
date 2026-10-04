"""Step 6: charts.   ./venv/bin/python charts.py -> charts/00_cover.png, 01_data.png, 02_models.png, 03_holidays.png, 04_size.png, 05_break.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY, GREEN = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96", "#3aa876"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
                     "axes.titlelocation": "left", "axes.titlepad": 12})
AC = pd.read_csv(R / "accuracy.csv"); YR = pd.read_csv(R / "yearly.csv"); HE = pd.read_csv(R / "holiday_effects.csv"); H2 = pd.read_csv(R / "h2h.csv")
FC = pd.read_csv(R / "forecasts.csv", parse_dates=["week"])
LAB = {"snaive": "seasonal naive", "reg_cal": "regression, calendar", "reg_hol": "regression + holidays", "prophet": "Prophet", "prophet_hol": "Prophet + holidays", "prophet_hol_nomask": "Prophet + holidays, break kept"}
COL = {"snaive": GRAY, "reg_cal": GREEN, "reg_hol": "#1f6f50", "prophet": BLUE, "prophet_hol": ORANGE, "prophet_hol_nomask": "#e8b04a"}
HN = {"new_year": "New Year", "super_bowl": "Super Bowl", "st_patrick": "St Patrick's", "easter": "Easter", "memorial": "Memorial Day", "july4": "July 4", "labor": "Labor Day", "thanksgiving": "Thanksgiving", "christmas": "Christmas"}


def a(cut, level, m, k="wape"):
    return float(AC[(AC["cut"] == cut) & (AC["level"] == level) & (AC["model"] == m)][k].iloc[0])


def save(fig, name):
    fig.tight_layout(); fig.savefig(HERE / "charts" / name, dpi=150); plt.close(fig)


def pct_axis(ax, which="y"):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g}%")
    (ax.yaxis if which == "y" else ax.xaxis).set_major_formatter(f)


def totals(ax, fs=9):
    g = FC.groupby("week")[["actual", "snaive", "prophet"]].sum().clip(lower=0)
    r = g.rolling(4, center=True).mean()
    ax.plot(r.index, r["actual"], color=INK, linewidth=1.8, label="actual")
    ax.plot(r.index, r["snaive"], color=ORANGE, linewidth=1.2, linestyle="--", label="seasonal naive")
    ax.plot(r.index, r["prophet"], color=BLUE, linewidth=1.6, label="Prophet")
    ax.axvspan(pd.Timestamp("2020-03-16"), pd.Timestamp("2020-06-01"), color="#3a3a3a", alpha=0.5, lw=0); ax.text(pd.Timestamp("2020-04-24"), 0.2e6, "spring\n2020", ha="center", fontsize=8, color=DIM)
    ax.set_ylim(0, None); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1e6:.1f}M")); ax.set_ylabel("60 stores, weekly purchases (4-week mean)")
    ax.legend(frameon=False, labelcolor=INK, fontsize=fs, loc="lower left", ncol=3)


def bars(ax, models, k="wape", ylim=None, fs=9):
    v = [a("all", "all", m, k) for m in models]; x = np.arange(len(models))
    ax.bar(x, v, color=[COL[m] for m in models], width=0.62)
    for xi, vi in zip(x, v):
        ax.text(xi, vi + 0.006, f"{100 * vi:.1f}%", ha="center", fontsize=fs, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([LAB[m].replace(", ", ",\n").replace(" + ", "\n+ ") for m in models], fontsize=7.8); ax.grid(axis="x", visible=False); pct_axis(ax)
    ax.set_ylim(0, ylim or max(v) * 1.18)


def data(axes):
    ax = axes[0]; x = np.arange(len(YR)); w = 0.4
    ax.bar(x - w / 2, YR["raw_lines"] / 1e6, width=w * 0.92, color=ORANGE, label="lines in the files"); ax.bar(x + w / 2, YR["lines"] / 1e6, width=w * 0.92, color=BLUE, label="after removing repeated rows")
    ax.set_xticks(x); ax.set_xticklabels([str(y)[2:] for y in YR["year"]], fontsize=9); ax.set_xlabel("year (20xx)"); ax.set_ylabel("million invoice lines"); ax.grid(axis="x", visible=False); ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left")
    ax.set_title("The files repeat rows from 2020", fontsize=12)
    ax = axes[1]; st = pd.read_csv(R / "stores.csv"); order = ["large", "medium", "small"]; z = [st[st["size"] == s]["zero_week_share"].mean() for s in order]
    ax.bar(range(3), z, color=BLUE, width=0.55)
    for i, v in enumerate(z):
        ax.text(i, v + 0.004, f"{100 * v:.1f}%", ha="center", fontsize=10, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(order); ax.set_ylabel("share of weeks with no purchase"); pct_axis(ax); ax.grid(axis="x", visible=False); ax.set_title("A store orders in lumps: weeks with nothing", fontsize=12)


def models(axes):
    ms = ["snaive", "reg_cal", "reg_hol", "prophet", "prophet_hol"]
    bars(axes[0], ms); axes[0].set_ylabel("error of a store's weekly purchases (WAPE)"); axes[0].set_title("A week at a time, 2018-2025", fontsize=12)
    bars(axes[1], ms, "wape_13wk_total"); axes[1].set_ylabel("error of a quarter's total (WAPE)"); axes[1].set_title("A quarter's total, per store", fontsize=12)


def holidays(axes):
    ax = axes[0]; x = np.arange(len(HN)); w = 0.4
    for dx, win, c, lab in ((-w / 2, "before", BLUE, "week before"), (w / 2, "of", ORANGE, "week of")):
        d = HE[HE["window"] == win].set_index("holiday").reindex(HN.keys())
        ax.bar(x + dx, d["mean_effect"], width=w * 0.92, color=c, label=lab, yerr=1.96 * d["se"], error_kw={"ecolor": INK, "elinewidth": 0.9, "capsize": 2})
    ax.axhline(0, color=DIM, linewidth=0.9); ax.set_xticks(x); ax.set_xticklabels(list(HN.values()), rotation=40, ha="right", fontsize=8.5); ax.grid(axis="x", visible=False); pct_axis(ax)
    ax.set_ylabel("purchases vs a normal week (+/-1.96 SE)"); ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower left"); ax.set_title("Stores buy ahead of the holiday", fontsize=12)
    ax = axes[1]; ms = ["snaive", "reg_cal", "reg_hol", "prophet", "prophet_hol"]; x = np.arange(2); w = 0.16
    for i, m in enumerate(ms):
        v = [a("holiday", "any holiday week", m), a("holiday", "no holiday week", m)]
        ax.bar(x + (i - 2) * w, v, width=w * 0.92, color=COL[m], label=LAB[m])
    ax.set_xticks(x); ax.set_xticklabels(["holiday weeks", "other weeks"]); pct_axis(ax); ax.set_ylabel("weekly error (WAPE)"); ax.grid(axis="x", visible=False); ax.set_ylim(0, 0.62)
    ax.legend(frameon=False, labelcolor=INK, fontsize=7.5, loc="upper right", ncol=2); ax.set_title("...but holiday terms do not forecast better", fontsize=12)


def size(axes):
    ax = axes[0]; ms = ["snaive", "reg_cal", "prophet", "prophet_hol"]; lv = ["large", "medium", "small"]; x = np.arange(3); w = 0.2
    for i, m in enumerate(ms):
        v = [a("size", s, m) for s in lv]; ax.bar(x + (i - 1.5) * w, v, width=w * 0.92, color=COL[m], label=LAB[m])
        for xi, vi in zip(x + (i - 1.5) * w, v):
            ax.text(xi, vi + 0.01, f"{100 * vi:.0f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["large (top 20)", "medium", "small (bottom 20)"]); pct_axis(ax); ax.set_ylabel("weekly error (WAPE)"); ax.grid(axis="x", visible=False); ax.set_ylim(0, 0.88); ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left")
    ax.set_title("Smaller stores are harder", fontsize=12)
    ax = axes[1]; pairs = [("prophet_hol", "snaive"), ("reg_hol", "snaive"), ("prophet_hol", "reg_hol"), ("prophet_hol", "prophet"), ("reg_hol", "reg_cal")]
    d = H2.set_index(["model_a", "model_b"]).loc[pairs]; y = np.arange(len(pairs))[::-1]
    ax.barh(y, d["stores_a_better"], color=BLUE, height=0.6); ax.axvline(30, color=DIM, linewidth=0.9, linestyle="--")
    for yi, v in zip(y, d["stores_a_better"]):
        ax.text(v + 1, yi, f"{int(v)}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([f"{LAB[p[0]]}\nvs {LAB[p[1]]}" for p in pairs], fontsize=7.8); ax.set_xlim(0, 66); ax.set_xlabel("stores (of 60) where the first is better"); ax.grid(axis="y", visible=False); ax.set_title("Store by store", fontsize=12)


def brk(axes):
    ax = axes[0]; ys = [str(y) for y in range(2018, 2026)]
    for m in ("snaive", "reg_cal", "prophet", "prophet_hol"):
        ax.plot(ys, [a("year", y, m) for y in ys], color=COL[m], linewidth=2.2, marker="o", markersize=4, label=LAB[m])
    ax.set_ylim(0, 0.6); pct_axis(ax); ax.set_ylabel("weekly error (WAPE)"); ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="lower right"); ax.set_title("2020 is the worst year for every model", fontsize=12)
    ax = axes[1]; ms = ["prophet_hol", "prophet_hol_nomask"]; ys2 = ["2020", "2021", "2022"]; x = np.arange(3); w = 0.36
    for i, m in enumerate(ms):
        v = [a("year", y, m, "wape_13wk_total") for y in ys2]; ax.bar(x + (i - 0.5) * w, v, width=w * 0.92, color=COL[m], label=LAB[m])
        for xi, vi in zip(x + (i - 0.5) * w, v):
            ax.text(xi, vi + 0.004, f"{100 * vi:.1f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(ys2); pct_axis(ax); ax.set_ylim(0, 0.3); ax.set_ylabel("error of a quarter's total (WAPE)"); ax.grid(axis="x", visible=False); ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper right")
    ax.set_title("Leaving the break out of training", fontsize=12)


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    fig = plt.figure(figsize=(14, 8)); g = fig.add_gridspec(1, 2, width_ratios=[1.25, 1]); ax1 = fig.add_subplot(g[0]); ax2 = fig.add_subplot(g[1])
    totals(ax1, 10); ax1.set_title("Sixty Iowa liquor stores, forecast 13 weeks at a time, 2018-2025", fontsize=14)
    ms = ["snaive", "reg_cal", "reg_hol", "prophet", "prophet_hol"]; bars(ax2, ms, fs=10); ax2.set_ylabel("error of a store's weekly purchases (WAPE)"); ax2.set_title("Error by method", fontsize=14)
    s, p, ph = a("all", "all", "snaive"), a("all", "all", "prophet"), a("all", "all", "prophet_hol")
    fig.suptitle(f"Prophet and a plain regression cut weekly forecast error from {100 * s:.1f}% to {100 * p:.1f}%; adding holidays makes it {100 * ph:.1f}%", x=0.01, ha="left", fontsize=20, color=INK, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE / "charts" / "00_cover.png", dpi=100); plt.close(fig)
    for name, fn, h in (("01_data.png", data, 3.9), ("02_models.png", models, 3.9), ("03_holidays.png", holidays, 4.3), ("04_size.png", size, 3.9), ("05_break.png", brk, 3.9)):
        fig, axes = plt.subplots(1, 2, figsize=(10, h)); fn(axes); save(fig, name)


if __name__ == "__main__":
    main()
