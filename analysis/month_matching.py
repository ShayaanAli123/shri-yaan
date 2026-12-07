"""Month matching on the UCI Household Power data.

Question: if we learn what a typical day looks like in each month from 2007-2009,
can we tell which month an unlabeled day (or 7-day average) from 2010 came from?

Run from the repo root:  python analysis/month_matching.py
Writes figures to figures/ and prints the results tables.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DATA = "data/household_power_consumption.txt.gz"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASON = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}  # winter, spring, summer, autumn
HOURS = list(range(24))
RATIO = 0.85  # "can't tell" if best distance > RATIO * second-best distance

# ---------------------------------------------------------------- load + clean
df = pd.read_csv(DATA, sep=";", na_values="?", usecols=["Date", "Time", "Global_active_power"], low_memory=False)
df["t"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
power = df.set_index("t")["Global_active_power"].astype(float)  # kW, one value per minute, NaN = missing

hourly = power.resample("h").mean()
H = hourly.to_frame("p")
H["date"] = H.index.normalize()
H["hr"] = H.index.hour
days = H.pivot(index="date", columns="hr", values="p").reindex(columns=HOURS)   # one row per day, 24 hourly averages
days = days[days.isna().sum(axis=1) <= 4]                                        # drop days with more than 4 missing hours
days = days.apply(lambda r: r.fillna(r.mean()), axis=1)                          # fill the few remaining gaps with that day's own mean
days["y"] = days.index.year
days["m"] = days.index.month

# 7-day samples: rolling windows of 7 consecutive days that all fall inside one month
rows = []
idx = days.index
for i in range(len(idx) - 6):
    w = idx[i:i + 7]
    if (w[-1] - w[0]).days == 6 and w[0].month == w[-1].month and w[0].year == w[-1].year:
        rows.append((days.loc[w, HOURS].values.mean(0), w[0].year, w[0].month))
weeks = {"X": np.stack([r[0] for r in rows]), "y": np.array([r[1] for r in rows]), "m": np.array([r[2] for r in rows])}
daily = {"X": days[HOURS].values, "y": days["y"].values, "m": days["m"].values}


# ---------------------------------------------------------------- method
def templates(X, m):
    """12 x 24 array: the average day for each month."""
    return np.array([X[m == k].mean(0) for k in range(1, 13)])


def sqdist(X, P):
    return ((X[:, None, :] - P[None]) ** 2).sum(2)


def far_threshold(X, m, y):
    """'Too far from every month' cutoff, learned from training years only (leave-one-year-out)."""
    d = []
    for yy in np.unique(y):
        P = templates(X[y != yy], m[y != yy])
        dd = sqdist(X[y == yy], P)
        d += list(dd[np.arange(len(dd)), m[y == yy] - 1])
    return np.percentile(d, 90)


def evaluate(S, train, test):
    X, m, y = S["X"], S["m"], S["y"]
    P = templates(X[train], m[train])
    thr = far_threshold(X[train], m[train], y[train])
    d = sqdist(X[test], P)
    o = np.sort(d, 1)
    pred = d.argmin(1) + 1
    true = m[test]
    gap = np.abs(pred - true)
    exact = pred == true
    within1 = (gap <= 1) | (gap == 11)
    season = np.array([SEASON[a] == SEASON[b] for a, b in zip(pred, true)])
    unsure = (o[:, 0] > thr) | (o[:, 0] / o[:, 1] > RATIO)
    answered = ~unsure
    return dict(n=len(true), exact=exact.mean(), within1=within1.mean(), season=season.mean(),
                coverage=answered.mean(),
                acc_answered=(exact & answered).sum() / max(answered.sum(), 1),
                correct=(exact & answered).mean(), wrong=(~exact & answered).mean(), cant=unsure.mean(),
                pred=pred, true=true)


# ---------------------------------------------------------------- results
results = {}
print("RANDOM GUESSING: exact 8.3%, within one month 25.0%, season 25.0%\n")
print("Train 2007-2009, test 2010")
print(f"{'unit':14s}{'n':>5s}{'exact':>8s}{'within1':>9s}{'season':>8s}{'answered':>10s}{'acc|answered':>14s}")
for name, S in [("single day", daily), ("7-day average", weeks)]:
    r = evaluate(S, (S["y"] >= 2007) & (S["y"] <= 2009), S["y"] == 2010)
    results[name] = r
    print(f"{name:14s}{r['n']:5d}{r['exact']:8.1%}{r['within1']:9.1%}{r['season']:8.1%}{r['coverage']:10.1%}{r['acc_answered']:14.1%}")

print("\nLeave-one-year-out (hold out each year, train on the other three), pooled")
print(f"{'unit':14s}{'n':>6s}{'exact':>8s}{'within1':>9s}{'season':>8s}{'answered':>10s}{'acc|answered':>14s}")
pooled = {}
for name, S in [("single day", daily), ("7-day average", weeks)]:
    parts = [evaluate(S, (S["y"] >= 2007) & (S["y"] != yy), S["y"] == yy) for yy in [2007, 2008, 2009, 2010]]
    N = sum(p["n"] for p in parts)
    avg = lambda k: sum(p[k] * p["n"] for p in parts) / N
    ans = sum(p["coverage"] * p["n"] for p in parts)
    pooled[name] = dict(correct=avg("correct"), wrong=avg("wrong"), cant=avg("cant"))
    print(f"{name:14s}{N:6d}{avg('exact'):8.1%}{avg('within1'):9.1%}{avg('season'):8.1%}{avg('coverage'):10.1%}"
          f"{sum(p['acc_answered'] * p['coverage'] * p['n'] for p in parts) / ans:14.1%}")

print("\nConfusion matrix, single days, 2010 (rows = true month, columns = guess)")
r = results["single day"]
print(pd.crosstab(pd.Series(r["true"], name="true"), pd.Series(r["pred"], name="pred")).to_string())

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
col = {2007: "#4c78a8", 2008: "#e45756", 2009: "#54a24b", 2010: "#f58518"}
mon = power.resample("MS").mean()
daily_mean = power.resample("D").mean()

# Figure 1: monthly average, one line per year
fig, ax = plt.subplots(figsize=(11, 6))
ax.axvspan(-0.5, 1.5, color="#dbe9f6", alpha=.6, lw=0)
ax.axvspan(10.5, 11.5, color="#dbe9f6", alpha=.6, lw=0)
ax.axvspan(5.5, 8.5, color="#fdecc8", alpha=.6, lw=0)
ax.text(0.5, 1.93, "Winter\n(heating, lighting)", ha="center", va="top", fontsize=9, color="#35546f")
ax.text(7, 1.93, "Summer\n(long days, holidays)", ha="center", va="top", fontsize=9, color="#8a6414")
for y in [2007, 2008, 2009, 2010]:
    v = mon[str(y)]
    ax.plot(v.index.month - 1, v.values, marker="o", lw=2.4 if y == 2008 else 1.8, color=col[y],
            label=str(y) + (" (to 26 Nov)" if y == 2010 else ""))
v06 = mon["2006-12"].values[0]
ax.plot([11], [v06], marker="o", color="#999", mfc="white")
ax.annotate("Dec 2006: partial month\n(data starts 16 Dec)", xy=(11, v06), xytext=(9.0, 1.86), fontsize=8.5,
            color="#555", arrowprops=dict(arrowstyle="->", color="#777"))
ax.annotate("Aug 2008: usage flat at ~0.19 kW from 6-30 Aug\nconsistent with the household being away\nfor ~3.5 weeks (fridge/standby only)",
            xy=(7, mon["2008-08"].values[0]), xytext=(2.3, 0.12), fontsize=9, color=col[2008],
            arrowprops=dict(arrowstyle="->", color=col[2008], lw=1.6), bbox=dict(boxstyle="round", fc="white", ec=col[2008]))
ax.annotate("Feb 2007: ~0.36 kW from 24 Feb - 3 Mar,\nlooks like a week away (only nudges\nthe month average down a little)",
            xy=(1, mon["2007-02"].values[0]), xytext=(2.6, 1.62), fontsize=8.5, color=col[2007],
            arrowprops=dict(arrowstyle="->", color=col[2007]), bbox=dict(boxstyle="round", fc="white", ec=col[2007]))
ax.set_xticks(range(12)); ax.set_xticklabels(MONTHS); ax.set_xlim(-0.5, 11.5); ax.set_ylim(0, 2.0)
ax.set_ylabel("Average global active power (kW)"); ax.set_xlabel("Month")
ax.set_title("Average household electricity use by month, one line per year\n"
             "High in winter, low in summer; the same shape repeats every year, with a few explainable dips")
ax.legend(loc="lower right", frameon=False, ncol=2)
fig.tight_layout(); fig.savefig("figures/fig1_monthly_average.png", dpi=160); plt.close(fig)

# Figure 2: daily series with unusually low stretches and data gaps
fig, ax = plt.subplots(figsize=(12, 5.2))
ax.plot(daily_mean.index, daily_mean.values, color="#555", lw=.7)
spans = [("2007-02-24", "2007-03-03", "Feb-Mar 2007\n~0.36 kW, 8 days", 3.1, 0),
         ("2008-02-25", "2008-02-28", "Feb 2008\n4 days", 3.1, 0),
         ("2008-08-06", "2008-08-30", "Aug 2008\n0.19 kW, 25 days", 3.1, 0),
         ("2009-08-02", "2009-08-05", "Aug 2009\n4 days", 2.75, 0),
         ("2010-07-29", "2010-07-31", "Jul 2010\n3 days", 3.3, 40)]
for a, b, t, ty, shift in spans:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    mid = a + (b - a) / 2
    ax.axvspan(a, b + pd.Timedelta(days=1), color="#e45756", alpha=.35, lw=0)
    ax.annotate(t, xy=(mid, 0.3), xytext=(mid - pd.Timedelta(days=shift), ty), ha="center", fontsize=8,
                color="#a02a2a", arrowprops=dict(arrowstyle="-", color="#a02a2a", lw=.8))
for a, b in [("2010-08-17", "2010-08-22"), ("2010-09-25", "2010-09-28")]:
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="#999", alpha=.4, lw=0)
ax.text(pd.Timestamp("2010-10-20"), 2.6, "grey: missing data\n(17-22 Aug,\n25-28 Sep 2010)", ha="center", fontsize=8, color="#444")
ax.set_ylim(0, 3.6); ax.set_ylabel("Daily average power (kW)"); ax.set_xlabel("Date")
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.set_title("Daily average electricity use, Dec 2006 - Nov 2010\nRed = unusually low stretches (consistent with being away); grey = missing data")
fig.tight_layout(); fig.savefig("figures/fig2_daily_flagged.png", dpi=160); plt.close(fig)

# Figure 3: the month templates for four months
tr = H[H.index.year.isin([2007, 2008, 2009])].copy()
tr["m"] = tr.index.month
prof = tr.groupby(["m", "hr"]).p.mean().unstack()
fig, ax = plt.subplots(figsize=(9, 5))
for m, c in [(1, "#2c5d8a"), (4, "#54a24b"), (7, "#f2a900"), (10, "#b5651d")]:
    ax.plot(HOURS, prof.loc[m].values, color=c, lw=2.2, label=MONTHS[m - 1])
ax.set_xlabel("Hour of day"); ax.set_ylabel("Average power (kW)"); ax.set_xticks(range(0, 24, 3))
ax.set_title('"Template" average day for four months (2007-2009)\n'
             "Summer is clearly lower; neighbouring months look much alike, which is why they get confused")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig("figures/fig3_month_templates.png", dpi=160); plt.close(fig)

# Figure 4: three accuracy levels and the can't-tell outcomes
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
lv = ["Exactly right", "Within 1 month", "Season right"]
w = 0.35
for i, (name, c) in enumerate([("single day", "#9ab6d6"), ("7-day average", "#2c5d8a")]):
    r = results[name]
    vals = [r["exact"], r["within1"], r["season"]]
    b = a1.bar(np.arange(3) + (i - .5) * w, vals, w, color=c, label=f"{name} (n={r['n']})")
    for x, v in zip(np.arange(3) + (i - .5) * w, vals):
        a1.text(x, v + .01, f"{v:.0%}", ha="center", fontsize=9)
a1.plot([-0.5, 0.5], [1 / 12] * 2, color="#c0392b", ls="--", lw=1.2)
a1.plot([0.5, 2.5], [0.25] * 2, color="#c0392b", ls="--", lw=1.2, label="Random guessing")
a1.set_xticks(range(3)); a1.set_xticklabels(lv); a1.set_ylim(0, 1); a1.set_ylabel("Share of 2010 test samples")
a1.set_title("How close is the guess? (train 2007-2009, test 2010)"); a1.legend(frameon=False, loc="upper left")
keys = [("single day", "Single day\n2010"), ("7-day average", "7-day avg\n2010")]
for i, (k, lab) in enumerate(keys):
    r = results[k]
    a2.bar(i, r["correct"], color="#2a7f62", label="Correct" if i == 0 else None)
    a2.bar(i, r["wrong"], bottom=r["correct"], color="#c0392b", label="Wrong" if i == 0 else None)
    a2.bar(i, r["cant"], bottom=r["correct"] + r["wrong"], color="#999", label="Can't tell" if i == 0 else None)
a2.set_xticks(range(2)); a2.set_xticklabels([k[1] for k in keys]); a2.set_ylim(0, 1)
a2.set_title("With a \"can't tell\" option"); a2.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(); fig.savefig("figures/fig4_results.png", dpi=160); plt.close(fig)
print("\nFigures written to figures/")
