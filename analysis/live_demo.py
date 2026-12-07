"""Live known-answer test: paste some lines of the UCI txt file and get the closest month and season.

Three ways to use it:

  1. Paste into a terminal:   python analysis/live_demo.py        (paste the lines, then Ctrl-D)
  2. From a saved file:       python analysis/live_demo.py my_paste.txt
  3. In a notebook:           see notebooks/live_known_answer_test.ipynb (paste into one cell and run)

Pasted lines look like the original file:
    16/12/2006;17:24:00;4.216;0.418;234.840;18.400;0.000;1.000;17.000
Only the date, time, and Global_active_power (first three fields) are used. A header line is fine.
`?` or empty values count as missing. You can paste a few hours, one day, or many days.
"""
import os
import sys
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ parameters (shown in the output)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "household_power_consumption.txt.gz")
TRAIN_YEARS = [2007, 2008, 2009, 2010]   # years used to build the templates...
LEAVE_OUT_PASTED_YEAR = True             # ...except the year of the pasted data, so the test is always fair
MIN_VALID_MIN = 30                       # an hour counts only if at least 30 of its 60 minutes have data
MIN_HOURS = 6                            # need at least this many different hours of the day to decide
RATIO = 0.85                             # "can't tell" if best distance > RATIO x second-best distance
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASON_OF_MONTH = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                   6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]

_cache = {}


def _hourly_from_minutes(power):
    """Hourly mean of a per-minute series; NaN if fewer than MIN_VALID_MIN valid minutes."""
    g = power.resample("h")
    return g.mean().where(g.count() >= MIN_VALID_MIN)


def _load_training_hours():
    """Hourly table of the whole dataset (cached): columns p, year, month, hr."""
    if "hours" not in _cache:
        df = pd.read_csv(DATA, sep=";", na_values=["?", ""], usecols=["Date", "Time", "Global_active_power"], low_memory=False)
        t = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
        h = _hourly_from_minutes(pd.Series(df["Global_active_power"].astype(float).values, index=t))
        H = h.to_frame("p")
        H["year"], H["month"], H["hr"] = H.index.year, H.index.month, H.index.hour
        _cache["hours"] = H.dropna()
    return _cache["hours"]


def build_templates(exclude_year=None):
    """Month templates (12 x 24, kW) and season templates (4 x 24, kW) from the training years."""
    H = _load_training_hours()
    years = [y for y in TRAIN_YEARS if y != exclude_year]
    H = H[H.year.isin(years)].copy()
    H["season"] = H.month.map(SEASON_OF_MONTH)
    month_t = H.groupby(["month", "hr"]).p.mean().unstack().reindex(columns=range(24))
    season_t = H.groupby(["season", "hr"]).p.mean().unstack().reindex(index=SEASONS, columns=range(24))
    return month_t, season_t, years


def parse_paste(text):
    """Turn pasted lines into a per-minute kW series. Skips the header and blank lines."""
    rows = []
    for line in text.splitlines():
        parts = line.strip().split(";")
        if len(parts) < 3 or parts[0].strip().lower() == "date":
            continue
        d, t, p = parts[0].strip(), parts[1].strip(), parts[2].strip()
        try:
            ts = pd.to_datetime(f"{d} {t}", format="%d/%m/%Y %H:%M:%S")
        except ValueError:
            continue
        rows.append((ts, np.nan if p in ("?", "") else float(p)))
    if not rows:
        return None
    s = pd.Series([r[1] for r in rows], index=[r[0] for r in rows]).sort_index()
    return s[~s.index.duplicated()]


def _nearest(profile, templates):
    """Mean squared difference (kW^2) between the pasted profile and each template, over the hours we have."""
    have = ~np.isnan(profile)
    d = ((templates[:, have] - profile[have]) ** 2).mean(axis=1)
    order = np.argsort(d)
    return d, order


def classify_text(text, verbose=True):
    """Main entry point. Returns a dict with the closest month, season, and whether it said "can't tell"."""
    minutes = parse_paste(text)
    if minutes is None:
        print("Could not read any lines. Expected: dd/mm/yyyy;hh:mm:ss;power;... (see the file header).")
        return None
    hourly = _hourly_from_minutes(minutes).dropna()
    if hourly.empty:
        print("No hour had enough valid minutes. Paste more data.")
        return None
    prof = hourly.groupby(hourly.index.hour).mean().reindex(range(24)).values   # average kW at each hour of day
    n_hours = int((~np.isnan(prof)).sum())
    n_days = len(set(hourly.index.normalize()))
    first, last = minutes.index.min(), minutes.index.max()
    true_year = int(minutes.index.year[0])
    true_month = int(minutes.index.month[0])
    same_month = len(set(zip(minutes.index.year, minutes.index.month))) == 1
    if n_hours < MIN_HOURS:
        print(f"Only {n_hours} different hours of the day found; need at least {MIN_HOURS}. Paste more data.")
        return None

    month_t, season_t, used = build_templates(true_year if LEAVE_OUT_PASTED_YEAR else None)
    md, mo = _nearest(prof, month_t.values)            # rows are months 1..12 in order
    sd, so = _nearest(prof, season_t.values)           # rows are SEASONS in order
    best_m, second_m = int(mo[0]) + 1, int(mo[1]) + 1
    best_s = SEASONS[int(so[0])]
    unsure_m = md[mo[0]] > RATIO * md[mo[1]]
    unsure_s = sd[so[0]] > RATIO * sd[so[1]]
    season_from_month = SEASON_OF_MONTH[best_m]

    out = dict(month=best_m, month_name=MONTHS[best_m - 1], second_month=second_m, season=best_s,
               season_from_month=season_from_month, cant_tell_month=bool(unsure_m), cant_tell_season=bool(unsure_s))
    if verbose:
        print("=" * 64)
        print("PARAMETERS")
        print(f"  templates built from years: {used}"
              + (f"  (left out {true_year}, the year of the paste)" if LEAVE_OUT_PASTED_YEAR and true_year in TRAIN_YEARS else ""))
        print(f"  hour needs >= {MIN_VALID_MIN} valid minutes | need >= {MIN_HOURS} hours of day | can't-tell ratio {RATIO}")
        print("PASTED DATA")
        print(f"  {first}  to  {last}   ({len(minutes)} lines, {n_days} day(s), {n_hours} different hours of the day)")
        print("RESULT")
        print(f"  Closest month : {MONTHS[best_m - 1]}   (runner-up: {MONTHS[second_m - 1]})"
              + ("   <-- CAN'T TELL (two months nearly tied)" if unsure_m else ""))
        print(f"  Closest season: {best_s}"
              + ("   <-- CAN'T TELL (two seasons nearly tied)" if unsure_s else ""))
        if best_s != season_from_month:
            print(f"  (the closest month, {MONTHS[best_m - 1]}, is in {season_from_month}, so the two views disagree)")
        print("  Distance to each month (smaller = closer, kW^2): "
              + "  ".join(f"{MONTHS[i]}:{md[i]:.2f}" for i in mo[:4]) + "  ...")
        print("  Distance to each season                        : "
              + "  ".join(f"{SEASONS[i]}:{sd[i]:.2f}" for i in so))
        if same_month:
            gap = abs(best_m - true_month); gap = min(gap, 12 - gap)
            ok_m = "RIGHT" if best_m == true_month else f"wrong (off by {gap} month{'s' if gap != 1 else ''})"
            ok_s = "RIGHT" if best_s == SEASON_OF_MONTH[true_month] else "wrong"
            print("KNOWN ANSWER (from the dates in the paste)")
            print(f"  Actual month : {MONTHS[true_month - 1]} {true_year}   -> month {ok_m}")
            print(f"  Actual season: {SEASON_OF_MONTH[true_month]}      -> season {ok_s}")
        else:
            print("KNOWN ANSWER: the paste spans more than one month, so no single true month is shown.")
        print("=" * 64)
    return out


if __name__ == "__main__":
    text = open(sys.argv[1]).read() if len(sys.argv) > 1 else sys.stdin.read()
    classify_text(text)
