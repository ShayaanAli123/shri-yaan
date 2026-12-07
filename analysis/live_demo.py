"""Live known-answer test: paste some lines of the UCI txt file and get the closest month and season.

Ways to use it:

  1. Interactive prompt:      python analysis/live_demo.py
       It asks you for a day of data, tells you the closest month and season, then asks again.
       You can paste lines from the txt file, OR type 24 hourly kW values (hour 0 to hour 23).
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


def classify_profile(prof, n_days=None, first=None, last=None, n_lines=None, true_year=None,
                     true_month=None, verbose=True):
    """Core: classify a 24-value hour-of-day profile (kW, NaN where unknown)."""
    prof = np.asarray(prof, dtype=float)
    n_hours = int((~np.isnan(prof)).sum())
    if n_hours < MIN_HOURS:
        print(f"Only {n_hours} different hours of the day found; need at least {MIN_HOURS}. Give me more data.")
        return None

    exclude = true_year if (LEAVE_OUT_PASTED_YEAR and true_year in TRAIN_YEARS) else None
    month_t, season_t, used = build_templates(exclude)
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
              + (f"  (left out {true_year}, the year of the paste)" if exclude else ""))
        print(f"  hour needs >= {MIN_VALID_MIN} valid minutes | need >= {MIN_HOURS} hours of day | can't-tell ratio {RATIO}")
        print("YOUR DATA")
        if first is not None:
            print(f"  {first}  to  {last}   ({n_lines} lines, {n_days} day(s), {n_hours} different hours of the day)")
        else:
            print(f"  {n_hours} hourly values typed in")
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
        if true_month is not None:
            gap = abs(best_m - true_month); gap = min(gap, 12 - gap)
            ok_m = "RIGHT" if best_m == true_month else f"wrong (off by {gap} month{'s' if gap != 1 else ''})"
            ok_s = "RIGHT" if best_s == SEASON_OF_MONTH[true_month] else "wrong"
            when = f"{MONTHS[true_month - 1]} {true_year}" if true_year else MONTHS[true_month - 1]
            print("KNOWN ANSWER")
            print(f"  Actual month : {when}   -> month {ok_m}")
            print(f"  Actual season: {SEASON_OF_MONTH[true_month]}      -> season {ok_s}")
        else:
            print("KNOWN ANSWER: not available (no single month known for this data).")
        print("=" * 64)
    return out


def classify_text(text, verbose=True, true_month=None):
    """Classify pasted lines from the txt file (or 24 typed hourly values). Returns a dict, or None."""
    nums = _try_hourly_numbers(text)
    if nums is not None:
        return classify_profile(nums, true_month=true_month, verbose=verbose)
    minutes = parse_paste(text)
    if minutes is None:
        print("Could not read any lines. Expected: dd/mm/yyyy;hh:mm:ss;power;...  OR 24 hourly kW numbers.")
        return None
    hourly = _hourly_from_minutes(minutes).dropna()
    if hourly.empty:
        print("No hour had enough valid minutes. Paste more data.")
        return None
    prof = hourly.groupby(hourly.index.hour).mean().reindex(range(24)).values   # average kW at each hour of day
    same_month = len(set(zip(minutes.index.year, minutes.index.month))) == 1
    return classify_profile(prof, n_days=len(set(hourly.index.normalize())), first=minutes.index.min(),
                            last=minutes.index.max(), n_lines=len(minutes), true_year=int(minutes.index.year[0]),
                            true_month=int(minutes.index.month[0]) if same_month else true_month, verbose=verbose)


def _try_hourly_numbers(text):
    """If the text is just 24 numbers (comma, space, or newline separated), return them as hour 0..23."""
    if ";" in text:
        return None
    try:
        vals = [float(x) for x in text.replace(",", " ").split()]
    except ValueError:
        return None
    return vals if len(vals) == 24 else None


def interactive():
    """Prompt the user for a day of data, classify it, and repeat."""
    print("=" * 64)
    print(" Which month and season is this day from?")
    print("=" * 64)
    print("Give me one day (or a few) of household electricity data. Either:")
    print("  A) paste lines copied from household_power_consumption.txt, e.g.")
    print("       11/7/2010;00:00:00;0.314;0.058;241.100;1.400;0.000;0.000;0.000")
    print("  B) type 24 hourly average kW values (hour 0 to hour 23), separated by spaces or commas")
    print("When you are done, press Enter on an empty line. Type q to quit.\n")
    while True:
        lines = []
        print("Your data (empty line to run):")
        while True:
            try:
                line = input()
            except EOFError:
                line = ""
                if not lines:
                    return
            if line.strip().lower() in ("q", "quit", "exit") and not lines:
                return
            if line.strip() == "":
                if lines:
                    break
                continue
            lines.append(line)
        text = "\n".join(lines)
        true_month = None
        if _try_hourly_numbers(text) is not None:
            ans = input("Optional: which month is it really? (1-12, or press Enter to skip): ").strip()
            true_month = int(ans) if ans.isdigit() and 1 <= int(ans) <= 12 else None
        print("\nWorking... (loading the templates takes a few seconds the first time)\n")
        classify_text(text, true_month=true_month)
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        classify_text(open(sys.argv[1]).read())
    else:
        interactive()
