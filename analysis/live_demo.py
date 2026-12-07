"""Live known-answer test: give it some household data, it names the closest month and season.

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
import sys
import numpy as np
import pandas as pd
from common import MONTHS, SEASONS, SEASON_OF_MONTH, RATIO, load_minutes, hourly_from_minutes

# ------------------------------------------------------------------ parameters (shown in the output)
TRAIN_YEARS = [2007, 2008, 2009, 2010]   # years used to build the templates...
LEAVE_OUT_PASTED_YEAR = True             # ...except the year of the pasted data, so the test is always fair
MIN_VALID_MIN = 30                       # an hour counts only if at least 30 of its 60 minutes have data
MIN_HOURS = 6                            # need at least this many different hours of the day to decide

_hours = None   # the whole dataset as hourly values, loaded once


def build_templates(exclude_year=None):
    """Average day for each month (12 x 24) and each season (4 x 24), in kW, from the training years."""
    global _hours
    if _hours is None:
        hourly = hourly_from_minutes(load_minutes(), MIN_VALID_MIN).dropna()
        _hours = pd.DataFrame({"kw": hourly, "year": hourly.index.year, "month": hourly.index.month,
                               "hour": hourly.index.hour})
    years = [y for y in TRAIN_YEARS if y != exclude_year]
    h = _hours[_hours.year.isin(years)].copy()
    h["season"] = h.month.map(SEASON_OF_MONTH)
    month_t = h.groupby(["month", "hour"]).kw.mean().unstack().reindex(columns=range(24))
    season_t = h.groupby(["season", "hour"]).kw.mean().unstack().reindex(index=SEASONS, columns=range(24))
    return month_t.values, season_t.values, years


def read_lines(text):
    """Pasted lines of the txt file -> per-minute kW series (None if nothing could be read)."""
    times, values = [], []
    for line in text.splitlines():
        fields = line.strip().split(";")
        if len(fields) < 3 or fields[0].strip().lower() == "date":      # blank line or header
            continue
        try:
            times.append(pd.to_datetime(f"{fields[0].strip()} {fields[1].strip()}", format="%d/%m/%Y %H:%M:%S"))
        except ValueError:
            continue
        values.append(np.nan if fields[2].strip() in ("?", "") else float(fields[2]))
    if not times:
        return None
    series = pd.Series(values, index=times).sort_index()
    return series[~series.index.duplicated()]


def read_24_numbers(text):
    """If the text is just 24 numbers (hour 0 to 23), return them. Otherwise None."""
    if ";" in text:
        return None
    try:
        numbers = [float(x) for x in text.replace(",", " ").split()]
    except ValueError:
        return None
    return numbers if len(numbers) == 24 else None


def closest(profile, templates):
    """Mean squared difference (kW^2) to each template over the hours we have, and the order closest-first."""
    have = ~np.isnan(profile)
    dist = ((templates[:, have] - profile[have]) ** 2).mean(axis=1)
    return dist, np.argsort(dist)


def classify_profile(profile, info="", true_year=None, true_month=None, verbose=True):
    """Name the closest month and season for a 24-value hour-of-day profile (kW, NaN = unknown)."""
    profile = np.asarray(profile, dtype=float)
    n_hours = int((~np.isnan(profile)).sum())
    if n_hours < MIN_HOURS:
        print(f"Only {n_hours} different hours of the day found; need at least {MIN_HOURS}. Give me more data.")
        return None

    left_out = true_year if (LEAVE_OUT_PASTED_YEAR and true_year in TRAIN_YEARS) else None
    month_t, season_t, years = build_templates(left_out)
    m_dist, m_order = closest(profile, month_t)       # rows are months 1..12
    s_dist, s_order = closest(profile, season_t)      # rows are SEASONS
    month, runner_up = m_order[0] + 1, m_order[1] + 1
    season = SEASONS[s_order[0]]
    month_unsure = m_dist[m_order[0]] > RATIO * m_dist[m_order[1]]
    season_unsure = s_dist[s_order[0]] > RATIO * s_dist[s_order[1]]

    if verbose:
        print("=" * 64)
        print("PARAMETERS")
        print(f"  templates built from years: {years}" + (f"  (left out {left_out}, the year of the paste)" if left_out else ""))
        print(f"  hour needs >= {MIN_VALID_MIN} valid minutes | need >= {MIN_HOURS} hours of day | can't-tell ratio {RATIO}")
        print("YOUR DATA")
        print("  " + (info or f"{n_hours} hourly values typed in"))
        print("RESULT")
        print(f"  Closest month : {MONTHS[month - 1]}   (runner-up: {MONTHS[runner_up - 1]})"
              + ("   <-- CAN'T TELL (two months nearly tied)" if month_unsure else ""))
        print(f"  Closest season: {season}" + ("   <-- CAN'T TELL (two seasons nearly tied)" if season_unsure else ""))
        if season != SEASON_OF_MONTH[month]:
            print(f"  (the closest month, {MONTHS[month - 1]}, is in {SEASON_OF_MONTH[month]}, so the two views disagree)")
        print("  Distance to each month (smaller = closer, kW^2): "
              + "  ".join(f"{MONTHS[i]}:{m_dist[i]:.2f}" for i in m_order[:4]) + "  ...")
        print("  Distance to each season                        : "
              + "  ".join(f"{SEASONS[i]}:{s_dist[i]:.2f}" for i in s_order))
        if true_month is None:
            print("KNOWN ANSWER: not available (no single month known for this data).")
        else:
            off = abs(month - true_month)
            off = min(off, 12 - off)                  # December and January are one month apart
            month_ok = "RIGHT" if off == 0 else f"wrong (off by {off} month{'s' if off != 1 else ''})"
            season_ok = "RIGHT" if season == SEASON_OF_MONTH[true_month] else "wrong"
            actual = f"{MONTHS[true_month - 1]} {true_year}" if true_year else MONTHS[true_month - 1]
            print("KNOWN ANSWER")
            print(f"  Actual month : {actual}   -> month {month_ok}")
            print(f"  Actual season: {SEASON_OF_MONTH[true_month]}      -> season {season_ok}")
        print("=" * 64)
    return dict(month=MONTHS[month - 1], runner_up=MONTHS[runner_up - 1], season=season,
                cant_tell_month=bool(month_unsure), cant_tell_season=bool(season_unsure))


def classify_text(text, true_month=None, verbose=True):
    """Classify pasted lines from the txt file, or 24 typed hourly values."""
    typed = read_24_numbers(text)
    if typed is not None:
        return classify_profile(typed, true_month=true_month, verbose=verbose)

    minutes = read_lines(text)
    if minutes is None:
        print("Could not read any lines. Expected: dd/mm/yyyy;hh:mm:ss;power;...  OR 24 hourly kW numbers.")
        return None
    hourly = hourly_from_minutes(minutes, MIN_VALID_MIN).dropna()
    if hourly.empty:
        print("No hour had enough valid minutes. Paste more data.")
        return None
    profile = hourly.groupby(hourly.index.hour).mean().reindex(range(24)).values     # average kW at each hour of day
    first, last = minutes.index.min(), minutes.index.max()
    n_days = hourly.index.normalize().nunique()
    info = f"{first}  to  {last}   ({len(minutes)} lines, {n_days} day(s), {int((~np.isnan(profile)).sum())} different hours of the day)"
    one_month = len({(t.year, t.month) for t in minutes.index}) == 1
    return classify_profile(profile, info, true_year=first.year,
                            true_month=first.month if one_month else true_month, verbose=verbose)


def interactive():
    """Ask the user for a day of data, classify it, and repeat until they quit."""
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
            if not lines and line.strip().lower() in ("q", "quit", "exit"):
                return
            if line.strip() == "" and lines:
                break
            if line.strip() != "":
                lines.append(line)
        text = "\n".join(lines)
        true_month = None
        if read_24_numbers(text) is not None:
            answer = input("Optional: which month is it really? (1-12, or press Enter to skip): ").strip()
            true_month = int(answer) if answer.isdigit() and 1 <= int(answer) <= 12 else None
        print("\nWorking... (loading the templates takes a few seconds the first time)\n")
        classify_text(text, true_month=true_month)
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        classify_text(open(sys.argv[1]).read())
    else:
        interactive()
