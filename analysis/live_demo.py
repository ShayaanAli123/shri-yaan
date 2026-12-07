"""Live test: give it a day of data, it says which season it thinks it is from.

    python analysis/live_demo.py

You can paste lines copied from household_power_consumption.txt, like
    11/7/2010;00:00:00;0.314;0.058;241.100;1.400;0.000;0.000;0.000
or type 24 numbers (the average kW in hour 0, 1, ... 23). Press Enter on an empty line to run, q to quit.
For a fair test use a day from 2010. The templates are built from 2007-2009.
"""
import numpy as np
import pandas as pd
import season

_templates = None


def templates():
    global _templates
    if _templates is None:
        days = season.load_days()
        years = days.index.year
        train = (years >= 2007) & (years <= 2009)
        _templates = season.make_templates(days.values[train], season.season_of(days.index)[train], season.SEASONS)
    return _templates


def read_lines(text):
    """Pasted lines -> average kW for each hour of the day (24 numbers, NaN if missing), plus the dates."""
    times, kw = [], []
    for line in text.splitlines():
        part = line.strip().split(";")
        if len(part) < 3:
            continue
        try:
            times.append(pd.to_datetime(part[0] + " " + part[1], format="%d/%m/%Y %H:%M:%S"))
        except ValueError:
            continue                                   # header or junk line
        kw.append(np.nan if part[2] in ("?", "") else float(part[2]))
    if not times:
        return None, None
    hours = season.hourly_mean(pd.Series(kw, index=times).sort_index()).dropna()
    profile = hours.groupby(hours.index.hour).mean().reindex(range(24)).values     # average over the pasted days
    return profile, times


def classify_text(text, true_season=None):
    numbers = text.replace(",", " ").split()
    if ";" not in text and len(numbers) == 24:
        profile, times = np.array(numbers, dtype=float), None
    else:
        profile, times = read_lines(text)
    if profile is None or np.isnan(profile).all():
        print("Could not read that. Paste lines from the txt file, or type 24 numbers.")
        return
    if (~np.isnan(profile)).sum() < 6:
        print("Need at least 6 different hours of the day. Give me more data.")
        return

    dist = season.distances(profile[None], templates())[0]
    guess = season.SEASONS[dist.argmin()]
    print("\nDistance to each season (kW squared, smaller = closer):")
    for name, d in sorted(zip(season.SEASONS, dist), key=lambda pair: pair[1]):
        print(f"   {name:7s} {d:.3f}")
    print(f"\nClosest season: {guess}")

    if times is not None and len({(t.year, t.month) for t in times}) == 1:
        true_season = season.SEASON_OF_MONTH[times[0].month]
        if 2007 <= times[0].year <= 2009:
            print("(note: this date was used to build the templates, so it is not a fair test)")
    if true_season:
        print(f"Actual season from the dates: {true_season} -> {'RIGHT' if guess == true_season else 'wrong'}")
    print()


def interactive():
    print("Which season is this day from?")
    print("Paste lines from the txt file, or type 24 hourly kW numbers. Empty line to run, q to quit.\n")
    while True:
        lines = []
        while True:
            try:
                line = input()
            except EOFError:
                return
            if not lines and line.strip().lower() == "q":
                return
            if line.strip() == "" and lines:
                break
            if line.strip():
                lines.append(line)
        text = "\n".join(lines)
        true_season = None
        if ";" not in text:
            answer = input("Optional: what season is it really? (Winter/Spring/Summer/Autumn, or Enter to skip): ").strip().capitalize()
            true_season = answer if answer in season.SEASONS else None
        classify_text(text, true_season)
        print("Next day (empty line to run, q to quit):")


if __name__ == "__main__":
    interactive()
