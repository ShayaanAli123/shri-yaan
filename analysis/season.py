"""Which season is a day of household electricity use from?

A day is 24 numbers: the average power (kW) in each hour. For each season we average
the training days into one "template" day. A new day gets the season whose template
is closest.
"""
import os
import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "household_power_consumption.txt.gz")
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
SEASON_OF_MONTH = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                   6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def hourly_mean(minutes):
    """Average kW in each hour. An hour with fewer than 30 good minutes is left empty (NaN)."""
    hours = minutes.resample("h")
    return hours.mean().where(hours.count() >= 30)


def load_days():
    """One row per day, 24 columns: the average kW in hour 0, 1, ... 23."""
    raw = pd.read_csv(DATA, sep=";", na_values=["?", ""], usecols=["Date", "Time", "Global_active_power"], low_memory=False)
    when = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S")
    minutes = pd.Series(raw["Global_active_power"].astype(float).values, index=when)
    hours = hourly_mean(minutes)
    days = hours.groupby([hours.index.normalize(), hours.index.hour]).mean().unstack().reindex(columns=range(24))
    days = days[days.isna().sum(axis=1) <= 4]                          # drop days missing more than 4 hours
    return days.apply(lambda day: day.fillna(day.mean()), axis=1)      # fill any other gaps with that day's own average


def season_of(dates):
    return np.array([SEASON_OF_MONTH[d.month] for d in dates])


def make_templates(X, labels, classes):
    """The average day (24 numbers) for each class."""
    return np.array([X[labels == c].mean(axis=0) for c in classes])


def distances(X, templates):
    """Mean squared difference (kW squared) between each day and each template. Missing hours are skipped."""
    return np.nanmean((X[:, None, :] - templates[None]) ** 2, axis=2)


def closest(X, templates):
    """Index of the closest template for each day."""
    return distances(X, templates).argmin(axis=1)
