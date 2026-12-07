"""Pieces shared by month_matching.py and live_demo.py."""
import os
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "household_power_consumption.txt.gz")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
SEASON_OF_MONTH = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                   6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
RATIO = 0.85  # say "can't tell" if the best distance is more than RATIO times the second-best


def load_minutes():
    """The whole file as one series: kW for every minute, NaN where the reading is missing ('?')."""
    df = pd.read_csv(DATA, sep=";", na_values=["?", ""], usecols=["Date", "Time", "Global_active_power"], low_memory=False)
    when = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    return pd.Series(df["Global_active_power"].astype(float).values, index=when)


def hourly_from_minutes(power, min_valid=30):
    """Average kW per hour. An hour with fewer than min_valid good minutes becomes NaN."""
    hours = power.resample("h")
    return hours.mean().where(hours.count() >= min_valid)
