# EE 241 Final Project: Which season is this day from?

## Question

If we learn what a typical day of household electricity use looks like in each season from 2007-2009, can we tell which season a day from 2010 is from?

## Dataset

UCI Individual Household Electric Power Consumption

- Source: UCI Machine Learning Repository (G. Hebrail and A. Berard)
- License: CC BY 4.0
- One sample: one minute of electricity use in one house near Paris, France
- Size: 2,075,259 rows, 16 December 2006 to 26 November 2010 (the repo keeps a 19.5 MB `.gz` copy in `data/`)
- We use `Global_active_power`, in kilowatts (kW). About 1.25% of minutes are missing (marked `?`).

## Method

1. Average the minutes into hourly values, so each day is 24 numbers (kW in hour 0 to hour 23). Missing minutes are skipped, not counted as zero. Drop days missing more than 4 hours.
2. Label each day with its season: winter is Dec-Feb, spring Mar-May, summer Jun-Aug, autumn Sep-Nov.
3. **Templates:** for each season, average the 24 hourly values over all training days (2007-2009).
4. **Classify:** a day gets the season whose template is closest (smallest average squared difference).
5. **Test** on the 316 days of 2010. The data ends on 26 Nov 2010, so there is no December in the test year.

Everything is plain NumPy and pandas, with matplotlib for the figures. The code is `analysis/season.py` (about 50 lines).

## Results

| Method | Accuracy on 2010 days |
|---|---|
| Random guessing | 25.0% |
| Rule: the day's average power only | 45.6% |
| **24-hour templates (our method)** | **48.7%** |

- The templates are about twice as good as random guessing. Holding out each of the four years in turn gives 46% to 50%, so the result is steady.
- Summer (74% of days right) and winter (68%) are recognized best. Spring (29%) and autumn (31%) are often confused with other seasons.
- The one-number rule is nearly as good, so most of the signal is how much power the house uses, not the shape of the day.

![Accuracy and confusion matrix](figures/fig3_results.png)

![Template day for each season](figures/fig2_season_templates.png)

![Monthly average, one line per year](figures/fig1_monthly_average.png)

## Does it work?

**Known-answer test.** Three toy seasons with a 4-hour "day" (kW), worked out by hand before running the code:

| Toy season | Template |
|---|---|
| A | 1, 1, 1, 1 |
| B | 3, 3, 3, 3 |
| C | 5, 5, 5, 5 |

- Test day `2.6, 3.4, 2.8, 3.2` must be labeled **B** (distance 0.1; A and C are 4.1).
- Test day `4.8, 5.2, 4.9, 5.1` must be labeled **C** (distance 0.025).

The report notebook runs these as `assert` tests, plus a test of the hourly averaging and one with clearly different synthetic seasons.

**Real failure case.** The most confidently wrong day is 28 Feb 2010: a winter day that used only 0.49 kW on average, where a typical winter day is 1.39 kW, so it looks like summer (0.71 kW). We cannot check why: the data has no weather or occupancy information. The model also misses more in the first month of each season (68% wrong) than in other months (45% wrong).

## Live test

Run this in a terminal from the repo root:

```bash
python analysis/live_demo.py
```

It asks for a day of data. Paste lines copied from `household_power_consumption.txt` (a few hours, a day, or several days; at least 6 different hours of the day), or type 24 hourly kW numbers. Press Enter on an empty line to run it. It prints the distance to each season, the closest season, and checks itself against the dates in the paste. Use a day from 2010 for a fair test, since the templates are built from 2007-2009. The same demo is the last cell of the report notebook.

## Limits and next steps

- One house in one part of France, so the results may not generalize.
- Seasons are calendar labels, not weather. There is no temperature data.
- Days when the house is empty (for example most of August 2008) do not look like a normal day of any season.
- Next, with EE 242 tools: a low-pass filter to remove noise, and the DFT to find the daily and yearly cycles directly.

## Sources and AI use

UCI Machine Learning Repository. Individual Household Electric Power Consumption. https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

AI was used to analyze the data and to create the visualizations with matplotlib. We checked the AI-assisted code with the known-answer tests (answers worked out by hand first) and by comparing results against values computed directly from the raw data. The question, the interpretation of the results, and the conclusions are our own.

## Files

- `notebooks/report.ipynb`: the report notebook (question, dataset card, method, results, known-answer tests, failure case, limits, sources and AI use, live demo)
- `analysis/season.py`: loading, templates, and the nearest-template classifier
- `analysis/live_demo.py`: the terminal prompt for the live test
- `figures/`: the figures used above
- `data/`: the dataset
- `notebooks/season_classifier.ipynb`: a separate, longer season-classifier notebook

To run: `pip install -r requirements.txt`, then open `notebooks/report.ipynb` or run `python analysis/live_demo.py`.

## Status

- [x] Question, dataset, and method
- [x] Cleaning and templates
- [x] Results and figures
- [x] Known-answer tests in the notebook
- [x] Real failure case
- [x] Live test (terminal prompt)
- [ ] Rewrite the notebook text in our own words
- [ ] Check a few results against the raw data (for the AI-use statement)
- [ ] Presentation
- [ ] Final submission
