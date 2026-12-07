# EE 241 Final Project: Can We Tell Which Month It Is From a Household's Electricity Use?

## 1. Proposal (10 points)

### Question

If we learn what a typical day of electricity use looks like in each month from 2007-2009, can we tell which month an unlabeled day (or 7-day average) from 2010 came from?

Along the way we visualize when the household uses the most and least electricity, and we look for unusual periods (such as the household being away) that explain why some days are hard to place.

### Scope Change

The original plan was to predict whether a power spike would occur within the next hour. After feedback from the professor, the project was changed to analyzing electricity usage over time. It is now small and focused: build a "template" day for each month, then see whether those templates can correctly place unlabeled days from a year they have never seen.

### Dataset

UCI Individual Household Electric Power Consumption

- Source: UCI Machine Learning Repository
- License: CC BY 4.0
- Size: 19.7 MB zip, 2,075,259 rows. The copy in this repo is `data/household_power_consumption.txt.gz` (19.5 MB, same data).
- One sample: one minute of electricity use in a single household in Sceaux, France
- Recording period: 16 December 2006 to 26 November 2010
- Column used: `Global_active_power`, in kilowatts (kW). About 1.25% of readings are missing and are marked `?`.

### Method

1. **Load and clean.** Read the file (`sep=";"`), turn `?` into missing values, and build a timestamp. Resample to hourly averages, so every day becomes 24 numbers. Drop days with more than 4 missing hours and fill the few remaining gaps with that day's own average.
2. **Templates.** For each month (Jan-Dec), average the daily 24-hour profiles from 2007, 2008, and 2009. That gives 12 templates.
3. **Test samples (2010).** Two kinds: a single day, and a 7-day average (7 consecutive days that all fall inside one month). The date is hidden.
4. **Matching.** Give each test sample the month whose template is closest (squared distance across the 24 hours).
5. **"Can't tell" option.** The model says "can't tell" when the best two months are nearly tied (best distance is more than 85% of the second best) or when the sample is far from every template. The "far" cutoff is learned from the training years only.

Everything is built with NumPy and pandas, with matplotlib for the figures. No machine learning libraries are used.

### Baseline

Random guessing: 1 in 12 (8.3%) to get the exact month, and 25% to land within one month or in the right season. We also report whether the model beats it.

### Testing

A known-answer test with tiny synthetic data (below), and one real failure case from the data.

## 2. Check-in (10 points)

- Load the dataset and handle the missing readings.
- One labeled plot (see Figure 2 below).
- Baseline: random guessing (8.3% exact).

## 3. Report Notebook (60 points)

1. **Question:** the question above.
2. **Dataset card (10 points):** source, license, size, what one sample is, how it was cleaned, and how much is missing. The data starts mid-December 2006 and ends on 26 November 2010, so there is no December 2010 test data, and the 2010 test covers January to November. We train on 2007-2009 only.
3. **Method (15 points):** the five steps above, in our own words.
4. **Results (15 points):** see "Results so far" below.
5. **Does it work? (10 points):** the known-answer test and the real failure case below.
6. **Limits and next steps (5 points)**
7. **Sources and AI use (5 points)**

### Results so far

The code that produces everything below is `analysis/month_matching.py`. Its output is saved in `analysis/results.txt`. Training uses 2007-2009 and testing uses 2010.

We report three levels of correct, since confusing March with April is a much smaller miss than confusing March with August. Seasons are winter (Dec-Feb), spring (Mar-May), summer (Jun-Aug), and autumn (Sep-Nov).

| Test unit | Test samples | Exactly right | Within 1 month | Season right |
|---|---|---|---|---|
| Single day | 316 | **25.0%** | **51.6%** | **50.3%** |
| 7-day average | 230 | **34.8%** | **68.7%** | **57.4%** |
| Random guessing | | 8.3% | 25.0% | 25.0% |

- Both beat random guessing at every level. The 7-day average does better than a single day, as expected, because it is less noisy.
- To get more samples than 2010 alone provides, we also held out each year in turn (train on the other three, test on the held-out year). Pooled over all four years, a 7-day average is exactly right 33.0% of the time (1,091 samples) and a single day 21.3% (1,405 samples). 7-day windows overlap, so these are not independent samples, and the true effective sample size is smaller than the counts.
- With the "can't tell" option on, the model only answers about half the time for a 7-day average (51.7%) and a quarter of the time for single days (26.9%). When it does answer, it is right 41.2% and 37.6% of the time. So the option helps a little, but it mostly flags samples where two months look alike.
- The model does best in summer. July and August are the most distinct months. Winter months (Nov-Feb) are often confused with each other and with December.

![Results](figures/fig4_results.png)

### Second analysis: is this the right season?

The same idea, but with four answers (winter, spring, summer, autumn) instead of twelve. This is in `notebooks/season_classifier.ipynb`, which tests on each year it has never seen (leave-one-year-out: train on three years, test on the fourth, for all four years). It compares four ways of describing a day, including just the day's average power, and a k-nearest-neighbors check.

| Method (single day) | Accuracy (4 seasons) |
|---|---|
| Random guessing | 25.0% |
| Always the most common season | 23.5% |
| Daily average power only | 45.6% |
| **24-hour profile (main method)** | **48.6%** (95% interval 43.8-53.4%) |

- The 24-hour profile beats the baselines. But its interval overlaps the "daily average only" rule, so we cannot claim the shape of the day adds anything beyond how much power is used.
- Averaging the last few days helps a lot: 7 days gives 58.0%, 14 days 62.0%, 30 days 67.9%.
- Warm (Apr-Sep) versus cold (Oct-Mar) is much easier: 76.4% for a single day and 85.3% with a 7-day average, against 48.7% for always guessing "cold".
- The notebook also has six known-answer tests (all pass), including one that scrambles the labels and checks accuracy falls to chance, so the score is not a leak.
- Its most confident mistakes are spring days labeled autumn, which matches what we saw in the month-matching confusion matrix.

The two analyses agree: a single day lands in the right season about half the time, and averaging a week or more gets to the high 50s.

### Live known-answer test (terminal prompt)

From the repo root run:

```bash
python analysis/live_demo.py
```

It asks for a day of data and then tells you which month and season it thinks it is, and asks again until you type `q`. You can give it either:

- lines copied from `household_power_consumption.txt` (one day, a few hours with at least 6 different hours of the day, or several days; `?` for missing readings is fine), or
- 24 typed hourly average kW values (hour 0 to hour 23). It then asks which month it really is, so it can check itself.

Press Enter on an empty line to run it. It prints:

- the parameters it used (training years, the "can't tell" ratio, minimum hours),
- the closest **month**, the runner-up, and the closest **season**,
- "CAN'T TELL" when two answers are nearly tied,
- the **known answer** from the dates in the paste, so you can see whether it was right.

If the pasted data is from 2007-2010, that year is left out of the templates, so the test is fair for any date. The same tester is available in a notebook, `notebooks/live_known_answer_test.ipynb` (paste into one cell and run).

Example, pasting 11-17 July 2010: the model says **Jul, Summer** and the known answer is Jul, Summer, so both are right. Pasting a single day will often miss the month by one or two, and a spring day can look like autumn. That is the expected behavior from the results above, and it is worth showing as the real failure case.

### Why some days are hard: unusual periods

These come from the data. The data does not say why, so the explanations are inferences. A stretch of flat usage near 0.2-0.4 kW (about what a fridge and standby devices draw) is consistent with nobody being home.

| Period | What the data shows | Consistent with |
|---|---|---|
| 6-30 Aug 2008 | Flat at about 0.19 kW for 25 days | Household away for about 3.5 weeks |
| 24 Feb - 3 Mar 2007 | About 0.36 kW for 8 days | A week away |
| 25-28 Feb 2008, 2-5 Aug 2009, 29-31 Jul 2010 | About 0.35-0.4 kW for 3-4 days | Short trips |
| 17-22 Aug 2010, 25-28 Sep 2010 | No readings | A data gap, not low usage |

August 2008 averaged only 0.28 kW, far below every other August (0.59-0.76 kW), and it sits in the training years. It pulls the August template down. A fair next step is to leave these "away" stretches out of the templates and see whether accuracy improves.

Winter and summer differences (heating and lighting versus long days) are calendar-based assumptions. The dataset has no temperature data.

![Monthly average](figures/fig1_monthly_average.png)

![Daily series](figures/fig2_daily_flagged.png)

![Month templates](figures/fig3_month_templates.png)

### Known-answer test

Three synthetic months with a 4-hour "day" (kW):

| Month | Template (average of its training days) |
|---|---|
| A | 1, 1, 1, 1 |
| B | 3, 3, 3, 3 |
| C | 5, 5, 5, 5 |

Answers worked out by hand before running the code:

- Test day `2.6, 3.4, 2.8, 3.2` should be labeled **B**, with squared distance 0.4 to B and 16.4 to both A and C.
- Test day `2, 2, 2, 2` is exactly as close to A as to B (squared distance 4 each, 36 to C), so the model should say **can't tell**.

The code is run live in the presentation and must return these values. The season notebook already runs six known-answer tests of this kind, and the live tester above lets us paste real lines from the data and check the answer against the dates.

### Real failure case

The clearest failure is single days in March and April, which are most often labeled October (about 9-10 of ~30 days each): the spring and autumn templates are very close. Another is August 2008 in the training data, which distorts the August template. We will plot these and explain them in the notebook.

### Limits and next steps

- One household, so the results may not generalize.
- No temperature data.
- Days when the household is away look nothing like a normal day in that month.
- Overlapping 7-day windows are not independent samples.
- 2010 test data covers January to November only.
- Next steps: leave the "away" stretches out of the templates, try separate weekday and weekend templates, use a low-pass filter to smooth the templates, and use the DFT to find the daily and yearly cycles (EE 242 ideas).

### Sources and AI use

Primary source:

UCI Machine Learning Repository. Individual Household Electric Power Consumption.
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

AI use: AI was used to analyze the data, to create the visualizations with matplotlib, and to write the live known-answer tester. We checked the AI-assisted code with the known-answer test above (values worked out by hand first) and by comparing a few results against values computed directly from the raw data. The question, the interpretation of the results, and the conclusions are our own.

## 4. Presentation (20 points)

Duration: 5 minutes

| Section                             | Time             | Points |
|-------------------------------------|------------------|--------|
| Question and data                   | 45 seconds       | 5      |
| Demo and results                    | 2 minutes        | 5      |
| Known-answer test run live          | 1 minute         | 5      |
| Timing and Q&A                      | 1 minute 15 sec  | 5      |

## 5. Division of Work

| Partner 1                    | Partner 2                                  |
|------------------------------|--------------------------------------------|
| Dataset loading and cleaning | Month templates and matching               |
| Consumption visualizations   | Accuracy levels and "can't tell" option    |
| Dataset documentation        | Known-answer test                          |
| Unusual-period analysis      | Real failure case analysis                 |

Both partners will contribute to interpreting results, writing the report notebook, and presenting.

## 6. Technologies

- Python
- Jupyter Notebook
- NumPy
- pandas
- matplotlib

To reproduce: `pip install -r requirements.txt`, then run `python analysis/month_matching.py` from the repo root. The season notebook and the live tester are in `notebooks/`.

## 7. Grading Breakdown

| Deliverable       | Points |
|-------------------|--------|
| Proposal          | 10     |
| Check-in          | 10     |
| Report notebook   | 60     |
| Presentation      | 20     |
| **Total**         | **100**|

## 8. Project Status

- [x] Proposal completed and submitted (original spike-prediction version)
- [x] Scope revised per professor feedback
- [x] Dataset downloaded
- [x] Data cleaning
- [x] Month templates and matching (single day and 7-day average)
- [x] Three accuracy levels and "can't tell" option
- [x] Season classifier notebook (leave-one-year-out, baselines, six known-answer tests)
- [x] Live known-answer tester (terminal prompt: paste lines or type 24 hourly values, get month and season)
- [x] Usage-pattern visualizations
- [x] Unusual periods identified
- [ ] Check-in
- [ ] Known-answer test run in code
- [ ] Real failure case plotted and explained
- [ ] Try leaving "away" stretches out of the templates
- [ ] Report notebook
- [ ] Presentation
- [ ] Final submission
