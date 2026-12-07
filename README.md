# EE 241 Final Project: Household Electricity Use Across the Year

## 1. Proposal (10 points)

### Research Questions

- When during the day, the week, and the year is household electricity consumption high or low?
- Does the household follow the same yearly pattern from one year to the next?
- If we assume the first two years of data describe a "typical" year, how well does that pattern predict the last two years?

### Scope Change

The original plan was to predict whether a power spike would occur within the next hour. After feedback from the professor, the project was changed to analyzing electricity usage over time. It is now kept small and focused: visualize when electricity is used most, then compare year against year.

### Dataset

UCI Individual Household Electric Power Consumption

Source: UCI Machine Learning Repository
License: CC BY 4.0
Size: 19.5 MB compressed (`data/household_power_consumption.txt.gz`)
Total samples: 2,075,259 measurements
Sampling frequency: One measurement per minute
Recording period: December 2006 to November 2010
Location: Sceaux, France

Each sample is one minute of electrical consumption in a single household. We mainly use global active power, in kilowatts (kW).

### Proposed Method

1. Load the data, handle missing measurements, and convert timestamps.
2. Aggregate the minute-level data into hourly, daily, and monthly averages.
3. Visualize when consumption is highest and lowest by hour of day, day of week, and month.
4. Treat 2007 and 2008 as the "training" years and build a typical-year pattern (average usage by month, and by hour of day).
5. Use that pattern as the prediction for 2009 and 2010, then compare it with what actually happened.
6. Measure how similar the years are using mean absolute error (MAE), root mean squared error (RMSE), and correlation between the predicted and actual patterns.

Everything is done with NumPy, pandas, and matplotlib. No machine learning libraries are used.

### Testing

We will build a small synthetic series with a known pattern (shown in the known-answer test below) and confirm that our aggregation and comparison functions return the expected values.

## 2. Check-in (10 points)

- Download and load the dataset.
- Remove or handle missing measurements.
- Convert timestamps and power measurements into usable formats.
- Plot household electricity consumption over a selected day.
- Compute hourly, daily, and monthly average consumption.

## 3. Report Notebook (60 points)

### Research Question

Explain why understanding when a household uses electricity matters for energy management, smart homes, and grid planning, and ask whether past years predict future years.

### Dataset Card (10 points)

- Dataset source and license.
- Dataset size and recording period.
- Sampling frequency and measurement units.
- Meaning of each relevant column.
- Missing value handling and preprocessing.
- Which years are used for the typical-year pattern (2007-2008) and which are used for comparison (2009-2010).

### Method (15 points)

- Resample minute-level data to hourly, daily, and monthly averages.
- Group consumption by hour of day, day of week, and month.
- Build the typical-year pattern from 2007 and 2008 only.
- Compare that pattern to 2009 and 2010.

### Results (15 points)

Visualizations:

- Household electricity consumption over a selected day.
- Average consumption by hour of day.
- Average consumption by day of week.
- Average consumption by month, one line per year.
- Typical year (2007-2008) versus actual 2009 and 2010, by month.
- Difference between predicted and actual, with MAE, RMSE, and correlation reported.

Report how much data was missing in each year, since gaps affect the averages. All figures include labeled axes, titles, and units.

### Does It Work? (10 points)

#### Known-answer test

Synthetic hourly series:

| Hour | Power (kW) |
|------|------------|
| 0    | 1.0        |
| 1    | 2.0        |
| 2    | 3.0        |
| 3    | 4.0        |
| 4    | 5.0        |
| 5    | 6.0        |

Expected results:

- Maximum power: 6.0 kW at hour 5
- Mean power: 3.5 kW
- Three-hour rolling average at hour 2: 2.0 kW
- Three-hour rolling average at hour 5: 5.0 kW

Verify that the implemented functions return these values.

#### Real check

Pick the month or period where the 2007-2008 pattern misses 2009 or 2010 by the most, plot it, and explain what may have changed (for example vacations, holidays, or missing data).

### Limits and Next Steps (5 points)

- Only one household, so results may not generalize.
- No temperature data, so seasonal effects are inferred only from the calendar.
- Missing measurements and holidays affect the averages.
- 2006 and 2010 are partial years, so full-year comparisons use 2007-2009 and the available months of 2010.
- Possible next steps: smoothing with low-pass filtering and finding cycles with the DFT (EE 242 concepts).

### Sources and AI Use (5 points)

Primary source:

UCI Machine Learning Repository. Individual Household Electric Power Consumption.

https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

Document any additional sources, adapted code, and AI assistance. Explain how AI-assisted code was checked using the known-answer test and real dataset measurements.

## 4. Presentation (20 points)

Duration: 5 minutes

| Section                             | Time             | Points |
|-------------------------------------|------------------|--------|
| Research question and dataset       | 45 seconds       | 5      |
| Method, demonstration, and results  | 2 minutes        | 5      |
| Live known-answer test              | 1 minute         | 5      |
| Conclusion and Q&A                  | 1 minute 15 sec  | 5      |

## 5. Division of Work

| Partner 1                    | Partner 2                                  |
|------------------------------|--------------------------------------------|
| Dataset loading and cleaning | Hourly, daily, and monthly aggregation     |
| Consumption visualizations   | Typical-year pattern from 2007-2008        |
| Dataset documentation        | Year-to-year comparison and error measures |
| Real check analysis          | Known-answer test                          |

Both partners will contribute to interpreting results, writing the report notebook, and presenting.

## 6. Technologies

- Python
- Jupyter Notebook
- NumPy
- pandas
- matplotlib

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
- [ ] Data cleaning
- [ ] Check-in
- [ ] Hourly, daily, and monthly aggregation
- [ ] Usage-pattern visualizations
- [ ] Year-by-year comparison (2007-2008 vs 2009-2010)
- [ ] Known-answer test
- [ ] Report notebook
- [ ] Presentation
- [ ] Final submission
