# EE 241 Final Project: Household Electricity Consumption Patterns and Forecasting

## 1. Proposal (10 points)

### Research Questions

- When during the day, the week, and the year is household electricity consumption typically high or low?
- Are there trends in consumption over time, such as daily cycles, weekday and weekend differences, seasonal changes, or long-term drift?
- Can recent consumption and these recurring patterns be used to forecast future usage?

### Scope Change

The original plan was to predict whether a power spike would occur within the next hour. After feedback from the professor, the project now focuses on analyzing electricity usage over time and forecasting future consumption. Spike detection is no longer part of the project.

### Dataset

UCI Individual Household Electric Power Consumption

Source: UCI Machine Learning Repository
License: CC BY 4.0
Size: 19.7 MB compressed
Total samples: 2,075,259 measurements
Sampling frequency: One measurement per minute
Recording period: December 2006 to November 2010
Location: Sceaux, France

Each sample represents one minute of electrical consumption in a residential household. We will primarily use the global active power measurements, recorded in kilowatts (kW).

### Proposed Method

We will aggregate the minute-level measurements into hourly and daily summaries and then examine how consumption varies by hour of day, day of week, and month.

Using NumPy and pandas, we will calculate averages, medians, standard deviations, and percentiles for each time group. This will show which hours, days, and months are consistently busier or quieter than average.

To look at trends, we will compute rolling averages over 1-hour, 6-hour, 24-hour, and 7-day windows and track how the baseline level changes across the four years of data.

For forecasting, we will predict the next hour's average consumption using only information available at the prediction time, such as the most recent values, rolling averages, and the historical average for that hour of day. We will compare forecasts against simple baselines on a held-out test period.

The dataset will be split chronologically into 70% training data and 30% testing data so that future information does not influence the model.

### Baselines

We will compare our forecasting method against two simple baselines:

1. Persistence: predict that the next hour will match the most recent hour.
2. Hour-of-day average: predict the average consumption for that hour of day, computed from the training data.

Our goal is to determine whether recent values and recurring patterns provide better forecasts than these simple rules.

### Testing

We will generate synthetic consumption signals with known daily cycles and a known trend to verify that our aggregation, rolling average, trend, and forecasting functions return the expected values.

We will also examine the forecasts with the largest errors in the real dataset and explain what caused them.

## 2. Check-in (10 points)

- Download and load the dataset.
- Remove or handle missing measurements.
- Convert timestamps and power measurements into usable formats.
- Plot household electricity consumption over a selected day.
- Compute hourly and daily average consumption.
- Calculate baseline forecast performance.

## 3. Report Notebook (60 points)

### Research Question

Introduce the problem of understanding household electricity demand and explain its relevance to energy management, smart homes, and electrical grid planning. Explain why knowing typical usage patterns helps with forecasting.

### Dataset Card (10 points)

Document the following:

- Dataset source and license.
- Dataset size and recording period.
- Sampling frequency and measurement units.
- Meaning of each relevant column.
- Missing value handling and preprocessing.
- Chronological training and testing split.

### Method (15 points)

Implement the analysis and forecasting steps using NumPy and pandas.

The main method will consist of:

- Resample the minute-level data to hourly and daily averages.
- Group consumption by hour of day, day of week, and month, and compute the mean, median, and spread for each group.
- Identify the hours, days, and months with consistently high or low consumption.
- Calculate rolling averages over 1-hour, 6-hour, 24-hour, and 7-day windows.
- Estimate the long-term trend in daily average consumption.
- Build a forecasting rule for next-hour consumption using recent values and historical hour-of-day averages.
- Tune any weights or parameters using training data only.
- Evaluate forecasts on unseen testing data.

Only measurements available at or before the prediction time will be used as input features.

No external machine learning libraries will be used for the main analysis or forecasting algorithm.

### Results (15 points)

Generate the following visualizations:

- Household electricity consumption over a selected day.
- Average consumption by hour of day, with spread shown.
- Average consumption by day of week.
- Average consumption by month across the recording period.
- Original daily consumption compared with rolling averages and the estimated trend.
- Forecasted consumption compared with actual consumption on the test period.
- Forecast error by hour of day.
- Forecast performance compared with both baselines.

Evaluate forecasts using mean absolute error (MAE), root mean squared error (RMSE), and mean absolute percentage error (MAPE) for periods where consumption is not close to zero. Report how much data was missing in each period, since gaps affect the averages.

All figures will include labeled axes, titles, and appropriate units.

### Does It Work? (10 points)

#### Known-answer test

Create a synthetic hourly consumption series:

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
- Linear trend slope: 1.0 kW per hour
- Persistence baseline forecast for hour 6: 6.0 kW

Verify that the implemented functions return these expected values.

#### Real failure case

Identify a period where the forecast error is unusually large, such as a holiday, a sudden change in routine, or a stretch of missing data.

Plot the surrounding consumption signal, examine the rolling averages and hour-of-day averages used by the forecast, and explain why the forecast missed.

### Limits and Next Steps (5 points)

Potential limitations include:

- Unpredictable appliance usage.
- Differences between weekday and weekend consumption.
- Seasonal changes in electricity demand. The dataset has no temperature data, so seasonal effects are inferred only from calendar patterns.
- Missing or incomplete measurements.
- Holidays and other unusual events.
- Results from one household that may not generalize to other homes.
- No appliance-level information.

Future improvements using EE 242 concepts could include low-pass filtering to smooth the trend, the Discrete Fourier Transform (DFT) to identify recurring cycles, and frequency-domain analysis to improve forecasts.

### Sources and AI Use (5 points)

Primary source:

UCI Machine Learning Repository. Individual Household Electric Power Consumption.

https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

Document any additional sources, adapted code, and AI assistance used throughout the project. Explain how AI-assisted code was checked using manual calculations, synthetic signals, and real dataset measurements.

## 4. Presentation (20 points)

Duration: 5 minutes

| Section                             | Time             | Points |
|-------------------------------------|------------------|--------|
| Research question and dataset       | 45 seconds       | 5      |
| Method, demonstration, and results  | 2 minutes        | 5      |
| Live known-answer test              | 1 minute         | 5      |
| Conclusion and Q&A                  | 1 minute 15 sec  | 5      |

## 5. Division of Work

| Partner 1                    | Partner 2                              |
|------------------------------|----------------------------------------|
| Dataset loading              | Hourly and daily aggregation           |
| Data cleaning                | Hour-of-day and weekday analysis       |
| Consumption visualization    | Trend analysis with rolling averages   |
| Feature extraction           | Forecasting method                     |
| Dataset documentation        | Baseline calculations                  |
| Failure case analysis        | Performance evaluation                 |

Both partners will contribute to testing, interpreting results, writing the report notebook, and presenting.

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

- Proposal completed and submitted (original spike-prediction version)
- Scope revised to consumption pattern analysis and forecasting per professor feedback
- Dataset downloaded
- Data cleaning completed
- Check-in completed
- Hourly and daily aggregation implemented
- Hour-of-day and day-of-week analysis
- Trend analysis with rolling averages
- Forecasting method implemented
- Baselines evaluated
- Known-answer test passed
- Failure case analyzed
- Report notebook completed
- Presentation prepared
- Final submission
