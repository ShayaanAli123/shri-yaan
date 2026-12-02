# EE 241 Final Project: Household Electricity Spike Prediction

## 1. Proposal (10 points)

### Research Question

Can we predict whether a household's electricity consumption will spike within the next hour using recent power consumption patterns, rolling averages, and thresholds?

### Dataset

**UCI Individual Household Electric Power Consumption**

- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
- License: CC BY 4.0
- Size: 19.7 MB compressed
- Total samples: 2,075,259 measurements
- Sampling frequency: One measurement per minute
- Recording period: December 2006 to November 2010
- Location: Sceaux, France

Each sample represents one minute of electrical consumption in a residential household. We will primarily use the global active power measurements, recorded in kilowatts (kW).

### Proposed Method

We will analyze recent electricity consumption to determine whether certain patterns indicate an upcoming spike in power usage.

Using NumPy and pandas, we will calculate rolling averages, standard deviations, and changes in power consumption over different time windows. We will develop a threshold-based prediction algorithm that determines whether a power spike is likely to occur within the next 60 minutes.

A power spike will initially be defined as a measurement exceeding the 95th percentile of power consumption in the training data.

The dataset will be split chronologically into 70% training data and 30% testing data to prevent future information from influencing predictions.

### Baseline

We will compare our prediction algorithm against two simple baselines:

- Always predicting that no spike will occur.
- Predicting an upcoming spike whenever current electricity consumption is already above the spike threshold.

Our goal is to determine whether recent consumption patterns provide better predictions than these simple rules.

### Testing

We will generate synthetic power consumption signals containing known spikes to verify that our rolling averages, spike detection, and future-event labeling functions work correctly.

We will also examine incorrectly predicted spikes from the real dataset.

## 2. Check-in (10 points)

- [ ] Download and load the dataset.
- [ ] Remove or handle missing measurements.
- [ ] Convert timestamps and power measurements into usable formats.
- [ ] Plot household electricity consumption over a selected day.
- [ ] Establish the spike threshold using training data.
- [ ] Calculate baseline prediction performance.

## 3. Report Notebook (60 points)

### Research Question

Introduce the problem of predicting household electricity demand and explain its relevance to energy management, smart homes, and electrical grid stability.

### Dataset Card (10 points)

Document the following:

- Dataset source and license.
- Dataset size and recording period.
- Sampling frequency and measurement units.
- Meaning of each relevant column.
- Missing value handling and preprocessing.
- Chronological training and testing split.

### Method (15 points)

Implement the prediction algorithm using NumPy and pandas.

The main method will consist of:

1. Calculate rolling averages over 5, 15, 30, and 60-minute windows.
2. Calculate the standard deviation of recent power consumption.
3. Measure recent increases or decreases in electricity consumption.
4. Establish a power spike threshold using training data.
5. Develop a prediction rule using recent consumption features.
6. Tune prediction thresholds using training data.
7. Predict whether a spike will occur within the next 60 minutes.
8. Evaluate predictions on unseen testing data.

Only measurements available at or before the prediction time will be used as input features.

No external machine learning libraries will be used for the main prediction algorithm.

### Results (15 points)

Generate the following visualizations:

- Household electricity consumption over a selected day.
- Original signal compared with rolling averages.
- Detected electricity consumption spikes.
- Predicted spikes compared with actual spikes.
- Confusion matrix.
- Prediction performance compared with both baselines.

Evaluate performance using accuracy, precision, recall, and F1 score. Accuracy alone may be misleading because electricity spikes may occur less frequently than normal consumption.

All figures will include labeled axes, titles, and appropriate units.

### Does It Work? (10 points)

**Known-answer test**

Create a synthetic power consumption signal:

| Time (minutes) | Power (kW) |
|---:|---:|
| 0 | 1.0 |
| 1 | 1.0 |
| 2 | 1.0 |
| 3 | 2.0 |
| 4 | 3.0 |
| 5 | 5.0 |

For this synthetic test, use a spike threshold of 4 kW.

Expected results:

- Maximum power: 5 kW
- Number of spikes: 1
- Spike location: Minute 5
- Three-sample rolling average at minute 4: 2 kW
- Three-sample rolling average at minute 5: 3.33 kW
- A spike occurs within the next 60 minutes at minute 0: True

Verify that the implemented functions return these expected values.

**Real failure case**

Identify an instance where the algorithm fails to predict an upcoming spike or incorrectly predicts one.

Plot the surrounding power consumption signal, examine the extracted features, and explain why the prediction failed.

### Limits and Next Steps (5 points)

Potential limitations include:

- Unpredictable appliance usage.
- Differences between weekday and weekend consumption.
- Seasonal changes in electricity demand.
- Missing or incomplete measurements.
- Prediction thresholds that may not generalize to other households.
- Limited information about individual appliances.

Future improvements using EE 242 concepts could include low-pass filtering to reduce noise, the Discrete Fourier Transform (DFT) to identify recurring consumption patterns, and frequency-domain analysis to improve predictions.

### Sources and AI Use (5 points)

**Primary source:**

UCI Machine Learning Repository. Individual Household Electric Power Consumption.

https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

Document any additional sources, adapted code, and AI assistance used throughout the project. Explain how AI-assisted code was checked using manual calculations, synthetic signals, and real dataset measurements.

## 4. Presentation (20 points)

**Duration: 5 minutes**

| Section | Time | Points |
|---|---:|---:|
| Research question and dataset | 45 seconds | 5 |
| Method, demonstration, and results | 2 minutes | 5 |
| Live known-answer test | 1 minute | 5 |
| Conclusion and Q&A | 1 minute 15 seconds | 5 |

## 5. Division of Work

| Partner 1 | Partner 2 |
|---|---|
| Dataset loading | Prediction algorithm |
| Data cleaning | Threshold optimization |
| Signal visualization | Baseline calculations |
| Rolling averages | Performance evaluation |
| Feature extraction | Confusion matrix |
| Dataset documentation | Failure case analysis |

Both partners will contribute to testing, interpreting results, writing the report notebook, and presenting.

## 6. Technologies

- Python
- Jupyter Notebook
- NumPy
- pandas
- matplotlib

## 7. Grading Breakdown

| Deliverable | Points |
|---|---:|
| Proposal | 10 |
| Check-in | 10 |
| Report notebook | 60 |
| Presentation | 20 |
| **Total** | **100** |

## 8. Project Status

- [ ] Proposal completed and submitted
- [ ] Dataset downloaded
- [ ] Data cleaning completed
- [ ] Check-in completed
- [ ] Feature extraction implemented
- [ ] Prediction algorithm implemented
- [ ] Baselines evaluated
- [ ] Known-answer test passed
- [ ] Failure case analyzed
- [ ] Report notebook completed
- [ ] Presentation prepared
- [ ] Final submission