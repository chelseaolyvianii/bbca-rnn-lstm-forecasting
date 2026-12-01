# bbca-rnn-lstm-forecasting

## 1. INTRODUCTION
Time series forecasting is one of the most common applications of sequential
deep learning, and stock price prediction is a classic example. Stock prices are
recorded as an ordered sequence, where each observation depends on the history
that came before it. This makes them a natural fit for Recurrent Neural Networks
(RNN), which process data step by step while carrying a hidden state forward.

A plain (simple) RNN, however, struggles to learn dependencies across long
sequences because gradients shrink as they are propagated back through many time
steps (the vanishing gradient problem). Long Short-Term Memory (LSTM) networks
address this with a gating mechanism that controls what information is kept,
updated, or discarded, which allows them to retain information over longer
windows.

This project applies both architectures to a real-world case: forecasting the
daily closing price of **Bank Central Asia (BBCA.JK)**, one of the largest and
most actively traded stocks on the Indonesia Stock Exchange (IDX). The dataset
covers roughly twelve years of daily trading data (2015-2026), which includes
different market conditions such as a long uptrend, the COVID-19 crash in 2020,
and a sustained decline from late 2024.

The objective is to implement and compare a simple RNN and an LSTM, and to
evaluate honestly whether either of them predicts next-day price movement better
than a trivial **naive baseline** (tomorrow's price equals today's price). Using
a baseline matters because stock prices are highly persistent, so a model can
look accurate simply by copying yesterday's value.

## 2. CASE DESCRIPTION

### 2.1 Problem Statement

Can a Recurrent Neural Network (RNN) or a Long Short-Term Memory (LSTM) network
predict the next trading day's closing price of BBCA.JK from its recent price
history, and does it do so better than a naive baseline?

Predicting stock prices is relevant because accurate short-term forecasts would
support decisions about risk and timing. It is also a demanding test for
sequence models: financial series are noisy, non-stationary, and heavy-tailed,
so a model must be judged against a meaningful benchmark rather than on how
plausible its predicted curve looks.

### 2.2 Task Formulation

- **Type:** one-step-ahead time series regression (univariate).
- **Input:** the closing prices of the previous 60 trading days (window of 60
  time steps, one feature).
- **Output:** the closing price of the next trading day.
- **Models:** a simple RNN and an LSTM, built with the same architecture
  (one recurrent layer, dropout, and a linear output layer) so the comparison
  is fair.

### 2.3 Design Decision: Predicting Price Changes

The models do not predict the absolute price. Each input window is expressed
relative to the last observed price, and the model predicts the relative change
for the next day. The prediction is then converted back to rupiah:

    predicted_price = today_price * (1 + predicted_change)

This choice is based on the exploratory analysis:

1. **Non-stationarity.** The autocorrelation of the closing price stays around
   0.95 even at lag 60, which is typical of a trending series.
2. **Range shift.** The test period contains prices up to Rp9,114, above the
   maximum of the training period (Rp8,014). A model trained on absolute prices
   would have to extrapolate beyond the values it has seen.

Predicting relative changes removes both problems, and a prediction of zero is
exactly the naive baseline, so the model only needs to learn a correction on
top of it.

### 2.4 Evaluation Approach

- **Chronological split:** 70% train, 15% validation, 15% test, with no
  shuffling across splits to avoid look-ahead leakage.
- **Baseline:** the naive forecast (tomorrow's price equals today's price).
- **Metrics:** MAE, RMSE, and MAPE in rupiah, plus directional accuracy (how often the model predicts the correct up or down movement).
- **Model selection:** the number of recurrent units is selected on the
  validation set only. The test set is used once, for the final report.
- **Robustness:** each configuration is trained with several random seeds and the results are reported as individual runs and as an ensemble average.

### 2.5 Scope and Limitations
**Scope (by design).** To keep the comparison between SimpleRNN and LSTM
focused, the models use a single input feature (closing price) for a single stock and a one-day forecast horizon.

**Limitations.**
- Because only past closing prices are used, the models cannot take into
  account other information such as trading volume, volatility, or news.
  Adding such features may change the results.
- The findings describe this stock and period only and should not be
  generalized to other markets or conditions.
- This project is an educational demonstration of RNN and LSTM and is not investment advice.

## 3. DATA DESCRIPTION

### 3.1 Source

The dataset contains the daily historical prices of Bank Central Asia
(ticker **BBCA.JK**) on the Indonesia Stock Exchange, obtained from Yahoo
Finance. Prices are adjusted for corporate actions such as stock splits.

| Item | Value |
|---|---|
| Period | 2 January 2015 - 27 November 2026 |
| Frequency | Daily (trading days only) |
| Raw observations | 2,929 |
| Observations after cleaning | 2,860 |

### 3.2 Variables

| Column | Description |
|---|---|
| Date | Trading date (used as the index) |
| Open | Price at market open (IDR) |
| High | Highest price of the day (IDR) |
| Low | Lowest price of the day (IDR) |
| Close | Adjusted closing price of the day (IDR) |
| Volume | Number of shares traded |

Only **Close** is used as the model input, so the task is univariate.

### 3.3 Descriptive Statistics

| Statistic | Close (IDR) | Volume (shares) |
|---|---|---|
| Mean | 5,312 | 94.9 million |
| Median | 5,239 | 76.9 million |
| Std. deviation | 2,250 | 85.1 million |
| Minimum | 1,755 | 0 |
| Maximum | 9,932 | 1.43 billion |

Daily returns (percentage change of Close):

| Statistic | Value |
|---|---|
| Mean | 0.049% |
| Std. deviation | 1.589% |
| Minimum | -14.81% (16 Oct 2026) |
| Maximum | +17.33% (26 Mar 2020) |
| Kurtosis (excess) | 10.52 |

### 3.4 Key Observations from Exploratory Analysis

1. **Trend phases.** The price rose from about Rp2,000 in 2015 to a peak near
   Rp10,000 in late 2024, then fell by roughly 40-50% through 2026. The 30-day
   moving average is currently below the 200-day moving average.
2. **Heavy-tailed returns.** An excess kurtosis of 10.52 means extreme daily
   moves occur far more often than a normal distribution would suggest. Return
   volatility also clusters, notably in early 2020 and in 2025-2026.
3. **High persistence.** The autocorrelation of the closing price remains about
   0.95 at lag 60, which indicates a non-stationary, trending series.
4. **Volume spikes.** Trading volume is stable for most of the period, with
   occasional spikes. The largest ones occur in 2026, together with the price
   decline.
5. **Yearly distribution.** The median yearly closing price increases every
   year from 2015 to 2024 and decreases in 2025 and 2026.

(Insert figures here: price with moving averages, volume, daily return and
histogram, yearly boxplot, autocorrelation plot.)

### 3.5 Data Quality and Cleaning

| Check | Result |
|---|---|
| Missing values | None |
| Duplicate dates | None |
| Chronological order | Correct |
| OHLC consistency (Low <= Close <= High) | No violations |
| Days with zero volume | 69 |
| Gaps longer than 5 days | 12 (consistent with long exchange holidays) |

The 69 zero-volume days have identical Open, High, Low, and Close values, which
suggests no actual trading took place. They were **removed** so that artificial
zero returns do not enter the model. After removal 2,860 observations remain.
The two extreme daily returns (-14.81% and +17.33%) were **kept**, because
removing them would hide the heavy-tailed behavior that characterizes the data.

### 3.6 Data Splitting

The data is split chronologically, without shuffling:

| Split | Observations | Period | Close range (IDR) |
|---|---|---|---|
| Train (70%) | 2,001 | 2015-01-02 to 2023-04-14 | 1,755 - 8,014 |
| Validation (15%) | 430 | 2023-04-17 to 2025-02-10 | - |
| Test (15%) | 429 | 2025-02-11 to 2026-11-27 | 4,788 - 9,114 |

Each sample consists of a window of the previous 60 trading days. The
validation and test windows start with context from the preceding split, so no
observation is lost. This gives 1,941 training, 430 validation, and 429 test
windows. The train, validation, and test periods differ in market conditions:
the model is trained mostly on an uptrend and tested on a falling, more
volatile market.

## 4. PERFORMANCE ANALYSIS

### 4.1 Evaluation Setup

All models predict the next-day price change, which is converted back to
rupiah before scoring. Four metrics are reported on the test set:

- **MAE:** mean absolute error in rupiah.
- **RMSE:** root mean squared error in rupiah (penalizes large errors more).
- **MAPE:** mean absolute percentage error.
- **Directional accuracy:** share of days where the predicted direction
  (up or down relative to today's price) matches the actual direction. A value
  near 50% is no better than a coin flip. It is not defined for the naive
  baseline, which always predicts no change.

Both architectures use the same design (one recurrent layer, dropout 0.2, linear
output layer initialized at zero, Huber loss, Adam optimizer with early stopping
on validation loss). The number of units (16, 32, 64) was selected on the
validation set using the ensemble average of three random seeds (1, 2, 3).
The test set was used only once, for the selected configuration.

### 4.2 Validation Results (Model Selection)

| Model | 16 units | 32 units | 64 units |
|---|---|---|---|
| Naive baseline | 83.9 | 83.9 | 83.9 |
| SimpleRNN | 84.1 | 84.2 | 83.8 |
| LSTM | 83.5 | 83.4 | 83.3 |

(Validation MAE in rupiah.) The number of units hardly changes the result: all
values lie within Rp0.9 of each other. 64 units was selected for both models.

### 4.3 Test Results

| Model | MAE | RMSE | MAPE (%) | Dir. acc. (%) |
|---|---|---|---|---|
| Naive (baseline) | 105.32 | 146.26 | 1.56 | - |
| SimpleRNN, seed 1 | 105.49 | 146.37 | 1.56 | 48.72 |
| SimpleRNN, seed 2 | 105.30 | 146.26 | 1.56 | 49.88 |
| SimpleRNN, seed 3 | 105.02 | 146.60 | 1.55 | 49.18 |
| **SimpleRNN, ensemble** | **105.24** | **146.37** | **1.56** | **48.02** |
| LSTM, seed 1 | 105.40 | 146.14 | 1.56 | 47.79 |
| LSTM, seed 2 | 106.17 | 146.83 | 1.57 | 46.85 |
| LSTM, seed 3 | 105.61 | 146.18 | 1.56 | 47.79 |
| **LSTM, ensemble** | **105.65** | **146.30** | **1.56** | **46.85** |

### 4.4 SimpleRNN vs. LSTM

Mean and standard deviation across the three seeds:

| Metric | SimpleRNN | LSTM | p-value (Welch t-test) |
|---|---|---|---|
| MAE (IDR) | 105.27 ± 0.24 | 105.73 ± 0.40 | 0.18 |
| RMSE (IDR) | 146.41 ± 0.17 | 146.38 ± 0.39 | 0.92 |
| Directional accuracy (%) | 49.26 ± 0.58 | 47.48 ± 0.54 | 0.02 |

SimpleRNN and LSTM do not differ meaningfully in MAE or RMSE. The directional
accuracy difference is nominally significant across seeds, but this test only
captures the randomness of training on one fixed test set, not the sampling
uncertainty of the test set itself. With 429 test days, the 95% interval of a
directional accuracy around 50% is roughly +/- 4.7 percentage points, so both
values are statistically indistinguishable from chance.

### 4.5 Discussion

1. **Neither model beats the naive baseline.** The ensemble MAE of SimpleRNN
   (Rp105.24) and LSTM (Rp105.65) differs from the baseline (Rp105.32) by less
   than Rp0.5 (under 0.5%), which is smaller than the variation between seeds.
   The low MAPE of 1.56% reflects how persistent the price is from day to day,
   not forecasting skill.
2. **No directional skill.** Directional accuracy ranges from 46.9% to 49.9%,
   consistent with random guessing.
3. **The results are insensitive to model capacity.** Changing the number of
   units from 16 to 64 changes the validation MAE by at most Rp0.4, and the
   two architectures give nearly identical results. This is what we would
   expect if the models learn to predict changes close to zero, which is
   equivalent to the naive forecast (see the predicted vs. actual change plot).
4. **Consistency with the exploratory analysis.** The high autocorrelation of
   prices comes from the trend alone, and daily returns behave close to noise
   with heavy tails. This is in line with the weak-form efficient market
   hypothesis: the past 60 days of prices carry little usable information about
   tomorrow's change.
5. **Harder test conditions.** Naive error rises from a MAPE of 0.97% on the
   validation set to 1.56% on the test set, because the test period (2025-2026)
   is a falling and more volatile market, including the largest daily drop in
   the data (-14.81%).

### 4.6 Conclusion

For next-day forecasting of BBCA.JK using only the closing price, both SimpleRNN
and LSTM perform on par with the naive baseline and show no directional skill.
The two architectures cannot be distinguished from each other on this task.
These results are limited to one stock, one feature, a one-day horizon, and a
single chronological split. Possible extensions are adding features (volume,
rolling volatility), forecasting volatility instead of price direction, and
evaluating with walk-forward validation.