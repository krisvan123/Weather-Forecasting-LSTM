# Weather Forecasting with RNN and LSTM

Predicting the air temperature **24 hours ahead** from the last **72 hours** of weather-station data, and comparing a SimpleRNN, an LSTM and a stacked LSTM against a naive baseline.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/krisvan123/Weather-Forecasting-LSTM/blob/main/LSTM_Weather_Forecasting.ipynb)

**Author:** Kristian Novan (2802458560), Computer Science, BINUS University

| Model | Test MAE (°C) | Test RMSE (°C) | vs. baseline | Parameters |
|---|---|---|---|---|
| Naive baseline | 2.380 | 3.096 | – | 0 |
| **SimpleRNN** | **2.092** | **2.649** | **−12.1 %** | 5,441 |
| LSTM | 2.201 | 2.793 | −7.5 % | 21,569 |
| Stacked LSTM | 2.573 | 3.425 | +8.1 % (worse) | 33,953 |

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [Conclusion](#6-conclusion)
7. [References](#7-references)

---

## 1. Introduction

Many real-world signals are **sequential**: what happens next depends on what happened before. A **Recurrent Neural Network (RNN)** processes a sequence one step at a time and carries a hidden state `h_t` forward, so each step can use information from earlier steps:

```
h_t = tanh(W_x · x_t + W_h · h_{t-1} + b)
```

A plain RNN has a known weakness. During backpropagation through time, the gradient is multiplied by the same weight matrix at every step, so over long sequences it shrinks toward zero (**vanishing gradient**) or blows up (**exploding gradient**). In practice a SimpleRNN struggles to learn dependencies that are far back in the sequence.

**Long Short-Term Memory (LSTM)** addresses this with a separate **cell state** `c_t` and three gates that decide what to forget, what to write and what to output:

| Gate | Formula | Role |
|---|---|---|
| Forget | `f_t = σ(W_f·[h_{t-1}, x_t] + b_f)` | what to erase from memory |
| Input | `i_t = σ(W_i·[h_{t-1}, x_t] + b_i)` | what new information to write |
| Candidate | `c̃_t = tanh(W_c·[h_{t-1}, x_t] + b_c)` | the new content |
| Cell update | `c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t` | additive update, so gradients flow |
| Output | `o_t = σ(W_o·[h_{t-1}, x_t] + b_o)`, `h_t = o_t ⊙ tanh(c_t)` | what to expose as output |

Because the cell state is updated **additively**, gradients can travel across many time steps. This project tests in practice whether that advantage pays off on a real forecasting problem.

## 2. Case Description

**Problem: short-term temperature forecasting.**

Accurate next-day temperature forecasts matter for agriculture (frost warnings), energy companies (heating and cooling demand), logistics and public health (heat-wave alerts). Physical weather models are expensive to run; a data-driven model trained on one station's history is a cheap complement.

Weather is sequential data, so the order of readings matters. For example, a steady drop in air pressure over several hours often signals an incoming weather front and a change in temperature.

**Task definition (supervised regression):**

| | |
|---|---|
| **Input** | the last **72 hours** (hourly) of **19 features**: pressure, temperature, humidity, vapour pressure, air density, wind, and time-of-day / time-of-year signals |
| **Output** | the air temperature (°C) **24 hours after** the last input hour |
| **Metrics** | MAE (mean absolute error, °C) as the main metric, and RMSE (°C) |
| **Success criterion** | beat the **naive baseline**: "the temperature 24 hours from now will be the same as now" |

The baseline matters because temperature has a strong daily cycle, so "same time yesterday" is already a good guess. A model is only useful if it learns *changes in the weather* on top of that cycle.

## 3. Data Description

**Dataset:** Jena Climate 2009–2016, recorded by the weather station of the [Max Planck Institute for Biogeochemistry](https://www.bgc-jena.mpg.de/wetter/) in Jena, Germany.
**Download:** [jena_climate_2009_2016.csv.zip](https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip) (hosted by the TensorFlow team; the notebook downloads it automatically).

| Property | Value |
|---|---|
| Period | 1 Jan 2009 – 1 Jan 2017 |
| Raw size | 420,551 rows × 15 columns, one reading every 10 minutes |
| After cleaning | 70,037 hourly rows × 19 features |
| Missing values | none |

| Column | Meaning | Unit |
|---|---|---|
| `Date Time` | timestamp | – |
| `p (mbar)` | air pressure | mbar |
| `T (degC)` | air temperature (**target**) | °C |
| `Tpot (K)` | potential temperature | K |
| `Tdew (degC)` | dew point temperature | °C |
| `rh (%)` | relative humidity | % |
| `VPmax`, `VPact`, `VPdef (mbar)` | saturation, actual and deficit vapour pressure | mbar |
| `sh (g/kg)` | specific humidity | g/kg |
| `H2OC (mmol/mol)` | water vapour concentration | mmol/mol |
| `rho (g/m**3)` | air density | g/m³ |
| `wv`, `max. wv (m/s)` | wind speed and maximum wind speed | m/s |
| `wd (deg)` | wind direction | degrees |

### Exploratory analysis

![Temperature over the full period and over 10 days](images/01_temperature.png)

The temperature has a strong **yearly** cycle (top) and a strong **daily** cycle (bottom). Both are important patterns for the model to learn.

![Feature correlation](images/02_correlation.png)

The temperature is almost perfectly correlated with `Tpot` and `VPmax` and strongly negatively correlated with the air density `rho`. Several humidity measures are nearly duplicates of each other. Pressure and wind are almost uncorrelated with the temperature, so they add independent information that can help predict *changes* in the weather. (The correlation is computed before the −9999 wind errors are removed.)

### Data cleaning and preprocessing

| Step | Why |
|---|---|
| Removed **327 duplicated timestamps** and sorted by time | the raw file contains repeated and out-of-order rows; windows must be in time order |
| Resampled to **hourly** (kept the reading at minute :00) | 10-minute resolution is unnecessary for a 24-hour forecast and 6× slower to train |
| Replaced wind speeds of **−9999** with 0 | −9999 is a sensor error code, not a real wind speed |
| Converted wind speed + direction into **x/y vectors** | direction in degrees is circular (359° and 1° are neighbours) |
| Added **sin/cos of time of day and time of year** | the network has no notion of the clock or the calendar otherwise |
| **Chronological split:** 70 % train (2009 – Aug 2014), 20 % validation (Aug 2014 – Mar 2016), 10 % test (Mar – Dec 2016) | shuffling before splitting would leak the future into training |
| **Standardised** using the training mean and standard deviation only | avoids leaking test statistics into training |
| **Sliding windows**: 72 h input → temperature 24 h after the last input hour | turns the series into supervised samples of shape `(72, 19)` |

## 4. Performance Analysis

### Models

| Model | Architecture | Parameters |
|---|---|---|
| Naive baseline | prediction = current temperature | 0 |
| SimpleRNN | SimpleRNN(64) → Dense(1) | 5,441 |
| LSTM | LSTM(64) → Dense(1) | 21,569 |
| Stacked LSTM | LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(1) | 33,953 |

All models were trained with Adam (learning rate 0.001), MSE loss, batch size 256, up to 20 epochs, with **EarlyStopping** (patience 3, best weights restored) and **ReduceLROnPlateau** on the validation MAE.

### Results on the test set (Mar – Dec 2016)

| Model | Test MAE (°C) | Test RMSE (°C) | vs. baseline | Epochs trained |
|---|---|---|---|---|
| Naive baseline | 2.380 | 3.096 | – | – |
| **SimpleRNN** | **2.092** | **2.649** | **−12.1 %** | 13 |
| LSTM | 2.201 | 2.793 | −7.5 % | 7 |
| Stacked LSTM | 2.573 | 3.425 | +8.1 % (worse) | 7 |

![Test MAE per model](images/04_test_mae.png)

### Learning curves

![Training vs validation MAE](images/03_learning_curves.png)

### Forecast vs actual

![Predicted vs actual temperature, two weeks of the test set](images/05_forecast_vs_actual.png)

### Error analysis

![Error distribution and MAE per month](images/06_error_analysis.png)

### Discussion

1. **The baseline is strong.** Because temperature follows a daily cycle, "same as now" is only about 2.4 °C off on average. A model has to learn *changes in the weather* to beat it.
2. **Both single-layer recurrent models beat the baseline.** The SimpleRNN lowered the test MAE by about 12 % and the LSTM by about 8 %. They use the trends in pressure, humidity and wind over the last three days, which the baseline ignores.
3. **The LSTM did not beat the SimpleRNN.** The learning curves explain why: the LSTM's training error keeps falling while its validation error stops improving after epoch 4, so it starts **overfitting** after only a few epochs. With about 4× more parameters (21.6 k vs 5.4 k) it memorises the training years faster. The SimpleRNN's train and validation curves stay close together, so it generalises better. The LSTM's main advantage, remembering information across long sequences, matters less here because most of the useful signal for tomorrow's temperature is in the **most recent hours**, which a SimpleRNN can still reach without suffering from vanishing gradients.
4. **More capacity made things worse.** The stacked LSTM overfits the most: its validation MAE never got below the baseline, and its test MAE (2.57 °C) is worse than the naive forecast. Its error histogram also shows a long tail of predictions that are far too cold.
5. **Where the errors come from.** The models follow the daily cycle well but **underestimate hot peaks** (for example the 29–30 °C days in July 2016) and react late to sudden weather changes. Monthly MAE ranges from about 1.5 °C (March) to 2.5 °C (December).

> **Note on reproducibility:** these numbers come from one training run on CPU with a fixed random seed. Re-running, especially on a GPU in Colab, gives slightly different values, and because the SimpleRNN and the LSTM are close, their order can swap.

**Limitations and future work**

- Regularise the LSTMs more (dropout, fewer units, weight decay) or train on more data to reduce overfitting.
- A single station cannot see weather systems arriving from elsewhere; adding neighbouring stations would help.
- Predict the whole next 24 hours (sequence-to-sequence) instead of a single point.
- Try a 1D-CNN front-end or an attention/Transformer model.

## 5. Coding

### Repository structure

```
Weather-Forecasting-LSTM/
├── LSTM_Weather_Forecasting.ipynb   # full project: data, preprocessing, models, evaluation (with outputs)
├── images/                          # figures used in this README
├── requirements.txt
└── README.md
```

### How to run

**Google Colab (recommended)**

1. Click the **Open in Colab** badge at the top of this page.
2. Select `Runtime ▸ Change runtime type ▸ T4 GPU`.
3. Select `Runtime ▸ Run all`. The dataset is downloaded automatically; the whole notebook takes about 5–10 minutes on a GPU.

**Locally**

```bash
git clone https://github.com/krisvan123/Weather-Forecasting-LSTM.git
cd Weather-Forecasting-LSTM
pip install -r requirements.txt
jupyter notebook LSTM_Weather_Forecasting.ipynb
```

### Key parts of the code

**Cleaning and feature engineering**

```python
df = raw.copy()
df.index = pd.to_datetime(df.pop("Date Time"), format="%d.%m.%Y %H:%M:%S")
df = df[~df.index.duplicated(keep="first")].sort_index()   # remove duplicate timestamps
df = df[df.index.minute == 0]                               # hourly data

for c in ["wv (m/s)", "max. wv (m/s)"]:
    df.loc[df[c] < 0, c] = 0.0                              # -9999 sensor errors

wd_rad = np.deg2rad(df.pop("wd (deg)"))
wv = df.pop("wv (m/s)")
df["Wx"], df["Wy"] = wv * np.cos(wd_rad), wv * np.sin(wd_rad)   # wind as a vector

sec = df.index.map(pd.Timestamp.timestamp).to_numpy()
df["day sin"] = np.sin(sec * 2 * np.pi / (24 * 3600))           # time-of-day signal
```

**Sliding windows (72 h input → temperature 24 h later)**

```python
LOOKBACK, HORIZON, BATCH = 72, 24, 256
DELAY = LOOKBACK + HORIZON - 1

def make_ds(X, y, shuffle=False):
    return keras.utils.timeseries_dataset_from_array(
        X[:-DELAY], targets=y[DELAY:], sequence_length=LOOKBACK,
        batch_size=BATCH, shuffle=shuffle, seed=SEED)
```

**Models**

```python
def build(kind):
    inp = keras.Input(shape=(LOOKBACK, N_FEAT))
    if kind == "SimpleRNN":
        x = layers.SimpleRNN(64)(inp)
    elif kind == "LSTM":
        x = layers.LSTM(64)(inp)
    else:  # Stacked LSTM
        x = layers.LSTM(64, return_sequences=True)(inp)
        x = layers.Dropout(0.2)(x)
        x = layers.LSTM(32)(x)
        x = layers.Dropout(0.2)(x)
    out = layers.Dense(1)(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return m
```

**Training**

```python
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_mae", patience=3, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_mae", factor=0.5, patience=2),
]
model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=callbacks)
```

The full code, including the baseline, evaluation and all plots, is in [`LSTM_Weather_Forecasting.ipynb`](LSTM_Weather_Forecasting.ipynb).

## 6. Conclusion

- **Problem:** forecast the temperature 24 hours ahead from 3 days of hourly sensor readings.
- **Data:** 8 years of real weather-station data, cleaned (duplicate timestamps, sensor errors), feature-engineered (wind vectors, cyclical time) and split chronologically.
- **Result:** the SimpleRNN (MAE 2.09 °C) and the LSTM (MAE 2.20 °C) both beat the naive baseline (2.38 °C), while the stacked LSTM overfitted and did worse than the baseline.
- **Lesson:** a more complex architecture is not automatically better. The LSTM's long-term memory gave no advantage here because the useful information is mostly in the last few hours, and its extra parameters led to overfitting. The theory holds, but whether it pays off depends on the data, so models should always be compared against a simple baseline.

## 7. References

1. Hochreiter, S. & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
2. Chollet, F. (2021). *Deep Learning with Python* (2nd ed.), Chapter 10: Deep learning for timeseries. Manning.
3. TensorFlow. *Time series forecasting* tutorial. https://www.tensorflow.org/tutorials/structured_data/time_series
4. Max Planck Institute for Biogeochemistry. Weather station Jena. https://www.bgc-jena.mpg.de/wetter/
