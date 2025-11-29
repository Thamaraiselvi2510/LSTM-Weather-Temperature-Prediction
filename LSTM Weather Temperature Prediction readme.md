# LSTM Weather Temperature Prediction

## Project Overview
This project uses a **Long Short-Term Memory (LSTM)** neural network to predict **daily temperatures** based on historical weather data. The model can forecast the next 7 days of temperature.

The workflow includes:
- Loading and preprocessing weather data
- Scaling and creating sequences for LSTM input
- Training an LSTM model
- Making predictions and visualizing results
- Forecasting future temperatures

## Features
- Predicts future temperature using historical data
- Visual comparison of actual vs predicted temperatures
- Forecast for the next 7 days
- Easy-to-understand LSTM model architecture

## Requirements
- Python 3.x
- Libraries:
  - `numpy`
  - `pandas`
  - `matplotlib`
  - `scikit-learn`
  - `tensorflow`

Install dependencies via pip:
```bash
pip install numpy pandas matplotlib scikit-learn tensorflow
```

## Dataset
- Dataset file: `cleaned_weather.csv`
- Temperature column: `T`
- Ensure the CSV is cleaned and contains historical daily temperature values.

## Code Overview

### 1. Data Loading
```python
data = pd.read_csv("Downloads/cleaned_weather.csv")
temperature_data = data['T'].values.reshape(-1, 1)
```

### 2. Scaling
```python
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(temperature_data)
```

### 3. Create Sequences
```python
def create_sequences(data, seq_length):
    X, Y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        Y.append(data[i + seq_length])
    return np.array(X), np.array(Y)
```

### 4. LSTM Model
```python
model = Sequential()
model.add(LSTM(64, activation='relu', input_shape=(sequence_length, 1)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mean_squared_error')
```

### 5. Training
```python
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.1)
```

### 6. Predictions
- Plot actual vs predicted temperatures
- Forecast next 7 days
```python
plt.plot(y_test_actual, label="Actual Temperature")
plt.plot(predicted_actual, label="Predicted Temperature")
```

## Results
- The model outputs a **graph comparing actual vs predicted temperatures**
- It also prints and plots the **forecast for the next 7 days**.

## Example Forecast Output
```
Next 7 Days Temperature Forecast:
Day 1: 25.32°C
Day 2: 26.11°C
Day 3: 24.88°C
...
```

## License
This project is open-source and free to use under the MIT License.

