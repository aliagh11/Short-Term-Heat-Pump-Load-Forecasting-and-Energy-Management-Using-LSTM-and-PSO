# LSTM model for predicting 1-h time resolution HP energy consumption data
# Developed by Ali Aghadadashi - Researcher at Energy Engineering Department - Sharif University of Technology

# ----------------------------
# Import required libraries
# ----------------------------
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

import matplotlib.pyplot as plt

# -------------------
# 1. Load data
# -------------------
file_path = "D:\Research\Article 2 - Dr. Ali Farzi\Data\Heatpump loads\Data supply 1\Heat Profiles\S1_Customer_L_1.csv"
df = pd.read_csv(file_path)

# ----------------------------
# 2. Time parsing and ordering
# ----------------------------
df ["timestamp"] = pd.to_datetime(df["timestamp"])
df = df. sort_values("timestamp")
df = df.set_index("timestamp")

# -------------------------------------
# 2.1 visualization of time-series data (Culminative Energy Consumption)
# -------------------------------------
# HP culminative energy consumption vs time
plt.figure(figsize=(12,4))
plt.plot(df.index, df["heat_pump_energy_consumption"], color = "tab:blue", linewidth = 0.8)
plt.xlabel("Time")
plt.ylabel("Culminative Energy Consumption (kWh)")
plt.title("HP Culminative Energy Consumption vs Time")
plt.grid(True)
plt.tight_layout()
plt.show()

# Outdoor temp. vs time
plt.figure(figsize=(12,4))
plt.plot(df.index, df["external_temperature"], color = "tab:orange", linewidth = 0.8)
plt.xlabel("Time")
plt.ylabel("External Temperature (°C)")
plt.title("External Temperature vs Time")
plt.grid(True)
plt.tight_layout()
plt.show()

# All of 6 consumers HP energy consumption data in just 1 plot
plt.figure(figsize=(12, 5))

my_list = [1,2,3,4,5,7]
for i in my_list:
    df_i = pd.read_csv(f"D:\Research\Article 2 - Dr. Ali Farzi\Data\Heatpump loads\Data supply 1\Heat Profiles\S1_Customer_L_{i}.csv", parse_dates=["timestamp"])
    plt.plot(df_i["timestamp"], df_i["heat_pump_energy_consumption"], linewidth=0.8)

plt.xlabel("Time")
plt.ylabel("Cumulative Energy Consumption (kWh)")
plt.title("Cumulative Heat Pump Energy Consumption – All Customers")
plt.grid(True)
plt.tight_layout()
plt.show()

# ------------------------------------------------------
# 3. Convert culminative energy to interval energy (kWh)
# ------------------------------------------------------
df["interval_energy_kWh"] = df["heat_pump_energy_consumption"].diff()
df = df[df["interval_energy_kWh"] >= 0]

# -------------------------------------
# 3.1 visualization of time-series data (Interval Energy Consumption)
# -------------------------------------
# HP interval energy consumption vs time
plt.figure(figsize=(12,4))
plt.plot(df.index, df["interval_energy_kWh"], color = "tab:blue", linewidth = 0.8)
plt.xlabel("Time")
plt.ylabel("Interval Energy Consumption (kWh)")
plt.title("HP Interval Energy Consumption vs Time")
plt.grid(True)
plt.tight_layout()
plt.show()

# ----------------------------------------------------------------------------------------
# 3.2 Plotting just 1 year (entire 2013) for better visualization - 15-min time resolution
# ----------------------------------------------------------------------------------------
df_2013 = df.loc['2013-01-01':'2013-12-31']
df_2013 = df_2013[df_2013["interval_energy_kWh"] >= 0]

plt.figure(figsize=(12,4))
plt.scatter(df_2013.index, df_2013["interval_energy_kWh"], s=1, alpha=0.6, linewidths=0)
plt.xlabel("Time")
plt.ylabel("Interval Energy Consumption (kWh)")
plt.title("HP Interval Energy Consumption vs Time (2013) - 15 min interval")
plt.grid(True)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 3.3 Hourly aggregation (energy + temperature)
# ------------------------------------------------------------

hourly_df_2013 = df_2013.resample("1H").agg({
    "interval_energy_kWh": "sum",
    "external_temperature": "mean"
})

# Remove any potential NaNs
hourly_df_2013 = hourly_df_2013.dropna()

# ------------------------------------------------------------
# 4. Feature Selection
# ------------------------------------------------------------

features = ["interval_energy_kWh", "external_temperature"]
data = hourly_df_2013[features]

# -------------------------------------
# 5. Train / test split (chronological)
# -------------------------------------
train_size = int(len(data) * 0.7)
train_data = data.iloc[: train_size]
test_data = data.iloc[train_size :]

# --------------------------
# 6. Normalisation (Min-Max)
# --------------------------
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_data)
test_scaled = scaler.transform(test_data)

# ------------------------------
# 7. Create supervised sequences
# ------------------------------
def create_sequences(data, look_back):
    X, y = [], []
    for i in range(look_back, len(data)): #look back to end (25 looks at 1)
        X.append(data[i - look_back:i, :])
        y.append(data[i, 0]) # next-hour energy (one-step ahead)
    return np.array(X), np.array(y)

LOOK_BACK = 24 #previous 24 hours

X_train, y_train = create_sequences(train_scaled, LOOK_BACK)
X_test, y_test = create_sequences(test_scaled, LOOK_BACK)

# ------------------------
# 8. LSTM model definition
# ------------------------
model = Sequential([
    LSTM(
        units = 50,
        activation = "sigmoid",
        input_shape = (X_train.shape[1], X_train.shape[2])
    ),
    Dense(1)
])

# ----------------
# 9. Compile model
# ----------------
model.compile(
    optimizer = "adam",
    loss = "mse"
)

# ------------------------------------------------------------
# 10. Training configuration
# ------------------------------------------------------------
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

# ------------------------------------------------------------
# 11. Train model
# ------------------------------------------------------------
model.fit(
     X_train,
     y_train,
     epochs=20,
     batch_size=32,
     validation_split=0.1,
     callbacks=[early_stopping],
     shuffle=False
 )

# ------------------------------------------------------------
# 12. Prediction
# ------------------------------------------------------------
y_pred_scaled = model.predict(X_test)

# ------------------------------------------------------------
# 13. Inverse scaling for evaluation
# ------------------------------------------------------------
# To compute MAPE in physical units (kWh)
# Append dummy temperature column for inverse transform

dummy_temp = np.zeros((len(y_test), 1))
y_test_full = np.hstack((y_test.reshape(-1, 1), dummy_temp))
y_pred_full = np.hstack((y_pred_scaled, dummy_temp))

y_test_kwh = scaler.inverse_transform(y_test_full)[:, 0]
y_pred_kwh = scaler.inverse_transform(y_pred_full)[:, 0]

# ------------------------------------------------------------
# 15. MAPE calculation (PRIMARY METRIC)
# ------------------------------------------------------------

def mean_absolute_percentage_error(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Remove zero-load hours (common in heat pump data)
    mask = y_true != 0
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

# Example:
mape = mean_absolute_percentage_error(y_test_kwh, y_pred_kwh)
print(f"LSTM Test MAPE: {mape:.2f}%")

# ============================================================
# End of script
# ============================================================