# =========================================================
# Stock Market Analysis and Prediction Project
# =========================================================

# -----------------------------
# Import Libraries
# -----------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# Download Stock Data
# -----------------------------

stock = "AAPL"

df = yf.download(stock, start="2020-01-01", end="2025-01-01")

print("\nFirst 5 Rows:")
print(df.head())

# -----------------------------
# Data Cleaning
# -----------------------------

df.dropna(inplace=True)

# -----------------------------
# Visualize Closing Price
# -----------------------------

plt.figure(figsize=(12,6))

plt.plot(df['Close'])

plt.title("Apple Stock Closing Price")
plt.xlabel("Date")
plt.ylabel("Price")

plt.savefig("visuals/closing_price.png")

plt.show()

# -----------------------------
# Moving Average
# -----------------------------

df['MA_50'] = df['Close'].rolling(window=50).mean()

plt.figure(figsize=(12,6))

plt.plot(df['Close'], label='Closing Price')
plt.plot(df['MA_50'], label='50-Day Moving Average')

plt.legend()

plt.title("Closing Price vs Moving Average")

plt.savefig("visuals/moving_average.png")

plt.show()

# -----------------------------
# Feature Engineering
# -----------------------------

df['Next_Day_Close'] = df['Close'].shift(-1)

df.dropna(inplace=True)

X = df[['Open', 'High', 'Low', 'Volume']]
y = df['Next_Day_Close']

# -----------------------------
# Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Train Model
# -----------------------------

model = LinearRegression()

model.fit(X_train, y_train)

# -----------------------------
# Predictions
# -----------------------------

predictions = model.predict(X_test)

# -----------------------------
# Model Evaluation
# -----------------------------

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(f"Mean Squared Error: {mse:.2f}")
print(f"R2 Score: {r2:.4f}")

# -----------------------------
# Visualization
# -----------------------------

plt.figure(figsize=(10,6))

plt.scatter(y_test, predictions)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted Stock Prices")

plt.savefig("visuals/prediction_results.png")

plt.show()

# -----------------------------
# Insights
# -----------------------------

print("\n==============================")
print("KEY INSIGHTS")
print("==============================")

print("""
1. Stock prices show long-term upward trends.

2. Moving averages help smooth fluctuations.

3. Volume impacts price movement.

4. Linear Regression predicts future closing prices.

5. High R2 score indicates better prediction performance.
""")

print("\nProject Completed Successfully!")