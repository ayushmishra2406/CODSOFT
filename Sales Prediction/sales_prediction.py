# Sales Prediction using Machine Learning
# CodSoft Machine Learning Internship
# Developed by: Ayush Mishra

# Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load Dataset

print("=" * 60)
print("Loading Advertising Dataset...")
print("=" * 60)

df = pd.read_csv("Dataset/advertising.csv")

print("\nDataset Loaded Successfully!")

print("\nFirst 5 Rows\n")
print(df.head())

# Dataset Information

print("\n" + "=" * 60)
print("Dataset Information")
print("=" * 60)

print("Shape:", df.shape)

print("\nColumns:")

print(df.columns)

print("\nDataset Info:\n")

df.info()

print("\n" + "=" * 60)
print("Missing Values")
print("=" * 60)

print(df.isnull().sum())

# Data Cleaning

print("\nDataset is already clean. No missing values found.")

# Exploratory Data Analysis

# TV Distribution

plt.figure(figsize=(6,4))

plt.hist(df["TV"], bins=20)

plt.title("TV Advertising Distribution")
plt.xlabel("TV Advertising Budget")
plt.ylabel("Frequency")

plt.savefig("screenshots/tv_distribution.png")

plt.close()


# Radio Distribution

plt.figure(figsize=(6,4))

plt.hist(df["Radio"], bins=20)

plt.title("Radio Advertising Distribution")
plt.xlabel("Radio Advertising Budget")
plt.ylabel("Frequency")

plt.savefig("screenshots/radio_distribution.png")

plt.close()


# Newspaper Distribution

plt.figure(figsize=(6,4))

plt.hist(df["Newspaper"], bins=20)

plt.title("Newspaper Advertising Distribution")
plt.xlabel("Newspaper Advertising Budget")
plt.ylabel("Frequency")

plt.savefig("screenshots/newspaper_distribution.png")

plt.close()


# Sales Distribution

plt.figure(figsize=(6,4))

plt.hist(df["Sales"], bins=20)

plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")

plt.savefig("screenshots/sales_distribution.png")

plt.close()


# TV vs Sales

plt.figure(figsize=(6,4))

plt.scatter(df["TV"], df["Sales"])

plt.title("TV Advertising vs Sales")
plt.xlabel("TV Advertising")
plt.ylabel("Sales")

plt.savefig("screenshots/tv_vs_sales.png")

plt.close()


# Radio vs Sales

plt.figure(figsize=(6,4))

plt.scatter(df["Radio"], df["Sales"])

plt.title("Radio Advertising vs Sales")
plt.xlabel("Radio Advertising")
plt.ylabel("Sales")

plt.savefig("screenshots/radio_vs_sales.png")

plt.close()


# Newspaper vs Sales

plt.figure(figsize=(6,4))

plt.scatter(df["Newspaper"], df["Sales"])

plt.title("Newspaper Advertising vs Sales")
plt.xlabel("Newspaper Advertising")
plt.ylabel("Sales")

plt.savefig("screenshots/newspaper_vs_sales.png")

plt.close()

# Feature Engineering

X = df.drop("Sales", axis=1)

y = df["Sales"]

print("\nFeature Matrix Shape:", X.shape)
print("Target Shape:", y.shape)

# Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Model Training

model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# Predictions

predictions = model.predict(X_test)

# Model Evaluation

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print("=" * 60)
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R² Score:", r2)

# Actual vs Predicted Sales

plt.figure(figsize=(6,4))

plt.scatter(y_test, predictions)

plt.title("Actual vs Predicted Sales")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")

plt.savefig("screenshots/actual_vs_predicted.png")

plt.close()


# Feature Importance (Regression Coefficients)

coefficients = pd.Series(
    model.coef_,
    index=X.columns
)

plt.figure(figsize=(6,4))

coefficients.plot(kind="bar")

plt.title("Feature Importance (Regression Coefficients)")
plt.xlabel("Advertising Medium")
plt.ylabel("Coefficient Value")

plt.savefig("screenshots/feature_importance.png")

plt.close()

print("\n" + "=" * 60)
print("Project Completed Successfully!")
print("=" * 60)

print(f"Final R² Score: {r2:.4f}")