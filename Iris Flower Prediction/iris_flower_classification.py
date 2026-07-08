# Iris Flower Classification using Machine Learning

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# Load Dataset

df = pd.read_csv("Dataset/IRIS.csv")

print("Dataset Loaded Successfully!\n")

print(df.head())


# Dataset Information

print("\nShape of Dataset:", df.shape)

print("\nColumn Names:\n")

print(df.columns)

print("\nDataset Information:\n")

df.info()

print("\nMissing Values:\n")

print(df.isnull().sum())

# Data Cleaning

print("\nDataset is already clean. No missing values found.")

# Exploratory Data Analysis

# Species Distribution

plt.figure(figsize=(6,4))

df["species"].value_counts().plot(kind="bar")

plt.title("Species Distribution")
plt.xlabel("Species")
plt.ylabel("Count")

plt.savefig("screenshots/species_distribution.png")

plt.close()


# Sepal Length Distribution

plt.figure(figsize=(6,4))

plt.hist(df["sepal_length"], bins=10)

plt.title("Sepal Length Distribution")
plt.xlabel("Sepal Length")
plt.ylabel("Frequency")

plt.savefig("screenshots/sepal_length_distribution.png")

plt.close()

# Feature Engineering

encoder = LabelEncoder()

df["species"] = encoder.fit_transform(df["species"])

X = df.drop("species", axis=1)

y = df["species"]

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

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# Predictions

predictions = model.predict(X_test)
# Model Evaluation

accuracy = accuracy_score(y_test, predictions)

cm = confusion_matrix(y_test, predictions)

print("\nAccuracy:", accuracy)

print("\nConfusion Matrix:\n")
print(cm)

print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

# Confusion Matrix

plt.figure(figsize=(6,4))

plt.imshow(cm, cmap="Blues")

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.colorbar()

plt.savefig("screenshots/confusion_matrix.png")

plt.close()


# Feature Importance

feature_importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(8,5))

feature_importance.plot(kind="bar")

plt.title("Feature Importance")

plt.savefig("screenshots/feature_importance.png")

plt.close()
print("\nProject Completed Successfully!")
print("Final Accuracy:", accuracy)