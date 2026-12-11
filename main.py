"""
Programming and Tools Project
Dataset:Skin Cancer Diagnostic Features
Purpose: Data inspection, preprocessing, exploratory analysis, and ML classification.

"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Read the dataset
data = pd.read_csv("dataset/toolsdataset.csv")

# Show basic information about the dataset
print("First 5 rows:")
print(data.head())

print("\\nDataset shape:")
print(data.shape)

print("\\nColumn names:")
print(data.columns)

print("\\nDataset information:")
print(data.info())

print("\\nMissing values:")
print(data.isnull().sum())

print("\\nDuplicate rows:")
print(data.duplicated().sum())

print("\\nBasic statistics:")
print(data.describe())

# Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# Convert feature columns to numeric values
X = X.apply(pd.to_numeric, errors="coerce")

# Fill missing values using the median
imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale the feature values
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\\nTraining data shape:")
print(X_train.shape)

print("\\nTesting data shape:")
print(X_test.shape)

print("\\nPreprocessing completed successfully.")
