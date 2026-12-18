
# ==========================================
# SUPERCONDUCTOR MACHINE LEARNING PROJECT
# STEP 2: DATA LOADING AND EXPLORATION
# ==========================================

import pandas as pd
import numpy as np

# 1. Load the dataset
df = pd.read_csv("train.csv")

# 2. Display the first five records
print("\nFIRST FIVE RECORDS:")
print(df.head())

# 3. Display dataset dimensions
print("\nDATASET SHAPE:")
print(df.shape)

# 4. Display column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# 5. Display information about the dataset
print("\nDATASET INFORMATION:")
df.info()

# 6. Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum().sum())

# 7. Display statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# 8. Display target variable information
print("\nTARGET VARIABLE:")
print(df["critical_temp"].describe())
