
# ==========================================
# SUPERCONDUCTOR ML PROJECT
# STEP 4: DATA PREPROCESSING
# ==========================================

import pandas as pd

from sklearn.model_selection import train_test_split

# 1. Load dataset
df = pd.read_csv("train.csv")

print("Original Dataset Shape:", df.shape)


# 2. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())


# 3. Separate input features and target variable

X = df.drop("critical_temp", axis=1)

y = df["critical_temp"]


print("\nInput Features Shape:", X.shape)
print("Target Variable Shape:", y.shape)


# 4. Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# 5. Display the results

print("\nTRAINING AND TESTING DATA")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


print("\nData preprocessing completed successfully!")
