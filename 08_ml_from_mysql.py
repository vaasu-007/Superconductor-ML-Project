import mysql.connector
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 1: Connect to MySQL
connection = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Vasu1489:)",
    database="superconductor_db"
)

print("Connected to MySQL successfully!")

# Step 2: Retrieve dataset from MySQL
query = "SELECT * FROM superconductor_data"
df = pd.read_sql(query, connection)

connection.close()

print("Dataset retrieved from MySQL!")
print("Dataset shape:", df.shape)

# Step 3: Preprocess data
df = df.drop_duplicates()

X = df.drop("critical_temp", axis=1)
y = df["critical_temp"]

# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Step 5: Train Random Forest
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest model...")
model.fit(X_train, y_train)

# Step 6: Evaluate model
y_pred = model.predict(X_test)

print("\nMODEL EVALUATION")
print("----------------")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

print("\nMachine Learning using MySQL data completed!")