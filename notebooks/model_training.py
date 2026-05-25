import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error

import joblib

# Load cleaned dataset
df = pd.read_csv(
    "data/cleaned_data/cleaned_data.csv"
)

# Select important columns
df = df[
    [
        "STATE",
        "District Name",
        "Market Name",
        "Commodity",
        "Modal_Price"
    ]
]

# Convert text columns into numbers
le_state = LabelEncoder()
le_district = LabelEncoder()
le_market = LabelEncoder()
le_commodity = LabelEncoder()

df["STATE"] = le_state.fit_transform(df["STATE"])

df["District Name"] = le_district.fit_transform(
    df["District Name"]
)

df["Market Name"] = le_market.fit_transform(
    df["Market Name"]
)

df["Commodity"] = le_commodity.fit_transform(
    df["Commodity"]
)

# Features (inputs)
X = df[
    [
        "STATE",
        "District Name",
        "Market Name",
        "Commodity"
    ]
]

# Target (output)
y = df["Modal_Price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = RandomForestRegressor()

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy check
error = mean_absolute_error(y_test, predictions)

print("Mean Absolute Error:", error)

# Save model
joblib.dump(
    model,
    "models/price_prediction_model.pkl"
)

print("Model trained and saved successfully")