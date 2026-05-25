import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv(
    "data/cleaned_data/cleaned_data.csv"
)

# Load model
model = joblib.load(
    "models/price_prediction_model.pkl"
)

# Label Encoding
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

# User Inputs
state = input("Enter State: ")
district = input("Enter District: ")
market = input("Enter Market: ")
commodity = input("Enter Commodity: ")

# Convert user input into numbers
state_encoded = le_state.transform([state])[0]
district_encoded = le_district.transform([district])[0]
market_encoded = le_market.transform([market])[0]
commodity_encoded = le_commodity.transform([commodity])[0]

# Prediction
input_data = pd.DataFrame(
    [[
        state_encoded,
        district_encoded,
        market_encoded,
        commodity_encoded
    ]],
    columns=[
        "STATE",
        "District Name",
        "Market Name",
        "Commodity"
    ]
)

prediction = model.predict(input_data)
print(
    "Predicted Modal Price:",
    prediction[0]
)