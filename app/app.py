import streamlit as st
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

# Reload original dataset for dropdowns
original_df = pd.read_csv(
    "data/cleaned_data/cleaned_data.csv"
)

st.title(
    "Farmer Crop Price Prediction System"
)

st.write(
    "Predict crop market prices using AI"
)

# Dropdown Inputs
state = st.selectbox(
    "Select State",
    sorted(original_df["STATE"].unique())
)

district = st.selectbox(
    "Select District",
    sorted(original_df["District Name"].unique())
)

market = st.selectbox(
    "Select Market",
    sorted(original_df["Market Name"].unique())
)

commodity = st.selectbox(
    "Select Commodity",
    sorted(original_df["Commodity"].unique())
)

# Prediction Button
if st.button("Predict Price"):

    state_encoded = le_state.transform(
        [state]
    )[0]

    district_encoded = le_district.transform(
        [district]
    )[0]

    market_encoded = le_market.transform(
        [market]
    )[0]

    commodity_encoded = le_commodity.transform(
        [commodity]
    )[0]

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

    st.success(
        f"Predicted Modal Price: ₹{prediction[0]:.2f}"
    )