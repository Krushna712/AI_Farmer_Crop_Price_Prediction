import pandas as pd

df = pd.read_csv(
    "data/raw_data/crop_prices.csv"
)

print(df.head())

print(df.columns)

print(df.shape)

print(df.info())

print(df["Crop"])

pune = df[df["Market"] == "Pune"]

print(pune)

high_price = df[df["Price"] > 25]

print(high_price)