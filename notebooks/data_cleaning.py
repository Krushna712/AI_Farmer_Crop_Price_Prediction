import pandas as pd

df = pd.read_csv(
    "data/raw_data/Agriculture_price_dataset.csv"
)

print(df.head())

print(df.columns)

print(df.shape)

print(df.info())

print(df.isnull().sum())

df.dropna(inplace=True)

df.drop_duplicates(inplace=True)

print(df.shape)

df.to_csv(
    "data/cleaned_data/cleaned_data.csv",
    index=False
)

print("Dataset cleaned successfully")