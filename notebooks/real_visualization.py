import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "data/cleaned_data/cleaned_data.csv"
)

top_commodities = df["Commodity"].value_counts().head(10)

plt.figure(figsize=(10,5))

plt.bar(
    top_commodities.index,
    top_commodities.values
)

plt.xticks(rotation=45)

plt.xlabel("Commodity")
plt.ylabel("Count")

plt.title("Top 10 Commodities in Dataset")

plt.show()