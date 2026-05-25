import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "data/raw_data/crop_prices.csv"
)

plt.scatter(
    df["Crop"],
    df["Price"]
)

plt.xlabel("Crop")
plt.ylabel("Price")

plt.title("Crop Price Scatter Plot")

plt.show()