import pandas as pd
df = pd.read_csv("D:/Sentiment Analysis/data/processed_data.csv")
print("Sentiment Distribution:\n", df['sentiment'].value_counts())
print("\nFirst 5 rows:\n", df.head())
