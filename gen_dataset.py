import pandas as pd

# Create sample dataset
data = {
    "text": [
        "I love this product!",
        "This is the worst experience ever.",
        "It's okay, nothing special.",
        "Amazing quality, highly recommend!",
        "Terrible service, never coming back.",
        "Not bad, but not great either."
    ],
    "sentiment": ["positive", "negative", "neutral", "positive", "negative", "neutral"]
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv("D:/Sentiment Analysis/data/raw_data.csv", index=False)

print("Dataset created and saved successfully!")
