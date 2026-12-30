
import pandas as pd
from pathlib import Path

folder = Path("dji_analysis")

input_file = folder / "dji_customer_reviews.csv"
output_file = folder / "dji_clean_reviews.csv"
negative_file = folder / "dji_negative_reviews.csv"
summary_file = folder / "dji_sentiment_summary.csv"

df = pd.read_csv(input_file)

print("=" * 60)
print("DJI CUSTOMER REVIEW CLEANING")
print("=" * 60)

print("\nOriginal records:", len(df))

# Remove exact duplicate rows only
df = df.drop_duplicates().copy()

print("Records after exact duplicate removal:", len(df))
print("Removed duplicate records:", len(pd.read_csv(input_file)) - len(df))

# Remove records without usable review text or rating
df = df.dropna(subset=["rating", "text"]).copy()

# Assign rating-derived sentiment
def classify_sentiment(rating):
    if rating <= 2:
        return "Negative"
    elif rating == 3:
        return "Neutral"
    else:
        return "Positive"

df["sentiment"] = df["rating"].apply(classify_sentiment)

# Save cleaned dataset
df.to_csv(output_file, index=False, encoding="utf-8-sig")

# Create sentiment summary
summary = (
    df.groupby("sentiment")
    .agg(
        review_count=("rating", "count"),
        average_rating=("rating", "mean")
    )
    .reset_index()
)

summary["percentage"] = (
    summary["review_count"] / len(df) * 100
).round(2)

summary.to_csv(summary_file, index=False)

# Extract negative reviews for investigation
negative = df[df["sentiment"] == "Negative"].copy()
negative.to_csv(negative_file, index=False, encoding="utf-8-sig")

print("\nSENTIMENT DISTRIBUTION")
print(summary.to_string(index=False))

print("\nNEGATIVE CUSTOMER REVIEWS")
for _, row in negative.iterrows():
    print("\nProduct:", row["product_title"])
    print("Rating:", row["rating"])
    print("Title:", row["title"])
    print("Feedback:", str(row["text"])[:500])

print("\nFILES CREATED")
print(output_file)
print(summary_file)
print(negative_file)

print("\nCleaning completed successfully.")
