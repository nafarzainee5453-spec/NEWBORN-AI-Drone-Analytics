
import pandas as pd

df = pd.read_csv("dji_analysis/dji_customer_reviews.csv")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 70)

print("=" * 65)
print("DJI REVIEW DATA QUALITY VALIDATION")
print("=" * 65)

# 1. Exact rating distribution
print("\n1. STAR RATING COUNTS")
print(df["rating"].value_counts().sort_index().to_string())

# 2. Sentiment distribution derived from ratings
df["rating_sentiment"] = df["rating"].apply(
    lambda x: "Negative" if x <= 2
    else "Neutral" if x == 3
    else "Positive"
)

print("\n2. RATING-BASED SENTIMENT COUNTS")
print(df["rating_sentiment"].value_counts().to_string())

# 3. Missing values
print("\n3. MISSING VALUES")
print(df.isnull().sum().to_string())

# 4. Exact duplicate rows
print("\n4. EXACT DUPLICATE RECORDS")
duplicates = df[df.duplicated(keep=False)]

print("Records involved:", len(duplicates))

if not duplicates.empty:
    print(
        duplicates[
            ["asin", "parent_asin", "rating", "title", "text"]
        ].to_string(index=False)
    )

# 5. Duplicate review text
print("\n5. DUPLICATE REVIEW TEXTS")

duplicate_texts = df[
    df["text"].notna() &
    df["text"].duplicated(keep=False)
]

print("Records involved:", len(duplicate_texts))

if not duplicate_texts.empty:
    print(
        duplicate_texts[
            ["parent_asin", "rating", "title", "text"]
        ].to_string(index=False)
    )

# 6. Product concentration
print("\n6. PRODUCT REVIEW DISTRIBUTION")

summary = (
    df.groupby("product_title")
    .agg(
        review_count=("rating", "count"),
        average_rating=("rating", "mean")
    )
    .sort_values("review_count", ascending=False)
)

print(summary.to_string())

print("\n7. VERIFIED PURCHASE COUNTS")
print(df["verified_purchase"].value_counts(dropna=False).to_string())

print("\nValidation completed.")
