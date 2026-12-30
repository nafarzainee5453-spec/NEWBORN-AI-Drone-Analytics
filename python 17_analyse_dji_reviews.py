
import pandas as pd
from pathlib import Path

file_path = Path("dji_analysis/dji_customer_reviews.csv")

df = pd.read_csv(file_path)

print("=" * 60)
print("DJI CUSTOMER REVIEW DATASET ANALYSIS")
print("=" * 60)

print("\n1. DATASET OVERVIEW")
print("Total reviews:", len(df))
print("Columns:", len(df.columns))
print("Unique products:", df["parent_asin"].nunique())

print("\n2. MISSING VALUES")
print(df.isnull().sum())

print("\n3. STAR RATING DISTRIBUTION")
print(df["rating"].value_counts().sort_index())

print("\n4. AVERAGE RATING")
print("Overall average:", round(df["rating"].mean(), 2))

print("\n5. REVIEWS PER PRODUCT")
product_summary = (
    df.groupby(["parent_asin", "product_title"])
    .agg(
        review_count=("rating", "count"),
        average_rating=("rating", "mean")
    )
    .reset_index()
    .sort_values("review_count", ascending=False)
)

print(product_summary.to_string(index=False))

print("\n6. DUPLICATE REVIEW CHECK")
print("Duplicate rows:", df.duplicated().sum())

print(
    "Duplicate review texts:",
    df["text"].duplicated().sum()
)

print("\n7. VERIFIED PURCHASE DISTRIBUTION")
print(df["verified_purchase"].value_counts(dropna=False))

print("\n8. SAMPLE CUSTOMER REVIEWS")
for _, row in df.head(5).iterrows():
    print("\nProduct:", row["product_title"])
    print("Rating:", row["rating"])
    print("Review title:", row["title"])
    print("Review:", str(row["text"])[:300])

# Save product-level summary
output = Path("dji_analysis/dji_product_review_summary.csv")
product_summary.to_csv(output, index=False)

print("\nProduct summary saved to:", output)
