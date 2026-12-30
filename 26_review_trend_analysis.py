
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "dji_analysis" / "dji_clean_reviews.csv"
OUTPUT_DIR = BASE_DIR / "dji_analysis"

# Load customer reviews
df = pd.read_csv(DATA_FILE)

# Convert Unix timestamp (milliseconds) to dates
df["review_date"] = pd.to_datetime(
    df["timestamp"], unit="ms", errors="coerce"
)

df = df.dropna(subset=["review_date"])

# Group reviews by month
monthly_reviews = (
    df.set_index("review_date")
      .resample("MS")
      .size()
      .rename("review_count")
      .reset_index()
)

# Save monthly analysis
output_file = OUTPUT_DIR / "monthly_review_trends.csv"
monthly_reviews.to_csv(output_file, index=False)

# Display results
print("\nMONTHLY CUSTOMER REVIEW ANALYSIS")
print(monthly_reviews.to_string(index=False))

print("\nTotal reviews:", len(df))
print("Active months:", (monthly_reviews["review_count"] > 0).sum())

# Plot monthly trend
plt.figure(figsize=(12, 5))
plt.plot(
    monthly_reviews["review_date"],
    monthly_reviews["review_count"],
    marker="o"
)

plt.title("DJI Monthly Customer Review Activity")
plt.xlabel("Month")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

chart_file = OUTPUT_DIR / "monthly_review_trends.png"
plt.savefig(chart_file, dpi=300)
plt.show()

print("\nSaved:", output_file)
print("Saved:", chart_file)
