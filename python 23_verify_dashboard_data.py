
import pandas as pd
from pathlib import Path

folder = Path("dji_analysis")

# Load dashboard source files
sentiment = pd.read_csv(folder / "dji_sentiment_summary.csv")
complaints = pd.read_csv(folder / "dji_complaint_analysis.csv")
recommendations = pd.read_csv(
    folder / "dji_improvement_recommendations.csv"
)
products = pd.read_csv(folder / "dji_product_review_summary.csv")

print("\n========== SENTIMENT SUMMARY ==========")
print(sentiment.to_string(index=False))

print("\n========== COMPLAINT CATEGORIES ==========")
print(
    complaints["complaint_category"]
    .value_counts(dropna=False)
    .to_string()
)

print("\n========== ALL IMPROVEMENT RECOMMENDATIONS ==========")
print(recommendations.to_string(index=False))

print("\n========== PRIORITY DISTRIBUTION ==========")
print(
    recommendations["priority"]
    .value_counts(dropna=False)
    .to_string()
)

print("\n========== PRODUCT SUMMARY ==========")
print(products.to_string(index=False))

print("\n========== DATA VALIDATION ==========")
print("Sentiment records:", len(sentiment))
print("Complaint records:", len(complaints))
print("Recommendation records:", len(recommendations))
print("Product records:", len(products))

print("\nDashboard data verification completed.")
