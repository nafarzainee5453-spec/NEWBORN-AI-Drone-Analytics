
import pandas as pd
from pathlib import Path

folder = Path("dji_analysis")

files = [
    "dji_sentiment_summary.csv",
    "dji_complaint_analysis.csv",
    "dji_improvement_recommendations.csv",
    "dji_product_review_summary.csv",
    "dji_negative_reviews.csv"
]

for filename in files:
    path = folder / filename

    print("\n" + "=" * 60)
    print("FILE:", filename)
    print("=" * 60)

    if path.exists():
        df = pd.read_csv(path)

        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print("\nFirst 5 records:")
        print(df.head().to_string(index=False))
    else:
        print("FILE NOT FOUND:", path)
