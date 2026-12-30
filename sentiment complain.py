
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "dji_analysis"

sentiment = pd.read_csv(DATA_DIR / "dji_sentiment_summary.csv")
complaints = pd.read_csv(DATA_DIR / "dji_complaint_analysis.csv")

print("\nSENTIMENT VALIDATION")
print("-" * 40)
print(sentiment.to_string(index=False))

print("\nCOMPLAINT VALIDATION")
print("-" * 40)
print(complaints.to_string(index=False))

print("\nCOMPLAINT MATCHES:", complaints["complaint_category"].count())
print(
    "UNIQUE NEGATIVE REVIEWS:",
    complaints["review"].nunique()
    if "review" in complaints.columns
    else "Check actual review identifier column"
)
