
import gzip
import json
from pathlib import Path
import pandas as pd

review_file = (
    Path.home()
    / "Desktop"
    / "DESKTOP"
    / "Downloads"
    / "Electronics.jsonl.gz"
)

print("Checking:", review_file)

if not review_file.exists():
    print("ERROR: Review file not found.")
    raise SystemExit

print("Review file found!")

products = pd.read_csv("dji_analysis/strong_dji_candidates.csv")

print("\nPRODUCT SHORTLIST")
print("Total listings:", len(products))
print("Unique parent ASINs:", products["parent_asin"].nunique())
print("Missing parent ASINs:", products["parent_asin"].isna().sum())

print("\nAMAZON REVIEW DATA STRUCTURE")

with gzip.open(review_file, "rt", encoding="utf-8") as file:
    for i in range(3):
        line = file.readline()

        if not line:
            break

        review = json.loads(line)

        print(f"\nREVIEW {i + 1}")
        print("Available fields:", list(review.keys()))

        for field in [
            "asin", "parent_asin", "rating",
            "title", "text", "timestamp"
        ]:
            if field in review:
                print(f"{field}: {str(review[field])[:250]}")
