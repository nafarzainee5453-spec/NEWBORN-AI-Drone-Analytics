
import pandas as pd
from pathlib import Path

folder = Path("dji_analysis")

files = {
    "Strong candidates": folder / "strong_dji_candidates.csv",
    "Manual review": folder / "review_needed.csv"
}

for name, path in files.items():
    print("\n" + "=" * 65)
    print(name.upper())
    print("=" * 65)

    df = pd.read_csv(path)

    columns = [
        col for col in
        ["title", "parent_asin", "store", "average_rating"]
        if col in df.columns
    ]

    print(df[columns].to_string(index=False))

    if "parent_asin" in df.columns:
        print("\nTotal listings:", len(df))
        print("Unique parent ASINs:", df["parent_asin"].nunique())
