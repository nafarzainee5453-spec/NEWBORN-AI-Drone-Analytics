
import gzip
import json
import csv
from pathlib import Path
from collections import Counter
import pandas as pd

# File locations
review_file = (
    Path.home() / "Desktop" / "DESKTOP" /
    "Downloads" / "Electronics.jsonl.gz"
)

output_folder = Path("dji_analysis")
output_folder.mkdir(exist_ok=True)

output_file = output_folder / "dji_customer_reviews.csv"

# Load shortlisted products
products = pd.read_csv(
    output_folder / "strong_dji_candidates.csv",
    dtype={"parent_asin": str}
)

products = products.dropna(subset=["parent_asin"])

# Create product lookup
product_lookup = dict(
    zip(products["parent_asin"], products["title"])
)

target_asins = set(product_lookup.keys())

print("DJI products to match:", len(target_asins))
print("Starting review extraction...")
print("This may take some time because the dataset is large.")

# Fields to save
fieldnames = [
    "asin",
    "parent_asin",
    "product_title",
    "rating",
    "title",
    "text",
    "timestamp",
    "helpful_vote",
    "verified_purchase"
]

matched_count = 0
processed_count = 0
product_counts = Counter()

with gzip.open(
    review_file, "rt", encoding="utf-8"
) as source, open(
    output_file, "w", newline="", encoding="utf-8-sig"
) as destination:

    writer = csv.DictWriter(
        destination,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for line in source:
        processed_count += 1

        review = json.loads(line)

        parent_asin = review.get("parent_asin")

        if parent_asin in target_asins:

            row = {
                "asin": review.get("asin"),
                "parent_asin": parent_asin,
                "product_title": product_lookup[parent_asin],
                "rating": review.get("rating"),
                "title": review.get("title"),
                "text": review.get("text"),
                "timestamp": review.get("timestamp"),
                "helpful_vote": review.get("helpful_vote"),
                "verified_purchase": review.get("verified_purchase")
            }

            writer.writerow(row)

            matched_count += 1
            product_counts[parent_asin] += 1

        if processed_count % 1_000_000 == 0:
            print(
                f"Processed {processed_count:,} reviews | "
                f"Matched {matched_count:,}"
            )

print("\nEXTRACTION COMPLETED")
print("Total reviews processed:", f"{processed_count:,}")
print("Matching DJI reviews:", f"{matched_count:,}")
print("Output saved to:", output_file)

print("\nREVIEWS PER PRODUCT")

for asin, count in product_counts.most_common():
    print(
        product_lookup[asin][:65],
        "|",
        asin,
        "|",
        count
    )
