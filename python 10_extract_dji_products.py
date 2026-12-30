
import os
import json
import pandas as pd

base_path = os.path.dirname(os.path.abspath(__file__))

def find_file(filename):
    for root, folders, files in os.walk(base_path):
        if filename in files:
            return os.path.join(root, filename)

    raise FileNotFoundError(
        f"Could not find {filename}. Check your amazon2023 folder."
    )


# Locate source files
metadata_path = find_file("meta_Electronics.jsonl")
price_path = find_file("model_price_summary_2026_q3.csv")

# Load DJI model names
prices = pd.read_csv(price_path)

models = (
    prices["model"]
    .dropna()
    .astype(str)
    .tolist()
)

# Match longer model names first
models = sorted(models, key=len, reverse=True)

print("DJI models available:", len(models))
print("\nScanning Amazon product metadata...")

dji_products = []

# Read metadata line by line
with open(metadata_path, "r", encoding="utf-8") as file:

    for line in file:
        try:
            product = json.loads(line)

            title = str(product.get("title", "")).strip()
            title_lower = title.lower()

            # Match product titles against known drone models
            matched_model = next(
                (
                    model for model in models
                    if model.lower() in title_lower
                ),
                None
            )

            if matched_model:

                dji_products.append({
                    "model": matched_model,
                    "title": title,
                    "store": product.get("store", ""),
                    "parent_asin": product.get("parent_asin", ""),
                    "average_rating": product.get("average_rating", ""),
                    "rating_number": product.get("rating_number", ""),
                    "price": product.get("price", "")
                })

        except json.JSONDecodeError:
            continue

# Convert results to DataFrame
df = pd.DataFrame(dji_products)

if not df.empty:

    df = df.drop_duplicates(subset=["parent_asin", "title"])

    output_path = os.path.join(base_path, "dji_analysis")
    os.makedirs(output_path, exist_ok=True)

    output_file = os.path.join(
        output_path,
        "dji_candidate_products.csv"
    )

    df.to_csv(output_file, index=False)

    print("\nPRODUCT EXTRACTION COMPLETED")
    print("=" * 50)

    print("Matched product records:", len(df))
    print("Unique parent ASINs:", df["parent_asin"].nunique())

    print("\nProducts by DJI model:")
    print(df["model"].value_counts().to_string())

    print("\nSample products:")
    print(df[[
        "model",
        "title",
        "store",
        "average_rating"
    ]].head(15).to_string(index=False))

    print("\nSaved to:", output_file)

else:
    print("\nNo matching products found.")
    print("We need to inspect the product metadata and model names.")
