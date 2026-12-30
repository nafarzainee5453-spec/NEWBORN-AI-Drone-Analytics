
import os
import pandas as pd

base_path = os.path.dirname(os.path.abspath(__file__))

input_path = os.path.join(
    base_path,
    "dji_analysis",
    "potential_aircraft_v2.csv"
)

df = pd.read_csv(input_path)

# Strong indicators of actual aircraft
aircraft_terms = [
    "drone quadcopter",
    "drone uav",
    "quadcopter",
    "portable mini drone",
    "mini drone"
]

# Obvious accessory indicators
exclude_terms = [
    "camera case", "camera bag", "shoulder bag",
    "carrying case", "drone case", "protective case",
    "remote control", "remote controller",
    "controller", "compatible", "replacement",
    "spare part", "accessory", "accessories",
    "propeller", "battery", "charger",
    "memory card", "micro sd", "lens",
    "filter", "strap", "holder", "mount"
]

def verify_product(row):

    title = str(row["title"]).lower()
    store = str(row["store"]).strip().lower()

    if any(term in title for term in exclude_terms):
        return "Exclude"

    if any(term in title for term in aircraft_terms):
        if store == "dji":
            return "Strong_Candidate"
        return "Review_Needed"

    return "Review_Needed"


df["verification"] = df.apply(verify_product, axis=1)

strong = df[df["verification"] == "Strong_Candidate"]
review = df[df["verification"] == "Review_Needed"]
excluded = df[df["verification"] == "Exclude"]

output_path = os.path.join(base_path, "dji_analysis")

strong.to_csv(
    os.path.join(output_path, "strong_dji_candidates.csv"),
    index=False
)

review.to_csv(
    os.path.join(output_path, "review_needed.csv"),
    index=False
)

excluded.to_csv(
    os.path.join(output_path, "excluded_products.csv"),
    index=False
)

print("=" * 50)
print("DJI PRODUCT SHORTLIST")
print("=" * 50)

print("Strong candidates:", len(strong))
print("Manual review required:", len(review))
print("Excluded:", len(excluded))

print("\nSTRONG CANDIDATES:")

print(
    strong[["model", "title", "store", "average_rating"]]
    .to_string(index=False)
)

print("\nMANUAL REVIEW:")

print(
    review[["model", "title", "store"]]
    .head(15)
    .to_string(index=False)
)

print("\nFiles saved successfully!")
