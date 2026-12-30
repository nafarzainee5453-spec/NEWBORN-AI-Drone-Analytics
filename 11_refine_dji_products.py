
import os
import pandas as pd

base_path = os.path.dirname(os.path.abspath(__file__))

input_path = os.path.join(
    base_path,
    "dji_analysis",
    "dji_candidate_products.csv"
)

output_path = os.path.join(base_path, "dji_analysis")
os.makedirs(output_path, exist_ok=True)

df = pd.read_csv(input_path)

# Keywords indicating accessories or spare parts
accessory_keywords = [
    "propeller", "prop set", "blade",
    "battery", "charger", "charging hub",
    "carrying case", "case for", "backpack",
    "tablet holder", "holder", "mount",
    "cable", "adapter", "filter", "lens",
    "gimbal", "repair part", "replacement",
    "spare part", "motor arm", "landing gear",
    "remote controller", "controller cable",
    "screen protector", "skin", "sticker",
    "landing pad", "storage bag", "accessories"
]

# Keywords suggesting an actual aircraft listing
aircraft_keywords = [
    "drone", "quadcopter", "uav",
    "aircraft", "fly more combo"
]

def classify_product(row):

    title = str(row["title"]).lower()
    store = str(row["store"]).strip().lower()

    # Exclude obvious accessories and spare parts
    if any(word in title for word in accessory_keywords):
        return "Accessory_or_Spare_Part"

    # Identify likely aircraft listings
    if any(word in title for word in aircraft_keywords):
        return "Likely_Drone"

    # Official store is supporting evidence, not proof
    if store == "dji":
        return "Needs_Manual_Review"

    return "Needs_Manual_Review"


df["product_type"] = df.apply(classify_product, axis=1)

# Separate product categories
likely_drones = df[
    df["product_type"] == "Likely_Drone"
].copy()

accessories = df[
    df["product_type"] == "Accessory_or_Spare_Part"
].copy()

manual_review = df[
    df["product_type"] == "Needs_Manual_Review"
].copy()

# Save separate files
likely_drones.to_csv(
    os.path.join(output_path, "likely_dji_drones.csv"),
    index=False
)

accessories.to_csv(
    os.path.join(output_path, "dji_accessories.csv"),
    index=False
)

manual_review.to_csv(
    os.path.join(output_path, "dji_manual_review.csv"),
    index=False
)

print("=" * 55)
print("DJI PRODUCT REFINEMENT RESULTS")
print("=" * 55)

print("\nOriginal matched records:", len(df))
print("Likely drone listings:", len(likely_drones))
print("Accessory listings:", len(accessories))
print("Manual review required:", len(manual_review))

print("\nLikely drone examples:")

print(
    likely_drones[
        ["model", "title", "store", "average_rating"]
    ].head(15).to_string(index=False)
)

print("\nManual review examples:")

print(
    manual_review[
        ["model", "title", "store"]
    ].head(10).to_string(index=False)
)

print("\nThree refined datasets saved successfully!")
