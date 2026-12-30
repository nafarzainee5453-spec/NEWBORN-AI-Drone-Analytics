
import os
import pandas as pd

base_path = os.path.dirname(os.path.abspath(__file__))

input_path = os.path.join(
    base_path,
    "dji_analysis",
    "likely_dji_drones.csv"
)

output_path = os.path.join(base_path, "dji_analysis")

df = pd.read_csv(input_path)

# Words that indicate accessories rather than aircraft
exclude_keywords = [
    "memory card", "microsd", "sd card",
    "card reader", "propeller", "prop guard",
    "battery", "charger", "charging hub",
    "carrying case", "case with", "case w/",
    "camera bag", "backpack", "dust cover",
    "protective cover", "screen protector",
    "tablet holder", "phone holder", "mount",
    "cable", "adapter", "filter", "lens cap",
    "gimbal", "repair part", "replacement part",
    "spare part", "motor arm", "landing gear",
    "remote controller", "controller stick",
    "strap", "lanyard", "tripod", "handheld tray",
    "sun hood", "sunshade", "landing pad",
    "accessories", "compatible with", "works with",
    "for dji", "for the dji"
]

# Positive aircraft indicators
aircraft_keywords = [
    "drone", "quadcopter", "uav", "aircraft"
]

def classify_title(title):

    title = str(title).lower()

    # Exclude accessory listings first
    if any(word in title for word in exclude_keywords):
        return "Accessory"

    # Require an aircraft indicator
    if any(word in title for word in aircraft_keywords):
        return "Potential_Aircraft"

    return "Manual_Review"


df["validation_status"] = df["title"].apply(classify_title)

potential = df[
    df["validation_status"] == "Potential_Aircraft"
].copy()

accessories = df[
    df["validation_status"] == "Accessory"
].copy()

manual = df[
    df["validation_status"] == "Manual_Review"
].copy()

# Save the three groups
potential.to_csv(
    os.path.join(output_path, "potential_aircraft_v2.csv"),
    index=False
)

accessories.to_csv(
    os.path.join(output_path, "accessories_v2.csv"),
    index=False
)

manual.to_csv(
    os.path.join(output_path, "manual_review_v2.csv"),
    index=False
)

print("=" * 55)
print("DJI PRODUCT VALIDATION - VERSION 2")
print("=" * 55)

print("Original records:", len(df))
print("Potential aircraft:", len(potential))
print("Accessories:", len(accessories))
print("Manual review:", len(manual))

print("\nPOTENTIAL AIRCRAFT EXAMPLES:")

print(
    potential[
        ["model", "title", "store", "average_rating"]
    ].head(20).to_string(index=False)
)

print("\nMANUAL REVIEW EXAMPLES:")

print(
    manual[
        ["model", "title", "store"]
    ].head(10).to_string(index=False)
)

print("\nValidation files saved successfully!")
