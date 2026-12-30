
import pandas as pd
import re
from pathlib import Path

folder = Path("dji_analysis")

df = pd.read_csv(folder / "dji_clean_reviews.csv")

# Select negative reviews
negative = df[df["sentiment"] == "Negative"].copy()

# Complaint categories and keywords
complaint_categories = {
    "Camera Problems": [
        "camera", "lens", "photo", "video", "gimbal"
    ],
    "Flight and Control Problems": [
        "crash", "fly", "flight", "control",
        "gps", "signal", "connection"
    ],
    "Customer Support": [
        "support", "service", "customer service",
        "response", "refund"
    ],
    "Instructions and Usability": [
        "instructions", "manual", "difficult",
        "setup", "configuration"
    ],
    "Accessories and Bundle Quality": [
        "headset", "battery", "charger",
        "accessory", "bundle", "strap"
    ],
    "Delivery and Authenticity": [
        "delivery", "shipping", "fake",
        "scam", "missing", "seller"
    ]
}

results = []

for _, row in negative.iterrows():

    text = (
        str(row["title"]) + " " +
        str(row["text"])
    ).lower()

    detected = []

    for category, keywords in complaint_categories.items():

        if any(
            re.search(r"\b" + re.escape(word) + r"\b", text)
            for word in keywords
        ):
            detected.append(category)

    if not detected:
        detected = ["Other / Unclassified"]

    for category in detected:
        results.append({
            "product_title": row["product_title"],
            "rating": row["rating"],
            "review_title": row["title"],
            "complaint_category": category,
            "review_text": row["text"]
        })

results_df = pd.DataFrame(results)

output_file = folder / "dji_complaint_analysis.csv"
results_df.to_csv(output_file, index=False)

print("=" * 60)
print("DJI CUSTOMER COMPLAINT ANALYSIS")
print("=" * 60)

print("\nNEGATIVE REVIEWS ANALYSED:", len(negative))

print("\nCOMPLAINT CATEGORY COUNTS")

category_counts = (
    results_df["complaint_category"]
    .value_counts()
)

print(category_counts.to_string())

print("\nDETAILED DETECTED COMPLAINTS")

for _, row in results_df.iterrows():
    print("\nCategory:", row["complaint_category"])
    print("Rating:", row["rating"])
    print("Review:", str(row["review_text"])[:250])

print("\nSaved:", output_file)
