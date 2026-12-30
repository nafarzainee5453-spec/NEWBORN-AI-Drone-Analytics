
import pandas as pd
from pathlib import Path

folder = Path("dji_analysis")

df = pd.read_csv(folder / "dji_complaint_analysis.csv")

# Recommendation knowledge base
recommendations = {
    "Camera Problems": {
        "priority": "High",
        "recommendation": (
            "Introduce additional camera and gimbal quality-control "
            "checks before product dispatch. Test camera operation, "
            "image capture and video recording."
        )
    },

    "Flight and Control Problems": {
        "priority": "Critical",
        "recommendation": (
            "Review flight-control reliability. Strengthen pre-delivery "
            "flight testing, GPS checks and control-system diagnostics. "
            "Investigate reported incidents before identifying root causes."
        )
    },

    "Customer Support": {
        "priority": "High",
        "recommendation": (
            "Improve customer support response times, provide clearer "
            "troubleshooting guidance and review refund and return "
            "communication procedures."
        )
    },

    "Instructions and Usability": {
        "priority": "Medium",
        "recommendation": (
            "Improve product manuals with clear setup instructions, "
            "illustrations and troubleshooting steps. Provide short "
            "installation and operation tutorials."
        )
    },

    "Accessories and Bundle Quality": {
        "priority": "Medium",
        "recommendation": (
            "Introduce quality checks for bundled accessories. "
            "Evaluate headset comfort, fit, durability and compatibility "
            "before including accessories in product packages."
        )
    },

    "Delivery and Authenticity": {
        "priority": "High",
        "recommendation": (
            "Review seller verification, product authenticity checks "
            "and delivery processes. Investigate missing-item and "
            "suspected counterfeit reports."
        )
    },

    "Other / Unclassified": {
        "priority": "Low",
        "recommendation": (
            "Manually review this feedback to identify the underlying "
            "customer issue before assigning corrective action."
        )
    }
}

# Count detected complaint categories
category_counts = (
    df["complaint_category"]
    .value_counts()
    .reset_index()
)

category_counts.columns = [
    "complaint_category",
    "matched_review_count"
]

results = []

for _, row in category_counts.iterrows():

    category = row["complaint_category"]

    suggestion = recommendations.get(
        category,
        recommendations["Other / Unclassified"]
    )

    results.append({
        "complaint_category": category,
        "matched_review_count": row["matched_review_count"],
        "priority": suggestion["priority"],
        "recommended_action": suggestion["recommendation"]
    })

recommendation_df = pd.DataFrame(results)

output_file = folder / "dji_improvement_recommendations.csv"

recommendation_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 65)
print("DRONE CUSTOMER FEEDBACK - IMPROVEMENT RECOMMENDATIONS")
print("=" * 65)

for _, row in recommendation_df.iterrows():

    print("\nCategory:", row["complaint_category"])
    print("Matched reviews:", row["matched_review_count"])
    print("Priority:", row["priority"])
    print("Recommended action:", row["recommended_action"])

print("\nRecommendations saved to:", output_file)
print("\nRecommendation generation completed.")
