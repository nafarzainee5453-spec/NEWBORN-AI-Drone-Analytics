
import os
import pandas as pd

base_path = os.path.dirname(os.path.abspath(__file__))

def find_csv(filename):
    for root, folders, files in os.walk(base_path):
        if filename in files:
            return os.path.join(root, filename)

    raise FileNotFoundError(filename)


# Load binary datasets
train = pd.read_csv(find_csv("train.csv"))
test = pd.readcsv(find_csv("test.csv"))

# Combine both datasets for investigation
train["dataset"] = "Training"
test["dataset"] = "Testing"

combined = pd.concat([train, test], ignore_index=True)

# Check repeated messages and their labels
message_analysis = combined.groupby("text").agg(
    occurrences=("labels", "size"),
    different_labels=("labels", "nunique"),
    labels_found=("labels", lambda x: ", ".join(sorted(x.unique()))),
    datasets=("dataset", lambda x: ", ".join(sorted(x.unique())))
).reset_index()

# Messages with conflicting labels
conflicts = message_analysis[
    message_analysis["different_labels"] > 1
]

# Messages repeated more than once
duplicates = message_analysis[
    message_analysis["occurrences"] > 1
]

print("\nTOTAL RECORDS:", len(combined))
print("UNIQUE MESSAGES:", combined["text"].nunique())

print("\nREPEATED MESSAGES:", len(duplicates))
print("CONFLICTING LABEL MESSAGES:", len(conflicts))

print("\nCONFLICTING MESSAGE EXAMPLES:")
print(conflicts.head(15).to_string(index=False))

print("\nMOST REPEATED MESSAGES:")
print(
    duplicates.sort_values(
        "occurrences", ascending=False
    ).head(15).to_string(index=False)
)
