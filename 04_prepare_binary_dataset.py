
import os
import pandas as pd
from sklearn.model_selection import train_test_split

base_path = os.path.dirname(os.path.abspath(__file__))

def find_csv(filename):
    for root, folders, files in os.walk(base_path):
        if filename in files:
            return os.path.join(root, filename)

    raise FileNotFoundError(filename)


# Load original datasets
train = pd.read_csv(find_csv("train.csv"))
test = pd.read_csv(find_csv("test.csv"))

# Combine records
combined = pd.concat([train, test], ignore_index=True)

# Standardise text and labels
combined["text"] = combined["text"].astype(str).str.strip()
combined["labels"] = combined["labels"].astype(str).str.strip()

# Remove exact duplicate messages
cleaned = combined.drop_duplicates(
    subset=["text"],
    keep="first"
).copy()

print("Original records:", len(combined))
print("Records after deduplication:", len(cleaned))
print("\nClass distribution:")
print(cleaned["labels"].value_counts())

# Create new stratified 80:20 split
X_train, X_test, y_train, y_test = train_test_split(
    cleaned["text"],
    cleaned["labels"],
    test_size=0.20,
    random_state=42,
    stratify=cleaned["labels"]
)

# Save datasets
train_clean = pd.DataFrame({
    "text": X_train,
    "labels": y_train
})

test_clean = pd.DataFrame({
    "text": X_test,
    "labels": y_test
})

output_path = os.path.join(base_path, "cleaned_data")
os.makedirs(output_path, exist_ok=True)

train_clean.to_csv(
    os.path.join(output_path, "binary_train_clean.csv"),
    index=False
)

test_clean.to_csv(
    os.path.join(output_path, "binary_test_clean.csv"),
    index=False
)

print("\nCleaned training records:", len(train_clean))
print("Cleaned testing records:", len(test_clean))

print("\nTraining classes:")
print(train_clean["labels"].value_counts())

print("\nTesting classes:")
print(test_clean["labels"].value_counts())

print("\nDatasets successfully saved!")
