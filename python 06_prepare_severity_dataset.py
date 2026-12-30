
import os
import pandas as pd

base_path = os.path.dirname(os.path.abspath(__file__))

def find_csv(filename):
    for root, folders, files in os.walk(base_path):
        if filename in files:
            return os.path.join(root, filename)

    raise FileNotFoundError(filename)


# Load original severity datasets
train = pd.read_csv(find_csv("filtered_train.csv"))
test = pd.read_csv(find_csv("filtered_test.csv"))

# Standardise message text and severity labels
for df in [train, test]:
    df["message"] = df["message"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.title()

# Display dataset information
print("=" * 55)
print("DRONE SEVERITY DATASET ANALYSIS")

print("\nTraining records:", len(train))
print("Testing records:", len(test))

print("\nTraining severity distribution:")
print(train["label"].value_counts())

print("\nTesting severity distribution:")
print(test["label"].value_counts())

print("\nTraining percentages:")
print(
    (train["label"].value_counts(normalize=True) * 100).round(2)
)

# Check duplicate messages
print("\nDuplicate training messages:",
      train["message"].duplicated().sum())

print("Duplicate testing messages:",
      test["message"].duplicated().sum())

# Check training/testing overlap
train_messages = set(train["message"])
test_messages = set(test["message"])

overlap = train_messages.intersection(test_messages)

print("\nMessages shared between training and testing:",
      len(overlap))

if overlap:
    print("\nOverlapping messages:")
    for message in overlap:
        print("-", message)

# Save standardised datasets
output_path = os.path.join(base_path, "cleaned_data")
os.makedirs(output_path, exist_ok=True)

train.to_csv(
    os.path.join(output_path, "severity_train_clean.csv"),
    index=False
)

test.to_csv(
    os.path.join(output_path, "severity_test_clean.csv"),
    index=False
)

print("\nStandardised severity datasets saved successfully!")
