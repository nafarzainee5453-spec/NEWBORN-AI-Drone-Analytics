
import os
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

# Project directories
base_path = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_path, "cleaned_data")
results_path = os.path.join(base_path, "results")

os.makedirs(results_path, exist_ok=True)

# Load prepared datasets
train = pd.read_csv(
    os.path.join(data_path, "severity_train_clean.csv")
)

test = pd.read_csv(
    os.path.join(data_path, "severity_test_clean.csv")
)

# Standardise labels
for df in [train, test]:
    df["label"] = df["label"].astype(str).str.strip().str.title()
    df["message"] = df["message"].astype(str).str.strip()

# Remove overlapping messages from test set
overlap = set(train["message"]).intersection(test["message"])

print("Overlapping messages found:", len(overlap))

for message in overlap:
    train_label = train.loc[
        train["message"] == message, "label"
    ].iloc[0]

    test_label = test.loc[
        test["message"] == message, "label"
    ].iloc[0]

    if train_label != test_label:
        raise ValueError(
            "Conflicting labels found for an overlapping message!"
        )

test = test[~test["message"].isin(overlap)].copy()

print("Testing records after overlap removal:", len(test))

# Define features and labels
X_train = train["message"]
y_train = train["label"]

X_test = test["message"]
y_test = test["label"]

severity_classes = ["High", "Low", "Medium", "Normal"]

# Build NLP classification pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

# Train model
print("\nTraining severity classification model...")

model.fit(X_train, y_train)

# Predict severity
predictions = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    labels=severity_classes,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    predictions,
    labels=severity_classes,
    average="weighted",
    zero_division=0
)

print("\nMODEL ACCURACY:", round(accuracy * 100, 2), "%")
print("MACRO F1-SCORE:", round(macro_f1, 3))
print("WEIGHTED F1-SCORE:", round(weighted_f1, 3))

print("\nCLASSIFICATION REPORT:")

print(classification_report(
    y_test,
    predictions,
    labels=severity_classes,
    zero_division=0
))

# Generate confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=severity_classes
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=severity_classes
)

display.plot(cmap="Blues", values_format="d")

plt.title("Drone Severity Estimation")
plt.tight_layout()

plt.savefig(
    os.path.join(results_path, "severity_confusion_matrix.png"),
    dpi=300
)

plt.show()

# Save trained model
joblib.dump(
    model,
    os.path.join(results_path, "severity_model.pkl")
)

# Save actual and predicted results
evaluation = pd.DataFrame({
    "Actual Severity": y_test.values,
    "Predicted Severity": predictions
})

evaluation.to_csv(
    os.path.join(results_path, "severity_predictions.csv"),
    index=False
)

print("\nSeverity model saved successfully!")
print("Evaluation results saved successfully!")
