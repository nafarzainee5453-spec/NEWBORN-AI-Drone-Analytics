
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

base_path = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_path, "cleaned_data")
results_path = os.path.join(base_path, "results")

os.makedirs(results_path, exist_ok=True)

# Load datasets
train = pd.read_csv(
    os.path.join(data_path, "severity_train_clean.csv")
)

test = pd.read_csv(
    os.path.join(data_path, "severity_test_clean.csv")
)

# Standardise labels
for df in [train, test]:
    df["message"] = df["message"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.title()

# Remove overlapping test message
overlap = set(train["message"]).intersection(test["message"])
test = test[~test["message"].isin(overlap)].copy()

X_train = train["message"]
y_train = train["label"]

X_test = test["message"]
y_test = test["label"]

classes = ["High", "Low", "Medium", "Normal"]

# Build Linear SVM pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2)
    )),
    ("classifier", LinearSVC(
        class_weight="balanced",
        random_state=42
    ))
])

# Train
print("Training Linear SVM...")
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    labels=classes,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    predictions,
    labels=classes,
    average="weighted",
    zero_division=0
)

print("\nLINEAR SVM TEST RESULTS")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro F1:", round(macro_f1, 4))
print("Weighted F1:", round(weighted_f1, 4))

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    predictions,
    labels=classes,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=classes
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

display.plot(cmap="Blues", values_format="d")
plt.title("Drone Severity Estimation - Linear SVM")
plt.tight_layout()

plt.savefig(
    os.path.join(results_path, "svm_severity_confusion_matrix.png"),
    dpi=300
)

plt.show()

# Save model and predictions
import joblib

joblib.dump(
    model,
    os.path.join(results_path, "severity_svm_model.pkl")
)

pd.DataFrame({
    "Actual Severity": y_test.values,
    "Predicted Severity": predictions
}).to_csv(
    os.path.join(results_path, "svm_severity_predictions.csv"),
    index=False
)

print("\nLinear SVM evaluation completed!")
