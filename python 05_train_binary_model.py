
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Project directory
base_path = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_path, "cleaned_data")

# Load cleaned datasets
train = pd.read_csv(
    os.path.join(data_path, "binary_train_clean.csv")
)

test = pd.read_csv(
    os.path.join(data_path, "binary_test_clean.csv")
)

X_train = train["text"]
y_train = train["labels"]

X_test = test["text"]
y_test = test["labels"]

# Create NLP classification pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# Train model
print("Training drone problem identification model...")

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)
output_path = os.path.join(base_path, "results")
os.makedirs(output_path, exist_ok=True)

joblib.dump(
    model,
    os.path.join(output_path, "binary_model.pkl")
)
print("Binary model saved successfully!")

# Evaluation
accuracy = accuracy_score(y_test, predictions)

print("\nMODEL ACCURACY:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=["Normal", "Problem"]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Problem"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("Drone Problem Identification")
plt.tight_layout()

# Save confusion matrix
output_path = os.path.join(base_path, "results")
os.makedirs(output_path, exist_ok=True)

plt.savefig(
    os.path.join(output_path, "binary_confusion_matrix.png"),
    dpi=300
)

plt.show()

print("\nModel training and evaluation completed.")

