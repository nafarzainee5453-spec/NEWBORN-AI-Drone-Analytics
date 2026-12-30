
import os
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB

from sklearn.model_selection import StratifiedKFold, cross_validate

base_path = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_path, "cleaned_data")

# Load training dataset only
train = pd.read_csv(
    os.path.join(data_path, "severity_train_clean.csv")
)

X_train = train["message"].astype(str)
y_train = train["label"].astype(str).str.strip().str.title()

# Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    ),

    "Multinomial Naive Bayes": MultinomialNB(
        fit_prior=False
    )
}

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

print("COMPARING SEVERITY CLASSIFICATION MODELS")
print("=" * 55)

for name, classifier in models.items():

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2)
        )),
        ("classifier", classifier)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "macro_f1": "f1_macro",
            "weighted_f1": "f1_weighted"
        },
        n_jobs=-1
    )

    results.append({
        "Model": name,
        "Mean Accuracy": scores["test_accuracy"].mean(),
        "Mean Macro F1": scores["test_macro_f1"].mean(),
        "Mean Weighted F1": scores["test_weighted_f1"].mean()
    })

    print("\nModel:", name)
    print("Mean Accuracy:",
          round(scores["test_accuracy"].mean(), 4))
    print("Mean Macro F1:",
          round(scores["test_macro_f1"].mean(), 4))
    print("Mean Weighted F1:",
          round(scores["test_weighted_f1"].mean(), 4))

# Display comparison
comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Mean Macro F1",
    ascending=False
)

print("\n" + "=" * 55)
print("FINAL MODEL COMPARISON")
print(comparison.to_string(index=False))

# Save comparison
results_path = os.path.join(base_path, "results")
os.makedirs(results_path, exist_ok=True)

comparison.to_csv(
    os.path.join(results_path, "severity_model_comparison.csv"),
    index=False
)

print("\nComparison saved successfully!")
