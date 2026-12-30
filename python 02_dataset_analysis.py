
import os
import pandas as pd

base_path = os.path.dirname(os.path.abspath(__file__))

def find_csv(filename):
    for root, folders, files in os.walk(base_path):
        if filename in files:
            return os.path.join(root, filename)
    raise FileNotFoundError(filename)

def analyse_dataset(train_file, test_file, text_column, label_column):
    train = pd.read_csv(find_csv(train_file))
    test = pd.read_csv(find_csv(test_file))

    print("\n" + "=" * 60)
    print("TRAINING:", train_file)
    print("TESTING:", test_file)

    print("\nTraining class distribution:")
    print(train[label_column].value_counts())

    print("\nTesting class distribution:")
    print(test[label_column].value_counts())

    print("\nTraining class percentages:")
    print((train[label_column].value_counts(normalize=True) * 100).round(2))

    print("\nDuplicate training messages:",
          train[text_column].duplicated().sum())

    print("Duplicate testing messages:",
          test[text_column].duplicated().sum())

    train_messages = set(train[text_column].astype(str))
    test_messages = set(test[text_column].astype(str))

    overlap = train_messages.intersection(test_messages)

    print("Messages appearing in both training and testing:",
          len(overlap))


# Module 1: Binary problem identification
analyse_dataset(
    "train.csv",
    "test.csv",
    "text",
    "labels"
)


# Module 2: Severity estimation (filtered dataset)
analyse_dataset(
    "filtered_train.csv",
    "filtered_test.csv",
    "message",
    "label"
)
