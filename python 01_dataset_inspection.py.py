
import os
import pandas as pd

# Main project directory
base_path = os.path.dirname(os.path.abspath(__file__))

# Drone dataset directory
drone_path = os.path.join(base_path, "amazon2023")

print("Checking drone dataset files...\n")

for root, folders, files in os.walk(drone_path):
    for filename in files:
        if filename.lower().endswith(".csv"):
            file_path = os.path.join(root, filename)

            print("=" * 60)
            print("FILE:", filename)
            
            try:
                df = pd.read_csv(file_path)

                print("\nDataset shape:", df.shape)
                print("\nColumn names:")
                print(df.columns.tolist())

                print("\nFirst 5 records:")
                print(df.head())

                print("\nData types:")
                print(df.dtypes)

                print("\nMissing values:")
                print(df.isnull().sum())

            except Exception as error:
                print("Could not read file:", error)
