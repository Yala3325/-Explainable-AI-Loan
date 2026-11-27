
import pandas as pd
from pathlib import Path

# 1. Find project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# 2. Dataset location
DATA_PATH = BASE_DIR / "dataset" / "raw" / "loan_approval_dataset.csv"

# 3. Load dataset
df = pd.read_csv(DATA_PATH)

# 4. Display dataset information
print("========== LOAN APPROVAL DATASET ==========")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nDataset Information:")
df.info()

print("\nDataset Exploration Completed!")
