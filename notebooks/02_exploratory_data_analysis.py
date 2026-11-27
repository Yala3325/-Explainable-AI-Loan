
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Dataset path
DATA_PATH = BASE_DIR / "dataset" / "raw" / "loan_approval_dataset.csv"

# Graph output directory
OUTPUT_DIR = BASE_DIR / "reports" / "eda_graphs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Clean column names
df.columns = (
    df.columns.str.strip().str.lower().str.replace(" ", "_")
)

# Remove unnecessary spaces in text values
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

sns.set_theme(style="whitegrid")

print("Dataset Shape:", df.shape)
print("\nLoan Status Counts:")
print(df["loan_status"].value_counts())

# 1. Loan approval distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="loan_status")
plt.title("Loan Approval Distribution")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_loan_distribution.png")
plt.show()

# 2. Applicant income distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="income_annum", kde=True)
plt.title("Annual Income Distribution")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_income_distribution.png")
plt.show()

# 3. CIBIL score distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="cibil_score", kde=True)
plt.title("CIBIL Score Distribution")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_cibil_distribution.png")
plt.show()

# 4. Loan amount distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="loan_amount", kde=True)
plt.title("Loan Amount Distribution")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_loan_amount.png")
plt.show()

# 5. Correlation heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_correlation_heatmap.png")
plt.show()

print("\nEDA completed successfully!")
print("Graphs saved in:", OUTPUT_DIR)
