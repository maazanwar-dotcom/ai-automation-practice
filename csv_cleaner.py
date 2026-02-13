import pandas as pd

# 1) CHANGE THIS PATH to your CSV file
INPUT_CSV = r"C:\Users\anwar\OneDrive\Desktop\AI_Automation_Practice\titanic.csv"

# 2) Output path (where cleaned file will be saved)
OUTPUT_CSV = r"C:\Users\anwar\OneDrive\Desktop\AI_Automation_Practice\titanic_dataset_cleaned.csv"

def clean_csv(input_path: str, output_path: str) -> None:
    # Load CSV
    df = pd.read_csv(input_path)

    print("Original shape (rows, cols):", df.shape)
    print("\nMissing values per column:\n", df.isna().sum())

    # Drop rows that are completely empty
    df = df.dropna(how="all")

    # Fill missing numeric values with column mean
    numeric_cols = df.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        mean_value = df[col].mean()
        df[col] = df[col].fillna(mean_value)

    print("\nAfter cleaning shape (rows, cols):", df.shape)
    print("\nMissing values after cleaning:\n", df.isna().sum())

    # Save cleaned CSV
    df.to_csv(output_path, index=False)
    print("\nSaved cleaned CSV to:", output_path)

if __name__ == "__main__":
    clean_csv(INPUT_CSV, OUTPUT_CSV)
