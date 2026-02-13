import os
import re
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# =========================
# CONFIG (EDIT PATHS)
# =========================
BASE_DIR = r"C:\Users\anwar\OneDrive\Desktop\AI_Automation_Practice\fake_news_detector_project"
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")

FAKE_CSV = os.path.join(DATA_DIR, "Fake.csv")
TRUE_CSV = os.path.join(DATA_DIR, "True.csv")

MODEL_PATH = os.path.join(OUT_DIR, "fake_news_model.joblib")
VECTORIZER_PATH = os.path.join(OUT_DIR, "tfidf_vectorizer.joblib")
REPORT_PATH = os.path.join(OUT_DIR, "report.txt")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def clean_text(text: str) -> str:
    """
    Basic text cleaning:
    - lowercasing
    - remove URLs
    - remove non-letter characters (keep spaces)
    - remove extra spaces
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)      # remove links
    text = re.sub(r"[^a-z\s]", " ", text)             # keep only letters/spaces
    text = re.sub(r"\s+", " ", text).strip()          # remove extra spaces
    return text


def load_dataset(fake_path: str, true_path: str) -> pd.DataFrame:
    """
    Loads Fake.csv and True.csv and creates a single labeled dataset:
    - label 1 = fake
    - label 0 = real
    """
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    # Some versions of this dataset contain columns: title, text, subject, date
    # We'll mainly use "text" + "title" if available.
    fake_df["label"] = 1
    true_df["label"] = 0

    df = pd.concat([fake_df, true_df], ignore_index=True)

    # Create a combined text field
    # If title doesn't exist, use empty.
    if "title" not in df.columns:
        df["title"] = ""
    if "text" not in df.columns:
        raise ValueError("Dataset must contain a 'text' column.")

    df["combined"] = (df["title"].fillna("") + " " + df["text"].fillna("")).str.strip()

    # Clean text
    df["combined_clean"] = df["combined"].apply(clean_text)

    # Drop empty cleaned rows
    df = df[df["combined_clean"].str.len() > 10].reset_index(drop=True)

    return df


def main():
    ensure_dir(OUT_DIR)

    if not os.path.exists(FAKE_CSV) or not os.path.exists(TRUE_CSV):
        print("Dataset files not found.")
        print("Expected:", FAKE_CSV)
        print("Expected:", TRUE_CSV)
        print("\nPut Fake.csv and True.csv into:", DATA_DIR)
        return

    # 1) Load + preprocess dataset
    df = load_dataset(FAKE_CSV, TRUE_CSV)

    X = df["combined_clean"]
    y = df["label"]

    # 2) Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3) Convert text -> numeric features (TF-IDF)
    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        stop_words="english"
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 4) Train classifier
    model = LogisticRegression(max_iter=5000)
    model.fit(X_train_vec, y_train)

    # 5) Evaluate
    y_pred = model.predict(X_test_vec)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    rep = classification_report(y_test, y_pred, digits=4)

    print("Accuracy:", round(acc, 4))
    print("Confusion Matrix:\n", cm)
    print("Classification Report:\n", rep)

    # 6) Save model + vectorizer (so you can predict later)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    # 7) Save report
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("FAKE NEWS DETECTION REPORT\n")
        f.write("==========================\n\n")
        f.write(f"Total samples: {len(df)}\n")
        f.write(f"Train size: {len(X_train)}\n")
        f.write(f"Test size: {len(X_test)}\n\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write("Confusion Matrix:\n")
        f.write(str(cm) + "\n\n")
        f.write("Classification Report:\n")
        f.write(rep + "\n\n")
        f.write("Saved files:\n")
        f.write(f"- Model: {MODEL_PATH}\n")
        f.write(f"- Vectorizer: {VECTORIZER_PATH}\n")

    print("\nSaved:")
    print("- Model:", MODEL_PATH)
    print("- Vectorizer:", VECTORIZER_PATH)
    print("- Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
