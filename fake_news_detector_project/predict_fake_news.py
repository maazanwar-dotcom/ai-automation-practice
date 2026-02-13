import os
import re
import joblib


# =========================
# CONFIG (EDIT PATHS)
# =========================
BASE_DIR = r"C:\Users\anwar\OneDrive\Desktop\AI_Automation_Practice\fake_news_detector_project"
OUT_DIR = os.path.join(BASE_DIR, "outputs")

MODEL_PATH = os.path.join(OUT_DIR, "fake_news_model.joblib")
VECTORIZER_PATH = os.path.join(OUT_DIR, "tfidf_vectorizer.joblib")


def clean_text(text: str) -> str:
    """
    Same cleaning function used during training.
    VERY IMPORTANT: preprocessing must match training!
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    # 1) Check files exist
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        print("Model or vectorizer not found.")
        print("Expected:", MODEL_PATH)
        print("Expected:", VECTORIZER_PATH)
        return

    # 2) Load trained model and vectorizer
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    print("Model and vectorizer loaded successfully!")
    print("Type/paste a news article (empty line to quit):\n")

    while True:
        text = input("Your news text: ").strip()
        if text == "":
            print("Exiting.")
            break

        # 3) Clean text (same as training)
        cleaned = clean_text(text)

        if len(cleaned) < 10:
            print("Text is too short. Please enter a longer article.\n")
            continue

        # 4) Convert text -> numeric features
        X = vectorizer.transform([cleaned])

        # 5) Predict
        pred = model.predict(X)[0]
        prob = model.predict_proba(X)[0]

        # Our labels:
        # 1 = fake, 0 = real
        if pred == 1:
            label = "FAKE"
            confidence = prob[1]
        else:
            label = "REAL"
            confidence = prob[0]

        print(f"Prediction: {label}")
        print(f"Confidence: {confidence:.3f}\n")


if __name__ == "__main__":
    main()
