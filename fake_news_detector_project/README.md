# 📰 Fake News Detection System (Pure ML + NLP)

This project is a **pure Machine Learning** based Fake News Detection system built using **Python, scikit-learn, and NLP techniques**.  
It trains a text classification model to distinguish between **Fake** and **Real** news articles and allows reuse of the trained model for prediction on new unseen text.

---

## 🚀 Features

- Loads and preprocesses real-world news datasets
- Cleans and normalizes text data
- Converts text to numerical features using **TF-IDF**
- Trains a **Logistic Regression** classifier
- Evaluates model using:
  - Accuracy
  - Confusion Matrix
  - Precision, Recall, F1-score
- Saves:
  - Trained model
  - TF-IDF vectorizer
  - Evaluation report
- Provides a **separate prediction script** to classify new articles **without retraining**

---

## 🧠 ML Pipeline

1. Load dataset (Fake.csv + True.csv)
2. Text preprocessing (lowercase, remove URLs, symbols, extra spaces)
3. Feature extraction using **TF-IDF Vectorizer**
4. Train/Test split
5. Train **Logistic Regression** classifier
6. Evaluate performance
7. Save model + vectorizer
8. Load saved model and predict on new text

---

## 📁 Project Structure

fake_news_project/
│
├── data/
│ ├── Fake.csv
│ └── True.csv
│
├── outputs/
│ ├── fake_news_model.joblib
│ ├── tfidf_vectorizer.joblib
│ └── report.txt
│
├── fake_news_detector.py # Training + evaluation script
├── predict_fake_news.py # Inference / prediction script
└── README.md


---

## 📦 Requirements

Install dependencies using:

```bash
pip install pandas scikit-learn joblib
📊 Dataset
Use the Kaggle dataset:

Fake and Real News Dataset

It contains two files:

Fake.csv → Fake news articles

True.csv → Real news articles

Place both files inside:

fake_news_project/data/
🏋️‍♂️ Training the Model
Run:

python fake_news_detector.py
This will:

Train the ML model

Evaluate it on test data

Save:

fake_news_model.joblib

tfidf_vectorizer.joblib

report.txt (performance report)

🔮 Using the Model for Prediction (No Retraining)
Run:

python predict_fake_news.py
Then:

Paste a news article

The script will output:

Prediction: FAKE or REAL

Confidence score

Press Enter on empty input to exit.

🧪 Example Use Case
Paste a news article text

The system classifies it as:

FAKE or REAL

Shows confidence score from the ML model

🛠️ Model Used
TF-IDF Vectorizer for text feature extraction

Logistic Regression for classification

Why Logistic Regression?

Fast and reliable for text classification

Strong baseline for NLP tasks

Easy to interpret and explain