# 🤖 AI Automation Practice

This repository contains a collection of **Python, Automation, and Machine Learning mini-projects** built to demonstrate practical skills in:

- Python scripting
- Data cleaning and preprocessing
- Machine Learning (training, evaluation, prediction)
- NLP (Fake News Detection)
- API usage
- File automation

These projects are designed as **hands-on, end-to-end examples** of how AI and automation scripts are built in real-world workflows.

---

## 📁 Repository Structure

AI_AUTOMATION_PRACTICE/
│
├── fake_news_detector_project/
│ ├── data/ # Dataset folder (download from Kaggle)
│ ├── outputs/ # Generated outputs (ignored in git)
│ ├── fake_news_detector.py # Train + evaluate ML model
│ ├── predict_fake_news.py # Use trained model for prediction
│ └── README.md # Project-specific documentation
│
├── file_organizer.py # Organizes files into folders by type
├── csv_cleaner.py # Cleans CSV files (handles missing values, etc.)
├── api_fetcher.py # Fetches data from a public API and saves results
├── expense_analyzer_ml.py # ML-based expense analysis + prediction
├── train_model.py # Generic ML training + report automation script
│
└── README.md # (This file) Root documentation


---

## 🧪 Projects Overview

### 1️⃣ Fake News Detection System (ML + NLP)
📂 `fake_news_detector_project/`

- Trains a text classification model using **TF-IDF + Logistic Regression**
- Classifies news articles as **FAKE** or **REAL**
- Saves trained model and vectorizer
- Provides a separate script to **predict on new text without retraining**

**Tech used:** Python, Pandas, scikit-learn, NLP, Joblib

---

### 2️⃣ Expense Analyzer with ML
📄 `expense_analyzer_ml.py`

- Loads expense data from CSV
- Cleans and aggregates data
- Uses ML to:
  - Predict next month’s spending (Regression)
  - Classify overspending risk (Classification)
- Generates reports and plots automatically

**Tech used:** Python, Pandas, scikit-learn, Matplotlib

---

### 3️⃣ ML Training Automation Script
📄 `train_model.py`

- Loads a built-in dataset
- Trains a Machine Learning model
- Evaluates accuracy
- Saves results to a text report

**Tech used:** Python, scikit-learn

---

### 4️⃣ API Fetcher Script
📄 `api_fetcher.py`

- Calls a public REST API
- Prints the result
- Saves output to JSON and text files

**Tech used:** Python, requests, JSON

---

### 5️⃣ CSV Cleaner
📄 `csv_cleaner.py`

- Loads a CSV file
- Cleans missing or invalid values
- Saves a cleaned version of the dataset

**Tech used:** Python, Pandas

---

### 6️⃣ File Organizer
📄 `file_organizer.py`

- Organizes files in a folder by type (e.g., images, documents, etc.)
- Demonstrates filesystem automation using Python

**Tech used:** Python, os, shutil

---

## 🛠️ Requirements

Install dependencies with:

```bash
pip install pandas scikit-learn joblib requests matplotlib
(Some scripts may not need all of these, but this covers the full repo.)

▶️ How to Run
Open Command Prompt / Terminal

Navigate to this repository folder:

cd path\to\AI_AUTOMATION_PRACTICE
Run any script, for example:

python file_organizer.py
python csv_cleaner.py
python api_fetcher.py
python expense_analyzer_ml.py
For the Fake News project, go into:

cd fake_news_detector_project
python fake_news_detector.py
python predict_fake_news.py
