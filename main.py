"""
Amazon Product Review Sentiment Analysis
Classifies reviews as positive or negative with TF-IDF and Logistic Regression.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "amazon_reviews.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

def load_and_clean_data():
    """Load review data and remove missing, duplicate, or invalid records."""
    if not DATA_PATH.exists():
        raise FileNotFoundError("Place amazon_reviews.csv inside the data folder.")
    data = pd.read_csv(DATA_PATH)
    data = data.dropna(subset=["review", "sentiment"]).drop_duplicates()
    data["review"] = data["review"].astype(str).str.strip()
    data["sentiment"] = data["sentiment"].astype(str).str.lower().str.strip()
    data = data[data["sentiment"].isin(["positive", "negative"])]
    data = data[data["review"] != ""]
    return data

def train_and_evaluate(data):
    """Split data, create TF-IDF features, train the model, and evaluate it."""
    X_train, X_test, y_train, y_test = train_test_split(
        data["review"], data["sentiment"],
        test_size=0.25, random_state=42, stratify=data["sentiment"]
    )
    vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english",
        ngram_range=(1, 2), max_features=5000
    )
    X_train_features = vectorizer.fit_transform(X_train)
    X_test_features = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_features, y_train)
    predictions = model.predict(X_test_features)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, pos_label="positive")
    OUTPUT_DIR.mkdir(exist_ok=True)

    report = classification_report(y_test, predictions, zero_division=0)
    (OUTPUT_DIR / "classification_report.txt").write_text(
        report + f"\\nAccuracy: {accuracy:.4f}\\nF1-score: {f1:.4f}\\n",
        encoding="utf-8"
    )
    pd.DataFrame({
        "actual_sentiment": y_test.reset_index(drop=True),
        "predicted_sentiment": predictions
    }).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    matrix = confusion_matrix(y_test, predictions, labels=["negative", "positive"])
    pd.DataFrame(
        matrix,
        index=["Actual negative", "Actual positive"],
        columns=["Predicted negative", "Predicted positive"]
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    print("\\n========== MODEL EVALUATION ==========")
    print(f"Training reviews : {len(X_train)}")
    print(f"Testing reviews  : {len(X_test)}")
    print(f"Accuracy         : {accuracy:.2%}")
    print(f"F1-score         : {f1:.4f}")
    print("\\nClassification report:")
    print(report)
    return model, vectorizer

def predict_new_review(model, vectorizer):
    """Predict sentiment for a review entered by the user."""
    print("\\n========== TRY A NEW REVIEW ==========")
    review = input("Enter a product review (or press Enter to skip): ").strip()
    if review:
        prediction = model.predict(vectorizer.transform([review]))[0]
        print(f"Predicted sentiment: {prediction.upper()}")

def main():
    print("Amazon Product Review Sentiment Analysis")
    data = load_and_clean_data()
    print(f"\\nLoaded {len(data)} cleaned reviews.")
    print("Sentiment distribution:")
    print(data["sentiment"].value_counts().to_string())
    model, vectorizer = train_and_evaluate(data)
    predict_new_review(model, vectorizer)
    print(f"\\nEvaluation files saved in: {OUTPUT_DIR}")
    print("Project completed successfully!")

if __name__ == "__main__":
    main()
