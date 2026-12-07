# Amazon Product Review Sentiment Analysis

A Python machine-learning project that classifies product reviews as **positive** or **negative** using Scikit-learn.

## Features
- Loads review text and sentiment labels from CSV
- Removes missing values, duplicate rows, and invalid labels
- Converts text into numerical TF-IDF features
- Splits data into training and testing sets
- Trains a Logistic Regression classifier
- Evaluates using accuracy, F1-score, and a classification report
- Predicts sentiment for a new review entered by the user
- Saves evaluation reports and test predictions in `outputs/`

## Tools
Python 3, Pandas, NumPy, Scikit-learn

## Project structure
```text
amazon_product_review_sentiment/
├── data/amazon_reviews.csv
├── outputs/
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Run the project
1. Install Python 3.
2. Open this folder in VS Code.
3. Install dependencies:
   `pip install -r requirements.txt`
4. Run:
   `python main.py`
5. Enter a sample product review when prompted.

## Dataset note
The included CSV is a small illustrative dataset created for demonstrating the workflow. It is not an official Amazon dataset and does not contain real customer reviews. Model scores on this sample should not be interpreted as real-world performance. Replace it with an appropriately licensed real review dataset for a stronger evaluation.

## Model workflow
1. Load and clean review data.
2. Split reviews into training and testing sets.
3. Convert text into TF-IDF features.
4. Train a Logistic Regression classifier.
5. Evaluate using accuracy and F1-score.
6. Predict sentiment for a new review.

## Author
G. Varsha
