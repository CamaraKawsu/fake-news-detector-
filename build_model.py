"""
Trains the TF-IDF + Logistic Regression fake-news classifier on the real
LIAR dataset (Wang, ACL 2017) and saves it to model.pkl for the Streamlit app.

Label mapping (6-way -> binary), matching the project's presentation script:
  REAL (1): true, mostly-true, half-true
  FAKE (0): barely-true, false, pants-fire
"""
import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import RandomOverSampler

COLS = ["id", "label", "statement", "subject", "speaker", "job", "state",
        "party", "barely_true_c", "false_c", "half_true_c", "mostly_true_c",
        "pants_on_fire_c", "venue"]

LABEL_MAP = {
    "true": 1, "mostly-true": 1, "half-true": 1,
    "barely-true": 0, "false": 0, "pants-fire": 0,
}


def load(split):
    df = pd.read_csv(f"data/{split}.tsv", sep="\t", header=None, names=COLS)
    df["y"] = df["label"].map(LABEL_MAP)
    df = df.dropna(subset=["y", "statement"])
    df["y"] = df["y"].astype(int)
    return df[["statement", "y"]]


def main():
    train_df = load("train")
    valid_df = load("valid")
    test_df = load("test")

    print(f"Train: {len(train_df)}  Valid: {len(valid_df)}  Test: {len(test_df)}")
    print("Train class balance:\n", train_df["y"].value_counts())

    # Balance the TRAINING set only (never touch valid/test) -- matches
    # the "How did you handle class imbalance?" QA answer in the script.
    ros = RandomOverSampler(random_state=42)
    X_res, y_res = ros.fit_resample(train_df[["statement"]], train_df["y"])
    print("After oversampling:\n", y_res.value_counts())

    vectorizer = TfidfVectorizer(
        max_features=10000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True
    )
    clf = LogisticRegression(max_iter=1000, C=1.0)

    pipeline = Pipeline([("tfidf", vectorizer), ("clf", clf)])
    pipeline.fit(X_res["statement"], y_res)

    # Evaluate on held-out test set
    preds = pipeline.predict(test_df["statement"])
    acc = accuracy_score(test_df["y"], preds)
    prec = precision_score(test_df["y"], preds)
    rec = recall_score(test_df["y"], preds)
    f1 = f1_score(test_df["y"], preds)

    print(f"\nTest Accuracy : {acc:.4f}")
    print(f"Test Precision: {prec:.4f}")
    print(f"Test Recall   : {rec:.4f}")
    print(f"Test F1       : {f1:.4f}")

    with open("model.pkl", "wb") as f:
        pickle.dump(pipeline, f)
    print("\nSaved model.pkl")


if __name__ == "__main__":
    main()
