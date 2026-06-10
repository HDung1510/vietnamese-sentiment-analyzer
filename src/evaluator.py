import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.model import SentimentAnalyzer


def evaluate_csv(
    csv_path: str,
    text_col: str = "text",
    label_col: str = "label",
) -> dict:
    df = pd.read_csv(csv_path)
    analyzer = SentimentAnalyzer()

    predictions = [
        analyzer.predict(str(text))["label"]
        for text in df[text_col].fillna("")
    ]
    labels = df[label_col].astype(str).tolist()

    return {
        "accuracy": accuracy_score(labels, predictions),
        "report": classification_report(
            labels,
            predictions,
            labels=["neg", "neu", "pos"],
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=["neg", "neu", "pos"],
        ).tolist(),
        "predictions": predictions,
    }
