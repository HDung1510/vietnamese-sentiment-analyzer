import argparse

import pandas as pd
from datasets import load_dataset


LABEL_MAP = {
    0: "neg",
    1: "neu",
    2: "pos",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", default="data/uit_vsfc_test.csv")
    parser.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()

    dataset = load_dataset("uitnlp/vietnamese_students_feedback", split=args.split)
    df = pd.DataFrame(dataset)

    text_col = "sentence" if "sentence" in df.columns else "text"
    label_col = "sentiment" if "sentiment" in df.columns else "label"

    output = pd.DataFrame(
        {
            "text": df[text_col].astype(str),
            "label": df[label_col].map(LABEL_MAP).fillna(df[label_col]),
        }
    )
    output.head(args.limit).to_csv(args.output, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
