# Vietnamese Sentiment Analyzer

Vietnamese Sentiment Analyzer is a small NLP web app for classifying Vietnamese feedback into positive, negative, and neutral sentiment. The app uses a PhoBERT-based sentiment model, provides a Streamlit interface, and includes a simple evaluation script for CSV datasets.

The project is built as a practical deployment demo: a user can enter one sentence, upload a CSV file, inspect confidence scores, and export predictions.

## Features

- Single-text sentiment prediction for Vietnamese feedback
- Batch prediction from CSV files
- Confidence scores for `pos`, `neg`, and `neu`
- Evaluation script for CSV files with `text,label` columns
- Optional UIT-VSFC export script

## Project Structure

```text
app.py
demo_cli.py
evaluate.py
requirements.txt
data/uit_vsfc_sample.csv
scripts/export_uit_vsfc.py
src/evaluator.py
src/model.py
src/preprocessor.py
```

## Model

The main model is `wonrax/phobert-base-vietnamese-sentiment`, loaded through Hugging Face Transformers.

The app uses three labels:

| Label | Meaning |
|---|---|
| `pos` | Positive |
| `neg` | Negative |
| `neu` | Neutral |

## Dataset

The evaluation flow is designed around UIT-VSFC, a Vietnamese student feedback sentiment dataset. For quick local testing, the repository includes [data/uit_vsfc_sample.csv](data/uit_vsfc_sample.csv).

Expected CSV format:

```csv
text,label
"Giảng viên giảng bài dễ hiểu, nhiệt tình hỗ trợ sinh viên.",pos
```

Export a small UIT-VSFC test subset:

```bash
python scripts/export_uit_vsfc.py --split test --output data/uit_vsfc_test.csv --limit 300
```

## Local Setup

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Run a quick CLI check:

```bash
python -X utf8 demo_cli.py
```

Run evaluation:

```bash
python -X utf8 evaluate.py --csv data\uit_vsfc_sample.csv
```

Start the web app:

```bash
streamlit run app.py
```

## Demo

[Live demo](https://huggingface.co/spaces/HDung1510/vietnamese-sentiment-analyzer)

## Notes

- The model is downloaded on first run and cached by Hugging Face Transformers.
- `venv`, model cache files, and generated evaluation exports are excluded from Git.
