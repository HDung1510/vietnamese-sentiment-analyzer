import re
import time
import unicodedata
import os
from pathlib import Path
import warnings
from functools import lru_cache

from src.preprocessor import VietnamesePreprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HF_CACHE_DIR = PROJECT_ROOT / ".cache" / "huggingface"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings(
    "ignore",
    message="`resume_download` is deprecated.*",
    category=FutureWarning,
)


def local_model_path(model_name: str) -> str:
    cache_name = "models--" + model_name.replace("/", "--")
    snapshot_root = HF_CACHE_DIR / "hub" / cache_name / "snapshots"
    if snapshot_root.exists():
        snapshots = [path for path in snapshot_root.iterdir() if path.is_dir()]
        if snapshots:
            return str(sorted(snapshots, key=lambda path: path.stat().st_mtime)[-1])
    return model_name

LABELS = {
    "pos": {"name": "Tích cực", "color": "#2e7d32"},
    "neg": {"name": "Tiêu cực", "color": "#c62828"},
    "neu": {"name": "Trung lập", "color": "#f9a825"},
}


POSITIVE_WORDS = {
    "tot",
    "dep",
    "on",
    "hay",
    "nhanh",
    "hai long",
    "ung ho",
    "dang tien",
    "chat luong",
    "tuyet voi",
    "de hieu",
    "nhiet tinh",
    "huu ich",
    "thuc te",
    "ho tro",
    "day du",
}

NEGATIVE_WORDS = {
    "kem",
    "te",
    "cham",
    "that vong",
    "loi",
    "hong",
    "khong dung",
    "khong hai long",
    "cau tha",
    "qua dat",
    "qua nang",
    "chua ro",
    "kho theo kip",
    "thieu minh bach",
    "kho khan",
}


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text.lower())
    normalized = normalized.replace(chr(273), "d")
    return "".join(
        ch for ch in normalized if unicodedata.category(ch) != "Mn"
    )


def normalize_label(label: str) -> str:
    label = label.lower()
    if label.startswith("pos"):
        return "pos"
    if label.startswith("neg"):
        return "neg"
    if label.startswith("neu"):
        return "neu"
    return label


def count_hits(text: str, keywords: set[str]) -> int:
    hits = 0
    for keyword in keywords:
        pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"
        if re.search(pattern, text):
            hits += 1
    return hits


class SentimentAnalyzer:
    def __init__(
        self,
        model_name: str = "wonrax/phobert-base-vietnamese-sentiment",
        allow_fallback: bool = True,
    ):
        self.model_name = model_name
        self.allow_fallback = allow_fallback
        self.preprocessor = VietnamesePreprocessor()
        self._pipeline = None
        self.backend = "not_loaded"

    @property
    def pipeline(self):
        if self._pipeline is None:
            try:
                from transformers import pipeline

                model_path = local_model_path(self.model_name)
                self._pipeline = pipeline(
                    "text-classification",
                    model=model_path,
                    top_k=None,
                    device=-1,
                )
                self.backend = "phobert"
            except Exception:
                if not self.allow_fallback:
                    raise
                self._pipeline = False
                self.backend = "fallback"
        return self._pipeline

    def predict(self, text: str) -> dict:
        processed = self.preprocessor.process(text)
        start = time.time()

        if self.pipeline:
            raw_scores = self.pipeline(processed)[0]
            scores = {
                normalize_label(item["label"]): float(item["score"])
                for item in raw_scores
            }
            scores = {key: scores.get(key, 0.0) for key in LABELS}
        else:
            scores = self._fallback_scores(processed)

        label = max(scores, key=scores.get)
        elapsed = time.time() - start

        return {
            "text": text,
            "processed_text": processed,
            "label": label,
            "label_name": LABELS[label]["name"],
            "confidence": scores[label],
            "scores": scores,
            "inference_time": elapsed,
            "backend": self.backend,
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        return [self.predict(text) for text in texts]

    def _fallback_scores(self, text: str) -> dict:
        plain = strip_accents(text)
        pos_hits = count_hits(plain, POSITIVE_WORDS)
        neg_hits = count_hits(plain, NEGATIVE_WORDS)

        if pos_hits > neg_hits:
            return {"pos": 0.72, "neg": 0.10, "neu": 0.18}
        if neg_hits > pos_hits:
            return {"pos": 0.12, "neg": 0.72, "neu": 0.16}
        return {"pos": 0.22, "neg": 0.18, "neu": 0.60}


@lru_cache(maxsize=1)
def load_analyzer() -> SentimentAnalyzer:
    return SentimentAnalyzer()
