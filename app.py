"""FastAPI service serving a text-classification (sentiment) model.

Model selection (first that works):
  1. ./model_output            - a model fine-tuned locally by train.py
  2. distilbert-base-uncased-finetuned-sst-2-english (downloaded from HF)
  3. built-in lexicon fallback - a tiny keyword scorer, used only if the
     transformer model cannot be loaded (e.g. no network). /health says
     which mode is active, so the fallback is never silent.

Endpoints:
  GET  /health   -> {"status": "ok", "model": ..., "mode": ...}
  POST /predict  -> {"text": ..., "label": "POSITIVE"|"NEGATIVE", "score": float}
                    request body validated with pydantic (1..2000 chars)

Run:
    uvicorn app:app --host 0.0.0.0 --port 8000
    curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
         -d '{"text": "I loved this product, it works great"}'
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

DEFAULT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
LOCAL_MODEL_DIR = Path(__file__).parent / "model_output"

# --------------------------------------------------------------------------
# Lexicon fallback (only used when no transformer model can be loaded)
# --------------------------------------------------------------------------
_POSITIVE = {"good", "great", "excellent", "love", "loved", "amazing",
             "happy", "best", "wonderful", "fantastic", "enjoy", "perfect"}
_NEGATIVE = {"bad", "terrible", "awful", "hate", "hated", "worst", "poor",
             "disappointing", "broken", "horrible", "sad", "angry"}


def lexicon_predict(text: str) -> tuple[str, float]:
    words = {w.strip(".,!?").lower() for w in text.split()}
    pos = len(words & _POSITIVE)
    neg = len(words & _NEGATIVE)
    if pos == neg:
        return "POSITIVE", 0.5
    label = "POSITIVE" if pos > neg else "NEGATIVE"
    return label, max(pos, neg) / (pos + neg)


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
class SentimentService:
    def __init__(self) -> None:
        self.mode = "lexicon-fallback"
        self.model_name = "built-in-lexicon"
        self._pipe = None
        self._load()

    def _load(self) -> None:
        candidates = []
        if LOCAL_MODEL_DIR.exists():
            candidates.append(str(LOCAL_MODEL_DIR))
        candidates.append(os.environ.get("MODEL_NAME", DEFAULT_MODEL))
        try:
            from transformers import pipeline

            for cand in candidates:
                try:
                    self._pipe = pipeline(
                        "text-classification", model=cand, tokenizer=cand
                    )
                    self.mode = "transformers"
                    self.model_name = cand
                    return
                except Exception:
                    continue
        except Exception:
            pass
        # fall through to lexicon fallback

    def predict(self, text: str) -> tuple[str, float]:
        if self._pipe is not None:
            out = self._pipe(text, truncation=True)[0]
            return out["label"].upper(), float(out["score"])
        return lexicon_predict(text)


service = SentimentService()

# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
app = FastAPI(title="ML Inference API", version="1.0.0")


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000,
                      description="Text to classify")


class PredictResponse(BaseModel):
    text: str
    label: str
    score: float
    model: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": service.model_name, "mode": service.mode}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    label, score = service.predict(req.text)
    return PredictResponse(
        text=req.text, label=label, score=round(score, 4), model=service.model_name
    )
