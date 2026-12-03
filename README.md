# ml-inference-api

A FastAPI service that serves a Hugging Face text-classification
(sentiment) model over HTTP, plus a small fine-tuning script that trains
the model it serves.

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | service status, active model, and serving mode |
| POST | `/predict` | classify one text: `{"text": "..."}` -> label + score |

Request bodies are validated with pydantic (`text` must be 1–2000
characters); invalid requests get a `422` with details.

## Which model is served?

In order of preference:

1. `./model_output` — a model you fine-tuned locally with `train.py`
2. `distilbert-base-uncased-finetuned-sst-2-english` from Hugging Face
   (override with the `MODEL_NAME` environment variable)
3. A tiny built-in **lexicon fallback** — used only if no transformer
   model can be loaded (for example, no network access). `/health`
   reports `"mode": "lexicon-fallback"` in that case, so the fallback is
   never silent.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# CPU-only torch (smaller download) on Linux:
#   pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Run the API

```bash
uvicorn app:app --host 0.0.0.0 --port 8000

curl localhost:8000/health
# {"status":"ok","model":"distilbert-base-uncased-finetuned-sst-2-english",
#  "mode":"transformers"}

curl -X POST localhost:8000/predict \
     -H 'Content-Type: application/json' \
     -d '{"text": "I loved this product, it works great"}'
# {"text":"I loved this product, it works great","label":"POSITIVE",
#  "score":...,"model":"distilbert-base-uncased-finetuned-sst-2-english"}
```

Interactive docs are at `http://localhost:8000/docs`.

## Fine-tune your own model

```bash
python train.py            # ~a few minutes on CPU
```

`train.py` fine-tunes `distilbert-base-uncased` on the bundled demo
dataset (`data/dataset.csv`: 48 short product-review sentences with
binary sentiment labels, written for this project), prints eval metrics,
and saves the result to `./model_output`. Restart the API and `/health`
will show it is serving your fine-tuned model.

The dataset is intentionally tiny — the point is a complete, runnable
fine-tuning loop (tokenize -> train -> evaluate -> save -> serve), not a
production-quality classifier.

## Layout

```
app.py            FastAPI service (/health, /predict, model loading)
train.py          DistilBERT fine-tuning script
data/dataset.csv  48-row demo sentiment dataset
requirements.txt
```

## License

MIT — see [LICENSE](LICENSE).
