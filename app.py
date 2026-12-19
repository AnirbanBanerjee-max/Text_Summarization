import csv
import io
import json
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)

from textSummarizer.logging import logger
from textSummarizer.config.configuration import ConfigurationManager
from textSummarizer.conponents.model_evaluation import ModelEvaluation
from textSummarizer.pipeline.prediction import (
    DEFAULT_MODEL_ID,
    PredictionPipeline,
    get_available_models,
    get_device,
    get_loaded_model_info,
    get_local_finetuned_path,
)

ARTIFACTS_DIR = BASE_DIR / "artifacts"
HISTORY_FILE = ARTIFACTS_DIR / "history.json"
LOG_FILE = BASE_DIR / "logs" / "running_logs.log"
DATASET_DIR = ARTIFACTS_DIR / "data_ingestion" / "samsum_dataset"
TRANSFORMED_DIR = ARTIFACTS_DIR / "data_transformation" / "samsum_dataset"
VALIDATION_FILE = ARTIFACTS_DIR / "data_validation" / "status.txt"
METRICS_FILE = ARTIFACTS_DIR / "model_evaluation" / "metrics.csv"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="AI Content Summarizer Studio",
    description="End-to-End Transformer Text Summarization Dashboard powered by FastAPI & Hugging Face",
    version="2.0.0",
)

templates_dir = BASE_DIR / "templates"
static_dir = BASE_DIR / "static"
templates_dir.mkdir(exist_ok=True)
static_dir.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
templates = Jinja2Templates(directory=str(templates_dir))

_HISTORY_LOCK = threading.Lock()
_EVAL_STATE_LOCK = threading.Lock()
_EVAL_STATE = {
    "running": False,
    "progress": 0,
    "total": 0,
    "message": "Idle",
    "model_id": None,
    "error": None,
    "last_result": None,
}
_DATASET_CACHE = None

SAMPLE_PRESETS = [
    {
        "id": "dialogue-weekend",
        "title": "Team Weekend Plan (Dialogue)",
        "category": "Dialogue",
        "text": (
            "Aarav: Hey everyone! Are we still on for the Lonavala trip this Saturday?\n"
            "Priya: Yes! I booked the Airbnb near Tiger Point for 6 people. Check-in is at 1 PM.\n"
            "Rohan: Awesome! I can drive my SUV, so 4 of us can fit easily with bags.\n"
            "Neha: I'll bring my car too for the remaining two. Should we leave from Pune by 7:30 AM to beat traffic?\n"
            "Aarav: Perfect. Let's meet at Balewadi High Street at 7:15 AM and grab coffee on the way.\n"
            "Priya: Don't forget warm jackets, the forecast says it might drizzle in the evening.\n"
            "Rohan: Good call. I'll also carry snacks, water bottles, and a Bluetooth speaker.\n"
            "Neha: Total Airbnb cost came to 9,600 rupees, so 1,600 each. Let's settle up via UPI tonight."
        ),
    },
    {
        "id": "meeting-notes",
        "title": "Product Sprint Standup (Meeting)",
        "category": "Meeting",
        "text": (
            "Manager: Good morning team. Let's review our Q4 launch blockers for the analytics dashboard.\n"
            "DevLead: The backend API latency issue is now fixed. Average response time dropped from 1.2s to 180ms after adding Redis caching.\n"
            "Designer: I've finalized the dark mode palette and mobile breakpoints. Handing off the Figma specs to frontend today.\n"
            "Frontend: Great, once I receive the tokens I can wrap up the responsive layout by Wednesday afternoon.\n"
            "QA: I found two minor bugs in the CSV export module—special Unicode characters aren't escaping properly, and empty filters trigger a warning.\n"
            "DevLead: I'll patch both bugs before Friday's code freeze so QA can re-verify over the weekend.\n"
            "Manager: Excellent. Let's target beta release next Tuesday morning and schedule a customer walkthrough on Thursday."
        ),
    },
    {
        "id": "tech-article",
        "title": "AI & Edge Computing (Article)",
        "category": "Article",
        "text": (
            "Over the past decade, artificial intelligence applications have relied heavily on massive cloud data centers "
            "housing thousands of specialized GPUs. While cloud-based inference enables unprecedented model sizes, it also "
            "introduces network latency, recurring infrastructure costs, and serious privacy concerns when sensitive user "
            "data must leave local devices. In response, researchers and hardware manufacturers are accelerating the shift "
            "toward edge AI—running optimized neural networks directly on laptops, smartphones, and embedded sensors. "
            "Techniques such as quantization, knowledge distillation, and structured pruning now compress multi-billion-parameter "
            "language and vision models to a fraction of their original footprint with minimal loss in accuracy. "
            "Meanwhile, dedicated neural processing units (NPUs) and mobile GPUs allow consumer devices to perform real-time "
            "transcription, translation, and summarization entirely offline. Analysts predict that hybrid architectures—"
            "combining fast local inference for routine tasks with cloud models for complex reasoning—will define the next "
            "generation of consumer and enterprise software."
        ),
    },
    {
        "id": "research-abstract",
        "title": "Healthcare NLP Study (Research)",
        "category": "Research",
        "text": (
            "Clinical discharge summaries play a critical role in continuity of care, yet physicians spend an average of "
            "two hours per shift manually drafting and reviewing unstructured patient notes. In this study, we evaluated "
            "sequence-to-sequence transformer architectures fine-tuned on anonymized hospital records to automate concise "
            "discharge summarization. Across 4,500 patient cases, our distilled encoder-decoder model achieved a ROUGE-L "
            "score of 0.44 and reduced average clinician drafting time by 58 percent compared to manual entry. Senior "
            "reviewers rated 91 percent of generated summaries as clinically accurate with no critical omissions, though "
            "dosage abbreviations occasionally required manual verification. Our findings indicate that human-in-the-loop "
            "NLP summarization systems can substantially reduce administrative burnout in hospitals while preserving "
            "patient safety when paired with lightweight verification workflows."
        ),
    },
]


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1)
    model_id: Optional[str] = None
    min_length: int = Field(default=25, ge=5, le=250)
    max_length: int = Field(default=128, ge=20, le=512)
    num_beams: int = Field(default=4, ge=1, le=8)
    length_penalty: float = Field(default=0.8, ge=0.2, le=2.5)


class CompareRequest(BaseModel):
    text: str = Field(..., min_length=1)
    reference_summary: str = Field(..., min_length=1)
    model_id: Optional[str] = None
    min_length: int = Field(default=15, ge=5, le=250)
    max_length: int = Field(default=100, ge=20, le=512)
    num_beams: int = Field(default=4, ge=1, le=8)


class EvaluateRequest(BaseModel):
    model_id: Optional[str] = None
    num_samples: int = Field(default=10, ge=2, le=50)
    batch_size: int = Field(default=2, ge=1, le=8)


def _load_history() -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_history(entries: list[dict]) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(entries[:100], indent=2, ensure_ascii=False), encoding="utf-8")


def _get_dataset():
    global _DATASET_CACHE
    if _DATASET_CACHE is not None:
        return _DATASET_CACHE
    if DATASET_DIR.is_dir():
        try:
            from datasets import load_from_disk
            _DATASET_CACHE = load_from_disk(str(DATASET_DIR))
            return _DATASET_CACHE
        except Exception as e:
            logger.warning(f"Failed to load SAMSum dataset: {e}")
    return None


def _read_validation_status() -> tuple[bool, str]:
    if not VALIDATION_FILE.exists():
        return False, "Not run yet"
    text = VALIDATION_FILE.read_text(encoding="utf-8").strip()
    is_valid = "True" in text.splitlines()[0] if text else False
    return is_valid, text


def _read_metrics() -> dict | None:
    if not METRICS_FILE.exists():
        return None
    try:
        with open(METRICS_FILE, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
            if not reader:
                return None
            row = reader[-1]
            parsed = {}
            for k, v in row.items():
                if k in ("rouge1", "rouge2", "rougeL", "rougeLsum"):
                    parsed[k] = round(float(v), 4)
                elif k == "samples":
                    parsed[k] = int(float(v))
                else:
                    parsed[k] = v
            return parsed
    except Exception as e:
        logger.warning(f"Failed reading metrics file: {e}")
        return None


def _get_pipeline_stages() -> list[dict]:
    ingested = DATASET_DIR.is_dir() and all(
        (DATASET_DIR / s).is_dir() for s in ("train", "validation", "test")
    )
    validated, val_detail = _read_validation_status()
    transformed = TRANSFORMED_DIR.is_dir()
    local_model = get_local_finetuned_path()
    metrics = _read_metrics()
    models = get_available_models()
    any_pretrained_cached = any(m.get("cached") for m in models)

    return [
        {
            "stage": 1,
            "name": "Data Ingestion",
            "status": "completed" if ingested else "pending",
            "detail": "SAMSum dataset extracted (train, validation, test)" if ingested else "Run data ingestion to download dataset",
            "path": "artifacts/data_ingestion/samsum_dataset",
        },
        {
            "stage": 2,
            "name": "Data Validation",
            "status": "completed" if validated else ("error" if VALIDATION_FILE.exists() else "pending"),
            "detail": val_detail.splitlines()[0] if val_detail else "Pending",
            "path": "artifacts/data_validation/status.txt",
        },
        {
            "stage": 3,
            "name": "Data Transformation",
            "status": "completed" if transformed else ("optional" if ingested else "pending"),
            "detail": "Tokenized dataset saved for fine-tuning" if transformed else "Optional for pretrained inference; ready when training",
            "path": "artifacts/data_transformation/samsum_dataset",
        },
        {
            "stage": 4,
            "name": "Model Readiness",
            "status": "completed" if (local_model or any_pretrained_cached) else "pending",
            "detail": f"Local fine-tuned model ready" if local_model else ("Pretrained HF Transformer cached & ready" if any_pretrained_cached else "Will download on first summarization"),
            "path": local_model or "Hugging Face Hub Cache",
        },
        {
            "stage": 5,
            "name": "Model Evaluation",
            "status": "completed" if metrics else "pending",
            "detail": (
                f"ROUGE-1: {metrics.get('rouge1', 0):.3f} | ROUGE-L: {metrics.get('rougeL', 0):.3f} ({metrics.get('samples', '?')} samples)"
                if metrics
                else "Not evaluated yet"
            ),
            "path": "artifacts/model_evaluation/metrics.csv",
        },
    ]


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/status")
async def api_status():
    import transformers
    info = get_loaded_model_info()
    return {
        "status": "ok",
        "device": info["device"],
        "cuda_available": info["cuda_available"],
        "gpu_name": info["gpu_name"],
        "torch_version": info["torch_version"],
        "transformers_version": transformers.__version__,
        "model": info,
        "default_model": DEFAULT_MODEL_ID,
        "pipeline_stages": _get_pipeline_stages(),
        "metrics_available": _read_metrics() is not None,
        "history_count": len(_load_history()),
    }


@app.get("/api/models")
async def api_models():
    return {
        "models": get_available_models(),
        "active": get_loaded_model_info(),
    }


@app.get("/api/presets")
async def api_presets():
    return {"presets": SAMPLE_PRESETS}


@app.post("/api/summarize")
def api_summarize(payload: SummarizeRequest):
    try:
        pipe = PredictionPipeline(model_id=payload.model_id)
        result = pipe.predict_detailed(
            text=payload.text,
            model_id=payload.model_id,
            min_length=payload.min_length,
            max_length=payload.max_length,
            num_beams=payload.num_beams,
            length_penalty=payload.length_penalty,
        )
        entry = {
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "input_preview": payload.text.strip()[:220],
            "input_text": payload.text.strip(),
            **result,
        }
        with _HISTORY_LOCK:
            history = _load_history()
            history.insert(0, entry)
            _save_history(history)
        return entry
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception(f"Summarization failed: {e}")
        raise HTTPException(status_code=500, detail=f"Summarization error: {e}")


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)):
    filename = file.filename or "uploaded.txt"
    ext = Path(filename).suffix.lower()
    raw = await file.read()
    if len(raw) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 5 MB).")

    try:
        if ext in (".txt", ".md", ".csv", ".log"):
            text = raw.decode("utf-8", errors="replace").strip()
        elif ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw))
            pages = [p.extract_text() or "" for p in reader.pages]
            text = "\n\n".join(pages).strip()
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Upload .txt, .md, or .pdf.",
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read file: {e}")

    if not text:
        raise HTTPException(status_code=400, detail="No readable text found in file.")

    return {
        "filename": filename,
        "text": text,
        "word_count": len(text.split()),
        "char_count": len(text),
    }


@app.get("/api/history")
async def api_history():
    return {"history": _load_history()}


@app.delete("/api/history/{entry_id}")
async def api_delete_history_item(entry_id: str):
    with _HISTORY_LOCK:
        history = _load_history()
        filtered = [h for h in history if h.get("id") != entry_id]
        _save_history(filtered)
    return {"deleted": len(history) - len(filtered), "remaining": len(filtered)}


@app.delete("/api/history")
async def api_clear_history():
    with _HISTORY_LOCK:
        _save_history([])
    return {"cleared": True}


@app.get("/api/dataset/stats")
async def api_dataset_stats(
    split: str = Query(default="test", pattern="^(train|validation|test)$"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=8, ge=1, le=30),
):
    ds = _get_dataset()
    if ds is None:
        return {"available": False, "splits": {}, "samples": [], "total": 0}

    splits = {name: len(ds[name]) for name in ds.keys()}
    if split not in ds:
        split = list(ds.keys())[0]

    part = ds[split]
    total = len(part)
    end = min(offset + limit, total)
    samples = []
    for idx in range(offset, end):
        row = part[idx]
        dialogue = row.get("dialogue", "")
        summary = row.get("summary", "")
        samples.append(
            {
                "index": idx,
                "id": row.get("id", str(idx)),
                "dialogue": dialogue,
                "summary": summary,
                "dialogue_words": len(dialogue.split()),
                "summary_words": len(summary.split()),
            }
        )

    # Calculate quick length distribution stats on first 200 items of test split
    sample_for_avg = ds["test"].select(range(min(200, len(ds["test"]))))
    avg_dialogue_words = round(
        sum(len(d.split()) for d in sample_for_avg["dialogue"]) / max(len(sample_for_avg), 1), 1
    )
    avg_summary_words = round(
        sum(len(s.split()) for s in sample_for_avg["summary"]) / max(len(sample_for_avg), 1), 1
    )

    return {
        "available": True,
        "splits": splits,
        "total_records": sum(splits.values()),
        "avg_dialogue_words": avg_dialogue_words,
        "avg_summary_words": avg_summary_words,
        "split": split,
        "offset": offset,
        "limit": limit,
        "total": total,
        "samples": samples,
    }


@app.post("/api/compare")
def api_compare(payload: CompareRequest):
    try:
        from rouge_score import rouge_scorer

        pipe = PredictionPipeline(model_id=payload.model_id)
        result = pipe.predict_detailed(
            text=payload.text,
            model_id=payload.model_id,
            min_length=payload.min_length,
            max_length=payload.max_length,
            num_beams=payload.num_beams,
        )
        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True
        )
        scores = scorer.score(payload.reference_summary.strip(), result["summary"])
        rouge = {
            name: {
                "precision": round(scores[name].precision, 4),
                "recall": round(scores[name].recall, 4),
                "fmeasure": round(scores[name].fmeasure, 4),
            }
            for name in ("rouge1", "rouge2", "rougeL", "rougeLsum")
        }
        return {
            **result,
            "reference_summary": payload.reference_summary.strip(),
            "rouge": rouge,
        }
    except Exception as e:
        logger.exception(f"Compare failed: {e}")
        raise HTTPException(status_code=500, detail=f"Comparison error: {e}")


@app.get("/api/metrics")
async def api_metrics():
    metrics = _read_metrics()
    return {
        "available": metrics is not None,
        "metrics": metrics,
        "eval_state": _EVAL_STATE,
    }


def _run_evaluation_job(model_id: str, num_samples: int, batch_size: int):
    try:
        with _EVAL_STATE_LOCK:
            _EVAL_STATE.update(
                {
                    "running": True,
                    "progress": 0,
                    "total": (num_samples + batch_size - 1) // batch_size,
                    "message": f"Loading {model_id}...",
                    "model_id": model_id,
                    "error": None,
                }
            )

        cfg = ConfigurationManager().get_model_evaluation_config()
        evaluator = ModelEvaluation(config=cfg)

        def on_progress(done, total):
            with _EVAL_STATE_LOCK:
                _EVAL_STATE["progress"] = done
                _EVAL_STATE["total"] = total
                _EVAL_STATE["message"] = f"Evaluating batch {done}/{total}..."

        result = evaluator.evaluate(
            model_name_override=None if model_id == "local:pegasus-samsum" else model_id,
            tokenizer_name_override=None if model_id == "local:pegasus-samsum" else model_id,
            num_samples=num_samples,
            batch_size=batch_size,
            progress_callback=on_progress,
        )
        with _EVAL_STATE_LOCK:
            _EVAL_STATE.update(
                {
                    "running": False,
                    "progress": _EVAL_STATE["total"],
                    "message": "Evaluation complete!",
                    "last_result": result,
                }
            )
    except Exception as e:
        logger.exception(f"Evaluation job failed: {e}")
        with _EVAL_STATE_LOCK:
            _EVAL_STATE.update(
                {
                    "running": False,
                    "message": "Evaluation failed",
                    "error": str(e),
                }
            )


@app.post("/api/evaluate")
async def api_evaluate(payload: EvaluateRequest):
    with _EVAL_STATE_LOCK:
        if _EVAL_STATE["running"]:
            raise HTTPException(status_code=409, detail="An evaluation job is already running.")
    model_id = payload.model_id or DEFAULT_MODEL_ID
    thread = threading.Thread(
        target=_run_evaluation_job,
        args=(model_id, payload.num_samples, payload.batch_size),
        daemon=True,
    )
    thread.start()
    return {"started": True, "model_id": model_id, "num_samples": payload.num_samples}


@app.get("/api/evaluate/status")
async def api_evaluate_status():
    return {"eval_state": _EVAL_STATE, "metrics": _read_metrics()}


@app.get("/api/logs")
async def api_logs(lines: int = Query(default=120, ge=10, le=500)):
    if not LOG_FILE.exists():
        return {"lines": [], "path": str(LOG_FILE)}
    try:
        all_lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        return {"lines": all_lines[-lines:], "total_lines": len(all_lines), "path": str(LOG_FILE)}
    except Exception as e:
        return {"lines": [f"Error reading logs: {e}"], "path": str(LOG_FILE)}


# ---- Backwards-compatible original routes ----
@app.post("/predict")
async def predict_route(request: Request, text: Optional[str] = None):
    if text is None:
        try:
            body = await request.json()
            text = body.get("text")
        except Exception:
            text = None
    if not text:
        raise HTTPException(status_code=400, detail="Provide 'text' as query param or JSON body.")
    obj = PredictionPipeline()
    return JSONResponse({"summary": obj.predict(text)})


@app.get("/train")
async def training():
    return JSONResponse(
        {
            "message": "Full Pegasus fine-tuning requires significant GPU memory & hours. "
            "Pretrained SAMSum/BART models are ready to use immediately in the dashboard, "
            "or run 'python main.py' from the project terminal to execute the full 5-stage pipeline."
        }
    )


@app.on_event("startup")
def _prewarm_default_model():
    """Pre-load the default cached model in background so first click is instant."""
    def _warm():
        try:
            from textSummarizer.pipeline.prediction import _is_model_cached, _load_model
            if _is_model_cached(DEFAULT_MODEL_ID):
                _load_model(DEFAULT_MODEL_ID)
        except Exception as e:
            logger.warning(f"Background model warmup skipped: {e}")
    threading.Thread(target=_warm, daemon=True).start()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=False)
