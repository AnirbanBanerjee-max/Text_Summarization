import os
import threading
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from textSummarizer.config.configuration import ConfigurationManager
from textSummarizer.logging import logger


AVAILABLE_MODELS = [
    {
        "id": "philschmid/bart-large-cnn-samsum",
        "name": "BART-Large SAMSum (Recommended)",
        "description": "Fine-tuned on the exact SAMSum dialogue dataset used in this project. Best balance of accuracy and clarity for chats, emails, and articles.",
        "tag": "Dialogue + General",
        "default": True,
    },
    {
        "id": "sshleifer/distilbart-cnn-12-6",
        "name": "DistilBART CNN (Fast Mode)",
        "description": "Lightweight distilled model optimized for speed. Great for news articles, blogs, and long documents.",
        "tag": "Fast",
        "default": False,
    },
    {
        "id": "google/pegasus-cnn_dailymail",
        "name": "Google Pegasus CNN/DM (Base Config)",
        "description": "The project's base checkpoint defined in config/config.yaml. Higher memory usage; downloads ~2.3 GB on first use.",
        "tag": "Base Model",
        "default": False,
    },
]

DEFAULT_MODEL_ID = "philschmid/bart-large-cnn-samsum"

# Global model cache so we never reload weights on every request
_CACHE_LOCK = threading.Lock()
_LOADED_MODEL = None
_LOADED_TOKENIZER = None
_LOADED_MODEL_ID = None
_LOADED_DEVICE = None


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_local_finetuned_path() -> str | None:
    try:
        cfg = ConfigurationManager().get_model_evaluation_config()
        model_path = str(cfg.model_path)
        tokenizer_path = str(cfg.tokenizer_path)
        if os.path.isdir(model_path) and os.path.isdir(tokenizer_path):
            has_weights = any(
                f.endswith((".safetensors", ".bin")) for f in os.listdir(model_path)
            )
            if has_weights:
                return model_path
    except Exception:
        pass
    return None


def get_available_models() -> list[dict]:
    models = []
    local_path = get_local_finetuned_path()
    if local_path:
        models.append(
            {
                "id": "local:pegasus-samsum",
                "name": "Fine-Tuned Pegasus (Local Artifact)",
                "description": f"Locally trained checkpoint found at {local_path}.",
                "tag": "Local Trained",
                "default": True,
                "cached": True,
            }
        )
    for m in AVAILABLE_MODELS:
        entry = dict(m)
        if local_path:
            entry["default"] = False
        entry["cached"] = _is_model_cached(m["id"])
        models.append(entry)
    return models


def _is_model_cached(model_id: str) -> bool:
    if model_id == _LOADED_MODEL_ID:
        return True
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    folder_name = "models--" + model_id.replace("/", "--")
    return os.path.isdir(os.path.join(cache_dir, folder_name, "snapshots"))


def get_loaded_model_info() -> dict:
    return {
        "loaded": _LOADED_MODEL is not None,
        "model_id": _LOADED_MODEL_ID,
        "device": _LOADED_DEVICE or get_device(),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
    }


def _resolve_model_source(model_id: str | None) -> tuple[str, str, str]:
    """Return (canonical_id, model_path_or_id, tokenizer_path_or_id)."""
    if model_id == "local:pegasus-samsum":
        cfg = ConfigurationManager().get_model_evaluation_config()
        return ("local:pegasus-samsum", str(cfg.model_path), str(cfg.tokenizer_path))

    if model_id is None:
        local_path = get_local_finetuned_path()
        if local_path:
            cfg = ConfigurationManager().get_model_evaluation_config()
            return ("local:pegasus-samsum", str(cfg.model_path), str(cfg.tokenizer_path))
        model_id = DEFAULT_MODEL_ID

    return (model_id, model_id, model_id)


def _load_model(model_id: str | None = None):
    global _LOADED_MODEL, _LOADED_TOKENIZER, _LOADED_MODEL_ID, _LOADED_DEVICE

    canonical_id, model_src, tokenizer_src = _resolve_model_source(model_id)

    with _CACHE_LOCK:
        if _LOADED_MODEL is not None and _LOADED_MODEL_ID == canonical_id:
            return _LOADED_MODEL, _LOADED_TOKENIZER, _LOADED_MODEL_ID, _LOADED_DEVICE

        # Free previous model memory if switching
        if _LOADED_MODEL is not None:
            del _LOADED_MODEL
            _LOADED_MODEL = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        device = get_device()
        logger.info(f"Loading summarization model '{canonical_id}' on {device}...")
        start = time.time()

        use_local_only = _is_model_cached(canonical_id)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_src, local_files_only=use_local_only)
        dtype = torch.float16 if device == "cuda" else torch.float32
        try:
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_src, dtype=dtype, local_files_only=use_local_only
            ).to(device)
        except TypeError:
            # Older transformers versions use torch_dtype
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_src, torch_dtype=dtype, local_files_only=use_local_only
            ).to(device)
        model.eval()

        _LOADED_MODEL = model
        _LOADED_TOKENIZER = tokenizer
        _LOADED_MODEL_ID = canonical_id
        _LOADED_DEVICE = device

        logger.info(f"Model '{canonical_id}' ready on {device} in {time.time() - start:.1f}s")
        return model, tokenizer, canonical_id, device


class PredictionPipeline:
    def __init__(self, model_id: str | None = None):
        self.model_id = model_id
        try:
            self.config = ConfigurationManager().get_model_evaluation_config()
        except Exception:
            self.config = None

    def _chunk_text(self, text: str, tokenizer, max_chunk_tokens: int = 850) -> list[str]:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) <= max_chunk_tokens:
            return [text]
        chunks = []
        for i in range(0, len(tokens), max_chunk_tokens):
            chunk_ids = tokens[i : i + max_chunk_tokens]
            chunks.append(tokenizer.decode(chunk_ids, skip_special_tokens=True))
        return chunks

    def predict_detailed(
        self,
        text: str,
        model_id: str | None = None,
        min_length: int = 25,
        max_length: int = 128,
        num_beams: int = 4,
        length_penalty: float = 0.8,
    ) -> dict:
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Input text cannot be empty.")

        chosen_model = model_id or self.model_id
        model, tokenizer, active_id, device = _load_model(chosen_model)

        start = time.time()
        max_input_len = min(getattr(model.config, "max_position_embeddings", 1024) or 1024, 1024)
        min_length = max(5, min(int(min_length), int(max_length) - 5))
        max_length = max(20, min(int(max_length), 512))
        num_beams = max(1, min(int(num_beams), 8))
        length_penalty = max(0.2, min(float(length_penalty), 2.5))

        chunks = self._chunk_text(cleaned, tokenizer, max_chunk_tokens=max_input_len - 80)
        total_input_tokens = len(tokenizer.encode(cleaned, add_special_tokens=False))

        def _generate_one(segment: str, seg_min: int, seg_max: int) -> str:
            inputs = tokenizer(
                segment,
                max_length=max_input_len,
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    min_length=seg_min,
                    max_length=seg_max,
                    num_beams=num_beams,
                    length_penalty=length_penalty,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            return tokenizer.decode(
                output_ids[0], skip_special_tokens=True
            ).strip()

        if len(chunks) == 1:
            summary = _generate_one(chunks[0], min_length, max_length)
        else:
            # Map-reduce summarization for very long inputs
            partial_summaries = [
                _generate_one(c, max(15, min_length // 2), max(60, max_length // 2))
                for c in chunks[:5]
            ]
            combined = " ".join(partial_summaries)
            summary = _generate_one(combined, min_length, max_length)

        elapsed = round(time.time() - start, 2)
        output_tokens = len(tokenizer.encode(summary, add_special_tokens=False))
        orig_words = len(cleaned.split())
        sum_words = len(summary.split())
        compression = round((1 - (sum_words / max(orig_words, 1))) * 100, 1)

        return {
            "summary": summary,
            "model_id": active_id,
            "device": device,
            "inference_time_sec": elapsed,
            "original_words": orig_words,
            "summary_words": sum_words,
            "words_saved": max(0, orig_words - sum_words),
            "original_chars": len(cleaned),
            "summary_chars": len(summary),
            "original_tokens": total_input_tokens,
            "summary_tokens": output_tokens,
            "compression_ratio_pct": compression,
            "chunks_processed": len(chunks[:5]),
            "reading_time_saved_sec": max(0, round(((orig_words - sum_words) / 200) * 60)),
        }

    def predict(self, text: str) -> str:
        result = self.predict_detailed(text)
        return result["summary"]
