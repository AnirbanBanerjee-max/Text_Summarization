import os
from pathlib import Path
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from datasets import load_from_disk
from rouge_score import rouge_scorer
import torch
import pandas as pd
from tqdm import tqdm
from textSummarizer.entity import ModelEvaluationConfig
from textSummarizer.logging import logger


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config

    def generate_batch_sized_chunks(self, list_of_elements, batch_size):
        """Split the dataset into smaller batches that we can process simultaneously."""
        for i in range(0, len(list_of_elements), batch_size):
            yield list_of_elements[i : i + batch_size]

    def calculate_metric_on_test_ds(
        self,
        dataset,
        model,
        tokenizer,
        batch_size=4,
        device=None,
        column_text="dialogue",
        column_summary="summary",
        num_beams=4,
        max_length=128,
        progress_callback=None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        rouge_names = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
        scorer = rouge_scorer.RougeScorer(rouge_names, use_stemmer=True)
        totals = {name: 0.0 for name in rouge_names}
        count = 0

        texts = list(dataset[column_text])
        targets = list(dataset[column_summary])
        article_batches = list(self.generate_batch_sized_chunks(texts, batch_size))
        target_batches = list(self.generate_batch_sized_chunks(targets, batch_size))
        total_batches = len(article_batches)

        for idx, (article_batch, target_batch) in enumerate(
            tqdm(zip(article_batches, target_batches), total=total_batches)
        ):
            inputs = tokenizer(
                article_batch,
                max_length=1024,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                summaries = model.generate(
                    input_ids=inputs["input_ids"].to(device),
                    attention_mask=inputs["attention_mask"].to(device),
                    length_penalty=0.8,
                    num_beams=num_beams,
                    max_length=max_length,
                )

            decoded_summaries = [
                tokenizer.decode(s, skip_special_tokens=True).strip()
                for s in summaries
            ]

            for pred, ref in zip(decoded_summaries, target_batch):
                scores = scorer.score(ref, pred)
                for name in rouge_names:
                    totals[name] += scores[name].fmeasure
                count += 1

            if progress_callback:
                progress_callback(idx + 1, total_batches)

        return {name: round(totals[name] / max(count, 1), 6) for name in rouge_names}

    def evaluate(self, model_name_override=None, tokenizer_name_override=None, num_samples=10, batch_size=2, progress_callback=None):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_source = model_name_override or self.config.model_path
        tokenizer_source = tokenizer_name_override or (
            self.config.tokenizer_path if model_name_override is None else model_name_override
        )

        # Fallback to raw dataset if transformed dataset is not yet present
        data_path = self.config.data_path
        if not os.path.isdir(data_path):
            raw_path = os.path.join("artifacts", "data_ingestion", "samsum_dataset")
            if os.path.isdir(raw_path):
                data_path = raw_path
            else:
                raise FileNotFoundError(f"Dataset not found at {data_path} or {raw_path}")

        logger.info(f"Evaluating model '{model_source}' on {num_samples} SAMSum test samples ({device})")
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
        is_cached = os.path.isdir(
            os.path.join(cache_dir, "models--" + str(model_source).replace("/", "--"), "snapshots")
        )
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=is_cached)
        dtype = torch.float16 if device == "cuda" else torch.float32
        try:
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_source, dtype=dtype, local_files_only=is_cached
            ).to(device)
        except TypeError:
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_source, torch_dtype=dtype, local_files_only=is_cached
            ).to(device)
        model.eval()

        dataset_samsum = load_from_disk(data_path)
        test_split = dataset_samsum["test"]
        n = min(num_samples, len(test_split))
        subset = test_split.select(range(n))

        rouge_dict = self.calculate_metric_on_test_ds(
            subset,
            model,
            tokenizer,
            batch_size=batch_size,
            device=device,
            column_text="dialogue",
            column_summary="summary",
            num_beams=4,
            max_length=128,
            progress_callback=progress_callback,
        )

        Path(self.config.metric_file_name).parent.mkdir(parents=True, exist_ok=True)
        row = {
            "model": str(model_source),
            "samples": n,
            "device": device,
            **rouge_dict,
        }
        df = pd.DataFrame([row])
        df.to_csv(self.config.metric_file_name, index=False)
        logger.info(f"Saved evaluation metrics to {self.config.metric_file_name}: {rouge_dict}")
        return row

        

