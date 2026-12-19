from transformers import TrainingArguments, Trainer
from transformers import DataCollatorForSeq2Seq
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from datasets import load_dataset, load_from_disk
from textSummarizer.entity import ModelTrainerConfig
import torch
import os


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config


    
    def train(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(self.config.model_ckpt)
        model_pegasus = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_ckpt).to(device)
        seq2seq_data_collator = DataCollatorForSeq2Seq(tokenizer, model=model_pegasus)
        
        #loading data 
        dataset_samsum_pt = load_from_disk(self.config.data_path)

        # Use config values and stay compatible across transformers 4.x / 5.x
        import inspect
        sig = inspect.signature(TrainingArguments.__init__)
        eval_key = "eval_strategy" if "eval_strategy" in sig.parameters else "evaluation_strategy"
        tok_kwargs = {"processing_class": tokenizer} if "processing_class" in inspect.signature(Trainer.__init__).parameters else {"tokenizer": tokenizer}

        trainer_kwargs = {
            "output_dir": self.config.root_dir,
            "num_train_epochs": self.config.num_train_epochs,
            "warmup_steps": self.config.warmup_steps,
            "per_device_train_batch_size": self.config.per_device_train_batch_size,
            "per_device_eval_batch_size": self.config.per_device_train_batch_size,
            "weight_decay": self.config.weight_decay,
            "logging_steps": self.config.logging_steps,
            eval_key: self.config.evaluation_strategy,
            "eval_steps": self.config.eval_steps,
            "save_steps": int(float(self.config.save_steps)),
            "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
            "fp16": torch.cuda.is_available(),
        }
        trainer_args = TrainingArguments(**trainer_kwargs)

        trainer = Trainer(
            model=model_pegasus,
            args=trainer_args,
            data_collator=seq2seq_data_collator,
            train_dataset=dataset_samsum_pt["train"],
            eval_dataset=dataset_samsum_pt["validation"],
            **tok_kwargs,
        )
        
        trainer.train()

        ## Save model
        model_pegasus.save_pretrained(os.path.join(self.config.root_dir,"pegasus-samsum-model"))
        ## Save tokenizer
        tokenizer.save_pretrained(os.path.join(self.config.root_dir,"tokenizer"))
