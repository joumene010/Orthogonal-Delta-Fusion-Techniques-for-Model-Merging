from ast import Dict
from typing import Tuple
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
from src.utils.config import CFG, GLUE_TASK_CONFIG
from src.modeling.evaluation import preprocess_examples, compute_metrics
import logging

logger = logging.getLogger(__name__)


def train_model(
    task: str, cfg: CFG, model_config: Dict
) -> Tuple[torch.nn.Module, object, AutoTokenizer]:
    """Train a model on a GLUE task.

    Args:
        task: GLUE task name.
        cfg: Configuration object.
        model_config: Model configuration dictionary.

    Returns:
        Tuple of (trained model, tokenizer).
    """
    logger.info(f"Training task: {task}")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    repo_id = model_config.get(task, {}).get("repo_id")
    model_type = model_config.get(task, {}).get("model_type", "sequence_classification")
    num_labels = model_config.get(task, {}).get(
        "num_labels", GLUE_TASK_CONFIG[task]["num_labels"]
    )

    if not repo_id:
        raise ValueError(f"No Hugging Face repo mapping for task {task}")

    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    if model_type == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(repo_id)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            repo_id, num_labels=num_labels
        )
    model.to(cfg.device)

    dataset = load_dataset("glue", task)
    train_split = dataset["train"]
    # Add validation split handling like in clean_modeling.py
    val_split = (
        dataset["validation_matched"] if task == "mnli" else dataset["validation"]
    )

    train_dataset = (
        train_split.shuffle(seed=cfg.seed)
        .select(range(min(cfg.train_size, len(train_split))))
        .map(lambda x: preprocess_examples(x, task, tokenizer), batched=True)
    )

    # Add validation dataset processing
    if task == "mnli":
        max_val = len(val_split)
    else:
        max_val = min(
            cfg.eval_size if hasattr(cfg, "eval_size") else 1000, len(val_split)
        )

    val_dataset = (
        val_split.shuffle(seed=cfg.seed)
        .select(range(max_val))
        .map(lambda x: preprocess_examples(x, task, tokenizer), batched=True)
    )

    keep = ["input_ids", "attention_mask", "token_type_ids", "labels"]
    train_dataset = train_dataset.remove_columns(
        [c for c in train_dataset.column_names if c not in keep]
    )
    val_dataset = val_dataset.remove_columns(
        [c for c in val_dataset.column_names if c not in keep]
    )

    training_args = TrainingArguments(
        output_dir=f"./artifacts/{task}",
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_train,
        per_device_eval_batch_size=cfg.batch_eval,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=cfg.log_interval,
        report_to=[],
        seed=cfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,  # Add validation dataset
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda p: compute_metrics(p, task),
    )

    trainer.train()

    model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return model, val_dataset, tokenizer
