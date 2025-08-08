import argparse
import logging
import random
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set seed for reproducibility
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# Define task-specific configurations
GLUE_TASK_CONFIG = {
    "cola": {"num_labels": 2, "input_keys": ["sentence"], "primary_metric": "mcc"},
    "sst2": {"num_labels": 2, "input_keys": ["sentence"], "primary_metric": "accuracy"},
    "mrpc": {
        "num_labels": 2,
        "input_keys": ["sentence1", "sentence2"],
        "primary_metric": "f1",
    },
    "qqp": {
        "num_labels": 2,
        "input_keys": ["question1", "question2"],
        "primary_metric": "f1",
    },
    "stsb": {
        "num_labels": 1,
        "input_keys": ["sentence1", "sentence2"],
        "primary_metric": "combined_score",
    },
    "mnli": {
        "num_labels": 3,
        "input_keys": ["premise", "hypothesis"],
        "primary_metric": "accuracy",
    },
    "qnli": {
        "num_labels": 2,
        "input_keys": ["question", "sentence"],
        "primary_metric": "accuracy",
    },
    "rte": {
        "num_labels": 2,
        "input_keys": ["sentence1", "sentence2"],
        "primary_metric": "accuracy",
    },
    "wnli": {
        "num_labels": 2,
        "input_keys": ["sentence1", "sentence2"],
        "primary_metric": "accuracy",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune BERT on a single GLUE task")
    parser.add_argument(
        "--task_name",
        type=str,
        required=True,
        choices=list(GLUE_TASK_CONFIG.keys()),
        help="The name of the GLUE task to fine-tune on",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results",
        help="The directory to save the model checkpoint",
    )
    args = parser.parse_args()
    return args


def preprocess_examples(examples, task: str, tokenizer):
    config = GLUE_TASK_CONFIG[task]
    keys = config["input_keys"]
    if len(keys) == 1:
        result = tokenizer(
            examples[keys[0]], truncation=True, padding=True, max_length=128
        )
    else:
        result = tokenizer(
            examples[keys[0]],
            examples[keys[1]],
            truncation=True,
            padding=True,
            max_length=128,
        )
    if "label" in examples:
        result["labels"] = examples["label"]
    return result


def compute_metrics(eval_pred, task: str) -> dict:
    logits, labels = eval_pred
    if task == "stsb":
        preds = logits.squeeze()
        pearson = pearsonr(preds, labels)[0]
        spearman = spearmanr(preds, labels)[0]
        return {
            "pearson": pearson,
            "spearmanr": spearman,
            "combined_score": (pearson + spearman) / 2,
        }
    else:
        preds = np.argmax(logits, axis=1)
        acc = accuracy_score(labels, preds)
        out = {"accuracy": acc}
        if task == "cola":
            out["mcc"] = matthews_corrcoef(labels, preds)
        elif task in ["mrpc", "qqp"]:
            out["f1"] = f1_score(labels, preds)
        return out


# Placeholder for CFG
class CFG:
    seed = 42
    model_name = "bert-base-uncased"
    epochs = 3
    batch_train = 32
    batch_eval = 32
    log_interval = 100
    train_size = float("inf")  # Will be handled dynamically
    eval_size = float("inf")  # Will be handled dynamically
    device = "cuda" if torch.cuda.is_available() else "cpu"
    learning_rate = 3e-5
    warmup_proportion = 0.1


def main():
    args = parse_args()
    task_name = args.task_name
    output_dir = os.path.join(args.output_dir, task_name)
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Fine-tuning BERT on {task_name}...")

    # Initialize CFG
    cfg = CFG()

    # Load dataset
    dataset = load_dataset("glue", task_name)
    train_split = dataset["train"]
    eval_split = (
        dataset["validation_matched"] if task_name == "mnli" else dataset["validation"]
    )

    # Handle train_size and eval_size
    train_size = (
        len(train_split)
        if cfg.train_size == float("inf")
        else min(cfg.train_size, len(train_split))
    )
    eval_size = (
        len(eval_split)
        if cfg.eval_size == float("inf")
        else min(cfg.eval_size, len(eval_split))
    )

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    num_labels = GLUE_TASK_CONFIG[task_name]["num_labels"]
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=num_labels,
        problem_type="regression"
        if task_name == "stsb"
        else "single_label_classification",
    )

    # Tokenize datasets
    train_dataset = (
        train_split.shuffle(seed=cfg.seed)
        .select(range(train_size))
        .map(lambda x: preprocess_examples(x, task_name, tokenizer), batched=True)
    )
    eval_dataset = (
        eval_split.shuffle(seed=cfg.seed)
        .select(range(eval_size))
        .map(lambda x: preprocess_examples(x, task_name, tokenizer), batched=True)
    )

    # Remove unnecessary columns
    keep = ["input_ids", "attention_mask", "token_type_ids", "labels"]
    train_dataset = train_dataset.remove_columns(
        [c for c in train_dataset.column_names if c not in keep]
    )
    eval_dataset = eval_dataset.remove_columns(
        [c for c in eval_dataset.column_names if c not in keep]
    )

    # Define training arguments
    total_steps = len(train_dataset) // cfg.batch_train * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_proportion)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_train,
        per_device_eval_batch_size=cfg.batch_eval,
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=cfg.log_interval,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=GLUE_TASK_CONFIG[task_name]["primary_metric"],
        seed=cfg.seed,
        report_to=[],
    )

    # Create Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda p: compute_metrics(p, task_name),
    )

    # Train and evaluate
    trainer.train()
    eval_result = trainer.evaluate()
    logger.info(f"Evaluation results for {task_name}: {eval_result}")

    # Save model
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
