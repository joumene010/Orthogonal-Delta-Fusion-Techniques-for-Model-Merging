from typing import Dict, List, Optional
import torch
import torch.nn as nn
import numpy as np
from transformers import (
    AutoTokenizer,
    PreTrainedModel,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from src.utils.config import CFG, GLUE_TASK_CONFIG
import logging

logger = logging.getLogger(__name__)


def preprocess_examples(examples, task: str, tokenizer):
    """Preprocess examples for a given GLUE task.

    Args:
        examples: Dataset examples.
        task: GLUE task name.
        tokenizer: Tokenizer for the model.

    Returns:
        Preprocessed dataset.
    """
    config = GLUE_TASK_CONFIG[task]
    keys = config["input_keys"]

    if len(keys) == 1:
        result = tokenizer(examples[keys[0]], truncation=True, padding=True)
    else:
        result = tokenizer(
            examples[keys[0]], examples[keys[1]], truncation=True, padding=True
        )

    if "label" in examples:
        result["labels"] = examples["label"]
    return result


def compute_metrics(eval_pred, task: str) -> Dict[str, float]:
    """Compute evaluation metrics for a GLUE task.

    Args:
        eval_pred: Tuple of (logits, labels).
        task: GLUE task name.

    Returns:
        Dictionary of metrics.
    """
    logits, labels = eval_pred
    if task == "stsb":
        preds = logits.squeeze()
        pearson = pearsonr(preds, labels)[0]
        spearman = spearmanr(preds, labels)[0]
        return {
            "pearson": pearson,
            "spearmanr": spearman,
            "combined_score": (pearson + spearman) / 2,
            "accuracy": pearson,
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


def evaluate_model(
    model: nn.Module, dataset, tokenizer, task: str, cfg: CFG
) -> Dict[str, float]:
    """Evaluate a model on a dataset.

    Args:
        model: Model to evaluate.
        dataset: Evaluation dataset.
        tokenizer: Model tokenizer.
        task: GLUE task name.
        cfg: Configuration object.

    Returns:
        Dictionary of evaluation metrics.
    """
    if len(dataset) == 0:
        logger.warning(f"Empty dataset for task {task}")
        return {"accuracy": 0.0}

    model.to(cfg.device)
    args = TrainingArguments(
        output_dir="./tmp_eval",
        per_device_eval_batch_size=cfg.batch_eval,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=args,
        eval_dataset=dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda p: compute_metrics(p, task),
    )
    metrics = trainer.evaluate()
    model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {k.replace("eval_", ""): v for k, v in metrics.items()}


def evaluate_fused_model(
    fused_model: nn.Module,
    task_model: PreTrainedModel,
    dataset,
    tokenizer,
    task: str,
    cfg: CFG,
) -> Dict[str, float]:
    """Evaluate a fused model using the task-specific head.

    Args:
        fused_model: Fused model.
        task_model: Original task-specific model.
        dataset: Evaluation dataset.
        tokenizer: Model tokenizer.
        task: GLUE task name.
        cfg: Configuration object.

    Returns:
        Dictionary of evaluation metrics.
    """
    import copy

    tm = copy.deepcopy(task_model)
    # Simplified approach: assume BERT-like models for consistency
    # Use strict=True to catch loading errors early
    try:
        tm.bert.load_state_dict(fused_model.bert.state_dict(), strict=True)
    except Exception as e:
        logger.warning(f"Failed to load fused model state dict with strict=True: {e}")
        # Fallback to strict=False only if needed
        tm.bert.load_state_dict(fused_model.bert.state_dict(), strict=False)
    return evaluate_model(tm, dataset, tokenizer, task, cfg)


def extract_primary_metric(result: Dict[str, float], task: str) -> float:
    """Extract the primary metric for a task.

    Args:
        result: Dictionary of metrics.
        task: GLUE task name.

    Returns:
        Primary metric value.
    """
    if task == "stsb":
        return result.get("combined_score", result.get("pearson", 0.0))
    if task == "cola":
        return result.get("mcc", result.get("accuracy", 0.0))
    if task in ["mrpc", "qqp"]:
        return result.get("f1", result.get("accuracy", 0.0))
    return result.get("accuracy", 0.0)


def compute_cl_metrics(
    individual_scores: List[float],
    fused_scores: List[float],
    task_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute continual learning metrics.

    Args:
        individual_scores: List of individual model scores.
        fused_scores: List of fused model scores.
        task_names: Optional list of task names.

    Returns:
        Dictionary of continual learning metrics.
    """
    if task_names is None:
        task_names = [f"task_{i}" for i in range(len(individual_scores))]

    results = {}
    for i, task in enumerate(task_names):
        ind = individual_scores[i]
        fus = fused_scores[i]
        results[f"{task}_retention"] = (fus / ind * 100) if ind > 0 else 0
        results[f"{task}_change"] = fus - ind
        results[f"{task}_individual"] = ind
        results[f"{task}_fused"] = fus

    results["avg_individual"] = sum(individual_scores) / len(individual_scores)
    results["avg_fused"] = sum(fused_scores) / len(fused_scores)
    results["avg_retention"] = sum(
        (f / i * 100) if i > 0 else 0 for f, i in zip(fused_scores, individual_scores)
    ) / len(individual_scores)
    results["avg_change"] = results["avg_fused"] - results["avg_individual"]
    return results
