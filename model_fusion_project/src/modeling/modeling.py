from typing import Dict, Tuple
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)
from src.utils.config import CFG, load_model_config
import logging

logger = logging.getLogger(__name__)


def load_models(cfg: CFG, model_config: Dict) -> Tuple[Dict, Dict, Dict]:
    """Load fine-tuned models, tokenizers, and validation datasets.

    Args:
        cfg: Configuration object.
        model_config: Model configuration dictionary.

    Returns:
        Tuple of (models, tokenizers, validation datasets).
    """
    from datasets import load_dataset
    from src.modeling.evaluation import preprocess_examples

    trained_models = {}
    tokenizers = {}
    val_datasets = {}

    for task in cfg.tasks:
        repo_id = model_config.get(task, {}).get("repo_id")
        model_type = model_config.get(task, {}).get(
            "model_type", "sequence_classification"
        )
        num_labels = model_config.get(task, {}).get("num_labels", 2)

        if not repo_id:
            raise ValueError(f"No Hugging Face repo mapping for task {task}")

        logger.info(f"Loading {task} model from Hugging Face: {repo_id}")
        if model_type == "seq2seq":
            model = AutoModelForSeq2SeqLM.from_pretrained(repo_id)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                repo_id, num_labels=num_labels
            )
        tokenizer = AutoTokenizer.from_pretrained(repo_id)

        trained_models[task] = model
        tokenizers[task] = tokenizer

        dataset = load_dataset("glue", task)
        val_split = (
            dataset["validation_matched"] if task == "mnli" else dataset["validation"]
        )
        max_size = (
            min(cfg.eval_size, len(val_split)) if task != "mnli" else len(val_split)
        )
        logger.info(f"[DEBUG] {task}: full={len(val_split)}, using={max_size}")

        val_datasets[task] = (
            val_split.shuffle(seed=cfg.seed)
            .select(range(max_size))
            .map(lambda x: preprocess_examples(x, task, tokenizer), batched=True)
        )

    return trained_models, tokenizers, val_datasets
