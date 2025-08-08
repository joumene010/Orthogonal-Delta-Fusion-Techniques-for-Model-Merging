from typing import Dict
from datasets import load_dataset
from transformers import AutoTokenizer
from src.utils.config import CFG
from src.modeling.evaluation import preprocess_examples
import logging

logger = logging.getLogger(__name__)


def load_glue_datasets(cfg: CFG, tokenizers: Dict[str, AutoTokenizer]) -> Dict:
    """Load and preprocess GLUE validation datasets.

    Args:
        cfg: Configuration object.
        tokenizers: Dictionary of task-specific tokenizers.

    Returns:s
        Dictionary of preprocessed validation datasets.
    """
    datasets = {}
    for task in cfg.tasks:
        dataset = load_dataset("glue", task)
        val_split = (
            dataset["validation_matched"] if task == "mnli" else dataset["validation"]
        )
        max_size = (
            min(cfg.eval_size, len(val_split)) if task != "mnli" else len(val_split)
        )
        logger.info(f"[DEBUG] {task}: full={len(val_split)}, using={max_size}")

        datasets[task] = (
            val_split.shuffle(seed=cfg.seed)
            .select(range(max_size))
            .map(lambda x: preprocess_examples(x, task, tokenizers[task]), batched=True)
        )
    return datasets
