from dataclasses import dataclass, field
from typing import List, Dict
import torch
import json
import os


@dataclass
class CFG:
    """Configuration for fusion experiments."""

    model_name: str = "bert-base-uncased"
    tasks: List[str] = field(
        default_factory=lambda: [
            "rte",
            "mnli",
            "mrpc",
            "qqp",
            "sst2",
            "qnli",
            "cola",
        ]
    )
    train_size: int = 5000
    eval_size: int = 1000
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    epochs: int = 10
    lr: float = 1e-5
    batch_train: int = 16
    batch_eval: int = 16
    save_checkpoints: bool = True
    checkpoint_dir: str = "checkpoints"
    wandb_project: str = "direction_aware_fusion"
    wandb_entity: str = "joumenbensaid-isi"
    wandb_run_name: str = "default_run"
    wandb: bool = True
    log_interval: int = 100
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456])
    num_seeds: int = 3
    seed: int = 42
    confidence_interval: float = 0.95
    enable_averaging: bool = False
    save_individual_runs: bool = True
    aggregation_method: str = "mean"
    fusion_alpha: float = 0.5
    output_dir: str = "checkpoints"
    merge_lr: float = 1e-3
    merge_steps: int = 1000


GLUE_TASK_CONFIG = {
    "cola": {"num_labels": 2, "input_keys": ["sentence"]},
    "sst2": {"num_labels": 2, "input_keys": ["sentence"]},
    "mrpc": {"num_labels": 2, "input_keys": ["sentence1", "sentence2"]},
    "qqp": {"num_labels": 2, "input_keys": ["question1", "question2"]},
    "stsb": {"num_labels": 1, "input_keys": ["sentence1", "sentence2"]},
    "mnli": {"num_labels": 3, "input_keys": ["premise", "hypothesis"]},
    "qnli": {"num_labels": 2, "input_keys": ["question", "sentence"]},
    "rte": {"num_labels": 2, "input_keys": ["sentence1", "sentence2"]},
    "wnli": {"num_labels": 2, "input_keys": ["sentence1", "sentence2"]},
}


def load_model_config(config_path: str = "model_config.json") -> Dict:
    """Load model configuration from a JSON file or return default.

    Args:
        config_path: Path to the model configuration JSON file.

    Returns:
        Dictionary containing model configurations for each task.
    """
    default_config = {
        "cola": {
            "repo_id": "yoshitomo-matsubara/bert-base-uncased-cola",
            "num_labels": 2,
            "model_type": "sequence_classification",
        },
        "sst2": {
            "repo_id": "yoshitomo-matsubara/bert-base-uncased-sst2",
            "num_labels": 2,
            "model_type": "sequence_classification",
        },
        "mrpc": {
            "repo_id": "yoshitomo-matsubara/bert-base-uncased-mrpc",
            "num_labels": 2,
            "model_type": "sequence_classification",
        },
        "qqp": {
            "repo_id": "yoshitomo-matsubara/bert-base-uncased-qqp",
            "num_labels": 2,
            "model_type": "sequence_classification",
        },
        "mnli": {
            "repo_id": "yoshitomo-matsubara/bert-base-uncased-mnli",
            "num_labels": 3,
            "model_type": "sequence_classification",
        },
        "qnli": {
            "repo_id": "yoshitomo-matsubara/bert-base-uncased-qnli",
            "num_labels": 2,
            "model_type": "sequence_classification",
        },
        "rte": {
            "repo_id": "yoshitomo-matsubara/bert-base-uncased-rte",
            "num_labels": 2,
            "model_type": "sequence_classification",
        },
        "wnli": {
            "repo_id": "textattack/bert-base-uncased-WNLI",
            "num_labels": 2,
            "model_type": "sequence_classification",
        },
    }
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return json.load(f)
    return default_config
