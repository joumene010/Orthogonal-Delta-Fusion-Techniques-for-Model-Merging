# experiment.py


"""
Global fusion experiment pipeline for model fusion on GLUE tasks.
Orchestrates model loading, fusion, evaluation, and logging.
"""

import argparse
import json
import os
from typing import Callable, Dict
import logging
import inspect
from transformers import AutoModelForSequenceClassification, AutoModelForSeq2SeqLM

from src.modeling.modeling import load_models
from src.data.data_loader import load_glue_datasets
from src.modeling.evaluation import (
    evaluate_fused_model,
    evaluate_model,
    extract_primary_metric,
    compute_cl_metrics,
)
from src.utils.config import CFG, load_model_config
from src.utils.wandb_utils import init_wandb
from src.fusion.registry import FUSION_REGISTRY

logger = logging.getLogger(__name__)


class FusionExperiment:
    """Manages the fusion experiment pipeline."""

    def __init__(self, fusion_method: Callable, config: CFG):
        """
        Initialize the experiment.

        Args:
            fusion_method: Fusion method class from FUSION_REGISTRY.
            config: Configuration object.
        """
        self.fusion_method = fusion_method
        self.cfg = config

    def run(self, use_wandb: bool = False, output_dir: str = "fusion_results") -> Dict:
        """Run the fusion experiment and save results.

        Args:
            use_wandb: Enable Weights & Biases logging.
            output_dir: Directory to save results.

        Returns:
            Dictionary containing experiment results.
        """
        logger.info(f"Starting experiment with {self.fusion_method.__name__}")
        if use_wandb:
            init_wandb(self.cfg, f"{self.fusion_method.__name__}_fusion")

        os.makedirs(output_dir, exist_ok=True)

        # Load models, tokenizers, and datasets
        model_config = load_model_config()
        models, tokenizers, _ = load_models(self.cfg, model_config)
        datasets = load_glue_datasets(self.cfg, tokenizers)

        # Create base model for fusion
        first_task = self.cfg.tasks[0]
        model_type = model_config[first_task].get(
            "model_type", "sequence_classification"
        )
        num_labels = model_config[first_task]["num_labels"]
        base_model = (
            AutoModelForSequenceClassification.from_pretrained(
                self.cfg.model_name, num_labels=num_labels
            )
            if model_type == "sequence_classification"
            else AutoModelForSeq2SeqLM.from_pretrained(self.cfg.model_name)
        )

        # Perform fusion with improved error handling and signature inspection
        logger.info(f"Running {self.fusion_method.__name__} fusion")
        try:
            # Use signature inspection like in the old working code
            signature = inspect.signature(self.fusion_method().fuse)
            if "base_model" in signature.parameters:
                fused_model = self.fusion_method().fuse(
                    list(models.values()), base_model
                )
            else:
                fused_model = self.fusion_method().fuse(list(models.values()))
            fusion_success = True
        except Exception as e:
            logger.error(f"Fusion failed: {e}")
            # Fallback to first task model like in old code
            first_task = self.cfg.tasks[0]
            fused_model = models[first_task]
            fusion_success = False

        # Evaluate fused model
        fused_scores = []
        per_task_results = {}
        for task in self.cfg.tasks:
            metrics = evaluate_fused_model(
                fused_model,
                models[task],
                datasets[task],
                tokenizers[task],
                task,
                self.cfg,
            )
            score = extract_primary_metric(metrics, task)
            fused_scores.append(score)
            per_task_results[task] = metrics
            logger.info(f"{task} fused score: {score:.4f}")

        # Evaluate individual models
        individual_scores = []
        for task in self.cfg.tasks:
            metrics = evaluate_model(
                models[task], datasets[task], tokenizers[task], task, self.cfg
            )
            logger.info(f"{task:4s} → {metrics}")
            individual_scores.append(extract_primary_metric(metrics, task))

        # Compute CL metrics and save results
        cl_metrics = compute_cl_metrics(individual_scores, fused_scores, self.cfg.tasks)
        result_data = {
            "fusion_method": self.fusion_method.__name__,
            "success": fusion_success,
            "metrics": cl_metrics,
            "per_task_results": per_task_results,
        }

        out_dir = os.path.join(output_dir, self.fusion_method.__name__)
        os.makedirs(out_dir, exist_ok=True)
        output_file = os.path.join(
            out_dir, f"{self.fusion_method.__name__}_results.json"
        )
        with open(output_file, "w") as f:
            json.dump(result_data, f, indent=2)

        logger.info(f"Results saved to {output_file}")
        return result_data


def main():
    """Entry point for running fusion experiments."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    parser = argparse.ArgumentParser(description="Run a fusion experiment.")
    parser.add_argument(
        "--fusion",
        required=True,
        help=f"Name of the fusion class (e.g., UniformSoup, LoRA). Available: {list(FUSION_REGISTRY.keys())}",
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Enable Weights & Biases logging."
    )
    parser.add_argument(
        "--output-dir", default="fusion_results", help="Directory to save results."
    )
    args = parser.parse_args()

    fusion_class = FUSION_REGISTRY.get(args.fusion)
    if fusion_class is None:
        raise ValueError(
            f"Unknown fusion method: {args.fusion}. Available: {list(FUSION_REGISTRY.keys())}"
        )

    config = CFG()
    experiment = FusionExperiment(fusion_class, config)
    experiment.run(use_wandb=args.wandb, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
