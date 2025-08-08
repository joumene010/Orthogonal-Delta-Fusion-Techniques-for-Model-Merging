"""
Classification-compatible fusion that only fuses encoder weights.
This avoids the tensor dimension mismatch between different classification heads.
"""

from typing import List
import copy
import torch.nn as nn
from .base import FusionMethod


class UniformSoup(FusionMethod):
    """
    UniformSoup fusion for classification tasks that only fuses encoder weights.
    Classification heads are kept separate to handle different output dimensions.
    """

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha

    def _get_encoder_keys(self, state_dict: dict) -> List[str]:
        """Get keys that belong to the encoder (not classification head)."""
        return [
            k
            for k in state_dict.keys()
            if k.startswith("bert.encoder.") or k.startswith("bert.pooler.")
        ]

    def fuse(self, models: List[nn.Module], **kwargs) -> nn.Module:
        """
        Fuse only the encoder weights of classification models.

        Args:
            models: List of trained classification models

        Returns:
            Model with fused encoder weights and original classification head
        """
        if len(models) < 2:
            raise ValueError(
                "ClassificationSoftSoup expects at least two models to fuse"
            )

        print(f" Fusing encoder weights from {len(models)} classification models")

        # Use the first model as the base
        fused = copy.deepcopy(models[0])
        state_dicts = [m.state_dict() for m in models]

        # Get encoder keys that are compatible across all models
        encoder_keys = self._get_encoder_keys(state_dicts[0])

        # Filter to only keys that exist in all models and have same shapes
        compatible_keys = []
        for key in encoder_keys:
            shapes_match = True
            for sd in state_dicts[1:]:
                if key not in sd or sd[key].shape != state_dicts[0][key].shape:
                    shapes_match = False
                    break
            if shapes_match:
                compatible_keys.append(key)

        if len(compatible_keys) == 0:
            raise ValueError("No compatible encoder parameters found for fusion!")

        print(f" Fusing {len(compatible_keys)} compatible encoder parameters")

        # Exclude classification head parameters
        excluded_keys = [k for k in state_dicts[0].keys() if k not in compatible_keys]
        if excluded_keys:
            print(
                f" Keeping original classification head parameters: {len(excluded_keys)} params"
            )

        # Build blend weights
        if "alphas" in kwargs:
            alphas = kwargs["alphas"]
        elif len(models) == 2:
            # Use self.alpha for two-model fusion
            alphas = [self.alpha, 1.0 - self.alpha]
        else:
            # Uniform average for >2 models
            alphas = [1.0 / len(models)] * len(models)
        assert len(alphas) == len(models), (
            "Length of alphas must match number of models"
        )

        # Fuse only encoder weights
        blended = {}
        for key in compatible_keys:
            blended[key] = sum(
                alpha * sd[key] for alpha, sd in zip(alphas, state_dicts)
            )

        # Load blended encoder weights while keeping original classification head
        fused.load_state_dict({**fused.state_dict(), **blended}, strict=False)

        print(" Uniform-compatible fusion completed successfully")
        return fused
