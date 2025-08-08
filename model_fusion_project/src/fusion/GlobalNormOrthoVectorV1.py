"""Normalized orthogonal delta fusion (multi-task support)."""

from typing import List
import torch.nn as nn
import torch.nn.functional as F
from .base import FusionMethod
from ..modeling.delta import (
    learning_vector_encoder_only,
    project_orthogonal,
    vector_to_model_encoder_only,
    normalize,
)


class GlobalNormOrthoVectorV1(FusionMethod):
    def fuse(
        self, models: List[nn.Module], base_model: nn.Module, **kwargs
    ) -> nn.Module:
        if len(models) < 2:
            raise ValueError("Normalized orthogonal fusion expects at least two models")

        deltas = [
            normalize(learning_vector_encoder_only(m, base_model)) for m in models
        ]

        fused = deltas[0]
        for i in range(1, len(deltas)):
            for j in range(i):
                deltas[i] = project_orthogonal(deltas[i], deltas[j])
            fused += deltas[i]

        # Optional: log similarity between first two tasks
        cos_sim = F.cosine_similarity(deltas[0], deltas[1], dim=0)
        print(
            f"[NormalizedOrthogonal] Cosine similarity between T0 and T1: {cos_sim.item():.4f}"
        )

        return vector_to_model_encoder_only(fused, base_model)
