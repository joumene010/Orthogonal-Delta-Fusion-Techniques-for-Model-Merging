from typing import List
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import FusionMethod
from ..modeling.delta import (
    learning_vector_encoder_only,
    project_orthogonal,
    vector_to_model_encoder_only,
)


class GlobalOrthoVectorScaling(FusionMethod):
    """
    Orthogonal delta fusion with √t scaling as in OPCM.
    Each delta is projected to be orthogonal to previous ones and scaled before accumulation.
    """

    def fuse(
        self, models: List[nn.Module], base_model: nn.Module, **kwargs
    ) -> nn.Module:
        if len(models) < 2:
            raise ValueError("Normalized orthogonal fusion expects at least two models")

        deltas = [learning_vector_encoder_only(m, base_model) for m in models]

        # Step 1: initialize the fused vector with the first delta (unscaled)
        fused = deltas[0].clone()

        for i in range(1, len(deltas)):
            delta_i = deltas[i]
            # Project delta_i to be orthogonal to all previous deltas
            for j in range(i):
                delta_i = project_orthogonal(delta_i, deltas[j])

            # OPCM-style scaling: divide by sqrt(t)
            sqrt_t = math.sqrt(i + 1)
            delta_i = delta_i / sqrt_t

            # Accumulate
            fused += delta_i

        # Optional: log cosine similarity between first two unprojected deltas
        cos_sim = F.cosine_similarity(deltas[0], deltas[1], dim=0)
        print(
            f"[GlobalOrthoVectorWithScaling] Cosine similarity between T0 and T1: {cos_sim.item():.4f}"
        )

        return vector_to_model_encoder_only(fused, base_model)
