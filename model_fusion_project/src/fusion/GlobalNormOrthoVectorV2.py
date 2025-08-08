from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import FusionMethod
from ..modeling.delta import (
    learning_vector_encoder_only,
    project_orthogonal,
    vector_to_model_encoder_only,
)


class GlobalNormOrthoVectorV2(FusionMethod):
    def fuse(
        self, models: List[nn.Module], base_model: nn.Module, **kwargs
    ) -> nn.Module:
        if len(models) < 2:
            raise ValueError("GlobalNormOrthoVectorV2 requires at least two models.")

        # Step 1: Compute delta vectors
        deltas = [learning_vector_encoder_only(m, base_model) for m in models]

        # Step 2: Normalize each delta (using global norm)
        norms = [torch.norm(delta) for delta in deltas]
        global_norm = torch.mean(torch.stack(norms)) + 1e-6
        normalized_deltas = [delta / global_norm for delta in deltas]

        # Step 3: Orthogonalize deltas
        orthogonal_deltas = [normalized_deltas[0]]
        for i in range(1, len(normalized_deltas)):
            delta_i = normalized_deltas[i]
            for j in range(i):
                delta_i = project_orthogonal(delta_i, orthogonal_deltas[j])
            orthogonal_deltas.append(delta_i)

        # Step 4: Sum and normalize final vector
        fused = sum(orthogonal_deltas)
        fused = fused / torch.norm(fused)  

        # Step 5: Average (optional but recommended)
        fused = fused / len(models) 

        # Step 6: Map back to model
        return vector_to_model_encoder_only(fused, base_model)
