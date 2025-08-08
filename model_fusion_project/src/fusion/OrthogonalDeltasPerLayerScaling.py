from typing import List, Dict
import copy
import torch
import torch.nn as nn
from .base import FusionMethod
from ..modeling.delta import project_orthogonal
import math


class OrthogonalDeltasPerLayerScaling(FusionMethod):
    def fuse(
        self, models: List[nn.Module], base_model: nn.Module, **kwargs
    ) -> nn.Module:
        if len(models) < 2:
            raise ValueError("Orthogonal fusion expects at least two models")

        # 1) Extract encoder-only deltas
        encoder_deltas: List[Dict[str, torch.Tensor]] = []
        for m in models:
            encoder_deltas.append(self._extract_encoder_delta(m, base_model))

        # 2) Initialize fused_delta to zeros (same shape as first delta)
        fused_delta = {n: torch.zeros_like(d) for n, d in encoder_deltas[0].items()}

        for i in range(len(encoder_deltas)):
            current = encoder_deltas[i]
            t = i + 1  # 1-indexed
            sqrt_t = math.sqrt(t)

            for name, delta in current.items():
                # Orthogonalize to previous sum
                ortho_delta = project_orthogonal(delta, fused_delta[name])
                # Divide by sqrt(t) (OPCM style)
                scaled_delta = ortho_delta / sqrt_t
                # Accumulate
                fused_delta[name] += scaled_delta

        # 3) Apply the fused delta to a fresh copy of the base model
        fused_model = copy.deepcopy(base_model)
        param_map = dict(fused_model.named_parameters())
        for name, delta in fused_delta.items():
            if name in param_map:
                param_map[name].data += delta

        return fused_model

    def _extract_encoder_delta(
        self, finetuned_model: nn.Module, base_model: nn.Module
    ) -> Dict[str, torch.Tensor]:
        base_state = base_model.state_dict()
        deltas: Dict[str, torch.Tensor] = {}
        for name, param in finetuned_model.named_parameters():
            lname = name.lower()
            if any(skip in lname for skip in ("classifier", "head", "pooler")):
                continue
            if name in base_state and param.shape == base_state[name].shape:
                deltas[name] = param.data - base_state[name]
        if not deltas:
            raise ValueError("No compatible encoder parameters found")
        return deltas
