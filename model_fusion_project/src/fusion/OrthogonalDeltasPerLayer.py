"""Orthogonal delta fusion (multi-task support)."""

from typing import List, Dict
import copy
import torch
import torch.nn as nn
from .base import FusionMethod
from ..modeling.delta import project_orthogonal


class OrthogonalDeltasPerLayer(FusionMethod):
    def fuse(
        self, models: List[nn.Module], base_model: nn.Module, **kwargs
    ) -> nn.Module:
        if len(models) < 2:
            raise ValueError("Orthogonal fusion expects at least two models")

        # 1) Extract encoder-only deltas from each finetuned model
        encoder_deltas: List[Dict[str, torch.Tensor]] = []
        for m in models:
            encoder_deltas.append(self._extract_encoder_delta(m, base_model))

        # 2) Orthogonalize & sum them
        # Start fused_delta as a copy of the first task’s encoder delta
        fused_delta = {n: d.clone() for n, d in encoder_deltas[0].items()}

        for i in range(1, len(encoder_deltas)):
            current = encoder_deltas[i]
            for name, delta in current.items():
                # make delta orthogonal to what’s in fused_delta[name]
                ortho_delta = project_orthogonal(delta, fused_delta[name])
                # accumulate
                fused_delta[name] = fused_delta[name] + ortho_delta

        # 3) Apply the fused encoder delta back onto a fresh base model
        fused_model = copy.deepcopy(base_model)
        param_map = dict(fused_model.named_parameters())
        for name, delta in fused_delta.items():
            param = param_map.get(name, None)
            if param is not None:
                param.data += delta

        return fused_model

    def _extract_encoder_delta(
        self, finetuned_model: nn.Module, base_model: nn.Module
    ) -> Dict[str, torch.Tensor]:
        """
        Returns a dict mapping each encoder parameter name to its (finetuned - base) delta.
        Skips any layers whose names include 'classifier', 'head', or 'pooler'.
        """
        base_state = base_model.state_dict()
        deltas: Dict[str, torch.Tensor] = {}

        for name, param in finetuned_model.named_parameters():
            lname = name.lower()
            # skip any task-specific heads
            if any(skip in lname for skip in ("classifier", "head", "pooler")):
                continue

            if name in base_state and param.data.shape == base_state[name].shape:
                deltas[name] = param.data - base_state[name]

        if not deltas:
            raise ValueError(
                "No compatible encoder parameters found for delta extraction"
            )

        return deltas
