from typing import List, Dict
import copy
import torch
import torch.nn as nn
from .base import FusionMethod
from ..modeling.delta import project_orthogonal


class OrthogonalDeltasPerLayerNormV2(FusionMethod):
    def fuse(
        self, models: List[nn.Module], base_model: nn.Module, **kwargs
    ) -> nn.Module:
        if len(models) < 2:
            raise ValueError("Orthogonal fusion expects at least two models")

        # Step 1: Extract per-layer encoder deltas from each model
        encoder_deltas: List[Dict[str, torch.Tensor]] = []
        for m in models:
            encoder_deltas.append(self._extract_encoder_delta(m, base_model))

        # Step 2: Compute the global norm
        all_tensors = [d for model_delta in encoder_deltas for d in model_delta.values()]
        norms = [torch.norm(d) for d in all_tensors]
        global_norm = torch.mean(torch.stack(norms)) + 1e-6

        # Step 3: Normalize all deltas by global norm
        for model_delta in encoder_deltas:
            for name in model_delta:
                model_delta[name] = model_delta[name] / global_norm

        # Step 4: Orthogonalize and accumulate
        fused_delta = {n: encoder_deltas[0][n].clone() for n in encoder_deltas[0]}

        for i in range(1, len(encoder_deltas)):
            current = encoder_deltas[i]
            for name, delta in current.items():
                ortho_delta = project_orthogonal(delta, fused_delta[name])
                fused_delta[name] += ortho_delta

        # Step 5: Apply the fused delta to a copy of the base model
        fused_model = copy.deepcopy(base_model)
        param_map = dict(fused_model.named_parameters())
        for name, delta in fused_delta.items():
            if name in param_map:
                param_map[name].data += delta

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
            if any(skip in lname for skip in ("classifier", "head", "pooler")):
                continue
            if name in base_state and param.shape == base_state[name].shape:
                deltas[name] = param.data - base_state[name]

        if not deltas:
            raise ValueError("No compatible encoder parameters found")

        return deltas
