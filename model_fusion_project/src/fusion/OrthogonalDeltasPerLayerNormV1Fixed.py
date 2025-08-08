from typing import List, Dict
import copy
import torch
import torch.nn as nn
from .base import FusionMethod
from ..modeling.delta import project_orthogonal


class OrthogonalDeltasPerLayerNormV1Fixed(FusionMethod):
    """
    Fixed version of OrthogonalDeltasPerLayerNormV1 that addresses the normalization issues.

    Key improvements:
    1. Preserve relative magnitudes between tasks
    2. Use weighted averaging instead of unit norm forcing
    3. Scale final result to reasonable magnitude
    """

    def __init__(self, eps: float = 1e-6, preserve_magnitude: bool = True):
        """
        Args:
            eps (float): small constant to avoid division by zero.
            preserve_magnitude (bool): whether to preserve original magnitude scale.
        """
        self.eps = eps
        self.preserve_magnitude = preserve_magnitude

    def fuse(
        self, models: List[nn.Module], base_model: nn.Module, **kwargs
    ) -> nn.Module:
        # Require at least two models to fuse
        if len(models) < 2:
            raise ValueError(
                "Normalized orthogonal fusion requires at least two models"
            )

        # 1) Extract encoder-only deltas for each model
        encoder_deltas: List[Dict[str, torch.Tensor]] = []
        base_state = base_model.state_dict()
        for m in models:
            delta: Dict[str, torch.Tensor] = {}
            for name, param in m.named_parameters():
                lname = name.lower()
                if any(skip in lname for skip in ("classifier", "head", "pooler")):
                    continue
                if name in base_state and param.data.shape == base_state[name].shape:
                    delta[name] = param.data - base_state[name]
            if not delta:
                raise ValueError(
                    "No compatible encoder parameters for model delta extraction"
                )
            encoder_deltas.append(delta)

        # 2) Compute original magnitudes for later scaling
        original_magnitudes = {}
        if self.preserve_magnitude:
            for name in encoder_deltas[0].keys():
                # Compute average magnitude across tasks for this parameter
                mags = [
                    encoder_deltas[i][name].norm() for i in range(len(encoder_deltas))
                ]
                original_magnitudes[name] = torch.mean(torch.stack(mags))

        # 3) Normalize each delta tensor to unit norm per layer (but carefully)
        normalized_deltas = []
        for idx, delta in enumerate(encoder_deltas):
            normalized_delta = {}
            for name, tensor in delta.items():
                norm = tensor.norm()
                if norm > self.eps:
                    normalized_delta[name] = tensor / norm
                else:
                    # If norm is too small, keep original (likely zeros)
                    normalized_delta[name] = tensor
            normalized_deltas.append(normalized_delta)

        # 4) Orthogonalize and sum per-layer
        # Start fused_delta with the first model's normalized deltas
        fused_delta = {name: d.clone() for name, d in normalized_deltas[0].items()}

        # Iterate remaining models, orthogonalizing each layer's delta
        for i in range(1, len(normalized_deltas)):
            current = normalized_deltas[i]
            for name, delta_tensor in current.items():
                base_tensor = fused_delta.get(name)
                if base_tensor is None:
                    continue
                ortho = project_orthogonal(delta_tensor, base_tensor)
                # Instead of direct addition, use weighted combination
                fused_delta[name] = fused_delta[name] + ortho * (1.0 / len(models))

        # 5) Restore original magnitude scale
        if self.preserve_magnitude:
            for name, tensor in fused_delta.items():
                current_norm = tensor.norm()
                if current_norm > self.eps and name in original_magnitudes:
                    target_norm = original_magnitudes[name]
                    fused_delta[name] = tensor * (target_norm / current_norm)

        # 6) Apply fused deltas back onto a fresh copy of the base model
        fused_model = copy.deepcopy(base_model)
        param_map = dict(fused_model.named_parameters())
        for name, delta_tensor in fused_delta.items():
            param = param_map.get(name, None)
            if param is not None:
                param.data += delta_tensor

        return fused_model
