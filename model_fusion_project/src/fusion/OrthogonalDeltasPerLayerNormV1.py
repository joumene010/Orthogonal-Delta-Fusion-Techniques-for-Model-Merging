from typing import List, Dict
import copy
import torch
import torch.nn as nn
from .base import FusionMethod
from ..modeling.delta import project_orthogonal


class OrthogonalDeltasPerLayerNormV1(FusionMethod):
    """
    Performs layer-wise orthogonal delta fusion after normalizing each task's
    encoder delta to unit norm. Ensures equal initial magnitude per task
    before applying Gram–Schmidt orthogonalization per parameter block.

    FIXED VERSION: Addresses magnitude explosion by:
    1. Preserving original adaptation scales
    2. Using weighted combination to prevent magnitude explosion
    3. Restoring natural magnitude after orthogonalization
    """

    def __init__(self, eps: float = 1e-6):
        """
        Args:
            eps (float): small constant to avoid division by zero when normalizing.
        """
        self.eps = eps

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

        # 2) Compute original magnitudes for later scaling to preserve natural adaptation scales
        original_magnitudes = {}
        for name in encoder_deltas[0].keys():
            # Compute average magnitude across tasks for this parameter
            mags = [encoder_deltas[i][name].norm() for i in range(len(encoder_deltas))]
            original_magnitudes[name] = torch.mean(torch.stack(mags))

        # 3) Normalize each delta tensor to unit norm per layer
        for idx, delta in enumerate(encoder_deltas):
            for name, tensor in delta.items():
                norm = tensor.norm()
                if norm > self.eps:
                    tensor.div_(norm)
                # If norm is too small, keep original (likely zeros)

        # 4) Orthogonalize and sum per-layer with magnitude control
        # Start fused_delta with the first model's normalized deltas
        fused_delta = {name: d.clone() for name, d in encoder_deltas[0].items()}

        # Iterate remaining models, orthogonalizing each layer's delta
        for i in range(1, len(encoder_deltas)):
            current = encoder_deltas[i]
            for name, delta_tensor in current.items():
                base_tensor = fused_delta.get(name)
                if base_tensor is None:
                    continue
                ortho = project_orthogonal(delta_tensor, base_tensor)
                # Use weighted combination to prevent magnitude explosion
                fused_delta[name] = base_tensor + ortho * (1.0 / len(encoder_deltas))

        # 5) Restore original magnitude scale to preserve natural adaptation scales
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
