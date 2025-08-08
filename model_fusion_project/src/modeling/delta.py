from typing import Dict, List
import torch
import torch.nn as nn
from transformers import PreTrainedModel
import copy
import logging

logger = logging.getLogger(__name__)

__all__ = [
    "learning_vector",
    "project_orthogonal",
    "vector_to_model",
    "normalize",
    "learning_vector_encoder_only",
    "vector_to_model_encoder_only",
]


def _filter_parameters(
    state_dict: Dict,
    include_decoder: bool = False,
    lora_only: bool = False,
    exclude_keys: List[str] = ["classifier", "head", "pooler"],
) -> List[str]:
    """Filter parameter keys based on criteria.

    Args:
        state_dict: Model state dictionary.
        include_decoder: Include decoder parameters (for encoder-decoder models).
        lora_only: Only include LoRA parameters.
        exclude_keys: List of substrings to exclude (e.g., classifier, head).

    Returns:
        List of filtered parameter keys.
    """
    filtered_keys = []
    for key in state_dict.keys():
        lkey = key.lower()
        if lora_only and "lora" not in lkey:
            continue
        if any(exclude in lkey for exclude in exclude_keys) and not lora_only:
            continue
        if not include_decoder and "decoder" in lkey and not lora_only:
            continue
        filtered_keys.append(key)
    return filtered_keys


def learning_vector(
    finetuned: PreTrainedModel,
    base: PreTrainedModel,
    include_decoder: bool = False,
    lora_only: bool = False,
) -> torch.Tensor:
    """Flatten model parameters into a delta vector.

    Args:
        finetuned: Fine-tuned model.
        base: Base model for delta computation.
        include_decoder: Include decoder parameters for encoder-decoder models.
        lora_only: Only include LoRA parameters.

    Returns:
        Flattened delta vector.
    """
    vecs = []
    base_state = base.state_dict()
    filtered_keys = _filter_parameters(base_state, include_decoder, lora_only)

    for n, p in finetuned.named_parameters():
        if p.requires_grad and n in base_state and n in filtered_keys:
            if p.data.shape != base_state[n].shape:
                logger.warning(
                    f"Skipping {n} due to shape mismatch: {p.data.shape} vs {base_state[n].shape}"
                )
                continue
            base_param = base_state[n].to(p.device)
            vecs.append((p.data - base_param).flatten())

    if not vecs:
        logger.error("No compatible parameters found for delta computation")
        raise ValueError("No compatible parameters found for delta computation")

    return torch.cat(vecs)


def project_orthogonal(v2: torch.Tensor, v1: torch.Tensor) -> torch.Tensor:
    """Project v2 orthogonal to v1, handling any tensor shape.

    Args:
        v2: Tensor to project.
        v1: Base tensor to project against.

    Returns:
        Orthogonalized tensor.
    """
    if v2.shape != v1.shape:
        raise ValueError(f"Shape mismatch: v2 {v2.shape}, v1 {v1.shape}")

    original_shape = v2.shape
    v1_flat = v1.flatten()
    v2_flat = v2.flatten()
    proj = (
        torch.dot(v2_flat, v1_flat) / (torch.dot(v1_flat, v1_flat) + 1e-8)
    ) * v1_flat
    return (v2_flat - proj).view(original_shape)


def vector_to_model(
    delta_vec: torch.Tensor,
    base_model: PreTrainedModel,
    include_decoder: bool = False,
    lora_only: bool = False,
) -> PreTrainedModel:
    """Reconstruct model by applying delta vector.

    Args:
        delta_vec: Flattened delta vector.
        base_model: Base model to apply deltas to.
        include_decoder: Include decoder parameters for encoder-decoder models.
        lora_only: Only apply to LoRA parameters.

    Returns:
        Model with applied delta vector.
    """
    new_model = copy.deepcopy(base_model)
    filtered_keys = _filter_parameters(
        new_model.state_dict(), include_decoder, lora_only
    )
    ptr = 0

    for n, p in new_model.named_parameters():
        if p.requires_grad and n in filtered_keys:
            num = p.numel()
            if ptr + num > len(delta_vec):
                logger.error(
                    f"Vector size mismatch at {n}: expected {num}, remaining {len(delta_vec) - ptr}"
                )
                raise ValueError("Vector size mismatch")
            delta_slice = delta_vec[ptr : ptr + num].to(p.device)
            p.data += delta_slice.view_as(p.data)
            ptr += num

    if ptr != len(delta_vec):
        logger.warning(f"Used {ptr} of {len(delta_vec)} vector elements")

    return new_model


def normalize(vec: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize vector to unit norm.

    Args:
        vec: Input vector.
        eps: Small constant to avoid division by zero.

    Returns:
        Normalized vector.
    """
    return vec / (vec.norm() + eps)


def learning_vector_encoder_only(
    finetuned: PreTrainedModel, base: PreTrainedModel
) -> torch.Tensor:
    """Flatten encoder-only parameters into a delta vector.

    Args:
        finetuned: Fine-tuned model.
        base: Base model for delta computation.

    Returns:
        Flattened delta vector for encoder parameters.
    """
    return learning_vector(finetuned, base, include_decoder=False, lora_only=False)


def vector_to_model_encoder_only(
    delta_vec: torch.Tensor, base_model: PreTrainedModel
) -> PreTrainedModel:
    """Apply delta vector to encoder-only parameters.

    Args:
        delta_vec: Flattened delta vector.
        base_model: Base model to apply deltas to.

    Returns:
        Model with applied encoder delta vector.
    """
    return vector_to_model(
        delta_vec, base_model, include_decoder=False, lora_only=False
    )
