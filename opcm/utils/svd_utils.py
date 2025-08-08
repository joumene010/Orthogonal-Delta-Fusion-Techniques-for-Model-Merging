from typing import Tuple
import torch
from torch import Tensor, nn


def _svd(w: Tensor, full_matrices=True) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Internal SVD function that returns u, s, v where v is already transposed.

    Args:
        w: Input tensor to decompose
        full_matrices: Whether to compute full or reduced SVD

    Returns:
        Tuple of (u, s, v) where v = vh.T
    """
    u, s, vh = torch.linalg.svd(w, full_matrices=full_matrices)
    v = vh.T
    return u, s, v


def svd(
    w: Tensor, full_matrices=True, accelerator=None
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    SVD with optional device acceleration and automatic device management.

    Args:
        w: Input tensor to decompose
        full_matrices: Whether to compute full or reduced SVD
        accelerator: Optional device to move tensor to for computation

    Returns:
        Tuple of (u, s, v) on original device
    """
    original_device = w.device
    w = w.to(accelerator) if accelerator else w
    u, s, vh = torch.linalg.svd(w, full_matrices=full_matrices)
    v = vh.T
    return u.to(original_device), s.to(original_device), v.to(original_device)


def is_leaf_module(module: nn.Module) -> bool:
    """
    Check if a module is a leaf module (has no children).

    Args:
        module: PyTorch module to check

    Returns:
        True if module has no children, False otherwise
    """
    return len(list(module.children())) == 0
