import torch
from torch import Tensor
from typing import Dict


def state_dict_to_vector(state_dict: Dict[str, Tensor]) -> Tensor:
    """
    Convert a state dictionary to a flattened vector.

    Args:
        state_dict: Dictionary containing model parameters

    Returns:
        Flattened tensor containing all parameter values
    """
    return torch.cat([param.view(-1) for param in state_dict.values()])
