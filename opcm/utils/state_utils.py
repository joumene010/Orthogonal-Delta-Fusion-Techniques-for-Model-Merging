import torch
from transformers import PreTrainedModel
from typing import Dict
from torch import Tensor


def state_dict_sub(
    state_dict1: Dict[str, Tensor], state_dict2: Dict[str, Tensor]
) -> Dict[str, Tensor]:
    """
    Subtract state_dict2 from state_dict1 element-wise.

    Args:
        state_dict1: First state dictionary
        state_dict2: Second state dictionary to subtract

    Returns:
        Dictionary with the difference (state_dict1 - state_dict2)
    """
    result = {}
    for key in state_dict1.keys():
        if key in state_dict2:
            result[key] = state_dict1[key] - state_dict2[key]
        else:
            result[key] = state_dict1[key]
    return result


def get_task_vector_norm(
    model: PreTrainedModel, pretrained_model: PreTrainedModel
) -> torch.Tensor:
    """
    Compute the L2 norm of the task vector (difference between fine-tuned and pretrained model).

    Args:
        model: Fine-tuned model
        pretrained_model: Original pretrained model

    Returns:
        L2 norm of the task vector
    """
    diff = []
    for (name, p1), (_, p0) in zip(
        model.named_parameters(), pretrained_model.named_parameters()
    ):
        diff.append((p1.data - p0.data).flatten())
    flat = torch.cat(diff)
    return torch.linalg.norm(flat)
