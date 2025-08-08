import torch
import os
from transformers import AutoModelForSequenceClassification, AutoModel
from utils.svd_utils import svd
from utils.state_utils import get_task_vector_norm


class OPCMForBERT:
    """
    Orthogonal Projection Continual Merging (OPCM) for BERT models.

    This class implements the OPCM algorithm for merging multiple fine-tuned BERT models
    while preserving their individual capabilities through orthogonal projection.

    Args:
        alpha (float): Threshold for singular value cutoff in orthogonal projection.
                      Higher values preserve more of the existing knowledge.
        save_dir (str): Directory to save the merged model.
    """

    def __init__(self, alpha=0.9, save_dir="checkpoints/opcm_merged"):
        self.alpha = alpha
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def run(self, model_paths, pretrained_path):
        """
        Execute the OPCM fusion process.

        Args:
            model_paths (list): List of paths to fine-tuned models to merge.
            pretrained_path (str): Path to the original pretrained model.

        Returns:
            str: Path to the saved merged model.
        """
        if not model_paths:
            raise ValueError("model_paths cannot be empty")

        pretrained_model = AutoModelForSequenceClassification.from_pretrained(
            pretrained_path
        )
        merged_model = AutoModelForSequenceClassification.from_pretrained(
            model_paths[0]
        )

        avg_norms = [get_task_vector_norm(merged_model, pretrained_model)]
        print(f"✔ Loaded base model: {model_paths[0]}")

        for idx, path in enumerate(model_paths[1:], start=1):
            task_model = AutoModelForSequenceClassification.from_pretrained(path)
            print(f"🔄 Merging with model: {path}")

            for (name, param), (_, base_param), (_, task_param) in zip(
                merged_model.named_parameters(),
                pretrained_model.named_parameters(),
                task_model.named_parameters(),
            ):
                if any(x in name for x in ["classifier", "score", "head", "pooler"]):
                    continue  # Skip classifier/pooler layers

                delta_prev = param.data - base_param.data
                delta_task = task_param.data - base_param.data

                if param.ndim == 2 and delta_prev.numel() > 0:
                    u, s, v = svd(delta_prev)
                    # Find cutoff based on cumulative singular values
                    if s.sum() > 1e-8:  # Avoid division by zero
                        cutoff = (
                            (s.cumsum(dim=0) / s.sum() > self.alpha)
                            .float()
                            .argmax()
                            .item()
                        )
                        # Project task delta into the space spanned by u and v
                        proj_task = u.T @ delta_task @ v
                        # Zero out the components that overlap with previous tasks
                        if (
                            cutoff > 0
                        ):  # Only apply projection if there's something to project out
                            proj_task[:cutoff, :] = 0
                        clean_delta_task = u @ proj_task @ v.T
                    else:
                        clean_delta_task = delta_task
                else:
                    clean_delta_task = delta_task

                # Combine task vectors: add only the orthogonally projected new task
                # The current merged model already contains accumulated previous tasks
                new_param = param.data + clean_delta_task
                param.data.copy_(new_param)

            norm = get_task_vector_norm(merged_model, pretrained_model)
            avg_norm = sum(avg_norms + [norm]) / (idx + 1)

            # Avoid division by zero
            if norm > 1e-8:
                rescale = avg_norm / norm
                for name, param in merged_model.named_parameters():
                    base = pretrained_model.state_dict()[name]
                    param.data = base + (param.data - base) * rescale

            avg_norms.append(norm)

        save_path = os.path.join(self.save_dir, "final_merged_model")
        merged_model.save_pretrained(save_path)
        return save_path


def load_opcm_model(model_path: str) -> AutoModel:
    """
    Load the OPCM-fused encoder from the saved model directory.

    Args:
        model_path (str): Path to the directory containing the OPCM-fused model.

    Returns:
        AutoModel: The encoder (BERT) model.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"OPCM model path not found: {model_path}")

    # Load the model as a regular BERT encoder (without classification head)
    model = AutoModel.from_pretrained(model_path)

    # Optional: move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return model
