import os
import torch
import argparse
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BertModel,
    DataCollatorWithPadding,
)
from datasets import load_dataset
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

# List of GLUE tasks and associated model checkpoints
task_model_map = {
    "cola": "yoshitomo-matsubara/bert-base-uncased-cola",
    "sst2": "yoshitomo-matsubara/bert-base-uncased-sst2",
    "mrpc": "yoshitomo-matsubara/bert-base-uncased-mrpc",
    "qqp": "yoshitomo-matsubara/bert-base-uncased-qqp",
    "mnli": "yoshitomo-matsubara/bert-base-uncased-mnli",
    "qnli": "yoshitomo-matsubara/bert-base-uncased-qnli",
    "rte": "yoshitomo-matsubara/bert-base-uncased-rte",
    "stsb": "yoshitomo-matsubara/bert-base-uncased-stsb",
    "wnli": "textattack/bert-base-uncased-WNLI",
}


GLUE_TASK_CONFIG = {
    "cola": {"num_labels": 2, "input_keys": ["sentence"]},
    "sst2": {"num_labels": 2, "input_keys": ["sentence"]},
    "mrpc": {"num_labels": 2, "input_keys": ["sentence1", "sentence2"]},
    "qqp": {"num_labels": 2, "input_keys": ["question1", "question2"]},
    "stsb": {"num_labels": 1, "input_keys": ["sentence1", "sentence2"]},
    "mnli": {"num_labels": 3, "input_keys": ["premise", "hypothesis"]},
    "qnli": {"num_labels": 2, "input_keys": ["question", "sentence"]},
    "rte": {"num_labels": 2, "input_keys": ["sentence1", "sentence2"]},
    "wnli": {"num_labels": 2, "input_keys": ["sentence1", "sentence2"]},
}


# Path to the merged encoder
MERGED_ENCODER_PATH = "checkpoints/opcm_merged/final_merged_model"


def preprocess_examples(examples, task: str, tokenizer):
    config = GLUE_TASK_CONFIG[task]
    keys = config["input_keys"]

    if len(keys) == 1:
        result = tokenizer(examples[keys[0]], truncation=True, padding=False)
    else:
        result = tokenizer(
            examples[keys[0]],
            examples[keys[1]],
            truncation=True,
            padding=False,
        )

    if "label" in examples:
        result["labels"] = examples["label"]
    return result


def evaluate_task(task_name, model_ckpt, merged_encoder_path=None):
    if merged_encoder_path is None:
        merged_encoder_path = MERGED_ENCODER_PATH

    print(f"\n🔍 Evaluating on task: {task_name}")

    # Load tokenizer and dataset
    tokenizer = AutoTokenizer.from_pretrained(model_ckpt)
    if task_name == "mnli":
        dataset = load_dataset("glue", task_name, split="validation_matched")
    else:
        dataset = load_dataset("glue", task_name, split="validation")
    is_regression = task_name == "stsb"

    # Tokenize dataset using shared preprocessing function
    encoded_dataset = dataset.map(
        lambda x: preprocess_examples(x, task_name, tokenizer), batched=True
    )
    encoded_dataset.set_format(
        type="torch", columns=["input_ids", "attention_mask", "labels"]
    )
    # Convert labels to a proper list for easier indexing
    labels = [
        label.item() if torch.is_tensor(label) else label
        for label in encoded_dataset["labels"]
    ]

    # Load task-specific model
    model = AutoModelForSequenceClassification.from_pretrained(model_ckpt)

    # Replace encoder with merged encoder
    merged_encoder = BertModel.from_pretrained(merged_encoder_path)
    model.bert = merged_encoder
    model.eval()

    # Evaluation loop
    predictions = []
    batch_size = 32

    # Create data collator for dynamic padding
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Create DataLoader for proper batching with padding
    dataloader = DataLoader(
        encoded_dataset, batch_size=batch_size, shuffle=False, collate_fn=data_collator
    )

    for batch in tqdm(dataloader):
        # Extract only the input tensors we need
        inputs = {
            k: v.to(model.device)
            for k, v in batch.items()
            if k in ["input_ids", "attention_mask"]
        }
        with torch.no_grad():
            logits = model(**inputs).logits
            if is_regression:
                pred = logits.squeeze().detach().cpu()
            else:
                pred = torch.argmax(logits, dim=-1).detach().cpu()
            predictions.extend(pred.tolist())

    # Compute metrics
    if task_name == "stsb":
        pearson = pearsonr(predictions, labels[: len(predictions)])[0]
        spearman = spearmanr(predictions, labels[: len(predictions)])[0]
        result = {
            "pearson": pearson,
            "spearmanr": spearman,
            "combined_score": (pearson + spearman) / 2,
        }
    elif task_name == "cola":
        acc = accuracy_score(labels[: len(predictions)], predictions)
        mcc = matthews_corrcoef(labels[: len(predictions)], predictions)
        result = {"accuracy": acc, "matthews_correlation": mcc}
    elif task_name in ["mrpc", "qqp"]:
        acc = accuracy_score(labels[: len(predictions)], predictions)
        f1 = f1_score(labels[: len(predictions)], predictions)
        result = {"accuracy": acc, "f1": f1}
    else:
        acc = accuracy_score(labels[: len(predictions)], predictions)
        result = {"accuracy": acc}

    print(f"{task_name} result: {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate OPCM fused model on GLUE tasks"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="checkpoints/opcm_merged",
        help="Path to the merged model directory",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(task_model_map.keys()),
        help="Tasks to evaluate on",
    )
    parser.add_argument(
        "--eval-size",
        type=int,
        default=None,
        help="Maximum number of examples to evaluate",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/opcm_eval",
        help="Directory to save results",
    )

    args = parser.parse_args()

    # Set the merged encoder path
    merged_encoder_path = os.path.join(args.model_path, "final_merged_model")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Filter tasks if specified
    tasks_to_evaluate = {k: v for k, v in task_model_map.items() if k in args.tasks}

    all_results = {}
    for task, model_ckpt in tasks_to_evaluate.items():
        try:
            all_results[task] = evaluate_task(task, model_ckpt, merged_encoder_path)
        except Exception as e:
            print(f"❌ Skipped {task} due to error: {e}")

    print("\n🎯 Final Results:")
    for task, result in all_results.items():
        print(f"{task.upper()}: {result}")

    # Save results to file
    import json

    results_file = os.path.join(args.output_dir, "evaluation_results.json")
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n💾 Results saved to: {results_file}")
