import argparse
import csv
import hashlib
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to python path to support both direct script execution and -m module execution
project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import utilities from the legacy folders
from utils.models import set_model, MyLinear
from utils.optimizers import set_optimizer, lock_text_tower
from utils.losses import BalancedSoftmaxLoss, FocalLoss
from utils.extras import str2bool
from testing import calculate_scores
from datasets.tlu_states_dataset import TluStatesDataset

# For generating high-quality confusion matrix heatmaps
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

# Ensure matplotlib runs headlessly to avoid GUI issues
plt.switch_backend('agg')

def calculate_file_sha256(file_path, chunk_size=1024 * 1024):
    """Calculate a file SHA-256 digest without loading it entirely into memory."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

def ensure_output_dir(output_dir, allow_existing=False):
    """Create one seed artifact directory while refusing accidental overwrite."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not allow_existing:
        raise FileExistsError(
            f"Output directory already contains artifacts: {output_dir}. "
            "Choose a new --output-dir or pass --allow-existing-output."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir

def should_save_checkpoint(policy, stage):
    """Return whether one checkpoint stage should be retained."""
    policies = {
        "none": set(),
        "stage2": {"stage2"},
        "both": {"stage1", "stage2"},
    }
    if policy not in policies:
        raise ValueError(f"Unknown checkpoint policy: {policy}")
    return stage in policies[policy]

def build_split_provenance(split_metadata_path, train_csv, val_csv, test_csv):
    """Snapshot split metadata and CSV hashes into each seed config."""
    split_metadata_path = Path(split_metadata_path)
    if not split_metadata_path.exists():
        raise FileNotFoundError(f"Split metadata not found: {split_metadata_path}")

    split_paths = {
        "train": Path(train_csv),
        "val": Path(val_csv),
        "test": Path(test_csv),
    }
    for split_name, split_path in split_paths.items():
        if not split_path.exists():
            raise FileNotFoundError(f"{split_name} split CSV not found: {split_path}")

    return {
        "metadata_path": str(split_metadata_path),
        "metadata_sha256": calculate_file_sha256(split_metadata_path),
        "metadata": json.loads(split_metadata_path.read_text(encoding="utf-8")),
        "split_files": {
            split_name: str(split_path)
            for split_name, split_path in split_paths.items()
        },
        "split_files_sha256": {
            split_name: calculate_file_sha256(split_path)
            for split_name, split_path in split_paths.items()
        },
    }

def create_data_loader_generator(seed):
    """Create a deterministically seeded PyTorch DataLoader generator."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator

def seed_worker(worker_id):
    """Seed NumPy and Python RNGs from the DataLoader worker seed."""
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def set_seed(seed, deterministic=True):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)

def rand_bbox(size, lam):
    """Generate random bounding box for CutMix."""
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def get_class_name_prompts(classes_dict, tokenizer):
    """Generate tokenized prompts using a single standardized prompt template to avoid ambiguity."""
    tokenized_dict = {}
    for class_id, label_raw in sorted(classes_dict.items()):
        # Normalize folder label by replacing underscores and dashes with spaces
        label_clean = label_raw.replace("_", " ").replace("-", " ")
        
        # Adjust prompt template dynamically
        label_lower = label_clean.lower()
        if any(prod in label_lower for prod in ["apple", "grape", "orange", "potato", "strawberry"]):
            prompt = f"a photo of agricultural product {label_clean}"
        elif any(breed in label_lower for breed in ["tzu", "beagle", "hound", "foxhound", "terrier", "retriever", "sheepdog", "samoyed", "dingo"]):
            prompt = f"a photo of a {label_clean}, a type of dog"
        elif any(kw in label_lower for kw in ["737", "727", "707", "747", "757", "767", "777", "a320", "a330", "a340", "a380", "a310", "a318", "a319", "a321", "atr", "bae", "cessna", "erj", "fokker", "aircraft", "airplane"]):
            prompt = f"a photo of a {label_clean}, a type of aircraft"
        elif any(kw in label_lower for kw in ["petunia", "flower", "lily", "watercress", "rose", "frangipani", "foxglove", "cyclamen", "lotus", "hibiscus"]):
            prompt = f"a photo of a {label_clean}, a type of flower"
        elif any(kw in label_lower for kw in ["carpaccio", "tartare", "cake", "mousse", "mignon", "yogurt", "ice cream", "pho", "chop", "ramen", "steak"]):
            prompt = f"a photo of {label_clean}, a type of food"
        else:
            prompt = f"a photo of a {label_clean}"
        
        # Tokenize using model's tokenizer (usually clip.tokenize or open_clip.get_tokenizer)
        # Tokenizer returns tensor of shape (1, 77) or similar
        tokenized = tokenizer(prompt)
        # Store under 'all' key to maintain compatibility with legacy code
        tokenized_dict[str(class_id)] = {"all": tokenized}
        
    return tokenized_dict

def extract_text_classifier_weights(model, tokenized_prompts, device):
    """Compute prompt embedding weights from frozen text tower to initialize the classifier head."""
    model.eval()
    weights_list = []
    
    with torch.no_grad():
        for class_id in sorted(tokenized_prompts.keys(), key=int):
            prompt_tensor = tokenized_prompts[class_id]["all"].to(device)
            # Encode text
            text_features = model.encode_text(prompt_tensor)
            # Normalize feature
            text_features /= text_features.norm(dim=-1, keepdim=True)
            # Take the mean embedding if multiple prompts (here we only have 1 prompt, shape is (1, 512))
            mean_feature = text_features.mean(dim=0)
            mean_feature /= mean_feature.norm(dim=-1, keepdim=True)
            
            weights_list.append(mean_feature)
            
    # Stack to shape (num_classes, feature_dim)
    weights = torch.stack(weights_list)
    return weights

def evaluate(model, classifier_head, dataloader, device, amp=True):
    """Evaluate the model and return accuracy, loss, and raw confusion matrix."""
    model.eval()
    classifier_head.eval()
    
    val_acc = 0
    val_count = 0
    
    # Initialize confusion matrix array (shape: num_classes, num_classes)
    num_classes = classifier_head.num_classes
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    
    with torch.no_grad():
        for inputs, labels, tokenized_text, _ in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()
            
            # Use AMP for fast inference
            if amp and device.startswith("cuda"):
                with torch.cuda.amp.autocast():
                    image_features = model.encode_image(inputs)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    logits = classifier_head(image_features)
            else:
                image_features = model.encode_image(inputs)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = classifier_head(image_features)
                
            pred = torch.argmax(logits, dim=1)
            val_acc += torch.sum(pred == labels).item()
            val_count += labels.size(0)
            
            # Update confusion matrix
            pred_cpu = pred.cpu().numpy()
            labels_cpu = labels.cpu().numpy()
            for p, l in zip(pred_cpu, labels_cpu):
                confusion_matrix[l, p] += 1
                
    acc = (val_acc / val_count) * 100
    return acc, confusion_matrix

def build_prediction_row(sample, true_id, pred_ids, pred_probs, classes_list):
    """Build one flat CSV row for per-image top-k prediction analysis."""
    true_id = int(true_id)
    row = {
        "path": str(sample["path"]),
        "target_id": true_id,
        "target_label": classes_list[true_id],
        "top1_id": int(pred_ids[0]),
        "top1_label": classes_list[int(pred_ids[0])],
        "top1_confidence": float(pred_probs[0]),
        "top1_correct": int(pred_ids[0]) == true_id,
        "origin": sample.get("origin", ""),
        "product": sample.get("product", ""),
        "extension": sample.get("extension", ""),
    }

    for rank, (pred_id, pred_prob) in enumerate(zip(pred_ids, pred_probs), start=1):
        pred_id = int(pred_id)
        row[f"top{rank}_id"] = pred_id
        row[f"top{rank}_label"] = classes_list[pred_id]
        row[f"top{rank}_confidence"] = float(pred_prob)

    return row

def collect_prediction_rows(model, classifier_head, dataset, dataloader, classes_list, device, amp=True, top_k=3):
    """Collect per-image top-k predictions from a non-shuffled dataset loader."""
    model.eval()
    classifier_head.eval()

    effective_top_k = min(int(top_k), len(classes_list))
    rows = []
    sample_offset = 0

    with torch.no_grad():
        for inputs, labels, tokenized_text, _ in dataloader:
            del tokenized_text
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()

            if amp and str(device).startswith("cuda"):
                with torch.cuda.amp.autocast():
                    image_features = model.encode_image(inputs)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    logits = classifier_head(image_features)
            else:
                image_features = model.encode_image(inputs)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = classifier_head(image_features)

            probabilities = torch.softmax(logits.float(), dim=1)
            top_probs, top_ids = torch.topk(probabilities, k=effective_top_k, dim=1)

            top_ids_cpu = top_ids.cpu().tolist()
            top_probs_cpu = top_probs.cpu().tolist()
            labels_cpu = labels.cpu().tolist()

            for row_idx, true_id in enumerate(labels_cpu):
                sample = dataset.samples[sample_offset + row_idx]
                rows.append(
                    build_prediction_row(
                        sample=sample,
                        true_id=true_id,
                        pred_ids=top_ids_cpu[row_idx],
                        pred_probs=top_probs_cpu[row_idx],
                        classes_list=classes_list,
                    )
                )

            sample_offset += len(labels_cpu)

    if len(rows) != len(dataset):
        raise RuntimeError(f"Collected {len(rows)} prediction rows for {len(dataset)} dataset samples")

    return rows

def save_prediction_rows(rows, output_path):
    """Save per-image prediction rows as CSV with a stable top-k field order."""
    if not rows:
        raise ValueError("Cannot save empty prediction rows")

    fixed_fields = [
        "path",
        "target_id",
        "target_label",
        "top1_id",
        "top1_label",
        "top1_confidence",
        "top1_correct",
        "origin",
        "product",
        "extension",
    ]
    top_fields = sorted(
        {field for row in rows for field in row if field.startswith("top") and field not in fixed_fields},
        key=lambda field: (
            int(field[3:].split("_", 1)[0]),
            ["id", "label", "confidence"].index(field.split("_", 1)[1]),
        ),
    )
    fieldnames = fixed_fields + [field for field in top_fields if field not in fixed_fields]

    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def select_balanced_subset(dataset, shots=16, seed=42):
    """Extract a perfectly balanced few-shot training subset for Stage 2 classifier retraining."""
    rng = random.Random(seed)
    
    # Group sample indices by class label
    class_indices = defaultdict(list)
    for idx, sample in enumerate(dataset.samples):
        class_indices[sample["label"]].append(idx)
        
    balanced_indices = []
    
    for class_id, indices in sorted(class_indices.items()):
        # Deterministic shuffle of indices for this class
        shuffled = sorted(indices)
        rng.shuffle(shuffled)
        
        # Take exactly K shots
        selected = shuffled[:shots]
        # In case the class has fewer than K shots (should not happen as min class train size is 31)
        if len(selected) < shots:
            print(f"Warning: class {class_id} only has {len(selected)} training samples (requested {shots}-shot).")
            
        balanced_indices.extend(selected)
        
    # Return a PyTorch Subset
    return torch.utils.data.Subset(dataset, balanced_indices)

def plot_loss_curve(train_losses, val_losses, output_path):
    """Plot the training and validation loss curve over epochs."""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, "b-o", label="Train Loss")
    plt.plot(epochs, val_losses, "r-x", label="Val Loss")
    plt.title("CLIP Stage 1 Fine-Tuning - Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Loss curve plot saved to: {output_path}")

def plot_confusion_matrix(cm, classes_list, output_path):
    """Plot and save a high-quality heatmap of the confusion matrix."""
    plt.figure(figsize=(16, 14))
    if HAS_SEABORN:
        sns.heatmap(
            cm, 
            annot=False, 
            cmap="Blues", 
            xticklabels=classes_list, 
            yticklabels=classes_list,
            square=True
        )
    else:
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.colorbar()
        
    plt.title("Confusion Matrix (Agricultural Folder-Level Recognition)")
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Confusion matrix plot saved to: {output_path}")

def summarize_evaluation(accuracy, confusion_matrix):
    """Return top-1, balanced accuracy, and macro-F1 in percentage units."""
    scores = calculate_scores(confusion_matrix)
    macro_f1 = np.mean(list(scores["per_class_f1score"].values())) * 100
    return {
        "accuracy": accuracy,
        "balanced_accuracy": scores["avg_class_accuracy"],
        "macro_f1": macro_f1,
        "scores": scores,
    }


def validate_args(args):
    """Fail fast on invalid experiment settings before writing artifacts."""
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.stage2_epochs <= 0:
        raise ValueError("--stage2-epochs must be positive")
    if args.bsz <= 0:
        raise ValueError("--bsz must be positive")
    if args.lr_backbone <= 0 or args.lr_classifier <= 0:
        raise ValueError("Learning rates must be positive")
    if args.wd < 0:
        raise ValueError("--wd weight decay must be non-negative")
    if args.shots <= 0:
        raise ValueError("--shots must be positive")
    if not 0.0 <= args.mix_prob <= 1.0:
        raise ValueError("--mix-prob must be within [0, 1]")
    if args.cutmix_beta < 0:
        raise ValueError("--cutmix-beta must be non-negative")
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must be within [0, 1]")
    if args.tau < 0:
        raise ValueError("--tau must be non-negative")
    if getattr(args, "top_k", 1) <= 0:
        raise ValueError("--top-k must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("--device requests CUDA but CUDA is not available")


def main():
    parser = argparse.ArgumentParser(description="TLU States Agricultural CLIP 2-Stage Baseline Adaptation")
    
    # Paths
    parser.add_argument("--root", type=str, default="data/tlu-states", help="Path to dataset root")
    parser.add_argument("--output-dir", type=str, default="artifacts/results/clip_baseline", help="Directory to save artifacts and metrics")
    parser.add_argument("--train-csv", type=str, default="artifacts/splits/train.csv", help="Path to train split CSV")
    parser.add_argument("--val-csv", type=str, default="artifacts/splits/val.csv", help="Path to val split CSV")
    parser.add_argument("--test-csv", type=str, default="artifacts/splits/test.csv", help="Path to test split CSV")
    parser.add_argument("--split-metadata", type=str, default="artifacts/splits/split_metadata.json", help="Split metadata JSON for reproducibility snapshot")
    parser.add_argument("--checkpoint-policy", choices=["none", "stage2", "both"], default="both", help="Checkpoint retention policy")
    parser.add_argument("--allow-existing-output", action="store_true", help="Allow writing into a non-empty output directory")
    
    # Model
    parser.add_argument("--model_cfg", type=str, default="vitb32_clip", help="CLIP visual backbone architecture configuration")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run on")
    parser.add_argument("--amp", type=str2bool, default=True, help="Use Automatic Mixed Precision (AMP) to save VRAM and speed up")
    parser.add_argument("--deterministic", type=str2bool, default=True, help="Enable deterministic PyTorch algorithms where available")
    
    # Hyperparameters
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs in Stage 1 (smoke test = 5)")
    parser.add_argument("--stage2-epochs", type=int, default=10, help="Number of training epochs in Stage 2 Probing")
    parser.add_argument("--bsz", type=int, default=32, help="Batch size (reduce to 16 or 8 if GPU OOM occurs)")
    parser.add_argument("--optim", type=str, default="AdamW", choices=["AdamW", "SGD", "Muon"], help="Optimizer type")
    parser.add_argument("--lr-backbone", type=float, default=1e-6, help="Learning rate for visual encoder in Stage 1")
    parser.add_argument("--lr-classifier", type=float, default=1e-4, help="Learning rate for classifier head")
    parser.add_argument("--wd", type=float, default=1e-2, help="Weight decay")
    parser.add_argument("--shots", type=int, default=16, help="Balanced few-shot samples per class for Stage 2 (default: 16)")
    
    # Augmentations & Loss
    parser.add_argument("--cutmix", type=str2bool, default=True, help="Enable CutMix in Stage 1")
    parser.add_argument("--cutmix-beta", type=float, default=1.0, help="Cutmix beta parameter")
    parser.add_argument("--mix-prob", type=float, default=0.5, help="Cutmix probability")
    parser.add_argument("--loss-name", type=str, default="BalancedSoftmax", choices=["CE", "BalancedSoftmax", "Focal"], help="Loss function")
    parser.add_argument("--alpha", type=float, default=0.5, help="Ensembling coefficient for WiSE-FT (1.0 = no ensembling)")
    parser.add_argument("--tau", type=float, default=0.6, help="Tau normalization exponent (0.0 = no tau norm)")
    parser.add_argument("--no-wsft", action="store_true", help="Disable WiSE-FT weight ensembling")
    parser.add_argument("--no-tau", action="store_true", help="Disable Tau normalization")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--save-predictions", action="store_true", help="Save per-image top-k test predictions for RQ3 analysis")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions to export when --save-predictions is enabled")
    
    args = parser.parse_args()
    validate_args(args)
    
    # 1. Initialization and Directories
    set_seed(args.seed, deterministic=args.deterministic)
    output_path = ensure_output_dir(args.output_dir, allow_existing=args.allow_existing_output)
    
    # Configure logger
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger("CLIP_Baseline")
    
    # Save training configs as artifact
    config = vars(args).copy()
    config["split_provenance"] = build_split_provenance(
        split_metadata_path=args.split_metadata,
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        test_csv=args.test_csv,
    )
    with open(output_path / "config.json", "w") as f:
        json.dump(config, f, indent=4)
        
    print(f"Configurations saved to: {output_path / 'config.json'}")
    print(f"Running on device: {args.device} (AMP={args.amp})")

    # 2. Load Visual Engine (CLIP) and Tokenize Prompts
    # set_model returns: model, preprocess, tokenizer
    print(f"Loading CLIP backbone configuration: {args.model_cfg}...")
    model, preprocess, tokenizer = set_model(args, logger)
    model.to(args.device)
    
    # We must lock the text tower to freeze the text encoder weights (SWAT standard)
    lock_text_tower(model)
    
    # Get sorted classes mapping from train CSV
    classes_dict = {}
    with open(args.train_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            classes_dict[int(row["class_id"])] = row["label"]
            
    num_classes = len(classes_dict)
    classes_list = [classes_dict[i] for i in sorted(classes_dict.keys())]
    print(f"Dataset has {num_classes} unique classes.")
    
    # Tokenize prompts using single template
    tokenized_prompts = get_class_name_prompts(classes_dict, tokenizer)
    
    # Initialize classifier head using Text Embeddings (Cosine Similarity Initialization)
    print("Computing zero-shot text features to initialize classifier head...")
    text_weights = extract_text_classifier_weights(model, tokenized_prompts, args.device)
    classifier_head = MyLinear(weights=text_weights, bias=False)
    classifier_head.to(args.device)
    
    # Keep copies for WiSE-FT ensembling later
    zeroshot_model = copy_state_dict(model)
    zeroshot_head_weights = text_weights.clone()

    # 3. Load Datasets
    print("Loading datasets...")
    train_dataset = TluStatesDataset(args.root, args.train_csv, preprocess=preprocess, tokenized_text_prompts=tokenized_prompts)
    val_dataset = TluStatesDataset(args.root, args.val_csv, preprocess=preprocess, tokenized_text_prompts=tokenized_prompts)
    test_dataset = TluStatesDataset(args.root, args.test_csv, preprocess=preprocess, tokenized_text_prompts=tokenized_prompts)
    
    train_loader = DataLoader(train_dataset, batch_size=args.bsz, shuffle=True, drop_last=True, num_workers=2, pin_memory=True, worker_init_fn=seed_worker, generator=create_data_loader_generator(args.seed))
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, drop_last=False, num_workers=2, pin_memory=True, worker_init_fn=seed_worker, generator=create_data_loader_generator(args.seed + 1))
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, drop_last=False, num_workers=2, pin_memory=True, worker_init_fn=seed_worker, generator=create_data_loader_generator(args.seed + 2))
    
    # --- PHASE 0: Zero-Shot Baseline ---
    print("\n--- PHASE 0: CLIP Zero-Shot Baseline (Sanity Check) ---")
    zs_acc, zs_cm = evaluate(model, classifier_head, test_loader, args.device, args.amp)
    zs_metrics = calculate_scores(zs_cm)
    print(f"Zero-Shot Test Accuracy: {round(zs_acc, 3)}%")
    print(f"Zero-Shot Test Balanced Accuracy: {round(zs_metrics['avg_class_accuracy'], 3)}%")
    zs_macro_f1 = np.mean(list(zs_metrics["per_class_f1score"].values())) * 100
    print(f"Zero-Shot Test Macro-F1: {round(zs_macro_f1, 3)}%")
    
    # --- PHASE 1: Stage 1 Feature Adaptation (Fine-Tuning) ---
    print("\n--- PHASE 1: Stage 1 Feature Adaptation (Fine-Tuning visual encoder) ---")
    
    # Enable gradients for visual encoder
    for param in model.visual.parameters():
        param.requires_grad = True
        
    # Setup parameter groups cleanly to exclude absolute positional embeddings and 1D parameters from Muon
    visual_muon_params = []
    visual_adamw_params = []
    for name, param in model.visual.named_parameters():
        if param.requires_grad:
            # Exclude positional/class embeddings and 1D normalization weights/biases from Muon
            if "positional_embedding" in name or "class_embedding" in name or param.ndim < 2:
                visual_adamw_params.append(param)
            else:
                visual_muon_params.append(param)
                
    # Setup optimizer and warmup scheduler using legacy helper
    params = [
        {"params": visual_muon_params, "lr": args.lr_backbone, "is_backbone": True},
        {"params": visual_adamw_params, "lr": args.lr_backbone, "is_backbone": False},
        {"params": classifier_head.parameters(), "lr": args.lr_classifier, "is_backbone": False}
    ]
    optimizer, scheduler, _ = set_optimizer(args, params, train_loader)
    
    # Setup Loss function
    if args.loss_name == "BalancedSoftmax":
        # Compute class sample counts from train CSV to constructBalanced Softmax
        class_counts = np.zeros(num_classes)
        for target in train_dataset.targets:
            class_counts[target] += 1
        criterion = BalancedSoftmaxLoss(cls_num_list=class_counts.tolist())
    elif args.loss_name == "Focal":
        criterion = FocalLoss(alpha=args.focal_alpha if hasattr(args, 'focal_alpha') else 1,
                              gamma=args.focal_gamma if hasattr(args, 'focal_gamma') else 2)
    else:
        criterion = nn.CrossEntropyLoss()
        
    # AMP GradScaler
    scaler = torch.cuda.amp.GradScaler() if args.amp and args.device.startswith("cuda") else None
    
    train_losses = []
    val_losses = []
    
    best_val_acc = -1
    best_visual_weights = None
    best_head_weights = None
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        classifier_head.train()
        train_loss_sum = 0.0
        
        # VRAM monitoring helper
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            
        for inputs, labels, _, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            inputs = inputs.to(args.device, non_blocking=True)
            labels = labels.to(args.device, non_blocking=True).long()
            
            # Apply CutMix Augmentation if enabled
            r = np.random.rand(1)
            if args.cutmix and args.cutmix_beta > 0 and r < args.mix_prob:
                lam = np.random.beta(args.cutmix_beta, args.cutmix_beta)
                rand_index = torch.randperm(inputs.size()[0]).to(args.device)
                target_a = labels
                target_b = labels[rand_index]
                bbx1, bby1, bbx2, bby2 = rand_bbox(inputs.size(), lam)
                inputs[:, :, bbx1:bbx2, bby1:bby2] = inputs[rand_index, :, bbx1:bbx2, bby1:bby2]
                lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (inputs.size()[-1] * inputs.size()[-2]))
                use_cutmix = True
            else:
                use_cutmix = False
                lam = 1.0
                
            optimizer.zero_grad()
            
            # Forward pass with AMP compatibility
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    image_features = model.encode_image(inputs)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    logits = classifier_head(image_features)
                    
                    if use_cutmix:
                         loss = lam * criterion(logits, target_a) + (1.0 - lam) * criterion(logits, target_b)
                    else:
                         loss = criterion(logits, labels)
                         
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                image_features = model.encode_image(inputs)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = classifier_head(image_features)
                
                if use_cutmix:
                    loss = lam * criterion(logits, target_a) + (1.0 - lam) * criterion(logits, target_b)
                else:
                    loss = criterion(logits, labels)
                    
                loss.backward()
                optimizer.step()
                
            scheduler.step()
            train_loss_sum += loss.item()
            
        train_loss_avg = train_loss_sum / len(train_loader)
        train_losses.append(train_loss_avg)
        
        # Validation epoch evaluation
        val_acc, val_cm = evaluate(model, classifier_head, val_loader, args.device, args.amp)
        
        # Calculate val loss
        val_loss_sum = 0.0
        model.eval()
        classifier_head.eval()
        with torch.no_grad():
            for inputs, labels, _, _ in val_loader:
                inputs = inputs.to(args.device)
                labels = labels.to(args.device).long()
                image_features = model.encode_image(inputs)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = classifier_head(image_features)
                val_loss_sum += criterion(logits, labels).item()
        val_loss_avg = val_loss_sum / len(val_loader)
        val_losses.append(val_loss_avg)
        
        print(f"Epoch {epoch} finished. Trn Loss: {round(train_loss_avg, 5)} | Val Loss: {round(val_loss_avg, 5)} | Val Acc: {round(val_acc, 3)}%")
        
        # Track best weights based on validation accuracy
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_visual_weights = copy_state_dict(model)
            best_head_weights = copy_state_dict(classifier_head)
            
    print(f"Stage 1 Fine-Tuning Completed. Best Val Accuracy: {round(best_val_acc, 3)}%")
    
    # Load best visual weights for ensembling
    model.load_state_dict(best_visual_weights)
    classifier_head.load_state_dict(best_head_weights)
    
    # 4. Save Loss Curve
    plot_loss_curve(train_losses, val_losses, output_path / "loss_curve.png")

    # Evaluate raw Stage 1 before WiSE-FT/Tau post-processing for RQ2 ablations.
    stage1_raw_acc, stage1_raw_cm = evaluate(
        model,
        classifier_head,
        test_loader,
        args.device,
        args.amp,
    )
    stage1_raw_summary = summarize_evaluation(stage1_raw_acc, stage1_raw_cm)
    np.savetxt(
        output_path / "stage1_raw_confusion_matrix.csv",
        stage1_raw_cm,
        fmt="%d",
        delimiter=",",
    )
    print(f"\nStage 1 Raw Test Accuracy: {round(stage1_raw_summary['accuracy'], 3)}%")
    print(f"Stage 1 Raw Test Balanced Accuracy: {round(stage1_raw_summary['balanced_accuracy'], 3)}%")
    print(f"Stage 1 Raw Test Macro-F1: {round(stage1_raw_summary['macro_f1'], 3)}%")
    
    # 5. Apply WiSE-FT (Ensemble Weights)
    if not args.no_wsft:
        print("\nApplying WiSE-FT ensembling...")
        # Interpolate visual backbone weights
        theta_0 = zeroshot_model
        theta_1 = best_visual_weights
        wsft_theta = {}
        for key in theta_0.keys():
            wsft_theta[key] = (1.0 - args.alpha) * theta_0[key] + args.alpha * theta_1[key]
        model.load_state_dict(wsft_theta)
        
        # Interpolate classification head weights
        wsft_head_weights = (1.0 - args.alpha) * zeroshot_head_weights + args.alpha * classifier_head.linear.weight.data
        classifier_head = MyLinear(weights=wsft_head_weights, bias=False)
        classifier_head.to(args.device)
        print(f"WiSE-FT completed (alpha={args.alpha}).")
        
    # 6. Apply Tau Normalization
    if not args.no_tau and args.tau > 0:
        print(f"\nApplying Tau Normalization (tau={args.tau})...")
        classifier_head.linear.weight.data /= torch.pow(
            classifier_head.linear.weight.data.norm(dim=-1, keepdim=True), 
            args.tau
        )
        print("Tau Normalization completed.")
        
    # Save Stage 1 Model checkpoint when requested.
    if should_save_checkpoint(args.checkpoint_policy, "stage1"):
        torch.save({
            "clip": model.state_dict(),
            "head": classifier_head.state_dict(),
            "val_acc": best_val_acc
        }, output_path / "stage1_model.pth")
        print(f"Stage 1 checkpoint saved to: {output_path / 'stage1_model.pth'}")
    else:
        print("Stage 1 checkpoint skipped by checkpoint policy.")
    
    # Evaluate Stage 1 on test split
    stage1_acc, stage1_cm = evaluate(model, classifier_head, test_loader, args.device, args.amp)
    stage1_summary = summarize_evaluation(stage1_acc, stage1_cm)
    stage1_metrics = stage1_summary["scores"]
    stage1_macro_f1 = stage1_summary["macro_f1"]
    np.savetxt(
        output_path / "stage1_postprocess_confusion_matrix.csv",
        stage1_cm,
        fmt="%d",
        delimiter=",",
    )
    print(f"\nStage 1 Test Accuracy: {round(stage1_acc, 3)}%")
    print(f"Stage 1 Test Balanced Accuracy: {round(stage1_summary['balanced_accuracy'], 3)}%")
    print(f"Stage 1 Test Macro-F1: {round(stage1_macro_f1, 3)}%")

    # --- PHASE 2: Stage 2 Classifier Retraining (Balanced Probing) ---
    print("\n--- PHASE 2: Stage 2 Classifier Retraining (Probing) ---")
    
    # 1. Freeze visual encoder completely
    for param in model.parameters():
        param.requires_grad = False
        
    # 2. Extract perfectly balanced few-shot training subset (default: 16-shot)
    print(f"Extracting perfectly balanced {args.shots}-shot subset per class from training set...")
    balanced_subset = select_balanced_subset(train_dataset, shots=args.shots, seed=args.seed)
    balanced_loader = DataLoader(balanced_subset, batch_size=args.bsz, shuffle=True, drop_last=False, num_workers=2, pin_memory=True, worker_init_fn=seed_worker, generator=create_data_loader_generator(args.seed + 3))
    print(f"Balanced training subset has {len(balanced_subset)} samples ({args.shots} samples per class for {num_classes} classes).")
    
    # 3. Re-initialize Linear Probing head (zero bias)
    # We will initialize it with the ensembled weights of Stage 1
    probing_head = MyLinear(inp_dim=text_weights.shape[1], num_classes=num_classes, bias=False)
    probing_head.linear.weight.data.copy_(classifier_head.linear.weight.data)
    probing_head.to(args.device)
    
    # Enable gradients ONLY for the classifier head
    for param in probing_head.parameters():
        param.requires_grad = True
        
    # Probing optimizer setup (large learning rate, e.g. 1e-3, on frozen visual backbone)
    probing_params = [{"params": probing_head.parameters(), "lr": 1e-3}]
    probing_optimizer = torch.optim.AdamW(probing_params, betas=(0.9, 0.999), weight_decay=args.wd)
    probing_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(probing_optimizer, len(balanced_loader) * args.stage2_epochs, eta_min=1e-8)
    
    # Since the training data is balanced, we use standard CrossEntropyLoss for probing
    probing_criterion = nn.CrossEntropyLoss()
    
    best_stage2_val_acc = -1
    best_stage2_head_weights = None
    
    for epoch in range(1, args.stage2_epochs + 1):
        probing_head.train()
        model.eval()
        
        for inputs, labels, _, _ in balanced_loader:
            inputs = inputs.to(args.device)
            labels = labels.to(args.device).long()
            
            probing_optimizer.zero_grad()
            
            # Forward pass (visual encoder is frozen)
            with torch.no_grad():
                image_features = model.encode_image(inputs)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
            if args.amp and args.device.startswith("cuda"):
                with torch.cuda.amp.autocast():
                    logits = probing_head(image_features)
                    loss = probing_criterion(logits, labels)
            else:
                logits = probing_head(image_features)
                loss = probing_criterion(logits, labels)
                
            loss.backward()
            probing_optimizer.step()
            probing_scheduler.step()
            
        # Evaluate on validation split
        val_acc, _ = evaluate(model, probing_head, val_loader, args.device, args.amp)
        print(f"Probing Epoch {epoch}/{args.stage2_epochs} | Val Acc: {round(val_acc, 3)}%")
        
        if val_acc >= best_stage2_val_acc:
            best_stage2_val_acc = val_acc
            best_stage2_head_weights = copy_state_dict(probing_head)
            
    print(f"Stage 2 Probing Completed. Best Val Accuracy: {round(best_stage2_val_acc, 3)}%")
    probing_head.load_state_dict(best_stage2_head_weights)
    
    # Save Stage 2 Model checkpoint when requested.
    if should_save_checkpoint(args.checkpoint_policy, "stage2"):
        torch.save({
            "clip": model.state_dict(),
            "head": probing_head.state_dict(),
            "val_acc": best_stage2_val_acc
        }, output_path / "stage2_model.pth")
        print(f"Stage 2 checkpoint saved to: {output_path / 'stage2_model.pth'}")
    else:
        print("Stage 2 checkpoint skipped by checkpoint policy.")
    
    # --- PHASE 3: Final Test Evaluation ---
    print("\n--- PHASE 3: Final Evaluation on Test Split ---")
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start_time = time.time()
    test_acc, test_cm = evaluate(model, probing_head, test_loader, args.device, args.amp)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    end_time = time.time()
    
    # Calculate latency
    latency = ((end_time - start_time) / len(test_dataset)) * 1000  # ms/image
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2) if args.device.startswith("cuda") else None
    
    # Calculate detailed scores
    final_metrics = calculate_scores(test_cm)
    final_macro_f1 = np.mean(list(final_metrics["per_class_f1score"].values())) * 100
    
    print(f"Final Test Accuracy: {round(test_acc, 3)}%")
    print(f"Final Test Balanced Accuracy: {round(final_metrics['avg_class_accuracy'], 3)}%")
    print(f"Final Test Macro-F1: {round(final_macro_f1, 3)}%")
    print(f"Inference Latency: {round(latency, 2)} ms/image")
    if peak_vram_mb is not None:
        print(f"Inference Peak VRAM: {round(peak_vram_mb, 2)} MB")
    
    # Save per-class F1 / Recall scores
    save_metrics = {
        "overall_accuracy": test_acc,
        "balanced_accuracy": final_metrics['avg_class_accuracy'],
        "macro_f1": final_macro_f1,
        "inference_latency_ms": latency,
        "inference_latency_scope": "full_test_loader_wall_clock_with_cuda_sync",
        "inference_peak_vram_mb": peak_vram_mb,
        "zero_shot_accuracy": zs_acc,
        "zero_shot_balanced_accuracy": zs_metrics['avg_class_accuracy'],
        "zero_shot_macro_f1": zs_macro_f1,
        "stage1_raw_accuracy": stage1_raw_summary["accuracy"],
        "stage1_raw_balanced_accuracy": stage1_raw_summary["balanced_accuracy"],
        "stage1_raw_macro_f1": stage1_raw_summary["macro_f1"],
        "stage1_postprocess_accuracy": stage1_summary["accuracy"],
        "stage1_postprocess_balanced_accuracy": stage1_summary["balanced_accuracy"],
        "stage1_postprocess_macro_f1": stage1_summary["macro_f1"],
        "stage1_accuracy": stage1_acc,
        "stage1_balanced_accuracy": stage1_metrics['avg_class_accuracy'],
        "stage1_macro_f1": stage1_macro_f1,
        "per_class_recall": {classes_list[i]: float(final_metrics["per_class_recall"][i]) for i in range(num_classes)},
        "per_class_precision": {classes_list[i]: float(final_metrics["per_class_precision"][i]) for i in range(num_classes)},
        "per_class_f1score": {classes_list[i]: float(final_metrics["per_class_f1score"][i]) for i in range(num_classes)}
    }
    
    with open(output_path / "metrics.json", "w") as f:
        json.dump(save_metrics, f, indent=4)
    print(f"Detailed metrics saved to: {output_path / 'metrics.json'}")
    
    # Save raw confusion matrix CSV
    np.savetxt(output_path / "confusion_matrix.csv", test_cm, fmt="%d", delimiter=",")
    print(f"Confusion matrix CSV saved to: {output_path / 'confusion_matrix.csv'}")
    
    # 7. Plot Confusion Matrix
    plot_confusion_matrix(test_cm, classes_list, output_path / "confusion_matrix.png")

    if args.save_predictions:
        prediction_rows = collect_prediction_rows(
            model=model,
            classifier_head=probing_head,
            dataset=test_dataset,
            dataloader=test_loader,
            classes_list=classes_list,
            device=args.device,
            amp=args.amp,
            top_k=args.top_k,
        )
        predictions_path = output_path / "predictions_test.csv"
        save_prediction_rows(prediction_rows, predictions_path)
        print(f"Per-image top-{min(args.top_k, len(classes_list))} predictions saved to: {predictions_path}")
    
    print("\nCLIP Baseline 2-Stage Adaptation completed successfully! Artifacts are ready for analysis.")

def copy_state_dict(module):
    """Deep copy state dict to cpu to save VRAM."""
    state = module.state_dict()
    copied = {}
    for k, v in state.items():
        copied[k] = v.clone().cpu()
    return copied

if __name__ == "__main__":
    main()
