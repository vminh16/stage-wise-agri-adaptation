"""DINOv3 two-stage agricultural recognition baseline.

Phase 0 evaluates frozen pretrained features with a validation-selected linear
probe. Stage 1 fine-tunes DINOv3 on the long-tailed local train split. Stage 2
freezes the adapted encoder and retrains only the classifier on a balanced
few-shot subset.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from datasets.tlu_states_dataset import TluStatesDataset
from utils.dinov3 import (
    DINO_MODEL_NAME,
    create_dinov3_encoder,
    create_dinov3_eval_transform,
    split_dinov3_muon_params,
)
from utils.losses import BalancedSoftmaxLoss
from utils.optimizers import set_optimizer


plt.switch_backend("agg")


LINEAR_PROBE_C_GRID = [
    0.01,
    0.03162277660168379,
    0.1,
    0.31622776601683794,
    1.0,
    3.1622776601683795,
    10.0,
    31.622776601683793,
    100.0,
]


def calculate_file_sha256(file_path, chunk_size=1024 * 1024):
    """Calculate SHA-256 without loading a complete file into memory."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_output_dir(output_dir, allow_existing=False):
    """Create an artifact directory while refusing accidental overwrite."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not allow_existing:
        raise FileExistsError(
            f"Output directory already contains artifacts: {output_dir}. "
            "Choose a new --output-dir or pass --allow-existing-output."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def should_save_checkpoint(policy, stage):
    """Return whether one stage checkpoint should be retained."""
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
    metadata_path = Path(split_metadata_path)
    split_paths = {
        "train": Path(train_csv),
        "val": Path(val_csv),
        "test": Path(test_csv),
    }
    if not metadata_path.exists():
        raise FileNotFoundError(f"Split metadata not found: {metadata_path}")
    for split_name, split_path in split_paths.items():
        if not split_path.exists():
            raise FileNotFoundError(
                f"{split_name} split CSV not found: {split_path}"
            )
    return {
        "metadata_path": str(metadata_path),
        "metadata_sha256": calculate_file_sha256(metadata_path),
        "metadata": json.loads(metadata_path.read_text(encoding="utf-8")),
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
    """Create a deterministically seeded DataLoader generator."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id):
    """Seed NumPy and Python RNGs from the DataLoader worker seed."""
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def configure_deterministic_sdp(enabled):
    """Use math SDPA when deterministic execution is requested."""
    if not enabled:
        return
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def set_seed(seed, deterministic=True):
    """Set experiment RNG seeds and deterministic CUDA settings."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    configure_deterministic_sdp(enabled=deterministic)


def select_balanced_subset(dataset, shots=16, seed=42):
    """Select exactly ``shots`` deterministic train images per class."""
    if shots <= 0:
        raise ValueError("Stage-2 shots must be positive")

    rng = random.Random(seed)
    class_indices = defaultdict(list)
    for index, sample in enumerate(dataset.samples):
        class_indices[sample["label"]].append(index)

    if not class_indices:
        raise ValueError("Cannot build a Stage-2 subset from an empty dataset")

    selected_indices = []
    for class_id, indices in sorted(class_indices.items()):
        if len(indices) < shots:
            raise ValueError(
                f"Class {class_id} has {len(indices)} samples; requested {shots}"
            )
        shuffled = sorted(indices)
        rng.shuffle(shuffled)
        selected_indices.extend(shuffled[:shots])

    return torch.utils.data.Subset(dataset, selected_indices)


def build_stage1_param_groups(
    encoder,
    head,
    optim_type,
    lr_backbone,
    lr_classifier,
):
    """Build controlled AdamW or hidden-only Muon parameter groups."""
    if optim_type == "Muon":
        hidden_params, fallback_params = split_dinov3_muon_params(encoder)
        return [
            {
                "params": hidden_params,
                "lr": lr_backbone,
                "is_backbone": True,
            },
            {
                "params": fallback_params,
                "lr": lr_backbone,
                "is_backbone": False,
            },
            {
                "params": list(head.parameters()),
                "lr": lr_classifier,
                "is_backbone": False,
            },
        ]
    if optim_type == "AdamW":
        return [
            {
                "params": list(encoder.parameters()),
                "lr": lr_backbone,
                "is_backbone": False,
            },
            {
                "params": list(head.parameters()),
                "lr": lr_classifier,
                "is_backbone": False,
            },
        ]
    raise ValueError(f"Unsupported optimizer: {optim_type}")


def required_metric_keys():
    """Return the metric contract consumed by the multi-seed runner."""
    return [
        "overall_accuracy",
        "balanced_accuracy",
        "macro_f1",
        "linear_probe_accuracy",
        "linear_probe_balanced_accuracy",
        "linear_probe_macro_f1",
        "stage1_accuracy",
        "stage1_balanced_accuracy",
        "stage1_macro_f1",
    ]


def fit_frozen_linear_probe(train_x, train_y, val_x, val_y):
    """Fit a frozen-feature linear probe and select C on validation data."""
    train_x = np.ascontiguousarray(train_x, dtype=np.float64)
    val_x = np.ascontiguousarray(val_x, dtype=np.float64)
    best_model = None
    best_selection = (-1.0, -1.0, -1.0, 0.0)
    best_val_metrics = None
    best_c = None

    for candidate in LINEAR_PROBE_C_GRID:
        model = LogisticRegression(
            C=candidate,
            solver="lbfgs",
            max_iter=5000,
            tol=1e-6,
            class_weight="balanced",
        )
        model.fit(train_x, train_y)
        predictions = model.predict(val_x)
        val_accuracy = 100.0 * accuracy_score(val_y, predictions)
        val_balanced_accuracy = 100.0 * balanced_accuracy_score(
            val_y,
            predictions,
        )
        val_macro_f1 = 100.0 * f1_score(
            val_y,
            predictions,
            average="macro",
            zero_division=0,
        )
        selection = (
            val_balanced_accuracy,
            val_accuracy,
            val_macro_f1,
            -candidate,
        )
        if selection > best_selection:
            best_model = model
            best_selection = selection
            best_c = candidate
            best_val_metrics = {
                "accuracy": val_accuracy,
                "balanced_accuracy": val_balanced_accuracy,
                "macro_f1": val_macro_f1,
            }

    return best_model, best_c, best_val_metrics


def _autocast_context(device, amp):
    if amp and device.startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def extract_embeddings(encoder, dataloader, device, amp=True):
    """Extract frozen DINOv3 embeddings and labels."""
    encoder.eval()
    features = []
    labels = []

    with torch.no_grad():
        for inputs, targets, _, _ in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            with _autocast_context(device, amp):
                output = encoder(inputs)
            features.append(output.float().cpu().numpy())
            labels.append(targets.numpy())

    if not features:
        raise ValueError("Cannot extract embeddings from an empty DataLoader")
    return np.concatenate(features), np.concatenate(labels)


def evaluate(encoder, head, dataloader, device, amp=True):
    """Evaluate one DINOv3 encoder and classifier head."""
    encoder.eval()
    head.eval()
    num_classes = head.out_features
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    correct = 0
    count = 0

    with torch.no_grad():
        for inputs, labels, _, _ in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()
            with _autocast_context(device, amp):
                logits = head(encoder(inputs))
            predictions = torch.argmax(logits, dim=1)
            correct += torch.sum(predictions == labels).item()
            count += labels.size(0)
            for target, prediction in zip(
                labels.cpu().numpy(),
                predictions.cpu().numpy(),
            ):
                matrix[target, prediction] += 1

    if count == 0:
        raise ValueError("Cannot evaluate an empty DataLoader")
    return 100.0 * correct / count, matrix


def calculate_scores(matrix):
    """Calculate robust long-tail metrics from a row-major confusion matrix."""
    total = int(np.sum(matrix))
    if total == 0:
        raise ValueError("Confusion matrix must contain at least one sample")

    true_counts = np.sum(matrix, axis=1)
    pred_counts = np.sum(matrix, axis=0)
    diagonal = np.diag(matrix)
    recall = np.divide(
        diagonal,
        true_counts,
        out=np.zeros_like(diagonal, dtype=float),
        where=true_counts != 0,
    )
    precision = np.divide(
        diagonal,
        pred_counts,
        out=np.zeros_like(diagonal, dtype=float),
        where=pred_counts != 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(recall, dtype=float),
        where=(precision + recall) != 0,
    )
    return {
        "accuracy": 100.0 * float(np.trace(matrix)) / total,
        "balanced_accuracy": 100.0 * float(np.mean(recall)),
        "macro_f1": 100.0 * float(np.mean(f1)),
        "per_class_recall": recall,
        "per_class_precision": precision,
        "per_class_f1score": f1,
    }


def copy_state_dict(module):
    """Clone one module state dict onto CPU."""
    return {
        key: value.detach().clone().cpu()
        for key, value in module.state_dict().items()
    }


def rand_bbox(size, lam):
    """Generate one CutMix bounding box."""
    width = size[2]
    height = size[3]
    cut_ratio = np.sqrt(1.0 - lam)
    cut_width = int(width * cut_ratio)
    cut_height = int(height * cut_ratio)
    center_x = np.random.randint(width)
    center_y = np.random.randint(height)
    x1 = np.clip(center_x - cut_width // 2, 0, width)
    y1 = np.clip(center_y - cut_height // 2, 0, height)
    x2 = np.clip(center_x + cut_width // 2, 0, width)
    y2 = np.clip(center_y + cut_height // 2, 0, height)
    return x1, y1, x2, y2


def plot_loss_curve(train_losses, val_losses, output_path):
    """Save the Stage-1 train and validation loss plot."""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, "b-o", label="Train Loss")
    plt.plot(epochs, val_losses, "r-x", label="Validation Loss")
    plt.title("DINOv3 Stage 1 Fine-Tuning")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_confusion_matrix(matrix, classes, output_path):
    """Save a dependency-light confusion matrix plot."""
    plt.figure(figsize=(16, 14))
    plt.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar()
    plt.title("DINOv3 Agricultural Recognition Confusion Matrix")
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    positions = np.arange(len(classes))
    plt.xticks(positions, classes, rotation=90, fontsize=8)
    plt.yticks(positions, classes, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def read_classes(train_csv):
    """Read a contiguous class-id mapping from the train split."""
    classes = {}
    with open(train_csv, "r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            class_id = int(row["class_id"])
            label = row["label"]
            previous = classes.setdefault(class_id, label)
            if previous != label:
                raise ValueError(
                    f"Class id {class_id} maps to both {previous!r} and {label!r}"
                )

    if not classes:
        raise ValueError("Training CSV contains no classes")
    expected = list(range(len(classes)))
    actual = sorted(classes)
    if actual != expected:
        raise ValueError(
            f"Class ids must be contiguous from zero: expected {expected}, got {actual}"
        )
    return [classes[class_id] for class_id in expected]


def build_criterion(loss_name, train_targets, num_classes):
    """Build the Stage-1 classification loss."""
    if loss_name == "CE":
        return nn.CrossEntropyLoss()
    if loss_name == "BalancedSoftmax":
        counts = np.bincount(train_targets, minlength=num_classes)
        if np.any(counts == 0):
            raise ValueError("BalancedSoftmax requires every class in train")
        return BalancedSoftmaxLoss(cls_num_list=counts.tolist())
    raise ValueError(f"Unsupported loss: {loss_name}")


def calculate_validation_loss(encoder, head, loader, criterion, device, amp):
    """Calculate average validation loss without updating parameters."""
    encoder.eval()
    head.eval()
    total = 0.0
    batches = 0
    with torch.no_grad():
        for inputs, labels, _, _ in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()
            with _autocast_context(device, amp):
                total += criterion(head(encoder(inputs)), labels).item()
            batches += 1
    if batches == 0:
        raise ValueError("Cannot validate with an empty DataLoader")
    return total / batches


def _record_peak_vram_mb(device):
    if device.startswith("cuda"):
        return float(torch.cuda.max_memory_reserved() / (1024**2))
    return None


def _reset_peak_vram(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _save_checkpoint(path, encoder, head, val_accuracy):
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "head": head.state_dict(),
            "val_accuracy": val_accuracy,
            "model_name": DINO_MODEL_NAME,
        },
        path,
    )


def train_stage1(args, encoder, head, train_loader, val_loader, criterion):
    """Fine-tune the encoder and classifier on the full long-tailed split."""
    groups = build_stage1_param_groups(
        encoder=encoder,
        head=head,
        optim_type=args.optim,
        lr_backbone=args.lr_backbone,
        lr_classifier=args.lr_classifier,
    )
    optimizer, scheduler, _ = set_optimizer(args, groups, train_loader)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=args.amp and args.device.startswith("cuda"),
    )
    best_val_accuracy = -1.0
    best_encoder = None
    best_head = None
    train_losses = []
    val_losses = []
    _reset_peak_vram(args.device)

    for epoch in range(1, args.epochs + 1):
        encoder.train()
        head.train()
        total_loss = 0.0
        for inputs, labels, _, _ in tqdm(
            train_loader,
            desc=f"Stage 1 epoch {epoch}/{args.epochs}",
        ):
            inputs = inputs.to(args.device, non_blocking=True)
            labels = labels.to(args.device, non_blocking=True).long()
            use_cutmix = (
                args.cutmix
                and args.cutmix_beta > 0
                and np.random.rand() < args.mix_prob
            )
            if use_cutmix:
                lam = np.random.beta(args.cutmix_beta, args.cutmix_beta)
                random_indices = torch.randperm(inputs.size(0), device=args.device)
                labels_a = labels
                labels_b = labels[random_indices]
                x1, y1, x2, y2 = rand_bbox(inputs.size(), lam)
                inputs[:, :, x1:x2, y1:y2] = inputs[
                    random_indices,
                    :,
                    x1:x2,
                    y1:y2,
                ]
                lam = 1.0 - (
                    (x2 - x1) * (y2 - y1) / (inputs.size(-1) * inputs.size(-2))
                )

            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(args.device, args.amp):
                logits = head(encoder(inputs))
                if use_cutmix:
                    loss = (
                        lam * criterion(logits, labels_a)
                        + (1.0 - lam) * criterion(logits, labels_b)
                    )
                else:
                    loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)
        val_loss = calculate_validation_loss(
            encoder,
            head,
            val_loader,
            criterion,
            args.device,
            args.amp,
        )
        val_accuracy, _ = evaluate(
            encoder,
            head,
            val_loader,
            args.device,
            args.amp,
        )
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(
            f"Stage 1 epoch {epoch}: train_loss={train_loss:.5f}, "
            f"val_loss={val_loss:.5f}, val_accuracy={val_accuracy:.3f}%"
        )
        if val_accuracy >= best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_encoder = copy_state_dict(encoder)
            best_head = copy_state_dict(head)

    encoder.load_state_dict(best_encoder)
    head.load_state_dict(best_head)
    return {
        "best_val_accuracy": best_val_accuracy,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "peak_vram_mb": _record_peak_vram_mb(args.device),
    }


def train_stage2(args, encoder, stage1_head, balanced_loader, val_loader):
    """Freeze the encoder and retrain only the classifier on balanced data."""
    for parameter in encoder.parameters():
        parameter.requires_grad = False

    head = nn.Linear(
        encoder.num_features,
        stage1_head.out_features,
        bias=False,
    ).to(args.device)
    head.load_state_dict(copy_state_dict(stage1_head))
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=args.stage2_lr,
        betas=(0.9, 0.999),
        weight_decay=args.wd,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        len(balanced_loader) * args.stage2_epochs,
        eta_min=1e-8,
    )
    criterion = nn.CrossEntropyLoss()
    best_val_accuracy = -1.0
    best_head = None
    _reset_peak_vram(args.device)

    for epoch in range(1, args.stage2_epochs + 1):
        encoder.eval()
        head.train()
        for inputs, labels, _, _ in balanced_loader:
            inputs = inputs.to(args.device, non_blocking=True)
            labels = labels.to(args.device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                with _autocast_context(args.device, args.amp):
                    features = encoder(inputs)
            with _autocast_context(args.device, args.amp):
                loss = criterion(head(features), labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

        val_accuracy, _ = evaluate(
            encoder,
            head,
            val_loader,
            args.device,
            args.amp,
        )
        print(
            f"Stage 2 epoch {epoch}/{args.stage2_epochs}: "
            f"val_accuracy={val_accuracy:.3f}%"
        )
        if val_accuracy >= best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_head = copy_state_dict(head)

    head.load_state_dict(best_head)
    return head, {
        "best_val_accuracy": best_val_accuracy,
        "peak_vram_mb": _record_peak_vram_mb(args.device),
    }


def _metrics_from_matrix(matrix):
    metrics = calculate_scores(matrix)
    return {
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1": metrics["macro_f1"],
    }


def _named_per_class(values, classes):
    return {
        classes[index]: float(values[index])
        for index in range(len(classes))
    }


def validate_args(args):
    """Fail fast on configurations that would produce invalid experiments."""
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.stage2_epochs <= 0:
        raise ValueError("--stage2-epochs must be positive")
    if args.bsz <= 0 or args.eval_bsz <= 0:
        raise ValueError("Batch sizes must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if min(args.lr_backbone, args.lr_classifier, args.stage2_lr) <= 0:
        raise ValueError("Learning rates must be positive")
    if args.wd < 0:
        raise ValueError("--wd weight decay must be non-negative")
    if args.shots <= 0:
        raise ValueError("--shots must be positive")
    if not 0.0 <= args.mix_prob <= 1.0:
        raise ValueError("--mix-prob must be within [0, 1]")
    if args.cutmix_beta < 0:
        raise ValueError("--cutmix-beta must be non-negative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")


def parse_args():
    parser = argparse.ArgumentParser(
        description="TLU States DINOv3 two-stage recognition baseline"
    )
    parser.add_argument("--root", default="data/tlu-states")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-csv", default="artifacts/splits/train.csv")
    parser.add_argument("--val-csv", default="artifacts/splits/val.csv")
    parser.add_argument("--test-csv", default="artifacts/splits/test.csv")
    parser.add_argument(
        "--split-metadata",
        default="artifacts/splits/split_metadata.json",
    )
    parser.add_argument(
        "--checkpoint-policy",
        choices=["none", "stage2", "both"],
        default="none",
    )
    parser.add_argument("--allow-existing-output", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--stage2-epochs", type=int, default=10)
    parser.add_argument("--bsz", type=int, default=32)
    parser.add_argument("--eval-bsz", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--optim", choices=["AdamW", "Muon"], default="AdamW")
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--lr-classifier", type=float, default=1e-4)
    parser.add_argument("--stage2-lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--shots", type=int, default=16)
    parser.add_argument(
        "--loss-name",
        choices=["CE", "BalancedSoftmax"],
        default="BalancedSoftmax",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--cutmix",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--cutmix-beta", type=float, default=1.0)
    parser.add_argument("--mix-prob", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    validate_args(args)
    set_seed(args.seed, deterministic=args.deterministic)
    output_dir = ensure_output_dir(
        args.output_dir,
        allow_existing=args.allow_existing_output,
    )
    split_provenance = build_split_provenance(
        args.split_metadata,
        args.train_csv,
        args.val_csv,
        args.test_csv,
    )
    config = vars(args).copy()
    config["model_name"] = DINO_MODEL_NAME
    config["split_provenance"] = split_provenance
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print(f"Loading DINOv3 encoder: {DINO_MODEL_NAME}")
    encoder = create_dinov3_encoder(pretrained=True).to(args.device)
    preprocess = create_dinov3_eval_transform(encoder)
    classes = read_classes(args.train_csv)
    num_classes = len(classes)
    train_dataset = TluStatesDataset(args.root, args.train_csv, preprocess=preprocess)
    val_dataset = TluStatesDataset(args.root, args.val_csv, preprocess=preprocess)
    test_dataset = TluStatesDataset(args.root, args.test_csv, preprocess=preprocess)

    probe_train_loader = DataLoader(
        train_dataset,
        batch_size=args.eval_bsz,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        worker_init_fn=seed_worker,
        generator=create_data_loader_generator(args.seed),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.bsz,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        worker_init_fn=seed_worker,
        generator=create_data_loader_generator(args.seed + 1),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_bsz,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        worker_init_fn=seed_worker,
        generator=create_data_loader_generator(args.seed + 2),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_bsz,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        worker_init_fn=seed_worker,
        generator=create_data_loader_generator(args.seed + 3),
    )
    if len(train_loader) == 0:
        raise ValueError("Stage-1 train loader has zero batches")

    print("\n--- PHASE 0: DINOv3 Frozen Linear Probe ---")
    train_x, train_y = extract_embeddings(
        encoder,
        probe_train_loader,
        args.device,
        args.amp,
    )
    val_x, val_y = extract_embeddings(encoder, val_loader, args.device, args.amp)
    test_x, test_y = extract_embeddings(encoder, test_loader, args.device, args.amp)
    probe_model, probe_c, probe_val_metrics = fit_frozen_linear_probe(
        train_x,
        train_y,
        val_x,
        val_y,
    )
    probe_predictions = probe_model.predict(test_x)
    probe_matrix = confusion_matrix(
        test_y,
        probe_predictions,
        labels=np.arange(num_classes),
    )
    probe_metrics = _metrics_from_matrix(probe_matrix)
    np.savetxt(
        output_dir / "linear_probe_confusion_matrix.csv",
        probe_matrix,
        fmt="%d",
        delimiter=",",
    )
    print(
        f"Frozen probe: accuracy={probe_metrics['accuracy']:.3f}%, "
        f"balanced_accuracy={probe_metrics['balanced_accuracy']:.3f}%, "
        f"macro_f1={probe_metrics['macro_f1']:.3f}%, "
        f"val_balanced_accuracy={probe_val_metrics['balanced_accuracy']:.3f}%, "
        f"C={probe_c}"
    )

    print("\n--- STAGE 1: Full DINOv3 Feature Adaptation ---")
    head = nn.Linear(encoder.num_features, num_classes, bias=False).to(args.device)
    criterion = build_criterion(args.loss_name, train_dataset.targets, num_classes)
    stage1_training = train_stage1(
        args,
        encoder,
        head,
        train_loader,
        val_loader,
        criterion,
    )
    plot_loss_curve(
        stage1_training["train_losses"],
        stage1_training["val_losses"],
        output_dir / "stage1_loss_curve.png",
    )
    if should_save_checkpoint(args.checkpoint_policy, "stage1"):
        _save_checkpoint(
            output_dir / "stage1_model.pth",
            encoder,
            head,
            stage1_training["best_val_accuracy"],
        )
    stage1_accuracy, stage1_matrix = evaluate(
        encoder,
        head,
        test_loader,
        args.device,
        args.amp,
    )
    stage1_metrics = _metrics_from_matrix(stage1_matrix)
    np.savetxt(
        output_dir / "stage1_confusion_matrix.csv",
        stage1_matrix,
        fmt="%d",
        delimiter=",",
    )
    print(
        f"Stage 1: accuracy={stage1_accuracy:.3f}%, "
        f"balanced_accuracy={stage1_metrics['balanced_accuracy']:.3f}%, "
        f"macro_f1={stage1_metrics['macro_f1']:.3f}%"
    )

    print("\n--- STAGE 2: Balanced Classifier Retraining ---")
    balanced_subset = select_balanced_subset(
        train_dataset,
        shots=args.shots,
        seed=args.seed,
    )
    expected_subset_size = args.shots * num_classes
    if len(balanced_subset) != expected_subset_size:
        raise RuntimeError(
            f"Stage-2 subset has {len(balanced_subset)} rows; "
            f"expected {expected_subset_size}"
        )
    balanced_loader = DataLoader(
        balanced_subset,
        batch_size=args.bsz,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        worker_init_fn=seed_worker,
        generator=create_data_loader_generator(args.seed + 4),
    )
    stage2_head, stage2_training = train_stage2(
        args,
        encoder,
        head,
        balanced_loader,
        val_loader,
    )
    if should_save_checkpoint(args.checkpoint_policy, "stage2"):
        _save_checkpoint(
            output_dir / "stage2_model.pth",
            encoder,
            stage2_head,
            stage2_training["best_val_accuracy"],
        )

    _reset_peak_vram(args.device)
    start_time = time.perf_counter()
    final_accuracy, final_matrix = evaluate(
        encoder,
        stage2_head,
        test_loader,
        args.device,
        args.amp,
    )
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - start_time
    inference_latency_ms = 1000.0 * inference_seconds / len(test_dataset)
    inference_peak_vram_mb = _record_peak_vram_mb(args.device)
    final_metrics = calculate_scores(final_matrix)
    np.savetxt(
        output_dir / "confusion_matrix.csv",
        final_matrix,
        fmt="%d",
        delimiter=",",
    )
    plot_confusion_matrix(
        final_matrix,
        classes,
        output_dir / "confusion_matrix.png",
    )

    metrics = {
        "overall_accuracy": final_accuracy,
        "balanced_accuracy": final_metrics["balanced_accuracy"],
        "macro_f1": final_metrics["macro_f1"],
        "linear_probe_accuracy": probe_metrics["accuracy"],
        "linear_probe_balanced_accuracy": probe_metrics["balanced_accuracy"],
        "linear_probe_macro_f1": probe_metrics["macro_f1"],
        "linear_probe_c": probe_c,
        "linear_probe_c_grid": LINEAR_PROBE_C_GRID,
        "linear_probe_class_weight": "balanced",
        "linear_probe_selection_metric": "val_balanced_accuracy",
        "linear_probe_val_accuracy": probe_val_metrics["accuracy"],
        "linear_probe_val_balanced_accuracy": probe_val_metrics[
            "balanced_accuracy"
        ],
        "linear_probe_val_macro_f1": probe_val_metrics["macro_f1"],
        "stage1_accuracy": stage1_accuracy,
        "stage1_balanced_accuracy": stage1_metrics["balanced_accuracy"],
        "stage1_macro_f1": stage1_metrics["macro_f1"],
        "stage1_best_val_accuracy": stage1_training["best_val_accuracy"],
        "stage2_best_val_accuracy": stage2_training["best_val_accuracy"],
        "stage1_peak_vram_mb": stage1_training["peak_vram_mb"],
        "stage2_peak_vram_mb": stage2_training["peak_vram_mb"],
        "inference_latency_ms": inference_latency_ms,
        "inference_latency_scope": "full_test_loader_wall_clock_with_cuda_sync",
        "inference_peak_vram_mb": inference_peak_vram_mb,
        "per_class_recall": _named_per_class(
            final_metrics["per_class_recall"],
            classes,
        ),
        "per_class_precision": _named_per_class(
            final_metrics["per_class_precision"],
            classes,
        ),
        "per_class_f1score": _named_per_class(
            final_metrics["per_class_f1score"],
            classes,
        ),
    }
    missing_metrics = sorted(set(required_metric_keys()) - metrics.keys())
    if missing_metrics:
        raise RuntimeError(f"Missing required metrics: {missing_metrics}")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    print(
        f"Final: accuracy={final_accuracy:.3f}%, "
        f"balanced_accuracy={final_metrics['balanced_accuracy']:.3f}%, "
        f"macro_f1={final_metrics['macro_f1']:.3f}%"
    )
    print(f"Artifacts saved to: {output_dir}")


if __name__ == "__main__":
    main()
