"""SigLIP two-stage agricultural recognition candidate.

Phase 0 evaluates SigLIP prompt-initialized zero-shot recognition. Stage 1
fine-tunes the vision encoder and classifier on the full long-tailed train
split. Stage 2 freezes the adapted vision encoder and retrains only the
classifier on a balanced few-shot subset.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from datasets.tlu_states_dataset import TluStatesDataset
from experiments.clip_baseline_2stage import (
    build_prediction_row,
    save_prediction_rows,
)
from experiments.dinov3_baseline_2stage import (
    _autocast_context,
    _named_per_class,
    _record_peak_vram_mb,
    _reset_peak_vram,
    build_criterion,
    build_split_provenance,
    calculate_scores,
    copy_state_dict,
    create_data_loader_generator,
    ensure_output_dir,
    rand_bbox,
    read_classes,
    seed_worker,
    select_balanced_subset,
    set_seed,
    should_save_checkpoint,
)
from utils.extras import str2bool
from utils.optimizers import set_optimizer
from utils.sigclip import (
    SIGCLIP_MODEL_NAME,
    SIGCLIP_PROMPT_TEMPLATE,
    extract_sigclip_text_weights,
    load_pretrained_sigclip,
    lock_sigclip_text_tower,
    split_sigclip_muon_params,
)


plt.switch_backend("agg")


def required_metric_keys():
    """Return the metric contract consumed by the multi-seed runner."""
    return [
        "overall_accuracy",
        "balanced_accuracy",
        "macro_f1",
        "zero_shot_accuracy",
        "zero_shot_balanced_accuracy",
        "zero_shot_macro_f1",
        "stage1_raw_accuracy",
        "stage1_raw_balanced_accuracy",
        "stage1_raw_macro_f1",
        "stage1_postprocess_accuracy",
        "stage1_postprocess_balanced_accuracy",
        "stage1_postprocess_macro_f1",
        "stage1_accuracy",
        "stage1_balanced_accuracy",
        "stage1_macro_f1",
    ]


def build_stage1_param_groups(
    encoder,
    head,
    optim_type,
    lr_backbone,
    lr_classifier,
):
    """Build AdamW or conservative vision-transformer Muon parameter groups."""
    trainable_encoder_params = [
        parameter
        for parameter in encoder.parameters()
        if parameter.requires_grad
    ]
    if optim_type == "AdamW":
        return [
            {
                "params": trainable_encoder_params,
                "lr": lr_backbone,
                "is_backbone": False,
            },
            {
                "params": list(head.parameters()),
                "lr": lr_classifier,
                "is_backbone": False,
            },
        ]
    if optim_type == "Muon":
        muon_params, fallback_params = split_sigclip_muon_params(encoder)
        return [
            {
                "params": muon_params,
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
    raise ValueError(f"Unsupported optimizer: {optim_type}")


def build_text_initialized_head(encoder, classes, tokenizer, args):
    """Initialize the classifier from normalized SigLIP text embeddings."""
    weights = extract_sigclip_text_weights(
        encoder=encoder,
        classes=classes,
        tokenizer=tokenizer,
        device=args.device,
        prompt_template=args.prompt_template,
    )
    head = nn.Linear(weights.shape[1], weights.shape[0], bias=False).to(args.device)
    with torch.no_grad():
        head.weight.copy_(weights)
    return head, weights.detach().clone()


def evaluate(encoder, head, dataloader, device, amp=True):
    """Evaluate one SigLIP encoder and classifier head."""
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


def collect_prediction_rows(encoder, head, dataset, dataloader, classes, device, amp=True, top_k=3):
    """Collect per-image top-k predictions from a non-shuffled test loader."""
    encoder.eval()
    head.eval()
    effective_top_k = min(int(top_k), len(classes))
    rows = []
    sample_offset = 0

    with torch.no_grad():
        for inputs, labels, _, _ in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()
            with _autocast_context(device, amp):
                logits = head(encoder(inputs))
            probabilities = torch.softmax(logits.float(), dim=1)
            top_probs, top_ids = torch.topk(probabilities, k=effective_top_k, dim=1)
            for row_index, true_id in enumerate(labels.cpu().tolist()):
                rows.append(
                    build_prediction_row(
                        sample=dataset.samples[sample_offset + row_index],
                        true_id=true_id,
                        pred_ids=top_ids[row_index].cpu().tolist(),
                        pred_probs=top_probs[row_index].cpu().tolist(),
                        classes_list=classes,
                    )
                )
            sample_offset += labels.size(0)

    if len(rows) != len(dataset):
        raise RuntimeError(f"Collected {len(rows)} rows for {len(dataset)} samples")
    return rows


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


def plot_loss_curve(train_losses, val_losses, output_path):
    """Save the Stage-1 train and validation loss plot."""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, "b-o", label="Train Loss")
    plt.plot(epochs, val_losses, "r-x", label="Validation Loss")
    plt.title("SigCLIP Stage 1 Fine-Tuning")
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
    plt.title("SigCLIP Agricultural Recognition Confusion Matrix")
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    positions = np.arange(len(classes))
    plt.xticks(positions, classes, rotation=90, fontsize=8)
    plt.yticks(positions, classes, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def apply_wise_ft(encoder, head, initial_encoder_state, initial_head_weight, alpha):
    """Interpolate zero-shot and Stage-1 weights following WiSE-FT."""
    stage1_encoder_state = copy_state_dict(encoder)
    ensembled_encoder_state = {
        key: (1.0 - alpha) * initial_encoder_state[key] + alpha * stage1_encoder_state[key]
        for key in initial_encoder_state
    }
    encoder.load_state_dict(ensembled_encoder_state)
    with torch.no_grad():
        head.weight.copy_((1.0 - alpha) * initial_head_weight + alpha * head.weight.data)


def apply_tau_normalization(head, tau):
    """Apply tau normalization to class weight norms."""
    with torch.no_grad():
        head.weight.data /= torch.pow(
            head.weight.data.norm(dim=-1, keepdim=True).clamp_min(1e-12),
            tau,
        )


def _save_checkpoint(path, encoder, head, val_accuracy, model_name):
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "head": head.state_dict(),
            "val_accuracy": val_accuracy,
            "model_name": model_name,
        },
        path,
    )


def train_stage1(args, encoder, head, train_loader, val_loader, criterion):
    """Fine-tune the SigLIP vision encoder and classifier."""
    for parameter in encoder.parameters():
        parameter.requires_grad = True
    lock_sigclip_text_tower(encoder)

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
        val_accuracy, _ = evaluate(encoder, head, val_loader, args.device, args.amp)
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
    """Freeze SigLIP vision features and retrain a balanced classifier head."""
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

        val_accuracy, _ = evaluate(encoder, head, val_loader, args.device, args.amp)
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
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must be within [0, 1]")
    if args.tau < 0:
        raise ValueError("--tau must be non-negative")
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")


def parse_args():
    parser = argparse.ArgumentParser(
        description="TLU States SigCLIP two-stage recognition candidate"
    )
    parser.add_argument("--root", default="data/tlu-states")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-csv", default="artifacts/splits/train.csv")
    parser.add_argument("--val-csv", default="artifacts/splits/val.csv")
    parser.add_argument("--test-csv", default="artifacts/splits/test.csv")
    parser.add_argument("--split-metadata", default="artifacts/splits/split_metadata.json")
    parser.add_argument(
        "--checkpoint-policy",
        choices=["none", "stage2", "both"],
        default="both",
    )
    parser.add_argument("--allow-existing-output", action="store_true")
    parser.add_argument("--model-name", default=SIGCLIP_MODEL_NAME)
    parser.add_argument("--local-files-only", type=str2bool, default=False)
    parser.add_argument("--prompt-template", default=SIGCLIP_PROMPT_TEMPLATE)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--stage2-epochs", type=int, default=10)
    parser.add_argument("--bsz", type=int, default=16)
    parser.add_argument("--eval-bsz", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--optim", choices=["AdamW", "Muon"], default="AdamW")
    parser.add_argument("--lr-backbone", type=float, default=1e-6)
    parser.add_argument("--lr-classifier", type=float, default=1e-4)
    parser.add_argument("--stage2-lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--shots", type=int, default=16)
    parser.add_argument(
        "--loss-name",
        choices=["CE", "BalancedSoftmax"],
        default="BalancedSoftmax",
    )
    parser.add_argument("--cutmix", type=str2bool, default=True)
    parser.add_argument("--cutmix-beta", type=float, default=1.0)
    parser.add_argument("--mix-prob", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--tau", type=float, default=0.6)
    parser.add_argument("--no-wsft", action="store_true")
    parser.add_argument("--no-tau", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", type=str2bool, default=True)
    parser.add_argument("--deterministic", type=str2bool, default=True)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    validate_args(args)
    set_seed(args.seed, deterministic=args.deterministic)
    output_dir = ensure_output_dir(
        args.output_dir,
        allow_existing=args.allow_existing_output,
    )

    config = vars(args).copy()
    config["split_provenance"] = build_split_provenance(
        split_metadata_path=args.split_metadata,
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        test_csv=args.test_csv,
    )
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print(f"Loading SigCLIP model: {args.model_name}")
    encoder, preprocess, tokenizer = load_pretrained_sigclip(
        model_name=args.model_name,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    lock_sigclip_text_tower(encoder)
    classes = read_classes(args.train_csv)
    num_classes = len(classes)
    print(f"Dataset has {num_classes} classes.")

    head, zeroshot_head_weight = build_text_initialized_head(
        encoder,
        classes,
        tokenizer,
        args,
    )
    zeroshot_encoder_state = copy_state_dict(encoder)

    train_dataset = TluStatesDataset(args.root, args.train_csv, preprocess=preprocess)
    val_dataset = TluStatesDataset(args.root, args.val_csv, preprocess=preprocess)
    test_dataset = TluStatesDataset(args.root, args.test_csv, preprocess=preprocess)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.bsz,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        worker_init_fn=seed_worker,
        generator=create_data_loader_generator(args.seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_bsz,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        worker_init_fn=seed_worker,
        generator=create_data_loader_generator(args.seed + 1),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_bsz,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        worker_init_fn=seed_worker,
        generator=create_data_loader_generator(args.seed + 2),
    )

    print("\n--- PHASE 0: SigCLIP Zero-Shot Baseline ---")
    zero_shot_accuracy, zero_shot_matrix = evaluate(
        encoder,
        head,
        test_loader,
        args.device,
        args.amp,
    )
    zero_shot_metrics = calculate_scores(zero_shot_matrix)
    print(
        f"Zero-shot: accuracy={zero_shot_accuracy:.3f}%, "
        f"balanced_accuracy={zero_shot_metrics['balanced_accuracy']:.3f}%, "
        f"macro_f1={zero_shot_metrics['macro_f1']:.3f}%"
    )

    criterion = build_criterion(args.loss_name, train_dataset.targets, num_classes)
    print("\n--- STAGE 1: SigCLIP Vision Adaptation ---")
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

    stage1_raw_accuracy, stage1_raw_matrix = evaluate(
        encoder,
        head,
        test_loader,
        args.device,
        args.amp,
    )
    stage1_raw_metrics = calculate_scores(stage1_raw_matrix)
    np.savetxt(
        output_dir / "stage1_raw_confusion_matrix.csv",
        stage1_raw_matrix,
        fmt="%d",
        delimiter=",",
    )

    if not args.no_wsft:
        apply_wise_ft(
            encoder=encoder,
            head=head,
            initial_encoder_state=zeroshot_encoder_state,
            initial_head_weight=zeroshot_head_weight,
            alpha=args.alpha,
        )
    if not args.no_tau and args.tau > 0:
        apply_tau_normalization(head, args.tau)

    stage1_accuracy, stage1_matrix = evaluate(
        encoder,
        head,
        test_loader,
        args.device,
        args.amp,
    )
    stage1_metrics = calculate_scores(stage1_matrix)
    np.savetxt(
        output_dir / "stage1_postprocess_confusion_matrix.csv",
        stage1_matrix,
        fmt="%d",
        delimiter=",",
    )
    if should_save_checkpoint(args.checkpoint_policy, "stage1"):
        _save_checkpoint(
            output_dir / "stage1_model.pth",
            encoder,
            head,
            stage1_training["best_val_accuracy"],
            args.model_name,
        )

    print("\n--- STAGE 2: Balanced Frozen-Encoder Probe ---")
    balanced_subset = select_balanced_subset(
        train_dataset,
        shots=args.shots,
        seed=args.seed,
    )
    balanced_loader = DataLoader(
        balanced_subset,
        batch_size=args.bsz,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        worker_init_fn=seed_worker,
        generator=create_data_loader_generator(args.seed + 3),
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
            args.model_name,
        )

    print("\n--- FINAL: Test Evaluation ---")
    _reset_peak_vram(args.device)
    start_time = time.time()
    final_accuracy, final_matrix = evaluate(
        encoder,
        stage2_head,
        test_loader,
        args.device,
        args.amp,
    )
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    latency = 1000.0 * (time.time() - start_time) / len(test_dataset)
    peak_vram_mb = _record_peak_vram_mb(args.device)
    final_metrics = calculate_scores(final_matrix)

    np.savetxt(output_dir / "confusion_matrix.csv", final_matrix, fmt="%d", delimiter=",")
    plot_confusion_matrix(final_matrix, classes, output_dir / "confusion_matrix.png")

    save_metrics = {
        "overall_accuracy": final_accuracy,
        "balanced_accuracy": final_metrics["balanced_accuracy"],
        "macro_f1": final_metrics["macro_f1"],
        "inference_latency_ms": latency,
        "inference_latency_scope": "full_test_loader_wall_clock_with_cuda_sync",
        "inference_peak_vram_mb": peak_vram_mb,
        "zero_shot_accuracy": zero_shot_accuracy,
        "zero_shot_balanced_accuracy": zero_shot_metrics["balanced_accuracy"],
        "zero_shot_macro_f1": zero_shot_metrics["macro_f1"],
        "stage1_raw_accuracy": stage1_raw_accuracy,
        "stage1_raw_balanced_accuracy": stage1_raw_metrics["balanced_accuracy"],
        "stage1_raw_macro_f1": stage1_raw_metrics["macro_f1"],
        "stage1_postprocess_accuracy": stage1_accuracy,
        "stage1_postprocess_balanced_accuracy": stage1_metrics["balanced_accuracy"],
        "stage1_postprocess_macro_f1": stage1_metrics["macro_f1"],
        "stage1_accuracy": stage1_accuracy,
        "stage1_balanced_accuracy": stage1_metrics["balanced_accuracy"],
        "stage1_macro_f1": stage1_metrics["macro_f1"],
        "stage1_best_val_accuracy": stage1_training["best_val_accuracy"],
        "stage2_best_val_accuracy": stage2_training["best_val_accuracy"],
        "stage1_peak_vram_mb": stage1_training["peak_vram_mb"],
        "stage2_peak_vram_mb": stage2_training["peak_vram_mb"],
        "per_class_recall": _named_per_class(final_metrics["per_class_recall"], classes),
        "per_class_precision": _named_per_class(final_metrics["per_class_precision"], classes),
        "per_class_f1score": _named_per_class(final_metrics["per_class_f1score"], classes),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(save_metrics, indent=2),
        encoding="utf-8",
    )

    if args.save_predictions:
        prediction_rows = collect_prediction_rows(
            encoder=encoder,
            head=stage2_head,
            dataset=test_dataset,
            dataloader=test_loader,
            classes=classes,
            device=args.device,
            amp=args.amp,
            top_k=args.top_k,
        )
        save_prediction_rows(prediction_rows, output_dir / "predictions_test.csv")

    print(
        f"Final: accuracy={final_accuracy:.3f}%, "
        f"balanced_accuracy={final_metrics['balanced_accuracy']:.3f}%, "
        f"macro_f1={final_metrics['macro_f1']:.3f}%"
    )


if __name__ == "__main__":
    main()
