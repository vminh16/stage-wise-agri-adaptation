# DINOv3 Paper-v1 Runbook

Ngày tạo: 2026-06-02

## Phạm vi

Pipeline DINOv3 gồm:

1. frozen linear probe;
2. Stage 1 full fine-tuning trên train split mất cân bằng;
3. Stage 2 frozen-encoder classifier retraining trên `16-shot x 24 classes`;
4. so sánh AdamW và Muon hidden-only ở Stage 1.

Không dùng retrieval, CLIP text prompts, WiSE-FT hoặc tau normalization.

## Điều kiện môi trường

```powershell
conda activate swat
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
```

Pipeline bật deterministic algorithms và chỉ dùng math backend cho scaled
dot-product attention. Cấu hình này ưu tiên khả năng tái lập; peak VRAM smoke
với batch size `32` vẫn nằm dưới giới hạn RTX 2050 `4 GiB`.

## Smoke test

```powershell
python experiments\dinov3_baseline_2stage.py `
  --output-dir artifacts\results\paper_v1_dinov3_adamw_smoke `
  --optim AdamW `
  --epochs 1 `
  --stage2-epochs 1 `
  --bsz 32 `
  --checkpoint-policy none

python experiments\dinov3_baseline_2stage.py `
  --output-dir artifacts\results\paper_v1_dinov3_muon_smoke `
  --optim Muon `
  --epochs 1 `
  --stage2-epochs 1 `
  --bsz 32 `
  --checkpoint-policy none
```

## Full default experiment

File Bash:

```text
scripts/run_dinov3_default_experiments.sh
```

Trên Git Bash:

```bash
PYTHON_BIN="/c/Users/USER/anaconda3/envs/swat/python.exe" \
  bash scripts/run_dinov3_default_experiments.sh
```

Script chạy tuần tự:

1. DINOv3 ViT-S/16 AdamW, seeds `42..46`;
2. DINOv3 ViT-S/16 Muon hidden-only, seeds `42..46`.

## Locked hyperparameter config

Ngày khóa cấu hình: 2026-06-03

Mục tiêu của cấu hình này là giữ frozen DINOv3 probe làm baseline mạnh và chỉ
đánh giá fine-tuning như một adaptation arm có kiểm soát. Do frozen probe đã
mạnh, Stage 1 dùng learning rate backbone rất nhỏ để giảm rủi ro phá pretrained
representation.

| Thành phần | Giá trị |
| --- | --- |
| Backbone | `vit_small_patch16_dinov3.lvd1689m` |
| Preprocess | model-native `timm`, `256 x 256` |
| Phase 0 probe | LogisticRegression, `class_weight="balanced"` |
| Probe C grid | `0.01, 0.0316, 0.1, 0.316, 1, 3.162, 10, 31.62, 100` |
| Probe selection | validation balanced accuracy |
| Stage 1 epochs | `5` |
| Stage 1 loss | `BalancedSoftmax` |
| Stage 1 CutMix | off |
| Batch size | `32` |
| Eval batch size | `64` |
| AdamW backbone LR | `1e-6` |
| Muon hidden-only backbone LR | `1e-6` |
| Classifier LR | `1e-3` |
| Stage 2 shots | `16` per class |
| Stage 2 epochs | `20` |
| Stage 2 optimizer | AdamW |
| Stage 2 LR | `1e-3` |
| Weight decay | `1e-2` |
| Seeds | `42, 43, 44, 45, 46` |
| Primary metrics | balanced accuracy, macro-F1 |

Artifact roots:

```text
artifacts/results/paper_v1_dinov3_vits16_adamw_locked_5seed
artifacts/results/paper_v1_dinov3_vits16_muon_locked_5seed
```

Runner từ chối ghi đè thư mục đã có artifact. Đổi tên thư mục output hoặc dùng
`--resume` qua lệnh trực tiếp nếu cần tiếp tục một batch đã xác minh provenance.

## Lưu ý khoa học

Đây là cấu hình locked đầu tiên để chạy full five-seed DINOv3. Không diễn giải
Stage 1 / Stage 2 là phương pháp tốt hơn frozen probe nếu metric của chúng không
vượt frozen probe một cách ổn định. Nếu Stage 1 thấp hơn probe, báo cáo nó như
ablation/adaptation negative result thay vì ép thành proposed method.
