# Tái Lập Thực Nghiệm HAM10000 — Deep Ensemble vs LoRA Ensemble

> [!NOTE]
> Tài liệu này tổng hợp toàn bộ cấu hình từ các file JSON trong `experiment_settings/HAM10000/` để phục vụ tái lập thực nghiệm so sánh **Deep Ensemble** (Explicit Ensemble theo thuật ngữ bài báo) và **LoRA Ensemble**.

---

## 1. Tổng Quan Tập Dữ Liệu HAM10000

| Thuộc tính | Giá trị |
|-----------|---------|
| Tên dataset | HAM10000 (Human Against Machine with 10000 training images) |
| Nhiệm vụ | Phân loại tổn thương da (skin lesion classification) |
| Số lớp | **7** (nevi, melanoma, BCC, BKL, DF, VASC, AKsec) |
| Kích thước gốc | 450 × 600 pixel |
| Kích thước đầu vào model | **224 × 224** pixel (resize) |
| Đặc điểm quan trọng | **Mất cân bằng lớp nặng** (imbalanced classes) |

### Normalization Parameters (tính trên tập HAM10000)
```python
channel_mean = [194.7913, 139.3656, 145.6066]   # RGB pixel values (0-255 scale)
channel_std  = [36.0171,  38.9144,  43.3594]
```

> [!WARNING]
> Các giá trị mean/std này **ở thang đo 0–255** (không phải 0–1). Cần chia cho 255 nếu dùng với `torchvision.transforms.Normalize`.

---

## 2. Cấu Hình Chung (Shared Hyperparameters)

Các hyperparameter **giống nhau** cho cả hai phương pháp:

| Tham số | Giá trị | Ghi chú |
|---------|---------|---------|
| **Backbone** | ViT-Base-32 | ImageNet-1k pretrained |
| **Optimizer** | AdamW | β₁=0.9, β₂=0.999 |
| **Learning Rate** | `1e-4` | base lr |
| **Weight Decay** | `0.0` | Không dùng regularization |
| **Batch Size (train)** | `32` | |
| **Batch Size (eval)** | `128` | |
| **Max Epochs** | `65` | |
| **Max Steps** | `16,315` | Dừng theo số bước |
| **LR Schedule** | Cosine decay | |
| **Warmup Steps** | `500` | Linear warmup từ 0 → lr |
| **Gradient Clip** | `1.0` | max norm |
| **Random Seed** | `42` | |
| **AMP (Mixed Precision)** | `False` | Không dùng FP16 |
| **Early Stopping** | `False` | |

### Data Augmentation

| Phase | Augmentations |
|-------|--------------|
| **Training** | `flip` → `rotate` → `standardize` |
| **Evaluation** | `standardize` |

---

## 3. Xử Lý Mất Cân Bằng Lớp — Class Weighting

HAM10000 bị mất cân bằng lớp nặng. Cả hai phương pháp đều dùng **Effective Number of Samples (ENS)** weighting:

$$w_i = \frac{1 - \beta}{1 - \beta^{n_i}}$$

Trong đó $n_i$ là số mẫu của lớp $i$ trong tập train.

| Tham số | Giá trị |
|---------|---------|
| `class_weights` | `"ENS"` |
| `ENS_beta` | **`0.9991`** |

### Kết Quả Ablation — Chọn Beta Tối Ưu

Tác giả đã thử nghiệm toàn bộ các phương án sau trước khi chốt `β=0.9991`:

| Phương pháp | Tham số |
|------------|---------|
| Inverse Number of Samples (INS) | — |
| Inverse Square Root of N (ISNS) | — |
| Uniform weights | — |
| ENS | β = 0.9, 0.99, 0.995, 0.997, 0.999 |
| **ENS** | **β = 0.9991 ✅ (chọn làm final)** |
| ENS | β = 0.9993, 0.9999 |

---

## 4. Cấu Hình Từng Phương Pháp

### 4.1 LoRA Ensemble (Final Config)

| Tham số | Giá trị |
|---------|---------|
| **Số lần chạy độc lập** | **5** (mỗi lần = 1 member) |
| **LoRA Rank** | **`4`** |
| **Khởi tạo ma trận A** | Xavier Uniform, **gain = 10** |
| **Khởi tạo ma trận B** | Zeros |
| **Vị trí áp dụng LoRA** | Q, K, V, Out projection của mỗi attention layer |
| **Backbone** | Frozen (không update) |
| **Eval Batch Size** | `128` (thông thường), `1` (khi tính NLL/Brier) |

```json
{
  "model_settings":    { "ViT_config": "base", "ViT_patch_size": 32 },
  "LoRA_settings":     { "rank": 4, "weight_init": "xavier_uniform", "xavier_gain": 10 },
  "data_settings":     { "num_classes": 7, "input_size": [224,224],
                         "channel_mean": [194.7913, 139.3656, 145.6066],
                         "channel_std":  [36.0171,  38.9144,  43.3594] },
  "training_settings": { "max_epochs": 65, "max_steps": 16315,
                         "steps_lr_warmup": 500, "class_weights": "ENS",
                         "ENS_beta": 0.9991, "optimizer": "AdamW",
                         "learning_rate": 0.0001, "weight_decay": 0.0,
                         "lr_schedule": "cosine", "gradient_clip": 1.0,
                         "training_batch_size": 32,
                         "training_augmentation": ["flip", "rotate", "standardize"] },
  "evaluation_settings": { "evaluation_batch_size": 128,
                            "evalution_augmentation": ["standardize"] }
}
```

> [!IMPORTANT]
> **LoRA Rank cho HAM10000 là `4`** — khác với CIFAR-100 (rank=8).

---

### 4.2 Deep Ensemble / Explicit Ensemble (Final Config)

| Tham số | Giá trị |
|---------|---------|
| **Số lần chạy độc lập** | **5** (mỗi lần = 1 member) |
| **LoRA Settings** | **Không có** — full fine-tune toàn bộ backbone |
| **Khởi tạo backbone** | Shared pretrained ViT-Base-32 weights |
| **Khởi tạo Classification Head** | PyTorch default (Kaiming Uniform) — độc lập mỗi lần |
| **Eval Batch Size** | `128` (thông thường), `1` (khi tính NLL/Brier) |

```json
{
  "model_settings":    { "ViT_config": "base", "ViT_patch_size": 32 },
  "data_settings":     { "num_classes": 7, "input_size": [224,224],
                         "channel_mean": [194.7913, 139.3656, 145.6066],
                         "channel_std":  [36.0171,  38.9144,  43.3594] },
  "training_settings": { "max_epochs": 65, "max_steps": 16315,
                         "steps_lr_warmup": 500, "class_weights": "ENS",
                         "ENS_beta": 0.9991, "optimizer": "AdamW",
                         "learning_rate": 0.0001, "weight_decay": 0.0,
                         "lr_schedule": "cosine", "gradient_clip": 1.0,
                         "training_batch_size": 32,
                         "training_augmentation": ["flip", "rotate", "standardize"] },
  "evaluation_settings": { "evaluation_batch_size": 128,
                            "evalution_augmentation": ["standardize"] }
}
```

---

## 5. So Sánh Trực Tiếp Hai Phương Pháp

| Tham số | Deep Ensemble | LoRA Ensemble |
|---------|------------------|---------------|
| **Backbone update** | ✅ Full fine-tune | ❌ Frozen |
| **LoRA adapters** | ❌ Không có | ✅ Rank=4, Gain=10 |
| **Bộ nhớ GPU** | Lớn (N bản backbone riêng) | Nhỏ (1 backbone dùng chung) |
| **Tham số trainable/member** | Toàn bộ ViT-B/32 (~86M) | Chỉ LoRA adapters (~nhỏ hơn nhiều) |
| **Nguồn đa dạng** | Random head init + mini-batch stochasticity | LoRA init (xavier gain=10) tạo "intruder dimensions" |
| **Class weights** | ENS β=0.9991 | ENS β=0.9991 |
| **Số lần chạy** | 5 | 5 |

---

## 6. Ablation Studies Đã Thực Hiện

### 6.1 Rank Sensitivity (`rank_sensitivity/`)

Tác giả thử 6 mức rank để chọn rank tối ưu (với `gain=1`, `max_steps=25000`):

| Rank | Ghi chú |
|------|---------|
| 1 | Năng lực biểu diễn rất thấp |
| 2 | |
| 4 | |
| 8 | |
| 16 | |
| 32 | Chi phí tính toán cao |

> **Kết quả**: Rank=4 được chọn cho HAM10000 (cân bằng tốt nhất).

### 6.2 Accuracy–Calibration Tradeoff (`accuracy_calibration_tradeoff/`)

| Rank | Hành vi |
|------|---------|
| 2 | Better calibration, lower accuracy |
| 4 | Balanced ✅ |
| 8 | Better accuracy, worse calibration |
| 16 | High accuracy, overconfident |

### 6.3 Weight Decay Tests (`weight_decay_tests/`)

| Weight Decay | Kết quả |
|-------------|---------|
| 0.1 | Regularization quá mạnh |
| 0.01 | |
| 0.001 | |
| 0.0001 | |
| **0.0** | ✅ **Chọn làm final** |

---

## 7. Checklist Tái Lập Thực Nghiệm

### Bước 1: Chuẩn Bị Dataset
- [ ] Tải HAM10000 từ Kaggle hoặc ISIC Archive
- [ ] Chia train/val/test (stratified split để giữ tỉ lệ lớp)
- [ ] Đếm số mẫu mỗi lớp $n_i$ trong tập train

### Bước 2: Tính ENS Class Weights
```python
import torch

def compute_ens_weights(samples_per_class, beta=0.9991):
    weights = [(1 - beta) / (1 - beta ** n) for n in samples_per_class]
    weights = torch.tensor(weights, dtype=torch.float32)
    # Normalize để weights tổng = num_classes
    weights = weights / weights.sum() * len(weights)
    return weights

# Ví dụ HAM10000 (approximate):
# nv=6705, mel=1113, bkl=1099, bcc=514, akiec=327, vasc=142, df=115
samples = [6705, 1113, 1099, 514, 327, 142, 115]
class_weights = compute_ens_weights(samples)
criterion = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))
```

### Bước 3: Chuẩn Bị Model

**Với Deep Ensemble (Explicit Ensemble):**
```python
# 5 lần train độc lập, mỗi lần full fine-tune toàn bộ ViT-B/32
# Mỗi member có bộ trọng số riêng hoàn toàn
model = vit_b_32(weights=ViT_B_32_Weights.IMAGENET1K_V1)
model.heads.head = nn.Linear(768, 7)  # default PyTorch init
```

**Với LoRA Ensemble:**
```python
# 1 backbone frozen + 5 bộ LoRA adapters độc lập (rank=4, gain=10)
# LoRA chỉ áp dụng cho Q/K/V/Out của attention layers
backbone = vit_b_32(weights=ViT_B_32_Weights.IMAGENET1K_V1)
for param in backbone.parameters():
    param.requires_grad = False
# Thêm LoRA adapters với rank=4, xavier_gain=10
```

### Bước 4: Training (cho cả hai phương pháp)
- [ ] Optimizer: `AdamW(lr=1e-4, weight_decay=0.0, betas=(0.9, 0.999))`
- [ ] LR: Linear warmup 500 steps → Cosine decay → kết thúc tại step 16,315
- [ ] Batch size: 32 (train), 128 (eval)
- [ ] Gradient clipping: `max_norm=1.0`
- [ ] Train **5 lần** với 5 random seeds khác nhau
- [ ] Augmentation training: `flip + rotate + standardize`

### Bước 5: Evaluation & Ensemble
- [ ] Ensemble predictions từ 5 members (average softmax)
- [ ] Metrics: Accuracy, Balanced Accuracy, F1-macro, ECE
- [ ] NLL & Brier Score: chạy riêng với `eval_batch_size=1`

---

## 8. So Sánh CIFAR-100 vs HAM10000

| Tham số | CIFAR-100 | HAM10000 |
|---------|-----------|----------|
| Số lớp | 100 | **7** |
| Max Epochs | 16 | **65** |
| Max Steps | ~25,000 | **16,315** |
| Warmup Steps | 500 | **500** |
| LoRA Rank | **8** | **4** |
| Xavier Gain | 10 | **10** |
| Class Weights | Uniform | **ENS β=0.9991** |
| AMP | True | **False** |
| N members | 16 | **5** |
