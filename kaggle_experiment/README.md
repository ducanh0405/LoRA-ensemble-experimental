# LoRA-Ensemble — Kaggle Experiment

## Mô tả

Notebook thực nghiệm **LoRA-Ensemble** trên CIFAR-100, port từ code gốc của tác giả tại ETH Zürich, dựa trên paper TMLR 2026.

**Paper**: Mühlematter et al., *LoRA-Ensemble: Efficient Uncertainty Modelling for Self-Attention Networks*, TMLR 2026  
**ArXiv**: https://arxiv.org/abs/2405.14438

---

## Hướng dẫn chạy trên Kaggle

### Bước 1: Upload notebook
1. Truy cập https://www.kaggle.com/notebooks
2. Click **"New Notebook"**
3. Upload file `lora_ensemble_cifar100_experiment.ipynb`

### Bước 2: Cấu hình GPU
- Menu phải → **Accelerator: GPU T4 x2** (hoặc P100)
- **Internet: On** (để download CIFAR-100 và pretrained ViT)
- Session type: **Persistent**

### Bước 3: Run All
- Click **"Run All"**
- Ước tính thời gian chạy: **3-5 giờ** (T4 GPU)

---

## Cấu trúc Notebook

| Cell | Nội dung | Nguồn |
|------|----------|-------|
| 1 | Setup & Install | - |
| 2 | Imports & Config | - |
| 3A | LoRA, EnsembleLoRA | `models/lora.py` |
| 3B | VisionTransformer, EnsembleHead | `models/vision_transformer.py` |
| 3C | LoRAEnsemble | `models/lora_ensemble.py` |
| 3D | MCDropoutEnsemble, ExplicitEnsemble | `models/mc_dropout.py` |
| 4 | CIFAR-100 DataLoader | `data/project_data_loader.py` |
| 5 | ECE, NLL, Brier Score | `utils_uncertainty.py` |
| 6 | Training Engine | `model_training_evaluation/train_evaluate.py` |
| 7 | Config (từ CIFAR100_settings_LoRA1.json) | `experiment_settings/` |
| 8 | EXP-1: Single ViT | - |
| 9 | EXP-2: Single LoRA | - |
| 10 | EXP-3: MC Dropout (4m) | - |
| 11 | EXP-4: LoRA-Ensemble (4m) ← Main | - |
| 12 | EXP-5: LoRA-Ensemble (8m) | - |
| 13 | EXP-6: Explicit Ensemble (4m) | - |
| 14 | Rank Sensitivity (Appendix C) | - |
| 15 | Visualization & Results | - |

---

## Experiments

| # | Method | Members | Paper Acc | Paper ECE |
|---|--------|---------|-----------|-----------|
| 1 | Single ViT | 1 | 76.6% | 0.145 |
| 2 | Single LoRA | 1 | 79.6% | **0.014** |
| 3 | MC Dropout | 4 | 77.1% | 0.055 |
| 4 | **LoRA-Ensemble** | **4** | ~81% | ~0.040 |
| 5 | **LoRA-Ensemble** | **8** | ~82% | ~0.037 |
| 6 | Explicit Ensemble | 4 | ~79% | ~0.104 |

*Paper results are for 16 members, 16 epochs. Our experiments use 4-8 members, 8 epochs.*

---

## Hyperparameters (từ CIFAR100_settings_LoRA1.json)

```json
{
  "LoRA_settings": {
    "rank": 8,
    "weight_init": "xavier_uniform",
    "xavier_gain": 10
  },
  "training_settings": {
    "max_epochs": 16,
    "learning_rate": 0.0001,
    "optimizer": "AdamW",
    "lr_schedule": "cosine",
    "steps_lr_warmup": 500,
    "gradient_clip": 1.0,
    "training_batch_size": 32
  }
}
```

---

## Output Files

Sau khi chạy xong, các file sau được tạo trong `/kaggle/working/`:

| File | Nội dung |
|------|----------|
| `results_summary.csv` | Bảng kết quả tất cả experiments |
| `comparison_main.png` | Bar chart so sánh Accuracy/ECE/NLL |
| `reliability_diagrams.png` | Reliability diagrams (như Fig.5 trong paper) |
| `training_curves.png` | Training dynamics |
| `rank_sensitivity.png` | Rank analysis (như Fig.11b trong paper) |
| `accuracy_ece_tradeoff.png` | Accuracy vs ECE tradeoff plot |

---

## Key Insights (từ Paper)

1. **LoRA-Ensemble vs Explicit Ensemble**: LoRA-Ensemble đạt accuracy cao hơn AND calibration tốt hơn, với 14× ít tham số hơn
2. **Diversity mechanism**: Ma trận A được init ngẫu nhiên → các member có "intruder dimensions" gần-trực-giao → diversity tự nhiên
3. **Rank tradeoff**: Rank thấp → calibration tốt hơn; Rank cao → accuracy tốt hơn
4. **LoRA đơn (1 member)** đã dramatically cải thiện calibration (ECE từ 0.145 → 0.014 trên CIFAR-100)

---

## Tài liệu tham khảo

- Mühlematter et al. (2026). LoRA-Ensemble: Efficient Uncertainty Modelling for Self-Attention Networks. TMLR.
- Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. ICLR.
- Lakshminarayanan et al. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. NeurIPS.
- Li et al. (2023). DropKey. (MC Dropout baseline)
- Fort et al. (2019). Deep Ensembles: A Loss Landscape Perspective.
