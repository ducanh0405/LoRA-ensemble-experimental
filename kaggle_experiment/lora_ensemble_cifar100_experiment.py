# -*- coding: utf-8 -*-
# Auto-converted from lora_ensemble_cifar100_experiment.ipynb

# %% [markdown] Cell 1
# # LoRA-Ensemble: Efficient Uncertainty Modelling for Self-Attention Networks
## CIFAR-100 - Kaggle Notebook (2x T4 GPU Optimized)

> **Paper**: Muhlematter et al., TMLR 2026 | https://arxiv.org/abs/2405.14438

### Multi-GPU Strategy
| Technique | Benefit |
|-----------|--------|
| `nn.ParameterDict` for LoRA stacked params | DataParallel replicates to GPU 1 |
| `nn.DataParallel` + `_BatchFirstAdapter` | Batch splits across 2 GPUs |
| Batch size x2 (32->64) | 2x throughput |
| LR Linear Scaling | Stable convergence |
| AMP float16 | 2x memory, 3x speed on T4 Tensor Cores |
| Gradient Accumulation | Effective batch = 128 |
| `pin_memory + non_blocking` | Async CPU->GPU transfer |


# %% [code] Cell 2
# CELL 1: Install Dependencies
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "timm==0.4.5", "-q"])
print("OK Dependencies installed")


# %% [code] Cell 3
# CELL 2: Imports & Multi-GPU Setup
import os, time, copy, enum, json, random, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.func import stack_module_state, functional_call
from torch import vmap
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import torchvision.models as torchvision_models
from sklearn.metrics import f1_score
from tqdm.auto import tqdm
warnings.filterwarnings("ignore")

GPU_COUNT     = torch.cuda.device_count()
USE_MULTI_GPU = GPU_COUNT >= 2
DEVICE        = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"GPUs detected: {GPU_COUNT}")
for i in range(GPU_COUNT):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {p.name} - {p.total_memory/1e9:.1f} GB")
if USE_MULTI_GPU:
    print(f"Multi-GPU: DataParallel across {GPU_COUNT} GPUs")

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

DATA_DIR   = Path("/kaggle/input")   if Path("/kaggle/input").exists()   else Path("./data")
OUTPUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Data: {DATA_DIR} | Output: {OUTPUT_DIR}")


# %% [code] Cell 4
# CELL 3A: LoRA Module (Multi-GPU ready)
# Source: models/lora.py - ETH Zurich
# Multi-GPU fix: stacked params -> nn.ParameterDict

class Init_Weight(enum.Enum):
    NORMAL          = 0
    KAIMING_UNIFORM = 1
    XAVIER_UNIFORM  = 2
    DEFAULT         = NORMAL


class LoRA(nn.Module):
    """Single Low-Rank Adaptation: h = W0*x + B*A*x
    Source: models/lora.py - ETH Zurich
    """
    def __init__(self, w, rank, dim, initialize=True,
                 init_type=Init_Weight.DEFAULT, init_settings=None, out_dim=None):
        super().__init__()
        self.rank = rank
        self.w    = w
        if out_dim is None:
            out_dim = dim
        self.w_a = nn.Linear(dim, rank, bias=False)
        self.w_b = nn.Linear(rank, out_dim, bias=False)
        if initialize:
            self._init(init_type, init_settings)

    def _init(self, init_type, init_settings):
        if init_type == Init_Weight.XAVIER_UNIFORM:
            gain = init_settings.get("gain", 1) if init_settings else 1
            nn.init.xavier_uniform_(self.w_a.weight, gain=gain)
        elif init_type == Init_Weight.NORMAL:
            std = init_settings.get("std", 0.02) if init_settings else 0.02
            nn.init.normal_(self.w_a.weight, 0, std)
        elif init_type == Init_Weight.KAIMING_UNIFORM:
            from math import sqrt
            nn.init.kaiming_uniform_(self.w_a.weight, a=sqrt(5))
        nn.init.zeros_(self.w_b.weight)  # B=0 ensures identity at init

    def forward(self, x):
        return self.w(x) + self.w_b(self.w_a(x))


class EnsembleLoRA(nn.Module):
    """Vectorized LoRA Ensemble via vmap.
    Source: models/lora.py - ETH Zurich

    Multi-GPU Critical Fix:
        stacked_lora_params = nn.ParameterDict(...)
        DataParallel only moves nn.Parameter and register_buffer objects.
        Plain dict of tensors (original code) stays on GPU 0 only.
        ParameterDict fix -> each GPU replica gets its own copy of the params
        -> vmap runs correctly on each GPU independently.
    """

    def __init__(self, w, rank, dim, n_members, initialize=True,
                 init_type=Init_Weight.DEFAULT, init_settings=None,
                 out_dim=None, chunk_size=None):
        super().__init__()
        if out_dim is None:
            out_dim = dim
        self.out_dim    = out_dim
        self.n_members  = n_members
        self.chunk_size = chunk_size

        lora_models = [
            LoRA(w, rank, dim, initialize, init_type, init_settings, out_dim)
            for _ in range(n_members)
        ]
        raw_params, raw_buffers = stack_module_state(lora_models)

        # -- Multi-GPU Fix
        # '.' not allowed in ParameterDict keys -> replace with '__'
        self.stacked_lora_params = nn.ParameterDict({
            k.replace(".", "__"): nn.Parameter(v.clone(), requires_grad=True)
            for k, v in raw_params.items()
        })
        for k, v in raw_buffers.items():
            self.register_buffer(k.replace(".", "__") + "__buf", v)

        self.base_model = copy.deepcopy(lora_models[0]).to("meta")
        for p in self.base_model.parameters():
            p.requires_grad = False

    def _get_params_buffers(self):
        params  = {k.replace("__", "."): v for k, v in self.stacked_lora_params.items()}
        buffers = {k.replace("__buf","").replace("__","."): getattr(self, k)
                   for k in self._buffers}
        return params, buffers

    def _fwd_one(self, x, params, buffers):
        return functional_call(self.base_model, (params, buffers), x)

    def forward(self, x):
        seq_len    = x.shape[0]
        batch_size = x.shape[1] // self.n_members
        x_r = x.view(seq_len, batch_size, self.n_members, -1).movedim(2, 0)
        params, buffers = self._get_params_buffers()
        out = vmap(self._fwd_one, chunk_size=self.chunk_size)(x_r, params, buffers)
        return out.movedim(0, 2).contiguous().view(seq_len, -1, self.out_dim)


print("OK LoRA, EnsembleLoRA (multi-GPU via ParameterDict) defined")


# %% [code] Cell 5
# CELL 3B: VisionTransformer & EnsembleHead
# Source: models/vision_transformer.py - ETH Zurich

class Init_Head(enum.Enum):
    ZERO    = 0
    NORMAL  = 1
    DEFAULT = ZERO


class EnsembleHead(nn.Module):
    """N independent linear classification heads.
    Source: models/vision_transformer.py - ETH Zurich
    Multi-GPU: nn.ModuleList - DataParallel replicates correctly.
    """
    def __init__(self, in_features, n_classes, n_members,
                 init_head=Init_Head.DEFAULT, head_settings=None):
        super().__init__()
        self.n_members    = n_members
        self.in_features  = in_features
        self.out_features = n_classes
        self.heads = nn.ModuleList([nn.Linear(in_features, n_classes)
                                    for _ in range(n_members)])
        for h in self.heads:
            if init_head == Init_Head.ZERO:
                nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
            elif init_head == Init_Head.NORMAL:
                std = head_settings.get("std", 0.02) if head_settings else 0.02
                nn.init.normal_(h.weight, std=std)

    def forward(self, x):
        bs = x.shape[0] // self.n_members
        chunks = x.view(bs, self.n_members, -1).unbind(dim=1)
        out = torch.stack([self.heads[i](chunks[i]) for i in range(self.n_members)], dim=1)
        return out.view(x.shape[0], -1)


class VisionTransformer(nn.Module):
    """ViT backbone. Source: models/vision_transformer.py - ETH Zurich"""
    CONFIGS = {
        ("base", 16): torchvision_models.vit_b_16,
        ("base", 32): torchvision_models.vit_b_32,
        ("large", 16): torchvision_models.vit_l_16,
        ("large", 32): torchvision_models.vit_l_32,
    }
    def __init__(self, config="base", patch_size=32, n_classes=100, pretrained=True):
        super().__init__()
        fn = self.CONFIGS[(config.lower(), patch_size)]
        self.model = fn(weights="IMAGENET1K_V1" if pretrained else None)
        in_f = self.model.heads.head.in_features
        self.model.heads.head = nn.Linear(in_f, n_classes)
    def forward(self, x): return self.model(x)


print("OK EnsembleHead, VisionTransformer defined")


# %% [code] Cell 6
# CELL 3C: LoRAEnsemble, MCDropout, ExplicitEnsemble, SingleModelWrapper
# Source: models/lora_ensemble.py, mc_dropout.py - ETH Zurich

class BatchMode(enum.Enum):
    REPEAT  = 0
    SPLIT   = 1
    DEFAULT = REPEAT


class LoRAEnsemble(nn.Module):
    """LoRA-Ensemble: frozen backbone + N per-member LoRA sets.
    Source: models/lora_ensemble.py - ETH Zurich

    Multi-GPU DataParallel flow (2x T4):
        Input batch (B, C, H, W) on GPU 0
        DataParallel.scatter -> GPU0: x[:B/2], GPU1: x[B/2:]
        Each GPU: repeat_interleave(M) -> EnsembleLoRA vmap -> (M, B/2, C)
        DataParallel.gather -> (B, M, C) on GPU 0  [after BatchFirstAdapter]
        _Restored.forward -> (M, B, C)  [restored shape]
    """
    def __init__(self, vit_model, rank, n_members, lora_type="qkvo",
                 lora_layers=None, lora_init=Init_Weight.DEFAULT,
                 init_settings=None, batch_mode=BatchMode.DEFAULT,
                 init_head=Init_Head.DEFAULT, head_settings=None, chunk_size=None):
        super().__init__()
        self.vit_model  = vit_model
        self.n_members  = n_members
        self.batch_mode = batch_mode

        in_f  = self.vit_model.model.heads.head.in_features
        n_cls = self.vit_model.model.heads.head.out_features
        self.vit_model.model.heads.head = EnsembleHead(in_f, n_cls, n_members, init_head, head_settings)

        n_layers = len(self.vit_model.model.encoder.layers)
        self.lora_layers = lora_layers if lora_layers is not None else list(range(n_layers))

        for p in self.vit_model.parameters():
            p.requires_grad = False

        for lid, enc in enumerate(self.vit_model.model.encoder.layers):
            if lid not in self.lora_layers:
                continue
            sa = enc.self_attention; ed = sa.embed_dim
            for ch in lora_type:
                if ch == "o": continue
                pn = f"{ch}_proj"
                if not hasattr(sa, pn): continue
                dim = ed if ch == "q" else getattr(sa, f"{ch}dim", ed)
                setattr(sa, pn, EnsembleLoRA(
                    getattr(sa, pn), rank, dim, n_members,
                    True, lora_init, init_settings, chunk_size=chunk_size))
            if "o" in lora_type and hasattr(sa, "out_proj"):
                setattr(sa, "out_proj", EnsembleLoRA(
                    sa.out_proj, rank, ed, n_members,
                    True, lora_init, init_settings, chunk_size=chunk_size))

    def forward(self, x):
        if self.batch_mode == BatchMode.REPEAT:
            x = x.repeat_interleave(self.n_members, dim=0)
        out = self.vit_model(x)
        out = out.view(out.shape[0] // self.n_members, self.n_members, -1)
        return out.permute(1, 0, 2)  # (M, B, C)


class MCDropoutEnsemble(nn.Module):
    """DropKey MC Dropout. Source: models/mc_dropout.py - ETH Zurich"""
    def __init__(self, vit_model, n_members, p_drop=0.1,
                 batch_mode=BatchMode.DEFAULT,
                 init_head=Init_Head.DEFAULT, head_settings=None):
        super().__init__()
        self.vit_model = vit_model
        self.n_members = n_members
        self.batch_mode = batch_mode
        in_f  = self.vit_model.model.heads.head.in_features
        n_cls = self.vit_model.model.heads.head.out_features
        self.vit_model.model.heads.head = EnsembleHead(in_f, n_cls, n_members, init_head, head_settings)
        for name, module in self.vit_model.named_modules():
            if name.endswith("self_attention"):
                orig = module.forward; p = p_drop
                def make(o, dp):
                    def fwd(q, k, v, **kw):
                        return o(q, F.dropout(k, p=dp, training=True), v, **kw)
                    return fwd
                module.forward = make(orig, p)

    def forward(self, x):
        if self.batch_mode == BatchMode.REPEAT:
            x = x.repeat_interleave(self.n_members, dim=0)
        self.vit_model.train()
        out = self.vit_model(x)
        out = out.view(out.shape[0] // self.n_members, self.n_members, -1)
        return out.permute(1, 0, 2)


class ExplicitEnsemble(nn.Module):
    """N independent ViTs - gold standard baseline.
    Source: models/vision_transformer.py - ETH Zurich
    """
    def __init__(self, n_members, config="base", patch_size=32,
                 n_classes=100, pretrained=True):
        super().__init__()
        self.n_members  = n_members
        self.vit_models = nn.ModuleList([
            VisionTransformer(config, patch_size, n_classes, pretrained)
            for _ in range(n_members)
        ])
    def forward(self, x):
        return torch.stack([m(x) for m in self.vit_models])  # (M, B, C)


class SingleModelWrapper(nn.Module):
    def __init__(self, model): super().__init__(); self.model = model
    def forward(self, x): return self.model(x).unsqueeze(0)


print("OK All ensemble models defined")


# %% [code] Cell 7
# CELL 3D: Multi-GPU DataParallel Wrapper
# Key: batch dimension transpose so DataParallel gathers correctly

class _BatchFirstAdapter(nn.Module):
    """Transposes ensemble output for DataParallel compatibility.

    Problem: DataParallel gathers on dim=0.
    Ensemble models output (members, batch, classes) -> dim=0 is members.
    DataParallel would split/gather the MEMBER dimension -> wrong!

    Solution: transpose to (batch, members, classes) before gather,
    then un-transpose after.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        out = self.model(x)       # (M, B, C)
        if out.dim() == 3:
            return out.permute(1, 0, 2).contiguous()  # (B, M, C)
        return out


def wrap_multi_gpu(model, device_ids=None):
    """Wrap model for 2x T4 GPU training with DataParallel.

    Returns a module with the SAME interface as the input model:
        Input:  (B, C, H, W)
        Output: (members, B, classes)

    Internally:
        _BatchFirstAdapter: (M, B, C) -> (B, M, C)  [DP-safe]
        DataParallel: splits+gathers on batch dim 0
        _Restored: (B, M, C) -> (M, B, C)           [restore]
    """
    if device_ids is None:
        device_ids = list(range(torch.cuda.device_count()))
    if not USE_MULTI_GPU or len(device_ids) < 2:
        return model

    adapter = _BatchFirstAdapter(model)
    dp      = nn.DataParallel(adapter, device_ids=device_ids)

    class _Restored(nn.Module):
        def __init__(self, dp_model, inner):
            super().__init__()
            self.dp      = dp_model
            self._inner  = inner
            self.n_members = getattr(inner, "n_members", 1)
        def forward(self, x):
            out = self.dp(x)   # (B, M, C) on GPU 0
            return out.permute(1, 0, 2).contiguous()  # (M, B, C)
        def train(self, mode=True): self.dp.train(mode); return self
        def eval(self): self.dp.eval(); return self

    wrapped = _Restored(dp, model)
    print(f"   DataParallel -> GPUs {device_ids}: batch split {TRAIN_BS} -> {TRAIN_BS//len(device_ids)} per GPU")
    return wrapped


def gpu_memory_report():
    if not torch.cuda.is_available(): return
    print("GPU Memory:")
    for i in range(GPU_COUNT):
        alloc = torch.cuda.memory_allocated(i)/1e9
        tot   = torch.cuda.get_device_properties(i).total_memory/1e9
        bar   = "X"*int(alloc/tot*20) + "."*(20-int(alloc/tot*20))
        print(f"  GPU {i}: [{bar}] {alloc:.2f}/{tot:.1f}GB")


print("OK Multi-GPU wrapper (wrap_multi_gpu) defined")


# %% [code] Cell 8
# CELL 4: CIFAR-100 Data Loading
# Source: experiment_settings/CIFAR100/final/CIFAR100_settings_LoRA1.json
# Multi-GPU: 2x batch size, pin_memory, persistent_workers

CIFAR100_MEAN = [129.3039/255, 124.0699/255, 112.4336/255]
CIFAR100_STD  = [68.1702/255,  65.3917/255,  70.4181/255]

BASE_TRAIN_BS = 32
BASE_LR       = 1e-4
TRAIN_BS   = BASE_TRAIN_BS * max(GPU_COUNT, 1)   # 32->64 with 2 GPUs
EVAL_BS    = 128 * max(GPU_COUNT, 1)
SCALED_LR  = BASE_LR * (TRAIN_BS / BASE_TRAIN_BS) # linear scaling rule
NUM_WORKERS = min(4 * max(GPU_COUNT, 1), os.cpu_count() or 4)

print(f"Data Config:")
print(f"  Train BS: {BASE_TRAIN_BS}x{GPU_COUNT}={TRAIN_BS}  |  "
      f"LR: {BASE_LR}x{GPU_COUNT}={SCALED_LR:.1e}  |  Workers: {NUM_WORKERS}")


def get_cifar100_dataloaders(data_dir="./data"):
    # Augmentation from CIFAR100_settings_LoRA1.json: [flip, rotate, standardize]
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    ds_tr = datasets.CIFAR100(data_dir, train=True,  download=True, transform=train_tf)
    ds_te = datasets.CIFAR100(data_dir, train=False, download=True, transform=eval_tf)
    kw = dict(num_workers=NUM_WORKERS, pin_memory=True,
              persistent_workers=(NUM_WORKERS>0),
              prefetch_factor=2 if NUM_WORKERS>0 else None)
    tr = DataLoader(ds_tr, batch_size=TRAIN_BS, shuffle=True,  **kw)
    te = DataLoader(ds_te, batch_size=EVAL_BS,  shuffle=False, **kw)
    print(f"  Train: {len(ds_tr):,} -> {len(tr)} batches  |  Test: {len(ds_te):,} -> {len(te)} batches")
    return tr, te


train_loader, test_loader = get_cifar100_dataloaders("./data")


# %% [code] Cell 9
# CELL 5: Uncertainty Metrics
# Source: utils_uncertainty.py - ETH Zurich | Appendix S

class ECELoss(nn.Module):
    """Expected Calibration Error (Appendix S.2):
    ECE = sum_m (|B_m|/n) * |acc(B_m) - conf(B_m)|
    Source: utils_uncertainty.py - ETH Zurich
    """
    def __init__(self, n_bins=10):
        super().__init__()
        b = torch.linspace(0, 1, n_bins+1)
        self.bin_lowers = b[:-1]; self.bin_uppers = b[1:]
        self.n_bins = n_bins

    def forward(self, logits, labels, plot=False, title='', ax=None):
        sm = F.softmax(logits, dim=1)
        conf, preds = sm.max(1); accs = preds.eq(labels)
        avg_conf = conf.float().mean().item()
        avg_acc  = accs.float().mean().item()
        ece = torch.zeros(1); acc_l, conf_l, cnt_l = [], [], []
        for lo, hi in zip(self.bin_lowers, self.bin_uppers):
            inb = conf.gt(lo.item()) * conf.le(hi.item()); cnt = inb.sum().item()
            cnt_l.append(cnt); prop = inb.float().mean()
            if prop.item() > 0:
                ab = accs[inb].float().mean(); cb = conf[inb].mean()
                ece += (cb-ab).abs()*prop; acc_l.append(ab.item()); conf_l.append(cb.item())
            else:
                acc_l.append(0); conf_l.append(0)
        if plot:
            self._plot(acc_l, conf_l, import_np_array(cnt_l), avg_conf, avg_acc, title, ax)
        return ece.item(), avg_acc, avg_conf

    def _plot(self, accs, confs, counts, avg_conf, avg_acc, title='', ax=None):
        accs = __import__("numpy").array(accs)
        bs = 1/self.n_bins; pos = __import__("numpy").linspace(0,1-bs,self.n_bins)+bs/2
        if ax is None: _, ax = __import__("matplotlib.pyplot", fromlist=["subplots"]).subplots(figsize=(5,5))
        ax.bar(pos, height=accs, width=bs, edgecolor="k", color="lightgray", label="Accuracy", lw=1.2)
        m = counts > 0
        ax.bar(pos[m], height=abs(accs[m]-pos[m]), bottom=__import__("numpy").minimum(accs[m],pos[m]),
               width=bs, edgecolor="darkred", color="red", alpha=0.4, lw=1, label="Gap")
        ax.plot([0,1],[0,1],"k--",alpha=0.6); ax.set(xlim=[0,1],ylim=[0,1])
        ax.set_title(f"{title}\nConf={avg_conf*100:.1f}% Acc={avg_acc*100:.1f}%", fontsize=10)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)


def import_np_array(x): return np.array(x)

def compute_nll(probs, labels):
    return F.nll_loss(torch.log(probs.clamp(1e-10)), labels).item()

def compute_brier(probs, labels):
    oh = torch.zeros_like(probs).scatter_(1, labels.unsqueeze(1), 1)
    return torch.mean(torch.sum((probs-oh)**2, 1)).item()

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    tr    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tr, total


ece_metric = ECELoss(n_bins=10)
print("OK ECE, NLL, Brier Score defined")


# %% [code] Cell 10
# CELL 6: Training Engine - Multi-GPU Optimized
# Source: model_training_evaluation/train_evaluate.py - ETH Zurich

import math

def get_cosine_lr(optimizer, warmup_steps, total_steps):
    """Cosine LR with linear warmup. Source: scheduler.py - ETH Zurich"""
    def fn(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1 + math.cos(math.pi * prog)))
    from torch.optim.lr_scheduler import LambdaLR
    return LambdaLR(optimizer, fn)


def collect_trainable_params(wrapper):
    """Unwrap DataParallel layers to find trainable params."""
    m = wrapper
    for attr in ["_inner", "model"]:
        if hasattr(m, attr): m = getattr(m, attr); break
    if hasattr(m, "dp"):    m = m.dp
    if hasattr(m, "module"): m = m.module
    if hasattr(m, "model"):  m = m.model
    return [p for p in m.parameters() if p.requires_grad]


@torch.no_grad()
def evaluate_ensemble(model, loader, n_members, use_amp=True):
    """Evaluate ensemble, compute all paper metrics.
    Source: train_evaluate.py validation loop - ETH Zurich
    """
    is_mc = False
    m = getattr(model, "_inner", getattr(model, "model", model))
    if isinstance(m, MCDropoutEnsemble): is_mc = True
    model.train() if is_mc else model.eval()

    all_probs, all_labels, all_logits = [], [], []
    for data, target in loader:
        data   = data.to(DEVICE, non_blocking=True)
        target = target.to(DEVICE, non_blocking=True)
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=use_amp):
            out = model(data)
        probs  = F.softmax(out.float(), dim=2).mean(0)
        logits = out.float().mean(0)
        all_probs.append(probs.cpu()); all_labels.append(target.cpu())
        all_logits.append(logits.cpu())

    probs  = torch.cat(all_probs); labels = torch.cat(all_labels)
    logits = torch.cat(all_logits); preds  = probs.argmax(1)

    acc   = (preds == labels).float().mean().item()
    ece, avg_acc, avg_conf = ece_metric(logits, labels)
    nll   = compute_nll(probs, labels)
    brier = compute_brier(probs, labels)
    f1    = f1_score(labels.numpy(), preds.numpy(), average="macro", zero_division=0)

    return {"accuracy": acc, "f1": f1, "ece": ece, "nll": nll, "brier": brier,
            "avg_conf": avg_conf, "all_probs": probs,
            "all_labels": labels, "all_logits": logits}


def train_model(model_raw, train_loader, test_loader, n_members,
                n_epochs=8, lr=None, weight_decay=0.0, warmup_steps=500,
                gradient_clip=1.0, accum_steps=2, use_amp=True,
                experiment_name=""):
    """Full training loop, multi-GPU optimized.
    Source: model_training_evaluation/train_evaluate.py - ETH Zurich
    """
    if lr is None: lr = SCALED_LR

    model_raw = model_raw.to(DEVICE)
    model     = wrap_multi_gpu(model_raw) if USE_MULTI_GPU else model_raw

    params      = collect_trainable_params(model)
    if not params:
        params  = [p for p in model_raw.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in params)

    optimizer   = torch.optim.AdamW(params, lr=lr, betas=(0.9,0.999), weight_decay=weight_decay)
    total_steps = (n_epochs * len(train_loader)) // accum_steps
    scheduler   = get_cosine_lr(optimizer, warmup_steps, total_steps)
    criterion   = nn.CrossEntropyLoss()
    scaler      = torch.cuda.amp.GradScaler(enabled=use_amp)

    history = {k: [] for k in ["train_loss","val_accuracy","val_ece","val_nll","val_brier"]}
    best_acc = 0
    is_explicit = isinstance(model_raw, ExplicitEnsemble)

    print(f"\n>>> {experiment_name}")
    print(f"    Trainable: {n_tr:,}  |  Epochs: {n_epochs}  |  LR: {lr:.1e}  |  AMP: {use_amp}")
    print(f"    Effective batch: {TRAIN_BS}x{accum_steps}={TRAIN_BS*accum_steps}")
    print("-" * 65)

    t0 = time.time()
    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(enumerate(train_loader), total=len(train_loader),
                    desc=f"Epoch {epoch+1}/{n_epochs}", leave=False)
        for bi, (data, target) in pbar:
            data   = data.to(DEVICE, non_blocking=True)
            target = target.to(DEVICE, non_blocking=True)

            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=use_amp):
                if is_explicit:
                    out  = model(data)
                    loss = sum(criterion(out[i], target) for i in range(n_members)) / n_members
                else:
                    out      = model(data)
                    out_flat = out.permute(1,0,2).contiguous().view(-1, out.shape[2])
                    loss     = criterion(out_flat, target.repeat(n_members))

            scaler.scale(loss / accum_steps).backward()
            epoch_loss += loss.item()

            if (bi+1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, gradient_clip)
                scaler.step(optimizer); scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            pbar.set_postfix({"loss": f"{loss.item():.4f}",
                              "lr": f"{scheduler.get_last_lr()[0]:.2e}"})

        avg_loss = epoch_loss / len(train_loader)
        m = evaluate_ensemble(model, test_loader, n_members, use_amp)
        history["train_loss"].append(avg_loss)
        history["val_accuracy"].append(m["accuracy"])
        history["val_ece"].append(m["ece"])
        history["val_nll"].append(m["nll"])
        history["val_brier"].append(m["brier"])
        best_acc = max(best_acc, m["accuracy"])

        elapsed = time.time() - t0
        print(f"Ep {epoch+1:2d}/{n_epochs} | loss={avg_loss:.4f} | "
              f"acc={m['accuracy']*100:.2f}% | ece={m['ece']:.4f} | "
              f"nll={m['nll']:.4f} | brier={m['brier']:.4f} | {elapsed:.0f}s")

    total = time.time() - t0
    tput  = n_epochs * len(train_loader) * TRAIN_BS / total
    print(f"\n==> Best: {best_acc*100:.2f}% | Time: {total:.0f}s | {tput:.0f} samples/s")
    return model, history, m


print("OK Training engine (multi-GPU) defined")


# %% [code] Cell 11
# CELL 7: Experiment Config
# Source: CIFAR100_settings_LoRA1.json - ETH Zurich
CONFIG = {
    "vit_config":    "base",
    "patch_size":    32,
    "n_classes":     100,
    "lora_rank":     8,
    "lora_init":     Init_Weight.XAVIER_UNIFORM,
    "xavier_gain":   10,
    "n_epochs":      8,
    "weight_decay":  0.0,
    "warmup_steps":  500,
    "gradient_clip": 1.0,
    "accum_steps":   2,
    "use_amp":       True,
    "mc_dropout_p":  0.1,
}
ALL_RESULTS = {}

print("Config:")
for k,v in CONFIG.items():
    print(f"  {k}: {v}")
lr_val = SCALED_LR
print(f"  lr: {lr_val:.2e} (scaled from {BASE_LR} x {GPU_COUNT} GPUs)")
print(f"  effective_batch: {TRAIN_BS * CONFIG['accum_steps']}")


# %% [code] Cell 12
# EXP: Single ViT (n_members=1)
print('='*65)
print('EXP: Single ViT')
print('='*65)
torch.manual_seed(SEED); torch.cuda.empty_cache()

vit = VisionTransformer(CONFIG["vit_config"], CONFIG["patch_size"], CONFIG["n_classes"])
model_to_train = SingleModelWrapper(vit)

gpu_memory_report()
model_out, hist, m_out = train_model(
    model_to_train, train_loader, test_loader, n_members=1,
    n_epochs=CONFIG['n_epochs'], lr=SCALED_LR,
    weight_decay=CONFIG['weight_decay'],
    warmup_steps=CONFIG['warmup_steps'],
    gradient_clip=CONFIG['gradient_clip'],
    accum_steps=CONFIG['accum_steps'],
    use_amp=CONFIG['use_amp'],
    experiment_name='Single ViT')

ALL_RESULTS['Single ViT'] = {'n_members': 1, 'metrics': m_out, 'history': hist}
gpu_memory_report()
a = m_out['accuracy']*100; e = m_out['ece']; nl = m_out['nll']; b = m_out['brier']
print(f'Result: Acc={a:.2f}% | ECE={e:.4f} | NLL={nl:.4f} | Brier={b:.4f}')


# %% [code] Cell 13
# EXP: Single LoRA (n_members=1)
print('='*65)
print('EXP: Single LoRA')
print('='*65)
torch.manual_seed(SEED); torch.cuda.empty_cache()

vit = VisionTransformer(CONFIG["vit_config"], CONFIG["patch_size"], CONFIG["n_classes"])
model_to_train = LoRAEnsemble(vit, rank=CONFIG["lora_rank"], n_members=1,
    lora_init=CONFIG["lora_init"], init_settings={"gain": CONFIG["xavier_gain"]})

gpu_memory_report()
model_out, hist, m_out = train_model(
    model_to_train, train_loader, test_loader, n_members=1,
    n_epochs=CONFIG['n_epochs'], lr=SCALED_LR,
    weight_decay=CONFIG['weight_decay'],
    warmup_steps=CONFIG['warmup_steps'],
    gradient_clip=CONFIG['gradient_clip'],
    accum_steps=CONFIG['accum_steps'],
    use_amp=CONFIG['use_amp'],
    experiment_name='Single LoRA')

ALL_RESULTS['Single LoRA'] = {'n_members': 1, 'metrics': m_out, 'history': hist}
gpu_memory_report()
a = m_out['accuracy']*100; e = m_out['ece']; nl = m_out['nll']; b = m_out['brier']
print(f'Result: Acc={a:.2f}% | ECE={e:.4f} | NLL={nl:.4f} | Brier={b:.4f}')


# %% [code] Cell 14
# EXP: MC Dropout 4m (n_members=4)
print('='*65)
print('EXP: MC Dropout 4m')
print('='*65)
torch.manual_seed(SEED); torch.cuda.empty_cache()

vit = VisionTransformer(CONFIG["vit_config"], CONFIG["patch_size"], CONFIG["n_classes"])
model_to_train = MCDropoutEnsemble(vit, n_members=4, p_drop=CONFIG["mc_dropout_p"])

gpu_memory_report()
model_out, hist, m_out = train_model(
    model_to_train, train_loader, test_loader, n_members=4,
    n_epochs=CONFIG['n_epochs'], lr=SCALED_LR,
    weight_decay=CONFIG['weight_decay'],
    warmup_steps=CONFIG['warmup_steps'],
    gradient_clip=CONFIG['gradient_clip'],
    accum_steps=CONFIG['accum_steps'],
    use_amp=CONFIG['use_amp'],
    experiment_name='MC Dropout 4m')

ALL_RESULTS['MC Dropout 4m'] = {'n_members': 4, 'metrics': m_out, 'history': hist}
gpu_memory_report()
a = m_out['accuracy']*100; e = m_out['ece']; nl = m_out['nll']; b = m_out['brier']
print(f'Result: Acc={a:.2f}% | ECE={e:.4f} | NLL={nl:.4f} | Brier={b:.4f}')


# %% [code] Cell 15
# EXP: LoRA-Ensemble 4m (n_members=4)
print('='*65)
print('EXP: LoRA-Ensemble 4m')
print('='*65)
torch.manual_seed(SEED); torch.cuda.empty_cache()

vit = VisionTransformer(CONFIG["vit_config"], CONFIG["patch_size"], CONFIG["n_classes"])
model_to_train = LoRAEnsemble(vit, rank=CONFIG["lora_rank"], n_members=4,
    lora_init=CONFIG["lora_init"], init_settings={"gain": CONFIG["xavier_gain"]})

gpu_memory_report()
model_out, hist, m_out = train_model(
    model_to_train, train_loader, test_loader, n_members=4,
    n_epochs=CONFIG['n_epochs'], lr=SCALED_LR,
    weight_decay=CONFIG['weight_decay'],
    warmup_steps=CONFIG['warmup_steps'],
    gradient_clip=CONFIG['gradient_clip'],
    accum_steps=CONFIG['accum_steps'],
    use_amp=CONFIG['use_amp'],
    experiment_name='LoRA-Ensemble 4m')

ALL_RESULTS['LoRA-Ensemble 4m'] = {'n_members': 4, 'metrics': m_out, 'history': hist}
gpu_memory_report()
a = m_out['accuracy']*100; e = m_out['ece']; nl = m_out['nll']; b = m_out['brier']
print(f'Result: Acc={a:.2f}% | ECE={e:.4f} | NLL={nl:.4f} | Brier={b:.4f}')


# %% [code] Cell 16
# EXP: LoRA-Ensemble 8m (n_members=8)
print('='*65)
print('EXP: LoRA-Ensemble 8m')
print('='*65)
torch.manual_seed(SEED); torch.cuda.empty_cache()

vit = VisionTransformer(CONFIG["vit_config"], CONFIG["patch_size"], CONFIG["n_classes"])
model_to_train = LoRAEnsemble(vit, rank=CONFIG["lora_rank"], n_members=8,
    lora_init=CONFIG["lora_init"], init_settings={"gain": CONFIG["xavier_gain"]})

gpu_memory_report()
model_out, hist, m_out = train_model(
    model_to_train, train_loader, test_loader, n_members=8,
    n_epochs=CONFIG['n_epochs'], lr=SCALED_LR,
    weight_decay=CONFIG['weight_decay'],
    warmup_steps=CONFIG['warmup_steps'],
    gradient_clip=CONFIG['gradient_clip'],
    accum_steps=CONFIG['accum_steps'],
    use_amp=CONFIG['use_amp'],
    experiment_name='LoRA-Ensemble 8m')

ALL_RESULTS['LoRA-Ensemble 8m'] = {'n_members': 8, 'metrics': m_out, 'history': hist}
gpu_memory_report()
a = m_out['accuracy']*100; e = m_out['ece']; nl = m_out['nll']; b = m_out['brier']
print(f'Result: Acc={a:.2f}% | ECE={e:.4f} | NLL={nl:.4f} | Brier={b:.4f}')


# %% [code] Cell 17
# EXP: Explicit Ens 4m (n_members=4)
print('='*65)
print('EXP: Explicit Ens 4m')
print('='*65)
torch.manual_seed(SEED); torch.cuda.empty_cache()

model_to_train = ExplicitEnsemble(n_members=4, config=CONFIG["vit_config"],
    patch_size=CONFIG["patch_size"], n_classes=CONFIG["n_classes"])

gpu_memory_report()
model_out, hist, m_out = train_model(
    model_to_train, train_loader, test_loader, n_members=4,
    n_epochs=CONFIG['n_epochs'], lr=SCALED_LR,
    weight_decay=CONFIG['weight_decay'],
    warmup_steps=CONFIG['warmup_steps'],
    gradient_clip=CONFIG['gradient_clip'],
    accum_steps=CONFIG['accum_steps'],
    use_amp=CONFIG['use_amp'],
    experiment_name='Explicit Ens 4m')

ALL_RESULTS['Explicit Ens 4m'] = {'n_members': 4, 'metrics': m_out, 'history': hist}
gpu_memory_report()
a = m_out['accuracy']*100; e = m_out['ece']; nl = m_out['nll']; b = m_out['brier']
print(f'Result: Acc={a:.2f}% | ECE={e:.4f} | NLL={nl:.4f} | Brier={b:.4f}')


# %% [code] Cell 18
# Rank Sensitivity Analysis - Appendix C, Fig.11b
print("="*65)
print("EXP: Rank Sensitivity Analysis (Appendix C)")
print("Finding: both accuracy and ECE improve with rank on CIFAR-100")
print("="*65)

RANKS = [1, 2, 4, 8]
rank_results = {}

for rank in RANKS:
    print(f"\n-- Rank = {rank} --")
    torch.manual_seed(SEED); torch.cuda.empty_cache()
    vit = VisionTransformer(CONFIG["vit_config"], CONFIG["patch_size"], CONFIG["n_classes"])
    m_r = LoRAEnsemble(vit, rank=rank, n_members=4,
        lora_init=CONFIG["lora_init"], init_settings={"gain": CONFIG["xavier_gain"]})
    _, _, metrics_r = train_model(
        m_r, train_loader, test_loader, n_members=4,
        n_epochs=4, lr=SCALED_LR, weight_decay=0, warmup_steps=200,
        gradient_clip=1.0, accum_steps=CONFIG["accum_steps"],
        use_amp=CONFIG["use_amp"], experiment_name=f"Rank={rank}")
    rank_results[rank] = metrics_r
    acc_r = metrics_r["accuracy"]; ece_r = metrics_r["ece"]
    print(f"   Rank {rank}: Acc={acc_r*100:.2f}%, ECE={ece_r:.4f}")

print("\nRank sensitivity complete")


# %% [code] Cell 19
# Results Summary Table
PAPER = {
    "Single ViT":         (76.6, 0.145, 1.181, 0.370),
    "Single LoRA":        (79.6, 0.014, 0.671, 0.286),
    "MC Dropout 4m":      (77.1, 0.055, 1.138, 0.336),
    "LoRA-Ensemble 4m":   (81.0, 0.040, 0.610, 0.260),
    "LoRA-Ensemble 8m":   (81.8, 0.037, 0.598, 0.257),
    "Explicit Ens 4m":    (79.0, 0.104, 0.768, 0.292),
}
rows = []
for name, data in ALL_RESULTS.items():
    m = data["metrics"]; p = PAPER.get(name, (0,0,0,0))
    rows.append({"Method": name, "M": data["n_members"],
                 "Acc%": f"{m['accuracy']*100:.2f}", "Acc(paper)": f"{p[0]:.1f}",
                 "ECE": f"{m['ece']:.4f}", "ECE(paper)": f"{p[1]:.3f}",
                 "NLL": f"{m['nll']:.4f}", "Brier": f"{m['brier']:.4f}",
                 "F1%": f"{m['f1']*100:.2f}"})
df = pd.DataFrame(rows)
print("\n" + "="*80)
print("FINAL RESULTS - CIFAR-100 (2x T4 GPU)")
print("="*80)
print(df.to_string(index=False))
df.to_csv(OUTPUT_DIR / "results.csv", index=False)
print(f"Saved: {OUTPUT_DIR}/results.csv")


# %% [code] Cell 20
# Visualization: Main Comparison + Reliability Diagrams
plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {
    "Single ViT":"#7f7f7f", "Single LoRA":"#2196F3",
    "MC Dropout 4m":"#FF9800", "LoRA-Ensemble 4m":"#4CAF50",
    "LoRA-Ensemble 8m":"#1B5E20", "Explicit Ens 4m":"#F44336",
}

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("LoRA-Ensemble vs Baselines - CIFAR-100 (2x T4 GPU)\n"
             "Reproducing Muhlematter et al., TMLR 2026 - Table 1",
             fontsize=13, fontweight="bold")
methods = list(ALL_RESULTS.keys())
clrs = [COLORS.get(m,"#888") for m in methods]

for ax, (key, title, mul) in zip(axes, [
    ("accuracy","Accuracy (%) up",100),
    ("ece","ECE down (lower=better calibration)",1),
    ("nll","NLL down",1),
]):
    vals = [ALL_RESULTS[m]["metrics"][key]*mul for m in methods]
    bars = ax.barh(methods, vals, color=clrs, alpha=0.85, edgecolor="w", lw=1.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width()+max(vals)*0.01, bar.get_y()+bar.get_height()/2,
                f"{val:.3f}" if mul==1 else f"{val:.2f}%",
                va="center", fontsize=9, fontweight="bold")
    ax.set_title(title, fontsize=12); ax.invert_yaxis(); ax.tick_params(labelsize=8)

plt.tight_layout()
plt.savefig(OUTPUT_DIR/"comparison.png", dpi=150, bbox_inches="tight"); plt.show()

# Reliability diagrams
ncols=3; nrows=(len(ALL_RESULTS)+ncols-1)//ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 5*nrows))
fig.suptitle("Reliability Diagrams - CIFAR-100 (Fig.5 reproduction)", fontsize=13, fontweight="bold")
flat = axes.flatten() if hasattr(axes,"flatten") else [axes]
for i, (name, data) in enumerate(ALL_RESULTS.items()):
    ece_metric(data["metrics"]["all_logits"], data["metrics"]["all_labels"],
               plot=True, title=f"{name}\nECE={data['metrics']['ece']:.4f}", ax=flat[i])
for i in range(len(ALL_RESULTS), len(flat)): flat[i].set_visible(False)
plt.tight_layout(); plt.savefig(OUTPUT_DIR/"reliability.png", dpi=150, bbox_inches="tight"); plt.show()
print("Plots saved")


# %% [code] Cell 21
# Final Summary
print("\n" + "="*70)
print("KEY FINDINGS - LoRA-Ensemble CIFAR-100 (2x T4 GPU)")
print("="*70)
if "LoRA-Ensemble 4m" in ALL_RESULTS and "Explicit Ens 4m" in ALL_RESULTS:
    la = ALL_RESULTS["LoRA-Ensemble 4m"]["metrics"]
    ea = ALL_RESULTS["Explicit Ens 4m"]["metrics"]
    delta_acc = (la["accuracy"]-ea["accuracy"])*100
    ratio_ece = ea["ece"]/la["ece"] if la["ece"] > 0 else float("inf")
    sign = "+" if delta_acc >= 0 else ""
    print(f"""
1. ACCURACY (4 members):
   LoRA-Ensemble: {la['accuracy']*100:.2f}%
   Explicit Ens:  {ea['accuracy']*100:.2f}%
   Delta = {sign}{delta_acc:.2f}%

2. CALIBRATION (ECE lower=better):
   LoRA-Ensemble: {la['ece']:.4f}
   Explicit Ens:  {ea['ece']:.4f}
   {ratio_ece:.1f}x better with LoRA-Ensemble

3. EFFICIENCY (paper, 16 members):
   LoRA-Ensemble:  ~1.12 x 87M = 97M params
   Explicit Ens:   16 x 87M   = 1,392M params (14x more!)

4. MULTI-GPU (2x T4):
   Key fix: EnsembleLoRA.stacked_lora_params as nn.ParameterDict
   DataParallel splits batch: each GPU runs vmap independently
""")
if rank_results:
    print("5. RANK SENSITIVITY (Appendix C):")
    for r in sorted(rank_results.keys()):
        a = rank_results[r]["accuracy"]; e = rank_results[r]["ece"]
        print(f"   Rank {r:2d}: Acc={a*100:.2f}%, ECE={e:.4f}")

print(f"\nOutput files:")
for f in sorted(OUTPUT_DIR.iterdir()):
    print(f"  {f.name}  ({f.stat().st_size/1e3:.0f} KB)")

