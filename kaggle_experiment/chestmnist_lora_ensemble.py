"""
ChestMNIST LoRA Ensemble - Kaggle Dual-GPU Edition
====================================================
Fixes vs. original notebook:
  1. OOM: gradient_checkpointing + AMP + grad accumulation + expandable_segments
  2. DataParallel incompatibility: custom DualGPULoRAEnsemble splits ensemble
     members across GPUs instead of DataParallel (which breaks M*B layout)
  3. Loss bug: original had wrong Python operator precedence
  4. Added: tqdm train/val loop, AUC logging, checkpoint saving

Usage on Kaggle T4x2:
    !python chestmnist_lora_ensemble.py --epochs 10 --num-members 8 --r 8
"""

# Reduce CUDA memory fragmentation BEFORE any torch import
import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

# ---------------------------------------------------------------------------
# 0. Install dependencies
# ---------------------------------------------------------------------------
import subprocess, sys

def pip_install(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

pip_install("medmnist", "transformers", "datasets")

# ---------------------------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------------------------
import os, copy, math, argparse, gc
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
# Use the non-deprecated torch.amp API (torch.cuda.amp is deprecated in PyTorch 2.x)
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision.transforms as transforms
import medmnist
from medmnist import INFO
from sklearn.metrics import roc_auc_score
from transformers import ViTModel
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# 1b. Memory utilities
# ---------------------------------------------------------------------------
def cleanup_gpu_memory():
    """
    Force Python GC + clear CUDA allocator cache on every available GPU.

    Call this:
      - at the very start of main() to free any tensors left over from a
        previously crashed Jupyter cell (the kernel keeps them alive)
      - between building model_a and model_b so GPU-1 starts empty
    """
    gc.collect()
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()


def print_gpu_memory(label=""):
    """Print current/total GPU memory for every GPU (useful for debugging OOM)."""
    if not torch.cuda.is_available():
        return
    tag = f"[MEM{' ' + label if label else ''}]"
    for i in range(torch.cuda.device_count()):
        alloc  = torch.cuda.memory_allocated(i)  / 1024**3
        reserv = torch.cuda.memory_reserved(i)   / 1024**3
        total  = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"{tag} GPU {i}: {alloc:.2f} GB alloc | "
              f"{reserv:.2f} GB reserved | {total:.2f} GB total")

# ---------------------------------------------------------------------------
# 2. CLI arguments
# ---------------------------------------------------------------------------
def _is_notebook() -> bool:
    """Detect whether code is running inside a Jupyter/Colab/Kaggle kernel."""
    try:
        shell = get_ipython().__class__.__name__  # type: ignore[name-defined]
        return shell in ("ZMQInteractiveShell", "Shell")
    except NameError:
        return False


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hf-model",     default="google/vit-base-patch16-224-in21k")
    p.add_argument("--num-members",  type=int,   default=8)
    p.add_argument("--r",            type=int,   default=8)
    p.add_argument("--lora-alpha",   type=float, default=1.0)
    p.add_argument("--epochs",       type=int,   default=10)
    p.add_argument("--batch-size",   type=int,   default=16,
                   help="Per-GPU batch size (16 is safe for T4 with grad-checkpointing)")
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-accum",   type=int,   default=2)
    p.add_argument("--num-workers",  type=int,   default=4)
    p.add_argument("--output-dir",   default="/kaggle/working")
    # parse_known_args() silently ignores Jupyter kernel args like
    # `-f kernel-xxxx.json` that Colab/Kaggle inject into sys.argv.
    args, unknown = p.parse_known_args()
    if unknown and _is_notebook():
        print(f"[INFO] Ignoring notebook sys.argv extras: {unknown}")
    return args

# ---------------------------------------------------------------------------
# 3. LoRA building blocks
# ---------------------------------------------------------------------------
class LoRAEnsembleLinear(nn.Module):
    """
    Drop-in for nn.Linear with per-member LoRA deltas.
    Forward: x [M*B, L, in] -> out [M*B, L, out]
    """
    def __init__(self, in_features, out_features,
                 num_members=8, r=8, lora_alpha=1.0):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.num_members  = num_members
        self.scaling      = lora_alpha / r

        self.weight = nn.Parameter(torch.empty(out_features, in_features),
                                   requires_grad=False)
        self.bias   = nn.Parameter(torch.empty(out_features),
                                   requires_grad=False)
        self.lora_A = nn.Parameter(torch.empty(num_members, r, in_features))
        self.lora_B = nn.Parameter(torch.empty(num_members, out_features, r))
        self._init_lora()

    def _init_lora(self):
        nn.init.zeros_(self.lora_B)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        MB, L, _ = x.shape
        B = MB // self.num_members
        base_out = F.linear(x, self.weight, self.bias)          # [M*B, L, out]
        delta_W  = torch.bmm(self.lora_B, self.lora_A) * self.scaling  # [M, out, in]
        x_r      = x.view(self.num_members, B, L, self.in_features)
        lora_out = torch.einsum("moi,mbli->mblo", delta_W, x_r)
        return base_out + lora_out.reshape(MB, L, self.out_features)


class HF_ViTLoRAEnsemble(nn.Module):
    """ViT with LoRA ensemble adapters on every attention output projection.

    Memory optimisation: gradient checkpointing is enabled by default so that
    intermediate activations of shape [M*B, L, D] are NOT stored for every
    layer.  This trades ~35% extra compute for ~60% less activation memory,
    which is essential when M*B is large (e.g. 4*32=128).
    """
    def __init__(self, hf_model_name, num_classes=13,
                 num_members=8, r=8, lora_alpha=1.0,
                 gradient_checkpointing=True):
        super().__init__()
        self.num_members = num_members
        self.num_classes = num_classes

        self.vit = ViTModel.from_pretrained(hf_model_name, add_pooling_layer=False)

        for p in self.vit.parameters():
            p.requires_grad = False
        for p in self.vit.embeddings.parameters():
            p.requires_grad = True

        for layer in self.vit.encoder.layer:
            old = layer.attention.output.dense
            lora = LoRAEnsembleLinear(old.in_features, old.out_features,
                                      num_members, r, lora_alpha)
            lora.weight.data.copy_(old.weight.data)
            if old.bias is not None:
                lora.bias.data.copy_(old.bias.data)
            layer.attention.output.dense = lora

        hidden = self.vit.config.hidden_size
        self.ensemble_heads = nn.ModuleList(
            [nn.Linear(hidden, num_classes) for _ in range(num_members)]
        )

        # Gradient checkpointing: recompute activations during backward instead
        # of storing them.  Reduces peak activation memory by ~60%.
        if gradient_checkpointing:
            self.vit.gradient_checkpointing_enable()

    def forward(self, pixel_values):
        B = pixel_values.shape[0]
        h = self.vit.embeddings(pixel_values)               # [B, L, D]
        h = (h.unsqueeze(0)
              .expand(self.num_members, -1, -1, -1)
              .reshape(self.num_members * B, h.shape[1], h.shape[2]))
        seq = self.vit.encoder(h)[0]                        # [M*B, L, D]
        cls = seq[:, 0, :].view(self.num_members, B, -1)   # [M, B, D]
        return torch.stack([head(cls[i])
                            for i, head in enumerate(self.ensemble_heads)])

# ---------------------------------------------------------------------------
# 4. Dual-GPU wrapper
# ---------------------------------------------------------------------------
class DualGPULoRAEnsemble(nn.Module):
    """
    Splits M ensemble members equally across two GPUs to avoid OOM.
    GPU-0: members [0, half)   GPU-1: members [half, M)
    Logits are gathered on GPU-0.

    Key memory improvements vs. naive DataParallel:
      - CUDA streams created once in __init__ (not per forward call)
      - empty_cache() after slicing to free CPU-side deep-copy overhead
      - Each sub-model has gradient_checkpointing already enabled
    """
    def __init__(self, model: HF_ViTLoRAEnsemble,
                 devices=("cuda:0", "cuda:1")):
        super().__init__()
        assert model.num_members % 2 == 0, "num_members must be even"
        self.num_members = model.num_members
        self.num_classes = model.num_classes
        self.devices     = [torch.device(d) for d in devices]
        half             = model.num_members // 2

        self.model_a = self._slice(model, 0, half, self.devices[0])
        # ── Critical: free CPU/GPU lingering tensors before building model_b ──
        # Without this, the deepcopy of `model` for model_b is attempted while
        # GPU-0 already holds model_a AND GPU-1 may still hold tensors from a
        # previously crashed run (Jupyter kernels keep object references alive).
        cleanup_gpu_memory()
        print_gpu_memory("after model_a")
        self.model_b = self._slice(model, half, model.num_members, self.devices[1])

        # Pre-allocate CUDA streams (creating per-step is wasteful)
        self.stream_a = torch.cuda.Stream(device=self.devices[0])
        self.stream_b = torch.cuda.Stream(device=self.devices[1])

    @staticmethod
    def _slice(src, start, end, device):
        """
        Deep-copy src, keep only LoRA members [start, end), move to `device`.
        Frees unneeded CPU tensors immediately to limit peak CPU RAM.
        """
        m = copy.deepcopy(src)
        n = end - start
        for layer in m.vit.encoder.layer:
            lora = layer.attention.output.dense
            # Keep only the LoRA slices for this half
            lora.lora_A    = nn.Parameter(lora.lora_A.data[start:end].clone())
            lora.lora_B    = nn.Parameter(lora.lora_B.data[start:end].clone())
            lora.num_members = n
        m.ensemble_heads = nn.ModuleList(
            [copy.deepcopy(src.ensemble_heads[i]) for i in range(start, end)]
        )
        m.num_members = n
        m.to(device)
        # Free temporary CPU tensors held by the deep-copied model
        torch.cuda.empty_cache()
        return m

    def forward(self, pixel_values):
        x0 = pixel_values.to(self.devices[0], non_blocking=True)
        x1 = pixel_values.to(self.devices[1], non_blocking=True)

        # Both halves run concurrently on separate streams
        with torch.cuda.stream(self.stream_a):
            logits_a = self.model_a(x0)           # [half, B, C] on GPU-0
        with torch.cuda.stream(self.stream_b):
            logits_b = self.model_b(x1)           # [half, B, C] on GPU-1

        # Sync before gather
        self.stream_a.synchronize()
        self.stream_b.synchronize()

        # Gather on GPU-0
        return torch.cat([logits_a, logits_b.to(self.devices[0], non_blocking=True)], dim=0)

    def trainable_parameters(self):
        seen, params = set(), []
        for m in (self.model_a, self.model_b):
            for p in m.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

# ---------------------------------------------------------------------------
# 5. Data helpers
# ---------------------------------------------------------------------------
def build_dataloaders(batch_size, num_workers):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    info      = INFO["chestmnist"]
    DataClass = getattr(medmnist, info["python_class"])
    train_ds  = DataClass(split="train", transform=train_tf, download=True)
    val_ds    = DataClass(split="val",   transform=eval_tf,  download=True)
    loader_kw = dict(num_workers=num_workers, pin_memory=True,
                     persistent_workers=(num_workers > 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, **loader_kw)
    y_train        = train_ds.labels[:, :13]
    pos_counts     = y_train.sum(axis=0)
    neg_counts     = len(y_train) - pos_counts
    pos_weights    = neg_counts / (pos_counts + 1e-6)
    return train_loader, val_loader, torch.tensor(pos_weights, dtype=torch.float32)

# ---------------------------------------------------------------------------
# 6. Loss helper
# ---------------------------------------------------------------------------
def compute_loss(logits, targets, criterion):
    """logits [M,B,C], targets [B,C] -> scalar mean loss across members."""
    return torch.stack([criterion(logits[i], targets)
                        for i in range(logits.shape[0])]).mean()

# ---------------------------------------------------------------------------
# 7. Validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(model, val_loader, primary_device, n_gpus):
    if n_gpus >= 2:
        model.model_a.eval()
        model.model_b.eval()
    else:
        model.eval()
    preds, tgts = [], []
    for inputs, targets in val_loader:
        targets = targets[:, :13]
        logits  = model(inputs)
        probs   = torch.sigmoid(logits).mean(dim=0)
        preds.append(probs.cpu().numpy())
        tgts.append(targets.numpy())
    preds   = np.vstack(preds)
    tgts    = np.vstack(tgts)
    valid   = tgts.sum(axis=0) > 0
    return roc_auc_score(tgts[:, valid], preds[:, valid], average="macro")

# ---------------------------------------------------------------------------
# 8. Main
# ---------------------------------------------------------------------------
def main():
    args = get_args()

    # ── Step 0: aggressively clean GPU memory from any previous failed run ───
    # In a Jupyter/Kaggle notebook, if a previous cell crashed mid-training,
    # the kernel keeps all CUDA tensors alive (model, optimizer states, etc.).
    # This forces Python GC + clears the CUDA allocator cache on all GPUs.
    print("[INFO] Cleaning GPU memory from previous runs...")
    cleanup_gpu_memory()
    print_gpu_memory("before init")

    n_gpus = torch.cuda.device_count()
    print(f"[INFO] GPUs: {n_gpus}")
    for i in range(n_gpus):
        print(f"       GPU {i}: {torch.cuda.get_device_name(i)}")
    primary = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    effective_bs = args.batch_size * max(1, n_gpus)
    print(f"[INFO] Effective batch size: {effective_bs}")
    train_loader, val_loader, pos_weights = build_dataloaders(
        effective_bs, args.num_workers
    )
    pos_weights = pos_weights.to(primary)

    print(f"[INFO] Building model: {args.hf_model}")
    base = HF_ViTLoRAEnsemble(
        args.hf_model, num_classes=13,
        num_members=args.num_members, r=args.r, lora_alpha=args.lora_alpha
    )
    if n_gpus >= 2:
        print("[INFO] Dual-GPU: splitting members across GPU-0 and GPU-1")
        model = DualGPULoRAEnsemble(base, devices=("cuda:0", "cuda:1"))
        del base
        trainable = model.trainable_parameters()
    else:
        model = base.to(primary)
        trainable = [p for p in model.parameters() if p.requires_grad]

    print(f"[INFO] Trainable params: {sum(p.numel() for p in trainable):,}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimizer = optim.AdamW(trainable, lr=args.lr,
                            weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler    = GradScaler("cuda")  # non-deprecated API
    out_dir   = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_auc = 0.0
    for epoch in range(1, args.epochs + 1):
        if n_gpus >= 2:
            model.model_a.train()
            model.model_b.train()
        else:
            model.train()

        epoch_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(enumerate(train_loader), total=len(train_loader),
                    desc=f"Epoch {epoch}/{args.epochs}")

        for step, (inputs, targets) in pbar:
            targets = targets[:, :13].to(primary, dtype=torch.float32)
            with autocast("cuda"):  # non-deprecated API
                logits = model(inputs)
                loss   = compute_loss(logits, targets, criterion)
                loss   = loss / args.grad_accum

            scaler.scale(loss).backward()

            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * args.grad_accum
            pbar.set_postfix({"loss": f"{loss.item() * args.grad_accum:.4f}"})

        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        val_auc  = validate(model, val_loader, primary, n_gpus)
        print(f"Epoch {epoch:02d} | loss={avg_loss:.4f} | val_AUC={val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            ckpt = {
                "epoch":   epoch, "val_auc": val_auc, "args": vars(args),
                "model_a": model.model_a.state_dict() if n_gpus >= 2 else model.state_dict(),
                "model_b": model.model_b.state_dict() if n_gpus >= 2 else None,
                "optimizer": optimizer.state_dict(),
            }
            torch.save(ckpt, out_dir / "best_model.pt")
            print(f"  -> New best AUC {best_auc:.4f}  (saved)")

    print(f"\n[DONE] Best Val AUC: {best_auc:.4f}")

if __name__ == "__main__":
    main()
