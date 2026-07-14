# %% [markdown]
# # 02: LoRA Ensemble with Vision Transformer on CIFAR-100
# This notebook trains a LoRA Ensemble where members share a single frozen ViT-B/32 backbone but have independent rank-8 adapters on attention layers and independent classifier heads, matching the training specifications of the paper (AdamW, 16 epochs, 500 linear warmup steps, cosine decay, max norm 1.0 gradient clipping).

# %%
# CELL 1: Install Dependencies (if running on Kaggle/Colab)
# !pip install timm scikit-learn tqdm matplotlib seaborn

# %%
# CELL 2: Imports & Environment Configuration
import os, random, time, warnings, json
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
from torchvision.models import vit_b_32, ViT_B_32_Weights
from torchvision.models.vision_transformer import EncoderBlock

from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score, confusion_matrix
)

# %%
# CELL 3: Experiment Configuration (CIFAR-100 matching authors' LoRA settings)
CONFIG = {
    "seed":          42,
    "n_members":     3,
    "n_classes":     100,
    "batch_size":    32,         # Training batch size 32
    "eval_batch_size": 128,      # Evaluation batch size 128
    "epochs":        16,         # max_epochs 16
    "lr":            1e-4,       # learning_rate 1e-4 (0.0001)
    "weight_decay":  0.0,        # weight_decay 0.0
    "lora_rank":     8,          # LoRA rank 8
    "lora_gain":     10.0,       # xavier_gain 10.0
    "lora_layers":   None,       # None = all attention layers
    "warmup_steps":  500,        # 500 steps of linear warmup
    "grad_clip":     1.0,        # gradient clipping max norm 1.0
    "data_root":     "/kaggle/working/data",
    "output_dir":    "/kaggle/working/lora_ensemble",
    "use_amp":       True,
    "num_workers":   2,
    "train_subset":  10000,      # Subset training data to fit Kaggle time limits (set to None for full dataset)
    "val_subset":    2000,       # Subset validation data to fit Kaggle time limits (set to None for full dataset)
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device: {DEVICE}")
os.makedirs(CONFIG["output_dir"], exist_ok=True)
os.makedirs(CONFIG["data_root"], exist_ok=True)

# Generate labels for CIFAR-100
CIFAR100_CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", 
    "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel", 
    "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock", 
    "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur", 
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster", 
    "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion", 
    "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain", "mouse", 
    "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear", 
    "pickup_truck", "pine_tree", "plain", "plate", "poppy", "porcupine", 
    "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose", "sea", 
    "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider", 
    "squirrel", "sunflower", "sweet_pepper", "table", "tank", "telephone", 
    "television", "tiger", "tractor", "train", "trout", "tulip", "turtle", 
    "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm"
]
PALETTE = plt.cm.Set1.colors

# %%
# CELL 4: Reproducibility Seed Setup
def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(CONFIG["seed"])

# %%
# CELL 5: Dataset Loading and Preprocessing
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD  = (0.2675, 0.2565, 0.2761)

train_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
])
val_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
])

print("[INFO] Loading CIFAR-100 ...")
full_train = torchvision.datasets.CIFAR100(
    root=CONFIG["data_root"], train=True, download=True, transform=train_transform)
full_val = torchvision.datasets.CIFAR100(
    root=CONFIG["data_root"], train=False, download=True, transform=val_transform)

if CONFIG["train_subset"]:
    idx = np.random.choice(len(full_train), CONFIG["train_subset"], replace=False)
    full_train = Subset(full_train, idx)
if CONFIG["val_subset"]:
    idx = np.random.choice(len(full_val), CONFIG["val_subset"], replace=False)
    full_val = Subset(full_val, idx)

train_loader = DataLoader(full_train, batch_size=CONFIG["batch_size"],
    shuffle=True, num_workers=CONFIG["num_workers"], pin_memory=True)
val_loader = DataLoader(full_val, batch_size=CONFIG["eval_batch_size"],
    shuffle=False, num_workers=CONFIG["num_workers"], pin_memory=True)
print(f"[INFO] Train samples: {len(full_train)}, Val samples: {len(full_val)}")

# %%
# CELL 6: LoRALinear Layer Wrapper (Matching authors' xavier_uniform initialization with gain)
class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation wrapper around a frozen nn.Linear layer.
    y = W*x + B*A*x
    A: (r, in_features) - initialized with xavier_uniform(gain=gain)
    B: (out_features, r) - initialized with zeros
    """

    def __init__(self, linear: nn.Linear, rank: int, gain: float = 10.0):
        super().__init__()
        self.linear = linear  # frozen original weight
        self.rank   = rank

        in_f  = linear.in_features
        out_f = linear.out_features

        self.lora_A = nn.Parameter(torch.empty(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        nn.init.xavier_uniform_(self.lora_A, gain=gain)
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.linear(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return base_out + lora_out

# %%
# CELL 7: LoRA Ensemble Member and Model Definition
class LoRAEnsembleMember(nn.Module):
    """
    One member of a LoRA ensemble.
    - Shared frozen backbone (ViT-B/32)
    - Per-member LoRA adapters on Q/K/V/out_proj of each attention layer
    - Per-member classifier head
    """

    def __init__(self, backbone: nn.Module, n_classes: int,
                 rank: int, gain: float, lora_layers=None):
        super().__init__()
        # We hold a reference to the SHARED backbone (not a copy)
        self.backbone = backbone

        # Determine which encoder layers to apply LoRA to
        encoder_layers = list(backbone.encoder.layers)
        n_layers = len(encoder_layers)
        if lora_layers is None:
            lora_layers = list(range(n_layers))

        # Build LoRA adapters for each target layer
        self.lora_adapters = nn.ModuleDict()
        for layer_idx in lora_layers:
            layer = encoder_layers[layer_idx]
            attn  = layer.self_attention

            embed_dim = attn.embed_dim
            head_dim  = embed_dim // attn.num_heads

            # Wrap weights to a linear layers
            has_in_bias = attn.in_proj_bias is not None
            frozen_in  = nn.Linear(embed_dim, 3*embed_dim, bias=has_in_bias)
            with torch.no_grad():
                frozen_in.weight.copy_(attn.in_proj_weight)
                if has_in_bias:
                    frozen_in.bias.copy_(attn.in_proj_bias)
            frozen_in.weight.requires_grad_(False)
            if has_in_bias:
                frozen_in.bias.requires_grad_(False)

            has_out_bias = attn.out_proj.bias is not None
            frozen_out = nn.Linear(embed_dim, embed_dim, bias=has_out_bias)
            with torch.no_grad():
                frozen_out.weight.copy_(attn.out_proj.weight)
                if has_out_bias:
                    frozen_out.bias.copy_(attn.out_proj.bias)
            frozen_out.weight.requires_grad_(False)
            if has_out_bias:
                frozen_out.bias.requires_grad_(False)

            self.lora_adapters[f"L{layer_idx}_in"]  = LoRALinear(frozen_in,  rank, gain)
            self.lora_adapters[f"L{layer_idx}_out"] = LoRALinear(frozen_out, rank, gain)

        self.lora_layers = lora_layers

        # Per-member classifier head
        in_features = backbone.heads.head.in_features
        self.head = nn.Linear(in_features, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]

        # Patch embedding
        x = self.backbone.conv_proj(x)
        x = x.flatten(2).transpose(1, 2)

        # Prepend class token
        cls = self.backbone.class_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        # Positional encoding
        x = self.backbone.encoder.dropout(x + self.backbone.encoder.pos_embedding)

        # Encoder layers
        for layer_idx, enc_layer in enumerate(self.backbone.encoder.layers):
            if layer_idx not in self.lora_layers:
                x = enc_layer(x)
            else:
                x = self._lora_encoder_layer(x, enc_layer, layer_idx)

        # Final layer norm
        x = self.backbone.encoder.ln(x)

        # Classifier head
        cls_token = x[:, 0]
        logits = self.head(cls_token)
        return logits

    def _lora_encoder_layer(self, x: torch.Tensor,
                             enc_layer: nn.Module,
                             layer_idx: int) -> torch.Tensor:
        attn = enc_layer.self_attention
        embed_dim = attn.embed_dim
        num_heads  = attn.num_heads
        head_dim   = embed_dim // num_heads
        B, N, _ = x.shape

        lora_in  = self.lora_adapters[f"L{layer_idx}_in"]
        lora_out = self.lora_adapters[f"L{layer_idx}_out"]

        # Layer norm 1
        x_norm = enc_layer.ln_1(x)

        # Q K V projection with LoRA
        qkv = lora_in(x_norm)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape for multi-head attention
        q = q.view(B, N, num_heads, head_dim).transpose(1, 2)
        k = k.view(B, N, num_heads, head_dim).transpose(1, 2)
        v = v.view(B, N, num_heads, head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scale = head_dim ** -0.5
        attn_w = torch.softmax(torch.matmul(q, k.transpose(-2,-1)) * scale, dim=-1)
        if self.training:
            attn_w = F.dropout(attn_w, p=attn.dropout)
        attn_out = torch.matmul(attn_w, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, N, embed_dim)

        # Out projection with LoRA
        attn_out = lora_out(attn_out)

        # Residual + dropout
        attn_out = enc_layer.dropout(attn_out)
        x = x + attn_out

        # MLP block
        x_norm2 = enc_layer.ln_2(x)
        mlp_out  = enc_layer.mlp(x_norm2)
        mlp_out  = enc_layer.dropout(mlp_out)
        x = x + mlp_out

        return x


class LoRAEnsembleModel(nn.Module):
    """
    LoRA Ensemble: shared frozen backbone + N independent LoRA members.
    """
    def __init__(self, n_members: int, n_classes: int,
                 rank: int, gain: float, lora_layers=None):
        super().__init__()
        weights  = ViT_B_32_Weights.IMAGENET1K_V1
        backbone = vit_b_32(weights=weights)
        for param in backbone.parameters():
            param.requires_grad = False
        backbone = backbone.to(DEVICE)

        self.backbone  = backbone
        self.n_members = n_members

        self.members = nn.ModuleList([
            LoRAEnsembleMember(backbone, n_classes, rank, gain, lora_layers).to(DEVICE)
            for _ in range(n_members)
        ])
        if torch.cuda.device_count() > 1:
            print(f"  [INFO] Wrapping each member in nn.DataParallel (using {torch.cuda.device_count()} GPUs)")
            self.members = nn.ModuleList([
                nn.DataParallel(m) for m in self.members
            ])

    def forward_member(self, x: torch.Tensor, member_idx: int) -> torch.Tensor:
        return self.members[member_idx](x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([m(x) for m in self.members])

    def get_member_params(self, member_idx: int):
        return [p for p in self.members[member_idx].parameters()
                if p.requires_grad]

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# %%
# CELL 8: Warmup & Cosine LR Scheduler (Self-contained, matching paper training details)
class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_steps, total_steps, base_lr):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.base_lr = base_lr
        self.current_step = 0

    def step(self):
        self.current_step += 1
        if self.current_step <= self.warmup_steps:
            # Linear warmup
            lr = self.base_lr * (self.current_step / self.warmup_steps)
        else:
            # Cosine decay
            progress = (self.current_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            progress = min(1.0, max(0.0, progress))
            lr = 0.5 * self.base_lr * (1.0 + np.cos(np.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

# %%
# CELL 9: Training and Evaluation Helper Functions
def train_member_one_epoch(ensemble_model, member_idx, loader,
                           optimizer, scheduler, criterion, scaler, params):
    ensemble_model.members[member_idx].train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()

        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16,
                            enabled=CONFIG["use_amp"] and DEVICE.type=="cuda"):
            logits = ensemble_model.forward_member(imgs, member_idx)
            loss   = criterion(logits, labels)

        if CONFIG["use_amp"] and DEVICE.type=="cuda":
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=CONFIG["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=CONFIG["grad_clip"])
            optimizer.step()

        scheduler.step()
        total_loss += loss.item() * imgs.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total   += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_member_lora(ensemble_model, member_idx, loader):
    member = ensemble_model.members[member_idx]
    member.eval()
    all_preds, all_labels, all_softmax = [], [], []

    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16,
                            enabled=CONFIG["use_amp"] and DEVICE.type=="cuda"):
            logits = ensemble_model.forward_member(imgs, member_idx)
        probs = F.softmax(logits.float(), dim=1)
        all_preds.append(probs.argmax(1).cpu().numpy())
        all_labels.append(labels.numpy())
        all_softmax.append(probs.cpu().numpy())

    all_preds   = np.concatenate(all_preds)
    all_labels  = np.concatenate(all_labels)
    all_softmax = np.concatenate(all_softmax)
    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, f1, all_preds, all_labels, all_softmax

# %%
# CELL 10: Diversity and ECE Metrics
def pairwise_disagreement(preds_list):
    n = len(preds_list)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d = (preds_list[i] != preds_list[j]).mean()
            D[i,j] = D[j,i] = d
    return D

def pairwise_cosine_similarity(softmax_list):
    n = len(softmax_list)
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            a = softmax_list[i].flatten(); b = softmax_list[j].flatten()
            C[i,j] = np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b)+1e-10)
    return C

def compute_ece(softmax_arr, labels, n_bins=10):
    confs = softmax_arr.max(1); preds = softmax_arr.argmax(1)
    accs  = (preds == labels).astype(float)
    bins  = np.linspace(0,1,n_bins+1); ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs>lo)&(confs<=hi)
        if mask.sum() > 0:
            ece += abs(accs[mask].mean() - confs[mask].mean()) * mask.mean()
    return ece

# %%
# CELL 11: Plotting Functions
def plot_accuracy_f1(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("LoRA Ensemble - Accuracy & F1 per Epoch (CIFAR-100)",
                 fontsize=15, fontweight="bold")
    epochs = range(1, CONFIG["epochs"]+1)
    ax = axes[0]
    for m, (tr, va) in enumerate(zip(history["train_acc"], history["val_acc"])):
        c = PALETTE[m % len(PALETTE)]
        ax.plot(epochs, tr, "--", color=c, alpha=0.6, label=f"M{m+1} train")
        ax.plot(epochs, va,  "-", color=c, label=f"M{m+1} val")
    ax.plot(epochs, history["ensemble_acc"], "-", color="black", lw=2.5,
            marker="o", label="Ensemble val")
    ax.set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0,1))
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    ax = axes[1]
    for m, f1s in enumerate(history["val_f1"]):
        ax.plot(epochs, f1s, "-", color=PALETTE[m%len(PALETTE)], label=f"M{m+1} F1")
    ax.plot(epochs, history["ensemble_f1"], "-", color="black", lw=2.5,
            marker="o", label="Ensemble F1")
    ax.set(title="F1 Score (Macro)", xlabel="Epoch", ylabel="F1", ylim=(0,1))
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

def plot_loss(history, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    epochs = range(1, CONFIG["epochs"]+1)
    for m, losses in enumerate(history["train_loss"]):
        ax.plot(epochs, losses, "-o", color=PALETTE[m%len(PALETTE)], label=f"M{m+1}")
    ax.set(title="LoRA Ensemble - Training Loss per Member",
           xlabel="Epoch", ylabel="Loss")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

def plot_heatmap(M, title, cmap, path, vmin=0, vmax=1):
    n = M.shape[0]; labels = [f"M{i+1}" for i in range(n)]
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    thresh = (vmax+vmin)/2
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{M[i,j]:.3f}", ha="center", va="center",
                    color="white" if M[i,j]>thresh else "black", fontsize=11)
    ax.set(title=title, xlabel="Member", ylabel="Member")
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

def plot_reliability(softmax_arr, labels, title, path, n_bins=10):
    confs = softmax_arr.max(1); preds = softmax_arr.argmax(1)
    accs  = (preds == labels).astype(float)
    bins  = np.linspace(0,1,n_bins+1)
    b_acc = np.zeros(n_bins); b_conf = np.zeros(n_bins)
    for k,(lo,hi) in enumerate(zip(bins[:-1],bins[1:])):
        m = (confs>lo)&(confs<=hi)
        if m.sum()>0: b_acc[k]=accs[m].mean(); b_conf[k]=confs[m].mean()
    ece = compute_ece(softmax_arr, labels, n_bins)
    centers = (bins[:-1]+bins[1:])/2; w = 0.8/n_bins
    fig, ax = plt.subplots(figsize=(7,6))
    ax.bar(centers, b_acc, width=w, color="mediumpurple", alpha=0.7, label="Accuracy")
    ax.bar(centers, np.abs(b_acc-centers), bottom=np.minimum(b_acc,centers),
           width=w, color="tomato", alpha=0.5, label="Gap")
    ax.plot([0,1],[0,1],"k--",label="Perfect")
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="Confidence",ylabel="Accuracy",
           title=f"{title}\nECE = {ece:.4f}")
    ax.set_aspect("equal"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

def plot_confusion(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(12,10))
    im = ax.imshow(cm, cmap="Purples")
    plt.colorbar(im, ax=ax)
    ticks = np.arange(0, 100, 10)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels([classes[t] for t in ticks], rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels([classes[t] for t in ticks], fontsize=9)
    ax.set(title=title, xlabel="Predicted", ylabel="True")
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

def plot_bar(member_accs, ens_acc, path):
    fig, ax = plt.subplots(figsize=(8,5))
    lbls = [f"M{i+1}" for i in range(len(member_accs))] + ["Ensemble"]
    vals = list(member_accs) + [ens_acc]
    cols = [PALETTE[i%len(PALETTE)] for i in range(len(member_accs))] + ["#333333"]
    bars = ax.bar(lbls, vals, color=cols, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set(ylim=(0,1.05), ylabel="Accuracy",
           title="Member vs Ensemble Accuracy (LoRA Ensemble - CIFAR-100)")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

def plot_lora_params(ensemble_model, path):
    n_members = ensemble_model.n_members
    member_data = []
    for m_idx, member in enumerate(ensemble_model.members):
        layer_norms = {}
        raw_member = member.module if hasattr(member, "module") else member
        for name, param in raw_member.lora_adapters.named_parameters():
            if "lora_" in name:
                layer_norms[name] = param.norm().item()
        member_data.append(layer_norms)

    all_keys = sorted(member_data[0].keys())
    if not all_keys:
        return

    fig, ax = plt.subplots(figsize=(max(10, len(all_keys)*0.5), 5))
    x = np.arange(len(all_keys))
    w = 0.8 / n_members
    for m_idx in range(n_members):
        vals = [member_data[m_idx][k] for k in all_keys]
        ax.bar(x + m_idx*w, vals, width=w, color=PALETTE[m_idx%len(PALETTE)],
               label=f"M{m_idx+1}", alpha=0.8)
    ax.set_xticks(x + w*(n_members-1)/2)
    ax.set_xticklabels([k.replace("lora_","") for k in all_keys],
                       rotation=45, ha="right", fontsize=7)
    ax.set(title="LoRA Weight Norms per Adapter (per Member)",
           ylabel="L2 Norm")
    ax.legend(); ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

# %%
# CELL 12: Main Execution Loop
def main():
    print("\n" + "="*60)
    print("  LoRA ENSEMBLE - CIFAR-100")
    print(f"  Rank={CONFIG['lora_rank']}, Gain={CONFIG['lora_gain']}")
    print("="*60)

    # Build ensemble model
    print("\n[INFO] Building LoRA Ensemble ...")
    ensemble_model = LoRAEnsembleModel(
        n_members   = CONFIG["n_members"],
        n_classes   = CONFIG["n_classes"],
        rank        = CONFIG["lora_rank"],
        gain        = CONFIG["lora_gain"],
        lora_layers = CONFIG["lora_layers"],
    )
    total_trainable = ensemble_model.count_params()
    print(f"  Total trainable params: {total_trainable:,}")
    for m in range(CONFIG["n_members"]):
        n = sum(p.numel() for p in ensemble_model.get_member_params(m))
        print(f"  Member {m+1} trainable params: {n:,}")

    # Per-member optimizers, scalers, and schedulers
    criterion  = nn.CrossEntropyLoss()
    optimizers = []
    scalers    = []
    schedulers = []

    # Total training steps calculations for scheduler
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * CONFIG["epochs"]
    print(f"Total training steps: {total_steps} ({steps_per_epoch} steps/epoch)")

    for m in range(CONFIG["n_members"]):
        set_seed(CONFIG["seed"] + m)
        params = ensemble_model.get_member_params(m)
        opt = torch.optim.AdamW(params, lr=CONFIG["lr"],
                                weight_decay=CONFIG["weight_decay"])
        optimizers.append(opt)
        scalers.append(torch.amp.GradScaler(
            "cuda", enabled=CONFIG["use_amp"] and DEVICE.type=="cuda"))
        
        # Warmup + Cosine decay scheduler
        sched = WarmupCosineScheduler(opt, CONFIG["warmup_steps"], total_steps, CONFIG["lr"])
        schedulers.append(sched)

    history = {
        "train_loss":  [[] for _ in range(CONFIG["n_members"])],
        "train_acc":   [[] for _ in range(CONFIG["n_members"])],
        "val_acc":     [[] for _ in range(CONFIG["n_members"])],
        "val_f1":      [[] for _ in range(CONFIG["n_members"])],
        "ensemble_acc":[],
        "ensemble_f1": [],
    }

    # Training loop
    for epoch in range(1, CONFIG["epochs"]+1):
        print(f"\n[Epoch {epoch}/{CONFIG['epochs']}]")
        t0 = time.time()
        all_softmax, all_preds, all_labels_e = [], [], None

        for m, (opt, sched, scaler) in enumerate(zip(optimizers, schedulers, scalers)):
            params = ensemble_model.get_member_params(m)
            t_loss, t_acc = train_member_one_epoch(
                ensemble_model, m, train_loader, opt, sched, criterion, scaler, params)
            v_acc, v_f1, v_preds, v_labels, v_softmax = evaluate_member_lora(
                ensemble_model, m, val_loader)
            history["train_loss"][m].append(t_loss)
            history["train_acc"][m].append(t_acc)
            history["val_acc"][m].append(v_acc)
            history["val_f1"][m].append(v_f1)
            all_softmax.append(v_softmax)
            all_preds.append(v_preds)
            all_labels_e = v_labels
            print(f"  M{m+1}: loss={t_loss:.4f} t_acc={t_acc:.4f} v_acc={v_acc:.4f} F1={v_f1:.4f} LR={opt.param_groups[0]['lr']:.2e}")

        ens_sm   = np.stack(all_softmax).mean(0)
        ens_pred = ens_sm.argmax(1)
        ens_acc  = accuracy_score(all_labels_e, ens_pred)
        ens_f1   = f1_score(all_labels_e, ens_pred, average="macro", zero_division=0)
        history["ensemble_acc"].append(ens_acc)
        history["ensemble_f1"].append(ens_f1)
        print(f"  ENSEMBLE: acc={ens_acc:.4f} F1={ens_f1:.4f}  [{time.time()-t0:.1f}s]")

    # Final evaluation
    print("\n[INFO] Final evaluation ...")
    fin_sm, fin_preds, fin_accs = [], [], []
    for m in range(CONFIG["n_members"]):
        v_acc, v_f1, v_preds, v_labels, v_softmax = evaluate_member_lora(
            ensemble_model, m, val_loader)
        fin_sm.append(v_softmax); fin_preds.append(v_preds); fin_accs.append(v_acc)
        print(f"  M{m+1}: acc={v_acc:.4f} F1={v_f1:.4f}")
    fin_labels = v_labels

    ens_sm   = np.stack(fin_sm).mean(0)
    ens_pred = ens_sm.argmax(1)
    ens_acc  = accuracy_score(fin_labels, ens_pred)
    ens_f1   = f1_score(fin_labels, ens_pred, average="macro", zero_division=0)
    ens_prec = precision_score(fin_labels, ens_pred, average="macro", zero_division=0)
    ens_rec  = recall_score(fin_labels, ens_pred, average="macro", zero_division=0)
    ens_ece  = compute_ece(ens_sm, fin_labels)
    D = pairwise_disagreement(fin_preds)
    C = pairwise_cosine_similarity(fin_sm)
    avg_dis  = D[np.triu_indices(CONFIG["n_members"], k=1)].mean() if CONFIG["n_members"]>1 else 0.0
    avg_cos  = C[np.triu_indices(CONFIG["n_members"], k=1)].mean() if CONFIG["n_members"]>1 else 1.0
    cm = confusion_matrix(fin_labels, ens_pred)

    print(f"\n  ENSEMBLE FINAL:")
    print(f"    Accuracy  : {ens_acc:.4f}")
    print(f"    F1 (macro): {ens_f1:.4f}")
    print(f"    Precision : {ens_prec:.4f}")
    print(f"    Recall    : {ens_rec:.4f}")
    print(f"    ECE       : {ens_ece:.4f}")
    print(f"    Avg Disagreement: {avg_dis:.4f}")
    print(f"    Avg Cosine Sim  : {avg_cos:.4f}")

    out = CONFIG["output_dir"]
    plot_accuracy_f1(history, os.path.join(out,"01_accuracy_f1_per_epoch.png"))
    plot_loss(history, os.path.join(out,"01b_training_loss.png"))
    plot_heatmap(D, "Prediction Disagreement (LoRA Ensemble)", "YlOrRd",
                 os.path.join(out,"02_prediction_disagreement.png"), 0, 0.5)
    plot_heatmap(C, "Cosine Similarity of Softmax Outputs (LoRA Ensemble)", "Blues",
                 os.path.join(out,"03_cosine_similarity.png"), 0, 1)
    plot_reliability(ens_sm, fin_labels, "Reliability Diagram - LoRA Ensemble",
                     os.path.join(out,"04_reliability_diagram_ensemble.png"))
    for m, sm in enumerate(fin_sm):
        plot_reliability(sm, fin_labels, f"Reliability Diagram - LoRA M{m+1}",
                         os.path.join(out,f"04b_reliability_M{m+1}.png"))
    plot_confusion(cm, CIFAR100_CLASSES, "Confusion Matrix - LoRA Ensemble (CIFAR-100)",
                   os.path.join(out,"05_confusion_matrix.png"))
    plot_bar(fin_accs, ens_acc, os.path.join(out,"06_member_vs_ensemble.png"))
    plot_lora_params(ensemble_model, os.path.join(out,"07_lora_weight_norms.png"))

    results = {
        "method": "LoRA_Ensemble",
        "n_members": CONFIG["n_members"],
        "epochs": CONFIG["epochs"],
        "lora_rank": CONFIG["lora_rank"],
        "lora_gain": CONFIG["lora_gain"],
        "ensemble": {
            "accuracy": float(ens_acc), "f1_macro": float(ens_f1),
            "precision": float(ens_prec), "recall": float(ens_rec),
            "ece": float(ens_ece),
        },
        "members": [{"member": m+1, "accuracy": float(fin_accs[m])}
                    for m in range(CONFIG["n_members"])],
        "diversity": {
            "avg_pairwise_disagreement": float(avg_dis),
            "avg_pairwise_cosine_sim":   float(avg_cos),
            "disagreement_matrix": D.tolist(),
            "cosine_similarity_matrix": C.tolist(),
        },
        "history": {
            "ensemble_acc": history["ensemble_acc"],
            "ensemble_f1":  history["ensemble_f1"],
            "val_acc_per_member": history["val_acc"],
        }
    }
    rpath = os.path.join(out,"results_lora_ensemble.json")
    with open(rpath,"w") as f: json.dump(results, f, indent=2)
    print(f"\n[DONE] Results -> {rpath}")
    print(f"[DONE] Plots   -> {out}")

if __name__ == "__main__":
    main()
