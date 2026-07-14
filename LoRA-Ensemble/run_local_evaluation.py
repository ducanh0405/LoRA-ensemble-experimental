import os
import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import sys
import json

# Constants
NUM_CLASSES = 7
N_MEMBERS = 16
BATCH_SIZE = 16

CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
PALETTE = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

DATA_DIR = r"e:\NCKH\LoRA ensemble ( experimental )\kaggle_experiment\dataset"
WEIGHTS_DIR = r"e:\NCKH\LoRA ensemble ( experimental )\kaggle_experiment\model weight"
IMG_DIR = r"e:\NCKH\LoRA ensemble ( experimental )\img"

if not os.path.exists(IMG_DIR):
    os.makedirs(IMG_DIR)

EXPLICIT_WEIGHT_FILE = os.path.join(WEIGHTS_DIR, "Deep_Ensemble_ViT_base_32_16_members_HAM10000_settings_explicit1.pt")
LORA_WEIGHT_FILE = os.path.join(WEIGHTS_DIR, "LoRA_Former_ViT_base_32_16_members_HAM10000_settings_LoRA1.pt")

sys.path.append(r"e:\NCKH\LoRA ensemble ( experimental )\LoRA-Ensemble")
from models.vision_transformer import VisionTransformer, VisionTransformerEnsemble
from models.lora_ensemble import LoRAEnsemble

def pairwise_disagreement(preds_list):
    n = len(preds_list)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = (preds_list[i] != preds_list[j]).mean()
            D[i, j] = D[j, i] = d
    return D

def pairwise_cosine_similarity(softmax_list):
    n = len(softmax_list)
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            a = softmax_list[i].flatten()
            b = softmax_list[j].flatten()
            C[i, j] = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
    return C

def compute_ece(softmax_arr, labels, n_bins=15):
    confs = softmax_arr.max(1)
    preds = softmax_arr.argmax(1)
    accs = (preds == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for k, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        m = (confs > lo) & (confs <= hi)
        if m.sum() > 0:
            b_acc = accs[m].mean()
            b_conf = confs[m].mean()
            prop = m.mean()
            ece += np.abs(b_conf - b_acc) * prop
    return ece

def plot_heatmap(M, title, cmap, path, vmin=0, vmax=1):
    n = M.shape[0]
    labels = [f'M{i + 1}' for i in range(n)]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    thresh = (vmax + vmin) / 2
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f'{M[i, j]:.3f}', ha='center', va='center', color='white' if M[i, j] > thresh else 'black', fontsize=9)
    ax.set(title=title, xlabel='Member', ylabel='Member')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_reliability(softmax_arr, labels, title, path, n_bins=15):
    confs = softmax_arr.max(1)
    preds = softmax_arr.argmax(1)
    accs = (preds == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    b_acc = np.zeros(n_bins)
    for k, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        m = (confs > lo) & (confs <= hi)
        if m.sum() > 0:
            b_acc[k] = accs[m].mean()
    ece = compute_ece(softmax_arr, labels, n_bins)
    centers = (bins[:-1] + bins[1:]) / 2
    w = 0.8 / n_bins
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.bar(centers, b_acc, width=w, color='mediumpurple', alpha=0.7, label='Accuracy')
    ax.bar(centers, np.abs(b_acc - centers), bottom=np.minimum(b_acc, centers), width=w, color='tomato', alpha=0.5, label='Gap')
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect')
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Confidence', ylabel='Accuracy', title=f'{title}\nECE = {ece:.4f}')
    ax.set_aspect('equal')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_confusion_matrix_custom(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap='Purples')
    plt.colorbar(im, ax=ax)
    ticks = np.arange(len(classes))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(classes, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(classes, fontsize=10)
    ax.set(title=title, xlabel='Predicted', ylabel='True')
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_bar(member_accs, ens_acc, path):
    fig, ax = plt.subplots(figsize=(10, 5))
    lbls = [f'M{i + 1}' for i in range(len(member_accs))] + ['Ensemble']
    vals = list(member_accs) + [ens_acc]
    cols = [PALETTE[i % len(PALETTE)] for i in range(len(member_accs))] + ['#333333']
    bars = ax.bar(lbls, vals, color=cols, edgecolor='white')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    ax.set(ylim=(0, max(vals) + 0.1), ylabel='Accuracy', title='Member vs Ensemble Accuracy')
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

class HAM10000Dataset(Dataset):
    def __init__(self, data_dir, transform=None, is_train=False):
        self.data_dir = data_dir
        self.transform = transform
        self.csv_path = os.path.join(data_dir, "HAM10000_metadata.csv")
        self.image_dir_1 = os.path.join(data_dir, "HAM10000_images_part_1")
        self.image_dir_2 = os.path.join(data_dir, "HAM10000_images_part_2")
        
        df = pd.read_csv(self.csv_path)
        
        disease_to_index = {
            'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3,
            'mel': 4, 'nv': 5, 'vasc': 6
        }
        df['label'] = df['dx'].map(disease_to_index)
        
        df["labels"] = df.groupby("dx", sort=False).ngroup()
        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["labels"], random_state=42)
        
        if is_train:
            self.df = train_df.reset_index(drop=True)
        else:
            self.df = test_df.reset_index(drop=True)
            
        print(f"Dataset mode: {'Train' if is_train else 'Evaluation'}")
            
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        img_name = f"{self.df.loc[idx, 'image_id']}.jpg"
        
        img_path = os.path.join(self.image_dir_1, img_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(self.image_dir_2, img_name)
            
        image = Image.open(img_path).convert('RGB')
        label = self.df.loc[idx, 'label']
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[194.7913/255, 139.3656/255, 145.6066/255], 
                         std=[36.0171/255, 38.9144/255, 43.3594/255])
])

val_dataset = HAM10000Dataset(DATA_DIR, transform=eval_transform, is_train=False)
dataloader_standard = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
dataloader_brier = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

def evaluate_model(model, dataloader_standard, dataloader_brier, model_name, is_lora=False):
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    print(f"\\nEvaluating model: {model_name}...")
    
    with torch.no_grad():
        all_member_preds = [[] for _ in range(N_MEMBERS)]
        all_member_probs = [[] for _ in range(N_MEMBERS)]
        
        for images, labels in tqdm(dataloader_standard, desc="Evaluating (Batched)"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            
            probs = torch.softmax(outputs, dim=-1) # [N_MEMBERS, Batch, Classes]
            avg_probs = probs.mean(dim=0)          # [Batch, Classes]
            
            preds = torch.argmax(avg_probs, dim=-1)
            member_preds = torch.argmax(probs, dim=-1) # [N_MEMBERS, Batch]
            
            for m in range(N_MEMBERS):
                all_member_preds[m].extend(member_preds[m].cpu().numpy())
                all_member_probs[m].append(probs[m].cpu().numpy())
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.append(avg_probs.cpu().numpy())
            
    # Process matrices for plotting
    for m in range(N_MEMBERS):
        all_member_probs[m] = np.concatenate(all_member_probs[m], axis=0) # [Samples, Classes]
        
    all_probs_np = np.concatenate(all_probs, axis=0)
    all_labels_np = np.array(all_labels)
    all_member_preds_np = np.array(all_member_preds) # [N_MEMBERS, Samples]
    
    acc_ens = accuracy_score(all_labels_np, all_preds)
    b_acc_ens = balanced_accuracy_score(all_labels_np, all_preds)
    f1_ens = f1_score(all_labels_np, all_preds, average='macro')
    ece_ens = compute_ece(all_probs_np, all_labels_np, 15)
    
    # Calculate Disagreement and Cosine Similarity
    D = pairwise_disagreement([all_member_preds_np[m] for m in range(N_MEMBERS)])
    C = pairwise_cosine_similarity([all_member_probs[m] for m in range(N_MEMBERS)])
    avg_dis = D[np.triu_indices(N_MEMBERS, k=1)].mean()
    avg_cos = C[np.triu_indices(N_MEMBERS, k=1)].mean()
    
    print(f"\\n--- INDIVIDUAL RESULTS (16 MEMBERS) ---")
    member_accuracies = []
    member_f1s = []
    for m in range(N_MEMBERS):
        m_acc = accuracy_score(all_labels_np, all_member_preds[m])
        m_f1 = f1_score(all_labels_np, all_member_preds[m], average='macro')
        member_accuracies.append(m_acc)
        member_f1s.append(m_f1)
        print(f"Member {m+1:02d} | Acc: {m_acc:.4f} | F1: {m_f1:.4f}")
        
    print(f"\\n--- ENSEMBLE RESULTS FOR {model_name} ---")
    print(f"Accuracy:            {acc_ens:.4f}")
    print(f"Balanced Accuracy:   {b_acc_ens:.4f}")
    print(f"F1-Macro:            {f1_ens:.4f}")
    print(f"ECE:                 {ece_ens:.4f}")
    print(f"Avg Pairwise Disagree: {avg_dis:.4f}")
    print(f"Avg Cosine Sim:        {avg_cos:.4f}")
    print(f"{'-'*50}\\n")
    
    # Plotting
    prefix = "explicit" if not is_lora else "lora"
    plot_heatmap(D, f"Prediction Disagreement ({model_name})", "YlOrRd", os.path.join(IMG_DIR, f"{prefix}_01_disagreement.png"), 0, 0.5)
    plot_heatmap(C, f"Cosine Similarity of Softmax ({model_name})", "Blues", os.path.join(IMG_DIR, f"{prefix}_02_cosine_similarity.png"), 0, 1)
    plot_reliability(all_probs_np, all_labels_np, f"Reliability Diagram - {model_name}", os.path.join(IMG_DIR, f"{prefix}_03_reliability_ensemble.png"))
    plot_confusion_matrix_custom(confusion_matrix(all_labels_np, all_preds), CLASSES, f"Confusion Matrix - {model_name}", os.path.join(IMG_DIR, f"{prefix}_04_confusion_matrix.png"))
    plot_bar(member_accuracies, acc_ens, os.path.join(IMG_DIR, f"{prefix}_05_member_vs_ensemble.png"))
    
    # Save Results JSON
    results = {
        "method": model_name,
        "n_members": N_MEMBERS,
        "ensemble": {
            "accuracy": float(acc_ens), "f1_macro": float(f1_ens), "ece": float(ece_ens)
        },
        "members": [{"member": m+1, "accuracy": float(member_accuracies[m])} for m in range(N_MEMBERS)],
        "diversity": {
            "avg_pairwise_disagreement": float(avg_dis),
            "avg_pairwise_cosine_sim": float(avg_cos),
        }
    }
    with open(os.path.join(IMG_DIR, f"{prefix}_results.json"), "w") as f:
        json.dump(results, f, indent=2)

print("="*60)
print("1. EVALUATING EXPLICIT ENSEMBLE")
print("="*60)

explicit_model = VisionTransformerEnsemble(n_members=N_MEMBERS, n_classes=NUM_CLASSES, config='base', patch_size=32)
print(f"Loading weights file: Deep_Ensemble_ViT_base_32_16_members_HAM10000_settings_explicit1.pt")
try:
    state = torch.load(EXPLICIT_WEIGHT_FILE, map_location='cpu', weights_only=True)
    explicit_model.set_params(state)
    print("Successfully loaded state_dict into Explicit Ensemble!")
    explicit_model = explicit_model.to(device)
    evaluate_model(explicit_model, dataloader_standard, dataloader_brier, "Explicit Ensemble", is_lora=False)
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"Error loading Explicit Ensemble: {e}")

del explicit_model
if 'state' in locals():
    del state
torch.cuda.empty_cache() if torch.cuda.is_available() else None

print("\\n" + "="*60)
print("2. EVALUATING LORA ENSEMBLE")
print("="*60)

vit_backbone = VisionTransformer(NUM_CLASSES, 'base', 32).to(device)
lora_model = LoRAEnsemble(vit_backbone, rank=4, n_members=N_MEMBERS)

print(f"Loading weights file: LoRA_Former_ViT_base_32_16_members_HAM10000_settings_LoRA1.pt")
try:
    lora_state = torch.load(LORA_WEIGHT_FILE, map_location='cpu', weights_only=True)
    lora_model.set_params(lora_state)
    print("Successfully loaded state_dict into LoRA Ensemble!")
    
    evaluate_model(lora_model, dataloader_standard, dataloader_brier, "LoRA Ensemble", is_lora=True)
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"Error loading LoRA Ensemble: {e}")
