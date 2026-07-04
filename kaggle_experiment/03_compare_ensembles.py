# %% [markdown]
# # 03: Ensemble Comparison (Deep Ensemble vs LoRA Ensemble) on CIFAR-100
# This notebook loads the saved result JSONs from both methods, prints a comprehensive summary table, and plots comparative dashboards on CIFAR-100.

# %%
# CELL 1: Imports and Configurations
import os, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────
RESULTS = {
    "Deep_Ensemble": "/kaggle/working/implicit_ensemble/results_deep_ensemble.json",
    "LoRA_Ensemble": "/kaggle/working/lora_ensemble/results_lora_ensemble.json",
}
OUTPUT_DIR = "/kaggle/working/comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Colors
COLOR_DEEP = "#E74C3C"   # red
COLOR_LORA = "#3498DB"   # blue
COLORS = {"Deep_Ensemble": COLOR_DEEP, "LoRA_Ensemble": COLOR_LORA}
LABELS = {"Deep_Ensemble": "Deep Ensemble", "LoRA_Ensemble": "LoRA Ensemble"}

# %%
# CELL 2: Data Loading Helpers
def load_results(paths: dict) -> dict:
    data = {}
    for key, path in paths.items():
        if not os.path.exists(path):
            print(f"[WARNING] File not found: {path}")
            print(f"          Skipping {key}. Run the corresponding training script first.")
            continue
        with open(path) as f:
            data[key] = json.load(f)
        print(f"[INFO] Loaded: {path}")
    return data

def get_metric(data: dict, method: str, metric: str, default=0.0):
    try:
        return data[method]["ensemble"][metric]
    except (KeyError, TypeError):
        return default

def get_history(data: dict, method: str, key: str):
    try:
        return data[method]["history"][key]
    except (KeyError, TypeError):
        return []

def get_diversity(data: dict, method: str, key: str, default=0.0):
    try:
        return data[method]["diversity"][key]
    except (KeyError, TypeError):
        return default

def get_member_accs(data: dict, method: str):
    try:
        return [m["accuracy"] for m in data[method]["members"]]
    except (KeyError, TypeError):
        return []

# %%
# CELL 3: Core Metric Comparison Plots
def plot_metrics_bar(data: dict, path: str):
    metrics   = ["accuracy", "f1_macro", "precision", "recall"]
    m_labels  = ["Accuracy", "F1 (Macro)", "Precision", "Recall"]
    methods   = list(data.keys())

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(metrics))
    w = 0.35
    n = len(methods)
    offsets = np.linspace(-w*(n-1)/2, w*(n-1)/2, n)

    for i, (method, off) in enumerate(zip(methods, offsets)):
        vals = [get_metric(data, method, m) for m in metrics]
        bars = ax.bar(x + off, vals, width=w*0.9,
                      color=COLORS.get(method, f"C{i}"),
                      label=LABELS.get(method, method),
                      edgecolor="white", linewidth=1.2, alpha=0.9)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x); ax.set_xticklabels(m_labels, fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Ensemble Performance Comparison: Deep Ensemble vs LoRA Ensemble\n(CIFAR-100)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

# %%
# CELL 4: ECE Calibration Comparison Plot
def plot_ece_comparison(data: dict, path: str):
    methods = list(data.keys())
    ece_vals = [get_metric(data, m, "ece") for m in methods]
    labels   = [LABELS.get(m, m) for m in methods]
    colors   = [COLORS.get(m, f"C{i}") for i, m in enumerate(methods)]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, ece_vals, color=colors, edgecolor="white", linewidth=1.2, alpha=0.9)
    for bar, v in zip(bars, ece_vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                f"{v:.4f}", ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("ECE (lower is better)", fontsize=12)
    ax.set_title("Calibration Comparison (ECE)\nDeep Ensemble vs LoRA Ensemble",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(ece_vals)*1.4 if max(ece_vals) > 0 else 0.5)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

# %%
# CELL 5: Training History Comparison
def plot_history_comparison(data: dict, path: str):
    methods = list(data.keys())
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Ensemble Accuracy & F1 per Epoch Comparison (CIFAR-100)", fontsize=14, fontweight="bold")

    for ax_idx, (metric_key, ylabel, title) in enumerate([
        ("ensemble_acc", "Accuracy", "Validation Accuracy"),
        ("ensemble_f1",  "F1 Macro", "Validation F1 (Macro)"),
    ]):
        ax = axes[ax_idx]
        for method in methods:
            hist = get_history(data, method, metric_key)
            if hist:
                epochs = range(1, len(hist)+1)
                ax.plot(epochs, hist, "-o", color=COLORS.get(method, "gray"),
                        linewidth=2.5, markersize=6, label=LABELS.get(method, method))
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel, ylim=(0, 1))
        ax.legend(fontsize=10); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

# %%
# CELL 6: Diversity Scatter Plot
def plot_diversity_scatter(data: dict, path: str):
    methods = list(data.keys())
    fig, ax = plt.subplots(figsize=(7, 6))

    for method in methods:
        dis = get_diversity(data, method, "avg_pairwise_disagreement")
        cos = get_diversity(data, method, "avg_pairwise_cosine_sim")
        ax.scatter(cos, dis, s=250, color=COLORS.get(method, "gray"),
                   label=LABELS.get(method, method), zorder=5,
                   edgecolors="white", linewidths=1.5)
        ax.annotate(LABELS.get(method, method),
                    (cos, dis), textcoords="offset points",
                    xytext=(10, 5), fontsize=10)

    ax.set_xlabel("Avg Pairwise Cosine Similarity (lower = more diverse)", fontsize=11)
    ax.set_ylabel("Avg Pairwise Disagreement (higher = more diverse)", fontsize=11)
    ax.set_title("Member Diversity: Disagreement vs Cosine Similarity (CIFAR-100)",
                 fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3); ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

# %%
# CELL 7: Pairwise Heatmaps Comparison
def plot_disagreement_comparison(data: dict, path: str):
    methods = list(data.keys())
    n = len(methods)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(6*n, 5))
    if n == 1:
        axes = [axes]
    fig.suptitle("Pairwise Prediction Disagreement Matrix Comparison",
                 fontsize=13, fontweight="bold")

    for ax, method in zip(axes, methods):
        D = np.array(get_diversity(data, method, "disagreement_matrix", [[0]]))
        m_n = D.shape[0]
        lbls = [f"M{i+1}" for i in range(m_n)]
        im = ax.imshow(D, cmap="YlOrRd", vmin=0, vmax=0.5)
        plt.colorbar(im, ax=ax, label="Disagreement")
        ax.set_xticks(range(m_n)); ax.set_yticks(range(m_n))
        ax.set_xticklabels(lbls); ax.set_yticklabels(lbls)
        for i in range(m_n):
            for j in range(m_n):
                ax.text(j, i, f"{D[i,j]:.3f}", ha="center", va="center",
                        color="white" if D[i,j]>0.25 else "black", fontsize=11)
        ax.set_title(LABELS.get(method, method), fontsize=12)
        ax.set_xlabel("Member"); ax.set_ylabel("Member")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")


def plot_cosine_comparison(data: dict, path: str):
    methods = list(data.keys())
    n = len(methods)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(6*n, 5))
    if n == 1:
        axes = [axes]
    fig.suptitle("Pairwise Cosine Similarity Matrix Comparison",
                 fontsize=13, fontweight="bold")

    for ax, method in zip(axes, methods):
        C = np.array(get_diversity(data, method, "cosine_similarity_matrix", [[1]]))
        m_n = C.shape[0]
        lbls = [f"M{i+1}" for i in range(m_n)]
        im = ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, label="Cosine Similarity")
        ax.set_xticks(range(m_n)); ax.set_yticks(range(m_n))
        ax.set_xticklabels(lbls); ax.set_yticklabels(lbls)
        for i in range(m_n):
            for j in range(m_n):
                ax.text(j, i, f"{C[i,j]:.3f}", ha="center", va="center",
                        color="white" if C[i,j]>0.7 else "black", fontsize=11)
        ax.set_title(LABELS.get(method, method), fontsize=12)
        ax.set_xlabel("Member"); ax.set_ylabel("Member")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

# %%
# CELL 8: Multi-Metric Radar Chart Comparison
def plot_radar(data: dict, path: str):
    metrics_keys   = ["accuracy", "f1_macro", "precision", "recall"]
    metrics_labels = ["Accuracy", "F1 Macro", "Precision", "Recall"]
    methods = list(data.keys())
    if len(methods) == 0:
        return

    all_ece = [get_metric(data, m, "ece") for m in methods]
    max_ece = max(all_ece) if max(all_ece) > 0 else 1.0
    metrics_keys.append("_ece_inv")
    metrics_labels.append("1-ECE (norm)")

    n_metrics = len(metrics_labels)
    angles = np.linspace(0, 2*np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(metrics_labels, fontsize=11)
    ax.set_ylim(0, 1)

    for method in methods:
        vals = [get_metric(data, method, k) for k in metrics_keys[:-1]]
        ece  = get_metric(data, method, "ece")
        vals.append(1 - ece/max_ece if max_ece > 0 else 1.0)
        vals += vals[:1]
        ax.plot(angles, vals, "-o", color=COLORS.get(method, "gray"),
                linewidth=2, label=LABELS.get(method, method))
        ax.fill(angles, vals, color=COLORS.get(method, "gray"), alpha=0.15)

    ax.set_title("Multi-Metric Radar Comparison\nDeep Ensemble vs LoRA Ensemble (CIFAR-100)",
                 fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

# %%
# CELL 9: Member Level Accuracy and Dashboard Comparison
def plot_member_accuracy_comparison(data: dict, path: str):
    methods = list(data.keys())
    if not methods:
        return

    max_m = max(len(get_member_accs(data, m)) for m in methods)
    if max_m == 0:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(max_m)
    w = 0.35; n = len(methods)
    offsets = np.linspace(-w*(n-1)/2, w*(n-1)/2, n)

    for i, (method, off) in enumerate(zip(methods, offsets)):
        accs = get_member_accs(data, method)
        accs_padded = accs + [np.nan] * (max_m - len(accs))
        vals = [v for v in accs_padded]
        bars = ax.bar(x + off, vals, width=w*0.9,
                      color=COLORS.get(method, f"C{i}"),
                      label=LABELS.get(method, method),
                      edgecolor="white", alpha=0.85)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    for method in methods:
        ens_acc = get_metric(data, method, "accuracy")
        ax.axhline(y=ens_acc, color=COLORS.get(method, "gray"),
                   linestyle="--", linewidth=2, alpha=0.8,
                   label=f"{LABELS.get(method,method)} ensemble")

    ax.set_xticks(x); ax.set_xticklabels([f"Member {i+1}" for i in range(max_m)])
    ax.set(ylim=(0, 1.1), ylabel="Accuracy",
           title="Per-Member Accuracy Comparison (CIFAR-100)\n(Dashed = Ensemble Average)")
    ax.legend(fontsize=9, ncol=2); ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")


def plot_summary_dashboard(data: dict, path: str):
    methods = list(data.keys())
    if not methods:
        return

    fig = plt.figure(figsize=(18, 12))
    fig.suptitle("Complete Comparison Dashboard: Deep Ensemble vs LoRA Ensemble (CIFAR-100)",
                 fontsize=16, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    metric_configs = [
        ("accuracy",  "Accuracy",         gs[0,0], (0.1, 1.0)),
        ("f1_macro",  "F1 Score (Macro)", gs[0,1], (0.1, 1.0)),
        ("precision", "Precision",        gs[0,2], (0.1, 1.0)),
        ("recall",    "Recall",           gs[1,0], (0.1, 1.0)),
        ("ece",       "ECE (lower=better)", gs[1,1], (0.0, 0.4)),
    ]

    for mkey, mlabel, pos, ylim in metric_configs:
        ax = fig.add_subplot(pos)
        vals   = [get_metric(data, m, mkey) for m in methods]
        labels = [LABELS.get(m, m) for m in methods]
        cols   = [COLORS.get(m, "gray") for m in methods]
        bars = ax.bar(labels, vals, color=cols, edgecolor="white", alpha=0.9)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+ylim[1]*0.02,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=10)
        ax.set(title=mlabel, ylim=(ylim[0], ylim[1]))
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_xticklabels(labels, fontsize=9)

    ax = fig.add_subplot(gs[1,2])
    for method in methods:
        dis = get_diversity(data, method, "avg_pairwise_disagreement")
        cos = get_diversity(data, method, "avg_pairwise_cosine_sim")
        ax.scatter(cos, dis, s=200, color=COLORS.get(method, "gray"),
                   label=LABELS.get(method, method), zorder=5,
                   edgecolors="white", linewidths=1.5)
        ax.annotate(LABELS.get(method, method), (cos, dis),
                    textcoords="offset points", xytext=(8, 4), fontsize=9)
    ax.set_xlabel("Cosine Similarity", fontsize=9)
    ax.set_ylabel("Disagreement", fontsize=9)
    ax.set_title("Member Diversity", fontsize=11)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[PLOT] {path}")

# %%
# CELL 10: Summary Reporting and Main Execution Block
def print_summary_table(data: dict):
    print("\n" + "="*75)
    print(f"  {'COMPARISON SUMMARY (CIFAR-100)':^70}")
    print("="*75)
    header = f"{'Metric':<28}" + "".join(f"{LABELS.get(m,m):>20}" for m in data)
    print(header)
    print("-"*75)

    metrics = [
        ("accuracy",  "Accuracy"),
        ("f1_macro",  "F1 Score (Macro)"),
        ("precision", "Precision"),
        ("recall",    "Recall"),
        ("ece",       "ECE (lower=better)"),
    ]
    for mkey, mlabel in metrics:
        row = f"  {mlabel:<26}"
        for m in data:
            v = get_metric(data, m, mkey)
            row += f"{v:>20.4f}"
        print(row)

    print("-"*75)
    print(f"  {'Diversity':<26}")
    for dkey, dlabel in [
        ("avg_pairwise_disagreement", "  Avg Disagreement"),
        ("avg_pairwise_cosine_sim",   "  Avg Cosine Sim"),
    ]:
        row = f"  {dlabel:<26}"
        for m in data:
            v = get_diversity(data, m, dkey)
            row += f"{v:>20.4f}"
        print(row)

    print("-"*75)
    for m in data:
        n_mem  = data[m].get("n_members", "?")
        epochs = data[m].get("epochs", "?")
        print(f"  {LABELS.get(m,m)}: {n_mem} members, {epochs} epochs")
        rank = data[m].get("lora_rank")
        if rank:
            print(f"    LoRA rank={rank}, gain={data[m].get('lora_gain','?')}")

    print("="*75)


def main():
    print("\n" + "="*60)
    print("  ENSEMBLE COMPARISON (Deep vs LoRA) - CIFAR-100")
    print("="*60)

    data = load_results(RESULTS)

    if len(data) == 0:
        print("[ERROR] No result files found. Please run scripts 01 and 02 first.")
        return

    print(f"\n[INFO] Comparing: {list(data.keys())}")

    print_summary_table(data)

    out = OUTPUT_DIR
    plot_metrics_bar(data, os.path.join(out,"01_metrics_comparison.png"))
    plot_ece_comparison(data, os.path.join(out,"02_ece_comparison.png"))
    plot_history_comparison(data, os.path.join(out,"03_accuracy_f1_history.png"))
    plot_diversity_scatter(data, os.path.join(out,"04_diversity_scatter.png"))
    plot_disagreement_comparison(data, os.path.join(out,"05_disagreement_comparison.png"))
    plot_cosine_comparison(data, os.path.join(out,"06_cosine_comparison.png"))
    plot_radar(data, os.path.join(out,"07_radar_chart.png"))
    plot_member_accuracy_comparison(data, os.path.join(out,"08_member_accuracy_comparison.png"))
    plot_summary_dashboard(data, os.path.join(out,"09_summary_dashboard.png"))

    combined_path = os.path.join(out,"comparison_results.json")
    with open(combined_path,"w") as f:
        json.dump(data, f, indent=2)
    print(f"\n[DONE] Combined results -> {combined_path}")
    print(f"[DONE] All comparison plots -> {out}")
    print("\nPlots generated:")
    for fname in sorted(os.listdir(out)):
        if fname.endswith(".png"):
            print(f"  {fname}")

if __name__ == "__main__":
    main()
