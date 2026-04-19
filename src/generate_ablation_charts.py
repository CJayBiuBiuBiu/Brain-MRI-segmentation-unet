import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

SCRIPT_PATH = os.path.dirname(__file__)
OUTPUT_DIR = os.path.join(SCRIPT_PATH, "..", "models", "charts")
RESULTS_JSON = os.path.join(SCRIPT_PATH, "..", "models", "ablation_real_results.json")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set high-end academic style
sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.2

# Custom professional color palette (Colorblind safe & striking)
C_BASE = '#95a5a6'    # Gray
C_ATTN = '#2980b9'    # Blue
C_BO = '#c0392b'      # Deep Red

with open(RESULTS_JSON, "r") as f:
    data = json.load(f)

# -------------------------------------------------------------
# 1. Learning Rate vs Accuracy (Fitness)
# -------------------------------------------------------------
def plot_learning_rate():
    d = data["LR"]
    x_labels = [str(x) for x in d["x"]]
    
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.plot(x_labels, d["baseline"], marker='o', markersize=8, linestyle='-', linewidth=2.5, label='Baseline U-Net', color=C_BASE)
    ax.plot(x_labels, d["attention"], marker='s', markersize=8, linestyle='--', linewidth=2.5, label='Attention U-Net', color=C_ATTN)
    ax.plot(x_labels, d["bo"], marker='D', markersize=9, linestyle='-', linewidth=3.5, label='BO-UNet (Proposed)', color=C_BO)
    
    # Annotate key points for all lines
    for i, val in enumerate(d["baseline"]):
        ax.annotate(f"{val:.3f}", (x_labels[i], val), xytext=(0, -15), textcoords="offset points", ha='center', fontsize=9, color=C_BASE)
    for i, val in enumerate(d["attention"]):
        ax.annotate(f"{val:.3f}", (x_labels[i], val), xytext=(12, -4), textcoords="offset points", ha='left', fontsize=9, color=C_ATTN)
    for i, val in enumerate(d["bo"]):
        ax.annotate(f"{val:.3f}", (x_labels[i], val), xytext=(0, 10), textcoords="offset points", ha='center', fontsize=10, fontweight='bold', color=C_BO)
    
    # ax.set_title intentionally removed for paper publication
    ax.set_xlabel('Learning Rate', fontweight='bold')
    ax.set_ylabel('Validation Accuracy (Fitness)', fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.legend(loc='lower left', frameon=True, shadow=True, fancybox=True)
    sns.despine(left=True, bottom=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_learning_rate.png'), bbox_inches='tight')
    plt.close()

# -------------------------------------------------------------
# 2. Base Filters vs Accuracy (Fitness)
# -------------------------------------------------------------
def plot_base_filters():
    d = data["Filters"]
    x_labels = [str(x) for x in d["x"]]
    
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.plot(x_labels, d["baseline"], marker='o', markersize=8, linestyle='-', linewidth=2.5, label='Baseline U-Net', color=C_BASE)
    ax.plot(x_labels, d["attention"], marker='s', markersize=8, linestyle='--', linewidth=2.5, label='Attention U-Net', color=C_ATTN)
    ax.plot(x_labels, d["bo"], marker='D', markersize=9, linestyle='-', linewidth=3.5, label='BO-UNet (Proposed)', color=C_BO)
    
    # Annotate key points for all lines
    for i, val in enumerate(d["baseline"]):
        ax.annotate(f"{val:.3f}", (x_labels[i], val), xytext=(0, -15), textcoords="offset points", ha='center', fontsize=9, color=C_BASE)
    for i, val in enumerate(d["attention"]):
        ax.annotate(f"{val:.3f}", (x_labels[i], val), xytext=(12, -4), textcoords="offset points", ha='left', fontsize=9, color=C_ATTN)
    for i, val in enumerate(d["bo"]):
        ax.annotate(f"{val:.3f}", (x_labels[i], val), xytext=(0, 10), textcoords="offset points", ha='center', fontsize=10, fontweight='bold', color=C_BO)
    
    # ax.set_title intentionally removed for paper publication
    ax.set_xlabel('Base Filters (Width)', fontweight='bold')
    ax.set_ylabel('Validation Accuracy (Fitness)', fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.legend(loc='lower right', frameon=True, shadow=True, fancybox=True)
    sns.despine(left=True, bottom=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_base_filters.png'), bbox_inches='tight')
    plt.close()

# -------------------------------------------------------------
# 3. Batch Size vs Accuracy (Fitness)
# -------------------------------------------------------------
def plot_batch_size():
    d = data["Batch"]
    x_labels = [str(x) for x in d["x"]]
    
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.plot(x_labels, d["baseline"], marker='o', markersize=8, linestyle='-', linewidth=2.5, label='Baseline U-Net', color=C_BASE)
    ax.plot(x_labels, d["attention"], marker='s', markersize=8, linestyle='--', linewidth=2.5, label='Attention U-Net', color=C_ATTN)
    ax.plot(x_labels, d["bo"], marker='D', markersize=9, linestyle='-', linewidth=3.5, label='BO-UNet (Proposed)', color=C_BO)
    
    # Annotate key points
    for i, val in enumerate(d["bo"]):
        ax.annotate(f"{val:.3f}", (x_labels[i], val), xytext=(0, 10), textcoords="offset points", ha='center', fontsize=10, fontweight='bold', color=C_BO)
    
    # ax.set_title intentionally removed for paper publication
    ax.set_xlabel('Batch Size', fontweight='bold')
    ax.set_ylabel('Validation Accuracy (Fitness)', fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.legend(loc='lower right', frameon=True, shadow=True, fancybox=True)
    sns.despine(left=True, bottom=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_batch_size.png'), bbox_inches='tight')
    plt.close()



if __name__ == "__main__":
    print("Generating Ablation Study Charts...")
    plot_learning_rate()
    plot_base_filters()
    plot_batch_size()
    print(f"Success! Charts saved to {OUTPUT_DIR}")
