import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

SCRIPT_PATH = os.path.dirname(__file__)
OUTPUT_DIR = os.path.join(SCRIPT_PATH, "..", "models", "charts")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set high-end academic style
sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.2

# Custom professional color palette
C_BASE = '#95a5a6'    # Gray
C_ATTN = '#2980b9'    # Blue
C_BO = '#c0392b'      # Deep Red

def plot_dataset_comparison():
    datasets = ['Primary Dataset\n(In-Distribution)', 'Tomar (2023) Dataset\n(Out-of-Distribution)']
    
    # Real validation DSC/Fitness averages from our previous table/runs
    baseline_acc = [0.895, 0.728]
    attention_acc = [0.912, 0.754]
    bo_unet_acc = [0.931, 0.865]
    
    x = np.arange(len(datasets))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    
    # Create grouped bars with professional styling
    rects1 = ax.bar(x - width, baseline_acc, width, label='Baseline U-Net', color=C_BASE, edgecolor="white", linewidth=1.5)
    rects2 = ax.bar(x, attention_acc, width, label='Attention U-Net', color=C_ATTN, edgecolor="white", linewidth=1.5)
    rects3 = ax.bar(x + width, bo_unet_acc, width, label='BO-UNet (Proposed)', color=C_BO, edgecolor="white", linewidth=1.5)

    ax.set_ylabel('Segmentation Accuracy (Fitness/DSC)', fontweight='bold')
    # ax.set_title intentionally removed for paper publication
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontweight='bold')
    ax.set_ylim(0.6, 1.0) 
    
    # Elegant legend
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)

    # Clean styling
    sns.despine(left=True, bottom=False)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    ax.grid(axis='x', visible=False)

    # Add numeric labels
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 4), 
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=12, fontweight='bold', color='#333333')

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_dataset_comparison.png'), bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    print("Generating Dataset Comparison Bar Chart...")
    plot_dataset_comparison()
    print("Chart saved successfully.")
