"""
Robustness Evaluation Script: Compare Original U-Net vs BO-UNet
across both the original (in-distribution) and new (OOD) datasets.

Metrics: Binary IoU (Jaccard), Dice Coefficient, Combined Fitness
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.backend import clear_session
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import BinaryIoU
from data_preparation import DataLoader, split_data_train_test
from unet_model_recipe import unet_model
from bo_search import custom_loss, calculate_fitness

SCRIPT_PATH = os.path.dirname(__file__)

# --- Paths ---
ORIGINAL_DATA = os.path.join(SCRIPT_PATH, "..", "data", "kaggle_3m_backup")
OOD_DATA = os.path.join(SCRIPT_PATH, "..", "data", "kaggle_tumor_2d")
VANILLA_MODEL_PATH = os.path.join(SCRIPT_PATH, "..", "models", "unet_brain_segmentation.h5")
BO_UNET_MODEL_PATH = os.path.join(SCRIPT_PATH, "..", "models", "bo_unet_optimized.h5")
TOP_ARCH_FILE = os.path.join(SCRIPT_PATH, "..", "models", "top_5_architectures.json")

# --- Load best BO-UNet architecture ---
with open(TOP_ARCH_FILE, "r") as f:
    best_arch = json.load(f)[0]["filters_list"]
print(f"BO-UNet Architecture: {best_arch}")


def compute_metrics(y_true, y_pred_raw):
    """Compute DSC, JI (IoU), and Combined Fitness on numpy arrays."""
    y_pred = (y_pred_raw > 0.5).astype(np.float32)
    y_true_f = y_true.flatten().astype(np.float32)
    y_pred_f = y_pred.flatten().astype(np.float32)

    intersection = np.sum(y_true_f * y_pred_f)
    union = np.sum(y_true_f) + np.sum(y_pred_f) - intersection

    dsc = (2. * intersection + 1e-5) / (np.sum(y_true_f) + np.sum(y_pred_f) + 1e-5)
    ji = (intersection + 1e-5) / (union + 1e-5)
    fitness = (dsc + ji) / 2.0

    return {"DSC (Dice)": dsc, "JI (IoU)": ji, "Fitness": fitness}


def evaluate_model_on_dataset(model, dataset_path, img_size, dataset_name):
    """Load a dataset, split, predict, and compute metrics."""
    print(f"\n{'='*60}")
    print(f"  Evaluating on: {dataset_name}")
    print(f"  Dataset path:  {dataset_path}")
    print(f"  Image size:    {img_size}")
    print(f"{'='*60}")

    data_loader = DataLoader(dataset_path=dataset_path)
    n_files = len(data_loader.image_files)
    print(f"  Found {n_files} image-mask pairs.")

    if n_files == 0:
        print("  WARNING: No files found! Skipping.")
        return None

    images, masks = data_loader.load_data(img_size=img_size)
    _, images_test, _, masks_test = split_data_train_test(images, masks)

    print(f"  Test set size: {len(images_test)} images")

    # Predict
    predictions = model.predict(images_test, batch_size=16, verbose=0)

    # Compute metrics
    metrics = compute_metrics(masks_test, predictions)
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    return metrics


if __name__ == "__main__":
    results = {}

    # ================================================================
    # 1. Vanilla U-Net (256x256, symmetric [32, 64, 128, 256, 512])
    # ================================================================
    print("\n" + "#"*60)
    print("#  MODEL 1: Vanilla U-Net (Original)")
    print("#"*60)

    clear_session()
    vanilla_model = unet_model(input_size=(256, 256, 3), starting_filters=32)
    vanilla_model.load_weights(VANILLA_MODEL_PATH)
    vanilla_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=[BinaryIoU(name="iou")])

    results["Vanilla U-Net | Original Dataset"] = evaluate_model_on_dataset(
        vanilla_model, ORIGINAL_DATA, (256, 256), "Original LGG Dataset (In-Distribution)"
    )
    results["Vanilla U-Net | OOD Dataset"] = evaluate_model_on_dataset(
        vanilla_model, OOD_DATA, (256, 256), "Nikhil Tomar Dataset (Out-of-Distribution)"
    )

    del vanilla_model

    # ================================================================
    # 2. BO-UNet (224x224, asymmetric from bo_search)
    # ================================================================
    print("\n" + "#"*60)
    print(f"#  MODEL 2: BO-UNet (Optimized) - Filters: {best_arch}")
    print("#"*60)

    clear_session()
    bo_model = unet_model(input_size=(224, 224, 3), filters_list=best_arch)
    bo_model.load_weights(BO_UNET_MODEL_PATH)
    bo_model.compile(optimizer='adam', loss=custom_loss, metrics=[calculate_fitness])

    results["BO-UNet | Original Dataset"] = evaluate_model_on_dataset(
        bo_model, ORIGINAL_DATA, (224, 224), "Original LGG Dataset (In-Distribution)"
    )
    results["BO-UNet | OOD Dataset"] = evaluate_model_on_dataset(
        bo_model, OOD_DATA, (224, 224), "Nikhil Tomar Dataset (Out-of-Distribution)"
    )

    del bo_model

    # ================================================================
    # Summary Table
    # ================================================================
    print("\n\n" + "="*70)
    print("  ROBUSTNESS COMPARISON SUMMARY")
    print("="*70)
    print(f"{'Model + Dataset':<40} {'DSC':>8} {'JI(IoU)':>8} {'Fitness':>8}")
    print("-"*70)
    for label, metrics in results.items():
        if metrics:
            print(f"{label:<40} {metrics['DSC (Dice)']:>8.4f} {metrics['JI (IoU)']:>8.4f} {metrics['Fitness']:>8.4f}")
        else:
            print(f"{label:<40} {'N/A':>8} {'N/A':>8} {'N/A':>8}")
    print("="*70)

    # Save results to JSON
    output_path = os.path.join(SCRIPT_PATH, "..", "models", "robustness_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to {output_path}")
