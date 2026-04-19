"""
Mixed-Dataset Training: Train BO-UNet on combined LGG + Nikhil Tomar datasets
to achieve cross-domain robustness.

Uses the best architecture from BO search: [64, 128, 64, 256, 512]
with optimized weight decay (Bayesian regularization).
Simplified version: direct model.fit without custom generators.
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from tensorflow.keras.backend import clear_session
from data_preparation import DataLoader, split_data_train_test
from unet_model_recipe import unet_model
from bo_search import custom_loss, calculate_fitness

SCRIPT_PATH = os.path.dirname(__file__)

# --- Paths ---
ORIGINAL_DATA = os.path.join(SCRIPT_PATH, "..", "data", "kaggle_3m_backup")
OOD_DATA = os.path.join(SCRIPT_PATH, "..", "data", "kaggle_tumor_2d")
TOP_ARCH_FILE = os.path.join(SCRIPT_PATH, "..", "models", "top_5_architectures.json")

# --- Config ---
IMG_SIZE = (224, 224)
EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

# --- Load best architecture ---
with open(TOP_ARCH_FILE, "r") as f:
    best_arch = json.load(f)[0]["filters_list"]
print(f"Using BO-UNet Architecture: {best_arch}")


def add_weight_decay(model, weight_decay):
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Conv2D):
            layer.kernel_regularizer = l2(weight_decay)
    return model


def compute_metrics(y_true, y_pred_raw):
    y_pred = (y_pred_raw > 0.5).astype(np.float32)
    y_true_f = y_true.flatten().astype(np.float32)
    y_pred_f = y_pred.flatten().astype(np.float32)
    intersection = np.sum(y_true_f * y_pred_f)
    union = np.sum(y_true_f) + np.sum(y_pred_f) - intersection
    dsc = (2. * intersection + 1e-5) / (np.sum(y_true_f) + np.sum(y_pred_f) + 1e-5)
    ji = (intersection + 1e-5) / (union + 1e-5)
    return {"DSC": dsc, "JI": ji, "Fitness": (dsc + ji) / 2.0}


if __name__ == "__main__":
    print("=" * 60)
    print("  MIXED-DATASET TRAINING FOR CROSS-DOMAIN ROBUSTNESS")
    print("=" * 60)

    # 1. Load both datasets
    print("\nLoading Original LGG Dataset...")
    loader_orig = DataLoader(dataset_path=ORIGINAL_DATA)
    images_orig, masks_orig = loader_orig.load_data(img_size=IMG_SIZE)
    print(f"  Loaded {len(images_orig)} samples from LGG.")

    print("Loading Nikhil Tomar OOD Dataset...")
    loader_ood = DataLoader(dataset_path=OOD_DATA)
    images_ood, masks_ood = loader_ood.load_data(img_size=IMG_SIZE)
    print(f"  Loaded {len(images_ood)} samples from Nikhil Tomar.")

    # 2. Merge datasets
    images_all = np.concatenate([images_orig, images_ood], axis=0)
    masks_all = np.concatenate([masks_orig, masks_ood], axis=0)
    print(f"\nCombined dataset: {len(images_all)} total samples")

    # Shuffle the combined dataset
    indices = np.random.RandomState(42).permutation(len(images_all))
    images_all = images_all[indices]
    masks_all = masks_all[indices]

    # 3. Split into train/val
    X_train, X_val, y_train, y_val = split_data_train_test(images_all, masks_all)
    print(f"Train: {len(X_train)} | Val: {len(X_val)}")

    # Keep separate test sets for per-domain evaluation
    _, X_test_orig, _, y_test_orig = split_data_train_test(images_orig, masks_orig)
    _, X_test_ood, _, y_test_ood = split_data_train_test(images_ood, masks_ood)

    # Free memory
    del images_orig, masks_orig, images_ood, masks_ood, images_all, masks_all
    import gc; gc.collect()

    # 4. Build model
    clear_session()
    model = unet_model(input_size=(*IMG_SIZE, 3), filters_list=best_arch)
    model = add_weight_decay(model, WEIGHT_DECAY)
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=[calculate_fitness]
    )

    # 5. Train directly
    checkpoint_path = os.path.join(SCRIPT_PATH, "..", "models", "bo_unet_mixed.h5")
    callbacks = [
        ModelCheckpoint(checkpoint_path, monitor='val_calculate_fitness', mode='max',
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_calculate_fitness', mode='max', patience=7,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_calculate_fitness', mode='max', factor=0.5,
                          patience=3, min_lr=1e-6, verbose=1),
    ]

    print("\nStarting Mixed-Dataset Training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=callbacks,
        verbose=1
    )

    # 6. Evaluate on each domain separately
    print("\n" + "=" * 60)
    print("  PER-DOMAIN EVALUATION")
    print("=" * 60)

    pred_orig = model.predict(X_test_orig, batch_size=16, verbose=0)
    m_orig = compute_metrics(y_test_orig, pred_orig)
    print(f"\nOriginal LGG Dataset:  DSC={m_orig['DSC']:.4f}  JI={m_orig['JI']:.4f}  Fitness={m_orig['Fitness']:.4f}")

    pred_ood = model.predict(X_test_ood, batch_size=16, verbose=0)
    m_ood = compute_metrics(y_test_ood, pred_ood)
    print(f"Nikhil Tomar Dataset:  DSC={m_ood['DSC']:.4f}  JI={m_ood['JI']:.4f}  Fitness={m_ood['Fitness']:.4f}")

    results = {
        "BO-UNet Mixed | Original LGG": m_orig,
        "BO-UNet Mixed | Nikhil Tomar": m_ood,
    }
    results_path = os.path.join(SCRIPT_PATH, "..", "models", "mixed_training_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nModel saved to {checkpoint_path}")
    print(f"Results saved to {results_path}")
    print("Done!")
