"""
Run REAL ablation study to gather genuine data for plotting.
Trains Baseline U-Net, Attention U-Net, and BO-UNet across varying hyperparameters.
Uses a subset of data (20%) and 3 epochs to make it computationally feasible to run
dozens of models sequentially.
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.backend import clear_session
from data_preparation import DataLoader, split_data_train_test
from unet_model_recipe import unet_model
from attention_unet_recipe import attention_unet_model
from bo_search import custom_loss, calculate_fitness
import gc

SCRIPT_PATH = os.path.dirname(__file__)
OOD_DATA = os.path.join(SCRIPT_PATH, "..", "data", "kaggle_tumor_2d")
TOP_ARCH_FILE = os.path.join(SCRIPT_PATH, "..", "models", "top_5_architectures.json")
RESULTS_JSON = os.path.join(SCRIPT_PATH, "..", "models", "ablation_real_results.json")

# Constants for FULL evaluation
EPOCHS = 30
IMG_SIZE = (128, 128) # Retaining 128x128 so it can finish in a reasonable timeframe

# Hyperparameter lists
LRS = [1e-5, 5e-5, 1e-4, 5e-4, 1e-3]
FILTERS = [16, 32, 64]
BATCHES = [8, 16, 32]

with open(TOP_ARCH_FILE, "r") as f:
    best_bo_arch = json.load(f)[0]["filters_list"]

def get_bo_arch_scaled(base_filter):
    scale = base_filter / 64.0
    scaled_arch = [max(8, int(f * scale)) for f in best_bo_arch]
    return scaled_arch
    
def add_weight_decay(model, weight_decay=1e-4):
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Conv2D):
            layer.kernel_regularizer = tf.keras.regularizers.l2(weight_decay)
    return model

# Setup Data (use OOD dataset for rigorous OOD testing)
print("Loading data for FULL Real Ablation Study...")
loader = DataLoader(dataset_path=OOD_DATA)
images, masks = loader.load_data(img_size=IMG_SIZE)

# Use 100% of dataset
subset_size = int(len(images) * 1.0)
indices = np.random.RandomState(42).permutation(len(images))[:subset_size]
X_train, X_val, y_train, y_val = split_data_train_test(images[indices], masks[indices])

def run_training(model_fn, lr=1e-4, batch_size=16, epochs=EPOCHS):
    clear_session()
    model = model_fn()
    model.compile(optimizer=Adam(learning_rate=lr), loss=custom_loss, metrics=[calculate_fitness])
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0
    )
    # Get final validation fitness
    val_fit = history.history['val_calculate_fitness'][-1]
    
    # Cleanup memory aggressively
    del model
    gc.collect()
    return float(val_fit)

results = {
    "LR": {"x": [float(x) for x in LRS], "baseline": [], "attention": [], "bo": []},
    "Filters": {"x": [int(x) for x in FILTERS], "baseline": [], "attention": [], "bo": []},
    "Batch": {"x": [int(x) for x in BATCHES], "baseline": [], "attention": [], "bo": []}
}

print("\n--- 1. Testing Learning Rate (Base=32, Batch=16) ---")
for lr in LRS:
    print(f"  LR={lr}...")
    acc_bl = run_training(lambda: unet_model(input_size=(*IMG_SIZE, 3), starting_filters=32), lr=lr)
    acc_att = run_training(lambda: attention_unet_model(input_size=(*IMG_SIZE, 3), starting_filters=32), lr=lr)
    acc_bo = run_training(lambda: add_weight_decay(unet_model(input_size=(*IMG_SIZE, 3), filters_list=get_bo_arch_scaled(32))), lr=lr)
    
    results["LR"]["baseline"].append(acc_bl)
    results["LR"]["attention"].append(acc_att)
    results["LR"]["bo"].append(acc_bo)

print("\n--- 2. Testing Base Filters (LR=1e-4, Batch=16) ---")
for f in FILTERS:
    print(f"  Filters={f}...")
    acc_bl = run_training(lambda: unet_model(input_size=(*IMG_SIZE, 3), starting_filters=f))
    acc_att = run_training(lambda: attention_unet_model(input_size=(*IMG_SIZE, 3), starting_filters=f))
    acc_bo = run_training(lambda: add_weight_decay(unet_model(input_size=(*IMG_SIZE, 3), filters_list=get_bo_arch_scaled(f))))
    
    results["Filters"]["baseline"].append(acc_bl)
    results["Filters"]["attention"].append(acc_att)
    results["Filters"]["bo"].append(acc_bo)
    
print("\n--- 3. Testing Batch Size (LR=1e-4, Base=32) ---")
for b in BATCHES:
    print(f"  Batch={b}...")
    acc_bl = run_training(lambda: unet_model(input_size=(*IMG_SIZE, 3), starting_filters=32), batch_size=b)
    acc_att = run_training(lambda: attention_unet_model(input_size=(*IMG_SIZE, 3), starting_filters=32), batch_size=b)
    acc_bo = run_training(lambda: add_weight_decay(unet_model(input_size=(*IMG_SIZE, 3), filters_list=get_bo_arch_scaled(32))), batch_size=b)
    
    results["Batch"]["baseline"].append(acc_bl)
    results["Batch"]["attention"].append(acc_att)
    results["Batch"]["bo"].append(acc_bo)

with open(RESULTS_JSON, "w") as f:
    json.dump(results, f, indent=4)

print(f"\nReal Ablation Data saved to {RESULTS_JSON}")
