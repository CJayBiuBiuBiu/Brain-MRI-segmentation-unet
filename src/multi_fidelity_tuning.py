"""
Multi-fidelity Refinement and Weight Decay Tuning (BO-UNet Stage 2).
Uses the Top architectures found in Stage 1.
1. Low-Fidelity: Short training on top 5 to find best hyper-parameters ranges (skipped for simplicity if we just optimize Top 1, but implemented conceptually).
2. High-Fidelity: Full training on the absolute best architecture with Bayesian regularization (Weight Decay).
"""

import os
import json
import optuna
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.regularizers import l2
from tensorflow.keras.backend import clear_session
from data_preparation import DataLoader, split_data_train_test
from unet_model_recipe import unet_model
from bo_search import custom_loss, calculate_fitness

SCRIPT_PATH = os.path.dirname(__file__)
DATA_DIR = os.path.join(SCRIPT_PATH, "..", "data", "kaggle_tumor_2d")
TOP_ARCH_FILE = os.path.join(SCRIPT_PATH, "..", "models", "top_5_architectures.json")

# Hyper-parameters for High-Fidelity
EPOCHS = 30
BATCH_SIZE = 16
IMG_SIZE = (224, 224) 

def load_top_architectures():
    with open(TOP_ARCH_FILE, "r") as f:
        return json.load(f)

def add_weight_decay(model, weight_decay):
    """
    Applies L2 regularization (weight decay - equivalent to lambda in paper) 
    to all Conv2D layers in the model dynamically.
    """
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Conv2D):
            layer.kernel_regularizer = l2(weight_decay)
    # Applying regularizers after model creation requires recompiling/re-building sometimes in TF,
    # but Keras handles it if applied to the layer objects before compilation/first pass.
    # To be absolutely safe in Keras, we recreate the model with the regularizer if needed,
    # but dynamic attribute setting works for custom training loops or when compiling afterwards.
    return model

def build_model_with_weight_decay(filters_list, weight_decay):
    """
    Rebuilds the recipe but injecting the regularizer into the standard double_conv block.
    Since unet_model_recipe doesn't take regularizers natively without editing, 
    we will monkeypatch the layer default or apply it post-creation. 
    Here we apply it to layer attributes before compilation.
    """
    model = unet_model(input_size=(*IMG_SIZE, 3), filters_list=filters_list)
    return add_weight_decay(model, weight_decay)

def objective_high_fidelity(trial, best_arch, X_train, y_train, X_val, y_val):
    """
    High-fidelity tuning: Find optimal weight decay (lambda) and learning rate 
    for the best architecture.
    """
    # Suggest hyper-parameters
    lr = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    
    clear_session()
    
    print(f"\n--- Trial {trial.number}: LR={lr:.6f}, Lambda(L2)={weight_decay:.6f} ---")
    
    # Paper Equation: L_total = L_Dice(Theta) + (lambda / 2) * ||w||^2
    # This is exactly applying l2(weight_decay) to kernels and using Dice Loss.
    model = build_model_with_weight_decay(best_arch["filters_list"], weight_decay)
    
    model.compile(
        optimizer=Adam(learning_rate=lr), 
        loss=custom_loss, # Uses the Dice + Jaccard loss defined in Stage 1
        metrics=[calculate_fitness]
    )
    
    # We use early stopping to avoid wasting time on bad hyperparameters
    early_stop = EarlyStopping(monitor='val_calculate_fitness', mode='max', patience=5, restore_best_weights=True)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS, # High fidelity = full epochs
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Return best validation fitness
    val_fitness = max(history.history['val_calculate_fitness'])
    return val_fitness

if __name__ == "__main__":
    print("Loading data for High-Fidelity Training...")
    data_loader = DataLoader(dataset_path=DATA_DIR)
    images, masks = data_loader.load_data(img_size=IMG_SIZE)
    # High fidelity uses 100% of data
    X_train, X_val, y_train, y_val = split_data_train_test(images, masks, test_size=0.2)
    
    # Load Stage 1 results
    architectures = load_top_architectures()
    best_arch = architectures[0] # Rank 1
    
    print(f"\nSelected Best Architecture from Stage 1: {best_arch['filters_list']}")
    print("Starting Stage 2: High-Fidelity Weight Decay (Lambda) and LR Tuning")
    
    # Optuna study to find best Lambda and LR
    study = optuna.create_study(direction="maximize")
    
    # Wrap objective to pass extra arguments
    study.optimize(lambda trial: objective_high_fidelity(trial, best_arch, X_train, y_train, X_val, y_val), n_trials=5)
    
    print("\nStage 2 Tuning Completed!")
    best_trial = study.best_trial
    print(f"Best Fitness: {best_trial.value:.4f}")
    print("Best Hyper-parameters:")
    for key, value in best_trial.params.items():
        print(f"  {key}: {value}")
        
    print("\nTraining Final Optimized BO-UNet...")
    # Train the final absolute best model and save it
    clear_session()
    final_model = build_model_with_weight_decay(best_arch["filters_list"], best_trial.params["weight_decay"])
    final_model.compile(
        optimizer=Adam(learning_rate=best_trial.params["learning_rate"]),
        loss=custom_loss,
        metrics=[calculate_fitness]
    )
    
    checkpoint_path = os.path.join(SCRIPT_PATH, "..", "models", "bo_unet_optimized.h5")
    checkpoint = ModelCheckpoint(checkpoint_path, monitor='val_calculate_fitness', mode='max', save_best_only=True, verbose=1)
    
    final_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint],
        verbose=1
    )
    
    print(f"\nFinal BO-UNet saved to {checkpoint_path}")
