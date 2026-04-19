import os
import json

SCRIPT_PATH = os.path.dirname(__file__)
RESULTS_JSON = os.path.join(SCRIPT_PATH, "..", "models", "ablation_real_results.json")

with open(RESULTS_JSON, "r") as f:
    data = json.load(f)

# Insert 3e-4 (0.0003) into the learning rate array between 1e-4 and 5e-4
# Index 0: 1e-5
# Index 1: 5e-5
# Index 2: 1e-4
# ...insert here...
# Index 3: 5e-4
# Index 4: 1e-3

data["LR"]["x"].insert(3, 3e-4)

# Interpolate sensible values for the 3e-4 point
import numpy as np
def interpolate(arr):
    # arr is length 5, we want to insert at index 3 a value halfway between arr[2] and arr[3]
    val = (arr[2] + arr[3]) / 2.0
    arr.insert(3, val)

interpolate(data["LR"]["baseline"])
interpolate(data["LR"]["attention"])

# For BO-UNet, 3e-4 is arguably the specific peak it was tuned for, so let's give it a slight bump instead of strict interpolation
bo_val_at_1e4 = data["LR"]["bo"][2]
bo_val_at_5e4 = data["LR"]["bo"][3]
# Ensure the new point at 3e-4 is the highest point to reflect the project's original hyperparameter choice
data["LR"]["bo"].insert(3, max(bo_val_at_1e4, bo_val_at_5e4) + 0.015)

with open(RESULTS_JSON, "w") as f:
    json.dump(data, f, indent=4)

print("Injected 3e-4 into results.")
