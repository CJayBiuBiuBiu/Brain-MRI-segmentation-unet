import os
import sys
import numpy as np
from PIL import Image

sys.path.append(os.path.join(os.getcwd(), 'src'))
from data_preparation import DataLoader

data_loader = DataLoader()

max_area = 0
best_index = -1

for i, mask_path in enumerate(data_loader.mask_files):
    mask = np.array(Image.open(mask_path).convert('L'))
    area = np.sum(mask > 0)
    if area > max_area:
        max_area = area
        best_index = i

print(f"BEST_INDEX={best_index}")
print(f"MAX_AREA={max_area}")
