import os
import sys
import glob
import numpy as np
from PIL import Image

dataset_path = os.path.join(os.getcwd(), 'data', 'lgg-mri-segmentation', 'kaggle_3m')
true_mask_files = list(sorted(glob.glob(dataset_path + "/**/*mask.tif", recursive=True)))

valid_indices = []
for i, f in enumerate(true_mask_files):
    try:
        img = np.array(Image.open(f).convert('L'))
        area = np.sum(img > 127)
        if 5000 < area < 15000:
            valid_indices.append((i, area))
    except Exception as e:
        pass

for idx, area in valid_indices[:5]:
    print(f"{idx}")
