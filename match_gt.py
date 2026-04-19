import os
import sys
import glob
import numpy as np
from PIL import Image

sys.path.append(os.path.join(os.getcwd(), 'src'))

# 1. find all true masks with a large tumor
dataset_path = os.path.join(os.getcwd(), 'data', 'lgg-mri-segmentation', 'kaggle_3m')
true_mask_files = list(sorted(glob.glob(dataset_path + "/**/*mask.tif", recursive=True)))

true_masks_with_tumor = []
for f in true_mask_files:
    img = np.array(Image.open(f).convert('L'))
    area = np.sum(img > 127) # true masks are 0 and 255 typically
    if area > 4000:
        true_masks_with_tumor.append(img)

# 2. find matching masks in output/
output_masks = [f for f in os.listdir("output") if f.endswith("_mask.png")]
best_match = None
highest_iou = -1

print(f"Loaded {len(true_masks_with_tumor)} true masks with tumors.")

for mf in output_masks:
    pred_img = np.array(Image.open(os.path.join("output", mf)).convert('L'))
    pred = (pred_img > 127).astype(np.uint8)
    
    # compare with all true masks to see if there's any match representing a real tumor
    for tm in true_masks_with_tumor[:50]: # just test first 50 to save time
        tm_bin = (tm > 127).astype(np.uint8)
        
        intersection = np.logical_and(pred, tm_bin)
        union = np.logical_or(pred, tm_bin)
        iou = np.sum(intersection) / np.sum(union) if np.sum(union) > 0 else 0
        
        if iou > highest_iou:
            highest_iou = iou
            best_match = mf
            if iou > 0.8:
                break # stop early if very good match found

print(f"Best Match Mask from Output: {best_match} (IoU={highest_iou:.3f})")
