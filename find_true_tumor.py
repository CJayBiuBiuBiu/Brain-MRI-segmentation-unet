import os
import sys
import numpy as np
from PIL import Image

sys.path.append(os.path.join(os.getcwd(), 'src'))
from data_preparation import DataLoader

data_loader = DataLoader()
_, masks = data_loader.load_data(img_size=(224, 224))

results = []
for i in range(len(masks)):
    true_mask = masks[i]
    true_area = np.sum(true_mask > 0)
    
    # We want a moderately large TRUE tumor
    if 3000 < true_area < 15000:
        pred_path = os.path.join('output', f'{i}_mask.png')
        if not os.path.exists(pred_path):
            continue
            
        pred_mask_img = np.array(Image.open(pred_path).convert('L'))
        pred_mask = (pred_mask_img > 127).astype(np.uint8)
        
        # Flatten true mask to 2D
        true_mask_2d = (true_mask[:, :, 0] > 0).astype(np.uint8)
        
        intersection = np.logical_and(true_mask_2d, pred_mask)
        union = np.logical_or(true_mask_2d, pred_mask)
        iou = np.sum(intersection) / np.sum(union) if np.sum(union) > 0 else 0
        
        results.append((i, true_area, iou))

results.sort(key=lambda x: x[2], reverse=True) # Sort by IoU
for res in results[:5]:
    print(f"Index: {res[0]}, True Area: {res[1]}, IoU: {res[2]:.3f}")
