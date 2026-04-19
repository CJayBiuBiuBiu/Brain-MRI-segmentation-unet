import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

sys.path.append(os.path.join(os.getcwd(), 'src'))
from data_preparation import DataLoader

data_loader = DataLoader()
_, masks = data_loader.load_data(img_size=(224, 224))

for i in range(len(masks)):
    true_mask = masks[i]
    true_area = np.sum(true_mask > 0)
    
    if true_area > 5000:
        pred_path = os.path.join('output', f'{i}_mask.png')
        if not os.path.exists(pred_path):
            continue
            
        pred_mask_img = np.array(Image.open(pred_path).convert('L'))
        pred_area = np.sum(pred_mask_img > 127)
        
        true_mask_2d = (true_mask[:, :, 0] > 0).astype(np.uint8)
        pred_mask_bool = (pred_mask_img > 127).astype(np.uint8)
        
        intersection = np.logical_and(true_mask_2d, pred_mask_bool)
        union = np.logical_or(true_mask_2d, pred_mask_bool)
        iou = np.sum(intersection) / np.sum(union) if np.sum(union) > 0 else 0
        
        print(f"Index: {i}, True Area: {true_area}, Pred Area: {pred_area}, IoU: {iou:.3f}")
        break
