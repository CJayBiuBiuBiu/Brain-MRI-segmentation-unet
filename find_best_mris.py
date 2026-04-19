import os
import numpy as np
from PIL import Image

def find_best_mris(output_dir, top_n=2):
    mask_files = [f for f in os.listdir(output_dir) if f.endswith('_mask.png')]
    areas = []
    
    for mf in mask_files:
        path = os.path.join(output_dir, mf)
        try:
            img = Image.open(path).convert('L')
            arr = np.array(img)
            # Count non-black pixels (tumor area)
            area = np.sum(arr > 0)
            
            # We want a moderately sized tumor, not too small and not overflowing
            # So let's just sort by area to find non-empty masks
            if area > 100:
                areas.append((mf, area))
        except Exception as e:
            continue
            
    # Sort by area descending
    areas.sort(key=lambda x: x[1], reverse=True)
    
    # Return top N
    return areas[:top_n]

if __name__ == "__main__":
    best = find_best_mris('output', 10)
    print("Found best MRI masks based on tumor size:")
    for mf, area in best:
        print(f"{mf} (area: {area})")
