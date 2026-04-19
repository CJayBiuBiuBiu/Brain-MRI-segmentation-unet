import os
import numpy as np
from PIL import Image

for mf in os.listdir("output"):
    if mf.endswith('_mask.png'):
        try:
            arr = np.array(Image.open(os.path.join("output", mf)).convert('L'))
            area = np.sum(arr > 127)
            if 2000 < area < 4000:
                print(f"{mf.replace('_mask.png', '')}")
                break
        except:
            pass
