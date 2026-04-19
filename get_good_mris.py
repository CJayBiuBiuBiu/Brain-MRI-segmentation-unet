import os
import numpy as np
from PIL import Image

areas = []
for mf in os.listdir("output"):
    if mf.endswith('_mask.png'):
        try:
            arr = np.array(Image.open(os.path.join("output", mf)).convert('L'))
            area = np.sum(arr > 127)
            # Find robust, obvious, moderately large tumors (e.g. 5000 to 15000 pixels out of 50176 max)
            if 3000 < area < 20000:
                areas.append((mf.replace('_mask.png', ''), area))
        except:
            pass

# Sort by area
areas.sort(key=lambda x: x[1], reverse=True)

for name, area in areas[:5]:
    print(name)
