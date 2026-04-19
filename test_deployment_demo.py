import os
import time
import subprocess
import requests
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import glob
import sys

def find_good_mri():
    # Find an MRI with an actual positive tumor mask using recursive search
    masks = glob.glob("data/**/*_mask.tif", recursive=True)
    for mask_path in masks:
            mask = np.array(Image.open(mask_path))
            if mask is not None and np.max(mask) > 0:
                img_path = mask_path.replace("_mask.tif", ".tif")
                if os.path.exists(img_path):
                    return img_path, mask_path
    return None, None

def run_demo():
    print("[1/4] Searching for a real MRI scan with a visible tumor from local data...")
    img_path, mask_path = find_good_mri()
    if not img_path:
        print("Error: Could not find any MRI images with tumor masks.")
        return

    print(f"      -> Found: {os.path.basename(img_path)}")
    print("[2/4] Starting the FastAPI Deployment Server (Simulating Production)...")
    
    # We use sys.executable if venv is active, or force venv python
    py_exec = r"venv\Scripts\python.exe" if os.path.exists(r"venv\Scripts\python.exe") else sys.executable
    server_process = subprocess.Popen(
        [py_exec, os.path.join("src", "api", "api.py")]
    )

    print("      -> Waiting for the model to load into memory and API to be ready...")
    ready = False
    for i in range(30):
        try:
            # We just do a dummy GET or see if port is up. Let's do a request to root, it will give 404 but connect.
            requests.get("http://127.0.0.1:8000/", timeout=1)
            ready = True
            break
        except:
            time.sleep(2)
            
    if not ready:
        print("      -> Server did not start in time. Exiting...")
        server_process.terminate()
        return
    
    print("[3/4] Calling the API Endpoint over HTTP...")
    try:
        with open(img_path, 'rb') as f:
            files = {'file': (os.path.basename(img_path), f, 'image/tiff')}
            # Send the raw image to the web server
            response = requests.post("http://127.0.0.1:8000/predict/image", files=files)
            
        if response.status_code == 200:
            print("      -> Success! Received predicted mask binary from API.")
            print("[4/4] Generating Visual Comparison...")
            
            # Read files for display
            orig_img = Image.open(img_path)
            true_mask = Image.open(mask_path)
            
            from io import BytesIO
            pred_mask = Image.open(BytesIO(response.content))

            # Plotting
            plt.figure(figsize=(15, 6))
            
            plt.subplot(1, 3, 1)
            plt.title('Original MRI (Input to API)', fontsize=14)
            plt.imshow(orig_img)
            plt.axis('off')

            plt.subplot(1, 3, 2)
            plt.title('Ground Truth (Doctor annotated)', fontsize=14)
            plt.imshow(true_mask, cmap='gray')
            plt.axis('off')

            plt.subplot(1, 3, 3)
            plt.title('API Predicted Mask (AI output)', fontsize=14)
            plt.imshow(pred_mask, cmap='gray')
            plt.axis('off')

            os.makedirs('output', exist_ok=True)
            out_file = os.path.join("output", "api_deployment_demo.png")
            plt.tight_layout()
            plt.savefig(out_file, dpi=150)
            print(f"\n✅ All Done! Saved realistic deployment test to: {out_file} !")
        else:
            print(f"API Failed with status {response.status_code}: {response.text}")
    except Exception as e:
        print("Error during HTTP request. Make sure FastAPI started correctly:", e)
    finally:
        print("Shutting down the API Server...")
        server_process.terminate()

if __name__ == "__main__":
    run_demo()
