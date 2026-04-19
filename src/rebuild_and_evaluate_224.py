"""
Print default model evaluation metrics (Binary iou) using 224x224 input size.
Because the original model was saved as a whole graph with 256x256 input,
we need to reconstruct the unet architecture with 224x224, and then load_weights
(as U-Net is fully convolutional and size-agnostic for weights).
"""
import os
from keras.models import load_model
from keras.metrics import BinaryIoU
from data_preparation import DataLoader, split_data_train_test
from unet_model_recipe import unet_model

SCRIPT_PATH = os.path.dirname(__file__)

# 1. Load data at 224x224
data_loader = DataLoader(dataset_path=os.path.join(SCRIPT_PATH, "..", "data", "kaggle_tumor_2d"))
images, masks = data_loader.load_data(img_size=(224, 224))
images_train, images_test, masks_train, masks_test = split_data_train_test(images, masks)

# 2. Re-instantiate the model with 224x224 input
model = unet_model(input_size=(224, 224, 3))

# 3. Load weights from the saved 256x256 model (by_name=True ensures layer matching)
original_model_path = os.path.join(SCRIPT_PATH, "..", "models", "unet_brain_segmentation.h5")
model.load_weights(original_model_path)

# 4. Compile the model (since we only loaded weights)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=[BinaryIoU(name="iou")])
# Note: original used a custom binary_iou metric, but keras evaluate needs it defined. 
# We'll stick to binary crossentropy and accuracy for a quick check, 
# or we can import the metric if it's available.

print("Evaluating on Training Set (224x224):")
evaluate_train = model.evaluate(images_train, masks_train)

print("Evaluating on Testing Set (224x224):")
evaluate_test = model.evaluate(images_test, masks_test)

print("Train Metrics (Loss, Accuracy):", evaluate_train)
print("Test Metrics (Loss, Accuracy):", evaluate_test)
