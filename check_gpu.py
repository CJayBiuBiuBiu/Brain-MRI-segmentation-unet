import tensorflow as tf

num_gpus = len(tf.config.list_physical_devices('GPU'))
print(f"Num GPUs: {num_gpus}")

with open("gpu_check_result.txt", "w") as f:
    f.write(f"Num GPUs Available: {num_gpus}\n")
