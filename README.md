# Brain MRI Tumor Segmentation (BO-UNet)

## Overview
This repository contains a deep learning pipeline for Brain MRI Segmentation. The core model is based on the U-Net architecture, enhanced via **Bayesian Optimization (BO-UNet)** to systematically discover optimal hyperparameters (filters, learning rate, batch size, etc.). 

The project evaluates the robustness of the optimized model across multiple MRI datasets and includes extensive ablation studies to justify design choices.

## Key Features
- **Bayesian Optimization (BO-UNet)**: Automated search for optimal hyperparameters using `keras-tuner`.
- **Ablation Studies**: Rigorous experiments evaluating the impact of base filters, learning rates, and batch sizes on the Dice Similarity Coefficient (DSC) and Hausdorff Distance 95 (HD95).
- **Cross-Dataset Generalization**: Performance evaluation on mixed and unseen datasets (e.g., BraTS and custom clinical datasets) to ensure model robustness.
- **Custom Training Pipeline**: Scripts designed for multi-fidelity tuning, real-time logging, and automatic chart generation.
- **Inference API**: A FastAPI-based endpoint for quick predictions.

## Repository Structure
- `src/` - Source scripts for the entire pipeline
  - `bo_search.py` - Bayesian Optimization search for UNet
  - `run_real_ablation.py` / `fine_tune_ablation.py` - Ablation study execution
  - `train_mixed.py` / `evaluate_robustness.py` - Cross-dataset and robustness evaluation
  - `generate_ablation_charts.py` - Chart generation for the paper
  - `api/` - FastAPI scripts for inference
- `requirements.txt` - Python dependencies
- `Dockerfile` - Containerization support

## Getting Started

### Prerequisites
Tested with Python 3.10.4. GPU strongly recommended.

```bash
pip install -r requirements.txt
```

### Dataset
This project defaults to the [Brain MRI segmentation dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation). 
Structure your `data` folder as follows:
```text
data/
└── kaggle_3m/
    ├── patient_1/
    ├── patient_2/
    └── ...
```

## Usage

### 1. Bayesian Optimization Search
Run the hyperparameter search to find individual optimal configurations:
```bash
python src/bo_search.py
```

### 2. Ablation Studies
Train and evaluate models with various constrained parameters (e.g., specific batch sizes, filters):
```bash
python src/run_real_ablation.py
```

### 3. Generate Evaluation Charts
Generate professional bar charts for your research paper from the ablation results:
```bash
python src/generate_ablation_charts.py
python src/generate_dataset_chart.py
```

### 4. Cross-Dataset Robustness Evaluation
Train on a mixed dataset and evaluate robustness:
```bash
python src/train_mixed.py
python src/evaluate_robustness.py
```

### 5. Running the API
Start a simple prediction server:
```bash
python src/api/api.py
```

## Original Work Reference
This pipeline builds upon an original [U-Net implementation](https://arxiv.org/abs/1505.04597) by replacing Dropout with Batch Normalization.
