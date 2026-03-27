# Synthetic Data Generation & Binary Image Classification

**George Mason University | October 2024**

## Overview

An end-to-end deep learning pipeline for **binary image classification** of synthetic 20×20 letter images ('Q' vs 'M'). The project covers synthetic dataset engineering with augmentation, model training, and inference validation — demonstrating a complete deep learning development lifecycle.

## Results

| Metric | Value |
|---|---|
| Image Resolution | 20 × 20 pixels |
| Classes | 'Q' vs 'M' |
| Accuracy | **80%** |
| True Positive Rate | **90%** |
| Model | Fully Connected (PyTorch) |

## Features

- **Synthetic Dataset Engineering**: Procedurally generated letter images with controlled variation
- **Augmentation Pipeline**: Rotation, translation, and flipping transforms
- **PyTorch Classifier**: Fully connected network trained from scratch
- **Robustness Validation**: Evaluated on held-out unseen synthetic samples

## Project Structure

```
synthetic-image-classifier/
├── data/
│   └── generate_dataset.py   # Synthetic dataset generator
├── model/
│   ├── classifier.py         # Fully connected PyTorch model
│   └── train.py              # Training loop with validation
├── utils/
│   ├── augmentations.py      # Rotation, translation, flip transforms
│   └── visualize.py          # Dataset and prediction visualization
├── evaluate.py               # Inference + metrics on test set
├── requirements.txt
└── README.md
```

## Getting Started

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Generate Dataset

```bash
python data/generate_dataset.py --samples 5000 --output data/dataset.npz
```

### Train Model

```bash
python model/train.py --epochs 50 --lr 0.001 --batch-size 64
```

### Evaluate

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth
```

## Augmentation Details

| Transform | Parameters |
|---|---|
| Rotation | ±30° |
| Translation | ±3 pixels |
| Horizontal Flip | 50% probability |

## Model Architecture

```
Input (400,)  →  FC(256) + ReLU  →  FC(128) + ReLU  →  FC(2)  →  Softmax
```

## Author

**Rohith** | MS Computer Science | George Mason University
