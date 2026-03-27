"""
evaluate.py
Evaluates the trained Q/M classifier on the test set.
Reports accuracy, true positive rate (TPR), confusion matrix.
"""

import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from model.classifier import LetterClassifier


def evaluate(checkpoint: str, data_path: str):
    d = np.load(data_path)
    X_test = torch.tensor(d["X_test"])
    y_test = torch.tensor(d["y_test"])
    ds     = TensorDataset(X_test, y_test)
    loader = DataLoader(ds, batch_size=128)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = LetterClassifier().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            preds = model(X).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())

    preds  = np.array(all_preds)
    labels = np.array(all_labels)

    accuracy = (preds == labels).mean() * 100

    # TPR for class 1 ('Q')
    tp = ((preds == 1) & (labels == 1)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()
    tpr = tp / (tp + fn + 1e-9) * 100

    # Confusion matrix
    TP = ((preds == 1) & (labels == 1)).sum()
    TN = ((preds == 0) & (labels == 0)).sum()
    FP = ((preds == 1) & (labels == 0)).sum()
    FN = ((preds == 0) & (labels == 1)).sum()

    print("=" * 40)
    print(f"  Test Accuracy : {accuracy:.2f}%")
    print(f"  True Positive Rate (Q): {tpr:.2f}%")
    print("=" * 40)
    print("  Confusion Matrix:")
    print(f"           Pred M   Pred Q")
    print(f"  True M:  {TN:6d}   {FP:6d}")
    print(f"  True Q:  {FN:6d}   {TP:6d}")
    print("=" * 40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    parser.add_argument("--data",       default="data/dataset.npz")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.data)
