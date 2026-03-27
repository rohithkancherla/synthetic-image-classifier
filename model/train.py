"""
train.py
Training loop for the Q/M binary image classifier.
Tracks loss, accuracy, and saves the best checkpoint.
"""

import argparse, os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from classifier import LetterClassifier


def load_data(path: str):
    d = np.load(path)
    def to_tensor(x, y):
        return TensorDataset(torch.tensor(x), torch.tensor(y))
    return (
        to_tensor(d["X_train"], d["y_train"]),
        to_tensor(d["X_val"],   d["y_val"]),
        to_tensor(d["X_test"],  d["y_test"]),
    )


def train(args):
    os.makedirs("checkpoints", exist_ok=True)
    train_ds, val_ds, _ = load_data(args.data)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = LetterClassifier().to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit   = nn.CrossEntropyLoss()
    sched  = torch.optim.lr_scheduler.StepLR(opt, step_size=15, gamma=0.5)

    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        # ── Train ──
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            opt.zero_grad()
            logits = model(X)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(y)
            correct    += (logits.argmax(1) == y).sum().item()
            total      += len(y)
        train_acc  = correct / total * 100
        train_loss = total_loss / total

        # ── Validate ──
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                preds = model(X).argmax(1)
                val_correct += (preds == y).sum().item()
                val_total   += len(y)
        val_acc = val_correct / val_total * 100

        sched.step()

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "checkpoints/best_model.pth")
            print(f"  ✓ Saved best model (val_acc={val_acc:.2f}%)")

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",       default="data/dataset.npz")
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int,   default=64)
    train(parser.parse_args())
