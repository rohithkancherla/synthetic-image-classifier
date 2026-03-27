"""
classifier.py
Fully connected PyTorch classifier for binary Q/M image classification.
Input: 400-dim flattened 20x20 image.
Output: 2-class logits.
"""

import torch
import torch.nn as nn


class LetterClassifier(nn.Module):
    def __init__(self, input_dim: int = 400, hidden1: int = 256, hidden2: int = 128, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


if __name__ == "__main__":
    # Quick sanity check
    model = LetterClassifier()
    dummy = torch.randn(8, 400)
    out = model(dummy)
    print(f"Output shape: {out.shape}")  # Expected: [8, 2]
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
