"""
generate_dataset.py
Generates a synthetic dataset of 20x20 binary letter images ('Q' vs 'M')
with rotation, translation, and horizontal flip augmentations.
"""

import numpy as np
import argparse
from PIL import Image, ImageDraw, ImageFont


IMG_SIZE = 20
LABELS = {"M": 0, "Q": 1}


def render_letter(char: str) -> np.ndarray:
    """Render a single letter on a 20x20 grayscale canvas."""
    img = Image.new("L", (IMG_SIZE, IMG_SIZE), color=0)
    draw = ImageDraw.Draw(img)
    # Use default bitmap font for portability
    draw.text((3, 2), char, fill=255)
    return np.array(img, dtype=np.float32) / 255.0


def augment(img: np.ndarray,
            rotation_range: float = 30.0,
            translation: int = 3,
            flip_prob: float = 0.5) -> np.ndarray:
    """Apply random augmentation to a single image array."""
    pil = Image.fromarray((img * 255).astype(np.uint8), mode="L")

    # Random rotation
    angle = np.random.uniform(-rotation_range, rotation_range)
    pil = pil.rotate(angle, resample=Image.BILINEAR)

    # Random translation
    tx = np.random.randint(-translation, translation + 1)
    ty = np.random.randint(-translation, translation + 1)
    pil = pil.transform(
        (IMG_SIZE, IMG_SIZE),
        Image.AFFINE,
        (1, 0, tx, 0, 1, ty),
        resample=Image.BILINEAR,
    )

    # Random horizontal flip
    if np.random.rand() < flip_prob:
        pil = pil.transpose(Image.FLIP_LEFT_RIGHT)

    return np.array(pil, dtype=np.float32) / 255.0


def generate_dataset(n_samples: int, output_path: str, seed: int = 42):
    np.random.seed(seed)

    images = []
    labels = []

    half = n_samples // 2

    for char, label in [("M", 0), ("Q", 1)]:
        base = render_letter(char)
        for _ in range(half):
            aug = augment(base)
            images.append(aug.flatten())   # Flatten 20x20 → 400
            labels.append(label)

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)

    # Shuffle
    idx = np.random.permutation(len(labels))
    images, labels = images[idx], labels[idx]

    # Train / val / test split: 70 / 15 / 15
    n = len(labels)
    n_train = int(0.70 * n)
    n_val   = int(0.15 * n)

    np.savez(
        output_path,
        X_train=images[:n_train],          y_train=labels[:n_train],
        X_val=images[n_train:n_train+n_val], y_val=labels[n_train:n_train+n_val],
        X_test=images[n_train+n_val:],     y_test=labels[n_train+n_val:],
    )
    print(f"Dataset saved to {output_path}")
    print(f"  Train: {n_train} | Val: {n_val} | Test: {n - n_train - n_val}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Q/M letter dataset")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--output",  default="data/dataset.npz")
    args = parser.parse_args()
    generate_dataset(args.samples, args.output)
