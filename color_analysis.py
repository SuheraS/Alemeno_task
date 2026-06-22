"""Image color analysis prototype.

Given an input image, this script assigns each pixel to one of 11 fixed
color categories in CIELAB space and reports the percentage distribution.
It also plots a bar chart and a recolored preview image.

Usage:
    python color_analysis.py path/to/image.jpg
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


COLOR_NAMES = [
    "White",
    "Black",
    "Red",
    "Green",
    "Yellow",
    "Blue",
    "Brown",
    "Purple",
    "Pink",
    "Orange",
    "Gray",
]


# Representative LAB centroids for the target categories.
# These were chosen to be readable approximations of common reference colors.
COLOR_CENTROIDS_LAB = np.array(
    [
        [100.0, 0.0, 0.0],       # White
        [0.0, 0.0, 0.0],         # Black
        [53.2, 80.1, 67.2],      # Red
        [46.2, -51.7, 49.9],     # Green
        [97.1, -21.6, 94.5],     # Yellow
        [32.3, 79.2, -107.9],    # Blue
        [37.5, 12.0, 22.0],      # Brown
        [29.8, 58.9, -36.5],     # Purple
        [75.0, 32.0, -2.0],      # Pink
        [74.9, 23.9, 78.9],      # Orange
        [53.2, 0.0, 0.0],        # Gray
    ],
    dtype=np.float32,
)

COLOR_RGB_HINTS = np.array(
    [
        [255, 255, 255],
        [0, 0, 0],
        [220, 20, 60],
        [34, 139, 34],
        [255, 215, 0],
        [30, 144, 255],
        [139, 69, 19],
        [128, 0, 128],
        [255, 182, 193],
        [255, 140, 0],
        [128, 128, 128],
    ],
    dtype=np.uint8,
)


@dataclass(frozen=True)
class DistributionResult:
    counts: Dict[str, int]
    percentages: Dict[str, float]
    assignments: np.ndarray
    recolored_image: np.ndarray


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image and return it as an RGB uint8 NumPy array."""
    image = Image.open(image_path).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def _srgb_to_linear(channel: np.ndarray) -> np.ndarray:
    channel = channel / 255.0
    return np.where(
        channel <= 0.04045,
        channel / 12.92,
        ((channel + 0.055) / 1.055) ** 2.4,
    )


def _rgb_to_xyz(rgb: np.ndarray) -> np.ndarray:
    rgb_linear = _srgb_to_linear(rgb.astype(np.float32))
    transform = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    return np.tensordot(rgb_linear, transform.T, axes=1)


def _f_xyz(t: np.ndarray) -> np.ndarray:
    delta = 6 / 29
    return np.where(
        t > delta**3,
        np.cbrt(t),
        t / (3 * delta**2) + 4 / 29,
    )


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB pixels to CIELAB.

    Accepts a single pixel shaped (3,), or an image shaped (..., 3).
    """
    rgb_array = np.asarray(rgb, dtype=np.float32)
    xyz = _rgb_to_xyz(rgb_array)

    # D65 white point
    white_point = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    xyz_scaled = xyz / white_point
    f_xyz_vals = _f_xyz(xyz_scaled)

    l = 116.0 * f_xyz_vals[..., 1] - 16.0
    a = 500.0 * (f_xyz_vals[..., 0] - f_xyz_vals[..., 1])
    b = 200.0 * (f_xyz_vals[..., 1] - f_xyz_vals[..., 2])

    return np.stack([l, a, b], axis=-1).astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert LAB pixels back to sRGB for visualization."""
    lab_array = np.asarray(lab, dtype=np.float32)

    fy = (lab_array[..., 1] + 16.0) / 116.0
    fx = fy + lab_array[..., 1] / 500.0
    fz = fy - lab_array[..., 2] / 200.0

    delta = 6 / 29

    def inverse_f(f: np.ndarray) -> np.ndarray:
        return np.where(
            f > delta,
            f**3,
            3 * delta**2 * (f - 4 / 29),
        )

    white_point = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    x = white_point[0] * inverse_f(fx)
    y = white_point[1] * inverse_f(fy)
    z = white_point[2] * inverse_f(fz)

    xyz = np.stack([x, y, z], axis=-1)
    transform = np.array(
        [
            [ 3.2404542, -1.5371385, -0.4985314],
            [-0.9692660,  1.8760108,  0.0415560],
            [ 0.0556434, -0.2040259,  1.0572252],
        ],
        dtype=np.float32,
    )
    rgb_linear = np.tensordot(xyz, transform.T, axes=1)

    rgb = np.where(
        rgb_linear <= 0.0031308,
        12.92 * rgb_linear,
        1.055 * np.power(np.clip(rgb_linear, 0.0, None), 1 / 2.4) - 0.055,
    )
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def assign_color(lab_pixel: np.ndarray, centroids_lab: np.ndarray = COLOR_CENTROIDS_LAB) -> int:
    """Return the index of the nearest centroid for a single LAB pixel."""
    deltas = centroids_lab - lab_pixel.astype(np.float32)
    distances = np.sqrt(np.sum(deltas * deltas, axis=1))
    return int(np.argmin(distances))


def _assign_colors_vectorized(lab_image: np.ndarray, centroids_lab: np.ndarray) -> np.ndarray:
    flat = lab_image.reshape(-1, 3).astype(np.float32)
    diffs = flat[:, None, :] - centroids_lab[None, :, :]
    distances = np.sum(diffs * diffs, axis=2)
    return np.argmin(distances, axis=1).reshape(lab_image.shape[:2])


def compute_distribution(image_rgb: np.ndarray) -> DistributionResult:
    """Compute counts, percentages, and recolored preview for an RGB image."""
    lab_image = rgb_to_lab(image_rgb)
    assignments = _assign_colors_vectorized(lab_image, COLOR_CENTROIDS_LAB)

    counts_array = np.bincount(assignments.ravel(), minlength=len(COLOR_NAMES))
    total_pixels = int(assignments.size)
    percentages_array = (counts_array / total_pixels) * 100.0

    counts = {name: int(counts_array[idx]) for idx, name in enumerate(COLOR_NAMES)}
    percentages = {
        name: float(percentages_array[idx]) for idx, name in enumerate(COLOR_NAMES)
    }

    recolored_image = COLOR_RGB_HINTS[assignments]

    return DistributionResult(
        counts=counts,
        percentages=percentages,
        assignments=assignments,
        recolored_image=recolored_image,
    )


def recolor_image(image_rgb: np.ndarray) -> np.ndarray:
    """Return the image recolored to the nearest fixed color palette."""
    return compute_distribution(image_rgb).recolored_image


def plot_results(image_rgb: np.ndarray, distribution: DistributionResult, show: bool = True) -> plt.Figure:
    """Plot the original image, recolored preview, and percentage bar chart."""
    labels = list(distribution.percentages.keys())
    values = [distribution.percentages[label] for label in labels]
    colors = [tuple(rgb / 255.0) for rgb in COLOR_RGB_HINTS]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)

    axes[0].imshow(image_rgb)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(distribution.recolored_image)
    axes[1].set_title("Recolored Preview")
    axes[1].axis("off")

    axes[2].bar(labels, values, color=colors, edgecolor="black")
    axes[2].set_title("Color Distribution")
    axes[2].set_ylabel("Percentage")
    axes[2].set_ylim(0, max(values + [1.0]) * 1.15)
    axes[2].tick_params(axis="x", rotation=45)

    for index, value in enumerate(values):
        axes[2].text(index, value + 0.5, f"{value:.1f}%", ha="center", va="bottom", fontsize=9)

    if show:
        plt.show()

    return fig


def print_distribution(distribution: DistributionResult) -> None:
    print("Color percentage breakdown:")
    for name in COLOR_NAMES:
        print(f"{name:>7}: {distribution.percentages[name]:6.2f}% ({distribution.counts[name]} pixels)")


def analyze_image(image_path: str | Path) -> DistributionResult:
    image_rgb = load_image(image_path)
    return compute_distribution(image_rgb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze image color distribution in LAB space")
    parser.add_argument("image", type=Path, help="Path to the input image")
    args = parser.parse_args()

    image_rgb = load_image(args.image)
    distribution = compute_distribution(image_rgb)
    print_distribution(distribution)
    plot_results(image_rgb, distribution)


if __name__ == "__main__":
    main()
