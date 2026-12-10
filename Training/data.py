"""Data of the training phase: points, image embeddings and target of one split,
the augmentation of the points and the labelled subset used by the linear probe.

All the preprocessing outputs keep the row order of patches.csv (image_embeddings.npz,
forest_mix.csv and the patches inside each <tile>_points.npz), so one boolean mask
selects the same patches in all of them.
"""

import numpy as np
import pandas as pd
import torch

from config import *


def load_split(split):
    """Return the points (N, 1024, 6), the image embeddings (N, 2048) and the target
    (N, 4) or (N, 2) of the patches of "train", "val" or "test": three tensors with
    one row per patch, in the same order. The target is the one of TARGET; its rows
    are NaN for the patches that do not have it (non-forest patches)."""
    patches = pd.read_csv(PATCHES_CSV)
    mask = (patches["split"] == split).to_numpy()

    # Points: a tile is entirely in one split, so its whole npz file belongs to the split
    tiles = patches.loc[mask, "tile_id"].unique()
    points = np.concatenate([np.load(PATCH_TILES_DIR / f"{t}_points.npz")["points"] for t in tiles])
    points[:, :, 2] -= np.median(points[:, :, 2], axis=1, keepdims=True)  # z relative to the patch median

    image_embeddings = np.load(IMAGE_EMBEDDINGS)["embeddings"][mask]

    if TARGET == "classes":
        # Top-view fractions; "other" is the rest (water included), so every row sums to 1
        named = patches.loc[mask, ["frac_top_ground", "frac_top_vegetation", "frac_top_building"]]
        named = named.to_numpy(np.float32)
        other = np.clip(1 - named.sum(axis=1, keepdims=True), 0, 1)
        target = np.concatenate([named, other], axis=1)
    else:
        # Share of deciduous / coniferous trees; NaN if fewer than FOREST_MIN_CELLS forest cells
        forest = pd.read_csv(FOREST_MIX_CSV)[mask]
        deciduous = forest["deciduous"].where(forest["forest_cells"] >= FOREST_MIN_CELLS)
        deciduous = deciduous.to_numpy(np.float32)
        target = np.stack([deciduous, 1 - deciduous], axis=1)

    return torch.from_numpy(points),torch.from_numpy(image_embeddings), torch.from_numpy(target)

def augment(points):
    """Random rotation of every patch around the vertical axis and a small jitter of
    x, y, z (JITTER_STD). points: (B, N, 6) tensor; the other features are unchanged.
    Used in training only."""
    angle = torch.rand(len(points), 1, device=points.device) * 2 * torch.pi  # one angle per patch
    cos, sin = torch.cos(angle), torch.sin(angle)
    x, y = points[:, :, 0], points[:, :, 1]
    rotated = points.clone()
    rotated[:, :, 0] = cos * x - sin * y
    rotated[:, :, 1] = sin * x + cos * y
    rotated[:, :, :3] += torch.randn(len(points), points.shape[1], 3, device=points.device) * JITTER_STD
    return rotated

def labelled_subset(n_patches, fraction, seed):
    """Indices of the training patches whose labels may be used: a random share
    `fraction` of the n_patches, fixed by `seed`, so that the supervised model and the
    linear probe use exactly the same labelled patches. All of them when fraction is 1."""
    if fraction >= 1:
        return torch.arange(n_patches)
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(n_patches, generator=generator)[:max(1, round(fraction * n_patches))]