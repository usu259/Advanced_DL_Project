"""Sanity checks and exploratory figures of the extracted patches.
Writes figures/class_fractions.png and figures/patch_examples.png."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import *

patches = pd.read_csv(PATCHES_CSV)
groups = [*CLASS_GROUPS, "other"]  # ground, vegetation, building, water, other
frac_cols = [f"frac_top_{g}" for g in groups]

# 1. Checks: stop with an error if the table is not as expected
assert patches["patch_id"].is_unique
assert not patches.isna().any().any()
assert np.allclose(patches[frac_cols].sum(axis=1), 1)  # the fractions of a patch sum to 1
assert patches["split"].isin(["train", "val", "test"]).all()

# 2. Summary
print(patches.groupby("split").agg(tiles=("tile_id", "nunique"), patches=("patch_id", "size")))
print(patches.groupby("split")[frac_cols].mean().round(3))  # are the splits alike?
print("real points per patch: median", patches["n_points"].median())

# 3. Distribution of the class fractions (the linear-probe target)
fig, axes = plt.subplots(1, len(groups), figsize=(16, 3.5), sharey=True)
for ax, g in zip(axes, groups):
    values = patches[f"frac_top_{g}"]
    ax.hist(values, bins=np.linspace(0, 1, 21))
    ax.set(title=f"{g} (mean {values.mean():.2f})", xlabel="fraction of the patch", yscale="log")
axes[0].set_ylabel("patches (log scale)")
fig.suptitle(f"Class fractions seen from above, {len(patches)} patches")
FIGURES_DIR.mkdir(exist_ok=True)
fig.savefig(FIGURES_DIR / "class_fractions.png", dpi=150, bbox_inches="tight")

# 4. Example patches: 8 random patches, each from a different tile
examples = patches.groupby("tile_id").sample(1, random_state=SEED).sample(8, random_state=SEED)
fig = plt.figure(figsize=(12, 13))
for k, (_, row) in enumerate(examples.iterrows()):
    tile_id = row["tile_id"]
    with np.load(PATCH_TILES_DIR / f"{tile_id}_points.npz") as f:
        p = list(f["patch_id"]).index(row["patch_id"])  # position of the patch in the tile files
        xyz = f["points"][p, :, :3] * COORD_SCALE      # back to metres
    with np.load(PATCH_TILES_DIR / f"{tile_id}_images.npz") as f:
        image = f["images"][p]

    # 4 x 4 grid: two patches per row, each = image + 3D view
    ax = fig.add_subplot(4, 4, 2 * k + 1)
    ax.imshow(image)
    ax.set_title(f"{row['patch_id']} ({row['split']})", fontsize=8)
    ax.axis("off")

    ax = fig.add_subplot(4, 4, 2 * k + 2, projection="3d")
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=xyz[:, 2], s=1, cmap="viridis")
    ax.set_box_aspect((1, 1, max(xyz[:, 2].max(), 10) / PATCH_SIZE))  # true vertical scale
    ax.view_init(elev=30, azim=-60)
    ax.tick_params(labelsize=6)

fig.suptitle("Random patches: orthophoto and LiDAR points (coloured by height)")
fig.savefig(FIGURES_DIR / "patch_examples.png", dpi=150, bbox_inches="tight")