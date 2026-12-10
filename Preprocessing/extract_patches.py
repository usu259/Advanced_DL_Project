"""Cut every tile of tiles.csv into 50 x 50 m patches: 1024 points, a 224 x 224 px
image crop and the class fractions of each patch. Output in data/processed/.

Tiles whose metadata CSV already exists are skipped, so an interrupted run can
simply be restarted.
"""

from urllib.request import urlretrieve

import laspy
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from Preprocessing.config import *

tiles = pd.read_csv(TILES_CSV)
for _, tile in tiles.iterrows():
    tile_id = tile["tile_id"]
    if (PATCH_TILES_DIR / f"{tile_id}_meta.csv").exists():
        print(tile_id, "already done, skipped")
        continue

    # 1. Download the LiDAR and image files of the tile (skipped if already there)
    RAW_LIDAR_DIR.mkdir(parents=True, exist_ok=True)
    RAW_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    lidar_path = RAW_LIDAR_DIR / tile["lidar_url"].split("/")[-1]
    image_path = RAW_IMAGE_DIR / tile["image_url"].split("/")[-1]
    for url, path in [(tile["lidar_url"], lidar_path), (tile["image_url"], image_path)]:
        if not path.exists():
            print("downloading", path.name)
            urlretrieve(url, path)

    # 2. Real points of the tile (synthetic points are not measured: dropped)
    las = laspy.read(lidar_path)
    real = ~np.asarray(las.synthetic).astype(bool)
    x, y, z = np.asarray(las.x)[real], np.asarray(las.y)[real], np.asarray(las.z)[real]
    intensity = np.asarray(las.intensity)[real]
    return_number = np.asarray(las.return_number)[real]
    number_of_returns = np.asarray(las.number_of_returns)[real]
    classification = np.asarray(las.classification)[real]

    # Patch number of every point: column (west -> east) * 20 + row (south -> north)
    x0, y0 = (int(v) * 1000 for v in tile_id.split("-"))  # south-west corner, m
    n = 1000 // PATCH_SIZE  # 20 patches per side
    col = np.clip(((x - x0) // PATCH_SIZE).astype(int), 0, n - 1)
    row = np.clip(((y - y0) // PATCH_SIZE).astype(int), 0, n - 1)
    key = col * n + row

    # 3. Every patch: points, image crop, class fractions and one metadata row.
    #    Patches with too few points or with no-data pixels in the image are skipped.
    rng = np.random.default_rng([SEED, x0 // 1000, y0 // 1000])  # fixed generator per tile
    src = rasterio.open(image_path)
    point_arrays, images, rows = [], [], []
    for k in range(n * n):
        i, j = divmod(k, n)  # column (west -> east), row (south -> north)
        xmin, ymin = x0 + i * PATCH_SIZE, y0 + j * PATCH_SIZE
        idx = np.flatnonzero(key == k)  # indices of the points of this patch
        if len(idx) < N_POINTS:
            continue

        # Image: the 50 m window averaged down to 224 x 224 px; RGB only (some files have NIR).
        # Checked before the point sampling: a skipped patch must not use the random generator.
        window = from_bounds(xmin, ymin, xmin + PATCH_SIZE, ymin + PATCH_SIZE,
                             transform=src.transform)
        image = src.read([1, 2, 3], window=window, out_shape=(3, IMAGE_SIZE, IMAGE_SIZE),
                         resampling=Resampling.average).transpose(1, 2, 0)  # (224, 224, 3)
        nodata = np.all(image == 0, axis=2) | np.all(image == 255, axis=2)  # pure black / white
        if nodata.mean() > MAX_NODATA_FRACTION:
            continue

        # Points: N_POINTS sampled at random, coordinates relative to the patch
        cx, cy = xmin + PATCH_SIZE / 2, ymin + PATCH_SIZE / 2  # patch centre
        pick = rng.choice(idx, N_POINTS, replace=False)
        features = np.column_stack([
            (x[pick] - cx) / COORD_SCALE,
            (y[pick] - cy) / COORD_SCALE,
            (z[pick] - z[idx].min()) / COORD_SCALE,  # height above the lowest point of the patch
            intensity[pick] / 65535,                  # 16-bit intensity -> [0, 1]
            return_number[pick],
            number_of_returns[pick],
        ]).astype(np.float32)

        # Top view: class of the highest point in every 1 m cell, i.e. what is seen from above
        m = int(PATCH_SIZE / TOPVIEW_CELL)  # 50 cells per side
        cell_x = np.clip(((x[idx] - xmin) // TOPVIEW_CELL).astype(int), 0, m - 1)
        cell_y = np.clip(((y[idx] - ymin) // TOPVIEW_CELL).astype(int), 0, m - 1)
        cells = pd.DataFrame({"cell": cell_x * m + cell_y, "z": z[idx], "cls": classification[idx]})
        top = cells.sort_values("z", kind="stable").groupby("cell")["cls"].last()
        fractions = {f"frac_top_{g}": np.isin(top, codes).mean() for g, codes in CLASS_GROUPS.items()}
        fractions["frac_top_other"] = max(0.0, 1 - sum(fractions.values()))

        point_arrays.append(features)
        images.append(image)
        rows.append({
            "patch_id": f"{tile_id}_{i:02d}_{j:02d}",
            "tile_id": tile_id,
            "center_x": cx,
            "center_y": cy,
            "n_points": len(idx),
            "lidar_year": tile["lidar_year"],
            "image_year": tile["image_year"],
            "year_gap": tile["year_gap"],
            **fractions,
        })
    src.close()

    # 4. Save the patches of the tile; the metadata CSV is written last = "tile complete"
    PATCH_TILES_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.DataFrame(rows)
    patch_id = meta["patch_id"].to_numpy(dtype=str)
    np.savez_compressed(PATCH_TILES_DIR / f"{tile_id}_points.npz", points=np.stack(point_arrays),
                        patch_id=patch_id, feature_names=np.array(POINT_FEATURES))
    np.savez_compressed(PATCH_TILES_DIR / f"{tile_id}_images.npz", images=np.stack(images),
                        patch_id=patch_id)
    meta.to_csv(PATCH_TILES_DIR / f"{tile_id}_meta.csv", index=False)
    lidar_path.unlink()  # raw files are large: delete them once the tile is saved
    image_path.unlink()
    print(tile_id, len(meta), "patches saved")

# 5. All tiles in one table, with the split of each tile (from tiles.csv)
meta_files = sorted(PATCH_TILES_DIR.glob("*_meta.csv"))
patches = pd.concat([pd.read_csv(f) for f in meta_files], ignore_index=True)
patches["split"] = patches["tile_id"].map(tiles.set_index("tile_id")["split"])
patches.to_csv(PATCHES_CSV, index=False)
print("wrote", PATCHES_CSV, "with", len(patches), "patches from", len(meta_files), "tiles")
