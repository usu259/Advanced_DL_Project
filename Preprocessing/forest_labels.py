"""Forest-type label of every patch, from the Swiss National Forest Inventory raster
"Waldmischungsgrad LFI": 10 m cells with the share of deciduous trees (0-100 %),
empty cells = no forest. Its grid is aligned with ours: a 50 m patch covers exactly
5 x 5 cells. Writes data/forest_mix.csv (one row per patch, same order as patches.csv)."""

from urllib.request import urlretrieve

import pandas as pd
import rasterio
from rasterio.windows import from_bounds

from Preprocessing.config import *

raster_path = DATA_DIR / "raw" / FOREST_MIX_URL.split("/")[-1]
raster_path.parent.mkdir(parents=True, exist_ok=True)
if not raster_path.exists():
    print("downloading", raster_path.name)  # 171 MB
    urlretrieve(FOREST_MIX_URL, raster_path)

patches = pd.read_csv(PATCHES_CSV)
half = PATCH_SIZE / 2
forest_cells, deciduous = [], []
with rasterio.open(raster_path) as raster:
    for cx, cy in zip(patches["center_x"], patches["center_y"]):
        window = from_bounds(cx - half, cy - half, cx + half, cy + half, raster.transform)
        cells = raster.read(1, window=window)      # the 5 x 5 cells of the patch
        forest = cells[cells != raster.nodata]     # only the forest cells
        forest_cells.append(len(forest))
        deciduous.append(forest.mean() / 100 if len(forest) else None)  # share 0-1

out = pd.DataFrame({"patch_id": patches["patch_id"], "forest_cells": forest_cells,
                    "deciduous": deciduous})
out.to_csv(FOREST_MIX_CSV, index=False)
print(len(out), "patches,", (out["forest_cells"] > 0).sum(), "with at least one forest cell")