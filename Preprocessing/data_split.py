import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from Preprocessing.config import *

from io import BytesIO
import requests

WMS_URL = "https://wms.geo.admin.ch/"
CH_BBOX_KM = (2480, 2840, 1070, 1300)  # Switzerland in LV95 km: E min, E max, N min, N max


tiles = pd.read_csv(TILES_CSV).sort_values("tile_id")

# corner = centre-to-centre distance
corners = np.array([[int(v) for v in t.split("-")] for t in tiles["tile_id"]])
close = cdist(corners, corners) < SPLIT_MIN_DISTANCE_KM

# True where two tiles are close
n_groups, group = connected_components(close, directed=False)
tiles["group"] = group
print(n_groups, "groups, tiles per group:", np.bincount(group))

n_test = round(SPLIT_FRACTIONS["test"] * len(tiles))
n_val = round(SPLIT_FRACTIONS["val"] * len(tiles))
group_size = np.bincount(group) # tiles per group

split_of_group = {}
in_test = in_val = 0
for g in np.random.default_rng(SEED).permutation(n_groups):
    if in_test < n_test:
        split_of_group[g] = "test"
        in_test += group_size[g]
    elif in_val < n_val:
        split_of_group[g] = "val"
        in_val += group_size[g]
    else:
        split_of_group[g] = "train"

tiles["split"] = tiles["group"].map(split_of_group)
print(tiles["split"].value_counts())

# 3. Save: tiles.csv with the split column, in the original row order
tiles.sort_index().drop(columns="group").to_csv(TILES_CSV, index=False)
print("wrote", TILES_CSV)

# Map of the tiles coloured by split (markers at the tile centres, km)
fig, ax = plt.subplots(figsize=(8, 6))
# Swiss border as background: one PNG from the swisstopo WMS, already in LV95
params = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap",
          "LAYERS": "ch.swisstopo.swissboundaries3d-land-flaeche.fill", "STYLES": "",
          "CRS": "EPSG:2056", "BBOX": "2480000,1070000,2840000,1300000",
          "WIDTH": 1440, "HEIGHT": 920, "FORMAT": "image/png"}
border = plt.imread(BytesIO(requests.get(WMS_URL, params=params).content))
ax.imshow(border, extent=CH_BBOX_KM)

for split in ["train", "val", "test"]:
    mask = (tiles["split"] == split).to_numpy()
    ax.scatter(corners[mask, 0] + 0.5, corners[mask, 1] + 0.5, marker="s",
               label=f"{split} ({mask.sum()} tiles)")
ax.set_aspect("equal")
ax.set_xlabel("E (km, LV95)")
ax.set_ylabel("N (km, LV95)")
ax.legend()

FIGURES_DIR.mkdir(exist_ok=True)
fig.savefig(FIGURES_DIR / "split_map.png", dpi=120)
