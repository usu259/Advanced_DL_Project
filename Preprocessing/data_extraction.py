
import requests
import pandas as pd
import numpy as np
from rasterio.warp import transform
from Preprocessing.config import  *


# Select the tiles of the dataset (swisstopo STAC API) and write data/tiles.csv.
candidates = set()
url = f"{STAC_URL}/search"
params = {"collections": LIDAR_COLLECTION, "datetime": f"{MIN_LIDAR_YEAR}-01-01T00:00:00Z/..", "limit": 100}

# Loop through urls 
while url:
    page = requests.get(url, params=params).json()
    # item id "swisssurface3d_2024_2697-1261" -> tile id "2697-1261"
    candidates |= {item["id"].split("_")[-1] for item in page["features"]}
    next_links = [link["href"] for link in page["links"] if link["rel"] == "next"]
    url = next_links[0] if next_links else None
    params = None  # the "next" link already contains the whole query
print(len(candidates), "tiles with LiDAR from", MIN_LIDAR_YEAR)

# Shuffle the candidates with fixed seed, test tile first

shuffled = np.random.default_rng(SEED).permutation(sorted(candidates))
order = [TEST_TILE] + [str(t) for t in shuffled if t != TEST_TILE]
print(order[:10])

# 3. One tile: available LiDAR and image years, then the pair with the smallest gap
tile_id = TEST_TILE
east, north = (int(v) for v in tile_id.split("-"))
# the STAC search wants WGS84: take a ~1 m box around the tile centre, it only touches this tile
lon, lat = transform("EPSG:2056", "EPSG:4326", [east * 1000 + 500], [north * 1000 + 500])
eps = 1e-5
bbox = f"{lon[0] - eps},{lat[0] - eps},{lon[0] + eps},{lat[0] + eps}"
params = {"collections": f"{LIDAR_COLLECTION},{IMAGE_COLLECTION}", "bbox": bbox, "limit": 100}
items = requests.get(f"{STAC_URL}/search", params=params).json()["features"]

# {year: item} per product; item id "swissimage-dop10_2025_2697-1261" -> 2025
lidar = {int(i["id"].split("_")[1]): i for i in items
         if i["collection"] == LIDAR_COLLECTION and i["id"].endswith(tile_id)}
image = {int(i["id"].split("_")[1]): i for i in items
         if i["collection"] == IMAGE_COLLECTION and i["id"].endswith(tile_id)}

pairs = [(ly, iy) for ly in lidar for iy in image
         if ly >= MIN_LIDAR_YEAR and abs(ly - iy) <= MAX_YEAR_GAP]
# smallest gap first; on ties the most recent pair
lidar_year, image_year = min(pairs, key=lambda p: (abs(p[0] - p[1]), -p[0], -p[1]))
print(tile_id, sorted(lidar), sorted(image), "->", lidar_year, image_year)

# 3. For each tile in random order: the year pair and the file URLs, until N_TILES tiles
rows = []
for tile_id in order:                                                    # new
    east, north = (int(v) for v in tile_id.split("-"))
    lon, lat = transform("EPSG:2056", "EPSG:4326", [east * 1000 + 500], [north * 1000 + 500])
    eps = 1e-5
    bbox = f"{lon[0] - eps},{lat[0] - eps},{lon[0] + eps},{lat[0] + eps}"
    params = {"collections": f"{LIDAR_COLLECTION},{IMAGE_COLLECTION}", "bbox": bbox, "limit": 100}
    items = requests.get(f"{STAC_URL}/search", params=params).json()["features"]

    lidar = {int(i["id"].split("_")[1]): i for i in items
             if i["collection"] == LIDAR_COLLECTION and i["id"].endswith(tile_id)}
    image = {int(i["id"].split("_")[1]): i for i in items
             if i["collection"] == IMAGE_COLLECTION and i["id"].endswith(tile_id)}

    pairs = [(ly, iy) for ly in lidar for iy in image
             if ly >= MIN_LIDAR_YEAR and abs(ly - iy) <= MAX_YEAR_GAP]
    if not pairs:                                                      
        print(tile_id, "no valid year pair, skipped")                   
        continue                                                        
    lidar_year, image_year = min(pairs, key=lambda p: (abs(p[0] - p[1]), -p[0], -p[1]))
    print(tile_id, sorted(lidar), sorted(image), "->", lidar_year, image_year)

    # the LiDAR item has one file; the image item has one GeoTIFF per resolution 

    rows.append({                                                        
        "tile_id": tile_id,
        "lidar_year": lidar_year,
        "image_year": image_year,
        "year_gap": abs(lidar_year - image_year),
        "lidar_url": list(lidar[lidar_year]["assets"].values())[0]["href"],
        "image_url": [a["href"] for a in image[image_year]["assets"].values()
                      if float(a["gsd"]) == IMAGE_GSD][0],
    })
    if len(rows) == N_TILES:                                            
        break                                                            

TILES_CSV.parent.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(TILES_CSV, index=False)
print("wrote", TILES_CSV, "with", len(rows), "tiles")



