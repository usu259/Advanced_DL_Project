from pathlib import Path

# --- Paths -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_LIDAR_DIR = DATA_DIR / "raw" / "lidar"
RAW_IMAGE_DIR = DATA_DIR / "raw" / "images"
TILES_CSV = DATA_DIR / "tiles.csv"  # one row per tile: paired years + source URLs
PROCESSED_DIR = DATA_DIR / "processed"
PATCH_TILES_DIR = PROCESSED_DIR / "tiles"     # <tile>_points.npz, <tile>_images.npz, <tile>_meta.csv
PATCHES_CSV = PROCESSED_DIR / "patches.csv" 
IMAGE_EMBEDDINGS = DATA_DIR / "image_embeddings.npz"  # ResNet-50 embeddings.
FIGURES_DIR = PROJECT_ROOT / "figures"

# --- swisstopo STAC API ------------------------------------------------------
STAC_URL = "https://data.geo.admin.ch/api/stac/v1"
LIDAR_COLLECTION = "ch.swisstopo.swisssurface3d"     # classified point clouds
IMAGE_COLLECTION = "ch.swisstopo.swissimage-dop10"   # RGB orthophotos
IMAGE_GSD = 0.1  # orthophoto resolution in metres

# --- Forest-type label (D40) --------------------------------------------------
# "Waldmischungsgrad LFI": 10 m raster of Switzerland (LV95) with the share of
# deciduous trees, 0-100, in every forest cell; cells without forest are empty.
FOREST_MIX_URL = ("https://data.geo.admin.ch/ch.bafu.landesforstinventar-waldmischungsgrad/"
                  "landesforstinventar-waldmischungsgrad/landesforstinventar-waldmischungsgrad_2056.tif")
FOREST_MIX_CSV = DATA_DIR / "forest_mix.csv"  # one row per patch, versioned

# --- Tile selection ----------------------------------------------------
MIN_LIDAR_YEAR = 2024  # only the new LiDAR campaign (COPC, normalised intensity)
MAX_YEAR_GAP = 1       # max |LiDAR year - image year|; tiles above are skipped

# --- Patch extraction ----------------------------------------------
PATCH_SIZE = 50                # m, square patches on a fixed non-overlapping grid
N_POINTS = 1024                # points sampled per patch (random, without replacement)
COORD_SCALE = PATCH_SIZE / 2   # m; x, y -> [-1, 1], z keeps the same metric scale
IMAGE_SIZE = 224               # px, image crop size after pixel averaging
TOPVIEW_CELL = 1.0             # m, cell size of the top-view class fractions
MAX_NODATA_FRACTION = 0.01     # max share of pure black / white pixels in a crop
SEED = 42                      # combined with the tile id -> reproducible per tile
POINT_FEATURES = ["x", "y", "z", "intensity", "return_number", "number_of_returns"]
# Class groups of the label fractions; "other" = every remaining code (1, 14, 15, 17, 27).
CLASS_GROUPS = {"ground": [2], "vegetation": [3], "building": [6, 26], "water": [9]}

# --- Split --------------------------------------------------------
SPLIT_MIN_DISTANCE_KM = 10  # tiles closer than this (centre to centre) always share a split
SPLIT_FRACTIONS = {"test": 0.15, "val": 0.15, "train": 0.70}  # filled in this order
# Plot colour of each split, shared by all figures (colour-blind-safe categorical palette)
SPLIT_COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}

# --- Tiles -------------------------------------------------------------------
# Tile id "EEEE-NNNN" = LV95 coordinates (km) of the tile's south-west corner.
TEST_TILE = "2697-1261" # test tile, Winterthur; always part of the random selection (D22)
N_TILES = 50    # tiles selected by `01_select_tiles.py`
