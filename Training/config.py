"""Paths and parameters of the training phase, shared by the three training scripts.
Only needs pathlib: the training code runs on the cluster without laspy / rasterio."""

from pathlib import Path

# Paths (output of the preprocessing)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PATCHES_CSV = DATA_DIR / "processed" / "patches.csv"
PATCH_TILES_DIR = DATA_DIR / "processed" / "tiles"
IMAGE_EMBEDDINGS = DATA_DIR / "image_embeddings.npz"
FOREST_MIX_CSV = DATA_DIR / "forest_mix.csv"
RUNS_DIR = PROJECT_ROOT / "runs"
CONTRASTIVE_DIR = RUNS_DIR / "contrastive"  # weights and log of the contrastive training
CONTRASTIVE_POINTNET2_DIR = RUNS_DIR / "contrastive_pointnet2"  # the same for PointNet++ (model_pointnet2.py)

# Contrastive model
EMBED_DIM = 128     # size of the space shared by points and images
TEMPERATURE = 0.07  # of the InfoNCE loss

# Training (contrastive and supervised)
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EPOCHS = 100        # the model with the lowest validation loss is kept
JITTER_STD = 0.01   # augmentation: 0.01 * 25 m = 25 cm
SEED = 42

# Target of the supervised model and of the linear probe
TARGET = "forest"   # "classes": top-view class fractions; "forest": deciduous / coniferous share
SUPERVISED_DIR = RUNS_DIR / f"supervised_{TARGET}"  # the supervised models of the target
FOREST_MIN_CELLS = 13                 # a forest patch has at least 13 forest cells out of 25
LABEL_FRACTIONS = [0.01, 0.1, 1.0]    # share of the training patches whose label is used
LABEL_DRAWS = 5                       # random draws of the labelled patches, shares below 1
PROBE_PENALTIES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]  # L2 penalties tried by the probe
PROBE_MAX_ITERATIONS = 500            # of L-BFGS