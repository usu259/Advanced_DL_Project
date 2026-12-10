"""Precompute the frozen ResNet-50 embedding of every image patch (the image branch is
frozen, so it is computed once here). Each 224 x 224 RGB crop is scaled to [0, 1],
normalised with the ImageNet mean / std and passed through ResNet-50 without its
classification layer: the embedding is the 2048-d vector after the global average
pooling. Writes data/image_embeddings.npz."""

import numpy as np
import pandas as pd
import torch
from torchvision.models import ResNet50_Weights, resnet50

from config import *

BATCH_SIZE = 128
device = "cuda" if torch.cuda.is_available() else "cpu"

# Pretrained ResNet-50 without its last layer: output = 2048-d vector after the pooling
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
model.fc = torch.nn.Identity()
model = model.eval().to(device)
mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)  # ImageNet statistics
std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

# Embeddings of every patch, tile by tile, in the order of patches.csv
tile_ids = pd.read_csv(PATCHES_CSV)["tile_id"].unique()
outputs, patch_ids = [], []
for tile_id in tile_ids:
    with np.load(PATCH_TILES_DIR / f"{tile_id}_images.npz") as f:
        images = f["images"]          # (P, 224, 224, 3) uint8
        patch_ids.extend(f["patch_id"])
    for start in range(0, len(images), BATCH_SIZE):
        batch = torch.from_numpy(images[start:start + BATCH_SIZE]).to(device)
        batch = batch.permute(0, 3, 1, 2).float() / 255  # (B, 3, 224, 224), values in [0, 1]
        with torch.no_grad():
            outputs.append(model((batch - mean) / std).cpu().numpy())
    print(tile_id, len(images), "images")

embeddings = np.concatenate(outputs)  # (N, 2048)
# compressed: small enough (< 100 MB) to be versioned on GitHub
np.savez_compressed(IMAGE_EMBEDDINGS, embeddings=embeddings, patch_id=np.array(patch_ids))
print("wrote", IMAGE_EMBEDDINGS, embeddings.shape)