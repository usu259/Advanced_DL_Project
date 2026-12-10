"""Evaluation of the contrastive model on the test split, in the space shared by points
and images (methods of the course slides on contrastive and multimodal learning):
  1. top-1 / 5 / 10 accuracy of the retrieval point cloud -> image
  2. cosine similarity of matching and non-matching pairs
  3. nearest neighbour by scene type: has the most similar image the same dominant class?
  4. examples of retrieval: query patches and their five most similar images
  5. UMAP of the embeddings, as an illustration
Output (figures) in runs/contrastive/. Runs on the CPU in a few seconds.
"""
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from config import *
from data import load_split
from model import ContrastiveModel, in_batches, top_k_accuracy
import umap

# Embeddings of the test patches in the shared space (unit vectors)
points, images, _ = load_split("test")
model = ContrastiveModel()
model.load_state_dict(torch.load(CONTRASTIVE_DIR / "best.pt", map_location="cpu"))
z_points, z_images = in_batches(model, points, images)
similarity = z_points @ z_images.T  # (N, N) cosine similarities; matching pairs on the diagonal

# 1. Retrieval point cloud -> image: is the right image among the k most similar ones?
for k, value in top_k_accuracy(z_points, z_images).items():
    print(f"top-{k} accuracy {value:.3f}  (chance {k / len(points):.4f})")


# 2. Cosine similarity of the matching pairs (diagonal) and of the non-matching ones
matching = similarity.diag()
non_matching = similarity[~torch.eye(len(similarity), dtype=torch.bool)]
print(f"cosine similarity: matching {matching.mean():.2f} +/- {matching.std():.2f}, "
      f"non-matching {non_matching.mean():.2f} +/- {non_matching.std():.2f}")
plt.figure(figsize=(6, 4))
plt.hist(non_matching.numpy(), bins=100, density=True, alpha=0.6, label="non-matching pairs")
plt.hist(matching.numpy(), bins=100, density=True, alpha=0.6, label="matching pairs (same patch)")
plt.xlabel("cosine similarity point cloud - image")
plt.ylabel("density")
plt.legend()
plt.tight_layout()
plt.savefig(CONTRASTIVE_DIR / "cosine_similarity.png", dpi=150)

# 3. Nearest neighbour by scene type: has the most similar image the same dominant class as
#    the point cloud? Classes of the linear probe ("other" includes water); labels used to evaluate only
patches = pd.read_csv(PATCHES_CSV)
test = patches[patches["split"] == "test"]  # same rows and order as load_split("test")
named = torch.tensor(test[["frac_top_ground", "frac_top_vegetation", "frac_top_building"]].to_numpy())
dominant = torch.cat([named, 1 - named.sum(dim=1, keepdim=True)], dim=1).argmax(dim=1)
nearest = similarity.argmax(dim=1)  # index of the most similar image of every point cloud
share = torch.bincount(dominant, minlength=4) / len(dominant)
print(f"same dominant class as the nearest image {(dominant[nearest] == dominant).float().mean():.3f}  "
      f"(chance {(share ** 2).sum():.3f})")

# The same and the top-10 accuracy for every dominant class
rank = (similarity > matching[:, None]).sum(dim=1)  # 0 = the right image comes first
for c, name in enumerate(["ground", "vegetation", "building", "other"]):
    rows = dominant == c
    print(f"{name:10s} {int(rows.sum()):5d} patches  top-10 {(rank[rows] < 10).float().mean():.3f}  "
          f"same class {(dominant[nearest][rows] == c).float().mean():.3f}")


# 4. Examples of retrieval: random query patches with their own image and the five most
#    similar images (green frame = the right image)
images_rgb = np.concatenate([np.load(PATCH_TILES_DIR / f"{t}_images.npz")["images"]
                             for t in test["tile_id"].unique()])  # (N, 224, 224, 3), same order
queries = torch.randperm(len(points), generator=torch.Generator().manual_seed(SEED))[:4]
fig, axes = plt.subplots(len(queries), 7, figsize=(14, 2.2 * len(queries)))
for row, q in zip(axes, queries.tolist()):
    p = points[q].numpy()
    row[0].scatter(p[:, 0], p[:, 1], c=p[:, 2], s=1, cmap="viridis")  # top view, colour = height
    row[0].set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", title="query: points")
    row[1].imshow(images_rgb[q])
    row[1].set_title("its image")
    for ax, r in zip(row[2:], similarity[q].topk(5).indices.tolist()):
        ax.imshow(images_rgb[r])
        ax.set_title(f"cos {similarity[q, r]:.2f}")
        if r == q:
            for spine in ax.spines.values():
                spine.set(color="green", linewidth=4)
    for ax in row:
        ax.set_xticks([])
        ax.set_yticks([])
plt.tight_layout()
plt.savefig(CONTRASTIVE_DIR / "retrieval_examples.png", dpi=150)


# 5. UMAP of the embeddings of points and images together, as an illustration only:
#    one 2-D projection, drawn coloured by modality and by dominant class
z = torch.cat([z_points, z_images]).numpy()
xy = umap.UMAP(metric="cosine", random_state=SEED).fit_transform(z)
n = len(z_points)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
ax1.scatter(xy[:n, 0], xy[:n, 1], s=2, label="point clouds")
ax1.scatter(xy[n:, 0], xy[n:, 1], s=2, label="images")
ax1.set_title("by modality")
both = torch.cat([dominant, dominant]).numpy()  # the class of every row of z
colors = {"ground": "tan", "vegetation": "forestgreen", "building": "crimson", "other": "gray"}
for c, (name, color) in enumerate(colors.items()):
    ax2.scatter(xy[both == c, 0], xy[both == c, 1], s=2, color=color, label=name)
ax2.set_title("by dominant class (point clouds and images)")
for ax in (ax1, ax2):
    ax.legend(markerscale=5)
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.savefig(CONTRASTIVE_DIR / "umap.png", dpi=150)