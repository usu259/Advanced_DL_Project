"""Contrastive training of PointNet++ (the teammate's experiment): the same training
as train_constrastive.py, with the encoder of model_pointnet2.py instead of the PointNet.

Only EPOCHS = 10 : the PointNet had its lowest validation
loss at epoch 8 anyway. Output in runs/contrastive_pointnet2/:
    best.pt   weights of the model with the lowest validation loss
    log.csv   one row per epoch: train loss, validation loss, top-1/5/10 accuracy
"""
import pandas as pd
import torch

from config import *
from data import augment, load_split
from model import in_batches, info_nce, top_k_accuracy
from model_pointnet2 import ContrastiveModel

EPOCHS = 10  # instead of the 100 of config.py: the run of the teammate

# Order matters for reproducibility: seed, then validation batches, then the model
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
train_points, train_images, _ = load_split("train")  # the target is not used here
val_points, val_images, _ = load_split("val")

# Validation batches: drawn once, the same at every epoch, so the losses can be compared.
# The incomplete last batch is dropped, as in training: every patch has 255 negatives.
n_val_batches = len(val_points) // BATCH_SIZE
val_batches = torch.randperm(len(val_points)).split(BATCH_SIZE)[:n_val_batches]

model = ContrastiveModel().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
CONTRASTIVE_POINTNET2_DIR.mkdir(parents=True, exist_ok=True)
print(f"training on {device}: {len(train_points)} train and {len(val_points)} val patches")

log, best = [], float("inf")  # one row per epoch; lowest validation loss so far
for epoch in range(1, EPOCHS + 1):
    # Training: all patches in random order, in batches of BATCH_SIZE;
    # the incomplete last batch is dropped, so every patch always has 255 negatives
    model.train()
    n_batches = len(train_points) // BATCH_SIZE
    losses = []
    for batch in torch.randperm(len(train_points)).split(BATCH_SIZE)[:n_batches]:
        points = augment(train_points[batch].to(device))
        loss = info_nce(*model(points, train_images[batch].to(device)))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    train_loss = sum(losses) / n_batches

    # Validation: embeddings of all validation patches, loss on the fixed batches and
    # top-k accuracy of the retrieval point cloud -> image over the whole split
    z_points, z_images = in_batches(model, val_points, val_images)
    val_loss = sum(info_nce(z_points[b], z_images[b]).item() for b in val_batches) / n_val_batches
    accuracy = top_k_accuracy(z_points, z_images)

    # Log, rewritten every epoch so it is complete even if the job stops; best weights
    log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                **{f"val_top{k}": v for k, v in accuracy.items()}})
    pd.DataFrame(log).to_csv(CONTRASTIVE_POINTNET2_DIR / "log.csv", index=False)
    if val_loss < best:
        best = val_loss
        torch.save(model.state_dict(), CONTRASTIVE_POINTNET2_DIR / "best.pt")
    print(f"epoch {epoch:3d}  train {train_loss:.3f}  val {val_loss:.3f}  top10 {accuracy[10]:.3f}")

print(f"lowest validation loss {best:.3f}, weights in {CONTRASTIVE_POINTNET2_DIR}")