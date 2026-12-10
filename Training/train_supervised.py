"""Supervised reference of the linear probe: the same PointNet with one linear layer,
trained directly on the target of TARGET with the labels of a share of the training
patches. One model per share of labels (LABEL_FRACTIONS) and per random draw of the
labelled patches (LABEL_DRAWS seeds below 100 %): the same labelled patches as the
linear probe, from data.labelled_subset.

Same optimiser, learning rate, augmentation and number of epochs as the contrastive
training. Every epoch has as many batches as one pass over all the training patches
with the target, drawn with replacement among the labelled ones, so all the models do
the same number of steps. Output in runs/supervised_<TARGET>/:
    f<share>_s<seed>.pt   weights with the lowest validation loss
    log.csv               one row per model and epoch: train and validation loss
"""

import pandas as pd
import torch
import torch.nn.functional as F

from config import *
from data import augment, labelled_subset, load_split
from model import SupervisedModel, in_batches

device = "cuda" if torch.cuda.is_available() else "cpu"

# Only the patches with the target: all of them for "classes", the forest patches for "forest"
train_points, _, train_target = load_split("train")
keep = ~train_target.isnan().any(dim=1)
train_points, train_target = train_points[keep], train_target[keep]
val_points, _, val_target = load_split("val")
keep = ~val_target.isnan().any(dim=1)
val_points, val_target = val_points[keep], val_target[keep]

SUPERVISED_DIR.mkdir(parents=True, exist_ok=True)
print(f"target {TARGET}: {len(train_points)} train and {len(val_points)} val patches")

log = []  # one row per model and epoch
for fraction in LABEL_FRACTIONS:
    for seed in range(LABEL_DRAWS if fraction < 1 else 1):  # a single draw with all the labels
        torch.manual_seed(SEED)  # every model starts from the same weights
        labelled = labelled_subset(len(train_points), fraction, seed)
        model = SupervisedModel(train_target.shape[1]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        best = float("inf")
        for epoch in range(1, EPOCHS + 1):
            # Training: as many batches as one pass over all the patches with the target,
            # each drawn with replacement among the labelled patches
            model.train()
            n_batches = len(train_points) // BATCH_SIZE
            losses = []
            for _ in range(n_batches):
                batch = labelled[torch.randint(len(labelled), (BATCH_SIZE,))]
                points = augment(train_points[batch].to(device))
                # cross-entropy with the fractions in place of a single right class
                loss = F.cross_entropy(model(points), train_target[batch].to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            train_loss = sum(losses) / n_batches
                # Validation loss on all the validation patches with the target
                
            val_loss = F.cross_entropy(in_batches(model, val_points), val_target).item()

            # Log, rewritten every epoch; weights with the lowest validation loss
            log.append({"label_fraction": fraction, "seed": seed, "n_labels": len(labelled),
                        "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            pd.DataFrame(log).to_csv(SUPERVISED_DIR / "log.csv", index=False)
            if val_loss < best:
                best = val_loss
                torch.save(model.state_dict(), SUPERVISED_DIR / f"f{fraction:g}_s{seed}.pt")
        print(f"{len(labelled):5d} labels, seed {seed}: lowest validation loss {best:.3f}")