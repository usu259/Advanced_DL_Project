"""Linear probe: how well can the target of TARGET be read from frozen features with
ONE linear layer and few labels?

Methods (one row per method, share of labels and draw in the output):
  contrastive  probe on the 1024-d feature of the PointNet of runs/contrastive/best.pt
  untrained    the same probe on a PointNet with random weights
  image        the same probe on the 2048-d ResNet-50 embedding of the orthophoto
  supervised   the PointNets of train_supervised.py, used as they are (no probe)

The probe is a linear layer + softmax, trained with the cross-entropy against the
fractions plus an L2 penalty on the weights: one probe per penalty of PROBE_PENALTIES,
and the one with the lowest validation loss is evaluated on the test split. The
labelled patches are those of train_supervised.py (data.labelled_subset).

Output: runs/contrastive/linear_probe_<TARGET>.csv, with the mean absolute error
(percentage points) and R2 of every part of the target, their mean error and the
accuracy on the dominant part.
"""

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from config import *
from data import labelled_subset, load_split
from model import ContrastiveModel, PointNet, SupervisedModel, in_batches

PARTS = {"classes": ["ground", "vegetation", "building", "other"],
         "forest": ["deciduous", "coniferous"]}[TARGET]  # columns of the target, in order


def fraction_metrics(predicted, true):
    """Compare predicted and true fractions, two (N, parts) tensors: the mean absolute
    error in percentage points and R2 of every part, the mean of the errors and the
    accuracy on the dominant part (largest fraction the same in prediction and truth)."""
    error = (predicted - true).abs().mean(dim=0) * 100
    r2 = 1 - ((predicted - true) ** 2).sum(dim=0) / ((true - true.mean(dim=0)) ** 2).sum(dim=0)
    metrics = {}
    for i, part in enumerate(PARTS):
        metrics[f"mae_{part}"] = error[i].item()
        metrics[f"r2_{part}"] = r2[i].item()
    metrics["mae_mean"] = error.mean().item()
    metrics["dominant_accuracy"] = (predicted.argmax(dim=1) == true.argmax(dim=1)).float().mean().item()
    return metrics


device = "cuda" if torch.cuda.is_available() else "cpu"

# The three splits, only the patches with the target
points, images, target = {}, {}, {}
for split in ["train", "val", "test"]:
    p, im, t = load_split(split)
    keep = ~t.isnan().any(dim=1)
    points[split], images[split], target[split] = p[keep], im[keep], t[keep]

# Frozen PointNets: the one of the contrastive run, and one with random weights fixed by SEED
contrastive = ContrastiveModel()
contrastive.load_state_dict(torch.load(CONTRASTIVE_DIR / "best.pt", map_location="cpu"))
torch.manual_seed(SEED)
untrained = PointNet()

# Features of every method {method: {split: (N, D) tensor}}, standardised with the mean and
# standard deviation over the training patches (no label needed); constant features stay at 0
features = {"contrastive": {s: in_batches(contrastive.encoder.to(device), p) for s, p in points.items()},
            "untrained": {s: in_batches(untrained.to(device), p) for s, p in points.items()},
            "image": images}
for method, x in features.items():
    mean, std = x["train"].mean(dim=0), x["train"].std(dim=0)
    std[std == 0] = 1
    features[method] = {s: (v - mean) / std for s, v in x.items()}
print({method: tuple(x["train"].shape) for method, x in features.items()})

def fit_probe(x, y, penalty):
    """Train a linear layer + softmax on the features x and the fractions y, from zero
    weights: cross-entropy plus `penalty` times the sum of the squared weights. The L2
    penalty keeps the weights small, which limits overfitting with few labels. The
    problem has a single minimum, which L-BFGS reaches without a learning rate to tune."""
    probe = nn.Linear(x.shape[1], y.shape[1])
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    optimizer = torch.optim.LBFGS(probe.parameters(), max_iter=PROBE_MAX_ITERATIONS,
                                  line_search_fn="strong_wolfe")

    def closure():  # L-BFGS evaluates the loss several times per step
        optimizer.zero_grad()
        loss = F.cross_entropy(probe(x), y) + penalty * probe.weight.pow(2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return probe

# Probe on the frozen features: for every share of labels and draw, one probe per penalty;
# the penalty with the lowest validation loss is evaluated on the test split
rows = []
for method, x in features.items():
    for fraction in LABEL_FRACTIONS:
        for seed in range(LABEL_DRAWS if fraction < 1 else 1):
            labelled = labelled_subset(len(x["train"]), fraction, seed)
            best_loss = float("inf")
            for penalty in PROBE_PENALTIES:
                probe = fit_probe(x["train"][labelled], target["train"][labelled], penalty)
                with torch.no_grad():
                    val_loss = F.cross_entropy(probe(x["val"]), target["val"]).item()
                    if val_loss < best_loss:  # keep the test prediction of the best penalty
                        best_loss, best_penalty = val_loss, penalty
                        predicted = probe(x["test"]).softmax(dim=1)
            rows.append({"method": method, "n_labels": len(labelled), "seed": seed,
                         "penalty": best_penalty, **fraction_metrics(predicted, target["test"])})

# PointNets trained on the labels by train_supervised.py.
for fraction in LABEL_FRACTIONS:
    for seed in range(LABEL_DRAWS if fraction < 1 else 1):
        model = SupervisedModel(len(PARTS)).to(device)
        model.load_state_dict(torch.load(SUPERVISED_DIR / f"f{fraction:g}_s{seed}.pt", map_location=device))
        predicted = in_batches(model, points["test"]).softmax(dim=1)
        n_labels = len(labelled_subset(len(points["train"]), fraction, seed))
        rows.append({"method": "supervised", "n_labels": n_labels, "seed": seed,
                     **fraction_metrics(predicted, target["test"])})

results = pd.DataFrame(rows)
results.to_csv(CONTRASTIVE_DIR / f"linear_probe_{TARGET}.csv", index=False)
r2 = "r2_building" if TARGET == "classes" else "r2_deciduous"
summary = results.groupby(["n_labels", "method"])[["mae_mean", r2, "dominant_accuracy"]]
print(f'target "{TARGET}", test split, mean and standard deviation over the draws:')
print(summary.agg(["mean", "std"]).round(2).to_string())