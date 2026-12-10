"""PointNet, the contrastive and the supervised model, and the InfoNCE loss.

    points (B, N, 6) -- PointNet --> patch feature (B, 1024) -- point head --> (B, 128)
    ResNet-50 embedding (B, 2048) ---------------------------- image head --> (B, 128)
"""

import torch
import torch.nn.functional as F
from torch import nn

from config import *

class PointNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [6, 64, 64, 64, 128, 1024]
        layers = []
        for n_in, n_out in zip(widths[:-1], widths[1:]):
            # Conv1d with kernel 1 = the same linear layer applied to every point
            layers += [nn.Conv1d(n_in, n_out, 1), nn.BatchNorm1d(n_out), nn.ReLU()]
        self.point_mlp = nn.Sequential(*layers)

    def forward(self, points):                      # (B, N, 6)
        x = self.point_mlp(points.transpose(1, 2))  # (B, 1024, N)
        return x.max(dim=2).values                  # (B, 1024): the point order does not matter


class ContrastiveModel(nn.Module):
    """Point branch (PointNet + MLP head) and image branch (linear head on the ResNet-50 embedding)."""

    def __init__(self):
        super().__init__()
        self.encoder = PointNet()
        self.point_head = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, EMBED_DIM))
        self.image_head = nn.Linear(2048, EMBED_DIM)

    def forward(self, points, image_embeddings):
        """Return the two embeddings of a batch as unit vectors (B, EMBED_DIM)."""
        z_points = F.normalize(self.point_head(self.encoder(points)), dim=1)
        z_images = F.normalize(self.image_head(image_embeddings), dim=1)
        return z_points, z_images


class SupervisedModel(nn.Module):
    """The same PointNet with one linear layer: one score per part of the target."""

    def __init__(self, n_outputs):
        super().__init__()
        self.encoder = PointNet()
        self.classifier = nn.Linear(1024, n_outputs)

    def forward(self, points):
        return self.classifier(self.encoder(points))  # scores, before the softmax


def info_nce(z_points, z_images):
    """Symmetric InfoNCE loss. Row i of both inputs is the same patch, so the right match
    is on the diagonal: each point cloud has to find its image among the B images of the
    batch, and each image its point cloud."""
    logits = z_points @ z_images.T / TEMPERATURE  # (B, B) scaled cosine similarities
    target = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2



@torch.no_grad()
def in_batches(model, *inputs):
    """Apply `model` in evaluation mode to whole tensors (one row per patch), BATCH_SIZE
    rows at a time and without gradients, and return the output on the CPU. With two
    outputs (the contrastive model) a tuple of two tensors is returned."""
    model.eval()
    device = next(model.parameters()).device
    outputs = [model(*(x[i:i + BATCH_SIZE].to(device) for x in inputs))
               for i in range(0, len(inputs[0]), BATCH_SIZE)]
    if isinstance(outputs[0], tuple):
        return tuple(torch.cat(parts).cpu() for parts in zip(*outputs))
    return torch.cat(outputs).cpu()

def top_k_accuracy(queries, gallery):
    """Share of the queries whose match is among the k most similar gallery rows, for
    k = 1, 5, 10 (Recall@k). Row i of both inputs is the same patch; both hold unit
    vectors, so the dot product is the cosine similarity."""
    similarity = queries @ gallery.T
    rank = (similarity > similarity.diag()[:, None]).sum(dim=1)  # 0 = the match comes first
    return {k: (rank < k).float().mean().item() for k in (1, 5, 10)}