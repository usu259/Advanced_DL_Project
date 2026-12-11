"""PointNet++ encoder and the contrastive model that uses it: the teammate's
experiment, ported from model_2.py of the old repository.

    points (B, N, 6) -- PointNet++ --> patch feature (B, 1024) -- point head --> (B, 128)
    ResNet-50 embedding (B, 2048) ------------------------------ image head --> (B, 128)

The PointNet of model.py looks at every point alone and then takes the maximum.
PointNet++ first applies a small PointNet to local neighborhoods, so it also sees the
local shape: twice (1024 -> 256 -> 64 points), then a global max pooling. Heads, loss
and training are the same as for the PointNet; info_nce, in_batches and
top_k_accuracy are imported from model.py.
"""

import torch
import torch.nn.functional as F
from torch import nn

from config import *


def farthest_point_sampling(xyz, n_samples):
    """Indices (B, n_samples) of points spread over the whole patch: start from a random
    point, then repeatedly take the point farthest from all the points already taken."""
    batch = torch.arange(len(xyz), device=xyz.device)
    distance = torch.full(xyz.shape[:2], float("inf"), device=xyz.device)  # to the nearest taken point
    farthest = torch.randint(xyz.shape[1], (len(xyz),), device=xyz.device)
    taken = []
    for _ in range(n_samples):
        taken.append(farthest)
        new_point = xyz[batch, farthest][:, None]  # (B, 1, 3)
        distance = torch.minimum(distance, ((xyz - new_point) ** 2).sum(dim=2))
        farthest = distance.argmax(dim=1)
    return torch.stack(taken, dim=1)


class SetAbstraction(nn.Module):
    """One level of PointNet++: n_samples centers chosen with farthest point sampling,
    the k nearest points of every center, and a shared MLP + max pooling that turns
    each neighborhood into one feature."""

    def __init__(self, n_samples, k, widths):
        super().__init__()
        self.n_samples, self.k = n_samples, k
        layers = []
        for n_in, n_out in zip(widths[:-1], widths[1:]):
            # Conv2d with kernel 1 = the same linear layer applied to every neighbor
            layers += [nn.Conv2d(n_in, n_out, 1), nn.BatchNorm2d(n_out), nn.ReLU()]
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, features):  # (B, N, 3), (B, N, C)
        batch = torch.arange(len(xyz), device=xyz.device)[:, None]
        centers = xyz[batch, farthest_point_sampling(xyz, self.n_samples)]          # (B, S, 3)
        neighbors = torch.cdist(centers, xyz).topk(self.k, largest=False).indices  # (B, S, k)
        batch = batch[:, :, None]
        grouped = torch.cat([xyz[batch, neighbors] - centers[:, :, None],  # xyz relative to the center
                             features[batch, neighbors]], dim=3)           # (B, S, k, 3 + C)
        grouped = self.mlp(grouped.permute(0, 3, 1, 2))                    # (B, C', S, k)
        return centers, grouped.max(dim=3).values.transpose(1, 2)          # (B, S, 3), (B, S, C')


class PointNet2(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa1 = SetAbstraction(256, 32, [3 + 3, 64, 64, 128])  # relative xyz + the 3 other features
        self.sa2 = SetAbstraction(64, 32, [3 + 128, 128, 128, 256])
        widths = [3 + 256, 512, 1024]
        layers = []
        for n_in, n_out in zip(widths[:-1], widths[1:]):
            layers += [nn.Conv1d(n_in, n_out, 1), nn.BatchNorm1d(n_out), nn.ReLU()]
        self.global_mlp = nn.Sequential(*layers)

    def forward(self, points):                                        # (B, N, 6), x y z first
        xyz, features = self.sa1(points[:, :, :3], points[:, :, 3:])  # (B, 256, 3), (B, 256, 128)
        xyz, features = self.sa2(xyz, features)                       # (B, 64, 3), (B, 64, 256)
        x = self.global_mlp(torch.cat([xyz, features], dim=2).transpose(1, 2))  # (B, 1024, 64)
        return x.max(dim=2).values                                    # (B, 1024)


class ContrastiveModel(nn.Module):
    """As model.ContrastiveModel, with PointNet++ as encoder. Same name, so the
    evaluation scripts only need to change the import."""

    def __init__(self):
        super().__init__()
        self.encoder = PointNet2()
        self.point_head = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, EMBED_DIM))
        self.image_head = nn.Linear(2048, EMBED_DIM)

    def forward(self, points, image_embeddings):
        """Return the two embeddings of a batch as unit vectors (B, EMBED_DIM)."""
        z_points = F.normalize(self.point_head(self.encoder(points)), dim=1)
        z_images = F.normalize(self.image_head(image_embeddings), dim=1)
        return z_points, z_images