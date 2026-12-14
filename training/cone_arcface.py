import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConeArcFaceLoss(nn.Module):
    """ArcFace where every class has one sub-center per condition (orientation).

    Sub-center W[c, o] = cos(phi) * M_c + sin(phi) * e, where e is the unit part of the offset R[c, o]
    orthogonal to the class center M_c and phi = max_angle * tanh(|that part|). So all sub-centers of one
    class stay inside a cone of max_angle degrees around M_c. A sample is compared only with the
    sub-centers of its own condition; samples with free_condition use the closest sub-center.
    max_angle = 0 gives the classic ArcFace.
    """

    def __init__(self, num_classes, embedding_size, n_conditions, free_condition=None,
                 margin=28.6, scale=30.0, max_angle=15.0, eps=1e-6):
        super().__init__()
        self.num_classes, self.n_conditions, self.free_condition = num_classes, n_conditions, free_condition
        self.margin, self.scale = math.radians(margin), scale
        self.max_angle, self.eps = math.radians(max_angle), eps
        self.centers = nn.Parameter(F.normalize(torch.randn(num_classes, embedding_size), dim=1))
        self.offsets = nn.Parameter(0.01 * torch.randn(num_classes, n_conditions, embedding_size))

    def sub_centers(self):
        m = F.normalize(self.centers, dim=1)[:, None, :]
        u = self.offsets - (self.offsets * m).sum(-1, keepdim=True) * m
        norm = u.norm(dim=-1, keepdim=True)
        phi = self.max_angle * torch.tanh(norm)
        return torch.cos(phi) * m + torch.sin(phi) * u / (norm + self.eps)

    def cosines(self, emb, cond):
        emb = F.normalize(emb, dim=1)
        cos_all = torch.einsum("bd,cod->bco", emb, self.sub_centers())
        idx = cond.clamp(0, self.n_conditions - 1)[:, None, None].expand(-1, self.num_classes, 1)
        cos = cos_all.gather(2, idx).squeeze(2)
        if self.free_condition is not None:
            free = cond == self.free_condition
            if free.any():
                cos = torch.where(free[:, None], cos_all.max(dim=2).values, cos)
        return cos.clamp(-1 + self.eps, 1 - self.eps)

    def get_logits(self, emb, cond):
        return self.scale * self.cosines(emb, cond)

    def forward(self, emb, labels, cond):
        cos = self.cosines(emb, cond)
        theta_y = torch.acos(cos.gather(1, labels[:, None]))
        target = torch.cos(theta_y + self.margin)
        logits = cos.scatter(1, labels[:, None], target) * self.scale
        return F.cross_entropy(logits, labels)
