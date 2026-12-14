import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

# MiewID remote code needs transformers < 5
MIEWID_REPO = "conservationxlabs/miewid-msv3"
MIEWID_DIM = 2152


class PlainMiewID(nn.Module):
    """MiewID-msv3 backbone -> L2-normalized 2152-d embedding (no extra head)."""

    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            self.backbone = AutoModel.from_pretrained(MIEWID_REPO, trust_remote_code=True)
        else:
            config = AutoConfig.from_pretrained(MIEWID_REPO, trust_remote_code=True)
            self.backbone = AutoModel.from_config(config, trust_remote_code=True)

    def forward(self, images):
        return F.normalize(self.backbone(images), dim=-1)

    def param_groups(self, lr_backbone=1e-5):
        return [{"params": self.backbone.parameters(), "lr": lr_backbone}]

    def freeze_backbone(self, frozen=True):
        for p in self.backbone.parameters():
            p.requires_grad = not frozen
