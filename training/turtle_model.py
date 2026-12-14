import timm
import torch.nn as nn
import torch.nn.functional as F

MEGADESC_REPO = "hf-hub:BVRA/MegaDescriptor-L-384"
MEGADESC_ARCH = "swin_large_patch4_window12_384"  # for loading our own checkpoint
MEGADESC_DIM = 1536
MEGADESC_SIZE = 384
MEGADESC_MEAN = MEGADESC_STD = (0.5, 0.5, 0.5)


class PlainMegaDescriptor(nn.Module):
    """MegaDescriptor-L-384 -> L2-normalized 1536-d embedding."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(MEGADESC_REPO if pretrained else MEGADESC_ARCH,
                                          pretrained=pretrained, num_classes=0)

    def forward(self, images):
        return F.normalize(self.backbone(images), dim=-1)

    def freeze_backbone(self, frozen=True):
        for p in self.backbone.parameters():
            p.requires_grad = not frozen
