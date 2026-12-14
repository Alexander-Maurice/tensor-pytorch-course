import torch
from torch import nn
import torch.nn.functional as F


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU())
        self.middle = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU())
        self.dec2 = nn.Sequential(nn.Conv2d(96, 32, 3, padding=1), nn.ReLU())
        self.dec1 = nn.Sequential(nn.Conv2d(48, 16, 3, padding=1), nn.ReLU())
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        skip1 = self.enc1(x)
        skip2 = self.enc2(F.max_pool2d(skip1, 2))
        middle = self.middle(F.max_pool2d(skip2, 2))
        up2 = F.interpolate(middle, size=skip2.shape[-2:], mode="bilinear", align_corners=False)
        decoded2 = self.dec2(torch.cat([skip2, up2], dim=1))
        up1 = F.interpolate(decoded2, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        decoded1 = self.dec1(torch.cat([skip1, up1], dim=1))
        return self.head(decoded1)
