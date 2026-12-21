"""Two models: a pretrained 2.5D ResNet18 (start here) and a small 3D CNN (compare later)."""
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ResNet25D(nn.Module):
    """ImageNet-pretrained ResNet18 on 3 stacked axial slices; outputs one logit."""

    def __init__(self, pretrained=True, input_size=128):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1))
        self.input_size = input_size

    @property
    def cam_layer(self):
        return self.backbone.layer4

    def forward(self, x):
        if x.shape[-1] != self.input_size:  # 32 px patches are tiny for ImageNet features
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear",
                              align_corners=False)
        return self.backbone(x).squeeze(1)


def _block3d(c_in, c_out):
    return nn.Sequential(
        nn.Conv3d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm3d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv3d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm3d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool3d(2),
    )


class Small3DCNN(nn.Module):
    """Trained from scratch on the full 32^3 cube (about 0.9M parameters)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(_block3d(1, 16), _block3d(16, 32), _block3d(32, 64))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def build_model(train_cfg, pretrained=None):
    if train_cfg["mode"] == "3d":
        return Small3DCNN()
    use_pretrained = train_cfg.get("pretrained", True) if pretrained is None else pretrained
    return ResNet25D(pretrained=use_pretrained, input_size=train_cfg.get("input_size", 128))
