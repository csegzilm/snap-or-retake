"""The network: lab 4's SmallCNN, how the config builds it, and how a checkpoint gives it back.

The network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    ConvNeXt_Tiny_Weights, ResNet18_Weights, ResNet34_Weights, ResNet50_Weights,
    Swin_T_Weights, convnext_tiny, resnet18, resnet34, resnet50, swin_t,
)

# lab 6: the statistics the ImageNet networks were trained with, per RGB channel
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Lab 4's network: a strided stem, conv-pool blocks, average and maximum pooling, one logit.

    The 7 x 7 stride-4 stem reads every pixel of the 768 px page and hands a
    192 px map to the blocks; that is what made 768 px affordable in lab 4.
    The pooling concatenates the mean over all positions ("how sharp is the
    page overall") with the maximum ("how strong is the strongest response
    anywhere"). The forward pass returns a logit; src/loss.py turns it into a
    prediction.

    The network standardises its own input with the mean and standard
    deviation of the training pixels, stored in the checkpoint, so that
    prediction cannot forget to do it.
    """

    def __init__(self, widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7,
                 dropout: float = 0.0, prior: float = 0.5, in_channels: int = 1):
        super().__init__()
        layers = [conv_block(in_channels, widths[0], stride=stem_stride, kernel=stem_kernel)]
        for c_in, c_out in zip(widths[:-1], widths[1:], strict=True):
            layers += [conv_block(c_in, c_out), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        # He initialisation for the ReLU stack (lecture 4); the head starts
        # with tiny weights and its bias at logit(prior), so that step 0
        # predicts the training mean instead of 0.5.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features((x - self.in_mean) / self.in_std)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


def split_backbone(arch: str, pretrained: bool) -> tuple[nn.Module, nn.Module, int]:
    """A torchvision ImageNet network cut in two: the trunk, the last stage, and that stage's width."""
    net = getattr(models, arch)(weights="DEFAULT" if pretrained else None)   # None: random weights
    if arch.startswith("resnet"):
        trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                              net.layer1, net.layer2, net.layer3)
        return trunk, net.layer4, net.fc.in_features
    raise ValueError(f"unknown backbone {arch!r}")


class PretrainedCNN(nn.Module):
    """An ImageNet network with its classifier replaced by lab 4's head: one logit."""

    def __init__(self, arch: str = "resnet18", pretrained: bool = True, freeze: str = "none",
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        self.trunk, self.tail, width = split_backbone(arch, pretrained)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * width, 1)
        self.register_buffer("rgb_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        # the head starts as SmallCNN's does: the untrained network predicts the training mean
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))
        # TASK 2a: the parts that do not learn
        self.frozen = {"none": [], "trunk": [self.trunk],
                       "backbone": [self.trunk, self.tail]}[freeze]
        for part in self.frozen:
            part.requires_grad_(False)

    def train(self, mode: bool = True) -> "PretrainedCNN":
        super().train(mode)
        for part in self.frozen:          # frozen BatchNorm keeps ImageNet's statistics
            part.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 1, H, W) grey photographs in [0, 1], as Photos returns them
        x = (x.expand(-1, 3, -1, -1) - self.rgb_mean) / self.rgb_std
        f = self.tail(self.trunk(x))
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


class PretrainedResNet(nn.Module):
    def __init__(self, architecture: str, prior: float, pretrained: bool):
        super().__init__()
        if architecture == "resnet18":
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            self.backbone = resnet18(weights=weights)
        elif architecture == "resnet34":
            weights = ResNet34_Weights.DEFAULT if pretrained else None
            self.backbone = resnet34(weights=weights)
        elif architecture == "resnet50":
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            self.backbone = resnet50(weights=weights)
        else:
            raise ValueError(f"unsupported pretrained architecture: {architecture}")
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.backbone.fc.weight, std=1e-3)
        nn.init.constant_(self.backbone.fc.bias, math.log(p / (1 - p)))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone((x - self.mean) / self.std).squeeze(1)


class PretrainedConvNeXt(nn.Module):
    def __init__(self, prior: float, pretrained: bool):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        self.backbone = convnext_tiny(weights=weights)
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Linear(in_features, 1)
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.backbone.classifier[2].weight, std=1e-3)
        nn.init.constant_(self.backbone.classifier[2].bias, math.log(p / (1 - p)))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone((x - self.mean) / self.std).squeeze(1)


class PretrainedSwin(nn.Module):
    def __init__(self, prior: float, pretrained: bool):
        super().__init__()
        weights = Swin_T_Weights.DEFAULT if pretrained else None
        self.backbone = swin_t(weights=weights)
        self.backbone.head = nn.Linear(self.backbone.head.in_features, 1)
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.backbone.head.weight, std=1e-3)
        nn.init.constant_(self.backbone.head.bias, math.log(p / (1 - p)))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone((x - self.mean) / self.std).squeeze(1)


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool = True) -> nn.Module:
    """The network the config names. `pretrained=False` only skips the ImageNet download
    (load_checkpoint overwrites every weight anyway).

    `model.name` builds lab 6's PretrainedCNN; `model.architecture` builds the earlier
    networks. A config with neither is the reference SmallCNN.
    """
    m = cfg["model"]
    name = m.get("name", "smallcnn")
    if name != "smallcnn":
        return PretrainedCNN(name, pretrained=pretrained and m.get("pretrained", True),
                             freeze=m.get("freeze", "none"), dropout=m.get("dropout", 0.0), prior=prior)
    pretrained = pretrained and m.get("pretrained", False)
    architecture = m.get("architecture", "smallcnn")
    if architecture in {"resnet18", "resnet34", "resnet50"}:
        return PretrainedResNet(architecture, prior, pretrained)
    if architecture == "convnext_tiny":
        return PretrainedConvNeXt(prior, pretrained)
    if architecture == "swin_t":
        return PretrainedSwin(prior, pretrained)
    if architecture != "smallcnn":
        raise ValueError(f"unknown model architecture: {architecture}")
    return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior,
                    in_channels=cfg["data"].get("channels", 1))


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model, cfg
