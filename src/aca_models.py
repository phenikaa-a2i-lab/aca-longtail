"""Controlled neural backbones and long-tail loss functions for MedMNIST+ attribution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

DEFAULT_PRETRAINED_DIR = Path(__file__).resolve().parent.parent / "pretrained"
PRETRAINED_DIR = Path("/home/trangmx/Research/data/pretrained/hub/checkpoints")
RESNET18_WEIGHTS = PRETRAINED_DIR / "resnet18-f37072fd.pth"
RESNET50_WEIGHTS = PRETRAINED_DIR / "resnet50-11ad3fa6.pth"
VIT_B16_WEIGHTS = PRETRAINED_DIR / "vit_b_16-c867db91.pth"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SmallCNN(nn.Module):
    """Compact 3-stage CNN matching Drafts/ACA_paper.pdf for 28x28 MedMNIST."""

    def __init__(self, in_channels: int, n_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.feat_dim = 128
        self.classifier = nn.Linear(128, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class PretrainedResNet(nn.Module):
    """Offline-cached ImageNet-pretrained ResNet-18 / ResNet-50 for 224x224 MedMNIST+."""

    def __init__(self, arch: str, n_classes: int, use_pretrained: bool = True) -> None:
        super().__init__()
        if arch == "resnet18":
            net = tv_models.resnet18(weights=None)
            wpath = RESNET18_WEIGHTS
            feat_dim = 512
        elif arch == "resnet50":
            net = tv_models.resnet50(weights=None)
            wpath = RESNET50_WEIGHTS
            feat_dim = 2048
        else:
            raise ValueError(f"Unsupported arch: {arch}")

        if use_pretrained:
            if not wpath.is_file():
                raise FileNotFoundError(f"Offline pretrained weights missing: {wpath}")
            state = torch.load(wpath, map_location="cpu", weights_only=True)
            net.load_state_dict(state)

        self.backbone = nn.Sequential(*list(net.children())[:-1])
        self.feat_dim = feat_dim
        self.classifier = nn.Linear(feat_dim, n_classes)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self._prepare(x)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class PretrainedViT(nn.Module):
    """Offline-cached ImageNet-pretrained ViT-B/16 for 224x224 MedMNIST+."""

    def __init__(self, n_classes: int, use_pretrained: bool = True) -> None:
        super().__init__()
        net = tv_models.vit_b_16(weights=None)
        if use_pretrained:
            if not VIT_B16_WEIGHTS.is_file():
                raise FileNotFoundError(f"Offline pretrained weights missing: {VIT_B16_WEIGHTS}")
            state = torch.load(VIT_B16_WEIGHTS, map_location="cpu", weights_only=True)
            net.load_state_dict(state)

        self.feat_dim = net.heads.head.in_features
        net.heads = nn.Identity()
        self.backbone = net
        self.classifier = nn.Linear(self.feat_dim, n_classes)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self._prepare(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


def build_model(
    arch: str,
    in_channels: int,
    n_classes: int,
    use_pretrained: bool = True,
    pretrained_dir: Path | None = None,
) -> nn.Module:
    if arch == "small_cnn":
        return SmallCNN(in_channels=in_channels, n_classes=n_classes)
    if arch in ("resnet18", "resnet50"):
        return PretrainedResNet(arch=arch, n_classes=n_classes, use_pretrained=use_pretrained)
    if arch == "vit_b_16":
        return PretrainedViT(n_classes=n_classes, use_pretrained=use_pretrained)
    raise ValueError(f"Unknown arch: {arch}")


class LongTailLoss(nn.Module):
    """Supports weighted_ce (inverse-frequency), balanced_softmax, and unweighted_ce."""

    def __init__(self, loss_name: str, class_counts: np.ndarray, r_c: np.ndarray) -> None:
        super().__init__()
        if loss_name not in ("weighted_ce", "balanced_softmax", "unweighted_ce"):
            raise ValueError(f"Unknown loss_name: {loss_name}")
        self.loss_name = loss_name
        self.register_buffer("weights", torch.tensor(r_c, dtype=torch.float32))
        log_prior = np.log(np.maximum(class_counts.astype(np.float64), 1.0))
        self.register_buffer("log_prior", torch.tensor(log_prior, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f32 = logits.float()
        if self.loss_name == "weighted_ce":
            return F.cross_entropy(logits_f32, targets, weight=self.weights)
        if self.loss_name == "balanced_softmax":
            return F.cross_entropy(logits_f32 + self.log_prior.unsqueeze(0), targets)
        return F.cross_entropy(logits_f32, targets)
