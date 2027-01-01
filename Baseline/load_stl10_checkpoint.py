"""Load the exported STL-10 ResNet-18 models and their evaluation transforms."""

from pathlib import Path

import torch
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18


CHECKPOINT_DIR = Path(__file__).resolve().parent / "project" / "checkpoints" / "resnet18_stl10_layer3_layer4"
LAYER3_CHECKPOINTS = {
    "E1": CHECKPOINT_DIR / "uniform_e1.pth",
    "Adaptive": CHECKPOINT_DIR / "adaptive_whole_image.pth",
    "E4": CHECKPOINT_DIR / "sample_adaptive_e4.pth",
}


def load_stl10_checkpoint(checkpoint_path, device="cpu"):
    """Return a model in eval mode, its preprocessing, and its class names."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "resnet18" or checkpoint.get("dataset") != "STL10":
        raise ValueError(f"Expected an exported ResNet-18 STL-10 checkpoint: {checkpoint_path}")

    model = resnet18(weights=None)
    class_names = checkpoint["class_names"]
    model.fc = nn.Sequential(nn.Linear(model.fc.in_features, len(class_names)))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.requires_grad_(False)
    for layer in checkpoint["trainable_layers"]:
        getattr(model, layer).requires_grad_(True)

    preprocessing = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(checkpoint["normalization_mean"], checkpoint["normalization_std"]),
    ])
    return model.to(device).eval(), preprocessing, class_names
