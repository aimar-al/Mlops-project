"""Model construction for Lab 3: transfer learning for Oxford-IIIT Pet.

The final model is an nn.Sequential with two parts:
  1. an ImageNetNormalize layer (a small nn.Module), and
  2. the pretrained backbone with a new final linear layer of num_classes
     outputs.
Because the normalization is a layer of the model, it is exported inside
the ONNX file; the serving code only resizes the image and scales it to
[0, 1], and never normalizes again (train-serving skew).

The parameters of the feature extractor are frozen: transfer learning only
trains the new final layer, and the optimizer receives exactly the
parameters with requires_grad=True.
"""

import torch
import torch.nn as nn
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SUPPORTED_MODELS = ("mobilenet_v2", "mobilenet_v3_small", "resnet18", "efficientnet_b0")


class ImageNetNormalize(nn.Module):
    """First layer of the final model: ImageNet normalization of [0, 1] RGB images."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return (images - self.mean) / self.std


def _replace_final_layer(backbone: nn.Module, model_name: str, num_classes: int) -> None:
    """Give the classifier of the backbone as many outputs as classes."""
    if model_name in ("mobilenet_v2", "mobilenet_v3_small", "efficientnet_b0"):
        old_linear = backbone.classifier[-1]
        backbone.classifier[-1] = nn.Linear(old_linear.in_features, num_classes)
    elif model_name == "resnet18":
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")


def _freeze_feature_extractor(backbone: nn.Module, model_name: str) -> None:
    """Freeze every parameter except the final layer we just replaced."""
    if model_name == "resnet18":
        for name, parameter in backbone.named_parameters():
            parameter.requires_grad = "fc" in name
    else:
        for parameter in backbone.features.parameters():
            parameter.requires_grad = False


def build_model(model_name: str = "mobilenet_v2", num_classes: int = 37, seed: int = 42):
    """Build normalization + pretrained backbone with a new head, frozen features.

    The seed is fixed right before creating the model so that the random
    initialization of the new final layer is reproducible.
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {model_name}. Choose one of {SUPPORTED_MODELS}")
    torch.manual_seed(seed)
    weights = torchvision.models.get_model_weights(model_name).DEFAULT
    backbone = torchvision.models.get_model(model_name, weights=weights)
    _replace_final_layer(backbone, model_name, num_classes)
    _freeze_feature_extractor(backbone, model_name)
    return nn.Sequential(ImageNetNormalize(), backbone)
