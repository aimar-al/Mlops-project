"""Dataset loading for the Oxford-IIIT Pet classification task (Lab 3).

Builds reproducible train/validation loaders from the official trainval
partition (an 80/20 split, seeded). The official test partition is never
loaded here: it is only used once, by the model selection script, to give
an unbiased estimate of the selected model.

The transforms do not normalize: the ImageNet normalization is the first
layer of the final model (see train/model.py), so it travels inside the
ONNX file and the inference code only has to resize the image and scale
it to [0, 1] (this avoids train-serving skew).
"""

import torch
from torchvision import datasets, transforms

TRAINVAL_SPLIT = "trainval"
IMAGE_SIZE = (224, 224)
TRAIN_FRACTION = 0.8


def build_transforms() -> transforms.Compose:
    """Resize to the input size of the pretrained backbones and scale to [0, 1]."""
    return transforms.Compose([transforms.Resize(IMAGE_SIZE), transforms.ToTensor()])


def build_dataloaders(config: dict):
    """Create the train and validation loaders from the trainval partition.

    The split and the shuffle are seeded, so every run with the same seed
    sees exactly the same data (reproducibility).
    Returns (train_loader, val_loader, num_classes, class_names).
    """
    full = datasets.OxfordIIITPet(
        root=config["data_dir"],
        split=TRAINVAL_SPLIT,
        download=True,
        transform=build_transforms(),
    )
    num_classes = len(full.classes)
    split_generator = torch.Generator().manual_seed(config["seed"])
    train_size = int(TRAIN_FRACTION * len(full))
    train_set, val_set = torch.utils.data.random_split(
        full, [train_size, len(full) - train_size], generator=split_generator
    )
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        generator=torch.Generator().manual_seed(config["seed"]),
        persistent_workers=config["num_workers"] > 0,
    )
    val_loader = torch.utils.data.DataLoader(
        val_set,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        persistent_workers=config["num_workers"] > 0,
    )
    return train_loader, val_loader, num_classes, full.classes
