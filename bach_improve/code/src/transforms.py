from __future__ import annotations

from torchvision import transforms

from .stain import MacenkoStainNormalizer

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PROPOSED_MEAN = (0.5, 0.5, 0.5)
PROPOSED_STD = (0.5, 0.5, 0.5)


def _m1_train_ops(input_size: int) -> list:
    """Stronger color + scale aug (locked a priori for BACH-improve M1)."""
    return [
        transforms.RandomResizedCrop(input_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.8, 1.2)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.ToTensor(),
    ]


def _eval_ops(input_size: int) -> list:
    return [
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
    ]


def get_transforms(
    family: str,
    input_size: int,
    train: bool,
    aug_pack: str = "m1",
) -> transforms.Compose:
    """
    aug_pack:
      m1  — strong color/scale aug (train); plain resize eval
      m1n — m1 + Macenko stain norm on train and eval
    """
    use_norm = aug_pack.lower() in {"m1n", "m1+n", "m1_n"}
    mean = PROPOSED_MEAN if family == "proposed" else IMAGENET_MEAN
    std = PROPOSED_STD if family == "proposed" else IMAGENET_STD

    ops: list = []
    if use_norm:
        ops.append(MacenkoStainNormalizer())

    if train:
        ops.extend(_m1_train_ops(input_size))
    else:
        ops.extend(_eval_ops(input_size))

    ops.append(transforms.Normalize(mean, std))
    return transforms.Compose(ops)


# Back-compat wrappers
def get_proposed_transforms(input_size: int, train: bool, aug_pack: str = "m1"):
    return get_transforms("proposed", input_size, train, aug_pack)


def get_baseline_transforms(input_size: int, train: bool, aug_pack: str = "m1"):
    return get_transforms("baseline", input_size, train, aug_pack)
