# __init__.py

import os # 确保导入 os，尽管在这个文件中可能不直接使用，但子模块可能需要

# Import standard dataset classes
from .oxford_pets import OxfordPets
from .eurosat import EuroSAT
from .ucf101 import UCF101
from .sun397 import SUN397
from .caltech101 import Caltech101
from .dtd import DescribableTextures
from .fgvc import FGVCAircraft
from .food101 import Food101
from .oxford_flowers import OxfordFlowers
from .stanford_cars import StanfordCars
from .imagenetv2 import ImageNetV2
from .imagenet_a import ImageNetA
from .imagenet_r import ImageNetR
from .imagenet_sketch import ImageNetSketch
from .cifar10 import CIFAR10
from .cifar10c import CIFAR10CSeverity5KnownUnknown # 原始 CIFAR10C，加载所有 severity 5 数据
from .cross_cifar_svhn import CrossDatasetCIFAR10SVHNC
from .cross_cifar100_svhn import CrossDatasetCIFAR100SVHNC
from .cross_tiny_imagenet_o_c import CrossDatasetTinyImageNetOC


# Standard corruption types in order (CIFAR-10-C/ImageNet-C common types)
CIFAR10C_19_CORRUPTION_TYPES = [
    "gaussian_noise",       # 1
    "shot_noise",           # 2
    "impulse_noise",        # 3
    "defocus_blur",         # 4
    "glass_blur",           # 5
    "motion_blur",          # 6
    "zoom_blur",            # 7
    "snow",                 # 8
    "frost",                # 9
    "fog",                  # 10
    "brightness",           # 11
    "contrast",             # 12
    "elastic_transform",    # 13
    "pixelate",             # 14
    "jpeg_compression",     # 15
    "speckle_noise",        # 16
    "gaussian_blur",        # 17
    "spatter",              # 18
    "saturate"              # 19
]

IMAGENET_C_15_CORRUPTION_TYPES = CIFAR10C_19_CORRUPTION_TYPES[:15]

# --- Build the dataset list ---
dataset_list = {
    # Standard datasets
    "oxford_pets": OxfordPets,
    "eurosat": EuroSAT,
    "ucf101": UCF101,
    "sun397": SUN397,
    "caltech101": Caltech101,
    "dtd": DescribableTextures,
    "fgvc": FGVCAircraft,
    "food101": Food101,
    "oxford_flowers": OxfordFlowers,
    "stanford_cars": StanfordCars,
    "imagenet-v": ImageNetV2,
    "imagenet-a": ImageNetA,
    "imagenet-r": ImageNetR,
    "imagenet-s": ImageNetSketch,
    "cifar10": CIFAR10,
    "cifar10c": CIFAR10CSeverity5KnownUnknown,
    "cifar10c_svhnc": CrossDatasetCIFAR10SVHNC,
    "cifar100c_svhnc": CrossDatasetCIFAR100SVHNC,
    "tiny_imagenet-o": CrossDatasetTinyImageNetOC,
}

if CrossDatasetCIFAR10SVHNC is not None:
    for i, corruption_name in enumerate(CIFAR10C_19_CORRUPTION_TYPES):
        dataset_key = f"ood{i+1}" # ood1, ood2, ...
        dataset_list[dataset_key] = lambda root, name=corruption_name: CrossDatasetCIFAR10SVHNC(root, corruption_filter=name)
else:
    print("Warning: CrossDatasetCIFAR10SVHNC not loaded, cannot add oodX dataset entries.")

if CrossDatasetCIFAR100SVHNC is not None:
    for i, corruption_name in enumerate(CIFAR10C_19_CORRUPTION_TYPES):
        dataset_key = f"ood100c{i+1}" # e.g., ood100_c1 for gaussian_noise
        dataset_list[dataset_key] = lambda root, name=corruption_name: CrossDatasetCIFAR100SVHNC(root, corruption_filter=name)
else:
    print("Warning: CrossDatasetCIFAR100SVHNC not loaded, cannot add ood100_cX (CIFAR100-C based) dataset entries.")

if CrossDatasetTinyImageNetOC is not None:
    for i, corruption_name in enumerate(IMAGENET_C_15_CORRUPTION_TYPES):
        dataset_key = f"tiny{i+1}" # tiny1, tiny2, ..., tiny15 (or tiny19)
        dataset_list[dataset_key] = lambda root, name=corruption_name: CrossDatasetTinyImageNetOC(root, corruption_filter=name)
else:
    print("Warning: CrossDatasetTinyImageNetOC not loaded, cannot add tinyX dataset entries.")


def build_dataset(dataset_name, root_path):
    """
    Builds and returns a dataset object.
    Handles standard dataset names and dynamically generated names.
    """
    if dataset_name in dataset_list:
        builder = dataset_list[dataset_name]
        print(f"Building dataset '{dataset_name}'...")
        return builder(root_path)
    else:
        available_keys_str = "\n  ".join(sorted(dataset_list.keys()))
        raise ValueError(f"Dataset '{dataset_name}' is not available. Available dataset keys are:\n  {available_keys_str}")