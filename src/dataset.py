"""Dataset and transforms. Random augmentation is applied to the training split only."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from models import CLASSES

IMG_SIZE = 128
MEAN, STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)

# Deterministic preprocessing: used for val/test in every experiment and for train in the baseline.
eval_tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])

# Training-only augmentation. The four operations are also available one at a time for the ablation.
_RRC = T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.8, 1.25))
_RESIZE = T.Resize((IMG_SIZE, IMG_SIZE))
_FLIP, _ROT = T.RandomHorizontalFlip(), T.RandomRotation(15)
_COLOR = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2)
_TAIL = [T.ToTensor(), T.Normalize(MEAN, STD)]

train_aug_tf = T.Compose([_RRC, _FLIP, _ROT, _COLOR, *_TAIL])   # experiments 2, 3 and 5
single_aug_tf = {
    "aug_rrc": T.Compose([_RRC, *_TAIL]),
    "aug_flip": T.Compose([_RESIZE, _FLIP, *_TAIL]),
    "aug_rot": T.Compose([_RESIZE, _ROT, *_TAIL]),
    "aug_color": T.Compose([_RESIZE, _COLOR, *_TAIL]),
}

# name -> (training transform, image folder). Validation and test always use eval_tf.
EXPERIMENTS = {
    "baseline": (eval_tf, "raw"),
    "augment": (train_aug_tf, "raw"),
    "deeper": (train_aug_tf, "raw"),
    "sam_crop": (eval_tf, "crops"),
    "sam_crop_augment": (train_aug_tf, "crops"),
    **{k: (v, "raw") for k, v in single_aug_tf.items()},
}


class ScrapbookDataset(Dataset):
    def __init__(self, split, transform, root="data", image_dir="raw"):
        df = pd.read_csv(Path(root) / "splits.csv")
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.transform = transform
        # The dataset is tiny, so decode once and keep it in memory (capped at 256 px).
        self.images = []
        for f in self.df["file"]:
            im = Image.open(Path(root) / image_dir / f).convert("RGB")
            im.thumbnail((256, 256))
            self.images.append(im)
        self.labels = [CLASSES.index(c) for c in self.df["label"]]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def load_image(path):
    """Preprocess one image file for inference -> 1x3x128x128 tensor."""
    return eval_tf(Image.open(path).convert("RGB")).unsqueeze(0)
