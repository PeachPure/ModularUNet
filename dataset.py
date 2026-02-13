"""Oxford-IIIT Pet Dataset loader for U-Net segmentation."""
import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class PetSegDataset(Dataset):
    """
    Oxford-IIIT Pet Dataset for binary segmentation.
    Trimap labels: 1=foreground, 2=background, 3=boundary
    Converted to: 1=foreground(pet), 0=background(+boundary)

    Supports two modes:
    1. Full dataset: root_dir contains images/, annotations/trimaps/, annotations/trainval.txt
    2. Flat directory: root_dir contains images/ and masks/, no split file
    """

    def __init__(self, root_dir, split="trainval", img_size=256, ids=None):
        self.root_dir = root_dir
        self.img_size = img_size

        mask_dir_flat = os.path.join(root_dir, "masks")
        if os.path.exists(mask_dir_flat):
            # Flat mode (test_100)
            self.img_dir = os.path.join(root_dir, "images")
            self.mask_dir = mask_dir_flat
            if ids is not None:
                self.ids = ids
            else:
                self.ids = [os.path.splitext(f)[0] for f in os.listdir(self.img_dir)
                            if f.endswith(".jpg")]
        else:
            # Full dataset mode
            self.img_dir = os.path.join(root_dir, "images")
            self.mask_dir = os.path.join(root_dir, "annotations", "trimaps")
            split_file = os.path.join(root_dir, "annotations", f"{split}.txt")
            with open(split_file, "r") as f:
                self.ids = [line.strip().split()[0] for line in f.readlines()]

        # Filter out samples without both image and mask
        valid_ids = []
        for name in self.ids:
            img_path = os.path.join(self.img_dir, name + ".jpg")
            mask_path = os.path.join(self.mask_dir, name + ".png")
            if os.path.exists(img_path) and os.path.exists(mask_path):
                valid_ids.append(name)
        self.ids = valid_ids

        self.img_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx]

        # Load image
        img = Image.open(os.path.join(self.img_dir, name + ".jpg")).convert("RGB")
        img = self.img_transform(img)

        # Load mask
        mask = Image.open(os.path.join(self.mask_dir, name + ".png"))
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)
        mask = np.array(mask)

        # Convert trimap to binary: 1(foreground)->1, 2(background)->0, 3(boundary)->0
        mask = (mask == 1).astype(np.int64)
        mask = torch.from_numpy(mask)

        return img, mask
