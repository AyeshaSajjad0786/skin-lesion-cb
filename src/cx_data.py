import os
import pandas as pd
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset
from config import CACHE_DIR, IMAGENET_MEAN, IMAGENET_STD

IMG_DIR = os.path.join(CACHE_DIR, "img224")
norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
train_tf = T.Compose([T.RandomHorizontalFlip(0.5), T.RandomVerticalFlip(0.5),
                      T.RandomRotation(180), T.ColorJitter(0.1, 0.1, 0.1, 0.02),
                      T.ToTensor(), norm])
eval_tf = T.Compose([T.ToTensor(), norm])


class LesionDataset(Dataset):
    """Returns (image, label). Auxiliary networks run on this same augmented tensor."""
    def __init__(self, csv_path, train=False, limit=None):
        df = pd.read_csv(csv_path)
        if limit:
            df = df.sample(min(limit, len(df)), random_state=0)
        self.names = df["image"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tf = train_tf if train else eval_tf

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        n = n if n.endswith(".png") else n + ".png"
        with Image.open(os.path.join(IMG_DIR, n)) as im:
            return self.tf(im.convert("RGB")), self.labels[i]