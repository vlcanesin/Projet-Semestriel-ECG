import torch
from torch.utils.data import Dataset
import numpy as np

class AugmentedDataset(Dataset):
    def __init__(self, X, y, p, augmentations=None):
        """
        Parameters:
        -----------
        X : numpy array or torch.Tensor
            Input data.
        y : numpy array or torch.Tensor
            Labels.
        p : float
            Probability of applying the augmentations.
        augmentations : list of callables
            Each augmentation must take a single X sample and return an augmented version.
        """
        self.X = X
        self.y = y
        self.p = p
        self.augmentations = augmentations if augmentations is not None else []

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        # Convert to NumPy
        if torch.is_tensor(x):
            x = x.squeeze(0).numpy()

        # Apply augmentations sequentially
        if torch.rand(1).item() < self.p:
            for aug in self.augmentations:
                x = aug(x)

        # Convert back to Tensor
        x = torch.tensor(x)
        x.unsqueeze(0)

        return x, y


class ImbalancedAugmentedDataset(Dataset):
    def __init__(self, X, y, min_p=0.1, max_p=0.9, augmentations=None):
        """
        Parameters:
        -----------
        X : numpy array or torch.Tensor
            Input data.
        y : numpy array or torch.Tensor
            Labels.
        min_p : float
            Minimum probability of applying an augmentation to a sample of a given class.
        max_p : float
            Maximum probability of applying an augmentation to a sample of a given class.
        augmentations : list of callables
            Each augmentation must take a single X sample and return an augmented version.
        """
        self.X = X
        self.y = y
        self.augmentations = augmentations if augmentations is not None else []
        self.class_aug_probs = self.compute_aug_probs(min_p, max_p)

    def compute_aug_probs(self, min_p, max_p):
        labels = torch.tensor(self.y)
        counts = torch.bincount(labels)

        inv_freq = 1.0 / counts.float()

        # Normalize to [0, 1]
        inv_norm = (inv_freq - inv_freq.min()) / (inv_freq.max() - inv_freq.min())

        # Scale to [min_p, max_p]
        probs = min_p + inv_norm * (max_p - min_p)
        return probs

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        # Convert to NumPy
        if torch.is_tensor(x):
            x = x.squeeze(0).numpy()

        # Augment with class-dependent probability
        if torch.rand(1).item() < self.class_aug_probs[y]:
            for t in self.transforms:
                x = t(x)

        # Convert back to Tensor
        x.unsqueeze(0)
        x = torch.tensor(x)

        return x, y