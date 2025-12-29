import torch
from torch.utils.data import Dataset
import numpy as np

from training.trainfuncs import normalize_ecg_data

class AugmentedDataset(Dataset):
    def __init__(self, X, y, p, augmentations=None, normalize_per_sample=True):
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
        normalize_per_sample : bool
            If ECGs should be normalized (per-sample normalization)
        """
        self.X = X
        self.y = y
        self.p = p
        self.augmentations = augmentations if augmentations is not None else []
        self.normalize_per_sample = normalize_per_sample

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        # Convert to NumPy
        device = torch.device("cpu")
        if torch.is_tensor(x):
            device = x.device
            x = x.squeeze(0).cpu().numpy()

        # Apply augmentations sequentially
        if torch.rand(1).item() < self.p:
            for aug in self.augmentations:
                x = aug(x)

        # Convert back to Tensor
        x = torch.tensor(x).float().to(device)
        x = x.unsqueeze(0)

        if self.normalize_per_sample:
            x = normalize_ecg_data(x)

        return x, y


class ImbalancedAugmentedDataset(Dataset):
    def __init__(self, X, y, min_p=0.1, max_p=0.9, augmentations=None, normalize_per_sample=True):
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
        normalize_per_sample : bool
            If ECGs should be normalized (per-sample normalization)
        """
        self.X = X
        self.y = y
        self.augmentations = augmentations if augmentations is not None else []
        self.class_aug_probs = self.compute_aug_probs(min_p, max_p)
        self.normalize_per_sample = normalize_per_sample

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
        device = torch.device("cpu")
        if torch.is_tensor(x):
            device = x.device
            x = x.squeeze(0).cpu().numpy()

        # Augment with class-dependent probability
        if torch.rand(1).item() < self.class_aug_probs[y]:
            for t in self.transforms:
                x = t(x)

        # Convert back to Tensor
        x = torch.tensor(x).float().to(device)
        x = x.unsqueeze(0)

        if self.normalize_per_sample:
            x = normalize_ecg_data(x)

        return x, y