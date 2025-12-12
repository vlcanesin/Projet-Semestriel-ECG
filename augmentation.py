import pandas as pd

import plotly.express as px
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from scipy.interpolate import CubicSpline

class ECGAugmentor:
    def __init__(self, jitter_prob=0.5, scaling_prob=0.5, mask_prob=0.5, prob=0.5):
        self.jitter_prob = jitter_prob
        self.scaling_prob = scaling_prob
        self.mask_prob = mask_prob

    def jitter(self, signal, noise_level=0.01):
        noise = np.random.normal(0, noise_level * np.std(signal), signal.shape)
        return signal + noise

    def scaling(self, signal, scale_range=(0.9, 1.1)):
        factor = np.random.uniform(*scale_range)
        return signal * factor

    def time_mask(self, signal, mask_ratio=0.1):
        mask_len = int(mask_ratio * len(signal))
        start = np.random.randint(0, len(signal)-mask_len)
        signal = signal.copy()
        signal[start:start+mask_len] = 0
        return signal

    def augment(self, signal): # Each signal could undergo one or multiple transformations
        signal = np.array(signal)

        if np.random.rand() < self.jitter_prob:
            signal = self.jitter(signal)

        if np.random.rand() < self.scaling_prob:
            signal = self.scaling(signal)

        if np.random.rand() < self.mask_prob:
            signal = self.time_mask(signal)
            
    def __call__(self, signal):
        if (n <= self.prob):
            sig = self.augment(signal)
            return sig
        else:
            return signal
        

class add_noise:
    def __init__(self, noise_level=0.01, prob=0.5):
        self.noise_level = noise_level
        self.prob = prob
    def __call__(self, signal):
        n = np.random.random_sample()
        if (n <= self.prob):
            signal = signal.astype(np.float32)
            amp = np.max(signal) - np.min(signal)
            sigma = noise_level * amp
            noise = np.random.normal(0, sigma, size=signal.shape)
            return signal + noise
        else:
            return signal
        
class time_shift:
    def __init__(self, n_knots=6, sigma=0.04, prob=0.5):
        self.max_shift = max_shift
        self.prob = prob
    def __call__(self, signal):
        n = np.random.random_sample()
        if (n <= self.prob):
            shift = np.random.randint(-max_shift, max_shift + 1)
            return np.roll(signal, shift)
        else:
            return signal
        
class mag_warping:
    def __init__(self, max_shift=10, prob=0.5):
        self.n_knots = n_knots
        self.sigma = sigma     
        self.prob = prob
    def __call__(self, signal):
        n = np.random.random_sample()
        if (n <= self.prob):
            L = len(signal)
            signal = signal.astype(np.float32)
            knot_x = np.linspace(0, L - 1, n_knots)
            knot_y = np.random.normal(loc=1.0, scale=sigma, size=n_knots)
            spline = CubicSpline(knot_x, knot_y)
            warp = spline(np.arange(L))
            return signal * warp
        else:
            return signal

