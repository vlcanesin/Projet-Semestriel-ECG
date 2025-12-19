import numpy as np
from scipy.interpolate import CubicSpline
import torch
import torch.nn.functional as F

class ECGAugmentor:
    def __init__(self, jitter_prob=0.5, scaling_prob=0.5, mask_prob=0.5, prob=1.0):
        self.jitter_prob = jitter_prob
        self.scaling_prob = scaling_prob
        self.mask_prob = mask_prob
        self.prob = prob

    def jitter(self, signal, noise_level=0.01):
        """
        Adds Gaussian noise to the signal.
        """
        noise = np.random.normal(0, noise_level * np.std(signal), signal.shape)
        return signal + noise

    def scaling(self, signal, scale_range=(0.9, 1.1)):
        """
        Scales the signal by a random factor within the specified range.
        """
        factor = np.random.uniform(*scale_range)
        return signal * factor

    def time_mask(self, signal, mask_ratio=0.1):
        """
        Masks a random segment of the signal by setting it to zero.
        """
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
        n = np.random.random_sample()
        if (n <= self.prob):
            sig = self.augment(signal)
            return sig
        else:
            return signal

class AddNoise:
    """
    Adds Gaussian noise to the signal
    Args:
        noise_level: standard deviation of the Gaussian noise as a fraction of signal amplitude
        prob: probability of applying the augmentation
    """
    def __init__(self, noise_level=0.01, prob=1.0):
        self.noise_level = noise_level
        self.prob = prob
    
    def __call__(self, signal):
        n = np.random.random_sample()
        if (n <= self.prob):
            signal = signal.astype(np.float32)
            amp = np.max(signal) - np.min(signal)
            sigma = self.noise_level * amp
            noise = np.random.normal(0, sigma, size=signal.shape)
            return signal + noise
        else:
            return signal
        
class TimeShift:
    """
    Shift the signal in time
    Args:
        max_shift: maximum number of samples to shift
        prob: probability of applying the augmentation
    """
    def __init__(self, max_shift=10, prob=1.0):
        self.max_shift = max_shift
        self.prob = prob
        
    def __call__(self, signal):
        n = np.random.random_sample()
        if (n <= self.prob):
            shift = np.random.randint(-self.max_shift, self.max_shift + 1)
            return np.roll(signal, shift) #roll=shift in which the elements that fall off one end are re-introduced at the other end
        else:
            return signal
        
class MagWarping:
    """
    Magnitude Warping using cubic splines
    Args:
        n_knots: number of knots for the cubic spline
        sigma: standard deviation of the Gaussian noise added to the knots
        prob: probability of applying the augmentation
    """
    def __init__(self, n_knots=6, sigma=0.02, prob=1.0):
        self.n_knots = n_knots
        self.sigma = sigma     
        self.prob = prob

    def __call__(self, signal):
        n = np.random.random_sample()
        if (n <= self.prob):
            # print(f"signal shape: {signal.shape}")
            L = len(signal)
            signal = signal.astype(np.float32)
            knot_x = np.linspace(0, L - 1, self.n_knots)
            knot_y = np.random.normal(loc=1.0, scale=self.sigma, size=self.n_knots)
            spline = CubicSpline(knot_x, knot_y)
            warp = spline(np.arange(L))
            return signal * warp
        else:
            return signal

class DiffeomorphicTWarp:
    """
    Diffeomorphic Time Warping
    Args:
        strength: controls the intensity of the warping
        sigma: standard deviation for Gaussian smoothing
        prob: probability of applying the augmentation
    """
    def __init__(self, strength=0.005, sigma=15, prob=1.0):
        self.strength = strength
        self.sigma = sigma
        self.prob = prob

    def gaussian_smooth_1d(self, signal):
        """
        Applies 1D Gaussian smoothing to the input signal
        Args:
            signal: input tensor of shape (B, C, L)
        Returns:
            smoothed signal of the same shape
        """
        # kernel here is a 1D array of weights used to smooth the signal
        kernel_size = int(6 * self.sigma + 1)  # ensure kernel covers significant area
        if kernel_size % 2 == 0:
            kernel_size += 1

        t = torch.arange(kernel_size, device=signal.device) - kernel_size // 2
        kernel = torch.exp(-0.5 * (t / self.sigma) ** 2) 
        kernel = kernel / kernel.sum() # normalize the kernel
        kernel = kernel.view(1, 1, -1) 

        return F.conv1d(signal, kernel, padding=kernel_size // 2, groups=signal.shape[1])
    
    def __call__(self, signal):
        n = np.random.random_sample()
        if (n <= self.prob):
            B, C, L = signal.shape  # batch size, channels, length
            device = signal.device

            # sample smooth velocity field
            v = torch.randn(B, 1, L, device=device) * self.strength # courbe de vitesse
            v = self.gaussian_smooth_1d(v, self.sigma)

            v = torch.exp(v) 

            #normalisation to [0,1]
            phi = torch.cumsum(v, dim=-1) #add the velocity to the time dimension
            phi = phi / phi[..., -1:].clamp(min=1e-6) # Normalize to [0, 1]

            #resampling with grid_sample
            x_grid = 2 * phi - 1           
            y_grid = torch.zeros_like(x_grid)  
            grid = torch.stack((x_grid, y_grid), dim=-1) 
            x = x.unsqueeze(2)
            x_warp = F.grid_sample(
                x,
                grid,
                mode="bilinear",
                align_corners=True,
                padding_mode="border",
            )
            return x_warp.squeeze(2)
        else:
            return signal



