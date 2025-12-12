import numpy as np
from scipy.interpolate import CubicSpline

class ECGAugmentor:
    def __init__(self, jitter_prob=0.5, scaling_prob=0.5, mask_prob=0.5, prob=1.0):
        self.jitter_prob = jitter_prob
        self.scaling_prob = scaling_prob
        self.mask_prob = mask_prob
        self.prob = prob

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
        n = np.random.random_sample()
        if (n <= self.prob):
            sig = self.augment(signal)
            return sig
        else:
            return signal
        

class AddNoise:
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
    def __init__(self, max_shift=10, prob=1.0):
        self.max_shift = max_shift
        self.prob = prob
        
    def __call__(self, signal):
        n = np.random.random_sample()
        if (n <= self.prob):
            shift = np.random.randint(-self.max_shift, self.max_shift + 1)
            return np.roll(signal, shift)
        else:
            return signal
        
class MagWarping:
    def __init__(self, n_knots=6, sigma=0.02, prob=1.0):
        self.n_knots = n_knots
        self.sigma = sigma     
        self.prob = prob

    def __call__(self, signal):
        n = np.random.random_sample()
        if (n <= self.prob):
            print(f"signal shape: {signal.shape}")
            L = len(signal)
            signal = signal.astype(np.float32)
            knot_x = np.linspace(0, L - 1, self.n_knots)
            knot_y = np.random.normal(loc=1.0, scale=self.sigma, size=self.n_knots)
            spline = CubicSpline(knot_x, knot_y)
            warp = spline(np.arange(L))
            return signal * warp
        else:
            return signal

