import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt
from typing import List

class MultiLevelDWT(nn.Module):
    def __init__(self, wavelet='db2', levels=3):
        super(MultiLevelDWT, self).__init__()
        
        self.levels = levels
        
        w = pywt.Wavelet(wavelet)
        dec_lo = torch.tensor(w.dec_lo[::-1], dtype=torch.float32)
        dec_hi = torch.tensor(w.dec_hi[::-1], dtype=torch.float32)
        
        self.filter_length = len(dec_lo)
        
        ll = torch.outer(dec_lo, dec_lo)
        lh = torch.outer(dec_lo, dec_hi)
        hl = torch.outer(dec_hi, dec_lo)
        hh = torch.outer(dec_hi, dec_hi)
        
        self.filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer('w_filter', self.filters)

    def forward_one_level(self, x):
        """Helper to run a single DWT step"""
        b, c, h, w = x.shape
        x_reshaped = x.view(b * c, 1, h, w)
        
        # Dynamic Padding
        pad_total = self.filter_length - 2
        pad_l = pad_total // 2
        pad_r = pad_total - pad_l
        
        if pad_total > 0:
            x_reshaped = F.pad(x_reshaped, (pad_l, pad_r, pad_l, pad_r), mode='reflect')
            
        coeffs = F.conv2d(x_reshaped, self.w_filter, stride=2, padding=0)
        coeffs = coeffs.view(b, c, 4, coeffs.shape[2], coeffs.shape[3])
        
        ll = coeffs[:, :, 0, :, :]
        lh = coeffs[:, :, 1, :, :]
        hl = coeffs[:, :, 2, :, :]
        hh = coeffs[:, :, 3, :, :]
        
        return ll, (lh, hl, hh)

    def forward(self, x):
        coefficients = {}
        curr_ll = x
        
        for i in range(self.levels):
            # Run the transform on the current LL band
            curr_ll, (lh, hl, hh) = self.forward_one_level(curr_ll)
            coefficients[f'level{i + 1}_ll'] = curr_ll
            coefficients[f'level{i + 1}_lh'] = lh
            coefficients[f'level{i + 1}_hl'] = hl
            coefficients[f'level{i + 1}_hh'] = hh
        return coefficients
    


# WAVELET SUBBAND NORMALIZATION MODULE

class WaveletSubbandNormalization(nn.Module):
    
    def __init__(self, channels: int, num_subbands: int = 4):
        """
        Args:
            channels: Number of channels in each subband
            num_subbands: Number of subbands (typically 4: LL, LH, HL, HH)
        """
        super(WaveletSubbandNormalization, self).__init__()
        
        self.num_subbands = num_subbands
        
        # Separate normalization for each subband type
        self.normalizations = nn.ModuleList([
            nn.InstanceNorm2d(channels, affine=True)
            for _ in range(num_subbands)
        ])
        
        # Additional learnable scaling per subband (for importance weighting)
        self.subband_scales = nn.Parameter(torch.ones(num_subbands))
    
    def forward(self, subbands: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            subbands: List of [LL, LH, HL, HH] tensors
        """
        normalized = []
        for i, (subband, norm) in enumerate(zip(subbands, self.normalizations)):
            normed = norm(subband) * self.subband_scales[i]
            normalized.append(normed)
        return normalized


class AdaptiveWaveletNormalization(nn.Module):

    def __init__(self, channels: int, reduction: int = 4):
        super(AdaptiveWaveletNormalization, self).__init__()

        self.channels = channels

        # Instance norm for removing instance-specific statistics
        self.instance_norm = nn.InstanceNorm2d(channels, affine=False)

        # Ensure reduced_channels is at least 1 to avoid zero-element tensors
        reduced_channels = max(channels // reduction, 1)

        # Channel attention to learn which channels to emphasize/suppress
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced_channels),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels),
            nn.Sigmoid()
        )

        # Learnable affine parameters
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize
        normalized = self.instance_norm(x)
        
        # Channel attention
        attention = self.channel_attention(x).view(x.size(0), -1, 1, 1)
        
        # Apply attention and affine transform
        out = normalized * attention * self.gamma + self.beta
        
        return out
    

class AdaptiveWaveletNormalizationImproved(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super(AdaptiveWaveletNormalizationImproved, self).__init__()
        
        # 1. Instance Norm for domain alignment (removes ethnic style)
        self.instance_norm = nn.InstanceNorm2d(channels, affine=False)
        
        # 2. Attention to determine "Domain Sensitivity"
        # If attention is 1, the channel is "safe" (keep original).
        # If attention is 0, the channel is "biased" (use normalized).
        reduced_channels = max(channels // reduction, 1)
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced_channels),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels),
            nn.Sigmoid()
        )
        
        # 3. Learnable Affine parameters (Style Recovery)
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # A. Compute Domain-Invariant Representation
        x_norm = self.instance_norm(x)
        
        # B. Compute Domain-Sensitivity Score
        # "a" tells us how much of the original signal to keep
        a = self.channel_attention(x).view(x.size(0), -1, 1, 1)
        
        # C. Gated Fusion (The "Draft" Logic)
        # Mix normalized (bias-free) and original (information-rich) features
        # If a channel is highly biased, 'a' should be low -> heavily rely on x_norm
        # If a channel is structurally critical, 'a' should be high -> preserve x
        out = a * x + (1 - a) * x_norm
        
        # D. Affine Refinement
        out = out * self.gamma + self.beta
        
        return out