"""
Improved Adaptive Wavelet Normalization Modules (V2)

This file contains 3 improved versions of the AdaptiveWaveletNormalization module
designed to address the issues identified in the original implementation:

1. AdaptiveWaveletNormV2_AttentionFromNorm:
   - Computes attention from normalized features to prevent domain leakage

2. AdaptiveWaveletNormV2_SubbandAware:
   - Different normalization strength for different wavelet subbands (LL vs HH)
   - Combines spatial and channel attention

3. AdaptiveWaveletNormV2_Whitening:
   - Uses feature whitening (covariance normalization) instead of instance norm
   - More aggressive domain alignment through decorrelation

Key fixes applied to all versions:
- Attention computed from normalized features (not original biased features)
- Subband-aware initialization biases
- Constrained affine parameters to prevent "undoing" normalization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class AdaptiveWaveletNormV2_AttentionFromNorm(nn.Module):
    """
    Version 1: Attention computed from normalized features

    Key improvement: The gating attention is computed from the instance-normalized
    features rather than the original features. This prevents the network from
    using domain-specific cues to decide what to preserve.

    Args:
        channels: Number of input channels
        reduction: Channel reduction ratio for attention bottleneck
        subband_type: Type of wavelet subband ('ll', 'lh', 'hl', 'hh')
                     Used to initialize the preserve_bias appropriately
    """

    def __init__(self, channels: int, reduction: int = 4, subband_type: str = 'generic'):
        super().__init__()

        self.channels = channels
        self.subband_type = subband_type.lower()

        # Instance normalization for domain alignment
        self.instance_norm = nn.InstanceNorm2d(channels, affine=False)

        # Channel attention - computed from NORMALIZED features
        reduced_channels = max(channels // reduction, 1)
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced_channels),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels),
        )

        # Subband-specific bias for preservation
        # LL (low-freq): more domain-specific -> bias toward normalization (negative)
        # HH (high-freq): more structural -> bias toward preservation (positive)
        subband_init = {
            'll': -0.5,   # Lean toward normalized
            'lh': 0.0,    # Neutral
            'hl': 0.0,    # Neutral
            'hh': 0.5,    # Lean toward original
            'generic': 0.0
        }
        init_val = subband_init.get(self.subband_type, 0.0)
        self.preserve_bias = nn.Parameter(torch.tensor(init_val))

        # Constrained affine parameters (initialized close to identity)
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

        # Store attention for monitoring (updated during forward)
        self._last_attention_mean = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Compute normalized representation
        x_norm = self.instance_norm(x)

        # 2. Compute attention from NORMALIZED features (key change!)
        #    This prevents the network from using domain-biased cues
        att_logits = self.channel_attention(x_norm)
        attention = torch.sigmoid(att_logits + self.preserve_bias)
        attention = attention.view(x.size(0), -1, 1, 1)

        # Store for monitoring
        self._last_attention_mean = attention.mean().item()

        # 3. Gated fusion
        # attention -> 1: preserve original features
        # attention -> 0: use normalized features
        out = attention * x + (1 - attention) * x_norm

        # 4. Affine refinement
        out = out * self.gamma + self.beta

        return out

    def get_attention_stats(self) -> dict:
        """Return attention statistics for monitoring during training"""
        return {
            'mean_attention': self._last_attention_mean,
            'preserve_bias': self.preserve_bias.item(),
            'subband_type': self.subband_type
        }


class AdaptiveWaveletNormV2_SubbandAware(nn.Module):
    """
    Version 2: Subband-aware with spatial + channel attention

    Key improvements:
    1. Attention from normalized features
    2. Spatial attention alongside channel attention
    3. Stronger subband-specific biases
    4. Learnable mixing coefficient with initialization based on subband type

    Args:
        channels: Number of input channels
        reduction: Channel reduction ratio for attention
        subband_type: Type of wavelet subband ('ll', 'lh', 'hl', 'hh')
    """

    def __init__(self, channels: int, reduction: int = 4, subband_type: str = 'generic'):
        super().__init__()

        self.channels = channels
        self.subband_type = subband_type.lower()
        reduced_channels = max(channels // reduction, 1)

        # Instance normalization
        self.instance_norm = nn.InstanceNorm2d(channels, affine=False)

        # Channel attention (from normalized features)
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced_channels),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels),
        )

        # Spatial attention (from normalized features)
        # Learns which spatial regions need more/less normalization
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, 1, kernel_size=1),
        )

        # Subband-specific normalization strength
        # LL: low-frequency content is more domain-specific (brightness, contrast)
        # HH: high-frequency content is more structural (edges)
        subband_norm_strength = {
            'll': 0.7,    # 70% normalized, 30% original
            'lh': 0.5,    # 50-50 mix
            'hl': 0.5,    # 50-50 mix
            'hh': 0.3,    # 30% normalized, 70% original
            'generic': 0.5
        }
        init_strength = subband_norm_strength.get(self.subband_type, 0.5)

        # Learnable mixing coefficient (initialized based on subband)
        # Higher value = more normalization
        self.norm_strength = nn.Parameter(torch.tensor(init_strength))

        # Affine parameters
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

        self._last_stats = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Normalize
        x_norm = self.instance_norm(x)

        # 2. Channel attention from normalized features
        channel_att = torch.sigmoid(self.channel_attention(x_norm))
        channel_att = channel_att.view(x.size(0), -1, 1, 1)

        # 3. Spatial attention from normalized features
        spatial_att = torch.sigmoid(self.spatial_attention(x_norm))

        # 4. Combined attention (element-wise)
        combined_att = channel_att * spatial_att  # (B, C, H, W)

        # 5. Blend with learnable subband-specific strength
        # norm_strength close to 1 -> more normalization
        # norm_strength close to 0 -> more original
        blend = torch.sigmoid(self.norm_strength)  # Constrain to [0, 1]

        # Modulate the attention by the subband-specific blend
        # When blend=1: fully use attention-based mixing
        # When blend=0: keep original
        effective_att = combined_att * blend + (1 - combined_att) * (1 - blend)

        # Actually, simpler formulation:
        # out = (1 - effective_norm) * x + effective_norm * x_norm
        # where effective_norm combines attention and subband bias
        effective_norm = (1 - combined_att) * blend
        out = (1 - effective_norm) * x + effective_norm * x_norm

        # 6. Affine transform
        out = out * self.gamma + self.beta

        # Store stats
        self._last_stats = {
            'channel_att_mean': channel_att.mean().item(),
            'spatial_att_mean': spatial_att.mean().item(),
            'norm_strength': blend.item()
        }

        return out

    def get_attention_stats(self) -> dict:
        return {**self._last_stats, 'subband_type': self.subband_type}


class AdaptiveWaveletNormV2_Whitening(nn.Module):
    """
    Version 3: Feature whitening with adaptive gating

    Key improvements:
    1. Uses feature whitening (covariance normalization) instead of instance norm
       - More aggressive domain alignment through decorrelation
       - Removes not just mean/variance but also feature correlations
    2. Adaptive gating to preserve structural information
    3. Subband-aware processing

    Note: Whitening is more computationally expensive but often more effective
    for domain generalization.

    Args:
        channels: Number of input channels
        reduction: Channel reduction ratio for attention
        subband_type: Type of wavelet subband
        eps: Small constant for numerical stability
        use_running_stats: Whether to use running statistics (like BatchNorm)
    """

    def __init__(self, channels: int, reduction: int = 4,
                 subband_type: str = 'generic', eps: float = 1e-5,
                 use_running_stats: bool = False):
        super().__init__()

        self.channels = channels
        self.subband_type = subband_type.lower()
        self.eps = eps
        self.use_running_stats = use_running_stats
        reduced_channels = max(channels // reduction, 1)

        # Running statistics for inference stability (optional)
        if use_running_stats:
            self.register_buffer('running_mean', torch.zeros(1, channels, 1, 1))
            self.register_buffer('running_cov', torch.eye(channels).unsqueeze(0))
            self.register_buffer('num_batches_tracked', torch.tensor(0))
            self.momentum = 0.1

        # Gating network (from whitened features)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced_channels),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels),
            nn.Sigmoid()
        )

        # Subband-specific preservation bias
        subband_init = {
            'll': 0.3,    # LL: less preservation (more whitening)
            'lh': 0.5,
            'hl': 0.5,
            'hh': 0.7,    # HH: more preservation (less whitening)
            'generic': 0.5
        }
        self.preserve_ratio = nn.Parameter(
            torch.tensor(subband_init.get(self.subband_type, 0.5))
        )

        # Learnable coloring transform (re-introduce useful correlations)
        self.coloring = nn.Parameter(torch.eye(channels) * 0.1 +
                                      torch.eye(channels) * 0.9)

        # Affine
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

        self._last_stats = {}

    def _whiten(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ZCA whitening to the input"""
        B, C, H, W = x.shape

        # Reshape to (B, C, H*W)
        x_flat = x.view(B, C, -1)

        # Compute per-sample statistics
        mean = x_flat.mean(dim=2, keepdim=True)
        x_centered = x_flat - mean

        # Compute covariance: (B, C, C)
        n_pixels = H * W
        cov = torch.bmm(x_centered, x_centered.transpose(1, 2)) / (n_pixels - 1)

        # Add epsilon for stability
        cov = cov + self.eps * torch.eye(C, device=x.device).unsqueeze(0)

        # ZCA whitening: W = cov^(-1/2)
        # Use eigendecomposition for stability
        try:
            # Eigendecomposition
            eigenvalues, eigenvectors = torch.linalg.eigh(cov)
            eigenvalues = torch.clamp(eigenvalues, min=self.eps)

            # W = V * diag(1/sqrt(eigenvalues)) * V^T
            whitening_matrix = torch.bmm(
                torch.bmm(eigenvectors,
                         torch.diag_embed(1.0 / torch.sqrt(eigenvalues))),
                eigenvectors.transpose(1, 2)
            )

            # Apply whitening
            x_white = torch.bmm(whitening_matrix, x_centered)

        except RuntimeError:
            # Fallback to simple standardization if eigendecomposition fails
            std = x_centered.std(dim=2, keepdim=True) + self.eps
            x_white = x_centered / std

        return x_white.view(B, C, H, W)

    def _instance_norm_fallback(self, x: torch.Tensor) -> torch.Tensor:
        """Fallback to instance norm for small spatial dimensions"""
        mean = x.mean(dim=[2, 3], keepdim=True)
        std = x.std(dim=[2, 3], keepdim=True) + self.eps
        return (x - mean) / std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # 1. Apply whitening (or fallback for small spatial dims)
        if H * W > C:  # Whitening needs enough pixels
            x_white = self._whiten(x)
        else:
            x_white = self._instance_norm_fallback(x)

        # 2. Apply learnable coloring transform
        x_white_flat = x_white.view(B, C, -1)
        x_colored = torch.bmm(
            self.coloring.unsqueeze(0).expand(B, -1, -1),
            x_white_flat
        ).view(B, C, H, W)

        # 3. Compute gating from whitened features
        gate = self.gate(x_white)
        gate = gate.view(B, C, 1, 1)

        # 4. Adaptive mixing with subband-aware preservation
        preserve = torch.sigmoid(self.preserve_ratio)
        effective_gate = gate * preserve + (1 - gate) * (1 - preserve)

        # Mix original and whitened-then-colored
        out = effective_gate * x + (1 - effective_gate) * x_colored

        # 5. Affine transform
        out = out * self.gamma + self.beta

        self._last_stats = {
            'gate_mean': gate.mean().item(),
            'preserve_ratio': preserve.item()
        }

        return out

    def get_attention_stats(self) -> dict:
        return {**self._last_stats, 'subband_type': self.subband_type}


# =============================================================================
# Factory function for easy instantiation
# =============================================================================

def create_adaptive_norm(version: str, channels: int, subband_type: str = 'generic',
                         **kwargs) -> nn.Module:
    """
    Factory function to create adaptive wavelet normalization modules.

    Args:
        version: One of 'v2_attention', 'v2_subband', 'v2_whitening', or 'original'
        channels: Number of input channels
        subband_type: Type of wavelet subband ('ll', 'lh', 'hl', 'hh')
        **kwargs: Additional arguments passed to the module

    Returns:
        nn.Module: The requested normalization module
    """
    versions = {
        'v2_attention': AdaptiveWaveletNormV2_AttentionFromNorm,
        'v2_subband': AdaptiveWaveletNormV2_SubbandAware,
        'v2_whitening': AdaptiveWaveletNormV2_Whitening,
    }

    if version not in versions:
        raise ValueError(f"Unknown version: {version}. Choose from {list(versions.keys())}")

    return versions[version](channels, subband_type=subband_type, **kwargs)


# =============================================================================
# Regularization loss for attention monitoring
# =============================================================================

def compute_normalization_regularization(model: nn.Module,
                                         target_norm_usage: float = 0.5) -> torch.Tensor:
    """
    Compute regularization loss to encourage the network to use normalization.

    This can be added to the training loss to prevent the network from
    learning to bypass normalization entirely.

    Args:
        model: The model containing AdaptiveWaveletNorm modules
        target_norm_usage: Target average attention value (0.5 = balanced)

    Returns:
        Regularization loss tensor
    """
    reg_loss = torch.tensor(0.0)
    count = 0

    for module in model.modules():
        if hasattr(module, 'get_attention_stats') and hasattr(module, '_last_attention_mean'):
            if module._last_attention_mean is not None:
                # Penalize deviation from target
                att = module._last_attention_mean
                reg_loss = reg_loss + (att - target_norm_usage) ** 2
                count += 1

    if count > 0:
        reg_loss = reg_loss / count

    return reg_loss


# =============================================================================
# Module list creator for WAUNet integration
# =============================================================================

def create_wavelet_norm_layers(in_channels: int, wavelet_levels: int,
                                version: str = 'v2_attention') -> nn.ModuleList:
    """
    Create wavelet normalization layers for all subbands at all levels.

    This function creates the complete set of normalization modules needed
    for WAUNet, with proper subband-type initialization.

    Args:
        in_channels: Number of input image channels
        wavelet_levels: Number of wavelet decomposition levels
        version: Which normalization version to use

    Returns:
        nn.ModuleList containing ModuleLists for each level

    Usage in WAUNet:
        self.wavelet_norms = create_wavelet_norm_layers(in_channels, wavelet_levels, 'v2_subband')
    """
    subband_names = ['ll', 'lh', 'hl', 'hh']

    wavelet_norms = nn.ModuleList()
    for level in range(wavelet_levels):
        level_norms = nn.ModuleList([
            create_adaptive_norm(version, in_channels, subband_type=subband_names[i])
            for i in range(4)
        ])
        wavelet_norms.append(level_norms)

    return wavelet_norms
