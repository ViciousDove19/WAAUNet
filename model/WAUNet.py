import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

import sys
sys.path.append('..')

from nn_utils.Wavelet import MultiLevelDWT, AdaptiveWaveletNormalization, WaveletSubbandNormalization, AdaptiveWaveletNormalizationImproved
from nn_utils.GradientReversal import GradientReversalLayer, GradientReversalFunction
from nn_utils.Discriminators import PopulationDiscriminator, MultiScalePopulationDiscriminator
from nn_utils.UNetBlocks import DoubleConv, EncoderBlock, DecoderBlock, AttentionBlock

# Add to imports
from nn_utils.WaveletNormalizationV2 import (
    AdaptiveWaveletNormV2_AttentionFromNorm,
    AdaptiveWaveletNormV2_SubbandAware,
    AdaptiveWaveletNormV2_Whitening,
    create_wavelet_norm_layers  # Helper function
)


# =============================================================================
# MAIN ARCHITECTURE: WAVELET ADVERSARIAL ATTENTION U-NET
# =============================================================================

class WaveletAdversarialAttentionUNet(nn.Module):
    
    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 features: List[int] = [32, 64, 128, 256],
                 num_populations: int = 3, wavelet_levels: int = 2,
                 adversarial_lambda: float = 1.0):
        super(WaveletAdversarialAttentionUNet, self).__init__()
        
        self.wavelet_levels = wavelet_levels
        self.features = features
        self.num_populations = num_populations
        
        #wavelet subband calculation 
        self.multi_dwt = MultiLevelDWT(levels=wavelet_levels, wavelet='db2')
        
    

        self.wavelet_norms = create_wavelet_norm_layers(
                                in_channels, wavelet_levels, 
                                version= 'v2_attention' 
                            )
        
        # Encoder Path (processes normalized wavelet features)
        self.initial_conv = DoubleConv(4 * in_channels, features[0])
        
        self.encoders = nn.ModuleList()
        for i in range(len(features) - 1):
            self.encoders.append(
                nn.Sequential(
                    nn.MaxPool2d(2),
                    DoubleConv(features[i], features[i + 1])
                )
            )

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        self.decoders = nn.ModuleList()
        reversed_features = list(reversed(features))

        skip_features = [features[0]] + features[1:]  
        skip_features = skip_features[:-1]  
        reversed_skip_features = list(reversed(skip_features))

        for i in range(len(features)):
            in_ch = features[-1] * 2 if i == 0 else reversed_features[i - 1]
            out_ch = reversed_features[i]
            # Skip connections from encoder (reversed order)
            skip_ch = reversed_skip_features[i] if i < len(reversed_skip_features) else out_ch
            self.decoders.append(DecoderBlock(in_ch, out_ch, skip_channels=skip_ch))
     
        # Final Upsampling 
        self.final_upsample = nn.ModuleList()
        for _ in range(wavelet_levels):
            self.final_upsample.append(
                nn.Sequential(
                    nn.ConvTranspose2d(features[0], features[0], 
                                       kernel_size=2, stride=2),
                    nn.BatchNorm2d(features[0]),
                    nn.ReLU(inplace=True)
                )
            )
        
        # Output Layer
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
        
        # Adversarial Components
        self.gradient_reversal = GradientReversalLayer(adversarial_lambda)
        
        # Multi-scale population discriminator
        # Takes features from bottleneck and encoder outputs

        discriminator_channels = [features[-1] * 2] + features[:-1]  # bottleneck + encoder features (removed bottleneck features [features[-1]* 2])
        self.population_discriminator = MultiScalePopulationDiscriminator(
            discriminator_channels, num_populations
        )
        
        # Single-scale discriminator on bottleneck (simpler alternative)
        self.single_discriminator = PopulationDiscriminator(
            features[-1] * 2, num_populations
        )
    
    def set_adversarial_lambda(self, lambda_: float):
        """Update adversarial strength during training"""
        self.gradient_reversal.set_lambda(lambda_)
    
    def forward(self, x: torch.Tensor,
                radiomics=None,
                return_population_pred: bool = True,
                use_multi_scale_disc: bool = False) -> dict:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (B, C, H, W)
            radiomics: Radiomic features (ignored for WAUNet, for interface consistency)
            return_population_pred: Whether to compute population predictions
            use_multi_scale_disc: Use multi-scale vs single discriminator
            
        Returns:
            Dictionary with keys:
                - 'segmentation': Segmentation output (B, out_channels, H, W)
                - 'population_logits': Population prediction logits (B, num_populations)
                - 'features': Intermediate features for analysis/visualization
        """
        original_size = x.shape[2:]
        
        # 1. Wavelet Decomposition
        wavelet_coeffs = self.multi_dwt(x)
        
        # 2. Wavelet Subband Normalization
        normalized_coeffs = {}
        for level in range(1, self.wavelet_levels + 1):
            level_idx = level - 1
            ll = wavelet_coeffs[f'level{level}_ll']
            lh = wavelet_coeffs[f'level{level}_lh']
            hl = wavelet_coeffs[f'level{level}_hl']
            hh = wavelet_coeffs[f'level{level}_hh']
            
            # Apply adaptive normalization to each subband
            normalized_coeffs[f'level{level}_ll'] = self.wavelet_norms[level_idx][0](ll)
            normalized_coeffs[f'level{level}_lh'] = self.wavelet_norms[level_idx][1](lh)
            normalized_coeffs[f'level{level}_hl'] = self.wavelet_norms[level_idx][2](hl)
            normalized_coeffs[f'level{level}_hh'] = self.wavelet_norms[level_idx][3](hh)
        
        # 3. Combine Normalized Wavelets for Encoder Input
        level1_combined = torch.cat([
            normalized_coeffs['level1_ll'],
            normalized_coeffs['level1_lh'],
            normalized_coeffs['level1_hl'],
            normalized_coeffs['level1_hh']
        ], dim=1)
        
        # 4. Encoder Path
        skip_connections = []
        
        # Initial convolution on combined wavelets
        x = self.initial_conv(level1_combined)
        skip_connections.append(x)
        
        # Encoder blocks
        for encoder in self.encoders:
            x = encoder(x)
            skip_connections.append(x)
        
        # Remove last skip (bottleneck doesn't need it)
        skip_connections = skip_connections[:-1]
        
        # 5. Bottleneck
        bottleneck_features = self.bottleneck(x)
        
        # 6. Population Discrimination (Adversarial)
        population_logits = None
        if return_population_pred:
            # Apply gradient reversal
            reversed_features = self.gradient_reversal(bottleneck_features)
            
            if use_multi_scale_disc:
                # Multi-scale discrimination
                all_features = [reversed_features] + skip_connections
                # Need to apply GRL to skip connections too
                all_features = [self.gradient_reversal(f) if i > 0 else f 
                               for i, f in enumerate(all_features)]
                population_logits = self.population_discriminator(all_features)
            else:
                # Single discriminator on bottleneck
                population_logits = self.single_discriminator(reversed_features)
        
        # 7. Decoder Path
        x = bottleneck_features
        skip_connections = skip_connections[::-1]  # Reverse for decoder
        
        for idx, decoder in enumerate(self.decoders):
            skip = skip_connections[idx] if idx < len(skip_connections) else None
            if skip is not None:
                x = decoder(x, skip)
            else:
                # For the last decoder without skip connection
                x = decoder.upconv(x)
                x = decoder.conv(torch.cat([x, x], dim=1))  # Self-concat fallback
        
        # 8. Final Upsampling (compensate for wavelet downsampling)
        for upsample in self.final_upsample:
            x = upsample(x)
        
        # 9. Output
        segmentation = self.final_conv(x)
        
        # Ensure output matches input size
        if segmentation.shape[2:] != original_size:
            segmentation = F.interpolate(segmentation, size=original_size, 
                                         mode='bilinear', align_corners=False)
        
        return {
            'segmentation': segmentation,
            'population_logits': population_logits,
            'features': {
                'bottleneck': bottleneck_features,
                'wavelet_coeffs': wavelet_coeffs,
                'normalized_coeffs': normalized_coeffs
            }
        }

