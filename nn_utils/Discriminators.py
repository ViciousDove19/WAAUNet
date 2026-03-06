import torch.nn as nn
import torch.nn.functional as F
import torch
from typing import List

class PopulationDiscriminator(nn.Module):
    """
    Discriminator network that tries to predict population from features.
    
    Used with gradient reversal to encourage the main network to learn
    population-invariant representations.
    
    Architecture: Global pooling -> FC layers -> Population logits
    """
    
    def __init__(self, in_channels: int, num_populations: int = 3, 
                 hidden_dim: int = 128):
        """
        Args:
            in_channels: Number of input feature channels
            num_populations: Number of population classes (3: Indian, Egyptian, Polish)
            hidden_dim: Hidden layer dimension
        """
        super(PopulationDiscriminator, self).__init__()
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        self.classifier = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_populations)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature tensor of shape (B, C, H, W)
            
        Returns:
            Population logits of shape (B, num_populations)
        """
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class MultiScalePopulationDiscriminator(nn.Module):
    """
    Multi-scale discriminator that operates on features at multiple resolutions.
    This provides stronger adversarial signal by enforcing population invariance
    at multiple scales.
    """
    
    def __init__(self, channel_list: List[int], num_populations: int = 3):
        """
        Args:
            channel_list: List of channel dimensions at each scale
            num_populations: Number of population classes
        """
        super(MultiScalePopulationDiscriminator, self).__init__()
        
        self.discriminators = nn.ModuleList([
            PopulationDiscriminator(ch, num_populations)
            for ch in channel_list
        ])
        
        # Fusion layer for combining multi-scale predictions
        self.fusion = nn.Linear(len(channel_list) * num_populations, num_populations)
    
    def forward(self, feature_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            feature_list: List of feature tensors at different scales
            
        Returns:
            Population logits of shape (B, num_populations)
        """
        predictions = []
        for feat, disc in zip(feature_list, self.discriminators):
            pred = disc(feat)
            predictions.append(pred)
        
        # Concatenate and fuse
        combined = torch.cat(predictions, dim=1)
        return self.fusion(combined)


class EnhancedPopulationDiscriminator(nn.Module):
    """
    Multi-head discriminator with spectral normalization for stability
    """
    def __init__(self, in_channels, num_populations: int = 3, hidden_dim=256):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # Use spectral normalization to prevent discriminator from becoming too strong
        self.fc = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(in_channels, hidden_dim)),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),  # High dropout to weaken discriminator
            nn.utils.spectral_norm(nn.Linear(hidden_dim, hidden_dim)),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_populations)
        )
    
    def forward(self, x):
        x = self.pool(x).flatten(1)
        return self.fc(x)