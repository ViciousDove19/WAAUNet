import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """Double convolution block: (Conv2d -> BatchNorm -> ReLU) * 2"""
    
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)
    
class EncoderBlock(nn.Module):
    """Encoder block: DoubleConv -> MaxPool"""
    
    def __init__(self, in_channels, out_channels):
        super(EncoderBlock, self).__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    
    def forward(self, x):
        skip = self.conv(x)
        x = self.pool(skip)
        return x, skip

    
class DecoderBlockWithoutAttention(nn.Module):
    """Decoder block: Upsample -> Concatenate -> DoubleConv"""
    
    def __init__(self, in_channels, out_channels):
        super(DecoderBlockWithoutAttention, self).__init__()
        self.upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x, skip):
        x = self.upconv(x)
        
        # Handle size mismatch between x and skip connection
        diff_h = skip.size()[2] - x.size()[2]
        diff_w = skip.size()[3] - x.size()[3]
        x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                      diff_h // 2, diff_h - diff_h // 2])
        
        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x

class AttentionBlock(nn.Module):
    """
    Attention Gate block for focusing on relevant features.
    Enhanced with spatial and channel attention.
    """
    
    def __init__(self, F_g: int, F_l: int, F_int: int):
        """
        Args:
            F_g: Number of feature maps in gating signal (decoder)
            F_l: Number of feature maps in skip connection (encoder)
            F_int: Number of intermediate feature maps
        """
        super(AttentionBlock, self).__init__()
        
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            g: Gating signal from decoder (coarser scale)
            x: Skip connection from encoder (finer scale)
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        
        return x * psi
    
class DecoderBlock(nn.Module):
    """Decoder block with Attention: Upsample -> Attention -> Concatenate -> DoubleConv"""

    def __init__(self, in_channels: int, out_channels: int, skip_channels: int = None):
        super(DecoderBlock, self).__init__()

        # If skip_channels not provided, assume it equals out_channels
        if skip_channels is None:
            skip_channels = out_channels

        self.upconv = nn.ConvTranspose2d(in_channels, out_channels,
                                          kernel_size=2, stride=2)
        self.attention = AttentionBlock(F_g=out_channels, F_l=skip_channels,
                                         F_int=out_channels // 2)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upconv(x)
        
        # Handle size mismatch
        diff_h = skip.size()[2] - x.size()[2]
        diff_w = skip.size()[3] - x.size()[3]
        x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                      diff_h // 2, diff_h - diff_h // 2])
        
        # Apply attention gate
        skip = self.attention(g=x, x=skip)
        
        # Concatenate and convolve
        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x