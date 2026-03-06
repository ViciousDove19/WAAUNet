import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, SGD, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from typing import Optional


# ==================== Loss Functions ====================

class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation tasks
    Works well for imbalanced datasets
    """
    
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, predictions, targets):
        # Flatten tensors
        predictions = predictions.view(-1)
        targets = targets.view(-1)
        
        intersection = (predictions * targets).sum()
        dice = (2. * intersection + self.smooth) / (predictions.sum() + targets.sum() + self.smooth)
        
        return 1 - dice


class DiceBCELoss(nn.Module):
    """
    Combined Dice Loss and Binary Cross Entropy Loss
    Popular for medical image segmentation
    """
    
    def __init__(self, dice_weight=0.5, bce_weight=0.5, smooth=1.0):
        super(DiceBCELoss, self).__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss(smooth=smooth)
        self.bce_loss = nn.BCEWithLogitsLoss()
    
    def forward(self, predictions, targets):
        # Apply sigmoid for Dice loss
        pred_sigmoid = torch.sigmoid(predictions)
        
        dice = self.dice_loss(pred_sigmoid, targets)
        bce = self.bce_loss(predictions, targets)
        
        return self.dice_weight * dice + self.bce_weight * bce


class IoULoss(nn.Module):
    """
    Intersection over Union (IoU) Loss
    Also known as Jaccard Loss
    """
    
    def __init__(self, smooth=1.0):
        super(IoULoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, predictions, targets):
        # Apply sigmoid
        predictions = torch.sigmoid(predictions)
        
        # Flatten tensors
        predictions = predictions.view(-1)
        targets = targets.view(-1)
        
        intersection = (predictions * targets).sum()
        total = (predictions + targets).sum()
        union = total - intersection
        
        iou = (intersection + self.smooth) / (union + self.smooth)
        
        return 1 - iou


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    Focuses on hard examples
    """
    
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, predictions, targets):
        bce_loss = F.binary_cross_entropy_with_logits(predictions, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        return focal_loss.mean()


class TverskyLoss(nn.Module):
    """
    Tversky Loss - generalization of Dice Loss
    Allows weighting of false positives and false negatives
    """
    
    def __init__(self, alpha=0.5, beta=0.5, smooth=1.0):
        super(TverskyLoss, self).__init__()
        self.alpha = alpha  # weight for false positives
        self.beta = beta    # weight for false negatives
        self.smooth = smooth
    
    def forward(self, predictions, targets):
        # Apply sigmoid
        predictions = torch.sigmoid(predictions)
        
        # Flatten tensors
        predictions = predictions.view(-1)
        targets = targets.view(-1)
        
        tp = (predictions * targets).sum()
        fp = (predictions * (1 - targets)).sum()
        fn = ((1 - predictions) * targets).sum()
        
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        
        return 1 - tversky
    
    
class AdversarialSegmentationLoss(nn.Module):
    """
    Combined loss for adversarial training.
    
    Total Loss = Segmentation Loss + λ * Population Classification Loss
    
    The gradient reversal layer handles making the population loss adversarial,
    so we simply add the losses here.
    """
    
    def __init__(self, seg_loss_weight: float = 1.0, 
                 adv_loss_weight: float = 0.1,
                 dice_weight: float = 0.5,
                 bce_weight: float = 0.5):
        super(AdversarialSegmentationLoss, self).__init__()
        
        self.seg_loss = DiceBCELoss(dice_weight, bce_weight) #changed from CombinedSegmentationLoss()
        self.adv_loss = nn.CrossEntropyLoss()
        
        self.seg_weight = seg_loss_weight
        self.adv_weight = adv_loss_weight
    
    def forward(self, seg_pred: torch.Tensor, seg_target: torch.Tensor,
                pop_logits: Optional[torch.Tensor], 
                pop_labels: Optional[torch.Tensor]) -> dict:
        """
        Compute combined loss.
        
        Args:
            seg_pred: Segmentation predictions (B, 1, H, W)
            seg_target: Segmentation targets (B, 1, H, W)
            pop_logits: Population prediction logits (B, num_populations)
            pop_labels: Population labels (B,)
            
        Returns:
            Dictionary with 'total', 'segmentation', 'adversarial' losses
        """
        seg_loss = self.seg_loss(seg_pred, seg_target)
        
        if pop_logits is not None and pop_labels is not None:
            adv_loss = self.adv_loss(pop_logits, pop_labels)
            total_loss = self.seg_weight * seg_loss + self.adv_weight * adv_loss
        else:
            adv_loss = torch.tensor(0.0, device=seg_pred.device)
            total_loss = self.seg_weight * seg_loss
        
        return {
            'total': total_loss,
            'segmentation': seg_loss,
            'adversarial': adv_loss
        }


