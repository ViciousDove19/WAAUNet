import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import numpy as np


class GradientReversalFunction(Function):
    """
    Gradient Reversal Layer for domain adversarial training.
    Forward pass: identity function
    Backward pass: negates gradients and scales by lambda
    """
    
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


class GradientReversalLayer(nn.Module):
    """
    Wrapper module for Gradient Reversal.
    
    Args:
        lambda_: Scaling factor for reversed gradients (can be scheduled)
    """
    
    def __init__(self, lambda_: float = 1.0):
        super(GradientReversalLayer, self).__init__()
        self.lambda_ = lambda_
    
    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)
    
    def set_lambda(self, lambda_: float):
        """Update lambda during training (for scheduling)"""
        self.lambda_ = lambda_

    

def get_adversarial_lambda_schedule(epoch: int, max_epochs: int, 
                                    schedule_type: str = 'linear') -> float:
    """
    Compute adversarial lambda based on training progress.
    
    Gradually increasing lambda helps stabilize training.
    
    Args:
        epoch: Current epoch
        max_epochs: Total epochs
        schedule_type: 'linear', 'exp', or 'step'
    """
    progress = epoch / max_epochs
    
    if schedule_type == 'linear':
        return progress
    elif schedule_type == 'exp':
        return 2.0 / (1.0 + np.exp(-10 * progress)) - 1.0
    elif schedule_type == 'step':
        if progress < 0.3:
            return 0.0
        elif progress < 0.6:
            return 0.5
        else:
            return 1.0
    else:
        return 1.0