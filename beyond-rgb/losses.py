"""
Loss functions for the "Beyond RGB" implementation.

Paper Section 3.5 (Class balancing): "we balance the loss using the 
inverse class frequencies"

Paper Equation 1 (Softmax loss): "we only minimize the average 
pixel-wise classification loss without any spatial regularization"

Paper Section 3.2 (Multi-scale): Each branch has its own loss which 
is backpropagated to earlier layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import config


def get_class_weights(device='cpu'):
    """
    Load or create class weights for loss balancing.
    
    Returns:
        torch.Tensor of shape (NUM_CLASSES,) on the specified device
    """
    if hasattr(config, 'CLASS_WEIGHTS_PATH'):
        import os
        if os.path.exists(config.CLASS_WEIGHTS_PATH):
            weights = np.load(config.CLASS_WEIGHTS_PATH)
            return torch.from_numpy(weights).float().to(device)
    
    # Fallback: uniform weights
    return torch.ones(config.NUM_CLASSES, dtype=torch.float32, device=device)


class WeightedCrossEntropyLoss(nn.Module):
    """
    Weighted cross-entropy loss for semantic segmentation.
    
    Paper Equation 1: averaged pixel-wise softmax loss.
    Paper Section 3.5: balanced using inverse class frequencies.
    """
    
    def __init__(self, class_weights=None, ignore_index=-1):
        super().__init__()
        self.ignore_index = ignore_index
        
        if class_weights is not None:
            if isinstance(class_weights, np.ndarray):
                class_weights = torch.from_numpy(class_weights).float()
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None
    
    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C, H, W) raw predictions
            targets: (B, H, W) ground truth class indices
            
        Returns:
            scalar loss
        """
        return F.cross_entropy(
            logits, targets,
            weight=self.class_weights,
            ignore_index=self.ignore_index,
        )


class MultiScaleLoss(nn.Module):
    """
    Multi-scale loss for SegNetMultiScale.
    
    Computes cross-entropy loss at each scale and sums them.
    The ground truth is downsampled to match each branch's resolution.
    
    Paper Section 3.2: "Each output has its own loss which is 
    backpropagated to earlier layers of the network."
    
    Total loss = loss(fused) + loss(scale2) + loss(scale4) + loss(scale8)
    """
    
    def __init__(self, class_weights=None, ignore_index=-1, 
                 branch_weight=1.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.branch_weight = branch_weight
        
        if class_weights is not None:
            if isinstance(class_weights, np.ndarray):
                class_weights = torch.from_numpy(class_weights).float()
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None
    
    def _ce_loss(self, logits, targets):
        """Cross-entropy loss helper."""
        return F.cross_entropy(
            logits, targets,
            weight=self.class_weights,
            ignore_index=self.ignore_index,
        )
    
    def forward(self, outputs, targets):
        """
        Args:
            outputs: dict from SegNetMultiScale forward pass
                     keys: 'fused', 'full', 'scale2', 'scale4', 'scale8'
            targets: (B, H, W) ground truth at full resolution
            
        Returns:
            total_loss: scalar
            loss_dict: dict of individual losses for logging
        """
        loss_dict = {}
        
        # Loss on fused (aggregated) prediction at full resolution
        # This is the main loss that all branches receive gradients from
        loss_fused = self._ce_loss(outputs['fused'], targets)
        loss_dict['loss_fused'] = loss_fused.item()
        total_loss = loss_fused
        
        # Loss on each downscaled branch
        for key in ['scale2', 'scale4', 'scale8']:
            if key in outputs:
                branch_pred = outputs[key]
                _, _, bh, bw = branch_pred.shape
                
                # Downsample ground truth to match branch resolution
                # Use nearest-neighbor to preserve class indices
                targets_down = F.interpolate(
                    targets.unsqueeze(1).float(),
                    size=(bh, bw),
                    mode='nearest',
                ).squeeze(1).long()
                
                branch_loss = self._ce_loss(branch_pred, targets_down)
                loss_dict[f'loss_{key}'] = branch_loss.item()
                total_loss = total_loss + self.branch_weight * branch_loss
        
        loss_dict['loss_total'] = total_loss.item()
        
        return total_loss, loss_dict
