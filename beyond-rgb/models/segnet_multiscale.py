"""
SegNet with Multi-Scale Deep Supervision.

Paper Section 3.2: "Our first contribution is the study of an alternative
approach which consists in branching our deep network to generate output
predictions at several resolutions."

Architecture:
- Same encoder/decoder as SegNet
- Additional prediction branches after decoder blocks 2, 3, 4:
  - Branch after DeBlock 4: prediction at 1/2 resolution
  - Branch after DeBlock 3: prediction at 1/4 resolution  
  - Branch after DeBlock 2: prediction at 1/8 resolution
- Each branch: Conv(channels → num_classes)
- Aggregation: bilinear upsample all branches to full res, then sum (Eq. 2)
- Loss: each branch has its own CE loss + loss on aggregated prediction

Paper Equation 2:
  P_full = P_0 + f2(P_down2) + f4(P_down4) + f8(P_down8)

Paper: "During backpropagation, each branch will receive two contributions:
the contribution coming from the loss of the average prediction, and the
contribution coming from its own downscaled loss."
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.segnet import SegNet


class SegNetMultiScale(SegNet):
    """
    SegNet with multi-scale deep supervision.
    
    Inherits the full SegNet encoder/decoder and adds 3 prediction branches
    at intermediate decoder stages.
    
    Args:
        in_channels: int, number of input channels
        num_classes: int, number of output classes
        pretrained_encoder: bool
        num_branches: int, number of auxiliary branches (1, 2, or 3)
    """
    
    def __init__(self, in_channels=3, num_classes=6, pretrained_encoder=True,
                 num_branches=3):
        super().__init__(in_channels, num_classes, pretrained_encoder)
        
        self.num_branches = num_branches
        
        # Auxiliary prediction branches
        # Paper: "After the p-th convolutional block of the decoder, we add 
        # a convolution layer that projects the feature maps into the label space"
        
        # Branch 1: after dec4 output (512ch → downscale 2)
        if num_branches >= 1:
            self.branch1 = nn.Conv2d(256, num_classes, kernel_size=1)
        
        # Branch 2: after dec3 output (256ch → downscale 4)
        if num_branches >= 2:
            self.branch2 = nn.Conv2d(128, num_classes, kernel_size=1)
        
        # Branch 3: after dec2 output (128ch → downscale 8)
        if num_branches >= 3:
            self.branch3 = nn.Conv2d(64, num_classes, kernel_size=1)
        
        # Initialize branch weights
        for m in [getattr(self, f'branch{i}', None) for i in range(1, 4)]:
            if m is not None:
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass with multi-scale predictions.
        
        Args:
            x: (B, in_channels, H, W) input tensor
            
        Returns:
            dict with keys:
                'full': (B, num_classes, H, W) - full resolution prediction
                'fused': (B, num_classes, H, W) - aggregated multi-scale prediction
                'scale2': (B, num_classes, H/2, W/2) - 1/2 res (if num_branches >= 1)
                'scale4': (B, num_classes, H/4, W/4) - 1/4 res (if num_branches >= 2)
                'scale8': (B, num_classes, H/8, W/8) - 1/8 res (if num_branches >= 3)
        """
        input_size = x.size()  # (B, C, H, W)
        
        # ---- ENCODER ----
        e1 = self.enc1(x)
        e1_pool, idx1 = F.max_pool2d(e1, kernel_size=2, stride=2, return_indices=True)
        
        e2 = self.enc2(e1_pool)
        e2_pool, idx2 = F.max_pool2d(e2, kernel_size=2, stride=2, return_indices=True)
        
        e3 = self.enc3(e2_pool)
        e3_pool, idx3 = F.max_pool2d(e3, kernel_size=2, stride=2, return_indices=True)
        
        e4 = self.enc4(e3_pool)
        e4_pool, idx4 = F.max_pool2d(e4, kernel_size=2, stride=2, return_indices=True)
        
        e5 = self.enc5(e4_pool)
        e5_pool, idx5 = F.max_pool2d(e5, kernel_size=2, stride=2, return_indices=True)
        
        # ---- DECODER with branch taps ----
        # DeBlock 5
        d5 = F.max_unpool2d(e5_pool, idx5, kernel_size=2, stride=2, output_size=e5.size())
        d5 = self.dec5(d5)
        
        # DeBlock 4 → Branch 1 tap (1/2 resolution, after dec4)
        d4 = F.max_unpool2d(d5, idx4, kernel_size=2, stride=2, output_size=e4.size())
        d4 = self.dec4(d4)
        
        # DeBlock 3 → Branch 2 tap (1/4 resolution, after dec3)
        d3 = F.max_unpool2d(d4, idx3, kernel_size=2, stride=2, output_size=e3.size())
        d3 = self.dec3(d3)
        
        # DeBlock 2 → Branch 3 tap (1/8 resolution, after dec2)
        d2 = F.max_unpool2d(d3, idx2, kernel_size=2, stride=2, output_size=e2.size())
        d2 = self.dec2(d2)
        
        # DeBlock 1 → Full resolution prediction
        d1 = F.max_unpool2d(d2, idx1, kernel_size=2, stride=2, output_size=e1.size())
        d1 = self.dec1(d1)
        
        # ---- Collect predictions ----
        outputs = {'full': d1}
        
        # Multi-scale aggregation (Equation 2 from paper)
        # P_full = P_0 + f2(P_down2) + f4(P_down4) + f8(P_down8)
        fused = d1.clone()
        
        H, W = input_size[2], input_size[3]
        
        if self.num_branches >= 1:
            # Branch 1: after dec4 → d4 is at 1/2 resolution (256 channels)
            p_scale2 = self.branch1(d4)  # (B, num_classes, H/2, W/2)
            outputs['scale2'] = p_scale2
            fused = fused + F.interpolate(p_scale2, size=(H, W), mode='bilinear',
                                          align_corners=False)
        
        if self.num_branches >= 2:
            # Branch 2: after dec3 → d3 is at 1/4 resolution (128 channels)
            p_scale4 = self.branch2(d3)  # (B, num_classes, H/4, W/4)
            outputs['scale4'] = p_scale4
            fused = fused + F.interpolate(p_scale4, size=(H, W), mode='bilinear',
                                          align_corners=False)
        
        if self.num_branches >= 3:
            # Branch 3: after dec2 → d2 is at 1/8 resolution (64 channels)
            p_scale8 = self.branch3(d2)  # (B, num_classes, H/8, W/8)
            outputs['scale8'] = p_scale8
            fused = fused + F.interpolate(p_scale8, size=(H, W), mode='bilinear',
                                          align_corners=False)
        
        outputs['fused'] = fused
        
        return outputs
    
    def get_branch_params(self):
        """Return branch parameters (for optimizer grouping)."""
        params = []
        for i in range(1, self.num_branches + 1):
            branch = getattr(self, f'branch{i}', None)
            if branch is not None:
                params.extend(list(branch.parameters()))
        return params


if __name__ == "__main__":
    # Quick test
    model = SegNetMultiScale(in_channels=3, num_classes=6,
                             pretrained_encoder=False, num_branches=3)
    x = torch.randn(2, 3, 128, 128)
    outputs = model(x)
    
    print(f"Input: {x.shape}")
    for key, val in outputs.items():
        print(f"  {key}: {val.shape}")
    
    assert outputs['full'].shape == (2, 6, 128, 128)
    assert outputs['fused'].shape == (2, 6, 128, 128)
    assert outputs['scale2'].shape == (2, 6, 64, 64)
    assert outputs['scale4'].shape == (2, 6, 32, 32)
    assert outputs['scale8'].shape == (2, 6, 16, 16)
    
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total:,}")
    print("SegNetMultiScale test passed!")
