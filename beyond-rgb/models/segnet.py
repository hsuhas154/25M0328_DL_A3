"""
SegNet: Encoder-Decoder architecture for semantic segmentation.

Paper Section 3.1: "We choose the SegNet model as the base network."

Architecture:
- Encoder: VGG-16-BN convolutional layers (5 blocks)
- Decoder: Symmetrical to encoder, using unpooling with max-pool indices
- Output: Dense pixel-wise classification at full input resolution (1:1)

Key implementation details from the paper:
- Encoder weights initialized from VGG-16-BN pretrained on ImageNet
- Decoder weights initialized with Kaiming (He) initialization
- Max-pooling indices from encoder are passed to decoder for unpooling
- No CRF post-processing
- Softmax + cross-entropy loss

Reference: Badrinarayanan et al., "SegNet: A Deep Convolutional
Encoder-Decoder Architecture for Image Segmentation", TPAMI 2017.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class SegNet(nn.Module):
    """
    SegNet with VGG-16-BN encoder and unpooling decoder.
    
    Args:
        in_channels: int, number of input channels (3 for IRRG)
        num_classes: int, number of output classes (6 for Vaihingen)
        pretrained_encoder: bool, whether to init encoder from VGG-16-BN
    """
    
    def __init__(self, in_channels=3, num_classes=6, pretrained_encoder=True):
        super().__init__()
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        
        # =====================================================================
        # ENCODER (from VGG-16-BN)
        # =====================================================================
        # Paper: "The encoder from SegNet is based on the convolutional 
        # layers from VGG-16. It has 5 convolution blocks."
        
        # Load VGG-16-BN and extract feature layers
        if pretrained_encoder:
            vgg = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)
        else:
            vgg = models.vgg16_bn(weights=None)
        
        # VGG-16-BN features structure:
        # Block 1: [Conv, BN, ReLU, Conv, BN, ReLU, MaxPool]  -> indices 0-6
        # Block 2: [Conv, BN, ReLU, Conv, BN, ReLU, MaxPool]  -> indices 7-13
        # Block 3: [Conv, BN, ReLU, Conv, BN, ReLU, Conv, BN, ReLU, MaxPool] -> 14-23
        # Block 4: [Conv, BN, ReLU, Conv, BN, ReLU, Conv, BN, ReLU, MaxPool] -> 24-33
        # Block 5: [Conv, BN, ReLU, Conv, BN, ReLU, Conv, BN, ReLU, MaxPool] -> 34-43
        
        features = list(vgg.features.children())
        
        # Handle non-standard input channels
        if in_channels != 3:
            # Replace first conv layer, keeping the initialization pattern
            old_conv = features[0]
            new_conv = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
            if pretrained_encoder and in_channels <= 3:
                # Copy weights for available channels
                new_conv.weight.data[:, :in_channels] = old_conv.weight.data[:, :in_channels]
                new_conv.bias.data = old_conv.bias.data
            elif pretrained_encoder:
                # Repeat RGB weights for extra channels
                repeats = (in_channels + 2) // 3
                new_conv.weight.data = old_conv.weight.data.repeat(1, repeats, 1, 1)[:, :in_channels]
                new_conv.bias.data = old_conv.bias.data
            features[0] = new_conv
        
        # Split into encoder blocks (without MaxPool - we handle pooling separately)
        # Block 1: Conv64, BN, ReLU, Conv64, BN, ReLU
        self.enc1 = nn.Sequential(*features[0:6])
        # Block 2: Conv128, BN, ReLU, Conv128, BN, ReLU
        self.enc2 = nn.Sequential(*features[7:13])
        # Block 3: Conv256, BN, ReLU, Conv256, BN, ReLU, Conv256, BN, ReLU
        self.enc3 = nn.Sequential(*features[14:23])
        # Block 4: Conv512, BN, ReLU, Conv512, BN, ReLU, Conv512, BN, ReLU
        self.enc4 = nn.Sequential(*features[24:33])
        # Block 5: Conv512, BN, ReLU, Conv512, BN, ReLU, Conv512, BN, ReLU
        self.enc5 = nn.Sequential(*features[34:43])
        
        # =====================================================================
        # DECODER (symmetrical to encoder)
        # =====================================================================
        # Paper: "The decoder performs both the upsampling and classification.
        # Its structure is symmetrical with respect to the encoder."
        # Decoder weights: Kaiming initialization (paper ref [44])
        
        # DeBlock 5: 512 → 512 (3 conv layers, mirrors enc5)
        self.dec5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        
        # DeBlock 4: 512 → 256 (3 conv layers, mirrors enc4)
        self.dec4 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # DeBlock 3: 256 → 128 (3 conv layers, mirrors enc3)
        self.dec3 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        
        # DeBlock 2: 128 → 64 (2 conv layers, mirrors enc2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        
        # DeBlock 1: 64 → num_classes (2 conv layers, mirrors enc1)
        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, kernel_size=3, padding=1),
        )
        
        # Initialize decoder weights with Kaiming (He) initialization
        # Paper ref [44]: "Delving Deep into Rectifiers"
        self._init_decoder_weights()
    
    def _init_decoder_weights(self):
        """Initialize decoder weights using Kaiming initialization."""
        for module in [self.dec5, self.dec4, self.dec3, self.dec2, self.dec1]:
            for m in module.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: (B, in_channels, H, W) input tensor
            
        Returns:
            logits: (B, num_classes, H, W) raw class scores
        """
        # ---- ENCODER ----
        # Block 1
        e1 = self.enc1(x)
        e1_pool, idx1 = F.max_pool2d(e1, kernel_size=2, stride=2, return_indices=True)
        
        # Block 2
        e2 = self.enc2(e1_pool)
        e2_pool, idx2 = F.max_pool2d(e2, kernel_size=2, stride=2, return_indices=True)
        
        # Block 3
        e3 = self.enc3(e2_pool)
        e3_pool, idx3 = F.max_pool2d(e3, kernel_size=2, stride=2, return_indices=True)
        
        # Block 4
        e4 = self.enc4(e3_pool)
        e4_pool, idx4 = F.max_pool2d(e4, kernel_size=2, stride=2, return_indices=True)
        
        # Block 5
        e5 = self.enc5(e4_pool)
        e5_pool, idx5 = F.max_pool2d(e5, kernel_size=2, stride=2, return_indices=True)
        
        # ---- DECODER ----
        # Paper: "The unpooling relocates the activation from the smaller 
        # feature maps into a zero-padded upsampled map. The activations 
        # are relocated at the indices computed at the pooling stages."
        
        # DeBlock 5
        d5 = F.max_unpool2d(e5_pool, idx5, kernel_size=2, stride=2, output_size=e5.size())
        d5 = self.dec5(d5)
        
        # DeBlock 4
        d4 = F.max_unpool2d(d5, idx4, kernel_size=2, stride=2, output_size=e4.size())
        d4 = self.dec4(d4)
        
        # DeBlock 3
        d3 = F.max_unpool2d(d4, idx3, kernel_size=2, stride=2, output_size=e3.size())
        d3 = self.dec3(d3)
        
        # DeBlock 2
        d2 = F.max_unpool2d(d3, idx2, kernel_size=2, stride=2, output_size=e2.size())
        d2 = self.dec2(d2)
        
        # DeBlock 1
        d1 = F.max_unpool2d(d2, idx1, kernel_size=2, stride=2, output_size=e1.size())
        d1 = self.dec1(d1)
        
        return d1
    
    def get_encoder_params(self):
        """Return encoder parameters (for differential LR)."""
        return list(self.enc1.parameters()) + list(self.enc2.parameters()) + \
               list(self.enc3.parameters()) + list(self.enc4.parameters()) + \
               list(self.enc5.parameters())
    
    def get_decoder_params(self):
        """Return decoder parameters (for differential LR)."""
        return list(self.dec5.parameters()) + list(self.dec4.parameters()) + \
               list(self.dec3.parameters()) + list(self.dec2.parameters()) + \
               list(self.dec1.parameters())


if __name__ == "__main__":
    # Quick test
    model = SegNet(in_channels=3, num_classes=6, pretrained_encoder=False)
    x = torch.randn(2, 3, 128, 128)
    out = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")
    assert out.shape == (2, 6, 128, 128), f"Expected (2, 6, 128, 128), got {out.shape}"
    
    # Count parameters
    total = sum(p.numel() for p in model.parameters())
    encoder = sum(p.numel() for p in model.get_encoder_params())
    decoder = sum(p.numel() for p in model.get_decoder_params())
    print(f"Parameters: {total:,} total ({encoder:,} encoder + {decoder:,} decoder)")
    print("SegNet test passed!")
