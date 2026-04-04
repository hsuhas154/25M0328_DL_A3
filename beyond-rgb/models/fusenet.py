"""
FuseNet: Early fusion of multi-modal remote sensing data.

Paper Section 3.3: "The FuseNet approach uses the SegNet architecture
in a multi-modal context. It jointly encodes both the RGB and depth 
information using two encoders whose contributions are summed after 
each convolutional block. Then, a single decoder upsamples the encoded 
joint-representation back into the label probability space."

Architecture (Fig 4a, Fig 5a):
- Main encoder (IRRG): VGG-16-BN processing optical data
- Auxiliary encoder (Composite): VGG-16-BN processing DSM+nDSM+NDVI
- Fusion: element-wise sum of auxiliary into main after each encoder block
  (BEFORE pooling)
- Pooling: on the fused features, indices from fused features
- Decoder: single SegNet decoder using fused pooling indices

Key detail from paper: "the depth branch works only with depth-related 
information whereas the optical branch actually deals with a mix of 
depth and optical data."
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FuseNet(nn.Module):
    """
    FuseNet: dual-encoder early fusion for multi-modal segmentation.
    
    Args:
        main_in_channels: int, channels for main input (3 for IRRG)
        aux_in_channels: int, channels for auxiliary input (3 for composite)
        num_classes: int, number of output classes
        pretrained_encoder: bool, init both encoders from VGG-16-BN
    """
    
    def __init__(self, main_in_channels=3, aux_in_channels=3, num_classes=6,
                 pretrained_encoder=True):
        super().__init__()
        
        self.num_classes = num_classes
        
        # =====================================================================
        # MAIN ENCODER (IRRG optical data)
        # =====================================================================
        if pretrained_encoder:
            vgg_main = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)
        else:
            vgg_main = models.vgg16_bn(weights=None)
        
        main_features = list(vgg_main.features.children())
        
        # Handle non-3-channel input for main
        if main_in_channels != 3:
            main_features[0] = self._adapt_first_conv(main_features[0], main_in_channels,
                                                       pretrained_encoder)
        
        self.main_enc1 = nn.Sequential(*main_features[0:6])    # → 64ch
        self.main_enc2 = nn.Sequential(*main_features[7:13])   # → 128ch
        self.main_enc3 = nn.Sequential(*main_features[14:23])  # → 256ch
        self.main_enc4 = nn.Sequential(*main_features[24:33])  # → 512ch
        self.main_enc5 = nn.Sequential(*main_features[34:43])  # → 512ch
        
        # =====================================================================
        # AUXILIARY ENCODER (composite: DSM + nDSM + NDVI)
        # =====================================================================
        # Paper: Both encoders have the same VGG-16-BN architecture
        # We init auxiliary from VGG-16-BN as well since composite has 3 channels
        if pretrained_encoder:
            vgg_aux = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)
        else:
            vgg_aux = models.vgg16_bn(weights=None)
        
        aux_features = list(vgg_aux.features.children())
        
        if aux_in_channels != 3:
            aux_features[0] = self._adapt_first_conv(aux_features[0], aux_in_channels,
                                                      pretrained_encoder)
        
        self.aux_enc1 = nn.Sequential(*aux_features[0:6])    # → 64ch
        self.aux_enc2 = nn.Sequential(*aux_features[7:13])   # → 128ch
        self.aux_enc3 = nn.Sequential(*aux_features[14:23])  # → 256ch
        self.aux_enc4 = nn.Sequential(*aux_features[24:33])  # → 512ch
        self.aux_enc5 = nn.Sequential(*aux_features[34:43])  # → 512ch
        
        # =====================================================================
        # DECODER (single decoder, same as SegNet)
        # =====================================================================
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
        
        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        
        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, kernel_size=3, padding=1),
        )
        
        # Initialize decoder with Kaiming
        self._init_decoder_weights()
    
    @staticmethod
    def _adapt_first_conv(old_conv, new_channels, pretrained):
        """Adapt the first conv layer to a different number of input channels."""
        new_conv = nn.Conv2d(new_channels, 64, kernel_size=3, padding=1)
        if pretrained:
            if new_channels <= 3:
                new_conv.weight.data[:, :new_channels] = old_conv.weight.data[:, :new_channels]
            else:
                repeats = (new_channels + 2) // 3
                new_conv.weight.data = old_conv.weight.data.repeat(1, repeats, 1, 1)[:, :new_channels]
            new_conv.bias.data = old_conv.bias.data
        return new_conv
    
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
    
    def forward(self, x_main, x_aux):
        """
        Forward pass with early fusion.
        
        Paper Fig 5a: After each encoder block, auxiliary activations are
        element-wise added to main activations BEFORE pooling.
        
        Args:
            x_main: (B, main_in_channels, H, W) - IRRG input
            x_aux:  (B, aux_in_channels, H, W) - Composite input
            
        Returns:
            logits: (B, num_classes, H, W) raw class scores
        """
        # ---- ENCODER BLOCK 1 ----
        main1 = self.main_enc1(x_main)    # (B, 64, H, W)
        aux1 = self.aux_enc1(x_aux)       # (B, 64, H, W)
        fused1 = main1 + aux1             # Element-wise sum (Fig 5a)
        fused1_pool, idx1 = F.max_pool2d(fused1, kernel_size=2, stride=2,
                                          return_indices=True)
        
        # ---- ENCODER BLOCK 2 ----
        main2 = self.main_enc2(fused1_pool)   # Main takes fused input
        aux2 = self.aux_enc2(F.max_pool2d(aux1, kernel_size=2, stride=2))  # Aux takes own pooled
        fused2 = main2 + aux2
        fused2_pool, idx2 = F.max_pool2d(fused2, kernel_size=2, stride=2,
                                          return_indices=True)
        
        # ---- ENCODER BLOCK 3 ----
        main3 = self.main_enc3(fused2_pool)
        aux3 = self.aux_enc3(F.max_pool2d(aux2, kernel_size=2, stride=2))
        fused3 = main3 + aux3
        fused3_pool, idx3 = F.max_pool2d(fused3, kernel_size=2, stride=2,
                                          return_indices=True)
        
        # ---- ENCODER BLOCK 4 ----
        main4 = self.main_enc4(fused3_pool)
        aux4 = self.aux_enc4(F.max_pool2d(aux3, kernel_size=2, stride=2))
        fused4 = main4 + aux4
        fused4_pool, idx4 = F.max_pool2d(fused4, kernel_size=2, stride=2,
                                          return_indices=True)
        
        # ---- ENCODER BLOCK 5 ----
        main5 = self.main_enc5(fused4_pool)
        aux5 = self.aux_enc5(F.max_pool2d(aux4, kernel_size=2, stride=2))
        fused5 = main5 + aux5
        fused5_pool, idx5 = F.max_pool2d(fused5, kernel_size=2, stride=2,
                                          return_indices=True)
        
        # ---- DECODER ----
        # Uses pooling indices from the FUSED features
        d5 = F.max_unpool2d(fused5_pool, idx5, kernel_size=2, stride=2,
                            output_size=fused5.size())
        d5 = self.dec5(d5)
        
        d4 = F.max_unpool2d(d5, idx4, kernel_size=2, stride=2,
                            output_size=fused4.size())
        d4 = self.dec4(d4)
        
        d3 = F.max_unpool2d(d4, idx3, kernel_size=2, stride=2,
                            output_size=fused3.size())
        d3 = self.dec3(d3)
        
        d2 = F.max_unpool2d(d3, idx2, kernel_size=2, stride=2,
                            output_size=fused2.size())
        d2 = self.dec2(d2)
        
        d1 = F.max_unpool2d(d2, idx1, kernel_size=2, stride=2,
                            output_size=fused1.size())
        d1 = self.dec1(d1)
        
        return d1
    
    def get_main_encoder_params(self):
        """Return main encoder parameters."""
        return list(self.main_enc1.parameters()) + list(self.main_enc2.parameters()) + \
               list(self.main_enc3.parameters()) + list(self.main_enc4.parameters()) + \
               list(self.main_enc5.parameters())
    
    def get_aux_encoder_params(self):
        """Return auxiliary encoder parameters."""
        return list(self.aux_enc1.parameters()) + list(self.aux_enc2.parameters()) + \
               list(self.aux_enc3.parameters()) + list(self.aux_enc4.parameters()) + \
               list(self.aux_enc5.parameters())
    
    def get_encoder_params(self):
        """Return all encoder parameters (for differential LR)."""
        return self.get_main_encoder_params() + self.get_aux_encoder_params()
    
    def get_decoder_params(self):
        """Return decoder parameters."""
        return list(self.dec5.parameters()) + list(self.dec4.parameters()) + \
               list(self.dec3.parameters()) + list(self.dec2.parameters()) + \
               list(self.dec1.parameters())


if __name__ == "__main__":
    # Quick test
    model = FuseNet(main_in_channels=3, aux_in_channels=3, num_classes=6,
                    pretrained_encoder=False)
    x_main = torch.randn(2, 3, 128, 128)
    x_aux = torch.randn(2, 3, 128, 128)
    out = model(x_main, x_aux)
    
    print(f"Main input:  {x_main.shape}")
    print(f"Aux input:   {x_aux.shape}")
    print(f"Output:      {out.shape}")
    assert out.shape == (2, 6, 128, 128), f"Expected (2, 6, 128, 128), got {out.shape}"
    
    # Count parameters
    total = sum(p.numel() for p in model.parameters())
    main_enc = sum(p.numel() for p in model.get_main_encoder_params())
    aux_enc = sum(p.numel() for p in model.get_aux_encoder_params())
    decoder = sum(p.numel() for p in model.get_decoder_params())
    print(f"Parameters: {total:,} total")
    print(f"  Main encoder: {main_enc:,}")
    print(f"  Aux encoder:  {aux_enc:,}")
    print(f"  Decoder:      {decoder:,}")
    print("FuseNet test passed!")
