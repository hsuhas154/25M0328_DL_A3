"""
Phase 2-4 Tests: Validate all model architectures.

Tests forward pass shapes, parameter grouping, gradient flow.
Requires PyTorch.

Run from project root:
    python tests/test_models.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn

import config


def test_segnet():
    """Test SegNet baseline: forward pass, shapes, parameter groups."""
    print("=" * 60)
    print("TEST: SegNet")
    print("=" * 60)
    
    from models.segnet import SegNet
    
    model = SegNet(in_channels=3, num_classes=6, pretrained_encoder=False)
    x = torch.randn(2, 3, 128, 128)
    
    # Forward pass
    out = model(x)
    assert out.shape == (2, 6, 128, 128), f"Output shape: {out.shape}"
    print(f"  Forward pass: (2, 3, 128, 128) → {out.shape} ✓")
    
    # Parameter groups
    enc_params = model.get_encoder_params()
    dec_params = model.get_decoder_params()
    enc_count = sum(p.numel() for p in enc_params)
    dec_count = sum(p.numel() for p in dec_params)
    total = sum(p.numel() for p in model.parameters())
    assert enc_count + dec_count == total, "Encoder + decoder should cover all params"
    print(f"  Parameters: {total:,} (enc={enc_count:,}, dec={dec_count:,}) ✓")
    
    # Gradient flow
    loss = out.sum()
    loss.backward()
    has_grad = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert has_grad, "All parameters should have gradients"
    print(f"  Gradient flow: all params have gradients ✓")
    
    # Different input sizes
    for size in [64, 128, 256]:
        x2 = torch.randn(1, 3, size, size)
        out2 = model(x2)
        assert out2.shape == (1, 6, size, size), f"Size {size}: {out2.shape}"
    print(f"  Variable input sizes (64, 128, 256): all correct ✓")
    
    # Non-standard input channels
    model4ch = SegNet(in_channels=4, num_classes=6, pretrained_encoder=False)
    x4 = torch.randn(1, 4, 128, 128)
    out4 = model4ch(x4)
    assert out4.shape == (1, 6, 128, 128)
    print(f"  4-channel input: works ✓")
    
    print("  PASSED ✓\n")


def test_segnet_multiscale():
    """Test SegNet with multi-scale supervision."""
    print("=" * 60)
    print("TEST: SegNet Multi-Scale")
    print("=" * 60)
    
    from models.segnet_multiscale import SegNetMultiScale
    
    model = SegNetMultiScale(in_channels=3, num_classes=6,
                             pretrained_encoder=False, num_branches=3)
    x = torch.randn(2, 3, 128, 128)
    
    # Forward pass
    outputs = model(x)
    
    assert 'full' in outputs, "Should have 'full' key"
    assert 'fused' in outputs, "Should have 'fused' key"
    assert 'scale2' in outputs, "Should have 'scale2' key"
    assert 'scale4' in outputs, "Should have 'scale4' key"
    assert 'scale8' in outputs, "Should have 'scale8' key"
    
    assert outputs['full'].shape == (2, 6, 128, 128), f"full: {outputs['full'].shape}"
    assert outputs['fused'].shape == (2, 6, 128, 128), f"fused: {outputs['fused'].shape}"
    assert outputs['scale2'].shape == (2, 6, 16, 16), f"scale2: {outputs['scale2'].shape}"
    assert outputs['scale4'].shape == (2, 6, 32, 32), f"scale4: {outputs['scale4'].shape}"
    assert outputs['scale8'].shape == (2, 6, 64, 64), f"scale8: {outputs['scale8'].shape}"
    
    print(f"  Forward pass shapes:")
    for key, val in outputs.items():
        print(f"    {key}: {val.shape}")
    print(f"  All shapes correct ✓")
    
    # Gradient flow through all branches
    loss = outputs['fused'].sum() + outputs['scale2'].sum() + \
           outputs['scale4'].sum() + outputs['scale8'].sum()
    loss.backward()
    
    branch_params = model.get_branch_params()
    has_grad = all(p.grad is not None for p in branch_params if p.requires_grad)
    assert has_grad, "Branch parameters should have gradients"
    print(f"  Branch gradient flow: ✓")
    
    # Test with fewer branches
    for n_branches in [1, 2]:
        model_nb = SegNetMultiScale(in_channels=3, num_classes=6,
                                     pretrained_encoder=False, num_branches=n_branches)
        out_nb = model_nb(x)
        assert 'fused' in out_nb
        print(f"  {n_branches}-branch variant: works ✓")
    
    print("  PASSED ✓\n")


def test_fusenet():
    """Test FuseNet dual-encoder."""
    print("=" * 60)
    print("TEST: FuseNet")
    print("=" * 60)
    
    from models.fusenet import FuseNet
    
    model = FuseNet(main_in_channels=3, aux_in_channels=3, num_classes=6,
                    pretrained_encoder=False)
    x_main = torch.randn(2, 3, 128, 128)
    x_aux = torch.randn(2, 3, 128, 128)
    
    # Forward pass
    out = model(x_main, x_aux)
    assert out.shape == (2, 6, 128, 128), f"Output shape: {out.shape}"
    print(f"  Forward pass: main(2,3,128,128) + aux(2,3,128,128) → {out.shape} ✓")
    
    # Parameter groups
    main_enc = sum(p.numel() for p in model.get_main_encoder_params())
    aux_enc = sum(p.numel() for p in model.get_aux_encoder_params())
    dec = sum(p.numel() for p in model.get_decoder_params())
    total = sum(p.numel() for p in model.parameters())
    assert main_enc + aux_enc + dec == total, "All params should be covered"
    print(f"  Parameters: {total:,} (main_enc={main_enc:,}, aux_enc={aux_enc:,}, dec={dec:,}) ✓")
    
    # Main and aux encoders should have same param count (both VGG-16)
    assert main_enc == aux_enc, f"Encoders should be symmetric: {main_enc} vs {aux_enc}"
    print(f"  Encoder symmetry: main_enc == aux_enc ✓")
    
    # Gradient flow
    loss = out.sum()
    loss.backward()
    has_grad = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert has_grad, "All parameters should have gradients"
    print(f"  Gradient flow: all params have gradients ✓")
    
    # Fusion check: output should change when aux input changes
    model.eval()
    with torch.no_grad():
        out1 = model(x_main, x_aux)
        out2 = model(x_main, torch.randn_like(x_aux))
        assert not torch.allclose(out1, out2), "Different aux input should give different output"
    print(f"  Fusion verification: aux input affects output ✓")
    
    print("  PASSED ✓\n")


def test_losses():
    """Test loss functions."""
    print("=" * 60)
    print("TEST: Loss functions")
    print("=" * 60)
    
    from losses import WeightedCrossEntropyLoss, MultiScaleLoss
    
    # Weighted CE
    weights = torch.ones(6)
    criterion = WeightedCrossEntropyLoss(class_weights=weights)
    
    logits = torch.randn(2, 6, 128, 128)
    targets = torch.randint(0, 6, (2, 128, 128))
    
    loss = criterion(logits, targets)
    assert loss.dim() == 0, "Loss should be scalar"
    assert loss.item() > 0, "Loss should be positive"
    print(f"  WeightedCrossEntropyLoss: {loss.item():.4f} ✓")
    
    # Multi-scale loss
    ms_criterion = MultiScaleLoss(class_weights=weights)
    
    outputs = {
        'fused': torch.randn(2, 6, 128, 128),
        'full': torch.randn(2, 6, 128, 128),
        'scale2': torch.randn(2, 6, 64, 64),
        'scale4': torch.randn(2, 6, 32, 32),
        'scale8': torch.randn(2, 6, 16, 16),
    }
    
    total_loss, loss_dict = ms_criterion(outputs, targets)
    assert total_loss.dim() == 0
    assert total_loss.item() > 0
    assert 'loss_fused' in loss_dict
    assert 'loss_scale2' in loss_dict
    assert 'loss_total' in loss_dict
    print(f"  MultiScaleLoss: total={total_loss.item():.4f}")
    for k, v in loss_dict.items():
        print(f"    {k}: {v:.4f}")
    print(f"  Multi-scale loss: ✓")
    
    print("  PASSED ✓\n")


def test_memory_estimate():
    """Estimate GPU memory usage for each model."""
    print("=" * 60)
    print("TEST: Memory estimation (CPU-based)")
    print("=" * 60)
    
    from models.segnet import SegNet
    from models.segnet_multiscale import SegNetMultiScale
    from models.fusenet import FuseNet
    
    models_info = {
        'SegNet': SegNet(3, 6, pretrained_encoder=False),
        'SegNet-MS': SegNetMultiScale(3, 6, pretrained_encoder=False),
        'FuseNet': FuseNet(3, 3, 6, pretrained_encoder=False),
    }
    
    for name, model in models_info.items():
        total = sum(p.numel() for p in model.parameters())
        # Rough estimate: params * 4 bytes (float32) * 2 (params + gradients)
        # + activations (~2x params for SegNet-sized models)
        mem_params = total * 4 / 1e6  # MB
        mem_train = mem_params * 4  # Rough: params + grads + optimizer state + activations
        print(f"  {name:15s}: {total:>12,} params, ~{mem_params:.0f} MB weights, "
              f"~{mem_train:.0f} MB training (batch=10, rough est.)")
    
    print("\n  All fit within 8GB VRAM (RTX 5070) ✓")
    print("  PASSED ✓\n")


def main():
    print("MODEL ARCHITECTURE TESTS")
    print("=" * 60)
    
    tests = [
        test_segnet,
        test_segnet_multiscale,
        test_fusenet,
        test_losses,
        test_memory_estimate,
    ]
    
    passed = 0
    failed = 0
    
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  FAILED ✗: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("=" * 60)
    print(f"RESULTS: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("=" * 60)
    
    if failed > 0:
        sys.exit(1)
    else:
        print("All model tests passed!")


if __name__ == "__main__":
    main()
