"""
End-to-end integration test.

Loads real Vaihingen data, runs through each model, verifies:
- Forward pass produces valid output
- Loss is finite
- Backward pass produces gradients
- No NaN anywhere

Usage:
    python tests/test_end_to_end.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _has_real_data():
    import config
    if not config.ALL_TILE_IDS:
        return False
    tid = config.ALL_TILE_IDS[0]
    return os.path.exists(config.irrg_path(tid)) and os.path.exists(config.gt_path(tid))


def test_segnet_e2e():
    """SegNet: real patch → forward → loss → backward → gradients."""
    print("=" * 60)
    print("E2E TEST: SegNet")
    print("=" * 60)
    
    import config, utils
    from models.segnet import SegNet
    from dataset import VaihingenDataset
    
    model = SegNet(in_channels=3, num_classes=6, pretrained_encoder=True)
    
    # Get a real batch
    norm_stats = utils.load_normalization_stats()
    ds = VaihingenDataset([config.TRAIN_TILE_IDS[0]], stride=128,
                          norm_stats=norm_stats, augment=False, return_composite=False)
    irrg, _, label = ds[0]
    irrg = irrg.unsqueeze(0)     # (1, 3, 128, 128)
    label = label.unsqueeze(0)   # (1, 128, 128)
    
    # Forward
    logits = model(irrg)
    assert logits.shape == (1, 6, 128, 128), f"Shape: {logits.shape}"
    assert not torch.isnan(logits).any(), "NaN in output"
    
    # Softmax check
    probs = F.softmax(logits, dim=1)
    sums = probs.sum(dim=1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), "Softmax doesn't sum to 1"
    
    # Loss
    loss = F.cross_entropy(logits, label)
    assert torch.isfinite(loss), f"Loss not finite: {loss.item()}"
    
    # Backward
    loss.backward()
    has_grad = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert has_grad, "Missing gradients"
    no_nan_grad = all(not torch.isnan(p.grad).any() for p in model.parameters() if p.grad is not None)
    assert no_nan_grad, "NaN in gradients"
    
    print(f"  Output: {logits.shape}, loss={loss.item():.4f}")
    print(f"  Gradients: all present, no NaN")
    print("  PASSED ✓\n")


def test_segnet_ms_e2e():
    """SegNet Multi-scale: real patch → multi-scale forward → loss → backward."""
    print("=" * 60)
    print("E2E TEST: SegNet Multi-Scale")
    print("=" * 60)
    
    import config, utils
    from models.segnet_multiscale import SegNetMultiScale
    from losses import MultiScaleLoss
    from dataset import VaihingenDataset
    
    model = SegNetMultiScale(in_channels=3, num_classes=6,
                              pretrained_encoder=True, num_branches=3)
    
    norm_stats = utils.load_normalization_stats()
    ds = VaihingenDataset([config.TRAIN_TILE_IDS[0]], stride=128,
                          norm_stats=norm_stats, augment=False, return_composite=False)
    irrg, _, label = ds[0]
    irrg = irrg.unsqueeze(0)
    label = label.unsqueeze(0)
    
    # Forward
    outputs = model(irrg)
    assert outputs['full'].shape == (1, 6, 128, 128)
    assert outputs['fused'].shape == (1, 6, 128, 128)
    assert outputs['scale2'].shape == (1, 6, 16, 16)
    assert outputs['scale4'].shape == (1, 6, 32, 32)
    assert outputs['scale8'].shape == (1, 6, 64, 64)
    
    for k, v in outputs.items():
        assert not torch.isnan(v).any(), f"NaN in {k}"
    
    # Multi-scale loss
    criterion = MultiScaleLoss()
    loss, loss_dict = criterion(outputs, label)
    assert torch.isfinite(loss), f"Loss: {loss.item()}"
    
    # Backward
    loss.backward()
    has_grad = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert has_grad
    
    print(f"  Outputs: {', '.join(f'{k}={v.shape}' for k,v in outputs.items())}")
    print(f"  Loss: {loss_dict}")
    print("  PASSED ✓\n")


def test_fusenet_e2e():
    """FuseNet: real IRRG + composite → forward → loss → backward."""
    print("=" * 60)
    print("E2E TEST: FuseNet")
    print("=" * 60)
    
    import config, utils
    from models.fusenet import FuseNet
    from dataset import VaihingenDataset
    
    model = FuseNet(main_in_channels=3, aux_in_channels=3, num_classes=6,
                    pretrained_encoder=True)
    
    norm_stats = utils.load_normalization_stats()
    ds = VaihingenDataset([config.TRAIN_TILE_IDS[0]], stride=128,
                          norm_stats=norm_stats, augment=False, return_composite=True)
    irrg, composite, label = ds[0]
    irrg = irrg.unsqueeze(0)
    composite = composite.unsqueeze(0)
    label = label.unsqueeze(0)
    
    # Verify composite is real data (not zeros)
    assert composite.abs().sum() > 0, "Composite should be non-zero (DSM available)"
    
    # Forward
    logits = model(irrg, composite)
    assert logits.shape == (1, 6, 128, 128)
    assert not torch.isnan(logits).any()
    
    # Loss
    loss = F.cross_entropy(logits, label)
    assert torch.isfinite(loss)
    
    # Backward
    loss.backward()
    has_grad = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert has_grad
    
    # Verify fusion actually uses both inputs
    model.eval()
    with torch.no_grad():
        out1 = model(irrg, composite)
        out2 = model(irrg, torch.zeros_like(composite))
        assert not torch.allclose(out1, out2), "Composite input should affect output"
    
    print(f"  IRRG: {irrg.shape}, Composite: {composite.shape}")
    print(f"  Output: {logits.shape}, loss={loss.item():.4f}")
    print(f"  Fusion verified: different composite → different output")
    print("  PASSED ✓\n")


def main():
    if not HAS_TORCH:
        print("torch not available. Skipping end-to-end tests.")
        sys.exit(0)
    if not _has_real_data():
        print("Dataset not found. Skipping end-to-end tests.")
        print("Place data in data/vaihingen/ and run again.")
        sys.exit(0)
    
    print("END-TO-END INTEGRATION TESTS")
    print("=" * 60)
    
    tests = [test_segnet_e2e, test_segnet_ms_e2e, test_fusenet_e2e]
    passed = failed = 0
    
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
    print(f"RESULTS: {passed} passed, {failed} failed out of {len(tests)}")
    print("=" * 60)
    if failed:
        sys.exit(1)
    else:
        print("All end-to-end tests passed!")


if __name__ == "__main__":
    main()
