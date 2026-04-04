"""
Phase 1 Tests: Validate the data pipeline with real ISPRS Vaihingen data.

Run from project root:
    python tests/test_phase1.py
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _has_real_data():
    """Check if the real Vaihingen dataset is available."""
    import config
    if not config.ALL_TILE_IDS:
        return False
    tid = config.ALL_TILE_IDS[0]
    return os.path.exists(config.irrg_path(tid)) and os.path.exists(config.gt_path(tid))


def test_config():
    print("=" * 60)
    print("TEST 1: config.py")
    print("=" * 60)
    import config
    assert config.NUM_CLASSES == 6
    assert config.PATCH_SIZE == 128
    assert config.TRAIN_STRIDE == 32
    assert config.TEST_STRIDE == 16
    assert len(config.ALL_TILE_IDS) == 16
    assert len(config.TRAIN_TILE_IDS) == 12
    assert len(config.VAL_TILE_IDS) == 4
    assert set(config.TRAIN_TILE_IDS) & set(config.VAL_TILE_IDS) == set()
    assert config.SEGNET_CONFIG['base_lr'] == 0.01
    assert config.SEGNET_CONFIG['momentum'] == 0.9
    assert config.SEGNET_CONFIG['weight_decay'] == 0.0005
    assert config.SEGNET_CONFIG['batch_size'] == 10
    assert config.DSM_AVAILABLE == True
    print("  All config assertions passed! ✓")


def test_label_encoding():
    print("\n" + "=" * 60)
    print("TEST 2: Label encoding/decoding")
    print("=" * 60)
    import config, utils
    H, W = 60, 60
    gt_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    band_h = H // config.NUM_CLASSES
    for i in range(config.NUM_CLASSES):
        gt_rgb[i*band_h:(i+1)*band_h, :] = config.LABEL_COLORS[i]
    labels = utils.rgb_to_label(gt_rgb)
    gt_reconstructed = utils.label_to_rgb(labels)
    assert np.array_equal(gt_rgb, gt_reconstructed)
    print("  RGB → label → RGB round-trip: PASSED ✓")


def test_ndvi():
    print("\n" + "=" * 60)
    print("TEST 3: NDVI computation")
    print("=" * 60)
    import utils
    irrg = np.zeros((32, 32, 3), dtype=np.float32)
    irrg[:, :16, 0] = 200.0; irrg[:, :16, 1] = 50.0
    irrg[:, 16:, 0] = 100.0; irrg[:, 16:, 1] = 100.0
    ndvi = utils.compute_ndvi(irrg)
    assert abs(ndvi[:, :16].mean() - 0.6) < 0.01
    assert abs(ndvi[:, 16:].mean()) < 0.01
    zero_ndvi = utils.compute_ndvi(np.zeros((4, 4, 3), dtype=np.float32))
    assert not np.any(np.isnan(zero_ndvi))
    print("  Vegetation=0.6, bare soil=0.0, no NaN: PASSED ✓")


def test_border_erosion():
    print("\n" + "=" * 60)
    print("TEST 4: Border erosion")
    print("=" * 60)
    import config, utils
    label_map = np.zeros((64, 64), dtype=np.int64)
    label_map[:, 32:] = 1
    mask = utils.compute_eroded_mask(label_map, radius=3)
    assert not mask[32, 32]
    assert mask[32, 0]
    assert mask[32, 63]
    print("  Boundary erosion correct: PASSED ✓")


def test_real_tile_loading():
    """Test loading real tiles with all modalities."""
    print("\n" + "=" * 60)
    print("TEST 5: Real tile loading (IRRG + DSM + nDSM + GT)")
    print("=" * 60)
    if not _has_real_data():
        print("  SKIPPED (dataset not found)")
        return
    import config, utils
    
    tile_id = config.ALL_TILE_IDS[0]
    tile = utils.load_tile(tile_id)
    H, W = tile['irrg'].shape[:2]
    
    # IRRG
    assert tile['irrg'].shape == (H, W, 3)
    assert tile['irrg'].dtype == np.uint8
    print(f"  IRRG: {tile['irrg'].shape}, range=[{tile['irrg'].min()},{tile['irrg'].max()}] ✓")
    
    # DSM
    assert tile['dsm'] is not None, "DSM should be present"
    assert tile['dsm'].shape == (H, W)
    assert tile['dsm'].dtype == np.float32
    # Vaihingen DSM elevation typically 240-350m
    print(f"  DSM: {tile['dsm'].shape}, range=[{tile['dsm'].min():.1f},{tile['dsm'].max():.1f}] ✓")
    
    # nDSM
    assert tile['ndsm'] is not None, "nDSM should be present"
    assert tile['ndsm'].shape == (H, W)
    print(f"  nDSM: {tile['ndsm'].shape}, range=[{tile['ndsm'].min():.1f},{tile['ndsm'].max():.1f}] ✓")
    
    # NDVI
    assert tile['ndvi'].shape == (H, W)
    assert tile['ndvi'].min() >= -1.0 and tile['ndvi'].max() <= 1.0
    print(f"  NDVI: range=[{tile['ndvi'].min():.3f},{tile['ndvi'].max():.3f}] ✓")
    
    # Composite
    assert tile['composite'] is not None, "Composite should be present (DSM+nDSM+NDVI)"
    assert tile['composite'].shape == (H, W, 3)
    print(f"  Composite: {tile['composite'].shape} ✓")
    
    # GT
    assert tile['gt_labels'] is not None
    assert tile['gt_labels'].shape == (H, W)
    unique_classes = np.unique(tile['gt_labels'])
    assert all(c < config.NUM_CLASSES for c in unique_classes)
    print(f"  GT labels: {tile['gt_labels'].shape}, classes={unique_classes.tolist()} ✓")
    
    print("  PASSED ✓")


def test_real_label_colors():
    """Verify that all colors in real GT images map to valid classes."""
    print("\n" + "=" * 60)
    print("TEST 6: Real GT label color validation")
    print("=" * 60)
    if not _has_real_data():
        print("  SKIPPED (dataset not found)")
        return
    import config, utils
    from PIL import Image
    
    valid_colors = set(tuple(c) for c in config.LABEL_COLORS)
    
    for tile_id in config.ALL_TILE_IDS:
        gt_file = config.gt_path(tile_id)
        gt_rgb = np.array(Image.open(gt_file))
        unique = np.unique(gt_rgb.reshape(-1, 3), axis=0)
        for color in unique:
            assert tuple(color) in valid_colors, \
                f"Tile {tile_id}: unknown color {color}"
    
    print(f"  All {len(config.ALL_TILE_IDS)} GT tiles have valid class colors ✓")
    print("  PASSED ✓")


def test_real_dataset():
    """Test PyTorch dataset with real data."""
    print("\n" + "=" * 60)
    print("TEST 7: PyTorch Dataset with real data")
    print("=" * 60)
    if not _has_real_data() or not HAS_TORCH:
        reason = "dataset not found" if not _has_real_data() else "torch not available"
        print(f"  SKIPPED ({reason})")
        return
    import config
    from dataset import VaihingenDataset
    
    # Use just 1 train tile with large stride for speed
    norm_stats = {
        'irrg_mean': np.array([120.0, 80.0, 80.0], dtype=np.float32),
        'irrg_std': np.array([55.0, 38.0, 36.0], dtype=np.float32),
        'composite_mean': np.array([280.0, 10.0, 0.3], dtype=np.float32),
        'composite_std': np.array([15.0, 8.0, 0.3], dtype=np.float32),
    }
    
    dataset = VaihingenDataset(
        tile_ids=[config.TRAIN_TILE_IDS[0]],
        stride=64,
        norm_stats=norm_stats,
        augment=False,
        return_composite=True,
    )
    
    assert len(dataset) > 0, f"Expected patches, got {len(dataset)}"
    
    irrg_t, comp_t, label_t = dataset[0]
    assert irrg_t.shape == (3, 128, 128), f"IRRG: {irrg_t.shape}"
    assert comp_t.shape == (3, 128, 128), f"Composite: {comp_t.shape}"
    assert label_t.shape == (128, 128), f"Label: {label_t.shape}"
    assert irrg_t.dtype == torch.float32
    assert label_t.dtype == torch.int64
    assert label_t.min() >= 0 and label_t.max() < config.NUM_CLASSES
    
    # Composite should have real values (not zeros) since DSM is available
    assert comp_t.abs().sum() > 0, "Composite should have non-zero values"
    
    print(f"  Dataset: {len(dataset)} patches")
    print(f"  IRRG: {irrg_t.shape}, range=[{irrg_t.min():.2f},{irrg_t.max():.2f}]")
    print(f"  Composite: {comp_t.shape}, range=[{comp_t.min():.2f},{comp_t.max():.2f}]")
    print(f"  Labels: unique={torch.unique(label_t).tolist()}")
    
    # Test DataLoader
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    batch = next(iter(loader))
    assert batch[0].shape == (4, 3, 128, 128)
    assert batch[1].shape == (4, 3, 128, 128)
    assert batch[2].shape == (4, 128, 128)
    print(f"  DataLoader batch: OK")
    print("  PASSED ✓")


def test_real_inference_dataset():
    """Test inference dataset with real data."""
    print("\n" + "=" * 60)
    print("TEST 8: Inference Dataset with real data")
    print("=" * 60)
    if not _has_real_data() or not HAS_TORCH:
        reason = "dataset not found" if not _has_real_data() else "torch not available"
        print(f"  SKIPPED ({reason})")
        return
    import config, utils
    from dataset import VaihingenInferenceDataset
    
    tile_data = utils.load_tile(config.VAL_TILE_IDS[0])
    norm_stats = {
        'irrg_mean': np.array([120.0, 80.0, 80.0], dtype=np.float32),
        'irrg_std': np.array([55.0, 38.0, 36.0], dtype=np.float32),
        'composite_mean': np.array([280.0, 10.0, 0.3], dtype=np.float32),
        'composite_std': np.array([15.0, 8.0, 0.3], dtype=np.float32),
    }
    
    inf_ds = VaihingenInferenceDataset(
        tile_data=tile_data, stride=64, norm_stats=norm_stats, return_composite=True
    )
    assert len(inf_ds) > 0
    irrg_t, comp_t, r, c = inf_ds[0]
    assert irrg_t.shape == (3, 128, 128)
    assert comp_t.shape == (3, 128, 128)
    assert comp_t.abs().sum() > 0, "Composite should be non-zero"
    
    print(f"  Inference dataset: {len(inf_ds)} patches")
    print(f"  Sample: pos=({r},{c}), irrg={irrg_t.shape}, comp={comp_t.shape}")
    print("  PASSED ✓")


def main():
    print("PHASE 1 TESTS: Data Pipeline (ISPRS Vaihingen)")
    print("=" * 60)
    
    tests = [
        test_config,
        test_label_encoding,
        test_ndvi,
        test_border_erosion,
        test_real_tile_loading,
        test_real_label_colors,
        test_real_dataset,
        test_real_inference_dataset,
    ]
    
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
    
    print(f"\n{'='*60}")
    print(f"RESULTS: {passed} passed, {failed} failed out of {len(tests)}")
    print("=" * 60)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
