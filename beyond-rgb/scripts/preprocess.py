"""
One-time preprocessing script for the Vaihingen dataset.

Run this ONCE after downloading the dataset. It will:
1. Verify all required files exist
2. Compute NDVI for each tile (stored as part of composite at load time)
3. Compute and save eroded ground truth masks (for ISPRS evaluation protocol)
4. Compute and save per-channel normalization statistics from training tiles
5. Compute and save class weights (inverse class frequencies)

Usage:
    python scripts/preprocess.py
"""

import sys
import os
import numpy as np
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
import utils


def verify_dataset():
    """Check that the required files are present."""
    print("=" * 60)
    print("STEP 1: Verifying dataset files")
    print("=" * 60)
    
    found_irrg, found_gt, found_dsm, found_ndsm = 0, 0, 0, 0
    
    for tile_id in config.ALL_TILE_IDS:
        irrg = config.irrg_path(tile_id)
        gt = config.gt_path(tile_id)
        dsm = config.dsm_path(tile_id)
        ndsm = config.ndsm_path(tile_id)
        
        if os.path.exists(irrg): found_irrg += 1
        else: print(f"  MISSING: IRRG tile {tile_id}")
        
        if os.path.exists(gt): found_gt += 1
        else: print(f"  MISSING: GT tile {tile_id}")
        
        if os.path.exists(dsm): found_dsm += 1
        else: print(f"  WARNING: DSM tile {tile_id} not found")
        
        if os.path.exists(ndsm): found_ndsm += 1
        else: print(f"  WARNING: nDSM tile {tile_id} not found")
    
    n = len(config.ALL_TILE_IDS)
    print(f"\n  IRRG:  {found_irrg}/{n} tiles")
    print(f"  GT:    {found_gt}/{n} tiles")
    print(f"  DSM:   {found_dsm}/{n} tiles")
    print(f"  nDSM:  {found_ndsm}/{n} tiles")
    print(f"  Train: {config.TRAIN_TILE_IDS}")
    print(f"  Val:   {config.VAL_TILE_IDS}")
    
    if found_irrg < n or found_gt < n:
        print("\n  ERROR: Missing essential IRRG or GT files!")
        return False
    
    if found_dsm < n or found_ndsm < n:
        print("\n  WARNING: Some DSM/nDSM files missing.")
        print("  FuseNet may not work for all tiles.")
    
    if found_dsm == n and found_ndsm == n:
        print("\n  All modalities present! FuseNet is fully supported.")
    
    return True


def compute_eroded_gt():
    """Compute and save eroded GT masks for evaluation."""
    print("\n" + "=" * 60)
    print("STEP 2: Computing eroded ground truth masks")
    print("=" * 60)
    
    for tile_id in config.ALL_TILE_IDS:
        gt_file = config.gt_path(tile_id)
        if not os.path.exists(gt_file):
            print(f"  Skipping tile {tile_id}: GT not found")
            continue
        
        out_path = config.gt_eroded_path(tile_id)
        if os.path.exists(out_path):
            print(f"  Tile {tile_id}: already computed, skipping")
            continue
        
        gt_rgb = np.array(Image.open(gt_file))
        gt_labels = utils.rgb_to_label(gt_rgb)
        eroded_mask = utils.compute_eroded_mask(gt_labels)
        
        np.save(out_path, eroded_mask)
        
        valid_pct = eroded_mask.sum() / eroded_mask.size * 100
        print(f"  Tile {tile_id}: {gt_labels.shape}, "
              f"{valid_pct:.1f}% valid pixels after erosion")


def compute_norm_stats():
    """Compute and save normalization statistics from training tiles."""
    print("\n" + "=" * 60)
    print("STEP 3: Computing normalization statistics")
    print("=" * 60)
    
    if os.path.exists(config.NORM_STATS_PATH):
        print(f"  Already computed at {config.NORM_STATS_PATH}")
        print("  Delete it to recompute.")
        return utils.load_normalization_stats()
    
    stats = utils.compute_normalization_stats(config.TRAIN_TILE_IDS)
    utils.save_normalization_stats(stats)
    return stats


def compute_class_weights():
    """
    Compute inverse class frequency weights for loss balancing.
    
    Paper Section 3.5: "we balance the loss using the inverse class 
    frequencies. However, as one of the considered class is a reject 
    class ('clutter') that is also very rare, we do not use inverse 
    class frequency for this one. Instead, we apply the same weight 
    on this class as the lowest weight on all the other classes."
    """
    print("\n" + "=" * 60)
    print("STEP 4: Computing class weights")
    print("=" * 60)
    
    if os.path.exists(config.CLASS_WEIGHTS_PATH):
        weights = np.load(config.CLASS_WEIGHTS_PATH)
        print(f"  Already computed at {config.CLASS_WEIGHTS_PATH}")
        for i, name in enumerate(config.CLASS_NAMES):
            print(f"    {name}: {weights[i]:.4f}")
        return weights
    
    # Count pixels per class across training tiles
    class_counts = np.zeros(config.NUM_CLASSES, dtype=np.int64)
    
    for tile_id in config.TRAIN_TILE_IDS:
        gt_file = config.gt_path(tile_id)
        if not os.path.exists(gt_file):
            continue
        
        gt_rgb = np.array(Image.open(gt_file))
        gt_labels = utils.rgb_to_label(gt_rgb)
        
        for c in range(config.NUM_CLASSES):
            class_counts[c] += np.sum(gt_labels == c)
        
        print(f"  Tile {tile_id}: processed")
    
    total_pixels = class_counts.sum()
    class_freq = class_counts / total_pixels
    
    print(f"\n  Class frequencies:")
    for i, name in enumerate(config.CLASS_NAMES):
        print(f"    {name}: {class_counts[i]:,} pixels ({class_freq[i]*100:.2f}%)")
    
    # Compute inverse frequency weights
    # Use median frequency balancing: weight = median_freq / freq
    # This is a common alternative that's less extreme than pure inverse freq
    median_freq = np.median(class_freq[:5])  # Exclude clutter for median
    
    weights = np.zeros(config.NUM_CLASSES, dtype=np.float32)
    for c in range(config.NUM_CLASSES - 1):  # All except clutter
        if class_freq[c] > 0:
            weights[c] = median_freq / class_freq[c]
        else:
            weights[c] = 1.0
    
    # Clutter gets the minimum weight of the other classes
    # Paper: "we apply the same weight on this class as the lowest 
    # weight on all the other classes"
    weights[-1] = weights[:config.NUM_CLASSES - 1].min()
    
    # Save
    np.save(config.CLASS_WEIGHTS_PATH, weights)
    
    print(f"\n  Class weights:")
    for i, name in enumerate(config.CLASS_NAMES):
        print(f"    {name}: {weights[i]:.4f}")
    print(f"  Saved to {config.CLASS_WEIGHTS_PATH}")
    
    return weights


def main():
    print("=" * 60)
    print("PREPROCESSING PIPELINE FOR ISPRS VAIHINGEN")
    print("=" * 60)
    print(f"Project root: {config.PROJECT_ROOT}")
    print(f"Data root: {config.DATA_ROOT}")
    print(f"Train tiles: {config.TRAIN_TILE_IDS}")
    print(f"Val tiles: {config.VAL_TILE_IDS}")
    print()
    
    # Step 1: Verify
    ok = verify_dataset()
    if not ok:
        print("\nPreprocessing aborted. Please download the dataset first.")
        sys.exit(1)
    
    # Step 2: Eroded GT
    compute_eroded_gt()
    
    # Step 3: Normalization stats
    compute_norm_stats()
    
    # Step 4: Class weights
    compute_class_weights()
    
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE!")
    print("=" * 60)
    print("You can now run training with:")
    print("  python train.py --model segnet --epochs 20")
    print("  python train.py --model segnet_ms --epochs 20")
    print("  python train.py --model fusenet --epochs 20")


if __name__ == "__main__":
    main()
