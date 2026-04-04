"""
Utility functions for the "Beyond RGB" implementation.

Handles:
- Label encoding (RGB → class index) and decoding (class index → RGB)
- NDVI computation
- Composite image creation (DSM + nDSM + NDVI)
- Border erosion for ISPRS evaluation protocol
- Normalization statistics computation
"""

import numpy as np
from skimage.morphology import disk, erosion
from PIL import Image
import os

import config


# =============================================================================
# LABEL ENCODING / DECODING
# =============================================================================

def rgb_to_label(rgb_image):
    """
    Convert an RGB ground truth image to a single-channel label map.
    
    Args:
        rgb_image: np.ndarray of shape (H, W, 3) with uint8 values
        
    Returns:
        label_map: np.ndarray of shape (H, W) with int64 values in [0, NUM_CLASSES-1]
    """
    H, W = rgb_image.shape[:2]
    label_map = np.zeros((H, W), dtype=np.int64)
    
    for class_idx, color in enumerate(config.LABEL_COLORS):
        # Create mask where all 3 channels match
        mask = np.all(rgb_image == color, axis=-1)
        label_map[mask] = class_idx
    
    return label_map


def label_to_rgb(label_map):
    """
    Convert a single-channel label map to an RGB image for visualization.
    
    Args:
        label_map: np.ndarray of shape (H, W) with int values in [0, NUM_CLASSES-1]
        
    Returns:
        rgb_image: np.ndarray of shape (H, W, 3) with uint8 values
    """
    H, W = label_map.shape[:2]
    rgb_image = np.zeros((H, W, 3), dtype=np.uint8)
    
    for class_idx, color in enumerate(config.LABEL_COLORS):
        mask = label_map == class_idx
        rgb_image[mask] = color
    
    return rgb_image


# =============================================================================
# NDVI COMPUTATION
# =============================================================================

def compute_ndvi(irrg_image):
    """
    Compute the Normalized Difference Vegetation Index.
    
    NDVI = (IR - R) / (IR + R)
    
    Paper Equation (6): NDVI = (IR - R) / (IR + R)
    
    Args:
        irrg_image: np.ndarray of shape (H, W, 3) in float32
                    Channels: [Infrared, Red, Green]
        
    Returns:
        ndvi: np.ndarray of shape (H, W) in float32, range [-1, 1]
    """
    ir = irrg_image[:, :, 0].astype(np.float32)
    r = irrg_image[:, :, 1].astype(np.float32)
    
    # Add epsilon to avoid division by zero
    eps = 1e-8
    ndvi = (ir - r) / (ir + r + eps)
    
    # Clip to valid range (handles edge cases)
    ndvi = np.clip(ndvi, -1.0, 1.0)
    
    return ndvi


# =============================================================================
# COMPOSITE IMAGE CREATION
# =============================================================================

def create_composite(dsm, ndsm, ndvi):
    """
    Create a 3-channel composite image from DSM, nDSM, and NDVI.
    
    Paper Section 4.2: "We then build a composite image comprised of
    the stacked DSM, nDSM and NDVI."
    
    Args:
        dsm: np.ndarray of shape (H, W) - Digital Surface Model
        ndsm: np.ndarray of shape (H, W) - Normalized DSM
        ndvi: np.ndarray of shape (H, W) - NDVI
        
    Returns:
        composite: np.ndarray of shape (H, W, 3) in float32
    """
    composite = np.stack([
        dsm.astype(np.float32),
        ndsm.astype(np.float32),
        ndvi.astype(np.float32),
    ], axis=-1)
    
    return composite


# =============================================================================
# BORDER EROSION (ISPRS evaluation protocol)
# =============================================================================

def compute_eroded_mask(label_map, radius=config.EROSION_RADIUS):
    """
    Compute a binary mask that excludes border pixels between classes.
    
    ISPRS evaluation protocol: erode class boundaries by a 3px radius circle
    and discard those pixels from evaluation.
    
    Paper Section 4.3: "these metrics are computed after eroding the borders 
    by a 3px radius circle and discarding those pixels."
    
    Args:
        label_map: np.ndarray of shape (H, W) with class indices
        radius: int, radius of the erosion disk
        
    Returns:
        valid_mask: np.ndarray of shape (H, W), bool
                    True = pixel is valid for evaluation
    """
    H, W = label_map.shape
    selem = disk(radius)
    
    # For each class, erode its mask. A pixel is valid only if it's
    # in the eroded interior of some class (not on any boundary).
    valid_mask = np.zeros((H, W), dtype=bool)
    
    for class_idx in range(config.NUM_CLASSES):
        class_mask = (label_map == class_idx).astype(np.uint8)
        if np.any(class_mask):
            eroded = erosion(class_mask, selem)
            valid_mask |= (eroded > 0)
    
    return valid_mask


# =============================================================================
# NORMALIZATION STATISTICS
# =============================================================================

def compute_normalization_stats(tile_ids):
    """
    Compute per-channel mean and std for IRRG and Composite images
    across the given tiles.
    
    Args:
        tile_ids: list of int, tile IDs to compute stats from
        
    Returns:
        stats: dict with keys 'irrg_mean', 'irrg_std', 
               'composite_mean', 'composite_std'
    """
    print("Computing normalization statistics...")
    
    irrg_sum = np.zeros(3, dtype=np.float64)
    irrg_sq_sum = np.zeros(3, dtype=np.float64)
    comp_sum = np.zeros(3, dtype=np.float64)
    comp_sq_sum = np.zeros(3, dtype=np.float64)
    n_pixels = 0
    n_comp_pixels = 0
    
    for tid in tile_ids:
        irrg_file = config.irrg_path(tid)
        if not os.path.exists(irrg_file):
            print(f"  Warning: IRRG tile {tid} not found, skipping")
            continue
            
        irrg = np.array(Image.open(irrg_file)).astype(np.float32)
        H, W = irrg.shape[:2]
        n = H * W
        
        # IRRG stats
        irrg_sum += irrg.reshape(-1, 3).sum(axis=0)
        irrg_sq_sum += (irrg.reshape(-1, 3) ** 2).sum(axis=0)
        n_pixels += n
        
        # Composite stats (DSM + nDSM + NDVI)
        dsm_file = config.dsm_path(tid)
        ndsm_file = config.ndsm_path(tid)
        
        if os.path.exists(dsm_file) and os.path.exists(ndsm_file):
            dsm = np.array(Image.open(dsm_file)).astype(np.float32)
            ndsm_img = Image.open(ndsm_file)
            ndsm = np.array(ndsm_img).astype(np.float32)
            # JPG nDSM may be RGB — take first channel if so
            if ndsm.ndim == 3:
                ndsm = ndsm[:, :, 0]
            # Crop to IRRG size if needed
            dsm = dsm[:H, :W]
            ndsm = ndsm[:H, :W]
            ndvi = compute_ndvi(irrg)
            comp = create_composite(dsm, ndsm, ndvi)
            comp_sum += comp.reshape(-1, 3).sum(axis=0)
            comp_sq_sum += (comp.reshape(-1, 3) ** 2).sum(axis=0)
            n_comp_pixels += n
        
        print(f"  Processed tile {tid}: {H}x{W}")
    
    if n_pixels == 0:
        print("  WARNING: No tiles found!")
        return {
            'irrg_mean': config.IRRG_MEAN,
            'irrg_std': config.IRRG_STD,
            'composite_mean': config.COMPOSITE_MEAN,
            'composite_std': config.COMPOSITE_STD,
        }
    
    irrg_mean = irrg_sum / n_pixels
    irrg_std = np.sqrt(irrg_sq_sum / n_pixels - irrg_mean ** 2)
    irrg_std = np.maximum(irrg_std, 1e-5)
    
    if n_comp_pixels > 0:
        comp_mean = comp_sum / n_comp_pixels
        comp_std = np.sqrt(comp_sq_sum / n_comp_pixels - comp_mean ** 2)
        comp_std = np.maximum(comp_std, 1e-5)
    else:
        comp_mean = config.COMPOSITE_MEAN
        comp_std = config.COMPOSITE_STD
    
    stats = {
        'irrg_mean': irrg_mean.astype(np.float32),
        'irrg_std': irrg_std.astype(np.float32),
        'composite_mean': comp_mean.astype(np.float32) if isinstance(comp_mean, np.ndarray) else comp_mean,
        'composite_std': comp_std.astype(np.float32) if isinstance(comp_std, np.ndarray) else comp_std,
    }
    
    print(f"  IRRG  mean={stats['irrg_mean']}, std={stats['irrg_std']}")
    print(f"  Comp  mean={stats['composite_mean']}, std={stats['composite_std']}")
    
    return stats


def save_normalization_stats(stats, path=config.NORM_STATS_PATH):
    """Save normalization stats to disk."""
    np.savez(path, **stats)
    print(f"Normalization stats saved to {path}")


def load_normalization_stats(path=config.NORM_STATS_PATH):
    """Load normalization stats from disk."""
    if not os.path.exists(path):
        print(f"WARNING: Normalization stats not found at {path}")
        print("  Using default values. Run scripts/preprocess.py first!")
        return {
            'irrg_mean': config.IRRG_MEAN,
            'irrg_std': config.IRRG_STD,
            'composite_mean': config.COMPOSITE_MEAN,
            'composite_std': config.COMPOSITE_STD,
        }
    data = np.load(path)
    return {k: data[k] for k in data.files}


# =============================================================================
# IMAGE I/O HELPERS
# =============================================================================

def load_tile(tile_id):
    """
    Load all data for a single tile.
    
    Args:
        tile_id: int
        
    Returns:
        dict with keys: 'irrg', 'dsm', 'ndsm', 'ndvi', 'composite', 'gt', 'gt_labels'
        Missing modalities will be None; composite requires both DSM and nDSM.
    """
    result = {}
    
    # IRRG (always required)
    irrg_file = config.irrg_path(tile_id)
    if os.path.exists(irrg_file):
        result['irrg'] = np.array(Image.open(irrg_file))
    else:
        raise FileNotFoundError(f"IRRG tile not found: {irrg_file}")
    
    H, W = result['irrg'].shape[:2]
    
    # DSM
    dsm_file = config.dsm_path(tile_id)
    if os.path.exists(dsm_file):
        result['dsm'] = np.array(Image.open(dsm_file)).astype(np.float32)
        result['dsm'] = result['dsm'][:H, :W]
    else:
        result['dsm'] = None
    
    # nDSM (may be JPG from Gerke — handle RGB JPG by taking first channel)
    ndsm_file = config.ndsm_path(tile_id)
    if os.path.exists(ndsm_file):
        ndsm_raw = np.array(Image.open(ndsm_file)).astype(np.float32)
        if ndsm_raw.ndim == 3:
            ndsm_raw = ndsm_raw[:, :, 0]  # Take first channel of RGB JPG
        result['ndsm'] = ndsm_raw[:H, :W]
    else:
        result['ndsm'] = None
    
    # NDVI (computed from IRRG)
    result['ndvi'] = compute_ndvi(result['irrg'].astype(np.float32))
    
    # Composite (DSM + nDSM + NDVI)
    if result['dsm'] is not None and result['ndsm'] is not None:
        result['composite'] = create_composite(
            result['dsm'], result['ndsm'], result['ndvi']
        )
    else:
        result['composite'] = None
    
    # Ground truth
    gt_file = config.gt_path(tile_id)
    if os.path.exists(gt_file):
        result['gt'] = np.array(Image.open(gt_file))
        result['gt_labels'] = rgb_to_label(result['gt'])
    else:
        result['gt'] = None
        result['gt_labels'] = None
    
    return result


# =============================================================================
# MISC
# =============================================================================

def set_seed(seed=config.SEED):
    """Set random seeds for reproducibility."""
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
