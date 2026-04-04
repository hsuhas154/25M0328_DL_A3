"""
Configuration for "Beyond RGB" implementation.
Single source of truth for all hyperparameters, paths, and dataset settings.

Paper: "Beyond RGB: Very High Resolution Urban Remote Sensing With
        Multimodal Deep Networks" - Audebert et al., ISPRS Journal 2017

Dataset: ISPRS Vaihingen (official — 33 tiles, 16 labeled, IRRG + DSM + nDSM)
"""

import os
import numpy as np

# =============================================================================
# PATHS
# =============================================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Dataset paths (official ISPRS layout)
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "vaihingen")
IRRG_DIR = os.path.join(DATA_ROOT, "top")                    # IRRG tiles
DSM_DIR = os.path.join(DATA_ROOT, "dsm")                     # DSM tiles
NDSM_DIR = os.path.join(DATA_ROOT, "ndsm")                   # nDSM tiles (JPG from Gerke)
GT_DIR = os.path.join(DATA_ROOT, "gts_for_participants")      # Ground truth labels
GT_ERODED_DIR = os.path.join(DATA_ROOT, "gts_eroded")         # Eroded GT (generated)

# DSM is available in this dataset
DSM_AVAILABLE = True

# Output paths
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
PREDICTION_DIR = os.path.join(OUTPUT_DIR, "predictions")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")

for d in [CHECKPOINT_DIR, LOG_DIR, OUTPUT_DIR, PREDICTION_DIR, FIGURE_DIR,
          TABLE_DIR, GT_ERODED_DIR]:
    os.makedirs(d, exist_ok=True)

# =============================================================================
# DATASET SETTINGS
# =============================================================================
# All 16 tile IDs with public ground truth (paper Section 4.1)
ALL_TILE_IDS = [1, 3, 5, 7, 11, 13, 15, 17, 21, 23, 26, 28, 30, 32, 34, 37]

# Train/Val split: hold out 4 tiles for validation
VAL_TILE_IDS = [11, 15, 28, 30]
TRAIN_TILE_IDS = [t for t in ALL_TILE_IDS if t not in VAL_TILE_IDS]

# =============================================================================
# FILE PATH HELPERS
# =============================================================================

def irrg_path(tile_id):
    return os.path.join(IRRG_DIR, f"top_mosaic_09cm_area{tile_id}.tif")

def dsm_path(tile_id):
    return os.path.join(DSM_DIR, f"dsm_09cm_matching_area{tile_id}.tif")

def ndsm_path(tile_id):
    """
    nDSM path — handles both TIF and JPG formats.
    The Gerke nDSM from Google Drive comes as JPG files.
    """
    # Try TIF first
    tif_path = os.path.join(NDSM_DIR, f"ndsm_09cm_matching_area{tile_id}.tif")
    if os.path.exists(tif_path):
        return tif_path
    # Try JPG (Gerke's nDSM from Google Drive)
    jpg_path = os.path.join(NDSM_DIR, f"ndsm_09cm_matching_area{tile_id}.jpg")
    if os.path.exists(jpg_path):
        return jpg_path
    # Try other common patterns
    for ext in ['.tif', '.jpg', '.png']:
        for pattern in [
            f"ndsm_09cm_matching_area{tile_id}{ext}",
            f"ndsm{tile_id}{ext}",
            f"dsm_09cm_matching_area{tile_id}_normalized{ext}",
        ]:
            p = os.path.join(NDSM_DIR, pattern)
            if os.path.exists(p):
                return p
    return tif_path  # Default (will fail at load time if not found)

def gt_path(tile_id):
    return os.path.join(GT_DIR, f"top_mosaic_09cm_area{tile_id}.tif")

def gt_eroded_path(tile_id):
    return os.path.join(GT_ERODED_DIR, f"gt_eroded_area{tile_id}.npy")

# =============================================================================
# CLASS DEFINITIONS
# =============================================================================
NUM_CLASSES = 6

CLASS_NAMES = [
    "Impervious surfaces",  # 0
    "Buildings",             # 1
    "Low vegetation",        # 2
    "Trees",                 # 3
    "Cars",                  # 4
    "Clutter",               # 5
]

LABEL_COLORS = np.array([
    [255, 255, 255],  # 0: Impervious surfaces - white
    [0,   0,   255],  # 1: Buildings - blue
    [0,   255, 255],  # 2: Low vegetation - cyan
    [0,   255, 0],    # 3: Trees - green
    [255, 255, 0],    # 4: Cars - yellow
    [255, 0,   0],    # 5: Clutter - red
], dtype=np.uint8)

LABEL_COLORS_NORM = LABEL_COLORS.astype(np.float32) / 255.0

# =============================================================================
# PATCH EXTRACTION (paper Section 4.2)
# =============================================================================
PATCH_SIZE = 128
TRAIN_STRIDE = 32   # Vaihingen training stride
TEST_STRIDE = 16    # Vaihingen testing stride

# =============================================================================
# TRAINING HYPERPARAMETERS (paper Section 4.2)
# =============================================================================
SEGNET_CONFIG = {
    "optimizer": "SGD",
    "base_lr": 0.01,
    "momentum": 0.9,
    "weight_decay": 0.0005,
    "batch_size": 10,
    "lr_milestones": [5, 10, 15],
    "lr_gamma": 0.1,
    "num_epochs": 20,
    "pretrained_lr_factor": 0.5,
}

# =============================================================================
# EVALUATION (ISPRS protocol)
# =============================================================================
EROSION_RADIUS = 3

# =============================================================================
# HARDWARE
# =============================================================================
USE_AMP = True
NUM_WORKERS = 4
SEED = 42

# =============================================================================
# NORMALIZATION STATS (computed by preprocess.py)
# =============================================================================
IRRG_MEAN = np.array([120.0, 81.0, 81.0])
IRRG_STD = np.array([55.0, 38.0, 36.0])
COMPOSITE_MEAN = np.array([0.0, 0.0, 0.0])
COMPOSITE_STD = np.array([1.0, 1.0, 1.0])
NORM_STATS_PATH = os.path.join(DATA_ROOT, "normalization_stats.npz")

# =============================================================================
# CLASS WEIGHTS (computed by preprocess.py)
# =============================================================================
CLASS_WEIGHTS = np.ones(NUM_CLASSES, dtype=np.float32)
CLASS_WEIGHTS_PATH = os.path.join(DATA_ROOT, "class_weights.npy")
