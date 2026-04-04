"""
PyTorch Dataset for the ISPRS Vaihingen dataset.

Implements:
- Sliding window patch extraction (128x128) from full tiles
- Returns (irrg_patch, composite_patch, label_patch) triplets
- Per-channel normalization using precomputed stats
- DataLoader factory with proper train/val configuration

Paper Section 4.2:
- Patch size: 128x128
- Training stride: 32 (Vaihingen)
- Testing stride: 16 (Vaihingen)
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os

import config
import utils


class VaihingenDataset(Dataset):
    """
    Dataset for ISPRS Vaihingen semantic labeling.
    
    Loads full tiles into memory, extracts patches via sliding window.
    Each sample is a (irrg, composite, label) triplet.
    
    Args:
        tile_ids: list of int, which tiles to include
        stride: int, sliding window stride
        norm_stats: dict with normalization statistics
        augment: bool, whether to apply data augmentation
        return_composite: bool, whether to return composite patches
                          (set False for IRRG-only models to save memory)
    """
    
    def __init__(self, tile_ids, stride=config.TRAIN_STRIDE,
                 norm_stats=None, augment=False, return_composite=True):
        super().__init__()
        
        self.tile_ids = tile_ids
        self.stride = stride
        self.patch_size = config.PATCH_SIZE
        self.augment = augment
        self.return_composite = return_composite
        
        # Load normalization stats
        if norm_stats is None:
            norm_stats = utils.load_normalization_stats()
        self.irrg_mean = norm_stats['irrg_mean']
        self.irrg_std = norm_stats['irrg_std']
        self.comp_mean = norm_stats['composite_mean']
        self.comp_std = norm_stats['composite_std']
        
        # Load all tiles into memory
        # Paper: "It uses quite a lot of RAM as the dataset is stored
        # in-memory (about 5GB for Vaihingen)."
        self.tiles = []
        self.patches = []  # List of (tile_idx, row, col) for each patch
        
        print(f"Loading {len(tile_ids)} tiles into memory...")
        for tile_id in tile_ids:
            try:
                tile_data = utils.load_tile(tile_id)
            except FileNotFoundError as e:
                print(f"  Skipping tile {tile_id}: {e}")
                continue
            
            tile_idx = len(self.tiles)
            self.tiles.append(tile_data)
            
            H, W = tile_data['irrg'].shape[:2]
            
            # Generate patch coordinates using sliding window
            for r in range(0, H - self.patch_size + 1, self.stride):
                for c in range(0, W - self.patch_size + 1, self.stride):
                    self.patches.append((tile_idx, r, c))
            
            print(f"  Tile {tile_id}: {H}x{W}, "
                  f"composite={'yes' if tile_data['composite'] is not None else 'no'}, "
                  f"gt={'yes' if tile_data['gt_labels'] is not None else 'no'}")
        
        print(f"Total patches: {len(self.patches)} "
              f"(patch_size={self.patch_size}, stride={self.stride})")
    
    def __len__(self):
        return len(self.patches)
    
    def __getitem__(self, idx):
        tile_idx, r, c = self.patches[idx]
        tile = self.tiles[tile_idx]
        
        ps = self.patch_size
        
        # Extract IRRG patch
        irrg = tile['irrg'][r:r+ps, c:c+ps].astype(np.float32)
        
        # Extract label patch
        if tile['gt_labels'] is not None:
            label = tile['gt_labels'][r:r+ps, c:c+ps].copy()
        else:
            label = np.zeros((ps, ps), dtype=np.int64)
        
        # Extract composite patch
        if self.return_composite and tile['composite'] is not None:
            composite = tile['composite'][r:r+ps, c:c+ps].copy()
        else:
            composite = np.zeros((ps, ps, 3), dtype=np.float32)
        
        # Data augmentation (training only)
        if self.augment:
            irrg, composite, label = self._augment(irrg, composite, label)
        
        # Normalize IRRG: (x - mean) / std, per channel
        irrg = (irrg - self.irrg_mean) / self.irrg_std
        
        # Normalize Composite: (x - mean) / std, per channel
        if self.return_composite:
            composite = (composite - self.comp_mean) / self.comp_std
        
        # Convert to tensors: (H, W, C) → (C, H, W)
        irrg_tensor = torch.from_numpy(irrg.transpose(2, 0, 1))       # (3, H, W)
        composite_tensor = torch.from_numpy(composite.transpose(2, 0, 1))  # (3, H, W)
        label_tensor = torch.from_numpy(label)                             # (H, W)
        
        return irrg_tensor, composite_tensor, label_tensor
    
    def _augment(self, irrg, composite, label):
        """
        Simple data augmentation: random flips and 90-degree rotations.
        
        Note: The paper doesn't mention augmentation beyond the sliding
        window overlap. We add minimal augmentation for better training.
        """
        # Random horizontal flip
        if np.random.random() > 0.5:
            irrg = np.flip(irrg, axis=1).copy()
            composite = np.flip(composite, axis=1).copy()
            label = np.flip(label, axis=1).copy()
        
        # Random vertical flip
        if np.random.random() > 0.5:
            irrg = np.flip(irrg, axis=0).copy()
            composite = np.flip(composite, axis=0).copy()
            label = np.flip(label, axis=0).copy()
        
        # Random 90-degree rotation
        k = np.random.randint(0, 4)
        if k > 0:
            irrg = np.rot90(irrg, k, axes=(0, 1)).copy()
            composite = np.rot90(composite, k, axes=(0, 1)).copy()
            label = np.rot90(label, k, axes=(0, 1)).copy()
        
        return irrg, composite, label


class VaihingenInferenceDataset(Dataset):
    """
    Dataset for inference on a single tile with overlapping patches.
    
    Returns patches along with their (row, col) positions for
    reassembly into the full tile prediction.
    
    Args:
        tile_data: dict from utils.load_tile()
        stride: int, sliding window stride (smaller = more overlap = better)
        norm_stats: dict with normalization statistics
        return_composite: bool
    """
    
    def __init__(self, tile_data, stride=config.TEST_STRIDE,
                 norm_stats=None, return_composite=True):
        super().__init__()
        
        self.tile_data = tile_data
        self.stride = stride
        self.patch_size = config.PATCH_SIZE
        self.return_composite = return_composite
        
        # Load normalization stats
        if norm_stats is None:
            norm_stats = utils.load_normalization_stats()
        self.irrg_mean = norm_stats['irrg_mean']
        self.irrg_std = norm_stats['irrg_std']
        self.comp_mean = norm_stats['composite_mean']
        self.comp_std = norm_stats['composite_std']
        
        H, W = tile_data['irrg'].shape[:2]
        self.H, self.W = H, W
        
        # Generate patch coordinates
        self.coords = []
        for r in range(0, H - self.patch_size + 1, self.stride):
            for c in range(0, W - self.patch_size + 1, self.stride):
                self.coords.append((r, c))
    
    def __len__(self):
        return len(self.coords)
    
    def __getitem__(self, idx):
        r, c = self.coords[idx]
        ps = self.patch_size
        
        # Extract and normalize IRRG
        irrg = self.tile_data['irrg'][r:r+ps, c:c+ps].astype(np.float32)
        irrg = (irrg - self.irrg_mean) / self.irrg_std
        irrg_tensor = torch.from_numpy(irrg.transpose(2, 0, 1))
        
        # Extract and normalize Composite
        if self.return_composite and self.tile_data['composite'] is not None:
            composite = self.tile_data['composite'][r:r+ps, c:c+ps].copy()
            composite = (composite - self.comp_mean) / self.comp_std
        else:
            composite = np.zeros((ps, ps, 3), dtype=np.float32)
        composite_tensor = torch.from_numpy(composite.transpose(2, 0, 1))
        
        return irrg_tensor, composite_tensor, r, c


def get_dataloaders(model_type='segnet', batch_size=None, num_workers=None,
                    norm_stats=None):
    """
    Factory function to create train and val DataLoaders.
    
    Args:
        model_type: str, one of 'segnet', 'segnet_ms', 'fusenet'
                    Controls whether composite data is loaded.
        batch_size: int, override config batch size
        num_workers: int, override config num_workers
        norm_stats: dict, override normalization stats
        
    Returns:
        dict with 'train' and 'val' DataLoaders
    """
    if batch_size is None:
        batch_size = config.SEGNET_CONFIG['batch_size']
    if num_workers is None:
        num_workers = config.NUM_WORKERS
    
    # FuseNet needs composite, SegNet models don't (but we load it anyway
    # since memory isn't an issue with 32GB RAM)
    return_composite = True
    
    # Load normalization stats
    if norm_stats is None:
        norm_stats = utils.load_normalization_stats()
    
    # Create datasets
    train_dataset = VaihingenDataset(
        tile_ids=config.TRAIN_TILE_IDS,
        stride=config.TRAIN_STRIDE,
        norm_stats=norm_stats,
        augment=True,
        return_composite=return_composite,
    )
    
    val_dataset = VaihingenDataset(
        tile_ids=config.VAL_TILE_IDS,
        stride=config.TEST_STRIDE,  # Denser overlap for val
        norm_stats=norm_stats,
        augment=False,
        return_composite=return_composite,
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    
    return {'train': train_loader, 'val': val_loader}
