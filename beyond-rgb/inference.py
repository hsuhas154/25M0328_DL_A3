"""
Sliding window inference on full tiles.

Paper Section 4.2: "At testing time, a smaller stride allows us to 
average predictions on the overlapping regions, which reduces border 
effects and improves the overall accuracy."

Vaihingen test stride: 16px (paper)
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import VaihingenInferenceDataset


def sliding_window_inference(model, tile_data, device, model_name='segnet',
                              stride=config.TEST_STRIDE, batch_size=16,
                              norm_stats=None):
    """
    Run inference on a full tile using overlapping sliding window.
    
    Predictions from overlapping patches are averaged to produce
    the final per-pixel class probabilities.
    
    Args:
        model: trained model (in eval mode)
        tile_data: dict from utils.load_tile()
        device: torch device
        model_name: str, one of 'segnet', 'segnet_ms', 'fusenet'
        stride: int, sliding window stride
        batch_size: int
        norm_stats: dict, normalization statistics
        
    Returns:
        pred_labels: np.ndarray (H, W) - predicted class indices
        pred_probs: np.ndarray (H, W, NUM_CLASSES) - class probabilities
    """
    model.eval()
    
    H, W = tile_data['irrg'].shape[:2]
    ps = config.PATCH_SIZE
    
    return_composite = (model_name == 'fusenet')
    
    # Create inference dataset
    inf_dataset = VaihingenInferenceDataset(
        tile_data=tile_data,
        stride=stride,
        norm_stats=norm_stats,
        return_composite=return_composite,
    )
    
    inf_loader = DataLoader(
        inf_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )
    
    # Accumulate predictions and counts for averaging
    prob_sum = np.zeros((H, W, config.NUM_CLASSES), dtype=np.float32)
    count = np.zeros((H, W), dtype=np.float32)
    
    with torch.no_grad():
        for irrg_batch, comp_batch, rows, cols in tqdm(inf_loader, 
                                                         desc="Inference",
                                                         leave=False):
            irrg_batch = irrg_batch.to(device, non_blocking=True)
            
            with autocast("cuda", enabled=config.USE_AMP):
                if model_name == 'fusenet':
                    comp_batch = comp_batch.to(device, non_blocking=True)
                    logits = model(irrg_batch, comp_batch)
                elif model_name == 'segnet_ms':
                    outputs = model(irrg_batch)
                    logits = outputs['fused']
                else:
                    logits = model(irrg_batch)
            
            # Softmax to get probabilities
            probs = F.softmax(logits, dim=1)  # (B, C, ps, ps)
            probs = probs.cpu().numpy()
            
            # Accumulate into full tile
            for i in range(probs.shape[0]):
                r = rows[i].item()
                c = cols[i].item()
                # probs[i] is (C, ps, ps) → transpose to (ps, ps, C)
                prob_sum[r:r+ps, c:c+ps] += probs[i].transpose(1, 2, 0)
                count[r:r+ps, c:c+ps] += 1.0
    
    # Average overlapping predictions
    count = np.maximum(count, 1.0)  # Avoid division by zero
    pred_probs = prob_sum / count[:, :, np.newaxis]
    
    # Get class predictions
    pred_labels = pred_probs.argmax(axis=-1).astype(np.int64)
    
    return pred_labels, pred_probs
