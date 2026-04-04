"""
Evaluation script: computes all metrics from the paper.

Paper Section 4.3:
- Overall Accuracy (OA): pixel-wise
- Per-class F1 score (Equations 7-8)
- Average F1 across all classes
- Border erosion: 3px radius circle, discard boundary pixels

Usage:
    python evaluate.py --model segnet --checkpoint checkpoints/segnet_best.pth
    python evaluate.py --model segnet_ms --checkpoint checkpoints/segnet_ms_best.pth
    python evaluate.py --model fusenet --checkpoint checkpoints/fusenet_best.pth
    python evaluate.py --all  # Evaluate all models
"""

import argparse
import os
import json
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

import config
import utils
from inference import sliding_window_inference
from train import build_model


def evaluate_tile(pred_labels, gt_labels, eroded_mask=None):
    """
    Evaluate predictions on a single tile.
    
    Args:
        pred_labels: np.ndarray (H, W) predicted class indices
        gt_labels: np.ndarray (H, W) ground truth class indices
        eroded_mask: np.ndarray (H, W) bool, True = valid pixel
        
    Returns:
        metrics: dict with OA, per-class F1, avg F1, confusion matrix
    """
    if eroded_mask is not None:
        # Only evaluate on valid (non-border) pixels
        pred_flat = pred_labels[eroded_mask]
        gt_flat = gt_labels[eroded_mask]
    else:
        pred_flat = pred_labels.ravel()
        gt_flat = gt_labels.ravel()
    
    # Overall accuracy
    oa = (pred_flat == gt_flat).sum() / len(gt_flat)
    
    # Confusion matrix
    cm = confusion_matrix(gt_flat, pred_flat, labels=list(range(config.NUM_CLASSES)))
    
    # Per-class F1 (Paper Equations 7-8)
    per_class_f1 = np.zeros(config.NUM_CLASSES)
    per_class_precision = np.zeros(config.NUM_CLASSES)
    per_class_recall = np.zeros(config.NUM_CLASSES)
    
    for c in range(config.NUM_CLASSES):
        tp = cm[c, c]
        # C_i = number of pixels belonging to class i
        fn = cm[c, :].sum() - tp
        # P_i = number of pixels attributed to class i
        fp = cm[:, c].sum() - tp
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        per_class_f1[c] = f1
        per_class_precision[c] = precision
        per_class_recall[c] = recall
    
    avg_f1 = per_class_f1.mean()
    
    return {
        'overall_accuracy': float(oa),
        'average_f1': float(avg_f1),
        'per_class_f1': per_class_f1.tolist(),
        'per_class_precision': per_class_precision.tolist(),
        'per_class_recall': per_class_recall.tolist(),
        'confusion_matrix': cm.tolist(),
        'num_pixels': int(len(gt_flat)),
    }


def evaluate_model(model_name, checkpoint_path, device):
    """
    Evaluate a trained model on all validation tiles.
    
    Args:
        model_name: str
        checkpoint_path: str
        device: torch device
        
    Returns:
        results: dict with per-tile and aggregate metrics
    """
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"{'='*60}")
    
    # Load model
    model = build_model(model_name, device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")
    
    # Load normalization stats
    norm_stats = utils.load_normalization_stats()
    
    # Evaluate on each validation tile
    tile_results = {}
    
    # Aggregate confusion matrix
    total_cm = np.zeros((config.NUM_CLASSES, config.NUM_CLASSES), dtype=np.int64)
    total_correct = 0
    total_pixels = 0
    
    for tile_id in config.VAL_TILE_IDS:
        print(f"\n  Tile {tile_id}...")
        
        # Load tile data
        try:
            tile_data = utils.load_tile(tile_id)
        except FileNotFoundError as e:
            print(f"    Skipping: {e}")
            continue
        
        if tile_data['gt_labels'] is None:
            print(f"    Skipping: no ground truth")
            continue
        
        # Run inference
        pred_labels, pred_probs = sliding_window_inference(
            model, tile_data, device, model_name,
            stride=config.TEST_STRIDE,
            norm_stats=norm_stats,
        )
        
        # Load eroded mask
        eroded_path = config.gt_eroded_path(tile_id)
        if os.path.exists(eroded_path):
            eroded_mask = np.load(eroded_path)
        else:
            print(f"    Warning: eroded mask not found, computing on-the-fly")
            eroded_mask = utils.compute_eroded_mask(tile_data['gt_labels'])
        
        # Evaluate
        metrics = evaluate_tile(pred_labels, tile_data['gt_labels'], eroded_mask)
        tile_results[tile_id] = metrics
        
        # Accumulate
        total_cm += np.array(metrics['confusion_matrix'])
        valid_pred = pred_labels[eroded_mask] if eroded_mask is not None else pred_labels.ravel()
        valid_gt = tile_data['gt_labels'][eroded_mask] if eroded_mask is not None else tile_data['gt_labels'].ravel()
        total_correct += (valid_pred == valid_gt).sum()
        total_pixels += len(valid_gt)
        
        print(f"    OA={metrics['overall_accuracy']*100:.1f}%, "
              f"Avg F1={metrics['average_f1']*100:.1f}%")
        
        # Save prediction map
        pred_rgb = utils.label_to_rgb(pred_labels)
        pred_path = os.path.join(config.PREDICTION_DIR, 
                                  f"{model_name}_tile{tile_id}.png")
        from PIL import Image
        Image.fromarray(pred_rgb).save(pred_path)
        print(f"    Saved prediction: {pred_path}")
    
    # Aggregate metrics
    agg_oa = total_correct / total_pixels if total_pixels > 0 else 0.0
    
    # Per-class F1 from aggregate confusion matrix
    agg_per_class_f1 = np.zeros(config.NUM_CLASSES)
    for c in range(config.NUM_CLASSES):
        tp = total_cm[c, c]
        fn = total_cm[c, :].sum() - tp
        fp = total_cm[:, c].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        agg_per_class_f1[c] = f1
    
    agg_avg_f1 = agg_per_class_f1.mean()
    
    results = {
        'model': model_name,
        'checkpoint': checkpoint_path,
        'aggregate': {
            'overall_accuracy': float(agg_oa),
            'average_f1': float(agg_avg_f1),
            'per_class_f1': {name: float(f1) for name, f1 in 
                            zip(config.CLASS_NAMES, agg_per_class_f1)},
            'confusion_matrix': total_cm.tolist(),
            'total_pixels': int(total_pixels),
        },
        'per_tile': {str(k): v for k, v in tile_results.items()},
    }
    
    # Print summary
    print(f"\n  {'='*50}")
    print(f"  AGGREGATE RESULTS ({model_name})")
    print(f"  {'='*50}")
    print(f"  Overall Accuracy:  {agg_oa*100:.1f}%")
    print(f"  Average F1:        {agg_avg_f1*100:.1f}%")
    print(f"  Per-class F1:")
    for name, f1 in zip(config.CLASS_NAMES, agg_per_class_f1):
        print(f"    {name:25s}: {f1*100:.1f}%")
    
    # Save results
    results_path = os.path.join(config.TABLE_DIR, f"{model_name}_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {results_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Beyond RGB models")
    parser.add_argument('--model', type=str, default=None,
                        choices=['segnet', 'segnet_ms', 'fusenet'])
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--all', action='store_true', 
                        help='Evaluate all models')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if args.all:
        models_to_eval = [
            ('segnet', os.path.join(config.CHECKPOINT_DIR, 'segnet_best.pth')),
            ('segnet_ms', os.path.join(config.CHECKPOINT_DIR, 'segnet_ms_best.pth')),
            ('fusenet', os.path.join(config.CHECKPOINT_DIR, 'fusenet_best.pth')),
        ]
    elif args.model and args.checkpoint:
        models_to_eval = [(args.model, args.checkpoint)]
    elif args.model:
        ckpt = os.path.join(config.CHECKPOINT_DIR, f'{args.model}_best.pth')
        models_to_eval = [(args.model, ckpt)]
    else:
        parser.error("Specify --model or --all")
    
    all_results = {}
    for model_name, ckpt_path in models_to_eval:
        if not os.path.exists(ckpt_path):
            print(f"\nSkipping {model_name}: checkpoint not found at {ckpt_path}")
            continue
        results = evaluate_model(model_name, ckpt_path, device)
        all_results[model_name] = results
    
    # Print comparison table if multiple models
    if len(all_results) > 1:
        print(f"\n{'='*70}")
        print("COMPARISON TABLE")
        print(f"{'='*70}")
        print(f"{'Model':20s} {'OA':>8s} {'Avg F1':>8s}", end='')
        for name in config.CLASS_NAMES[:5]:  # Skip clutter
            print(f" {name[:8]:>8s}", end='')
        print()
        print("-" * 70)
        
        for model_name, results in all_results.items():
            agg = results['aggregate']
            print(f"{model_name:20s} {agg['overall_accuracy']*100:7.1f}% "
                  f"{agg['average_f1']*100:7.1f}%", end='')
            for name in config.CLASS_NAMES[:5]:
                f1 = agg['per_class_f1'][name]
                print(f" {f1*100:7.1f}%", end='')
            print()


if __name__ == "__main__":
    main()
