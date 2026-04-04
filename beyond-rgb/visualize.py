"""
Visualization script for report figures.

Generates:
1. Training curves (loss, accuracy, F1 vs epoch) for all models
2. Confusion matrices
3. Qualitative comparison: IRRG → GT → SegNet → SegNet-MS → FuseNet
4. Multi-scale ablation table
5. Per-class F1 bar chart

Usage:
    python visualize.py --all
    python visualize.py --training_curves
    python visualize.py --confusion
    python visualize.py --qualitative
"""

import argparse
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

import config
import utils


# Use a clean style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'font.size': 10,
})


def load_history(model_name):
    """Load training history for a model."""
    path = os.path.join(config.LOG_DIR, model_name, 'history.json')
    if not os.path.exists(path):
        print(f"  Warning: history not found for {model_name}")
        return None
    with open(path, 'r') as f:
        return json.load(f)


def load_results(model_name):
    """Load evaluation results for a model."""
    path = os.path.join(config.TABLE_DIR, f"{model_name}_results.json")
    if not os.path.exists(path):
        print(f"  Warning: results not found for {model_name}")
        return None
    with open(path, 'r') as f:
        return json.load(f)


def plot_training_curves():
    """
    Plot training curves for all models side by side.
    Loss, accuracy, and F1 vs epoch.
    """
    print("Generating training curves...")
    
    models = ['segnet', 'segnet_ms', 'fusenet']
    model_labels = ['SegNet (IRRG)', 'SegNet Multi-scale', 'FuseNet']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for model_name, label, color in zip(models, model_labels, colors):
        history = load_history(model_name)
        if history is None:
            continue
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Loss
        axes[0].plot(epochs, history['train_loss'], '--', color=color, alpha=0.5,
                     label=f'{label} (train)')
        axes[0].plot(epochs, history['val_loss'], '-', color=color,
                     label=f'{label} (val)')
        
        # Accuracy
        axes[1].plot(epochs, [a*100 for a in history['train_acc']], '--',
                     color=color, alpha=0.5, label=f'{label} (train)')
        axes[1].plot(epochs, [a*100 for a in history['val_acc']], '-',
                     color=color, label=f'{label} (val)')
        
        # F1
        axes[2].plot(epochs, [f*100 for f in history['val_f1']], '-',
                     color=color, label=label)
    
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend(fontsize=7)
    
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training & Validation Accuracy')
    axes[1].legend(fontsize=7)
    
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Average F1 (%)')
    axes[2].set_title('Validation Average F1')
    axes[2].legend(fontsize=8)
    
    plt.tight_layout()
    path = os.path.join(config.FIGURE_DIR, 'training_curves.png')
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path}")


def plot_confusion_matrices():
    """Plot confusion matrices for all models."""
    print("Generating confusion matrices...")
    
    models = ['segnet', 'segnet_ms', 'fusenet']
    model_labels = ['SegNet (IRRG)', 'SegNet Multi-scale', 'FuseNet']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    class_short = ['Imp. surf.', 'Buildings', 'Low veg.', 'Trees', 'Cars', 'Clutter']
    
    for ax, model_name, label in zip(axes, models, model_labels):
        results = load_results(model_name)
        if results is None:
            ax.set_title(f'{label}\n(no results)')
            continue
        
        cm = np.array(results['aggregate']['confusion_matrix'])
        
        # Normalize by row (true class)
        cm_norm = cm.astype(np.float32)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1)  # Avoid div by zero
        cm_norm = cm_norm / row_sums
        
        im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
        
        # Add text annotations
        for i in range(config.NUM_CLASSES):
            for j in range(config.NUM_CLASSES):
                val = cm_norm[i, j]
                color = 'white' if val > 0.5 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                       fontsize=7, color=color)
        
        ax.set_xticks(range(config.NUM_CLASSES))
        ax.set_yticks(range(config.NUM_CLASSES))
        ax.set_xticklabels(class_short, rotation=45, ha='right', fontsize=7)
        ax.set_yticklabels(class_short, fontsize=7)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        
        oa = results['aggregate']['overall_accuracy'] * 100
        ax.set_title(f'{label}\nOA={oa:.1f}%')
    
    plt.tight_layout()
    path = os.path.join(config.FIGURE_DIR, 'confusion_matrices.png')
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path}")


def plot_qualitative_comparison():
    """
    Generate side-by-side comparison: IRRG | GT | SegNet | SegNet-MS | FuseNet
    Similar to paper Figures 7, 8, 11.
    """
    print("Generating qualitative comparison...")
    
    models = ['segnet', 'segnet_ms', 'fusenet']
    model_labels = ['SegNet', 'SegNet-MS', 'FuseNet']
    
    # Use first validation tile
    tile_id = config.VAL_TILE_IDS[0]
    
    # Load IRRG
    irrg_path = config.irrg_path(tile_id)
    if not os.path.exists(irrg_path):
        print(f"  Skipping: tile {tile_id} IRRG not found")
        return
    irrg = np.array(Image.open(irrg_path))
    
    # IRRG is [IR, R, G] — display as false-color [R, G, B] = [ch1, ch2, ch0]
    # Or just display channels 1,2,0 for a more natural look
    display_rgb = irrg[:, :, [1, 2, 0]]  # R, G, IR → somewhat natural
    
    # Load GT
    gt_path = config.gt_path(tile_id)
    if os.path.exists(gt_path):
        gt_rgb = np.array(Image.open(gt_path))
    else:
        print(f"  Skipping: tile {tile_id} GT not found")
        return
    
    # Load predictions
    pred_images = {}
    for model_name in models:
        pred_path = os.path.join(config.PREDICTION_DIR, f"{model_name}_tile{tile_id}.png")
        if os.path.exists(pred_path):
            pred_images[model_name] = np.array(Image.open(pred_path))
    
    if not pred_images:
        print("  No prediction images found. Run evaluate.py first.")
        return
    
    # Take a 512x512 crop for detail
    H, W = irrg.shape[:2]
    crop_size = min(512, H, W)
    r0 = (H - crop_size) // 2
    c0 = (W - crop_size) // 2
    
    n_cols = 2 + len(pred_images)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
    
    # IRRG
    axes[0].imshow(display_rgb[r0:r0+crop_size, c0:c0+crop_size])
    axes[0].set_title('IRRG (false color)')
    axes[0].axis('off')
    
    # GT
    axes[1].imshow(gt_rgb[r0:r0+crop_size, c0:c0+crop_size])
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    
    # Predictions
    for idx, (model_name, label) in enumerate(zip(models, model_labels)):
        if model_name in pred_images:
            axes[2 + idx].imshow(pred_images[model_name][r0:r0+crop_size, c0:c0+crop_size])
            axes[2 + idx].set_title(label)
            axes[2 + idx].axis('off')
    
    # Add legend
    legend_patches = [
        mpatches.Patch(color=config.LABEL_COLORS_NORM[i], label=config.CLASS_NAMES[i])
        for i in range(config.NUM_CLASSES)
    ]
    fig.legend(handles=legend_patches, loc='lower center', ncol=6, fontsize=8,
              bbox_to_anchor=(0.5, -0.05))
    
    plt.tight_layout()
    path = os.path.join(config.FIGURE_DIR, 'qualitative_comparison.png')
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path}")


def plot_per_class_f1_comparison():
    """Bar chart comparing per-class F1 across all models."""
    print("Generating per-class F1 comparison...")
    
    models = ['segnet', 'segnet_ms', 'fusenet']
    model_labels = ['SegNet (IRRG)', 'SegNet Multi-scale', 'FuseNet']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    x = np.arange(config.NUM_CLASSES)
    width = 0.25
    
    for i, (model_name, label, color) in enumerate(zip(models, model_labels, colors)):
        results = load_results(model_name)
        if results is None:
            continue
        
        f1_values = [results['aggregate']['per_class_f1'][name] * 100
                     for name in config.CLASS_NAMES]
        
        bars = ax.bar(x + i * width, f1_values, width, label=label, color=color)
        
        # Value labels on bars
        for bar, val in zip(bars, f1_values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                   f'{val:.1f}', ha='center', va='bottom', fontsize=7)
    
    ax.set_xticks(x + width)
    ax.set_xticklabels(config.CLASS_NAMES, rotation=15, ha='right')
    ax.set_ylabel('F1 Score (%)')
    ax.set_title('Per-Class F1 Score Comparison')
    ax.legend()
    ax.set_ylim(0, 105)
    
    plt.tight_layout()
    path = os.path.join(config.FIGURE_DIR, 'per_class_f1_comparison.png')
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path}")


def generate_results_csv():
    """Generate CSV tables matching the paper's format."""
    print("Generating results tables...")
    
    models = ['segnet', 'segnet_ms', 'fusenet']
    model_labels = ['SegNet (IRRG)', 'SegNet Multi-scale', 'FuseNet']
    
    # Overall results table (like paper Table 1)
    rows = []
    for model_name, label in zip(models, model_labels):
        results = load_results(model_name)
        if results is None:
            continue
        agg = results['aggregate']
        row = {
            'Model': label,
            'Overall Accuracy': f"{agg['overall_accuracy']*100:.1f}",
            'Average F1': f"{agg['average_f1']*100:.1f}",
        }
        for name in config.CLASS_NAMES:
            row[name] = f"{agg['per_class_f1'][name]*100:.1f}"
        rows.append(row)
    
    if rows:
        import csv
        path = os.path.join(config.TABLE_DIR, 'overall_results.csv')
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Generate report figures")
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--training_curves', action='store_true')
    parser.add_argument('--confusion', action='store_true')
    parser.add_argument('--qualitative', action='store_true')
    parser.add_argument('--per_class', action='store_true')
    parser.add_argument('--tables', action='store_true')
    
    args = parser.parse_args()
    
    if args.all or args.training_curves:
        plot_training_curves()
    if args.all or args.confusion:
        plot_confusion_matrices()
    if args.all or args.qualitative:
        plot_qualitative_comparison()
    if args.all or args.per_class:
        plot_per_class_f1_comparison()
    if args.all or args.tables:
        generate_results_csv()
    
    if not any([args.all, args.training_curves, args.confusion,
                args.qualitative, args.per_class, args.tables]):
        print("No action specified. Use --all or specific flags.")
        parser.print_help()


if __name__ == "__main__":
    main()
