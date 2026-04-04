"""
Training script for all 3 models.

Implements all training details from paper Section 4.2:
- SGD optimizer with LR=0.01, momentum=0.9, weight_decay=0.0005
- LR schedule: divide by 10 at epochs 5, 10, 15
- Differential LR: pretrained encoder gets 0.5x the decoder LR
- Batch size: 10
- VGG-16-BN encoder pretrained on ImageNet
- Decoder: Kaiming initialization
- Class-weighted cross-entropy loss
- Mixed precision (AMP) for faster training on RTX 5070

Usage:
    python train.py --model segnet --epochs 20
    python train.py --model segnet_ms --epochs 20
    python train.py --model fusenet --epochs 20
"""

import argparse
import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config
import utils
from dataset import get_dataloaders
from losses import WeightedCrossEntropyLoss, MultiScaleLoss, get_class_weights
from models.segnet import SegNet
from models.segnet_multiscale import SegNetMultiScale
from models.fusenet import FuseNet


def build_model(model_name, device):
    """Build model by name."""
    if model_name == 'segnet':
        model = SegNet(
            in_channels=3,
            num_classes=config.NUM_CLASSES,
            pretrained_encoder=True,
        )
    elif model_name == 'segnet_ms':
        model = SegNetMultiScale(
            in_channels=3,
            num_classes=config.NUM_CLASSES,
            pretrained_encoder=True,
            num_branches=3,
        )
    elif model_name == 'fusenet':
        model = FuseNet(
            main_in_channels=3,
            aux_in_channels=3,
            num_classes=config.NUM_CLASSES,
            pretrained_encoder=True,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model.to(device)


def build_optimizer(model, model_name, cfg):
    """
    Build optimizer with differential learning rates.
    
    Paper Section 4.2: "the learning rate of the pre-initialized weights 
    is set as half the learning of the new weights"
    """
    base_lr = cfg['base_lr']
    pretrained_lr = base_lr * cfg['pretrained_lr_factor']
    
    if model_name == 'fusenet':
        param_groups = [
            {'params': model.get_encoder_params(), 'lr': pretrained_lr},
            {'params': model.get_decoder_params(), 'lr': base_lr},
        ]
    elif model_name == 'segnet_ms':
        param_groups = [
            {'params': model.get_encoder_params(), 'lr': pretrained_lr},
            {'params': model.get_decoder_params(), 'lr': base_lr},
            {'params': model.get_branch_params(), 'lr': base_lr},
        ]
    else:  # segnet
        param_groups = [
            {'params': model.get_encoder_params(), 'lr': pretrained_lr},
            {'params': model.get_decoder_params(), 'lr': base_lr},
        ]
    
    optimizer = optim.SGD(
        param_groups,
        momentum=cfg['momentum'],
        weight_decay=cfg['weight_decay'],
    )
    
    return optimizer


def build_scheduler(optimizer, cfg):
    """
    Build LR scheduler.
    
    Paper: "We divide the learning rate by 10 after 5, 10 and 15 epochs."
    """
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=cfg['lr_milestones'],
        gamma=cfg['lr_gamma'],
    )
    return scheduler


def build_loss(model_name, device):
    """Build the appropriate loss function."""
    class_weights = get_class_weights(device)
    
    if model_name == 'segnet_ms':
        return MultiScaleLoss(class_weights=class_weights)
    else:
        return WeightedCrossEntropyLoss(class_weights=class_weights)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, 
                    model_name, epoch):
    """Train for one epoch."""
    model.train()
    
    running_loss = 0.0
    correct_pixels = 0
    total_pixels = 0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch+1} [Train]", leave=False)
    
    for batch_idx, (irrg, composite, labels) in enumerate(pbar):
        irrg = irrg.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        with autocast("cuda", enabled=config.USE_AMP):
            if model_name == 'fusenet':
                composite = composite.to(device, non_blocking=True)
                logits = model(irrg, composite)
            elif model_name == 'segnet_ms':
                outputs = model(irrg)
                logits = outputs['fused']  # For accuracy computation
            else:
                logits = model(irrg)
            
            # Compute loss
            if model_name == 'segnet_ms':
                loss, loss_dict = criterion(outputs, labels)
            else:
                loss = criterion(logits, labels)
        
        # Backward with AMP
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Metrics
        running_loss += loss.item() * irrg.size(0)
        preds = logits.argmax(dim=1)
        correct_pixels += (preds == labels).sum().item()
        total_pixels += labels.numel()
        
        # Progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{correct_pixels/total_pixels*100:.1f}%',
        })
    
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = correct_pixels / total_pixels
    
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, loader, criterion, device, model_name):
    """Validate on the validation set."""
    model.eval()
    
    running_loss = 0.0
    correct_pixels = 0
    total_pixels = 0
    
    # Per-class metrics
    class_correct = np.zeros(config.NUM_CLASSES, dtype=np.int64)
    class_total = np.zeros(config.NUM_CLASSES, dtype=np.int64)
    class_predicted = np.zeros(config.NUM_CLASSES, dtype=np.int64)
    
    pbar = tqdm(loader, desc="[Val]", leave=False)
    
    for irrg, composite, labels in pbar:
        irrg = irrg.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        with autocast("cuda", enabled=config.USE_AMP):
            if model_name == 'fusenet':
                composite = composite.to(device, non_blocking=True)
                logits = model(irrg, composite)
            elif model_name == 'segnet_ms':
                outputs = model(irrg)
                logits = outputs['fused']
            else:
                logits = model(irrg)
            
            if model_name == 'segnet_ms':
                loss, _ = criterion(outputs, labels)
            else:
                loss = criterion(logits, labels)
        
        running_loss += loss.item() * irrg.size(0)
        
        preds = logits.argmax(dim=1)
        correct_pixels += (preds == labels).sum().item()
        total_pixels += labels.numel()
        
        # Per-class stats
        for c in range(config.NUM_CLASSES):
            class_mask = (labels == c)
            pred_mask = (preds == c)
            class_correct[c] += ((preds == c) & (labels == c)).sum().item()
            class_total[c] += class_mask.sum().item()
            class_predicted[c] += pred_mask.sum().item()
    
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = correct_pixels / total_pixels
    
    # Compute per-class F1 (Paper Equations 7-8)
    per_class_f1 = np.zeros(config.NUM_CLASSES)
    for c in range(config.NUM_CLASSES):
        if class_total[c] > 0:
            recall = class_correct[c] / class_total[c]
        else:
            recall = 0.0
        if class_predicted[c] > 0:
            precision = class_correct[c] / class_predicted[c]
        else:
            precision = 0.0
        if precision + recall > 0:
            per_class_f1[c] = 2 * precision * recall / (precision + recall)
        else:
            per_class_f1[c] = 0.0
    
    avg_f1 = per_class_f1.mean()
    
    return epoch_loss, epoch_acc, avg_f1, per_class_f1


def train(args):
    """Main training function."""
    utils.set_seed(config.SEED)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    cfg = config.SEGNET_CONFIG.copy()
    if args.batch_size:
        cfg['batch_size'] = args.batch_size
    if args.epochs:
        cfg['num_epochs'] = args.epochs
    if args.lr:
        cfg['base_lr'] = args.lr
    
    print(f"\nModel: {args.model}")
    print(f"Config: {json.dumps(cfg, indent=2)}")
    
    # Data
    print("\n--- Loading data ---")
    dataloaders = get_dataloaders(
        model_type=args.model,
        batch_size=cfg['batch_size'],
    )
    print(f"Train: {len(dataloaders['train'].dataset)} patches, "
          f"{len(dataloaders['train'])} batches")
    print(f"Val:   {len(dataloaders['val'].dataset)} patches, "
          f"{len(dataloaders['val'])} batches")
    
    # Model
    print("\n--- Building model ---")
    model = build_model(args.model, device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Loss, optimizer, scheduler
    criterion = build_loss(args.model, device)
    optimizer = build_optimizer(model, args.model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = GradScaler(enabled=config.USE_AMP)
    
    # Logging
    log_dir = os.path.join(config.LOG_DIR, args.model)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)
    
    # Training state
    best_val_f1 = 0.0
    best_epoch = 0
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"{args.model}_best.pth")
    
    # Save training config
    config_path = os.path.join(log_dir, 'train_config.json')
    with open(config_path, 'w') as f:
        json.dump({
            'model': args.model,
            'config': cfg,
            'train_tiles': config.TRAIN_TILE_IDS,
            'val_tiles': config.VAL_TILE_IDS,
            'device': str(device),
        }, f, indent=2)
    
    print(f"\n--- Training for {cfg['num_epochs']} epochs ---")
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [],
        'per_class_f1': [],
    }
    
    for epoch in range(cfg['num_epochs']):
        epoch_start = time.time()
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, dataloaders['train'], criterion, optimizer, scaler,
            device, args.model, epoch
        )
        
        # Validate
        val_loss, val_acc, val_f1, per_class_f1 = validate(
            model, dataloaders['val'], criterion, device, args.model
        )
        
        # Step scheduler
        scheduler.step()
        
        epoch_time = time.time() - epoch_start
        
        # Log
        current_lr = optimizer.param_groups[-1]['lr']  # New weight LR
        
        print(f"Epoch {epoch+1}/{cfg['num_epochs']} ({epoch_time:.0f}s) | "
              f"LR={current_lr:.6f} | "
              f"Train: loss={train_loss:.4f}, acc={train_acc*100:.1f}% | "
              f"Val: loss={val_loss:.4f}, acc={val_acc*100:.1f}%, "
              f"F1={val_f1*100:.1f}%")
        
        # Per-class F1 every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == 0:
            for i, name in enumerate(config.CLASS_NAMES):
                print(f"    {name}: F1={per_class_f1[i]*100:.1f}%")
        
        # TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/val', val_acc, epoch)
        writer.add_scalar('F1/val_avg', val_f1, epoch)
        writer.add_scalar('LR', current_lr, epoch)
        for i, name in enumerate(config.CLASS_NAMES):
            writer.add_scalar(f'F1_class/{name}', per_class_f1[i], epoch)
        
        # History
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['per_class_f1'].append(per_class_f1.tolist())
        
        # Checkpointing (save best by val F1)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_f1': val_f1,
                'val_acc': val_acc,
                'per_class_f1': per_class_f1.tolist(),
                'config': cfg,
            }, checkpoint_path)
            print(f"  → Saved best model (F1={val_f1*100:.1f}%)")
    
    writer.close()
    
    # Save history
    history_path = os.path.join(log_dir, 'history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best val F1: {best_val_f1*100:.1f}% at epoch {best_epoch}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Logs: {log_dir}")
    print(f"History: {history_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Beyond RGB models")
    parser.add_argument('--model', type=str, required=True,
                        choices=['segnet', 'segnet_ms', 'fusenet'],
                        help='Model to train')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of epochs (default: from config)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size (default: from config)')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate (default: from config)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    train(args)
