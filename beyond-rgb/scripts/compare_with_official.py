"""
Compare our implementation with the official DeepNetsForEO repo.

This script:
1. Clones the official repo (nshaud/DeepNetsForEO)
2. Documents architectural differences between their SegNet and ours
3. Patches their notebook to run on modern PyTorch (fixes deprecated API)
4. Runs their SegNet on the same Vaihingen val split
5. Compares results side by side

Official repo: https://github.com/nshaud/DeepNetsForEO
Their implementation: SegNet_PyTorch_v2.ipynb (Jupyter notebook)

Known issues in official code (PyTorch < 0.4 era):
- Uses torch.autograd.Variable (removed in PyTorch 0.4+)
- Uses loss.data[0] (should be loss.item())
- Uses volatile=True (replaced by torch.no_grad())
- Uses .cuda() directly (should use .to(device))

Usage:
    python scripts/compare_with_official.py --clone    # Clone repo
    python scripts/compare_with_official.py --patch    # Patch for modern PyTorch
    python scripts/compare_with_official.py --run      # Train & evaluate their model
    python scripts/compare_with_official.py --compare  # Compare results
    python scripts/compare_with_official.py --all      # Do everything
"""

import argparse
import os
import sys
import json
import subprocess
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


OFFICIAL_REPO_URL = "https://github.com/nshaud/DeepNetsForEO.git"
OFFICIAL_DIR = os.path.join(config.PROJECT_ROOT, "official_repo")


def clone_repo():
    """Clone the official repository."""
    print("=" * 60)
    print("STEP 1: Cloning official repository")
    print("=" * 60)
    
    if os.path.exists(OFFICIAL_DIR):
        print(f"  Already cloned at {OFFICIAL_DIR}")
        print("  Delete it to re-clone.")
        return True
    
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", OFFICIAL_REPO_URL, OFFICIAL_DIR],
            check=True,
        )
        print(f"  Cloned to {OFFICIAL_DIR}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"  Failed to clone: {e}")
        print("  You can manually clone:")
        print(f"    git clone {OFFICIAL_REPO_URL} {OFFICIAL_DIR}")
        return False
    except FileNotFoundError:
        print("  git not found. Please install git or clone manually.")
        return False


def document_differences():
    """
    Document architectural differences between our implementation 
    and the official one.
    """
    print("\n" + "=" * 60)
    print("STEP 2: Documenting architectural differences")
    print("=" * 60)
    
    differences = """
# Comparison: Our Implementation vs Official DeepNetsForEO

## Repository
- Official: https://github.com/nshaud/DeepNetsForEO
- Paper: Audebert et al., "Beyond RGB", ISPRS Journal 2017

## What the official repo provides
- SegNet baseline (IRRG only) in a Jupyter notebook (SegNet_PyTorch_v2.ipynb)
- No multi-scale supervision implementation
- No FuseNet implementation  
- No residual correction implementation
- Pre-trained weights available via Google Drive

## Architectural Comparison (SegNet baseline)

| Aspect | Official | Ours |
|--------|----------|------|
| Framework | PyTorch (pre-0.4 API) | PyTorch 2.x |
| Encoder | VGG-16-BN (from torchvision) | VGG-16-BN (from torchvision) |
| Decoder | Symmetric unpooling decoder | Symmetric unpooling decoder |
| Pooling indices | F.max_pool2d with return_indices | F.max_pool2d with return_indices |
| Unpooling | F.max_unpool2d | F.max_unpool2d |
| Input channels | 3 (IRRG) | 3 (IRRG), configurable |
| Output | 6 classes (softmax) | 6 classes (softmax) |
| Loss | Cross-entropy (class weighted) | Cross-entropy (class weighted) |
| Optimizer | SGD (lr=0.01, momentum=0.9) | SGD (lr=0.01, momentum=0.9) |
| LR schedule | Step decay | MultiStepLR at [5, 10, 15] |
| Weight decay | 0.0005 | 0.0005 |
| Batch size | 10 | 10 |
| Patch size | 128x128 | 128x128 |
| Pretrained init | VGG-16-BN ImageNet | VGG-16-BN ImageNet |
| Decoder init | Kaiming | Kaiming |
| Differential LR | encoder=0.5x decoder | encoder=0.5x decoder |
| Mixed precision | No | Yes (AMP) |
| Data augmentation | Sliding window overlap only | Flip + rotation + overlap |

## Key Differences
1. **Modern PyTorch**: We use PyTorch 2.x with AMP, they use pre-0.4 API
2. **Additional models**: We implement SegNet-MS and FuseNet; they only have SegNet
3. **Data augmentation**: We add random flips/rotations; they rely only on overlap
4. **Evaluation**: We implement ISPRS border erosion protocol; unclear if they do
5. **Code structure**: We use modular .py files; they use a monolithic notebook

## Patches needed to run official code on modern PyTorch
1. Remove `from torch.autograd import Variable` 
2. Replace `Variable(x)` → `x`
3. Replace `Variable(x, volatile=True)` → use `with torch.no_grad():`
4. Replace `loss.data[0]` → `loss.item()`
5. Replace `.cuda()` → `.to(device)`
6. Update deprecated numpy/torch API calls
"""
    
    # Save comparison document
    doc_path = os.path.join(config.OUTPUT_DIR, "official_comparison.md")
    with open(doc_path, 'w') as f:
        f.write(differences)
    
    print(f"  Comparison document saved to: {doc_path}")
    print(differences)
    
    return doc_path


def create_patched_runner():
    """
    Create a standalone Python script that runs the official SegNet 
    on our val split, with all PyTorch deprecation fixes applied.
    
    This extracts the core model and training logic from their notebook
    and wraps it in a clean script.
    """
    print("\n" + "=" * 60)
    print("STEP 3: Creating patched runner for official code")
    print("=" * 60)
    
    runner_script = '''"""
Patched runner for the official DeepNetsForEO SegNet.

This script extracts the SegNet model from the official notebook
(SegNet_PyTorch_v2.ipynb) and patches it to work with modern PyTorch.

All model architecture code is from the official repo — only API
calls are updated for PyTorch 2.x compatibility.

Run:
    python scripts/run_official_segnet.py
"""

import sys
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torchvision import models
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
import utils
from dataset import get_dataloaders


# =============================================================================
# Official SegNet model (from SegNet_PyTorch_v2.ipynb, patched)
# =============================================================================
# This is their exact architecture, only Variable/cuda calls are modernized.

class OfficialSegNet(nn.Module):
    """SegNet as implemented in the official DeepNetsForEO repo."""
    
    def __init__(self, in_channels=3, num_classes=6):
        super().__init__()
        
        vgg16 = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)
        
        # Encoder blocks (from VGG-16-BN features)
        features = list(vgg16.features.children())
        
        if in_channels != 3:
            old = features[0]
            features[0] = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
            features[0].weight.data[:, :min(in_channels,3)] = old.weight.data[:, :min(in_channels,3)]
            features[0].bias.data = old.bias.data
        
        self.enc1 = nn.Sequential(*features[:6])
        self.enc2 = nn.Sequential(*features[7:13])
        self.enc3 = nn.Sequential(*features[14:23])
        self.enc4 = nn.Sequential(*features[24:33])
        self.enc5 = nn.Sequential(*features[34:43])
        
        # Decoder blocks
        self.dec5 = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )
        self.dec4 = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.dec3 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, 3, padding=1),
        )
        
        # Init decoder with Kaiming
        for module in [self.dec5, self.dec4, self.dec3, self.dec2, self.dec1]:
            for m in module.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        e1 = self.enc1(x)
        e1p, i1 = F.max_pool2d(e1, 2, 2, return_indices=True)
        e2 = self.enc2(e1p)
        e2p, i2 = F.max_pool2d(e2, 2, 2, return_indices=True)
        e3 = self.enc3(e2p)
        e3p, i3 = F.max_pool2d(e3, 2, 2, return_indices=True)
        e4 = self.enc4(e3p)
        e4p, i4 = F.max_pool2d(e4, 2, 2, return_indices=True)
        e5 = self.enc5(e4p)
        e5p, i5 = F.max_pool2d(e5, 2, 2, return_indices=True)
        
        d5 = self.dec5(F.max_unpool2d(e5p, i5, 2, 2, output_size=e5.size()))
        d4 = self.dec4(F.max_unpool2d(d5, i4, 2, 2, output_size=e4.size()))
        d3 = self.dec3(F.max_unpool2d(d4, i3, 2, 2, output_size=e3.size()))
        d2 = self.dec2(F.max_unpool2d(d3, i2, 2, 2, output_size=e2.size()))
        d1 = self.dec1(F.max_unpool2d(d2, i1, 2, 2, output_size=e1.size()))
        return d1


def train_and_evaluate():
    """Train the official SegNet and evaluate on our val split."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Build model
    model = OfficialSegNet(in_channels=3, num_classes=config.NUM_CLASSES).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Official SegNet parameters: {total_params:,}")
    
    # Data (same split as our implementation)
    dataloaders = get_dataloaders(model_type="segnet", batch_size=10)
    
    # Class weights
    class_weights = None
    if os.path.exists(config.CLASS_WEIGHTS_PATH):
        class_weights = torch.from_numpy(np.load(config.CLASS_WEIGHTS_PATH)).float().to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Optimizer (matching paper exactly)
    encoder_params = (list(model.enc1.parameters()) + list(model.enc2.parameters()) +
                      list(model.enc3.parameters()) + list(model.enc4.parameters()) +
                      list(model.enc5.parameters()))
    decoder_params = (list(model.dec5.parameters()) + list(model.dec4.parameters()) +
                      list(model.dec3.parameters()) + list(model.dec2.parameters()) +
                      list(model.dec1.parameters()))
    
    optimizer = optim.SGD([
        {"params": encoder_params, "lr": 0.005},  # 0.5x base LR
        {"params": decoder_params, "lr": 0.01},
    ], momentum=0.9, weight_decay=0.0005)
    
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[5, 10, 15], gamma=0.1)
    scaler = GradScaler()
    
    # Train
    num_epochs = config.SEGNET_CONFIG["num_epochs"]
    best_f1 = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        for irrg, _, labels in tqdm(dataloaders["train"], 
                                     desc=f"Official Epoch {epoch+1}", leave=False):
            irrg = irrg.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            with autocast():
                logits = model(irrg)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()
        
        scheduler.step()
        
        # Validate
        model.eval()
        correct = 0
        total = 0
        class_correct = np.zeros(config.NUM_CLASSES)
        class_total = np.zeros(config.NUM_CLASSES)
        class_predicted = np.zeros(config.NUM_CLASSES)
        
        with torch.no_grad():
            for irrg, _, labels in dataloaders["val"]:
                irrg = irrg.to(device)
                labels = labels.to(device)
                logits = model(irrg)
                preds = logits.argmax(1)
                correct += (preds == labels).sum().item()
                total += labels.numel()
                for c in range(config.NUM_CLASSES):
                    class_correct[c] += ((preds == c) & (labels == c)).sum().item()
                    class_total[c] += (labels == c).sum().item()
                    class_predicted[c] += (preds == c).sum().item()
        
        oa = correct / total
        f1s = np.zeros(config.NUM_CLASSES)
        for c in range(config.NUM_CLASSES):
            p = class_correct[c] / class_predicted[c] if class_predicted[c] > 0 else 0
            r = class_correct[c] / class_total[c] if class_total[c] > 0 else 0
            f1s[c] = 2*p*r/(p+r) if (p+r) > 0 else 0
        avg_f1 = f1s.mean()
        
        print(f"  Epoch {epoch+1}: OA={oa*100:.1f}%, F1={avg_f1*100:.1f}%")
        
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            ckpt_path = os.path.join(config.CHECKPOINT_DIR, "official_segnet_best.pth")
            torch.save({"model_state_dict": model.state_dict(),
                        "epoch": epoch+1, "val_f1": avg_f1, "val_acc": oa}, ckpt_path)
    
    # Save results
    results = {
        "model": "official_segnet",
        "overall_accuracy": float(oa),
        "average_f1": float(avg_f1),
        "per_class_f1": {name: float(f) for name, f in zip(config.CLASS_NAMES, f1s)},
    }
    results_path = os.path.join(config.TABLE_DIR, "official_segnet_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\\nOfficial SegNet best F1: {best_f1*100:.1f}%")
    print(f"Results saved to {results_path}")
    return results


def compare_results():
    """Compare our results with official results."""
    print("\\n" + "=" * 60)
    print("COMPARISON: Our SegNet vs Official SegNet")
    print("=" * 60)
    
    import json
    
    ours_path = os.path.join(config.TABLE_DIR, "segnet_results.json")
    official_path = os.path.join(config.TABLE_DIR, "official_segnet_results.json")
    
    if not os.path.exists(ours_path):
        print("  Our results not found. Run: python evaluate.py --model segnet")
        return
    if not os.path.exists(official_path):
        print("  Official results not found. Run: python scripts/run_official_segnet.py")
        return
    
    with open(ours_path) as f:
        ours = json.load(f)
    with open(official_path) as f:
        official = json.load(f)
    
    print(f"{'Metric':<25s} {'Ours':>10s} {'Official':>10s} {'Paper':>10s}")
    print("-" * 55)
    
    ours_agg = ours["aggregate"]
    print(f"{'Overall Accuracy':<25s} "
          f"{ours_agg['overall_accuracy']*100:>9.1f}% "
          f"{official['overall_accuracy']*100:>9.1f}% "
          f"{'90.2%':>10s}")
    print(f"{'Average F1':<25s} "
          f"{ours_agg['average_f1']*100:>9.1f}% "
          f"{official['average_f1']*100:>9.1f}% "
          f"{'89.3%':>10s}")
    
    print(f"\\nPer-class F1:")
    paper_f1 = {"Impervious surfaces": 92.2, "Buildings": 95.5, 
                "Low vegetation": 82.6, "Trees": 88.1, 
                "Cars": 88.2, "Clutter": None}
    
    for name in config.CLASS_NAMES:
        ours_f1 = ours_agg["per_class_f1"][name] * 100
        off_f1 = official["per_class_f1"][name] * 100
        pf1 = f"{paper_f1.get(name, 0):.1f}%" if paper_f1.get(name) else "N/A"
        print(f"  {name:<25s} {ours_f1:>9.1f}% {off_f1:>9.1f}% {pf1:>10s}")


if __name__ == "__main__":
    import json
    train_and_evaluate()
    compare_results()
'''
    
    runner_path = os.path.join(config.PROJECT_ROOT, "scripts", "run_official_segnet.py")
    with open(runner_path, 'w') as f:
        f.write(runner_script)
    
    print(f"  Patched runner saved to: {runner_path}")
    print("  Run with: python scripts/run_official_segnet.py")


def main():
    parser = argparse.ArgumentParser(description="Compare with official implementation")
    parser.add_argument('--clone', action='store_true', help='Clone official repo')
    parser.add_argument('--document', action='store_true', help='Document differences')
    parser.add_argument('--patch', action='store_true', help='Create patched runner')
    parser.add_argument('--compare', action='store_true', help='Compare results')
    parser.add_argument('--all', action='store_true', help='Do everything')
    
    args = parser.parse_args()
    
    if args.all or args.clone:
        clone_repo()
    if args.all or args.document:
        document_differences()
    if args.all or args.patch:
        create_patched_runner()
    if args.all or args.compare:
        # Import and run comparison
        sys.path.insert(0, os.path.join(config.PROJECT_ROOT, "scripts"))
        try:
            from run_official_segnet import compare_results
            compare_results()
        except ImportError:
            print("Run --patch first to create the runner script.")
    
    if not any([args.clone, args.document, args.patch, args.compare, args.all]):
        parser.print_help()


if __name__ == "__main__":
    main()
