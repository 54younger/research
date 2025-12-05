"""
density_model_train.py

- Define a CSRNet-style density regression network
- Provide train_density_model() training interface
"""

import os
from typing import Dict, List, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from density_data import prepare_dataloaders

# -----------------------
# 1. Model Definition: CSRNet (Congested Scene Recognition Network)
# -----------------------

class CSRNet(nn.Module):
    def __init__(self, in_ch=1):
        super(CSRNet, self).__init__()
        # Frontend (VGG-16 style, 1/8 downsampling)
        self.frontend = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
        )
        # Backend (Dilated Convolutions, maintain resolution)
        self.backend = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
        )
        self.output_layer = nn.Conv2d(64, 1, 1)
        
        self._initialize_weights()

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        # Upsample to original size (x8)
        x = F.interpolate(x, scale_factor=8, mode='bilinear', align_corners=False)
        # Density must be non-negative
        return torch.relu(x)
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


def build_model(device=None):
    model = CSRNet(in_ch=1)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, device


# -----------------------
# 2. Training Loop
# -----------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer,
    device,
    loss_fn,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_count_mae = 0.0
    n_samples = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for batch in pbar:
        # Input is now Binary Mask
        mask = batch["image"].to(device)
        gt = batch["density"].to(device)

        pred = model(mask)
        loss = loss_fn(pred, gt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Calculate count MAE
        pred_cnt = pred.sum(dim=[1, 2, 3])
        gt_cnt = gt.sum(dim=[1, 2, 3])
        count_mae = torch.abs(pred_cnt - gt_cnt).mean().item()

        bs = mask.size(0)
        total_loss += loss.item() * bs
        total_count_mae += count_mae * bs
        n_samples += bs
        
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "mae": f"{count_mae:.2f}"})

    return dict(
        loss=total_loss / n_samples,
        count_mae=total_count_mae / n_samples,
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device,
    loss_fn,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_count_mae = 0.0
    n_samples = 0

    pbar = tqdm(loader, desc="Eval", leave=False)
    for batch in pbar:
        # Input is now Binary Mask
        mask = batch["image"].to(device)
        gt = batch["density"].to(device)

        pred = model(mask)
        loss = loss_fn(pred, gt)

        pred_cnt = pred.sum(dim=[1, 2, 3])
        gt_cnt = gt.sum(dim=[1, 2, 3])
        count_mae = torch.abs(pred_cnt - gt_cnt).mean().item()

        bs = mask.size(0)
        total_loss += loss.item() * bs
        total_count_mae += count_mae * bs
        n_samples += bs
        
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "mae": f"{count_mae:.2f}"})

    return dict(
        loss=total_loss / n_samples,
        count_mae=total_count_mae / n_samples,
    )


def plot_history(history: List[Dict[str, float]], save_path: str = None):
    epochs = range(1, len(history) + 1)
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_mae = [h["train_mae"] for h in history]
    val_mae = [h["val_mae"] for h in history]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, label="train")
    plt.plot(epochs, val_loss, label="val")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.legend()
    plt.title("Density MSE")

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_mae, label="train")
    plt.plot(epochs, val_mae, label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Count MAE")
    plt.legend()
    plt.title("Count error")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200)
    plt.show()


def train_density_model(
    train_loader,
    val_loader,
    test_loader,
    out_dir: str = "checkpoints",
    resize_to=(256, 256),
    num_epochs: int = 20,
    lr: float = 1e-5, # CSRNet usually requires a smaller learning rate
):
    os.makedirs(out_dir, exist_ok=True)

    model, device = build_model()
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    loss_fn = nn.MSELoss()

    history = []
    best_val_loss = float("inf")
    best_path = os.path.join(out_dir, "density_csrnet_best.pth")

    for epoch in range(1, num_epochs + 1):
        train_stats = train_one_epoch(model, train_loader, optimizer, device, loss_fn)
        val_stats = evaluate(model, val_loader, device, loss_fn)
        
        # Update learning rate
        scheduler.step(val_stats["loss"])

        history.append(
            dict(
                train_loss=train_stats["loss"],
                val_loss=val_stats["loss"],
                train_mae=train_stats["count_mae"],
                val_mae=val_stats["count_mae"],
            )
        )

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_stats['loss']:.6f}, val_loss={val_stats['loss']:.6f}, "
            f"train_MAE={train_stats['count_mae']:.3f}, val_MAE={val_stats['count_mae']:.3f}"
        )

        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "resize_to": resize_to,
                },
                best_path,
            )
            print(f"  -> new best model saved to {best_path}")

    plot_history(history, save_path=os.path.join(out_dir, "training_curve.png"))

    return best_path, test_loader


if __name__ == "__main__":
    # Example: Modify the following paths according to your setup
    RAW_ROOT = "data/REF_raw_data101_110"
    MASK_ROOT = "data/REF_masks101_110"
    CACHE_ROOT = "data/density_cache_REF"

    # 1. Prepare DataLoaders
    train_loader, val_loader, test_loader = prepare_dataloaders(
        raw_root=RAW_ROOT,
        mask_root=MASK_ROOT,
        cache_root=CACHE_ROOT,
        batch_size=4,
        resize_to=(256, 256)
    )

    # 2. Train
    train_density_model(
        train_loader,
        val_loader,
        test_loader,
        out_dir="checkpoints_test",
        resize_to=(256, 256),
        num_epochs=2
    )
