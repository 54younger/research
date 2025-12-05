"""
density_infer_viz.py

- Predict test set density maps from a trained model
- Visualize several samples (raw, GT, pred)
- Stack predicted densities for the same Pos along time to generate spatiotemporal density maps & growth rate maps
"""

import os
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from density_data import DensityDataset, density_cache_path
from density_model_train import CSRNet, build_model
from visual_density_rate import (
    kymograph_along_axis2,
    kymograph_growth,
    show_kymograph,
    show_kymograph_growth,
)  # :contentReference[oaicite:1]{index=1}


# -----------------------
# 1. Load Model
# -----------------------

def load_trained_model(checkpoint_path: str, device=None):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    resize_to = ckpt.get("resize_to", None)

    model = CSRNet(in_ch=1)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, device, resize_to


# -----------------------
# 2. Visualize Test Samples
# -----------------------

@torch.no_grad()
def visualize_test_samples(
    model,
    device,
    test_loader,
    num_samples: int = 4,
):
    """
    Randomly sample a few samples from test_loader and plot 4 columns: raw / Binary / GT / pred.
    """
    all_batches = list(test_loader)
    idxs = np.random.choice(len(all_batches), size=min(num_samples, len(all_batches)), replace=False)

    for i, bidx in enumerate(idxs):
        batch = all_batches[bidx]
        
        # image is now Binary Mask (Input)
        binary_img = batch["image"].to(device)  # (1,1,H,W)
        # raw_image is Raw Image (For Viz)
        raw_img = batch["raw_image"].to(device) # (1,1,H,W)
        
        gt = batch["density"].to(device)
        pos_id = batch["pos_id"][0]
        frame_id = batch["frame_id"][0]

        pred = model(binary_img)

        raw_np = raw_img[0, 0].cpu().numpy()
        binary_np = binary_img[0, 0].cpu().numpy()
        gt_np = gt[0, 0].cpu().numpy()
        pred_np = pred[0, 0].cpu().numpy()

        plt.figure(figsize=(12, 3))
        plt.suptitle(f"{pos_id} frame {frame_id}")

        plt.subplot(1, 4, 1)
        plt.imshow(raw_np, cmap="gray")
        plt.title("Raw")
        plt.axis("off")
        
        plt.subplot(1, 4, 2)
        plt.imshow(binary_np, cmap="gray")
        plt.title("Binary Input")
        plt.axis("off")

        plt.subplot(1, 4, 3)
        plt.imshow(gt_np, cmap="jet")
        plt.title(f"GT density (sum={gt_np.sum():.1f})")
        plt.axis("off")

        plt.subplot(1, 4, 4)
        plt.imshow(pred_np, cmap="jet")
        plt.title(f"Pred density (sum={pred_np.sum():.1f})")
        plt.axis("off")

        plt.tight_layout()
        plt.show()


# -----------------------
# 3. Build Predicted Spatiotemporal Map and Visualize Growth Rate
# -----------------------

@torch.no_grad()
def build_predicted_timeseries(
    model,
    device,
    test_dataset: DensityDataset,
    cache_root: str,
    pixel_size: float = 1.0,
    dt: float = 1.0,
    sample_ratio: float = 1.0,
):
    """
    Collect predicted density -> (T,H,W) -> spatiotemporal map -> growth rate for each (pos_id) based on samples in test_dataset.
    Note: test_dataset is frame-level and does not guarantee a complete 0..119 sequence.
    We sort by frame_id.
    
    sample_ratio: 0.0 < ratio <= 1.0. If < 1.0, downsample (stride) for each pos.
    """

    # 1. Determine sample indices to process
    if sample_ratio < 1.0:
        pos_map = defaultdict(list)
        for idx, item in enumerate(test_dataset.samples):
            pos_map[item["pos_id"]].append((idx, item["frame_id"]))
        
        selected_indices = []
        for pos, items in pos_map.items():
            # Sort by frame_id to ensure uniform sampling
            items.sort(key=lambda x: x[1])
            sorted_idxs = [x[0] for x in items]
            
            step = int(1.0 / sample_ratio)
            if step < 1: step = 1
            
            selected_indices.extend(sorted_idxs[::step])
            
        selected_indices.sort()
        iter_indices = selected_indices
        print(f"Sampling enabled: ratio={sample_ratio}, processing {len(iter_indices)}/{len(test_dataset)} samples.")
    else:
        iter_indices = range(len(test_dataset))

    # Run prediction once and cache density_pred
    series_pred = defaultdict(list)  # key: pos_id, value: list(dict(frame_id, dens))

    for i in tqdm(iter_indices, desc="Inference"):
        # Use __getitem__ to get correctly preprocessed tensors
        sample = test_dataset[i]
        
        pos = sample["pos_id"]
        frame_id = sample["frame_id"]
        
        # Input is Binary Mask
        img = sample["image"].unsqueeze(0).to(device) # (1,1,H,W)
        
        pred = model(img)[0, 0].cpu().numpy()  # (H,W)
        gt_dens = sample["density"][0].numpy() # (H,W)

        series_pred[pos].append(
            dict(
                frame_id=frame_id,
                pred=pred,
                gt=gt_dens,
            )
        )

    # Construct (T,H,W) for each pos and visualize
    for pos, frames in series_pred.items():
        # Sort by frame_id (string numbers sort correctly)
        frames_sorted = sorted(frames, key=lambda x: x["frame_id"])

        dens_pred_list = [f["pred"] for f in frames_sorted]
        dens_gt_list = [f["gt"] for f in frames_sorted]

        densities_pred = np.stack(dens_pred_list, axis=0)  # (T,H,W)
        densities_gt = np.stack(dens_gt_list, axis=0)

        print(f"{pos}: predicted sequence shape = {densities_pred.shape}")

        # 1) Spatiotemporal density map
        kymo_pred = kymograph_along_axis2(densities_pred, mode="mean")
        kymo_gt = kymograph_along_axis2(densities_gt, mode="mean")

        print("  -> show GT and Pred density kymographs")
        show_kymograph(kymo_gt, dt=dt, pixel_size=pixel_size, title=f"{pos} GT density kymograph")
        show_kymograph(kymo_pred, dt=dt, pixel_size=pixel_size, title=f"{pos} Pred density kymograph")

        # 2) Growth rate spatiotemporal map
        growth_pred = kymograph_growth(kymo_pred, dt=dt)
        print("  -> show Predicted growth-rate kymograph")
        show_kymograph_growth(growth_pred, dt=dt, pixel_size=pixel_size)


def run_full_inference_and_kymograph(
    checkpoint_path: str,
    test_loader,
    test_dataset: DensityDataset,
    cache_root: str,
    pixel_size: float = 1.0,
    dt: float = 1.0,
    sample_ratio: float = 1.0,
):
    model, device, _ = load_trained_model(checkpoint_path)
    visualize_test_samples(model, device, test_loader, num_samples=4)
    build_predicted_timeseries(
        model,
        device,
        test_dataset=test_dataset,
        cache_root=cache_root,
        pixel_size=pixel_size,
        dt=dt,
        sample_ratio=sample_ratio,
    )


if __name__ == "__main__":
    # Example: Modify according to your own path and checkpoint
    CKPT = "checkpoints/density_csrnet_best.pth"
    from density_data import prepare_dataloaders

    RAW_ROOT = "data/REF_raw_data101_110"
    MASK_ROOT = "data/REF_masks101_110"
    CACHE_ROOT = "data/density_cache_REF"

    _, _, test_loader = prepare_dataloaders(
        raw_root=RAW_ROOT,
        mask_root=MASK_ROOT,
        cache_root=CACHE_ROOT,
        batch_size=4,
        resize_to=(256, 256),
    )
    test_dataset: DensityDataset = test_loader.dataset  # type: ignore

    run_full_inference_and_kymograph(
        checkpoint_path=CKPT,
        test_loader=test_loader,
        test_dataset=test_dataset,
        cache_root=CACHE_ROOT,
        pixel_size=1.0,
        dt=1.0,
        sample_ratio=0.2, # Sample 20% frames per folder
    )
