"""
density_data.py

1. Scan dataset directories, build (raw image, mask) correspondence list
2. Precompute and cache density map GT (using visual_density_rate.density_skeleton)
3. Build PyTorch Dataset & DataLoader
"""

import os
import glob
import random
from typing import List, Dict, Tuple, Union

import numpy as np
import tifffile as tiff
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

from visual_density_rate import (
    load_instance_labels,
    density_skeleton,
)

# -----------------------
# 1. Build Index
# -----------------------

def build_frame_index(
    raw_root: str,
    mask_root: str,
    phase_subdir: str = "aphase",
    mask_subdir: str = "PreprocessedPhaseMasks",
) -> List[Dict]:
    """
    Build index for all frames based on the provided file structure.

    raw_root  Example: "data/REF_raw_data101_110"
    mask_root Example: "data/REF_masks101_110"

    Returns: list(dict)
      dict contains:
        - raw_path
        - mask_path
        - pos_id (e.g. "Pos101")
        - frame_id (e.g. "0000000000")
    """
    index = []

    if not os.path.exists(mask_root):
        print(f"Warning: mask_root {mask_root} does not exist.")
        return []

    pos_dirs = sorted(
        d for d in os.listdir(mask_root)
        if d.startswith("Pos") and os.path.isdir(os.path.join(mask_root, d))
    )

    for pos in pos_dirs:
        mask_dir = os.path.join(mask_root, pos, mask_subdir)
        raw_dir = os.path.join(raw_root, pos, phase_subdir)

        if not os.path.exists(mask_dir):
            continue

        mask_paths = sorted(glob.glob(os.path.join(mask_dir, "MASK_img_*.tif")))
        if len(mask_paths) == 0:
            continue

        for mpath in mask_paths:
            base = os.path.basename(mpath)  # e.g. MASK_img_0000000000.tif
            frame_id = base.replace("MASK_img_", "").replace(".tif", "")
            
            # Try matching .tif or .tiff
            raw_name_tif = f"img_{frame_id}.tif"
            raw_name_tiff = f"img_{frame_id}.tiff"
            
            raw_path_tif = os.path.join(raw_dir, raw_name_tif)
            raw_path_tiff = os.path.join(raw_dir, raw_name_tiff)

            if os.path.exists(raw_path_tif):
                raw_path = raw_path_tif
            elif os.path.exists(raw_path_tiff):
                raw_path = raw_path_tiff
            else:
                # Skip if raw not found
                continue

            index.append(
                dict(
                    raw_path=raw_path,
                    mask_path=mpath,
                    pos_id=pos,
                    frame_id=frame_id,
                )
            )

    if len(index) == 0:
        print(f"Warning: No raw/mask pairs found in {mask_root}")

    return index


# -----------------------
# 2. Precompute Density GT
# -----------------------

def precompute_density_gt(
    index: List[Dict],
    cache_root: str,
    pixel_size: float = 1.0,
    skel_sigma: float = 10.0,
    overwrite: bool = False,
):
    """
    Precompute density maps for all samples in index and save as .npy for fast loading during training.

    cache path rule:
      cache_root / pos_id / density_<frame_id>.npy
    """
    os.makedirs(cache_root, exist_ok=True)

    for item in tqdm(index, desc="Precomputing density GT"):
        pos = item["pos_id"]
        frame_id = item["frame_id"]
        mask_path = item["mask_path"]

        out_dir = os.path.join(cache_root, pos)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"density_{frame_id}.npy")

        if (not overwrite) and os.path.exists(out_path):
            continue

        label = load_instance_labels(mask_path)
        dens = density_skeleton(label, pixel_size=pixel_size, sigma=skel_sigma)
        np.save(out_path, dens.astype(np.float32))


def density_cache_path(cache_root: str, pos_id: str, frame_id: str) -> str:
    return os.path.join(cache_root, pos_id, f"density_{frame_id}.npy")


# -----------------------
# 3. Dataset & DataLoader
# -----------------------

class DensityDataset(Dataset):
    def __init__(
        self,
        samples: List[Dict],
        cache_root: str,
        resize_to: Tuple[int, int] = None,  # (H, W) optional
    ):
        self.samples = samples
        self.cache_root = cache_root
        self.resize_to = resize_to

    def __len__(self):
        return len(self.samples)

    def _load_raw(self, path: str) -> np.ndarray:
        img = tiff.imread(path)  # (H,W) or (H,W,C)
        if img.ndim == 3:
            img = img.mean(axis=-1)
        img = img.astype(np.float32)
        # Normalize to 0-1 (assuming 16bit)
        img /= (img.max() + 1e-6)
        return img

    def _load_density(self, pos_id: str, frame_id: str) -> np.ndarray:
        path = density_cache_path(self.cache_root, pos_id, frame_id)
        dens = np.load(path).astype(np.float32)
        return dens

    def __getitem__(self, idx):
        item = self.samples[idx]
        pos = item["pos_id"]
        frame_id = item["frame_id"]

        raw = self._load_raw(item["raw_path"])
        dens = self._load_density(pos, frame_id)
        
        # Load mask for binary input
        # If loading from cache and mask_path is missing, this will error.
        # But load_dataloaders_from_cache currently sets mask_path to None.
        # We need to fix load_dataloaders_from_cache or handle it here.
        # Since we need mask as input, load_dataloaders_from_cache must also find the mask.
        
        if item["mask_path"] and os.path.exists(item["mask_path"]):
            label = load_instance_labels(item["mask_path"])
            binary = (label > 0).astype(np.float32)
        else:
            # If no mask_path (e.g. pure prediction mode), we need a way to get binary.
            # Here we assume mask must exist (needed for training).
            # If load_dataloaders_from_cache, we need to modify it to find mask.
            # For simplicity, assume mask_path is always available, or we don't use load_dataloaders_from_cache (or fix it).
            # Let's fix load_dataloaders_from_cache first.
            binary = np.zeros_like(raw) # Placeholder if missing

        if self.resize_to is not None:
            import cv2

            H, W = self.resize_to
            raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
            dens = cv2.resize(dens, (W, H), interpolation=cv2.INTER_AREA)
            binary = cv2.resize(binary, (W, H), interpolation=cv2.INTER_NEAREST)

        # Input to model is now Binary Mask
        image_tensor = torch.from_numpy(binary).unsqueeze(0)   # (1,H,W)
        raw_tensor = torch.from_numpy(raw).unsqueeze(0)        # (1,H,W)
        dens_tensor = torch.from_numpy(dens).unsqueeze(0)      # (1,H,W)

        return dict(
            image=image_tensor,      # Model Input
            raw_image=raw_tensor,    # For Visualization
            density=dens_tensor,     # Target
            pos_id=pos,
            frame_id=frame_id,
        )


def split_index(
    index: List[Dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Simple random split by frame for train/val/test.
    If you need split by Pos, you can change to group by pos first then split.
    """
    rng = random.Random(seed)
    shuffled = index.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_samples = shuffled[:n_train]
    val_samples = shuffled[n_train : n_train + n_val]
    test_samples = shuffled[n_train + n_val :]

    return train_samples, val_samples, test_samples


def prepare_dataloaders(
    raw_root: Union[str, List[str]],
    mask_root: Union[str, List[str]],
    cache_root: str,
    batch_size: int = 4,
    resize_to: Tuple[int, int] = None,
    pixel_size: float = 1.0,
    skel_sigma: float = 10.0,
    num_workers: int = 4,
    phase_subdir: str = "aphase",
    mask_subdir: str = "PreprocessedPhaseMasks",
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    All-in-one:
      - build index (supports multiple roots)
      - precompute density GT
      - build train/val/test DataLoader
    """
    if isinstance(raw_root, str):
        raw_roots = [raw_root]
    else:
        raw_roots = raw_root

    if isinstance(mask_root, str):
        mask_roots = [mask_root]
    else:
        mask_roots = mask_root

    if len(raw_roots) != len(mask_roots):
        raise ValueError("raw_root and mask_root lists must have the same length.")

    index = []
    for r, m in zip(raw_roots, mask_roots):
        idx = build_frame_index(r, m, phase_subdir=phase_subdir, mask_subdir=mask_subdir)
        index.extend(idx)

    if len(index) == 0:
        raise RuntimeError("No data found in any of the provided roots.")

    precompute_density_gt(
        index,
        cache_root=cache_root,
        pixel_size=pixel_size,
        skel_sigma=skel_sigma,
        overwrite=False,
    )

    train_samples, val_samples, test_samples = split_index(index)

    train_ds = DensityDataset(train_samples, cache_root=cache_root, resize_to=resize_to)
    val_ds = DensityDataset(val_samples, cache_root=cache_root, resize_to=resize_to)
    test_ds = DensityDataset(test_samples, cache_root=cache_root, resize_to=resize_to)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


def load_dataloaders_from_cache(
    raw_root: Union[str, List[str]],
    mask_root: Union[str, List[str]], # Added mask_root
    cache_root: str,
    batch_size: int = 4,
    resize_to: Tuple[int, int] = None,
    num_workers: int = 4,
    phase_subdir: str = "aphase",
    mask_subdir: str = "PreprocessedPhaseMasks", # Added mask_subdir
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Load data directly from cache_root, skipping density map precomputation.
    But requires raw_root and mask_root to build input (binary mask) and visualization (raw image).
    """
    if isinstance(raw_root, str):
        raw_roots = [raw_root]
    else:
        raw_roots = raw_root

    if isinstance(mask_root, str):
        mask_roots = [mask_root]
    else:
        mask_roots = mask_root
        
    if len(raw_roots) != len(mask_roots):
        raise ValueError("raw_root and mask_root lists must have the same length.")

    # 1. Scan all pos folders under cache_root
    if not os.path.exists(cache_root):
        raise RuntimeError(f"Cache root {cache_root} does not exist.")

    pos_dirs = sorted(
        d for d in os.listdir(cache_root)
        if os.path.isdir(os.path.join(cache_root, d))
    )

    index = []
    
    for pos in tqdm(pos_dirs, desc="Scanning cache"):
        cache_pos_dir = os.path.join(cache_root, pos)
        density_files = sorted(glob.glob(os.path.join(cache_pos_dir, "density_*.npy")))
        
        if not density_files:
            continue

        # Find corresponding raw_root and mask_root
        found_idx = None
        for i, r in enumerate(raw_roots):
            if os.path.exists(os.path.join(r, pos)):
                found_idx = i
                break
        
        if found_idx is None:
            continue

        raw_root_found = raw_roots[found_idx]
        mask_root_found = mask_roots[found_idx]

        raw_dir = os.path.join(raw_root_found, pos, phase_subdir)
        mask_dir = os.path.join(mask_root_found, pos, mask_subdir)

        for dpath in density_files:
            # dpath: .../PosXXX/density_0000000000.npy
            base = os.path.basename(dpath)
            frame_id = base.replace("density_", "").replace(".npy", "")
            
            # Find raw image
            raw_name_tif = f"img_{frame_id}.tif"
            raw_name_tiff = f"img_{frame_id}.tiff"
            
            raw_path_tif = os.path.join(raw_dir, raw_name_tif)
            raw_path_tiff = os.path.join(raw_dir, raw_name_tiff)

            if os.path.exists(raw_path_tif):
                raw_path = raw_path_tif
            elif os.path.exists(raw_path_tiff):
                raw_path = raw_path_tiff
            else:
                continue
                
            # Find mask image
            mask_path = os.path.join(mask_dir, f"MASK_img_{frame_id}.tif")
            if not os.path.exists(mask_path):
                # If mask not found, cannot generate binary input
                continue

            index.append(
                dict(
                    raw_path=raw_path,
                    mask_path=mask_path, 
                    pos_id=pos,
                    frame_id=frame_id,
                )
            )

    if len(index) == 0:
        raise RuntimeError("No matched raw/density pairs found.")

    # 2. Split dataset
    train_samples, val_samples, test_samples = split_index(index)

    # 3. Build DataLoader
    train_ds = DensityDataset(train_samples, cache_root=cache_root, resize_to=resize_to)
    val_ds = DensityDataset(val_samples, cache_root=cache_root, resize_to=resize_to)
    test_ds = DensityDataset(test_samples, cache_root=cache_root, resize_to=resize_to)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


def inspect_dataset_samples(
    dataset: Dataset,
    num_samples: int = 3,
    random_seed: int = None
):
    """
    Randomly sample from Dataset and visualize Raw Image, Binary Mask and Density Map.
    Used to check if data loading is correct.
    """
    if random_seed is not None:
        random.seed(random_seed)
        
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    
    for i, idx in enumerate(indices):
        sample = dataset[idx]
        
        # Tensor (1, H, W) -> Numpy (H, W)
        binary = sample["image"][0].numpy()
        raw = sample["raw_image"][0].numpy()
        dens = sample["density"][0].numpy()
        
        pos = sample["pos_id"]
        fid = sample["frame_id"]
        
        plt.figure(figsize=(12, 4))
        plt.suptitle(f"Sample {i}: {pos} / Frame {fid}")
        
        plt.subplot(1, 3, 1)
        plt.imshow(raw, cmap="gray")
        plt.title("Raw Image")
        plt.axis("off")
        
        plt.subplot(1, 3, 2)
        plt.imshow(binary, cmap="gray")
        plt.title("Binary Input")
        plt.axis("off")
        
        plt.subplot(1, 3, 3)
        plt.imshow(dens, cmap="jet")
        plt.title(f"Density Map (Sum={dens.sum():.2f})")
        plt.axis("off")
        
        plt.tight_layout()
        plt.show()
