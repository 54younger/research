# Density Estimation & Spatiotemporal Analysis Pipeline

This project implements a deep learning-based pipeline for estimating object density from microscopy images (specifically using binary masks). It utilizes a **CSRNet** (Congested Scene Recognition Network) architecture to predict density maps and includes comprehensive tools for **spatiotemporal analysis** (Kymographs) and **growth rate visualization**.

## Key Features

*   **Binary Mask Input**: The model is trained on binary masks rather than raw phase-contrast images to focus on geometry and reduce noise.
*   **Skeleton-based Ground Truth**: Ground Truth (GT) density maps are generated using a skeletonization approach. The total "mass" of an object in the density map equals its skeleton length, making it a robust metric for rod-like structures.
*   **CSRNet Architecture**: Uses a dilated convolutional neural network to capture multi-scale context and generate high-quality density maps.
*   **Spatiotemporal Kymographs**: Converts time-series density maps into Space-Time plots (Kymographs) to visualize dynamics along a specific axis.
*   **Growth Rate Analysis**: Computes the temporal derivative of the density map to visualize growth rates (expansion/contraction) over time.
*   **Efficient Caching**: Precomputes and caches density maps to speed up training.

## Project Structure

*   **`density_data.py`**: Handles dataset creation, indexing, and data loading. It matches raw images with masks and precomputes/caches the GT density maps.
*   **`density_model_train.py`**: Defines the `CSRNet` model architecture and contains the training loop (including validation, checkpointing, and history plotting).
*   **`density_infer_viz.py`**: Handles inference on test data. It includes functions to visualize predictions and generate spatiotemporal kymographs from time-series data.
*   **`visual_density_rate.py`**: Contains core utility functions for:
    *   Converting instance masks to skeleton-based density maps.
    *   Generating and smoothing kymographs.
    *   Visualizing growth rates.
*   **`demo_density_pipeline.ipynb`**: A Jupyter Notebook demonstrating the complete workflow from data loading to training and final visualization.

## Requirements

*   Python 3.x
*   PyTorch
*   NumPy
*   Matplotlib
*   OpenCV (`opencv-python`)
*   scikit-image (`skimage`)
*   tifffile
*   tqdm

## Usage

### 1. Data Preparation
Ensure your data is organized with separate directories for Raw images and Masks. The pipeline expects a structure similar to:
```
data/
  ├── REF_raw_data/
  │   ├── Pos101/aphase/img_*.tif
  │   └── ...
  └── REF_masks/
      ├── Pos101/PreprocessedPhaseMasks/MASK_img_*.tif
      └── ...
```

### 2. Training
You can train the model using the provided notebook or by calling the training function directly.

```python
from density_data import prepare_dataloaders
from density_model_train import train_density_model

# 1. Prepare Data
train_loader, val_loader, test_loader = prepare_dataloaders(
    raw_root=["data/REF_raw_data..."],
    mask_root=["data/REF_masks..."],
    cache_root="data/density_cache",
    batch_size=4
)

# 2. Train Model
train_density_model(
    train_loader, val_loader, test_loader,
    out_dir="checkpoints",
    num_epochs=50
)
```

### 3. Inference & Visualization
To generate predictions and Kymographs:

```python
from density_infer_viz import run_full_inference_and_kymograph

run_full_inference_and_kymograph(
    checkpoint_path="checkpoints/density_csrnet_best.pth",
    test_loader=test_loader,
    test_dataset=test_loader.dataset,
    cache_root="data/density_cache",
    sample_ratio=0.2  # Optional: Downsample frames for faster processing
)
```

## Methodology

1.  **Preprocessing**: Binary masks are converted into "Density Maps". For each object instance, we extract its skeleton. The pixels along the skeleton are assigned values such that their sum equals the length of the skeleton. This is then smoothed with a Gaussian filter.
2.  **Model**: A CSRNet model takes the Binary Mask as input and regresses this Density Map.
3.  **Analysis**:
    *   **Density Kymograph**: Created by averaging the predicted density map along the width axis for every frame in a time series.
    *   **Growth Rate**: Calculated as the difference between consecutive rows (time steps) in the smoothed kymograph.
