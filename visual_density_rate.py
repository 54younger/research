import os
import glob
import numpy as np
import tifffile as tiff
import matplotlib.pyplot as plt
import cv2
from skimage.morphology import skeletonize
from tqdm.auto import tqdm

def load_instance_labels(tif_path):
    """
    Grayscale tif -> instance label:
      Background 0, different gray levels mapped to 1, 2, 3, ...
    """
    img = tiff.imread(tif_path)

    if img.ndim == 3:
        img = img.mean(axis=-1)

    img = img.astype(np.int32)
    vals = np.unique(img)
    vals = vals[vals > 0]

    label = np.zeros_like(img, dtype=np.int32)
    for i, v in enumerate(vals, start=1):
        label[img == v] = i

    return label
def density_skeleton(label, pixel_size=1.0, sigma=10.0):
    """
    For each instance:
      - skeletonize -> calculate length
      - Gaussian blur on skeleton
      - Normalize and multiply by length, so that the integral of each instance = length of the rod
    """
    H, W = label.shape
    density = np.zeros((H, W), dtype=np.float32)

    max_id = label.max()
    if max_id == 0:
        return density

    for idx in range(1, max_id + 1):
        mask = (label == idx)
        if not mask.any():
            continue

        skel = skeletonize(mask > 0)
        if not skel.any():
            continue

        length = skel.sum() * float(pixel_size)
        line = skel.astype(np.float32)

        if sigma and sigma > 0:
            line = cv2.GaussianBlur(line, ksize=(0, 0), sigmaX=sigma)

        s = line.sum()
        if s > 0:
            density += line * (length / s)

    return density
def build_density_timeseries_skeleton(folder, pattern="*.tif", pixel_size=1.0, skel_sigma=10.0):
    """
    Read time-series tif from folder, use density_skeleton to build (T,H,W) density volume.
    """
    paths = sorted(glob.glob(os.path.join(folder, pattern)))
    assert len(paths) > 0, "No tif files found"

    densities = []
    for p in tqdm(paths, desc=f"Processing {os.path.basename(folder)}"):
        label = load_instance_labels(p)
        dens = density_skeleton(label, pixel_size=pixel_size, sigma=skel_sigma)
        densities.append(dens)

    densities = np.stack(densities, axis=0)
    return densities, paths
def kymograph_along_axis2(densities, mode="mean"):
    """
    densities: (T,H,W)
    Compress along axis=2 (W) to get (T,H) spatiotemporal map.
    """
    if mode == "mean":
        kymo = densities.mean(axis=2)  # (T,H)
    elif mode == "sum":
        kymo = densities.sum(axis=2)
    else:
        raise ValueError("mode must be 'mean' or 'sum'")
    return kymo
def smooth_kymograph_mean(kymo, ksize_t=3, ksize_pos=3):
    """
    Apply 2D mean filter to (T,H) spatiotemporal map:
      ksize_t: window size in time direction
      ksize_pos: window size in channel direction
    """
    ksize = (ksize_t, ksize_pos)
    kymo_smooth = cv2.blur(kymo.astype(np.float32), ksize)
    return kymo_smooth
def show_kymograph(kymo, dt=1.0, pixel_size=1.0, figsize=(8, 5), title="Spatio-temporal density"):
    """
    kymo: (T,H)
    dt: time interval between adjacent frames
    pixel_size: physical length per pixel in channel direction (use 1.0 if physical unit is not concerned)
    """
    T, H = kymo.shape
    extent = [0, H * pixel_size, (T-1) * dt, 0]  # x: channel position, y: time (top to bottom)

    plt.figure(figsize=figsize)
    plt.imshow(kymo, cmap="hot", aspect="auto", extent=extent)
    plt.colorbar(label="Skeleton-based density")
    plt.xlabel("Position along channel")
    plt.ylabel("Time")
    plt.title(title)
    plt.show()

import matplotlib.colors as mcolors

def get_white_center_cmap():
    """
    Return a Blue-White-Red colormap centered at white,
    used for growth rate map so that 0 is displayed as pure white.
    """
    cdict = {
        'red':   [(0.0, 0.0, 0.0),
                  (0.5, 1.0, 1.0),
                  (1.0, 1.0, 1.0)],
        'green': [(0.0, 0.0, 0.0),
                  (0.5, 1.0, 1.0),
                  (1.0, 0.0, 0.0)],
        'blue':  [(0.0, 1.0, 1.0),
                  (0.5, 1.0, 1.0),
                  (1.0, 0.0, 0.0)]
    }
    return mcolors.LinearSegmentedColormap('BlueWhiteRed', segmentdata=cdict, N=256)
def kymograph_growth(kymo, dt=1.0):
    """
    Differentiate spatiotemporal map (T,H) along time axis:
        growth[t, h] = (kymo_smooth[t+1, h] - kymo_smooth[t, h]) / dt
    Return shape = (T-1, H)
    """
    growth = np.diff(kymo, axis=0) / float(dt)
    return growth


def show_kymograph_growth(growth, dt=1.0, pixel_size=1.0, figsize=(8,5)):
    """
    Visualize (T-1, H) growth rate spatiotemporal map
    """
    growth_smooth = smooth_kymograph_mean(growth, ksize_t=10, ksize_pos=10)
    Tm1, H = growth_smooth.shape
    extent = [0, H * pixel_size, (Tm1-1) * dt, 0]  # x=channel position, y=time

    plt.figure(figsize=figsize)

    # Automatic symmetric clipping for better color visualization
    vmax = np.percentile(np.abs(growth_smooth), 99)
    cmap = get_white_center_cmap()
    plt.imshow(growth_smooth, cmap=cmap, aspect="auto",
               vmin=-vmax, vmax=vmax, extent=extent)

    plt.colorbar(label="Growth rate (density change per unit time)")
    plt.xlabel("Position along channel")
    plt.ylabel("Time")
    plt.title("Spatio-temporal growth rate (axis=2)")
    plt.show()