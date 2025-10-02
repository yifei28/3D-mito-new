"""
3D Morphology Analysis for Mitochondrial Networks

This module provides functions for true 3D volumetric analysis of mitochondria
from confocal z-stack images, including:
- 3D connected component labeling
- Volume and surface area calculations (accounting for anisotropic voxels)
- Shape metrics (sphericity, compactness)
- Batch processing with pandas DataFrame output

References:
- Marching cubes: Lorensen & Cline (1987) Computer Graphics
- 3D morphology: Lihavainen et al. (2017) PLoS Comput Biol
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any
from scipy import ndimage
from skimage import measure
import warnings
import logging
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)


def label_3d_mitochondria(
    binary_3d: np.ndarray,
    connectivity: int = 3,
    min_volume_voxels: int = 10
) -> Tuple[np.ndarray, int]:
    """
    Label connected components in 3D binary mitochondrial segmentation.

    Uses 26-connectivity (face + edge + corner neighbors) by default to properly
    capture tubular mitochondrial networks that may touch at corners.

    Parameters
    ----------
    binary_3d : np.ndarray
        Binary 3D array (Z, Y, X) where 1 = mitochondria, 0 = background
    connectivity : int, optional
        Connectivity type (1=face, 2=face+edge, 3=face+edge+corner), default=3
    min_volume_voxels : int, optional
        Minimum volume in voxels to keep (filters out noise), default=10

    Returns
    -------
    labeled : np.ndarray
        Integer-labeled array where each mitochondrion has unique ID (1, 2, 3, ...)
    num_mitochondria : int
        Number of distinct mitochondria found

    Examples
    --------
    >>> binary_stack = tifffile.imread("segmented.tif") > 0
    >>> labeled, count = label_3d_mitochondria(binary_stack, connectivity=3)
    >>> print(f"Found {count} mitochondria")
    """
    # Input validation
    logger.info(f"Labeling 3D mitochondria: shape={binary_3d.shape}, connectivity={connectivity}")

    # Handle 4D arrays (Z, Y, X, C) - convert to 3D
    if binary_3d.ndim == 4:
        logger.warning(f"4D array detected: shape={binary_3d.shape}. Assuming format (Z, Y, X, Channels)")

        # Check if last dimension is color channels (typically 1, 3, or 4)
        if binary_3d.shape[3] in [1, 3, 4]:
            # Take first channel or convert RGB to grayscale
            if binary_3d.shape[3] == 1:
                binary_3d = binary_3d[:, :, :, 0]
                logger.info(f"Extracted single channel: new shape={binary_3d.shape}")
            else:
                # Convert RGB to grayscale using standard weights
                if binary_3d.shape[3] == 3:
                    logger.info("Converting RGB to grayscale (0.299*R + 0.587*G + 0.114*B)")
                    binary_3d = (
                        0.299 * binary_3d[:, :, :, 0] +
                        0.587 * binary_3d[:, :, :, 1] +
                        0.114 * binary_3d[:, :, :, 2]
                    )
                elif binary_3d.shape[3] == 4:
                    logger.info("Converting RGBA to grayscale (ignoring alpha channel)")
                    binary_3d = (
                        0.299 * binary_3d[:, :, :, 0] +
                        0.587 * binary_3d[:, :, :, 1] +
                        0.114 * binary_3d[:, :, :, 2]
                    )
                logger.info(f"Grayscale conversion complete: new shape={binary_3d.shape}")
        else:
            logger.error(f"Unexpected 4D array: shape={binary_3d.shape}. Cannot determine channel dimension.")
            raise ValueError(f"Expected 3D array (Z, Y, X), got 4D array with shape {binary_3d.shape}. "
                           f"If this is a multi-channel image, ensure channels dimension is size 1, 3, or 4.")

    if binary_3d.ndim != 3:
        logger.error(f"Expected 3D array, got {binary_3d.ndim}D with shape {binary_3d.shape}")
        raise ValueError(f"Expected 3D array (Z, Y, X), got {binary_3d.ndim}D array with shape {binary_3d.shape}")

    # Ensure binary
    binary_3d = binary_3d.astype(bool)
    logger.debug(f"Binary voxels: {np.count_nonzero(binary_3d)} foreground, {binary_3d.size - np.count_nonzero(binary_3d)} background")

    # Define connectivity structure
    if connectivity == 1:
        # Face neighbors only (6-connectivity)
        structure = ndimage.generate_binary_structure(3, 1)
    elif connectivity == 2:
        # Face + edge neighbors (18-connectivity)
        structure = ndimage.generate_binary_structure(3, 2)
    elif connectivity == 3:
        # Face + edge + corner neighbors (26-connectivity) - RECOMMENDED
        structure = ndimage.generate_binary_structure(3, 3)
    else:
        raise ValueError(f"connectivity must be 1, 2, or 3, got {connectivity}")

    # Label connected components
    labeled, num_features = ndimage.label(binary_3d, structure=structure)
    logger.info(f"Initial labeling: {num_features} components found")

    # Filter small objects (noise)
    if min_volume_voxels > 0:
        component_sizes = np.bincount(labeled.ravel())
        small_components = component_sizes < min_volume_voxels
        small_components[0] = False  # Don't remove background

        num_removed = np.sum(small_components) - 1  # Exclude background
        remove_mask = small_components[labeled]
        labeled[remove_mask] = 0

        # Relabel to make sequential
        labeled, num_features = ndimage.label(labeled > 0, structure=structure)

        if num_removed > 0:
            logger.info(f"Filtered {num_removed} small objects (< {min_volume_voxels} voxels)")

    logger.info(f"Final: {num_features} mitochondria labeled")
    return labeled, num_features


def measure_3d_volume(
    binary_3d: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> float:
    """
    Calculate true 3D volume from binary mask accounting for anisotropic voxels.

    **CRITICAL:** Confocal microscopy typically has anisotropic voxels:
    - XY spacing: 0.1-0.2 μm/pixel (lateral resolution)
    - Z spacing: 0.2-0.5 μm/slice (axial resolution, 2-5× larger!)

    Failure to account for Z-spacing will drastically underestimate volume.

    Parameters
    ----------
    binary_3d : np.ndarray
        Binary 3D mask (Z, Y, X) for a single mitochondrion
    voxel_size : tuple of float, optional
        Voxel dimensions (z_spacing, y_spacing, x_spacing) in μm
        Default: (1.0, 1.0, 1.0) for isotropic voxels

    Returns
    -------
    volume : float
        Volume in cubic micrometers (μm³)

    Examples
    --------
    >>> # Typical confocal settings
    >>> volume = measure_3d_volume(binary_mask, voxel_size=(0.5, 0.2, 0.2))
    >>> print(f"Volume: {volume:.2f} μm³")
    """
    voxel_count = np.count_nonzero(binary_3d)
    voxel_volume = np.prod(voxel_size)  # z * y * x
    volume = voxel_count * voxel_volume
    logger.debug(f"Volume: {voxel_count} voxels × {voxel_volume:.6f} um^3/voxel = {volume:.2f} um^3")
    return volume


def measure_3d_surface_area(
    binary_3d: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    level: float = 0.5
) -> float:
    """
    Calculate 3D surface area using marching cubes algorithm.

    The marching cubes algorithm (Lorensen & Cline, 1987) is the gold standard
    for extracting isosurfaces from 3D volumetric data. It tessellates the
    surface into triangles, allowing accurate surface area calculation.

    Parameters
    ----------
    binary_3d : np.ndarray
        Binary 3D mask (Z, Y, X) for a single mitochondrion
    voxel_size : tuple of float, optional
        Voxel dimensions (z_spacing, y_spacing, x_spacing) in μm
    level : float, optional
        Isosurface threshold (0.5 for binary masks), default=0.5

    Returns
    -------
    surface_area : float
        Surface area in square micrometers (μm²)

    Notes
    -----
    - Returns 0.0 if marching cubes fails (e.g., object too small)
    - Requires at least 2×2×2 voxel object for meaningful surface extraction

    Examples
    --------
    >>> sa = measure_3d_surface_area(binary_mask, voxel_size=(0.5, 0.2, 0.2))
    >>> print(f"Surface area: {sa:.2f} μm²")
    """
    # Convert to float for marching cubes
    volume = binary_3d.astype(float)

    # Check minimum size
    if volume.sum() < 8:  # At least 2×2×2 voxels
        logger.warning(f"Object too small for marching cubes ({volume.sum()} voxels), returning 0.0")
        warnings.warn("Object too small for marching cubes, returning 0.0")
        return 0.0

    try:
        # Extract surface mesh
        logger.debug(f"Running marching cubes: shape={volume.shape}, spacing={voxel_size}")
        verts, faces, normals, values = measure.marching_cubes(
            volume,
            level=level,
            spacing=voxel_size,  # Critical for anisotropic voxels!
            allow_degenerate=False
        )
        logger.debug(f"Marching cubes result: {len(verts)} vertices, {len(faces)} faces")

        # Calculate surface area from triangular mesh
        surface_area = 0.0
        for face in faces:
            # Get vertices of triangle
            v0 = verts[face[0]]
            v1 = verts[face[1]]
            v2 = verts[face[2]]

            # Calculate triangle area using cross product
            edge1 = v1 - v0
            edge2 = v2 - v0
            cross_product = np.cross(edge1, edge2)
            triangle_area = 0.5 * np.linalg.norm(cross_product)
            surface_area += triangle_area

        logger.debug(f"Surface area: {surface_area:.2f} um^2")
        return surface_area

    except (ValueError, RuntimeError) as e:
        logger.error(f"Marching cubes failed: {e}, returning 0.0")
        warnings.warn(f"Marching cubes failed: {e}, returning 0.0")
        return 0.0


def calculate_sphericity(volume: float, surface_area: float) -> float:
    """
    Calculate sphericity: how close a 3D object is to a perfect sphere.

    Sphericity = (π^(1/3) × (6V)^(2/3)) / SA

    - Sphere: sphericity = 1.0 (maximum)
    - Cube: sphericity ≈ 0.806
    - Elongated tubule: sphericity → 0

    This is a normalized metric independent of object size.

    Parameters
    ----------
    volume : float
        Volume in μm³
    surface_area : float
        Surface area in μm²

    Returns
    -------
    sphericity : float
        Sphericity value in range (0, 1], where 1 = perfect sphere

    Examples
    --------
    >>> sphericity = calculate_sphericity(volume=4.19, surface_area=12.57)
    >>> print(f"Sphericity: {sphericity:.3f}")  # ~1.0 for sphere
    """
    if volume <= 0 or surface_area <= 0:
        return 0.0

    # Sphericity formula
    numerator = (np.pi ** (1/3)) * ((6 * volume) ** (2/3))
    sphericity = numerator / surface_area

    # Clamp to [0, 1] to handle numerical errors
    return min(max(sphericity, 0.0), 1.0)


def calculate_compactness(volume: float, surface_area: float) -> float:
    """
    Calculate compactness: volume-to-surface-area ratio.

    Compactness = Volume / Surface_Area

    - Larger values: more compact (sphere-like)
    - Smaller values: more elongated (tubule-like)

    Unlike sphericity, this metric has units (μm) and scales with object size.

    Parameters
    ----------
    volume : float
        Volume in μm³
    surface_area : float
        Surface area in μm²

    Returns
    -------
    compactness : float
        Volume-to-surface-area ratio in micrometers (μm)

    Examples
    --------
    >>> compactness = calculate_compactness(volume=100, surface_area=50)
    >>> print(f"Compactness: {compactness:.3f} μm")
    """
    if surface_area <= 0:
        return 0.0

    return volume / surface_area


def measure_3d_regionprops(
    labeled_3d: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_volume_um3: float = 0.1,
    calculate_surface_area: bool = True
) -> pd.DataFrame:
    """
    Batch processor: Extract 3D morphological properties for all labeled mitochondria.

    Logs progress for debugging.

    Returns a pandas DataFrame with one row per mitochondrion containing:
    - label: Mitochondrion ID
    - volume_um3: Volume in cubic micrometers
    - surface_area_um2: Surface area in square micrometers (if calculate_surface_area=True)
    - sphericity: Shape metric (0-1, 1=sphere) (if calculate_surface_area=True)
    - compactness: Volume/surface area ratio (μm) (if calculate_surface_area=True)
    - surface_to_volume_ratio: Surface area / volume (1/μm) (if calculate_surface_area=True)

    Parameters
    ----------
    labeled_3d : np.ndarray
        Integer-labeled 3D array from label_3d_mitochondria()
    voxel_size : tuple of float, optional
        Voxel dimensions (z_spacing, y_spacing, x_spacing) in μm
    min_volume_um3 : float, optional
        Minimum volume threshold in μm³ (filters out small debris), default=0.1

    Returns
    -------
    df : pd.DataFrame
        DataFrame with morphological properties for each mitochondrion

    Examples
    --------
    >>> labeled, count = label_3d_mitochondria(binary_stack)
    >>> props = measure_3d_regionprops(labeled, voxel_size=(0.5, 0.2, 0.2))
    >>> print(props.head())
    >>> print(f"Mean volume: {props['volume_um3'].mean():.2f} μm³")
    """
    labels = np.unique(labeled_3d)
    labels = labels[labels != 0]  # Remove background

    logger.info(f"Measuring 3D regionprops for {len(labels)} mitochondria (voxel_size={voxel_size}, min_volume={min_volume_um3} um^3)")

    results = []

    # Timing variables
    start_time = time.time()
    mask_extraction_time = 0.0
    volume_calc_time = 0.0
    surface_area_time = 0.0

    for idx, label_id in enumerate(labels):
        # Log progress every 10 objects (or every 100 if > 1000 objects)
        log_interval = 100 if len(labels) > 1000 else 10
        if idx % log_interval == 0:
            elapsed = time.time() - start_time
            avg_time = elapsed / max(idx, 1)
            remaining = avg_time * (len(labels) - idx)
            logger.info(f"Processing {idx+1}/{len(labels)} ({100*idx/len(labels):.1f}%) | Elapsed: {elapsed:.1f}s | ETA: {remaining:.1f}s")

        # Extract binary mask for this mitochondrion
        t0 = time.time()
        binary_mask = (labeled_3d == label_id)
        mask_extraction_time += time.time() - t0

        # Calculate volume
        t0 = time.time()
        volume = measure_3d_volume(binary_mask, voxel_size)
        volume_calc_time += time.time() - t0

        # Skip if below threshold
        if volume < min_volume_um3:
            logger.debug(f"Skipping mitochondrion {label_id}: volume {volume:.2f} um^3 < threshold {min_volume_um3} um^3")
            continue

        # Build result dict
        result = {
            'label': int(label_id),
            'volume_um3': volume
        }

        # Calculate surface area and shape metrics (slow - uses marching cubes)
        if calculate_surface_area:
            t0 = time.time()
            surface_area = measure_3d_surface_area(binary_mask, voxel_size)
            surface_area_time += time.time() - t0

            # Calculate shape metrics
            if surface_area > 0:
                sphericity = calculate_sphericity(volume, surface_area)
                compactness = calculate_compactness(volume, surface_area)
                surface_to_volume = surface_area / volume if volume > 0 else 0.0
            else:
                sphericity = 0.0
                compactness = 0.0
                surface_to_volume = 0.0

            result['surface_area_um2'] = surface_area
            result['sphericity'] = sphericity
            result['compactness'] = compactness
            result['surface_to_volume_ratio'] = surface_to_volume

        results.append(result)

    # Convert to DataFrame
    df = pd.DataFrame(results)

    # Timing summary
    total_time = time.time() - start_time
    logger.info(f"\n{'='*60}")
    logger.info(f"TIMING SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Total objects processed: {len(labels)}")
    logger.info(f"Total time: {total_time:.2f}s ({total_time/60:.2f} min)")
    logger.info(f"  - Mask extraction: {mask_extraction_time:.2f}s ({100*mask_extraction_time/total_time:.1f}%)")
    logger.info(f"  - Volume calculation: {volume_calc_time:.2f}s ({100*volume_calc_time/total_time:.1f}%)")
    if calculate_surface_area:
        logger.info(f"  - Surface area (marching cubes): {surface_area_time:.2f}s ({100*surface_area_time/total_time:.1f}%)")
        avg_surface_time = surface_area_time / len(df) if len(df) > 0 else 0
        logger.info(f"  - Avg time per surface area: {avg_surface_time:.3f}s")
    logger.info(f"Average time per mitochondrion: {total_time/len(labels):.3f}s")
    logger.info(f"{'='*60}\n")

    # Sort by label
    if len(df) > 0:
        df = df.sort_values('label').reset_index(drop=True)
        logger.info(f"Successfully measured {len(df)} mitochondria")
        logger.info(f"Volume range: {df['volume_um3'].min():.2f} - {df['volume_um3'].max():.2f} um^3")
        if 'sphericity' in df.columns:
            logger.info(f"Mean sphericity: {df['sphericity'].mean():.3f}")
    else:
        logger.warning("No mitochondria met the minimum volume threshold")

    return df
