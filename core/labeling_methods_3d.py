"""
Advanced 3D Labeling Methods for Dense Mitochondrial Networks

This module provides multiple segmentation strategies to handle dense, touching,
or overlapping mitochondrial networks where simple connected component analysis
may fail by merging multiple mitochondria into one object.

Available Methods:
1. Connected Components (default) - Fast, good for isolated objects
2. Watershed (distance transform) - Best for dense networks, separates touching objects
3. Morphological Opening - Breaks thin connections before labeling
4. H-minima Watershed - Robust to noise, reduces over-segmentation

References:
- Watershed: Vincent & Soille (1991) IEEE Trans PAMI
- Distance Transform: Borgefors (1986) CVGIP
"""

import numpy as np
import logging
import time
from typing import Tuple
from scipy import ndimage
from skimage import filters, segmentation, morphology, feature

# Configure logging
logger = logging.getLogger(__name__)


def label_connected_components(
    binary_3d: np.ndarray,
    connectivity: int = 3,
    min_volume_voxels: int = 10
) -> Tuple[np.ndarray, int]:
    """
    Standard connected component labeling (26-connectivity by default).

    Fast and simple, but merges touching mitochondria into single objects.
    Best for: Isolated, well-separated mitochondria.

    Parameters
    ----------
    binary_3d : np.ndarray
        Binary 3D array (Z, Y, X) where 1 = mitochondria, 0 = background
    connectivity : int
        Connectivity type (1=face, 2=face+edge, 3=face+edge+corner)
    min_volume_voxels : int
        Minimum volume in voxels to keep

    Returns
    -------
    labeled : np.ndarray
        Integer-labeled array
    num_objects : int
        Number of objects found
    """
    logger.info(f"Connected Components: connectivity={connectivity}, min_volume={min_volume_voxels}")

    # Handle 4D arrays (Z, Y, X, C) - convert to 3D
    if binary_3d.ndim == 4:
        logger.warning(f"4D array detected: shape={binary_3d.shape}. Converting to 3D...")
        if binary_3d.shape[3] == 1:
            binary_3d = binary_3d[:, :, :, 0]
        elif binary_3d.shape[3] in [3, 4]:
            # Convert RGB/RGBA to grayscale
            binary_3d = (
                0.299 * binary_3d[:, :, :, 0] +
                0.587 * binary_3d[:, :, :, 1] +
                0.114 * binary_3d[:, :, :, 2]
            )
        else:
            raise ValueError(f"Unexpected channel count: {binary_3d.shape[3]}")
        logger.info(f"Converted to 3D: shape={binary_3d.shape}")

    # Ensure binary
    binary_3d = binary_3d.astype(bool)

    # Define connectivity structure
    if connectivity == 1:
        structure = ndimage.generate_binary_structure(3, 1)  # 6-connectivity
    elif connectivity == 2:
        structure = ndimage.generate_binary_structure(3, 2)  # 18-connectivity
    else:
        structure = ndimage.generate_binary_structure(3, 3)  # 26-connectivity

    # Label
    labeled, num_features = ndimage.label(binary_3d, structure=structure)
    logger.info(f"Initial labeling: {num_features} components found")

    # Filter small objects
    if min_volume_voxels > 0:
        component_sizes = np.bincount(labeled.ravel())
        small_components = component_sizes < min_volume_voxels
        small_components[0] = False  # Don't remove background

        remove_mask = small_components[labeled]
        labeled[remove_mask] = 0

        # Relabel
        labeled, num_features = ndimage.label(labeled > 0, structure=structure)
        logger.info(f"After filtering: {num_features} components")

    return labeled, num_features


def label_watershed_distance(
    binary_3d: np.ndarray,
    min_distance: int = 5,
    min_volume_voxels: int = 10,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> Tuple[np.ndarray, int]:
    """
    Watershed segmentation using distance transform for marker generation.

    Separates touching mitochondria by treating distance transform as
    topography and "flooding" from local maxima (mitochondria centers).

    Best for: Dense networks with touching/overlapping mitochondria.

    Parameters
    ----------
    binary_3d : np.ndarray
        Binary 3D array (Z, Y, X) or 4D (Z, Y, X, C)
    min_distance : int
        Minimum distance between peaks (mitochondria centers), in voxels
        NOTE: This is in voxels, not physical units. For anisotropic data,
        this represents the minimum distance in the finest resolution dimension.
    min_volume_voxels : int
        Minimum volume in voxels to keep
    spacing : tuple of float, optional
        Voxel spacing (z, y, x) in physical units (e.g., micrometers)
        Used for proper distance calculation with anisotropic voxels

    Returns
    -------
    labeled : np.ndarray
        Integer-labeled array
    num_objects : int
        Number of objects found
    """
    logger.info(f"Watershed (Distance Transform): min_distance={min_distance} voxels, spacing={spacing}, min_volume={min_volume_voxels}")

    # Handle 4D arrays (Z, Y, X, C) - convert to 3D
    if binary_3d.ndim == 4:
        logger.warning(f"4D array detected: shape={binary_3d.shape}. Converting to 3D...")
        if binary_3d.shape[3] == 1:
            binary_3d = binary_3d[:, :, :, 0]
        elif binary_3d.shape[3] in [3, 4]:
            # Convert RGB/RGBA to grayscale
            binary_3d = (
                0.299 * binary_3d[:, :, :, 0] +
                0.587 * binary_3d[:, :, :, 1] +
                0.114 * binary_3d[:, :, :, 2]
            )
        else:
            raise ValueError(f"Unexpected channel count: {binary_3d.shape[3]}")
        logger.info(f"Converted to 3D: shape={binary_3d.shape}")

    # Ensure binary
    binary_3d = binary_3d.astype(bool)

    start_time = time.time()

    # Validate spacing matches array dimensions
    if len(spacing) != binary_3d.ndim:
        logger.warning(f"Spacing dimension mismatch: spacing={len(spacing)}D, array={binary_3d.ndim}D. Adjusting spacing...")
        if binary_3d.ndim == 2:
            # 2D image - use only XY spacing
            spacing = spacing[1:]  # (xy, xy)
        elif binary_3d.ndim == 3:
            # Already correct
            pass
        else:
            raise ValueError(f"Unsupported array dimensions: {binary_3d.ndim}D")

    # Step 1: Compute distance transform with anisotropic spacing
    logger.debug(f"Computing distance transform with spacing={spacing}...")
    t0 = time.time()
    distance = ndimage.distance_transform_edt(binary_3d, sampling=spacing)
    dt_time = time.time() - t0
    logger.debug(f"  Distance transform: {dt_time:.2f}s")

    # Step 2: Find local maxima (mitochondria centers)
    logger.debug("Finding local maxima...")
    t0 = time.time()
    # peak_local_max returns coordinates of peaks (n_peaks, n_dimensions)
    local_maxi_coords = feature.peak_local_max(
        distance,
        min_distance=min_distance,
        labels=binary_3d,
        exclude_border=False
    )

    # Convert coordinates to boolean mask for labeling
    local_maxi = np.zeros(distance.shape, dtype=bool)
    if len(local_maxi_coords) > 0:
        local_maxi[tuple(local_maxi_coords.T)] = True

    # Step 3: Label markers
    markers, num_markers = ndimage.label(local_maxi)
    peak_time = time.time() - t0
    logger.info(f"Found {num_markers} markers (seeds) in {peak_time:.2f}s")

    # Step 4: Apply watershed
    logger.debug("Applying watershed segmentation...")
    t0 = time.time()
    labeled = segmentation.watershed(-distance, markers, mask=binary_3d)
    watershed_time = time.time() - t0
    logger.debug(f"  Watershed: {watershed_time:.2f}s")

    num_objects = len(np.unique(labeled)) - 1  # Exclude background
    logger.info(f"Watershed complete: {num_objects} objects")

    # Filter small objects
    if min_volume_voxels > 0:
        t0 = time.time()
        labeled = _filter_small_objects(labeled, min_volume_voxels)
        num_objects = len(np.unique(labeled)) - 1
        filter_time = time.time() - t0
        logger.info(f"After filtering: {num_objects} objects ({filter_time:.2f}s)")

    total_time = time.time() - start_time
    logger.info(f"Total watershed labeling time: {total_time:.2f}s")

    return labeled, num_objects


def label_morphological_opening(
    binary_3d: np.ndarray,
    opening_radius: int = 2,
    connectivity: int = 3,
    min_volume_voxels: int = 10
) -> Tuple[np.ndarray, int]:
    """
    Morphological opening followed by connected component labeling.

    Breaks thin connections between mitochondria before labeling.
    Opening = erosion followed by dilation.

    Best for: Slightly touching mitochondria with thin connections.
    Warning: May disconnect valid tubular structures!

    Parameters
    ----------
    binary_3d : np.ndarray
        Binary 3D array (Z, Y, X)
    opening_radius : int
        Radius of spherical structuring element
    connectivity : int
        Connectivity for final labeling
    min_volume_voxels : int
        Minimum volume in voxels to keep

    Returns
    -------
    labeled : np.ndarray
        Integer-labeled array
    num_objects : int
        Number of objects found
    """
    logger.info(f"Morphological Opening: radius={opening_radius}, connectivity={connectivity}")

    # Handle 4D arrays (Z, Y, X, C) - convert to 3D
    if binary_3d.ndim == 4:
        logger.warning(f"4D array detected: shape={binary_3d.shape}. Converting to 3D...")
        if binary_3d.shape[3] == 1:
            binary_3d = binary_3d[:, :, :, 0]
        elif binary_3d.shape[3] in [3, 4]:
            binary_3d = (
                0.299 * binary_3d[:, :, :, 0] +
                0.587 * binary_3d[:, :, :, 1] +
                0.114 * binary_3d[:, :, :, 2]
            )
        else:
            raise ValueError(f"Unexpected channel count: {binary_3d.shape[3]}")
        logger.info(f"Converted to 3D: shape={binary_3d.shape}")

    # Ensure binary
    binary_3d = binary_3d.astype(bool)

    # Step 1: Apply morphological opening
    logger.debug("Applying morphological opening...")
    selem = morphology.ball(opening_radius)
    opened = morphology.binary_opening(binary_3d, selem)

    # Step 2: Label connected components
    if connectivity == 1:
        structure = ndimage.generate_binary_structure(3, 1)
    elif connectivity == 2:
        structure = ndimage.generate_binary_structure(3, 2)
    else:
        structure = ndimage.generate_binary_structure(3, 3)

    labeled, num_objects = ndimage.label(opened, structure=structure)
    logger.info(f"After opening: {num_objects} objects")

    # Filter small objects
    if min_volume_voxels > 0:
        labeled = _filter_small_objects(labeled, min_volume_voxels)
        num_objects = len(np.unique(labeled)) - 1
        logger.info(f"After filtering: {num_objects} objects")

    return labeled, num_objects


def label_watershed_hminima(
    binary_3d: np.ndarray,
    h_value: float = 0.3,
    min_volume_voxels: int = 10,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> Tuple[np.ndarray, int]:
    """
    Watershed segmentation with H-minima transform to reduce over-segmentation.

    Suppresses shallow local minima in the distance transform to prevent
    spurious splitting. More robust to noise than standard watershed.

    Best for: Noisy images with complex mitochondrial morphology.

    Parameters
    ----------
    binary_3d : np.ndarray
        Binary 3D array (Z, Y, X)
    h_value : float
        Height threshold for suppressing minima (0-1, relative to max distance)
    min_volume_voxels : int
        Minimum volume in voxels to keep
    spacing : tuple of float, optional
        Voxel spacing (z, y, x) in physical units

    Returns
    -------
    labeled : np.ndarray
        Integer-labeled array
    num_objects : int
        Number of objects found
    """
    logger.info(f"Watershed (H-minima): h={h_value}, spacing={spacing}, min_volume={min_volume_voxels}")

    # Handle 4D arrays (Z, Y, X, C) - convert to 3D
    if binary_3d.ndim == 4:
        logger.warning(f"4D array detected: shape={binary_3d.shape}. Converting to 3D...")
        if binary_3d.shape[3] == 1:
            binary_3d = binary_3d[:, :, :, 0]
        elif binary_3d.shape[3] in [3, 4]:
            binary_3d = (
                0.299 * binary_3d[:, :, :, 0] +
                0.587 * binary_3d[:, :, :, 1] +
                0.114 * binary_3d[:, :, :, 2]
            )
        else:
            raise ValueError(f"Unexpected channel count: {binary_3d.shape[3]}")
        logger.info(f"Converted to 3D: shape={binary_3d.shape}")

    # Ensure binary
    binary_3d = binary_3d.astype(bool)

    # Validate spacing matches array dimensions
    if len(spacing) != binary_3d.ndim:
        logger.warning(f"Spacing dimension mismatch: spacing={len(spacing)}D, array={binary_3d.ndim}D. Adjusting spacing...")
        if binary_3d.ndim == 2:
            spacing = spacing[1:]  # (xy, xy)
        elif binary_3d.ndim == 3:
            pass  # Already correct
        else:
            raise ValueError(f"Unsupported array dimensions: {binary_3d.ndim}D")

    # Step 1: Compute distance transform with anisotropic spacing
    logger.debug(f"Computing distance transform with spacing={spacing}...")
    distance = ndimage.distance_transform_edt(binary_3d, sampling=spacing)

    # Step 2: Apply H-minima transform
    logger.debug("Applying H-minima transform...")
    # Convert h_value to absolute scale
    h_absolute = h_value * distance.max()

    # H-minima: suppress shallow minima
    h_min = morphology.h_minima(-distance, h=h_absolute)

    # Step 3: Label markers from h-minima
    markers, num_markers = ndimage.label(h_min)
    logger.info(f"Found {num_markers} markers after H-minima")

    # Step 4: Apply watershed
    logger.debug("Applying watershed segmentation...")
    labeled = segmentation.watershed(-distance, markers, mask=binary_3d)

    num_objects = len(np.unique(labeled)) - 1
    logger.info(f"Watershed complete: {num_objects} objects")

    # Filter small objects
    if min_volume_voxels > 0:
        labeled = _filter_small_objects(labeled, min_volume_voxels)
        num_objects = len(np.unique(labeled)) - 1
        logger.info(f"After filtering: {num_objects} objects")

    return labeled, num_objects


def _filter_small_objects(labeled: np.ndarray, min_size: int) -> np.ndarray:
    """
    Remove labeled objects smaller than min_size voxels.

    Parameters
    ----------
    labeled : np.ndarray
        Integer-labeled array
    min_size : int
        Minimum object size in voxels

    Returns
    -------
    filtered : np.ndarray
        Filtered labeled array with sequential labels
    """
    component_sizes = np.bincount(labeled.ravel())
    small_components = component_sizes < min_size
    small_components[0] = False  # Keep background

    remove_mask = small_components[labeled]
    labeled[remove_mask] = 0

    # Relabel to make sequential
    unique_labels = np.unique(labeled)
    unique_labels = unique_labels[unique_labels != 0]

    filtered = np.zeros_like(labeled)
    for new_label, old_label in enumerate(unique_labels, start=1):
        filtered[labeled == old_label] = new_label

    return filtered


# Method registry for easy access
LABELING_METHODS = {
    'connected_components': {
        'name': 'Connected Components',
        'function': label_connected_components,
        'description': 'Standard 26-connectivity labeling (fast, simple)',
        'best_for': 'Isolated, well-separated mitochondria',
        'params': ['connectivity', 'min_volume_voxels']
    },
    'watershed_distance': {
        'name': 'Watershed (Distance Transform)',
        'function': label_watershed_distance,
        'description': 'Separates touching objects using distance transform',
        'best_for': 'Dense networks with touching mitochondria',
        'params': ['min_distance', 'min_volume_voxels']
    },
    'morphological_opening': {
        'name': 'Morphological Opening',
        'function': label_morphological_opening,
        'description': 'Breaks thin connections before labeling',
        'best_for': 'Slightly touching mitochondria',
        'params': ['opening_radius', 'connectivity', 'min_volume_voxels']
    },
    'watershed_hminima': {
        'name': 'Watershed (H-minima)',
        'function': label_watershed_hminima,
        'description': 'Robust watershed with noise suppression',
        'best_for': 'Noisy images with complex morphology',
        'params': ['h_value', 'min_volume_voxels']
    }
}
