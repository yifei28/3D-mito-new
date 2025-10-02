"""
3D Mitochondrial Network Analysis Module

This module provides functions for analyzing mitochondrial network topology
using 3D skeleton-based metrics.

Implements requirements from 3D_ANALYSIS_COMPARISON.md:
- #10: 3D Skeleton Extraction
- #11: Total Skeleton Length
- #12: Number of Branches
- #13: Number of Branch Points (Junctions)

Author: MoDL Team
Date: 2025-01-XX
"""

import numpy as np
import pandas as pd
import logging
import time
from typing import Tuple, Dict, Any, Optional
from scipy import ndimage

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_3d_skeleton(binary_3d: np.ndarray) -> np.ndarray:
    """
    Extract 3D skeleton using Lee's method.

    Implements requirement #10 from 3D_ANALYSIS_COMPARISON.md (lines 46-48).

    Algorithm: T.-C. Lee et al., "Building skeleton models via 3-D medial
    surface/axis thinning algorithms" (1994)

    Parameters
    ----------
    binary_3d : np.ndarray
        Binary 3D array (Z, Y, X) or 4D array (Z, Y, X, C)

    Returns
    -------
    skeleton : np.ndarray
        Binary 3D skeleton (medial axis)

    Notes
    -----
    - Uses iterative thinning with 26-connectivity (3×3×3 neighborhood)
    - Preserves topology (connectivity)
    - Handles 4D RGB arrays by converting to 3D
    """
    from skimage.morphology import skeletonize

    # Handle 4D RGB arrays (convert to 3D)
    if binary_3d.ndim == 4:
        logger.warning(f"4D array detected: shape={binary_3d.shape}. Converting to 3D...")
        if binary_3d.shape[3] == 1:
            binary_3d = binary_3d[:, :, :, 0]
        elif binary_3d.shape[3] in [3, 4]:
            # RGB to grayscale (standard luminance weights)
            binary_3d = (0.299 * binary_3d[:, :, :, 0] +
                        0.587 * binary_3d[:, :, :, 1] +
                        0.114 * binary_3d[:, :, :, 2])
        else:
            raise ValueError(f"Unexpected channel count: {binary_3d.shape[3]}")
        logger.info(f"Converted to 3D: shape={binary_3d.shape}")

    # Ensure binary
    binary_3d = binary_3d.astype(bool)

    # Check if empty
    if not np.any(binary_3d):
        logger.warning("Empty input, returning empty skeleton")
        return np.zeros_like(binary_3d, dtype=bool)

    # Log volume before skeletonization
    volume_before = np.sum(binary_3d)
    logger.debug(f"Volume before skeletonization: {volume_before} voxels")

    # Skeletonize using Lee's method
    try:
        # Try newer API first (scikit-image >= 0.19)
        skeleton = skeletonize(binary_3d, method='lee')
    except TypeError:
        # Fallback for older versions
        try:
            from skimage.morphology import skeletonize_3d
            skeleton = skeletonize_3d(binary_3d)
            logger.warning("Using deprecated skeletonize_3d(). Consider upgrading scikit-image.")
        except ImportError:
            raise ImportError("Cannot import skeletonization function. Check scikit-image version.")

    # Log skeleton statistics
    skeleton_volume = np.sum(skeleton)
    reduction_ratio = skeleton_volume / volume_before if volume_before > 0 else 0
    logger.debug(f"Skeleton volume: {skeleton_volume} voxels ({reduction_ratio:.2%} of original)")

    return skeleton.astype(bool)


def measure_skeleton_length_3d(
    skeleton_3d: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> float:
    """
    Calculate total skeleton length accounting for anisotropic spacing.

    Implements requirement #11 from 3D_ANALYSIS_COMPARISON.md (lines 50-51).

    Algorithm:
    1. For each skeleton voxel, check 26-connectivity neighbors
    2. Count unique skeleton connections (avoid double-counting)
    3. Weight by Euclidean distance in real units (μm)

    Parameters
    ----------
    skeleton_3d : np.ndarray
        Binary 3D skeleton array
    voxel_size : tuple of float
        Voxel spacing (z_spacing, y_spacing, x_spacing) in μm

    Returns
    -------
    length : float
        Total skeleton length in μm

    Notes
    -----
    - Face neighbors: distance = 1 voxel unit
    - Edge neighbors: distance = √2 voxel units
    - Corner neighbors: distance = √3 voxel units
    - Anisotropic correction applied via voxel_size
    """
    if not np.any(skeleton_3d):
        logger.warning("Empty skeleton, returning length=0")
        return 0.0

    # Check if skeleton has enough voxels for Skan analysis
    num_skeleton_voxels = np.sum(skeleton_3d)
    if num_skeleton_voxels < 3:
        # Too small for graph-based analysis, use simple distance
        logger.debug(f"Skeleton too small ({num_skeleton_voxels} voxels), using manual method")
        return _measure_skeleton_length_manual(skeleton_3d, voxel_size)

    # Try using Skan library for accurate calculation (recommended)
    try:
        from skan import Skeleton, summarize

        # Create Skeleton object and analyze
        skeleton_obj = Skeleton(skeleton_3d, spacing=voxel_size)

        # Get branch summary
        branch_data = summarize(skeleton_obj)

        # Check if any branches were detected
        if len(branch_data) == 0:
            logger.debug("No branches detected by Skan, using manual method")
            return _measure_skeleton_length_manual(skeleton_3d, voxel_size)

        # Sum all branch distances to get total skeleton length
        if 'branch-distance' in branch_data.columns:
            total_length = branch_data['branch-distance'].sum()
        elif 'euclidean-distance' in branch_data.columns:
            total_length = branch_data['euclidean-distance'].sum()
        else:
            # Fallback: find any distance column
            dist_cols = [col for col in branch_data.columns if 'distance' in col.lower()]
            if dist_cols:
                total_length = branch_data[dist_cols[0]].sum()
            else:
                logger.debug("No distance column found in Skan output, using manual method")
                return _measure_skeleton_length_manual(skeleton_3d, voxel_size)

        logger.debug(f"Skeleton length (Skan): {total_length:.2f} μm")
        return float(total_length)

    except ImportError:
        logger.debug("Skan library not available, using manual calculation")
        # Fallback to manual method
        return _measure_skeleton_length_manual(skeleton_3d, voxel_size)
    except Exception as e:
        logger.debug(f"Skan calculation failed ({e}), falling back to manual method")
        return _measure_skeleton_length_manual(skeleton_3d, voxel_size)


def _measure_skeleton_length_manual(
    skeleton_3d: np.ndarray,
    voxel_size: Tuple[float, float, float]
) -> float:
    """
    Manual skeleton length calculation (fallback when Skan unavailable).

    Uses KD-tree for efficient neighbor finding and Euclidean distance weighting.
    """
    from scipy.spatial import cKDTree

    z_spacing, y_spacing, x_spacing = voxel_size

    # Get skeleton voxel coordinates
    skeleton_coords = np.argwhere(skeleton_3d)

    if len(skeleton_coords) == 0:
        return 0.0

    if len(skeleton_coords) == 1:
        # Single voxel, no length
        return 0.0

    # Create KD-tree for fast neighbor lookup
    tree = cKDTree(skeleton_coords)

    # Find all neighbors within distance √3 (corner neighbors)
    max_neighbor_dist = np.sqrt(3) + 0.1  # Small epsilon
    pairs = tree.query_pairs(r=max_neighbor_dist, output_type='ndarray')

    total_length = 0.0

    for i, j in pairs:
        coord_i = skeleton_coords[i]
        coord_j = skeleton_coords[j]

        # Calculate Euclidean distance in real units
        dz = (coord_i[0] - coord_j[0]) * z_spacing
        dy = (coord_i[1] - coord_j[1]) * y_spacing
        dx = (coord_i[2] - coord_j[2]) * x_spacing

        dist = np.sqrt(dz**2 + dy**2 + dx**2)

        # Each edge is counted once (query_pairs returns unique pairs)
        total_length += dist

    logger.debug(f"Skeleton length (manual): {total_length:.2f} μm ({len(skeleton_coords)} voxels, {len(pairs)} edges)")

    return float(total_length)


def detect_3d_branch_points(
    skeleton_3d: np.ndarray
) -> Tuple[np.ndarray, int, int]:
    """
    Detect branch points (junctions) and endpoints in 3D skeleton.

    Implements requirement #13 from 3D_ANALYSIS_COMPARISON.md (lines 56-57).

    Uses 26-connectivity: junction = skeleton voxel with ≥3 neighbors.

    Parameters
    ----------
    skeleton_3d : np.ndarray
        Binary 3D skeleton array

    Returns
    -------
    junction_coords : np.ndarray
        (N, 3) array of (z, y, x) coordinates of junctions
    num_junctions : int
        Number of branch points
    num_endpoints : int
        Number of endpoints (degree = 1)

    Notes
    -----
    - Junctions: Voxels with ≥3 neighbors (branch points)
    - Endpoints: Voxels with 1 neighbor (free ends)
    - Slabs: Voxels with 2 neighbors (intermediate points)
    """
    if not np.any(skeleton_3d):
        logger.warning("Empty skeleton, returning 0 branch points")
        return np.array([]).reshape(0, 3), 0, 0

    # Create 26-connectivity kernel (3×3×3 neighborhood)
    struct = ndimage.generate_binary_structure(3, 3)  # All True
    struct[1, 1, 1] = False  # Exclude center voxel

    # Count neighbors for each voxel
    neighbor_count = ndimage.convolve(
        skeleton_3d.astype(np.int32),
        struct.astype(np.int32),
        mode='constant',
        cval=0
    )

    # Classify voxels
    junctions = (neighbor_count >= 3) & skeleton_3d
    endpoints = (neighbor_count == 1) & skeleton_3d
    slabs = (neighbor_count == 2) & skeleton_3d

    # Get coordinates
    junction_coords = np.argwhere(junctions)
    num_junctions = len(junction_coords)
    num_endpoints = int(np.sum(endpoints))
    num_slabs = int(np.sum(slabs))

    logger.debug(f"Detected {num_junctions} junctions, {num_endpoints} endpoints, {num_slabs} slabs")

    return junction_coords, num_junctions, num_endpoints


def count_branches_3d(
    skeleton_3d: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> Tuple[int, Dict[str, Any]]:
    """
    Count number of branches in 3D skeleton.

    Implements requirement #12 from 3D_ANALYSIS_COMPARISON.md (lines 53-54).

    A branch is a skeleton segment connecting:
    - Junction ↔ Junction
    - Junction ↔ Endpoint
    - Endpoint ↔ Endpoint (isolated segment)

    Parameters
    ----------
    skeleton_3d : np.ndarray
        Binary 3D skeleton array
    voxel_size : tuple of float
        Voxel spacing for accurate branch length calculation

    Returns
    -------
    num_branches : int
        Number of branches
    branch_stats : dict
        Dictionary containing:
        - 'branch_lengths': array of branch lengths (μm)
        - 'mean_branch_length': mean length
        - 'median_branch_length': median length
        - 'std_branch_length': standard deviation

    Notes
    -----
    - Uses Skan library for accurate graph-based branch extraction
    - Fallback to approximate counting if Skan unavailable
    """
    if not np.any(skeleton_3d):
        return 0, {
            'branch_lengths': np.array([]),
            'mean_branch_length': 0.0,
            'median_branch_length': 0.0,
            'std_branch_length': 0.0
        }

    # Check if skeleton has enough voxels for Skan analysis
    num_skeleton_voxels = np.sum(skeleton_3d)
    if num_skeleton_voxels < 3:
        # Too small for graph-based analysis, use approximate method
        logger.debug(f"Skeleton too small ({num_skeleton_voxels} voxels), using approximate branch counting")
        _, num_junctions, num_endpoints = detect_3d_branch_points(skeleton_3d)
        num_branches = max(1, num_endpoints + num_junctions // 2)
        return num_branches, {
            'branch_lengths': np.array([]),
            'mean_branch_length': 0.0,
            'median_branch_length': 0.0,
            'std_branch_length': 0.0
        }

    # Try using Skan library (most accurate)
    try:
        from skan import Skeleton, summarize

        # Create Skeleton object and analyze
        skeleton_obj = Skeleton(skeleton_3d, spacing=voxel_size)

        # Get branch data
        branch_data = summarize(skeleton_obj)

        # Each row in branch_data is one branch
        num_branches = len(branch_data)

        # If no branches detected, use fallback
        if num_branches == 0:
            logger.debug("No branches detected by Skan, using approximate method")
            _, num_junctions, num_endpoints = detect_3d_branch_points(skeleton_3d)
            num_branches = max(1, num_endpoints + num_junctions // 2)
            return num_branches, {
                'branch_lengths': np.array([]),
                'mean_branch_length': 0.0,
                'median_branch_length': 0.0,
                'std_branch_length': 0.0
            }

        # Extract branch lengths (column name may vary by Skan version)
        if 'branch-distance' in branch_data.columns:
            branch_lengths = branch_data['branch-distance'].values
        elif 'euclidean-distance' in branch_data.columns:
            branch_lengths = branch_data['euclidean-distance'].values
        else:
            # Fallback: use any distance-related column
            length_cols = [col for col in branch_data.columns if 'distance' in col.lower() or 'length' in col.lower()]
            if length_cols:
                branch_lengths = branch_data[length_cols[0]].values
            else:
                branch_lengths = np.array([])

        branch_stats = {
            'branch_lengths': branch_lengths,
            'mean_branch_length': float(np.mean(branch_lengths)) if len(branch_lengths) > 0 else 0.0,
            'median_branch_length': float(np.median(branch_lengths)) if len(branch_lengths) > 0 else 0.0,
            'std_branch_length': float(np.std(branch_lengths)) if len(branch_lengths) > 0 else 0.0
        }

        logger.debug(f"Detected {num_branches} branches (Skan)")
        return num_branches, branch_stats

    except ImportError:
        logger.debug("Skan library not available, using approximate branch counting")
        # Fallback: approximate using junction/endpoint count
        _, num_junctions, num_endpoints = detect_3d_branch_points(skeleton_3d)

        # Rough approximation: branches ≈ endpoints + junctions
        # This is not accurate but better than nothing
        num_branches = max(1, num_endpoints + num_junctions // 2)

        branch_stats = {
            'branch_lengths': np.array([]),
            'mean_branch_length': 0.0,
            'median_branch_length': 0.0,
            'std_branch_length': 0.0
        }

        logger.debug(f"Detected ~{num_branches} branches (approximate)")
        return num_branches, branch_stats

    except Exception as e:
        logger.debug(f"Skan branch counting failed ({e}), using approximate method")
        # Fallback: approximate using junction/endpoint count
        _, num_junctions, num_endpoints = detect_3d_branch_points(skeleton_3d)
        num_branches = max(1, num_endpoints + num_junctions // 2)

        branch_stats = {
            'branch_lengths': np.array([]),
            'mean_branch_length': 0.0,
            'median_branch_length': 0.0,
            'std_branch_length': 0.0
        }

        logger.debug(f"Approximate branch count: {num_branches}")
        return num_branches, branch_stats


def calculate_connectivity_index(
    num_branch_points: int,
    num_mitochondria: int
) -> float:
    """
    Calculate connectivity index for network phenotyping.

    Implements requirement #16 from 3D_ANALYSIS_COMPARISON.md (lines 65-66).

    Connectivity_Index = Branch_Points / Total_Mitochondria

    Parameters
    ----------
    num_branch_points : int
        Total number of junctions across all mitochondria
    num_mitochondria : int
        Total number of mitochondria

    Returns
    -------
    connectivity_index : float
        Connectivity metric (0 = fragmented, >1 = networked)

    Interpretation
    --------------
    - 0: Fully fragmented (no junctions)
    - <0.5: Mostly isolated
    - 0.5-1.0: Moderately connected
    - >1.0: Highly networked (multiple junctions per mitochondrion)
    """
    if num_mitochondria == 0:
        return 0.0

    return float(num_branch_points) / float(num_mitochondria)


def calculate_fragmentation_index(
    is_isolated_flags: np.ndarray
) -> float:
    """
    Calculate fragmentation index for network phenotyping.

    Implements requirement #17 from 3D_ANALYSIS_COMPARISON.md (lines 67-68).

    Fragmentation_Index = Isolated_Count / Total_Count

    Parameters
    ----------
    is_isolated_flags : np.ndarray
        Boolean array indicating which mitochondria are isolated (no junctions)

    Returns
    -------
    fragmentation_index : float
        Fragmentation metric (0 = all networked, 1 = fully isolated)
    """
    if len(is_isolated_flags) == 0:
        return 0.0

    isolated_count = np.sum(is_isolated_flags)
    total_count = len(is_isolated_flags)

    return float(isolated_count) / float(total_count)


def analyze_network_3d(
    labeled_3d: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_volume_voxels: int = 10,
    min_skeleton_length_um: float = 0.0,
    calculate_branch_lengths: bool = True,
    calculate_branch_diameters: bool = False,
    calculate_connectivity_indices: bool = True
) -> pd.DataFrame:
    """
    Comprehensive 3D network analysis for all labeled mitochondria.

    Main entry function combining all network metrics.

    Parameters
    ----------
    labeled_3d : np.ndarray
        3D array with unique integer per mitochondrion (from labeling)
    voxel_size : tuple of float
        (z_spacing, y_spacing, x_spacing) in μm
    min_volume_voxels : int
        Skip mitochondria smaller than this (voxels)
    min_skeleton_length_um : float
        Skip mitochondria with skeleton shorter than this (μm)
    calculate_branch_lengths : bool
        Calculate branch length distribution (slower)
    calculate_branch_diameters : bool
        Calculate branch diameters using distance transform (slower)
    calculate_connectivity_indices : bool
        Calculate cell-level connectivity and fragmentation indices

    Returns
    -------
    df : pd.DataFrame
        DataFrame with columns:
        - label: mitochondrion ID
        - skeleton_length_um: total skeleton length
        - branch_count: number of branches
        - junction_count: number of branch points
        - endpoint_count: number of endpoints
        - is_isolated: boolean (no junctions)
        - mean_branch_length_um, median_branch_length_um, std_branch_length_um (if enabled)
        - connectivity_index (if enabled, same value for all rows)
        - fragmentation_index (if enabled, same value for all rows)
    """
    logger.info(f"=" * 80)
    logger.info(f"STARTING 3D NETWORK ANALYSIS")
    logger.info(f"=" * 80)
    logger.info(f"Input shape: {labeled_3d.shape}")
    logger.info(f"Voxel size: {voxel_size} μm (Z, Y, X)")
    logger.info(f"Min volume filter: {min_volume_voxels} voxels")
    logger.info(f"Min skeleton length filter: {min_skeleton_length_um} μm")
    logger.info(f"Calculate branch lengths: {calculate_branch_lengths}")
    logger.info(f"Calculate connectivity indices: {calculate_connectivity_indices}")

    start_time = time.time()

    # Get unique labels
    logger.info("Extracting unique labels...")
    labels = np.unique(labeled_3d)
    labels = labels[labels > 0]  # Exclude background

    logger.info(f"Found {len(labels)} labeled objects (excluding background)")

    if len(labels) == 0:
        logger.warning("No objects found in labeled volume")
        return pd.DataFrame()

    results = []
    skipped_volume = 0
    skipped_skeleton = 0

    # Timing tracking
    skeleton_times = []
    length_times = []
    junction_times = []
    branch_times = []

    # Progress tracking
    log_interval = 10 if len(labels) <= 100 else 100

    for idx, label_id in enumerate(labels):
        # Progress logging
        if idx % log_interval == 0 and idx > 0:
            elapsed = time.time() - start_time
            avg_time = elapsed / idx
            remaining = avg_time * (len(labels) - idx)

            # Calculate average times for each operation
            avg_skel = np.mean(skeleton_times) if skeleton_times else 0
            avg_len = np.mean(length_times) if length_times else 0
            avg_junc = np.mean(junction_times) if junction_times else 0
            avg_branch = np.mean(branch_times) if branch_times else 0

            logger.info(
                f"Progress: {idx}/{len(labels)} ({100*idx/len(labels):.1f}%) | "
                f"Elapsed: {elapsed:.1f}s | ETA: {remaining:.1f}s | "
                f"Avg times: skel={avg_skel:.3f}s, len={avg_len:.3f}s, junc={avg_junc:.3f}s, branch={avg_branch:.3f}s"
            )

        # Extract mitochondrion
        mask = (labeled_3d == label_id)

        # Check volume
        volume_voxels = np.sum(mask)
        if volume_voxels < min_volume_voxels:
            logger.debug(f"Label {label_id}: Skipped (volume {volume_voxels} < {min_volume_voxels} voxels)")
            skipped_volume += 1
            continue

        logger.debug(f"Label {label_id}: Processing (volume {volume_voxels} voxels)")

        # Extract skeleton
        try:
            t0 = time.time()
            skeleton = extract_3d_skeleton(mask)
            skeleton_time = time.time() - t0
            skeleton_times.append(skeleton_time)
            logger.debug(f"Label {label_id}: Skeletonization took {skeleton_time:.3f}s")
        except Exception as e:
            logger.error(f"Label {label_id}: Skeletonization FAILED - {type(e).__name__}: {e}")
            import traceback
            logger.debug(f"Traceback:\n{traceback.format_exc()}")
            continue

        # Check if skeleton is empty
        if not np.any(skeleton):
            logger.debug(f"Label {label_id}: Empty skeleton, recording as zero metrics")
            results.append({
                'label': int(label_id),
                'skeleton_length_um': 0.0,
                'junction_count': 0,
                'endpoint_count': 0,
                'branch_count': 0,
                'is_isolated': True,
                'mean_branch_length_um': 0.0,
                'median_branch_length_um': 0.0,
                'std_branch_length_um': 0.0
            })
            continue

        # Measure skeleton length
        try:
            t0 = time.time()
            skeleton_length = measure_skeleton_length_3d(skeleton, voxel_size)
            length_time = time.time() - t0
            length_times.append(length_time)
            logger.debug(f"Label {label_id}: Skeleton length = {skeleton_length:.2f} μm (took {length_time:.3f}s)")
        except Exception as e:
            logger.error(f"Label {label_id}: Skeleton length calculation FAILED - {type(e).__name__}: {e}")
            continue

        # Check minimum skeleton length
        if skeleton_length < min_skeleton_length_um:
            logger.debug(f"Label {label_id}: Skipped (skeleton length {skeleton_length:.2f} < {min_skeleton_length_um} μm)")
            skipped_skeleton += 1
            continue

        # Detect branch points and endpoints
        try:
            t0 = time.time()
            junction_coords, num_junctions, num_endpoints = detect_3d_branch_points(skeleton)
            junction_time = time.time() - t0
            junction_times.append(junction_time)
            logger.debug(f"Label {label_id}: Junctions={num_junctions}, Endpoints={num_endpoints} (took {junction_time:.3f}s)")
        except Exception as e:
            logger.error(f"Label {label_id}: Branch point detection FAILED - {type(e).__name__}: {e}")
            continue

        # Count branches
        try:
            if calculate_branch_lengths:
                t0 = time.time()
                num_branches, branch_stats = count_branches_3d(skeleton, voxel_size)
                branch_time = time.time() - t0
                branch_times.append(branch_time)
                logger.debug(f"Label {label_id}: Branches={num_branches} (took {branch_time:.3f}s)")
            else:
                # Quick approximation
                num_branches = num_endpoints + num_junctions
                branch_stats = {
                    'mean_branch_length': 0.0,
                    'median_branch_length': 0.0,
                    'std_branch_length': 0.0
                }
                logger.debug(f"Label {label_id}: Branches≈{num_branches} (approximation)")
        except Exception as e:
            logger.error(f"Label {label_id}: Branch counting FAILED - {type(e).__name__}: {e}")
            # Use approximation as fallback
            num_branches = num_endpoints + num_junctions
            branch_stats = {
                'mean_branch_length': 0.0,
                'median_branch_length': 0.0,
                'std_branch_length': 0.0
            }

        # Determine if isolated (no junctions)
        is_isolated = (num_junctions == 0)

        result_dict = {
            'label': int(label_id),
            'skeleton_length_um': float(skeleton_length),
            'junction_count': int(num_junctions),
            'endpoint_count': int(num_endpoints),
            'branch_count': int(num_branches),
            'is_isolated': bool(is_isolated),
            'mean_branch_length_um': float(branch_stats.get('mean_branch_length', 0.0)),
            'median_branch_length_um': float(branch_stats.get('median_branch_length', 0.0)),
            'std_branch_length_um': float(branch_stats.get('std_branch_length', 0.0))
        }

        results.append(result_dict)
        logger.debug(f"Label {label_id}: ✓ Complete")

    total_time = time.time() - start_time

    logger.info(f"=" * 80)
    logger.info(f"NETWORK ANALYSIS COMPLETE")
    logger.info(f"=" * 80)
    logger.info(f"Total objects processed: {len(labels)}")
    logger.info(f"Successfully analyzed: {len(results)}")
    logger.info(f"Skipped (volume filter): {skipped_volume}")
    logger.info(f"Skipped (skeleton length filter): {skipped_skeleton}")
    logger.info(f"Total time: {total_time:.1f}s ({total_time/60:.2f} min)")

    # Timing breakdown
    if skeleton_times:
        logger.info(f"Timing breakdown:")
        logger.info(f"  - Skeletonization: {np.sum(skeleton_times):.1f}s (avg {np.mean(skeleton_times):.3f}s per object)")
        if length_times:
            logger.info(f"  - Skeleton length: {np.sum(length_times):.1f}s (avg {np.mean(length_times):.3f}s per object)")
        if junction_times:
            logger.info(f"  - Junction detection: {np.sum(junction_times):.1f}s (avg {np.mean(junction_times):.3f}s per object)")
        if branch_times:
            logger.info(f"  - Branch counting: {np.sum(branch_times):.1f}s (avg {np.mean(branch_times):.3f}s per object)")

    if len(results) == 0:
        logger.warning("No mitochondria passed filtering criteria")
        return pd.DataFrame()

    # Create DataFrame
    logger.info("Creating results DataFrame...")
    df = pd.DataFrame(results)

    # Calculate cell-level indices if requested
    if calculate_connectivity_indices:
        logger.info("Calculating cell-level connectivity indices...")
        total_junctions = df['junction_count'].sum()
        total_mito = len(df)

        conn_idx = calculate_connectivity_index(total_junctions, total_mito)
        frag_idx = calculate_fragmentation_index(df['is_isolated'].values)

        # Add as columns (same value for all rows for easy export)
        df['connectivity_index'] = conn_idx
        df['fragmentation_index'] = frag_idx

        logger.info(f"Cell-level metrics:")
        logger.info(f"  - Connectivity Index: {conn_idx:.3f} ({'Fragmented' if conn_idx < 0.1 else 'Intermediate' if conn_idx < 0.5 else 'Networked'})")
        logger.info(f"  - Fragmentation Index: {frag_idx:.3f} ({frag_idx*100:.1f}% isolated)")

    logger.info(f"=" * 80)

    return df
