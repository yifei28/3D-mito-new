# Implementation Plan: Core 3D Morphology Analysis for MoDL

## Overview

This document outlines the detailed implementation plan for adding true 3D morphological analysis capabilities to MoDL, based on scikit-image and scipy.ndimage documentation.

---

## Phase 1: Core 3D Morphology Module (Week 1-3)

### Module Structure

Create new file: `core/morphology_3d.py`

```
core/
├── segmentation.py (existing)
├── morphology_3d.py (new)
│   ├── label_3d_mitochondria()
│   ├── measure_3d_volume()
│   ├── measure_3d_surface_area()
│   ├── calculate_sphericity()
│   ├── calculate_compactness()
│   ├── calculate_ellipticity_3d()
│   └── measure_3d_regionprops()
└── visualization_3d.py (new)
    ├── visualize_labeled_mitochondria_plotly()
    ├── visualize_labeled_mitochondria_pyvista()
    ├── create_mesh_from_labels()
    └── export_interactive_html()
```

---

## Implementation Details

### 1. 3D Connected Component Labeling

**Function:** `label_3d_mitochondria()`

**Based on Context7 documentation:**
- Use `scipy.ndimage.label()` with 3D connectivity
- Support multiple connectivity options (6, 18, 26-connectivity)

**Implementation:**

```python
import numpy as np
from scipy import ndimage
from typing import Tuple, Optional

def label_3d_mitochondria(
    binary_3d: np.ndarray,
    connectivity: int = 3,
    background: int = 0
) -> Tuple[np.ndarray, int]:
    """
    Label connected components in 3D binary volume.

    Parameters
    ----------
    binary_3d : np.ndarray
        Binary 3D array (Z, Y, X) where mitochondria are 1, background is 0
    connectivity : int, default=3
        Connectivity type:
        - 1: Face neighbors only (6-connectivity)
        - 2: Face + edge neighbors (18-connectivity)
        - 3: Face + edge + corner neighbors (26-connectivity) [RECOMMENDED]
    background : int, default=0
        Value to consider as background

    Returns
    -------
    labeled_3d : np.ndarray
        Array with unique integer label per mitochondrion
    num_mitochondria : int
        Total number of labeled mitochondria

    Notes
    -----
    Uses scipy.ndimage.label() with binary structure generated from
    scipy.ndimage.generate_binary_structure() for specified connectivity.

    References
    ----------
    - scipy.ndimage.label documentation
    - Paper #3 (Mito Hacker): Recommends 26-connectivity for biological structures

    Examples
    --------
    >>> binary_stack = np.zeros((10, 100, 100), dtype=bool)
    >>> binary_stack[2:5, 20:40, 30:50] = True  # One mitochondrion
    >>> labeled, count = label_3d_mitochondria(binary_stack)
    >>> print(f"Found {count} mitochondria")
    Found 1 mitochondria
    """
    # Generate binary structure for specified connectivity
    structure = ndimage.generate_binary_structure(rank=3, connectivity=connectivity)

    # Label connected components
    labeled_3d, num_features = ndimage.label(binary_3d, structure=structure)

    # Remove background if labeled
    if background == 0:
        num_mitochondria = num_features
    else:
        num_mitochondria = num_features - 1

    return labeled_3d, num_mitochondria
```

**Key insights from Context7:**
- `scipy.ndimage.label()` accepts custom structuring elements
- `generate_binary_structure(rank=3, connectivity=3)` creates 26-connectivity for 3D
- Returns labeled array + count

---

### 2. 3D Volume Calculation

**Function:** `measure_3d_volume()`

**Implementation:**

```python
def measure_3d_volume(
    binary_3d: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> float:
    """
    Calculate true 3D volume from binary mask.

    Parameters
    ----------
    binary_3d : np.ndarray
        Binary 3D array (Z, Y, X)
    voxel_size : tuple of float, default=(1.0, 1.0, 1.0)
        Physical size of each voxel (z_spacing, y_spacing, x_spacing) in μm

    Returns
    -------
    volume : float
        Volume in μm³

    Notes
    -----
    **CRITICAL:** Confocal microscopy typically has anisotropic voxels:
    - XY spacing: 0.1-0.2 μm/pixel
    - Z spacing: 0.2-0.5 μm/slice (2-5× larger!)

    Must account for this or volume will be WRONG.

    Formula:
        volume = voxel_count × (z_spacing × y_spacing × x_spacing)

    Examples
    --------
    >>> # Isotropic voxels (1 μm each dimension)
    >>> sphere = create_sphere_3d(radius=5, voxel_size=(1,1,1))
    >>> vol = measure_3d_volume(sphere, voxel_size=(1,1,1))
    >>> expected_vol = (4/3) * np.pi * 5**3  # ~523.6 μm³
    >>> np.isclose(vol, expected_vol, rtol=0.05)
    True

    >>> # Anisotropic voxels (typical confocal)
    >>> vol_aniso = measure_3d_volume(sphere, voxel_size=(0.5, 0.2, 0.2))
    >>> vol_aniso != vol  # Different due to anisotropy
    True
    """
    # Count non-zero voxels
    voxel_count = np.count_nonzero(binary_3d)

    # Calculate single voxel volume
    voxel_volume = np.prod(voxel_size)

    # Total volume
    volume = voxel_count * voxel_volume

    return volume
```

---

### 3. 3D Surface Area using Marching Cubes

**Function:** `measure_3d_surface_area()`

**Based on Context7 documentation:**
- Use `skimage.measure.marching_cubes()` for 3D surface extraction
- This is THE standard method for 3D surface area

**Implementation:**

```python
from skimage import measure

def measure_3d_surface_area(
    binary_3d: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    level: float = 0.5
) -> float:
    """
    Calculate 3D surface area using marching cubes algorithm.

    Parameters
    ----------
    binary_3d : np.ndarray
        Binary 3D array (Z, Y, X)
    voxel_size : tuple of float, default=(1.0, 1.0, 1.0)
        Physical size of each voxel (z_spacing, y_spacing, x_spacing) in μm
    level : float, default=0.5
        Isosurface level for marching cubes (0.5 for binary masks)

    Returns
    -------
    surface_area : float
        Surface area in μm²

    Notes
    -----
    Marching cubes (Lorensen & Cline, 1987) is the gold standard for
    extracting triangular mesh surfaces from 3D volumetric data.

    The algorithm:
    1. Divides 3D space into cubes
    2. Determines which edges intersect the isosurface
    3. Generates triangular mesh
    4. Calculates surface area from triangle areas

    **Advantages over summing 2D perimeters:**
    - Accounts for true 3D surface topology
    - More accurate for complex shapes
    - Handles overhangs and cavities correctly

    References
    ----------
    - Lorensen, W. E., & Cline, H. E. (1987). Marching cubes.
    - Paper #3 (Mito Hacker): Uses marching cubes for surface area

    Examples
    --------
    >>> # Perfect sphere (analytical solution for validation)
    >>> sphere = create_sphere_3d(radius=10, voxel_size=(1,1,1))
    >>> sa = measure_3d_surface_area(sphere, voxel_size=(1,1,1))
    >>> expected_sa = 4 * np.pi * 10**2  # 1256.6 μm²
    >>> np.isclose(sa, expected_sa, rtol=0.1)  # Within 10%
    True
    """
    # Convert to float for marching cubes
    volume = binary_3d.astype(float)

    # Apply spacing for anisotropic voxels
    spacing = voxel_size  # (z, y, x)

    try:
        # Extract surface mesh using marching cubes
        # Returns: vertices, faces, normals, values
        verts, faces, normals, values = measure.marching_cubes(
            volume,
            level=level,
            spacing=spacing,
            allow_degenerate=False
        )

        # Calculate surface area from mesh triangles
        # Each face is a triangle defined by 3 vertex indices
        surface_area = 0.0

        for face in faces:
            # Get triangle vertices
            v0, v1, v2 = verts[face[0]], verts[face[1]], verts[face[2]]

            # Calculate triangle area using cross product
            # Area = 0.5 * ||cross(v1-v0, v2-v0)||
            edge1 = v1 - v0
            edge2 = v2 - v0
            cross_product = np.cross(edge1, edge2)
            triangle_area = 0.5 * np.linalg.norm(cross_product)

            surface_area += triangle_area

        return surface_area

    except (ValueError, RuntimeError) as e:
        # Marching cubes can fail for very small objects
        # Fallback: estimate from voxel surface
        print(f"Warning: Marching cubes failed ({e}), using voxel approximation")
        return _estimate_surface_area_voxel(binary_3d, voxel_size)


def _estimate_surface_area_voxel(
    binary_3d: np.ndarray,
    voxel_size: Tuple[float, float, float]
) -> float:
    """
    Fallback surface area estimation using voxel face counting.
    Less accurate but works for very small objects.
    """
    # Count exposed voxel faces (6-connectivity)
    structure_6 = ndimage.generate_binary_structure(rank=3, connectivity=1)

    # Dilate to find boundary voxels
    dilated = ndimage.binary_dilation(binary_3d, structure=structure_6)
    boundary = np.logical_xor(dilated, binary_3d)

    # Count boundary voxels and estimate surface
    boundary_voxels = np.count_nonzero(boundary)

    # Average voxel face area
    z_sp, y_sp, x_sp = voxel_size
    avg_face_area = (y_sp * x_sp + z_sp * x_sp + z_sp * y_sp) / 3

    # Rough estimate: ~3 faces per boundary voxel (cube has 6, half inside)
    surface_area = boundary_voxels * avg_face_area * 3

    return surface_area
```

**Key insights from Context7:**
- `skimage.measure.marching_cubes()` is available and well-documented
- Requires `spacing` parameter for anisotropic voxels
- Returns vertices, faces, normals, values
- Surface area calculated from triangle mesh

---

### 4. Sphericity and Compactness

**Functions:** `calculate_sphericity()`, `calculate_compactness()`

**Implementation:**

```python
def calculate_sphericity(volume: float, surface_area: float) -> float:
    """
    Calculate sphericity (0-1, 1 = perfect sphere).

    Parameters
    ----------
    volume : float
        3D volume in μm³
    surface_area : float
        3D surface area in μm²

    Returns
    -------
    sphericity : float
        Sphericity value (0-1)

    Notes
    -----
    Formula from literature (Paper #2, #5):
        sphericity = (π^(1/3) × (6V)^(2/3)) / SA

    Physical interpretation:
    - 1.0: Perfect sphere
    - 0.8-1.0: Nearly spherical (globular mitochondria)
    - 0.5-0.8: Ellipsoidal
    - <0.5: Highly elongated (tubular mitochondria)

    The formula represents the ratio of the surface area of a sphere
    with the same volume to the actual surface area.

    Examples
    --------
    >>> # Perfect sphere
    >>> r = 10
    >>> vol = (4/3) * np.pi * r**3
    >>> sa = 4 * np.pi * r**2
    >>> sph = calculate_sphericity(vol, sa)
    >>> np.isclose(sph, 1.0, rtol=0.01)
    True

    >>> # Elongated ellipsoid (tubular)
    >>> vol_ellip = (4/3) * np.pi * 2 * 2 * 20  # radii (2, 2, 20)
    >>> sa_ellip = approximate_ellipsoid_surface_area(2, 2, 20)
    >>> sph_ellip = calculate_sphericity(vol_ellip, sa_ellip)
    >>> sph_ellip < 0.5  # Highly elongated
    True
    """
    if volume <= 0 or surface_area <= 0:
        return 0.0

    # Calculate sphere surface area with same volume
    # V = (4/3)πr³ → r = (3V/4π)^(1/3)
    # SA_sphere = 4πr² = 4π × [(3V/4π)^(1/3)]²
    #           = π^(1/3) × (6V)^(2/3)

    sphere_surface_area = (np.pi ** (1/3)) * ((6 * volume) ** (2/3))

    sphericity = sphere_surface_area / surface_area

    # Clamp to [0, 1] to handle numerical errors
    sphericity = np.clip(sphericity, 0.0, 1.0)

    return sphericity


def calculate_compactness(volume: float, surface_area: float) -> float:
    """
    Calculate compactness (volume/surface area ratio).

    Parameters
    ----------
    volume : float
        3D volume in μm³
    surface_area : float
        3D surface area in μm²

    Returns
    -------
    compactness : float
        Compactness value in μm

    Notes
    -----
    Compactness = Volume / Surface_Area

    Units: μm (micrometers)

    Physical interpretation:
    - Higher values: More compact (spherical)
    - Lower values: More spread out (tubular, branched)

    Related to sphericity but simpler to compute.

    Examples
    --------
    >>> # Sphere
    >>> r = 10
    >>> vol = (4/3) * np.pi * r**3
    >>> sa = 4 * np.pi * r**2
    >>> comp = calculate_compactness(vol, sa)
    >>> np.isclose(comp, r/3, rtol=0.01)  # For sphere: V/SA = r/3
    True
    """
    if surface_area <= 0:
        return 0.0

    compactness = volume / surface_area

    return compactness
```

---

### 5. 3D Ellipticity (Aspect Ratio)

**Function:** `calculate_ellipticity_3d()`

**Based on Context7 + existing MoDL code:**
- MoDL already uses `skimage.measure.regionprops()` for 2D
- Need to extend to 3D using moment analysis

**Implementation:**

```python
def calculate_ellipticity_3d(binary_3d: np.ndarray) -> float:
    """
    Calculate 3D ellipticity (aspect ratio) from principal axes.

    Parameters
    ----------
    binary_3d : np.ndarray
        Binary 3D array (Z, Y, X) of single object

    Returns
    -------
    ellipticity : float
        Ratio of longest to shortest principal axis

    Notes
    -----
    Uses moment analysis to find principal axes (eigenvalues of
    inertia tensor). For 3D object with principal axes lengths
    a ≥ b ≥ c, ellipticity = a/c.

    Physical interpretation:
    - 1.0: Spherical
    - 1.0-2.0: Slightly elongated (globular)
    - 2.0-4.0: Moderately elongated (short tubular)
    - >4.0: Highly elongated (long tubular)

    Classification (from Paper #6):
    - Globular: ellipticity < 2
    - Short tubular: 2 ≤ ellipticity < 4
    - Long tubular: ellipticity ≥ 4

    Examples
    --------
    >>> # Sphere
    >>> sphere = create_sphere_3d(radius=10)
    >>> ell = calculate_ellipticity_3d(sphere)
    >>> np.isclose(ell, 1.0, rtol=0.1)
    True

    >>> # Elongated ellipsoid
    >>> ellipsoid = create_ellipsoid_3d(radii=(5, 5, 20))
    >>> ell = calculate_ellipticity_3d(ellipsoid)
    >>> ell > 3.0  # Elongated
    True
    """
    # Get coordinates of all voxels in object
    coords = np.argwhere(binary_3d)

    if len(coords) == 0:
        return 1.0  # Empty object

    # Calculate centroid
    centroid = coords.mean(axis=0)

    # Center coordinates
    centered = coords - centroid

    # Calculate inertia tensor (covariance matrix of coordinates)
    # This is essentially PCA on the 3D point cloud
    inertia_tensor = np.cov(centered.T)

    # Eigenvalues represent squared lengths of principal axes
    eigenvalues = np.linalg.eigvalsh(inertia_tensor)

    # Sort eigenvalues (ascending order)
    eigenvalues = np.sort(eigenvalues)

    # Principal axis lengths (proportional to sqrt of eigenvalues)
    # For visualization/interpretation, not exact physical lengths
    axis_lengths = np.sqrt(eigenvalues)

    # Ellipticity = longest / shortest
    if axis_lengths[0] > 0:
        ellipticity = axis_lengths[2] / axis_lengths[0]
    else:
        ellipticity = 1.0

    return ellipticity
```

---

### 6. 3D Region Properties Extraction

**Function:** `measure_3d_regionprops()`

**This is the main batch processing function that ties everything together.**

**Implementation:**

```python
import pandas as pd
from typing import List, Dict, Any

def measure_3d_regionprops(
    labeled_3d: np.ndarray,
    intensity_3d: Optional[np.ndarray] = None,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_volume: float = 0.0
) -> pd.DataFrame:
    """
    Extract 3D morphological properties for all labeled mitochondria.

    Parameters
    ----------
    labeled_3d : np.ndarray
        Labeled 3D array from label_3d_mitochondria()
    intensity_3d : np.ndarray, optional
        Original intensity image for intensity metrics
    voxel_size : tuple of float
        Physical voxel dimensions (z_spacing, y_spacing, x_spacing) in μm
    min_volume : float, default=0.0
        Minimum volume threshold (μm³) to include object

    Returns
    -------
    df : pd.DataFrame
        DataFrame with one row per mitochondrion, columns:
        - label: Integer label
        - volume: Volume in μm³
        - surface_area: Surface area in μm²
        - sphericity: Sphericity (0-1)
        - compactness: Compactness in μm
        - ellipticity: 3D aspect ratio
        - centroid_z, centroid_y, centroid_x: Centroid coordinates
        - bbox_min_z, bbox_min_y, bbox_min_x: Bounding box minimum
        - bbox_max_z, bbox_max_y, bbox_max_x: Bounding box maximum
        - intensity_mean, intensity_median, intensity_std (if intensity_3d provided)

    Notes
    -----
    This function processes EACH labeled mitochondrion individually,
    extracting comprehensive 3D morphological features.

    **Performance:** For large z-stacks with many mitochondria, this
    can be slow (marching cubes is expensive). Consider:
    - Processing in parallel (multiprocessing)
    - Using simpler surface area approximation for small objects
    - Filtering by minimum volume first

    Examples
    --------
    >>> # Label mitochondria
    >>> binary_stack = load_segmented_zstack("mito_segmentation.tif")
    >>> labeled, count = label_3d_mitochondria(binary_stack)
    >>> print(f"Found {count} mitochondria")

    >>> # Extract properties
    >>> props = measure_3d_regionprops(
    ...     labeled,
    ...     voxel_size=(0.5, 0.2, 0.2),  # Confocal typical
    ...     min_volume=1.0  # Filter noise
    ... )
    >>> print(props[['label', 'volume', 'sphericity', 'ellipticity']])
    """
    # Find all unique labels (excluding background 0)
    labels = np.unique(labeled_3d)
    labels = labels[labels != 0]

    # Initialize results list
    results = []

    # Process each mitochondrion
    for label_id in labels:
        # Extract single mitochondrion mask
        mito_mask = (labeled_3d == label_id)

        # Calculate volume
        volume = measure_3d_volume(mito_mask, voxel_size)

        # Filter by minimum volume
        if volume < min_volume:
            continue

        # Calculate surface area (expensive!)
        try:
            surface_area = measure_3d_surface_area(mito_mask, voxel_size)
        except Exception as e:
            print(f"Warning: Surface area failed for label {label_id}: {e}")
            surface_area = np.nan

        # Calculate shape metrics
        sphericity = calculate_sphericity(volume, surface_area) if not np.isnan(surface_area) else np.nan
        compactness = calculate_compactness(volume, surface_area) if not np.isnan(surface_area) else np.nan
        ellipticity = calculate_ellipticity_3d(mito_mask)

        # Calculate centroid
        coords = np.argwhere(mito_mask)
        centroid = coords.mean(axis=0) * np.array(voxel_size)  # Physical coordinates

        # Bounding box
        bbox_min = coords.min(axis=0) * np.array(voxel_size)
        bbox_max = coords.max(axis=0) * np.array(voxel_size)

        # Intensity metrics (if provided)
        if intensity_3d is not None:
            intensities = intensity_3d[mito_mask]
            intensity_mean = intensities.mean()
            intensity_median = np.median(intensities)
            intensity_std = intensities.std()
            intensity_min = intensities.min()
            intensity_max = intensities.max()
            intensity_sum = intensities.sum()  # Integrated density
        else:
            intensity_mean = intensity_median = intensity_std = np.nan
            intensity_min = intensity_max = intensity_sum = np.nan

        # Compile results
        result = {
            'label': int(label_id),
            'volume': volume,
            'surface_area': surface_area,
            'sphericity': sphericity,
            'compactness': compactness,
            'ellipticity': ellipticity,
            'centroid_z': centroid[0],
            'centroid_y': centroid[1],
            'centroid_x': centroid[2],
            'bbox_min_z': bbox_min[0],
            'bbox_min_y': bbox_min[1],
            'bbox_min_x': bbox_min[2],
            'bbox_max_z': bbox_max[0],
            'bbox_max_y': bbox_max[1],
            'bbox_max_x': bbox_max[2],
            'intensity_mean': intensity_mean,
            'intensity_median': intensity_median,
            'intensity_std': intensity_std,
            'intensity_min': intensity_min,
            'intensity_max': intensity_max,
            'intensity_sum': intensity_sum,
        }

        results.append(result)

    # Convert to DataFrame
    df = pd.DataFrame(results)

    return df
```

---

## 7. 3D Visualization with Colored Labels

**NEW REQUIREMENT:** Interactive 3D visualization where each labeled mitochondrion has a different color.

### Option 1: Plotly (Recommended for Streamlit)

**Advantages:**
- Works seamlessly in Streamlit
- Interactive (rotate, zoom, pan)
- Exports to standalone HTML
- Lightweight, browser-based
- No additional dependencies beyond `plotly`

**Function:** `visualize_labeled_mitochondria_plotly()`

**Based on Context7 documentation:**
- Use `go.Mesh3d` for surface visualization
- Use `go.Isosurface` for volume rendering
- Use `go.Scatter3d` for point clouds

**Implementation:**

```python
import plotly.graph_objects as go
import numpy as np
from skimage import measure
import colorsys

def visualize_labeled_mitochondria_plotly(
    labeled_3d: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    show_edges: bool = True,
    opacity: float = 0.8,
    colormap: str = 'hsv'
) -> go.Figure:
    """
    Create interactive 3D visualization with each labeled mitochondrion in different color.

    Parameters
    ----------
    labeled_3d : np.ndarray
        Labeled 3D array from label_3d_mitochondria()
    voxel_size : tuple of float
        Physical voxel dimensions (z_spacing, y_spacing, x_spacing) in μm
    show_edges : bool, default=True
        Show mesh edges (wireframe overlay)
    opacity : float, default=0.8
        Mesh opacity (0-1)
    colormap : str, default='hsv'
        Color scheme: 'hsv', 'rainbow', 'turbo', 'viridis'

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Interactive Plotly figure

    Notes
    -----
    Uses marching cubes to extract surface mesh for each labeled mitochondrion.
    Each mitochondrion gets a unique color from the colormap.

    **Key Plotly features used:**
    - `go.Mesh3d`: Triangular mesh representation
    - `i, j, k` parameters: Triangle vertex indices
    - `colorscale`: Built-in or custom color maps
    - Interactive controls: Rotate, zoom, pan

    **Performance:** For large datasets (>100 mitochondria), may be slow.
    Consider limiting to top N mitochondria by volume.

    Examples
    --------
    >>> # Label mitochondria
    >>> labeled, count = label_3d_mitochondria(binary_stack)
    >>> # Visualize
    >>> fig = visualize_labeled_mitochondria_plotly(labeled, voxel_size=(0.5, 0.2, 0.2))
    >>> fig.show()
    >>> # Or in Streamlit
    >>> import streamlit as st
    >>> st.plotly_chart(fig, use_container_width=True)
    """
    # Get unique labels (excluding background 0)
    labels = np.unique(labeled_3d)
    labels = labels[labels != 0]

    # Generate distinct colors for each label
    colors = generate_distinct_colors(len(labels), colormap)

    # Create figure
    fig = go.Figure()

    # Process each mitochondrion
    for idx, label_id in enumerate(labels):
        # Extract single mitochondrion
        mito_mask = (labeled_3d == label_id).astype(float)

        try:
            # Apply marching cubes to extract mesh
            verts, faces, normals, values = measure.marching_cubes(
                mito_mask,
                level=0.5,
                spacing=voxel_size,
                allow_degenerate=False
            )

            # Create Mesh3d trace
            mesh_trace = go.Mesh3d(
                x=verts[:, 0],
                y=verts[:, 1],
                z=verts[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                color=colors[idx],
                opacity=opacity,
                name=f'Mito {label_id}',
                hovertext=f'Mitochondrion {label_id}',
                hoverinfo='text',
                flatshading=True,  # Better performance
                # Optional: show edges
                # Note: Plotly doesn't have built-in edge display for Mesh3d
                # Would need separate Scatter3d trace for edges
            )

            fig.add_trace(mesh_trace)

        except Exception as e:
            print(f"Warning: Could not visualize mitochondrion {label_id}: {e}")
            continue

    # Update layout
    fig.update_layout(
        title={
            'text': f'3D Mitochondrial Network ({len(labels)} mitochondria)',
            'x': 0.5,
            'xanchor': 'center'
        },
        scene=dict(
            xaxis_title='X (μm)',
            yaxis_title='Y (μm)',
            zaxis_title='Z (μm)',
            aspectmode='data',  # Preserve aspect ratio
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)  # Default viewing angle
            )
        ),
        width=900,
        height=700,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )

    return fig


def generate_distinct_colors(n: int, colormap: str = 'hsv') -> list:
    """
    Generate N visually distinct colors.

    Parameters
    ----------
    n : int
        Number of colors to generate
    colormap : str
        Color scheme: 'hsv', 'rainbow', 'qualitative'

    Returns
    -------
    colors : list of str
        List of RGB color strings like 'rgb(255, 0, 0)'
    """
    colors = []

    if colormap == 'hsv' or colormap == 'rainbow':
        # Use HSV color space for maximum distinction
        for i in range(n):
            hue = i / n  # Spread hues evenly around color wheel
            saturation = 0.8  # High saturation for vivid colors
            value = 0.9  # High value for brightness

            # Convert HSV to RGB
            r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)

            # Convert to 0-255 range
            rgb_str = f'rgb({int(r*255)}, {int(g*255)}, {int(b*255)})'
            colors.append(rgb_str)

    elif colormap == 'qualitative':
        # Use Plotly's qualitative color sequence
        import plotly.express as px
        px_colors = px.colors.qualitative.Set3  # or Plotly, D3, etc.

        # Repeat if needed
        colors = [px_colors[i % len(px_colors)] for i in range(n)]

    else:
        # Default to HSV
        return generate_distinct_colors(n, 'hsv')

    return colors


def export_interactive_html(
    fig: go.Figure,
    output_path: str,
    include_plotlyjs: str = 'cdn'
):
    """
    Export Plotly figure to standalone HTML file.

    Parameters
    ----------
    fig : go.Figure
        Plotly figure to export
    output_path : str
        Path to save HTML file
    include_plotlyjs : str, default='cdn'
        How to include Plotly.js: 'cdn', 'directory', True, False

    Notes
    -----
    Using 'cdn' keeps file size small but requires internet connection.
    Using True embeds full Plotly.js library (~3 MB) for offline viewing.

    Examples
    --------
    >>> fig = visualize_labeled_mitochondria_plotly(labeled)
    >>> export_interactive_html(fig, 'mitochondria_3d.html')
    """
    fig.write_html(output_path, include_plotlyjs=include_plotlyjs)
    print(f"Saved interactive 3D visualization to {output_path}")
```

### Option 2: PyVista (For Desktop Applications)

**Advantages:**
- Higher performance for large datasets
- Better rendering quality
- More advanced features (clipping, slicing, etc.)
- Integrates with VTK ecosystem

**Disadvantages:**
- Requires VTK installation (larger dependency)
- Harder to embed in Streamlit (needs screenshots or server mode)

**Function:** `visualize_labeled_mitochondria_pyvista()`

**Based on Context7 documentation:**
- Use `pv.PolyData` or `pv.UnstructuredGrid` for meshes
- Use `add_mesh()` with different colors per label
- Use `add_point_labels()` for annotations

**Implementation:**

```python
import pyvista as pv
import numpy as np
from skimage import measure

def visualize_labeled_mitochondria_pyvista(
    labeled_3d: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    show_edges: bool = False,
    opacity: float = 1.0,
    window_size: Tuple[int, int] = (1024, 768),
    screenshot_path: Optional[str] = None
) -> pv.Plotter:
    """
    Create high-quality 3D visualization using PyVista.

    Parameters
    ----------
    labeled_3d : np.ndarray
        Labeled 3D array from label_3d_mitochondria()
    voxel_size : tuple of float
        Physical voxel dimensions (z_spacing, y_spacing, x_spacing) in μm
    show_edges : bool, default=False
        Show mesh edges
    opacity : float, default=1.0
        Mesh opacity (0-1)
    window_size : tuple of int
        Window size (width, height) in pixels
    screenshot_path : str, optional
        If provided, saves screenshot to this path

    Returns
    -------
    plotter : pv.Plotter
        PyVista plotter object (call .show() to display)

    Notes
    -----
    PyVista provides professional-grade 3D visualization with:
    - Smooth shading
    - Advanced lighting
    - Interactive camera controls
    - Export to various formats (PNG, PDF, OBJ, STL)

    **For Streamlit integration:**
    Must use screenshot mode or PyVista's server backend.

    Examples
    --------
    >>> # Desktop application
    >>> labeled, count = label_3d_mitochondria(binary_stack)
    >>> plotter = visualize_labeled_mitochondria_pyvista(labeled)
    >>> plotter.show()

    >>> # Streamlit (screenshot mode)
    >>> plotter = visualize_labeled_mitochondria_pyvista(
    ...     labeled,
    ...     screenshot_path='temp_viz.png'
    ... )
    >>> import streamlit as st
    >>> st.image('temp_viz.png')
    """
    # Get unique labels
    labels = np.unique(labeled_3d)
    labels = labels[labels != 0]

    # Generate colors
    colors = generate_distinct_colors_pyvista(len(labels))

    # Create plotter
    plotter = pv.Plotter(window_size=window_size)
    plotter.set_background('white')

    # Process each mitochondrion
    for idx, label_id in enumerate(labels):
        # Extract single mitochondrion
        mito_mask = (labeled_3d == label_id).astype(float)

        try:
            # Marching cubes
            verts, faces, normals, values = measure.marching_cubes(
                mito_mask,
                level=0.5,
                spacing=voxel_size,
                allow_degenerate=False
            )

            # Convert to PyVista mesh
            # Faces need to be formatted as [n_points, p1, p2, p3, n_points, p1, p2, p3, ...]
            pv_faces = np.hstack([[3] + list(face) for face in faces])

            mesh = pv.PolyData(verts, pv_faces)

            # Add mesh to plotter
            plotter.add_mesh(
                mesh,
                color=colors[idx],
                opacity=opacity,
                show_edges=show_edges,
                smooth_shading=True,
                label=f'Mito {label_id}'
            )

        except Exception as e:
            print(f"Warning: Could not visualize mitochondrion {label_id}: {e}")
            continue

    # Add legend
    plotter.add_legend(size=(0.15, 0.15))

    # Add axes
    plotter.add_axes(xlabel='X (μm)', ylabel='Y (μm)', zlabel='Z (μm)')

    # Set camera position
    plotter.camera.position = (
        np.max(labeled_3d.shape) * 1.5,
        np.max(labeled_3d.shape) * 1.5,
        np.max(labeled_3d.shape) * 1.5
    )

    # Save screenshot if requested
    if screenshot_path:
        plotter.screenshot(screenshot_path)

    return plotter


def generate_distinct_colors_pyvista(n: int) -> list:
    """
    Generate N visually distinct colors for PyVista.

    Returns
    -------
    colors : list of str
        List of matplotlib-compatible color strings
    """
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap('tab20' if n <= 20 else 'hsv')

    colors = []
    for i in range(n):
        color = cmap(i / n)  # Returns RGBA tuple
        # Convert to RGB string (PyVista format)
        colors.append(f'#{int(color[0]*255):02x}{int(color[1]*255):02x}{int(color[2]*255):02x}')

    return colors
```

### Streamlit Integration Example

```python
# In app.py (Analysis tab)

import streamlit as st
from core.morphology_3d import label_3d_mitochondria
from core.visualization_3d import visualize_labeled_mitochondria_plotly, export_interactive_html

# ... after loading segmented z-stack ...

# Label in 3D
labeled_zstack, num_mito = label_3d_mitochondria(binary_zstack)

# Visualize
st.subheader("3D Visualization")

# Option 1: Direct Plotly (RECOMMENDED)
fig = visualize_labeled_mitochondria_plotly(
    labeled_zstack,
    voxel_size=(0.5, 0.2, 0.2),
    opacity=0.8
)
st.plotly_chart(fig, use_container_width=True)

# Option 2: Export HTML for download
if st.button("Export 3D Visualization"):
    export_path = "mitochondria_3d.html"
    export_interactive_html(fig, export_path, include_plotlyjs=True)

    with open(export_path, 'rb') as f:
        st.download_button(
            label="Download Interactive 3D HTML",
            data=f,
            file_name="mitochondria_3d.html",
            mime="text/html"
        )
```

---

## Testing Strategy

### Synthetic Test Cases

**Create file:** `tests/test_morphology_3d.py`

```python
import numpy as np
import pytest
from core.morphology_3d import *

def create_sphere_3d(radius: int, center: tuple = None, shape: tuple = None) -> np.ndarray:
    """Create binary 3D sphere for testing."""
    if shape is None:
        shape = (radius*4, radius*4, radius*4)
    if center is None:
        center = tuple(s//2 for s in shape)

    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    distance = np.sqrt((z - center[0])**2 + (y - center[1])**2 + (x - center[2])**2)
    sphere = distance <= radius

    return sphere.astype(bool)

def create_ellipsoid_3d(radii: tuple, center: tuple = None, shape: tuple = None) -> np.ndarray:
    """Create binary 3D ellipsoid for testing."""
    rz, ry, rx = radii
    if shape is None:
        shape = (int(rz*4), int(ry*4), int(rx*4))
    if center is None:
        center = tuple(s//2 for s in shape)

    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    distance = ((z - center[0])/rz)**2 + ((y - center[1])/ry)**2 + ((x - center[2])/rx)**2
    ellipsoid = distance <= 1

    return ellipsoid.astype(bool)

def test_label_3d_connectivity():
    """Test different connectivity options."""
    # Create two spheres
    sphere1 = create_sphere_3d(5, center=(10, 10, 10), shape=(30, 30, 30))
    sphere2 = create_sphere_3d(5, center=(10, 10, 20), shape=(30, 30, 30))
    combined = sphere1 | sphere2

    # 26-connectivity should find 2 separate objects
    labeled, count = label_3d_mitochondria(combined, connectivity=3)
    assert count == 2, f"Expected 2 objects, got {count}"

def test_volume_sphere():
    """Test volume calculation on perfect sphere."""
    radius = 10
    sphere = create_sphere_3d(radius)

    # Analytical volume
    expected_volume = (4/3) * np.pi * radius**3

    # Calculated volume (isotropic voxels)
    measured_volume = measure_3d_volume(sphere, voxel_size=(1, 1, 1))

    # Allow 5% error (discrete voxels vs continuous)
    relative_error = abs(measured_volume - expected_volume) / expected_volume
    assert relative_error < 0.05, f"Volume error {relative_error*100:.1f}%"

def test_volume_anisotropic():
    """Test volume with anisotropic voxels."""
    sphere = create_sphere_3d(10)

    # Isotropic
    vol_iso = measure_3d_volume(sphere, voxel_size=(1, 1, 1))

    # Anisotropic (typical confocal)
    vol_aniso = measure_3d_volume(sphere, voxel_size=(0.5, 0.2, 0.2))

    # Should be different
    assert vol_iso != vol_aniso

    # Anisotropic should be smaller (finer resolution in XY)
    assert vol_aniso < vol_iso

def test_sphericity_sphere():
    """Test sphericity on perfect sphere."""
    radius = 10
    sphere = create_sphere_3d(radius)

    volume = measure_3d_volume(sphere, voxel_size=(1, 1, 1))
    surface_area = measure_3d_surface_area(sphere, voxel_size=(1, 1, 1))
    sphericity = calculate_sphericity(volume, surface_area)

    # Perfect sphere should have sphericity close to 1.0
    assert sphericity > 0.95, f"Sphericity {sphericity:.3f} not close to 1.0"

def test_ellipticity_sphere_vs_ellipsoid():
    """Test ellipticity distinguishes sphere from elongated ellipsoid."""
    sphere = create_sphere_3d(10)
    ellipsoid = create_ellipsoid_3d(radii=(5, 5, 20))

    ell_sphere = calculate_ellipticity_3d(sphere)
    ell_ellipsoid = calculate_ellipticity_3d(ellipsoid)

    # Sphere should be ~1.0
    assert ell_sphere < 1.2, f"Sphere ellipticity {ell_sphere:.2f} not ~1.0"

    # Ellipsoid should be >3
    assert ell_ellipsoid > 3.0, f"Ellipsoid ellipticity {ell_ellipsoid:.2f} not >3"

def test_regionprops_batch():
    """Test batch processing of multiple objects."""
    # Create test volume with 3 mitochondria
    shape = (50, 100, 100)
    binary = np.zeros(shape, dtype=bool)

    # Add 3 spheres
    binary |= create_sphere_3d(5, center=(10, 20, 20), shape=shape)
    binary |= create_sphere_3d(8, center=(10, 50, 50), shape=shape)
    binary |= create_sphere_3d(6, center=(10, 80, 80), shape=shape)

    # Label
    labeled, count = label_3d_mitochondria(binary)
    assert count == 3

    # Extract properties
    props = measure_3d_regionprops(labeled, voxel_size=(1, 1, 1))

    # Should have 3 rows
    assert len(props) == 3

    # Check columns exist
    expected_cols = ['label', 'volume', 'surface_area', 'sphericity', 'ellipticity']
    for col in expected_cols:
        assert col in props.columns

    # Volumes should be different (different radii)
    volumes = sorted(props['volume'].values)
    assert volumes[0] < volumes[1] < volumes[2]

if __name__ == '__main__':
    pytest.main([__file__, '-v'])
```

---

## Integration with MoDL Pipeline

### Usage Example

```python
# In Streamlit app or analysis script

from core.morphology_3d import (
    label_3d_mitochondria,
    measure_3d_regionprops
)
import tifffile

# Load segmented z-stack (output from segment_predict.py)
segmented_zstack = tifffile.imread("final_images/my_cells.tif")

# Convert to binary (if not already)
binary_zstack = (segmented_zstack > 0).astype(bool)

# Define voxel spacing (CRITICAL!)
# Get this from microscope metadata or user input
voxel_size = (0.5, 0.2, 0.2)  # (z, y, x) in μm

# Label mitochondria in 3D
labeled_zstack, num_mito = label_3d_mitochondria(
    binary_zstack,
    connectivity=3  # 26-connectivity
)

print(f"Found {num_mito} mitochondria in 3D volume")

# Extract 3D morphological properties
props_3d = measure_3d_regionprops(
    labeled_zstack,
    voxel_size=voxel_size,
    min_volume=1.0  # Filter out noise < 1 μm³
)

# Save results
props_3d.to_csv("results_3d_morphology.csv", index=False)

# Summary statistics
print("\n3D Morphology Summary:")
print(props_3d[['volume', 'sphericity', 'ellipticity']].describe())
```

---

## Performance Considerations

### Bottlenecks

1. **Marching cubes** is the slowest operation (~1-2 seconds per mitochondrion)
2. Large z-stacks (>50 slices) can consume significant memory

### Optimizations

```python
# Parallel processing for batch analysis
from multiprocessing import Pool

def process_single_mito(args):
    label_id, labeled_3d, voxel_size = args
    mito_mask = (labeled_3d == label_id)
    # ... extract properties ...
    return result

# Use multiprocessing
with Pool(processes=4) as pool:
    results = pool.map(process_single_mito, task_args)
```

### Memory Management

```python
# For very large z-stacks, process in chunks
def process_large_zstack(zstack_path, chunk_size=20):
    """Process z-stack in overlapping chunks."""
    # Implementation details...
    pass
```

---

## Validation Checklist

- [ ] Volume accuracy within 5% for synthetic spheres
- [ ] Surface area accuracy within 10% for synthetic shapes
- [ ] Sphericity = 1.0 (±0.05) for spheres
- [ ] Ellipticity correctly distinguishes spheres from ellipsoids
- [ ] Handles anisotropic voxels correctly
- [ ] Memory efficient for large z-stacks
- [ ] Processing time <5 seconds per mitochondrion
- [ ] Robust to edge cases (very small objects, touching objects)

---

## Next Steps (Phase 2)

After completing core 3D morphology:
1. 3D skeleton extraction (`skimage.morphology.skeletonize_3d()`)
2. 3D branch point detection
3. Network connectivity analysis

---

**Document Version:** 1.0
**Date:** 2025-09-30
**Status:** Ready for Implementation
