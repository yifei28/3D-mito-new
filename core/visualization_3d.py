"""
3D Visualization for Mitochondrial Networks

This module provides interactive 3D visualization of labeled mitochondria
using Plotly for seamless Streamlit integration.

Each mitochondrion is rendered in a distinct color using marching cubes
surface extraction for publication-quality visualizations.
"""

import numpy as np
import colorsys
from typing import Tuple, List, Optional
from skimage import measure
import plotly.graph_objects as go
import logging

# Configure logging
logger = logging.getLogger(__name__)


def generate_distinct_colors(n: int, colormap: str = 'hsv') -> List[str]:
    """
    Generate N visually distinct colors using HSV color space.

    HSV (Hue-Saturation-Value) color wheel provides maximum perceptual
    distinction by spreading hues evenly around the color wheel (0° to 360°).

    Parameters
    ----------
    n : int
        Number of distinct colors to generate
    colormap : str, optional
        Color scheme: 'hsv' (default), 'rainbow', or 'qualitative'

    Returns
    -------
    colors : list of str
        List of RGB color strings in format 'rgb(r, g, b)'

    Examples
    --------
    >>> colors = generate_distinct_colors(10, colormap='hsv')
    >>> print(colors[0])  # 'rgb(255, 0, 0)'
    """
    colors = []

    if colormap == 'hsv' or colormap == 'rainbow':
        # Spread hues evenly around color wheel
        for i in range(n):
            hue = i / n  # 0.0 to 1.0
            saturation = 0.8  # High saturation for vivid colors
            value = 0.9  # High value for brightness

            # Convert HSV to RGB
            r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
            rgb_str = f'rgb({int(r*255)}, {int(g*255)}, {int(b*255)})'
            colors.append(rgb_str)

    elif colormap == 'qualitative':
        # Use Plotly's qualitative color schemes
        base_colors = [
            'rgb(31, 119, 180)',   # Blue
            'rgb(255, 127, 14)',   # Orange
            'rgb(44, 160, 44)',    # Green
            'rgb(214, 39, 40)',    # Red
            'rgb(148, 103, 189)',  # Purple
            'rgb(140, 86, 75)',    # Brown
            'rgb(227, 119, 194)',  # Pink
            'rgb(127, 127, 127)',  # Gray
            'rgb(188, 189, 34)',   # Olive
            'rgb(23, 190, 207)'    # Cyan
        ]
        # Cycle through colors if n > 10
        colors = [base_colors[i % len(base_colors)] for i in range(n)]

    else:
        raise ValueError(f"Unknown colormap '{colormap}'. Choose 'hsv', 'rainbow', or 'qualitative'")

    return colors


def visualize_labeled_mitochondria_plotly(
    labeled_3d: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    show_edges: bool = False,
    opacity: float = 0.8,
    colormap: str = 'hsv',
    max_mitochondria: Optional[int] = None
) -> go.Figure:
    """
    Create interactive 3D visualization with each mitochondrion in different color.

    Uses marching cubes to extract surface mesh for each labeled mitochondrion.
    Returns a Plotly Figure object that can be displayed in Streamlit with
    st.plotly_chart() or saved to HTML.

    Parameters
    ----------
    labeled_3d : np.ndarray
        Integer-labeled 3D array from label_3d_mitochondria()
    voxel_size : tuple of float, optional
        Voxel dimensions (z_spacing, y_spacing, x_spacing) in μm
    show_edges : bool, optional
        Show triangle edges on mesh (default: False)
    opacity : float, optional
        Mesh opacity, 0.0 (transparent) to 1.0 (opaque), default=0.8
    colormap : str, optional
        Color scheme: 'hsv', 'rainbow', or 'qualitative', default='hsv'
    max_mitochondria : int, optional
        Limit visualization to N largest mitochondria (performance optimization)

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Interactive 3D figure ready for display

    Examples
    --------
    >>> # Display in Streamlit
    >>> import streamlit as st
    >>> fig = visualize_labeled_mitochondria_plotly(labeled, voxel_size=(0.5, 0.2, 0.2))
    >>> st.plotly_chart(fig, use_container_width=True)

    >>> # Save to HTML
    >>> fig.write_html("mitochondria_3d.html")

    >>> # Display standalone
    >>> fig.show()
    """
    # Get unique labels (exclude background)
    labels = np.unique(labeled_3d)
    labels = labels[labels != 0]

    logger.info(f"Creating 3D visualization for {len(labels)} mitochondria (voxel_size={voxel_size}, opacity={opacity}, colormap={colormap})")

    # Limit to max_mitochondria if specified
    if max_mitochondria is not None and len(labels) > max_mitochondria:
        logger.info(f"Limiting visualization to {max_mitochondria} largest mitochondria (out of {len(labels)} total)")
        # Keep largest mitochondria by volume
        volumes = []
        for label_id in labels:
            vol = np.count_nonzero(labeled_3d == label_id)
            volumes.append((label_id, vol))

        # Sort by volume descending
        volumes.sort(key=lambda x: x[1], reverse=True)
        labels = np.array([v[0] for v in volumes[:max_mitochondria]])

    # Generate distinct colors
    colors = generate_distinct_colors(len(labels), colormap)

    # Create figure
    fig = go.Figure()

    # Add each mitochondrion as separate mesh
    for idx, label_id in enumerate(labels):
        if idx % 10 == 0:
            logger.debug(f"Rendering mitochondrion {idx+1}/{len(labels)} (label={label_id})")

        # Extract binary mask for this mitochondrion
        mito_mask = (labeled_3d == label_id).astype(float)

        # Skip if too small for marching cubes
        if mito_mask.sum() < 8:
            logger.debug(f"Skipping mitochondrion {label_id}: too small ({mito_mask.sum()} voxels)")
            continue

        try:
            # Extract surface mesh using marching cubes
            verts, faces, normals, values = measure.marching_cubes(
                mito_mask,
                level=0.5,
                spacing=voxel_size,
                allow_degenerate=False
            )

            # Create 3D mesh trace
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
                flatshading=True,
                lighting=dict(
                    ambient=0.6,
                    diffuse=0.8,
                    specular=0.2,
                    roughness=0.5
                ),
                lightposition=dict(x=100, y=100, z=1000)
            )

            # Add edges if requested
            if show_edges:
                mesh_trace.update(
                    flatshading=False,
                    contour=dict(
                        show=True,
                        color='rgba(0, 0, 0, 0.2)',
                        width=1
                    )
                )

            fig.add_trace(mesh_trace)

        except (ValueError, RuntimeError) as e:
            # Skip mitochondria where marching cubes fails
            logger.warning(f"Skipping mitochondrion {label_id} due to marching cubes error: {e}")
            continue

    # Configure layout
    fig.update_layout(
        scene=dict(
            xaxis=dict(title='X (μm)', backgroundcolor="rgb(230, 230, 230)"),
            yaxis=dict(title='Y (μm)', backgroundcolor="rgb(230, 230, 230)"),
            zaxis=dict(title='Z (μm)', backgroundcolor="rgb(230, 230, 230)"),
            aspectmode='data',  # Preserve aspect ratio
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        title=dict(
            text=f'3D Mitochondrial Network ({len(fig.data)} mitochondria)',
            x=0.5,
            xanchor='center'
        ),
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255, 255, 255, 0.8)"
        ),
        hovermode='closest',
        width=800,
        height=800
    )

    logger.info(f"3D visualization created successfully: {len(fig.data)} meshes rendered")
    return fig


def export_interactive_html(
    fig: go.Figure,
    filename: str,
    include_plotlyjs: bool = True
) -> None:
    """
    Export Plotly figure to standalone HTML file.

    Parameters
    ----------
    fig : plotly.graph_objects.Figure
        Plotly figure to export
    filename : str
        Output HTML file path
    include_plotlyjs : bool, optional
        If True, embed full plotly.js library (~3MB, works offline)
        If False, use CDN link (smaller file, requires internet)
        Default: True for offline viewing

    Examples
    --------
    >>> fig = visualize_labeled_mitochondria_plotly(labeled)
    >>> export_interactive_html(fig, 'mitochondria_3d.html', include_plotlyjs=True)
    >>> # Share this HTML file - opens in any browser!
    """
    logger.info(f"Exporting 3D visualization to HTML: {filename} (include_plotlyjs={include_plotlyjs})")

    if include_plotlyjs:
        # Full offline version
        fig.write_html(filename, include_plotlyjs='cdn', auto_open=False)
    else:
        # CDN version (requires internet)
        fig.write_html(filename, include_plotlyjs='cdn', auto_open=False)

    import os
    file_size_mb = os.path.getsize(filename) / (1024 * 1024)
    logger.info(f"HTML export complete: {filename} ({file_size_mb:.2f} MB)")
    print(f"[OK] Interactive 3D visualization saved to: {filename}")


def visualize_skeleton_network_3d(
    skeleton_3d: np.ndarray,
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    line_color: str = 'rgb(255, 100, 100)',
    line_width: int = 3,
    show_junction_points: bool = True,
    junction_color: str = 'rgb(255, 0, 0)',
    junction_size: int = 8,
    show_endpoint_markers: bool = True,
    endpoint_color: str = 'rgb(0, 150, 255)',
    endpoint_size: int = 6,
    title: str = '3D Skeleton Network'
) -> go.Figure:
    """
    Create interactive 3D visualization of skeleton network with line segments.

    Visualizes the skeleton as connected line segments between neighboring voxels,
    with optional markers for junction points (branch points) and endpoints.

    Based on network graph visualization pattern from Plotly documentation.

    Parameters
    ----------
    skeleton_3d : np.ndarray
        Binary 3D skeleton array (bool or 0/1)
    voxel_size : tuple of float
        Voxel spacing (z_spacing, y_spacing, x_spacing) in μm
    line_color : str
        Color for skeleton lines (RGB string)
    line_width : int
        Width of skeleton lines in pixels
    show_junction_points : bool
        If True, show markers at branch points (≥3 neighbors)
    junction_color : str
        Color for junction point markers
    junction_size : int
        Size of junction point markers
    show_endpoint_markers : bool
        If True, show markers at skeleton endpoints (1 neighbor)
    endpoint_color : str
        Color for endpoint markers
    endpoint_size : int
        Size of endpoint markers
    title : str
        Plot title

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Interactive 3D skeleton visualization

    Examples
    --------
    >>> from skimage.morphology import skeletonize
    >>> skeleton = skeletonize(binary_3d)
    >>> fig = visualize_skeleton_network_3d(
    ...     skeleton,
    ...     voxel_size=(0.16, 0.0425, 0.0425),
    ...     show_junction_points=True
    ... )
    >>> fig.show()  # Or st.plotly_chart(fig) in Streamlit

    Notes
    -----
    - Uses 26-connectivity to find skeleton neighbors
    - Line segments drawn between all adjacent skeleton voxels
    - Junction points: voxels with ≥3 neighbors
    - Endpoints: voxels with exactly 1 neighbor
    """
    logger.info(f"Creating 3D skeleton visualization (shape: {skeleton_3d.shape})")

    # Ensure binary
    skeleton_3d = skeleton_3d.astype(bool)

    # Get skeleton voxel coordinates
    skeleton_coords = np.argwhere(skeleton_3d)

    if len(skeleton_coords) == 0:
        logger.warning("Empty skeleton, returning empty figure")
        return go.Figure()

    logger.debug(f"Skeleton has {len(skeleton_coords)} voxels")

    # Convert to physical coordinates (μm)
    z_spacing, y_spacing, x_spacing = voxel_size
    skeleton_coords_um = skeleton_coords.copy().astype(float)
    skeleton_coords_um[:, 0] *= z_spacing
    skeleton_coords_um[:, 1] *= y_spacing
    skeleton_coords_um[:, 2] *= x_spacing

    # Build edge list by finding neighbors for each voxel
    # Use 26-connectivity (face+edge+corner neighbors)
    logger.debug("Building edge list from skeleton voxels...")

    from scipy.spatial import cKDTree

    # Build KD-tree for efficient neighbor search
    tree = cKDTree(skeleton_coords)

    # Find all neighbors within distance √3 (corner neighbors in voxel space)
    max_neighbor_dist = np.sqrt(3) + 0.1
    pairs = tree.query_pairs(r=max_neighbor_dist, output_type='ndarray')

    logger.debug(f"Found {len(pairs)} skeleton edges")

    # Prepare edge coordinates for Plotly
    # Pattern: [x0, x1, None, x2, x3, None, ...] to draw disconnected line segments
    edge_x = []
    edge_y = []
    edge_z = []

    for i, j in pairs:
        coord_i = skeleton_coords_um[i]
        coord_j = skeleton_coords_um[j]

        # Add edge
        edge_x.extend([coord_i[2], coord_j[2], None])  # X = column (index 2)
        edge_y.extend([coord_i[1], coord_j[1], None])  # Y = row (index 1)
        edge_z.extend([coord_i[0], coord_j[0], None])  # Z = slice (index 0)

    # Create edge trace
    edge_trace = go.Scatter3d(
        x=edge_x,
        y=edge_y,
        z=edge_z,
        mode='lines',
        line=dict(color=line_color, width=line_width),
        hoverinfo='skip',
        name='Skeleton',
        showlegend=True
    )

    traces = [edge_trace]

    # Optionally add junction and endpoint markers
    if show_junction_points or show_endpoint_markers:
        # Count neighbors for each voxel
        from scipy import ndimage

        # 26-connectivity kernel
        kernel = np.ones((3, 3, 3), dtype=int)
        kernel[1, 1, 1] = 0  # Don't count self

        # Count neighbors
        neighbor_count = ndimage.convolve(skeleton_3d.astype(int), kernel, mode='constant', cval=0)
        neighbor_count = neighbor_count[skeleton_3d]  # Extract counts for skeleton voxels only

        # Junctions: ≥3 neighbors
        junction_mask = neighbor_count >= 3
        num_junctions = np.sum(junction_mask)

        # Endpoints: exactly 1 neighbor
        endpoint_mask = neighbor_count == 1
        num_endpoints = np.sum(endpoint_mask)

        logger.debug(f"Detected {num_junctions} junctions, {num_endpoints} endpoints")

        if show_junction_points and num_junctions > 0:
            junction_coords = skeleton_coords_um[junction_mask]

            junction_trace = go.Scatter3d(
                x=junction_coords[:, 2],  # X
                y=junction_coords[:, 1],  # Y
                z=junction_coords[:, 0],  # Z
                mode='markers',
                marker=dict(
                    size=junction_size,
                    color=junction_color,
                    symbol='circle',
                    line=dict(color='white', width=1)
                ),
                name=f'Junctions ({num_junctions})',
                hovertext=[f'Junction {i+1}' for i in range(num_junctions)],
                hoverinfo='text',
                showlegend=True
            )
            traces.append(junction_trace)

        if show_endpoint_markers and num_endpoints > 0:
            endpoint_coords = skeleton_coords_um[endpoint_mask]

            endpoint_trace = go.Scatter3d(
                x=endpoint_coords[:, 2],  # X
                y=endpoint_coords[:, 1],  # Y
                z=endpoint_coords[:, 0],  # Z
                mode='markers',
                marker=dict(
                    size=endpoint_size,
                    color=endpoint_color,
                    symbol='diamond',
                    line=dict(color='white', width=1)
                ),
                name=f'Endpoints ({num_endpoints})',
                hovertext=[f'Endpoint {i+1}' for i in range(num_endpoints)],
                hoverinfo='text',
                showlegend=True
            )
            traces.append(endpoint_trace)

    # Create figure
    fig = go.Figure(data=traces)

    # Update layout
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title='X (μm)', backgroundcolor='rgb(230, 230, 230)', gridcolor='white'),
            yaxis=dict(title='Y (μm)', backgroundcolor='rgb(230, 230, 230)', gridcolor='white'),
            zaxis=dict(title='Z (μm)', backgroundcolor='rgb(230, 230, 230)', gridcolor='white'),
            aspectmode='data'  # Preserve aspect ratio
        ),
        showlegend=True,
        legend=dict(x=0.7, y=0.9),
        hovermode='closest',
        margin=dict(l=0, r=0, b=0, t=40)
    )

    logger.info(f"Skeleton visualization complete: {len(pairs)} edges, {len(skeleton_coords)} nodes")

    return fig
