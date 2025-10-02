"""
Test cases for 3D morphology analysis using synthetic data.

This module creates simple geometric shapes (spheres, ellipsoids) with known
ground truth values to validate volume, surface area, and shape metric calculations.
"""

import numpy as np
import tifffile
import os
from morphology_3d import (
    label_3d_mitochondria,
    measure_3d_volume,
    measure_3d_surface_area,
    calculate_sphericity,
    calculate_compactness,
    measure_3d_regionprops
)
from visualization_3d import visualize_labeled_mitochondria_plotly, export_interactive_html


def create_sphere(center, radius, shape):
    """
    Create a binary 3D sphere.

    Parameters
    ----------
    center : tuple of int
        (z, y, x) center coordinates
    radius : float
        Sphere radius in voxels
    shape : tuple of int
        Output array shape (Z, Y, X)

    Returns
    -------
    binary_mask : np.ndarray
        Binary 3D array with sphere
    """
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    cz, cy, cx = center

    # Distance from center
    dist = np.sqrt((z - cz)**2 + (y - cy)**2 + (x - cx)**2)

    return (dist <= radius).astype(np.uint8)


def create_ellipsoid(center, radii, shape):
    """
    Create a binary 3D ellipsoid.

    Parameters
    ----------
    center : tuple of int
        (z, y, x) center coordinates
    radii : tuple of float
        (rz, ry, rx) semi-axes lengths
    shape : tuple of int
        Output array shape (Z, Y, X)

    Returns
    -------
    binary_mask : np.ndarray
        Binary 3D array with ellipsoid
    """
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    cz, cy, cx = center
    rz, ry, rx = radii

    # Ellipsoid equation: (z-cz)²/rz² + (y-cy)²/ry² + (x-cx)²/rx² ≤ 1
    ellipsoid_eq = ((z - cz) / rz)**2 + ((y - cy) / ry)**2 + ((x - cx) / rx)**2

    return (ellipsoid_eq <= 1).astype(np.uint8)


def test_single_sphere():
    """Test: Single sphere with known volume and surface area."""
    print("\n" + "="*70)
    print("TEST 1: Single Sphere")
    print("="*70)

    # Create sphere
    shape = (50, 100, 100)
    radius = 10.0  # voxels
    center = (25, 50, 50)

    binary_3d = create_sphere(center, radius, shape)

    # Isotropic voxels
    voxel_size = (1.0, 1.0, 1.0)

    # Ground truth (sphere formulas)
    volume_theory = (4/3) * np.pi * radius**3
    surface_area_theory = 4 * np.pi * radius**2
    sphericity_theory = 1.0  # Perfect sphere

    print(f"Sphere radius: {radius} voxels")
    print(f"Expected volume: {volume_theory:.2f} voxels^3")
    print(f"Expected surface area: {surface_area_theory:.2f} voxels^2")
    print(f"Expected sphericity: {sphericity_theory:.3f}")

    # Measure
    volume_measured = measure_3d_volume(binary_3d, voxel_size)
    surface_area_measured = measure_3d_surface_area(binary_3d, voxel_size)
    sphericity_measured = calculate_sphericity(volume_measured, surface_area_measured)

    print(f"\nMeasured volume: {volume_measured:.2f} voxels^3")
    print(f"Measured surface area: {surface_area_measured:.2f} voxels^2")
    print(f"Measured sphericity: {sphericity_measured:.3f}")

    # Calculate errors
    volume_error = abs(volume_measured - volume_theory) / volume_theory * 100
    sa_error = abs(surface_area_measured - surface_area_theory) / surface_area_theory * 100
    sphericity_error = abs(sphericity_measured - sphericity_theory) / sphericity_theory * 100

    print(f"\nVolume error: {volume_error:.1f}%")
    print(f"Surface area error: {sa_error:.1f}%")
    print(f"Sphericity error: {sphericity_error:.1f}%")

    # Assertions (relaxed tolerances for voxelized shapes)
    assert volume_error < 10, f"Volume error too large: {volume_error:.1f}%"
    assert sa_error < 15, f"Surface area error too large: {sa_error:.1f}%"
    assert sphericity_error < 10, f"Sphericity error too large: {sphericity_error:.1f}%"

    print("\n[PASS] TEST PASSED")
    return binary_3d


def test_multiple_spheres():
    """Test: Multiple labeled spheres in 3D."""
    print("\n" + "="*70)
    print("TEST 2: Multiple Spheres (3 different sizes)")
    print("="*70)

    shape = (60, 120, 120)

    # Create 3 spheres
    sphere1 = create_sphere((15, 30, 30), radius=8, shape=shape)
    sphere2 = create_sphere((15, 70, 70), radius=12, shape=shape)
    sphere3 = create_sphere((40, 50, 50), radius=10, shape=shape)

    # Combine
    combined = sphere1 + sphere2 + sphere3

    # Label
    labeled, num_found = label_3d_mitochondria(combined, connectivity=3)

    print(f"Expected: 3 spheres")
    print(f"Found: {num_found} objects")

    assert num_found == 3, f"Expected 3 objects, found {num_found}"

    # Calculate properties
    voxel_size = (1.0, 1.0, 1.0)
    props = measure_3d_regionprops(labeled, voxel_size, min_volume_um3=0.0)

    print(f"\nMorphological properties:")
    print(props[['label', 'volume_um3', 'surface_area_um2', 'sphericity']])

    # All should have sphericity close to 1.0
    mean_sphericity = props['sphericity'].mean()
    print(f"\nMean sphericity: {mean_sphericity:.3f}")

    assert mean_sphericity > 0.9, f"Spheres should have high sphericity, got {mean_sphericity:.3f}"

    print("\n[PASS] TEST PASSED")
    return labeled


def test_anisotropic_voxels():
    """Test: Sphere with anisotropic voxels (confocal realistic)."""
    print("\n" + "="*70)
    print("TEST 3: Sphere with Anisotropic Voxels (Confocal Realistic)")
    print("="*70)

    # Create sphere in voxel space
    shape = (30, 100, 100)  # Z is smaller (fewer slices)
    radius_voxels = 10.0
    center = (15, 50, 50)

    binary_3d = create_sphere(center, radius_voxels, shape)

    # Anisotropic voxels (typical confocal)
    z_spacing = 0.5  # μm/slice (Z axis)
    xy_spacing = 0.2  # μm/pixel (XY axes)
    voxel_size = (z_spacing, xy_spacing, xy_spacing)

    print(f"Voxel spacing: Z={z_spacing} um, XY={xy_spacing} um")
    print(f"Sphere radius in voxels: {radius_voxels}")

    # Physical radius (in um)
    # For a sphere in voxel space to be a true sphere in physical space,
    # we need to consider it as an ellipsoid stretched in Z
    radius_z_um = radius_voxels * z_spacing  # 10 * 0.5 = 5.0 um
    radius_xy_um = radius_voxels * xy_spacing  # 10 * 0.2 = 2.0 um

    print(f"Physical radii: Rz={radius_z_um} um, Rxy={radius_xy_um} um")

    # Volume of ellipsoid: (4/3) * π * rz * ry * rx
    volume_theory = (4/3) * np.pi * radius_z_um * radius_xy_um * radius_xy_um

    print(f"Expected volume (ellipsoid): {volume_theory:.2f} um^3")

    # Measure
    volume_measured = measure_3d_volume(binary_3d, voxel_size)
    surface_area_measured = measure_3d_surface_area(binary_3d, voxel_size)

    print(f"Measured volume: {volume_measured:.2f} um^3")
    print(f"Measured surface area: {surface_area_measured:.2f} um^2")

    volume_error = abs(volume_measured - volume_theory) / volume_theory * 100
    print(f"\nVolume error: {volume_error:.1f}%")

    assert volume_error < 15, f"Volume error too large with anisotropic voxels: {volume_error:.1f}%"

    print("\n[PASS] TEST PASSED")
    return binary_3d


def test_visualization_export():
    """Test: Create and export 3D visualization."""
    print("\n" + "="*70)
    print("TEST 4: 3D Visualization Export")
    print("="*70)

    # Create test data: 3 spheres
    shape = (50, 100, 100)

    sphere1 = create_sphere((15, 30, 30), radius=6, shape=shape)
    sphere2 = create_sphere((15, 70, 70), radius=8, shape=shape)
    sphere3 = create_sphere((35, 50, 50), radius=7, shape=shape)

    combined = sphere1 + sphere2 + sphere3

    # Label
    labeled, num_found = label_3d_mitochondria(combined, connectivity=3)

    print(f"Labeled {num_found} spheres")

    # Create visualization
    voxel_size = (0.5, 0.2, 0.2)  # Realistic confocal
    fig = visualize_labeled_mitochondria_plotly(
        labeled,
        voxel_size=voxel_size,
        opacity=0.8,
        colormap='hsv'
    )

    print(f"Created Plotly figure with {len(fig.data)} traces")

    assert len(fig.data) == 3, f"Expected 3 meshes, got {len(fig.data)}"

    # Export to HTML
    output_dir = "test_output"
    os.makedirs(output_dir, exist_ok=True)

    html_path = os.path.join(output_dir, "test_3d_visualization.html")
    export_interactive_html(fig, html_path, include_plotlyjs=True)

    assert os.path.exists(html_path), "HTML file not created"

    file_size_mb = os.path.getsize(html_path) / (1024 * 1024)
    print(f"Exported HTML: {html_path} ({file_size_mb:.2f} MB)")

    print("\n[PASS] TEST PASSED")
    return labeled


def test_save_synthetic_zstack():
    """Save synthetic z-stack for manual testing in Streamlit."""
    print("\n" + "="*70)
    print("TEST 5: Save Synthetic Z-stack for Streamlit Testing")
    print("="*70)

    # Create realistic test data
    shape = (40, 256, 256)  # 40 slices, 256×256 pixels

    # Create 5 mitochondria with varying morphologies
    sphere1 = create_sphere((10, 64, 64), radius=8, shape=shape)  # Globular
    sphere2 = create_sphere((10, 192, 192), radius=6, shape=shape)  # Smaller globular

    # Elongated (ellipsoid along Z-axis = tubular)
    ellipsoid1 = create_ellipsoid((25, 128, 64), radii=(15, 6, 6), shape=shape)

    # Elongated (ellipsoid along X-axis = tubular)
    ellipsoid2 = create_ellipsoid((30, 64, 160), radii=(6, 6, 15), shape=shape)

    # Medium sphere
    sphere3 = create_sphere((30, 192, 96), radius=7, shape=shape)

    # Combine (use bitwise OR to avoid overlap)
    combined = np.maximum.reduce([sphere1, sphere2, ellipsoid1, ellipsoid2, sphere3])

    # Convert to binary mask (0 or 255 for visibility)
    binary_stack = (combined * 255).astype(np.uint8)

    # Save as TIFF
    output_dir = "test_output"
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "synthetic_mitochondria_zstack.tif")
    tifffile.imwrite(output_path, binary_stack)

    print(f"Saved synthetic z-stack: {output_path}")
    print(f"Shape: {binary_stack.shape} (Z×Y×X)")
    print(f"File size: {os.path.getsize(output_path) / 1024:.1f} KB")

    # Label and analyze
    labeled, num_found = label_3d_mitochondria(combined, connectivity=3)
    print(f"\nLabeled {num_found} mitochondria")

    voxel_size = (0.5, 0.2, 0.2)
    props = measure_3d_regionprops(labeled, voxel_size, min_volume_um3=0.0)

    print("\nMorphological properties:")
    print(props[['label', 'volume_um3', 'sphericity', 'compactness']])

    print("\n[PASS] TEST PASSED")
    print(f"\n[INFO] Use this file for Streamlit testing:")
    print(f"   {os.path.abspath(output_path)}")

    return output_path


def run_all_tests():
    """Run all test cases."""
    print("\n" + "="*70)
    print("RUNNING ALL 3D MORPHOLOGY TESTS")
    print("="*70)

    try:
        test_single_sphere()
        test_multiple_spheres()
        test_anisotropic_voxels()
        test_visualization_export()
        test_save_synthetic_zstack()

        print("\n" + "="*70)
        print("[PASS] ALL TESTS PASSED")
        print("="*70)

    except AssertionError as e:
        print(f"\n[FAIL] TEST FAILED: {e}")
        raise

    except Exception as e:
        print(f"\n[ERROR] UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    run_all_tests()
