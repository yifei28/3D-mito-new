# 3D Morphology Analysis Module

## Overview

This module provides **true 3D volumetric analysis** of mitochondrial networks from confocal z-stack images, addressing the critical limitation that 2D analysis can lead to contradictory biological conclusions.

## Features

- ✅ **3D Connected Component Labeling** - 26-connectivity for tubular networks
- ✅ **True 3D Volume** - Accounts for anisotropic voxel spacing (Z ≠ XY)
- ✅ **Surface Area** - Marching cubes algorithm (gold standard)
- ✅ **Shape Metrics** - Sphericity and compactness
- ✅ **Interactive 3D Visualization** - Each mitochondrion in distinct color
- ✅ **Streamlit Integration** - User-friendly web interface

## Quick Start

### Command Line Usage

```python
import tifffile
from core.morphology_3d import label_3d_mitochondria, measure_3d_regionprops
from core.visualization_3d import visualize_labeled_mitochondria_plotly

# Load binary z-stack
binary_stack = tifffile.imread("segmented.tif") > 0

# Label mitochondria in 3D
labeled, count = label_3d_mitochondria(binary_stack, connectivity=3)
print(f"Found {count} mitochondria")

# Calculate morphological properties
voxel_size = (0.5, 0.2, 0.2)  # Z, Y, X in micrometers
props = measure_3d_regionprops(labeled, voxel_size=voxel_size)
print(props)

# Create interactive 3D visualization
fig = visualize_labeled_mitochondria_plotly(labeled, voxel_size=voxel_size)
fig.show()
```

### Streamlit Interface

1. Start Streamlit:
```bash
streamlit run app.py
```

2. Navigate to **"Analysis"** tab
3. Upload or select z-stack images
4. Configure voxel spacing (critical for accuracy!)
5. Click **"Run 3D Analysis"**
6. Download CSV results + interactive HTML visualization

## Logging

The module uses Python's `logging` module for debugging:

```python
import logging

# Enable debug logging
logging.basicConfig(level=logging.DEBUG)

# Or INFO for less verbose output
logging.basicConfig(level=logging.INFO)
```

### Log Levels

- **INFO**: High-level progress (number of mitochondria, volume ranges)
- **DEBUG**: Detailed per-mitochondrion processing
- **WARNING**: Skipped objects or failures
- **ERROR**: Critical failures

### Example Log Output

```
[INFO] morphology_3d: Labeling 3D mitochondria: shape=(40, 256, 256), connectivity=3
[INFO] morphology_3d: Initial labeling: 5 components found
[INFO] morphology_3d: Final: 5 mitochondria labeled
[INFO] morphology_3d: Measuring 3D regionprops for 5 mitochondria (voxel_size=(0.5, 0.2, 0.2), min_volume=0.1 um^3)
[DEBUG] morphology_3d: Processing mitochondrion 1/5 (label=1)
[INFO] morphology_3d: Successfully measured 5 mitochondria
[INFO] morphology_3d: Volume range: 18.50 - 44.62 um^3
[INFO] morphology_3d: Mean sphericity: 0.782
[INFO] visualization_3d: Creating 3D visualization for 5 mitochondria (voxel_size=(0.5, 0.2, 0.2), opacity=0.8, colormap=hsv)
[INFO] visualization_3d: 3D visualization created successfully: 5 meshes rendered
```

## Critical Parameters

### Voxel Spacing

**CRITICAL:** Confocal microscopy has anisotropic voxels!

| Microscope Type | Z-spacing (μm/slice) | XY-spacing (μm/pixel) |
|----------------|---------------------|---------------------|
| **Confocal** | 0.3 - 0.5 | 0.1 - 0.2 |
| **Widefield** | 0.2 - 0.3 | 0.15 - 0.25 |
| **STED/Super-res** | 0.1 - 0.2 | 0.02 - 0.05 |

**Failure to specify correct Z-spacing will drastically underestimate volume!**

### Connectivity

- **26-connectivity** (face+edge+corner) - **Recommended** for tubular networks
- **18-connectivity** (face+edge) - For less connected structures
- **6-connectivity** (face only) - Rarely used

### Minimum Volume Threshold

Filter out noise/debris by setting minimum volume (default: 0.1 μm³)

## Output Metrics

### Per-Mitochondrion DataFrame

| Column | Description | Units |
|--------|-------------|-------|
| `label` | Mitochondrion ID | - |
| `volume_um3` | 3D volume | μm³ |
| `surface_area_um2` | 3D surface area | μm² |
| `sphericity` | Shape metric (1 = sphere) | 0-1 |
| `compactness` | Volume/surface area | μm |
| `surface_to_volume_ratio` | Surface area/volume | 1/μm |

### Biological Interpretation

- **Globular mitochondria**: High sphericity (>0.8), small volume
- **Tubular mitochondria**: Low sphericity (<0.6), large volume
- **Fragmented networks**: Many small objects, high surface/volume ratio
- **Fused networks**: Fewer large objects, low surface/volume ratio

## Testing

Run comprehensive test suite:

```bash
cd core
python test_morphology_3d.py
```

**Test Coverage:**
- ✅ Single sphere validation (volume/surface area/sphericity)
- ✅ Multiple spheres (labeling accuracy)
- ✅ Anisotropic voxels (realistic confocal settings)
- ✅ 3D visualization export
- ✅ Synthetic z-stack generation

**Test file for manual Streamlit testing:**
```
core/test_output/synthetic_mitochondria_zstack.tif
```

## Troubleshooting

### Common Issues

**1. "Object too small for marching cubes"**
- Increase minimum volume threshold
- Check voxel spacing (may be counting in voxels instead of μm³)

**2. "Marching cubes failed"**
- Object shape is too irregular
- Try adjusting connectivity parameter
- Check for single-voxel artifacts

**3. Low sphericity for known spherical objects**
- Normal! Marching cubes on voxelized spheres has ~5-10% error
- Increase resolution for better accuracy

**4. Volume drastically wrong**
- **Most common cause:** Forgot to set Z-spacing!
- Check `voxel_size` parameter: `(Z, Y, X)` not `(X, Y, Z)`
- Verify microscope metadata

### Enable Debug Logging in Streamlit

Add to `app.py`:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

Then check terminal/console output while running Streamlit.

## API Reference

### morphology_3d.py

- `label_3d_mitochondria(binary_3d, connectivity=3, min_volume_voxels=10)`
- `measure_3d_volume(binary_3d, voxel_size=(1,1,1))`
- `measure_3d_surface_area(binary_3d, voxel_size=(1,1,1), level=0.5)`
- `calculate_sphericity(volume, surface_area)`
- `calculate_compactness(volume, surface_area)`
- `measure_3d_regionprops(labeled_3d, voxel_size=(1,1,1), min_volume_um3=0.1)`

### visualization_3d.py

- `visualize_labeled_mitochondria_plotly(labeled_3d, voxel_size=(1,1,1), opacity=0.8, colormap='hsv', max_mitochondria=None)`
- `generate_distinct_colors(n, colormap='hsv')`
- `export_interactive_html(fig, filename, include_plotlyjs=True)`

## References

1. **Marching Cubes Algorithm**
   Lorensen & Cline (1987) Computer Graphics 21(4): 163-169

2. **3D Mitochondrial Morphology**
   Lihavainen et al. (2017) PLoS Comput Biol 13(2): e1005036

3. **Importance of 3D Analysis**
   例: Drp1 knockout cells appeared "fragmented" in 2D but were actually "dissolved network" in 3D - contradictory conclusions!

## License

Part of the MoDL (Mitochondrial Deep Learning) project.
