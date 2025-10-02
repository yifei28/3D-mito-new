# 3D Visualization Implementation Summary

## Added Requirement

**Interactive 3D visualization of labeled mitochondrial networks with each mitochondrion in a different color.**

---

## Implementation Approach

### Two Options Provided:

## Option 1: Plotly ⭐ **RECOMMENDED for MoDL**

### Why Plotly?

✅ **Perfect for Streamlit:**
- Direct integration: `st.plotly_chart(fig)`
- No server setup required
- Works out-of-the-box

✅ **Interactive:**
- Rotate, zoom, pan with mouse
- Hover tooltips showing mitochondrion ID
- Toggle visibility in legend

✅ **Lightweight:**
- Browser-based rendering
- No VTK dependency (already have plotly in requirements)
- Exports to standalone HTML (~3MB with full plotly.js)

✅ **Professional:**
- Publication-quality visualizations
- Customizable colors, opacity, layout
- Multiple trace types (Mesh3d, Isosurface, Scatter3d)

### Key Functions:

1. **`visualize_labeled_mitochondria_plotly()`**
   - Creates interactive 3D figure
   - Each mitochondrion = separate `go.Mesh3d` trace
   - Distinct colors via HSV color space
   - Returns `plotly.graph_objects.Figure`

2. **`generate_distinct_colors()`**
   - Generates N visually distinct colors
   - Uses HSV color wheel for maximum separation
   - Supports qualitative palettes (Set3, Plotly, D3)

3. **`export_interactive_html()`**
   - Saves figure to standalone HTML
   - Options: CDN (small file) or embedded (offline viewing)
   - Share visualizations with collaborators

---

## Option 2: PyVista (For Desktop Apps)

### Why PyVista?

✅ **Professional-grade:**
- Based on VTK (industry standard)
- Publication-quality rendering
- Advanced features (clipping planes, slicing, etc.)

✅ **High performance:**
- Faster for large datasets (>100 mitochondria)
- GPU-accelerated rendering
- Better for real-time interaction

❌ **Streamlit limitations:**
- Harder to embed (requires screenshots or server mode)
- Additional dependency (VTK ~50MB)
- More setup required

### Key Functions:

1. **`visualize_labeled_mitochondria_pyvista()`**
   - Creates PyVista plotter
   - Each mitochondrion = separate PolyData mesh
   - Smooth shading, professional lighting
   - Can export to PNG, PDF, OBJ, STL

2. **`generate_distinct_colors_pyvista()`**
   - Uses matplotlib colormaps (tab20, hsv)
   - Returns hex color strings

---

## Technical Details

### Color Generation Strategy

**HSV Color Space** (Hue-Saturation-Value):
- Hues spread evenly around color wheel (0° to 360°)
- High saturation (0.8) for vivid colors
- High value (0.9) for brightness
- Formula: `hue = i / n` for i=0 to n-1

**Why HSV?**
- Maximizes visual distinction between adjacent colors
- Perceptually uniform
- Easy to generate programmatically

### Marching Cubes Integration

Both implementations use `skimage.measure.marching_cubes()`:
```python
verts, faces, normals, values = measure.marching_cubes(
    binary_mask,
    level=0.5,
    spacing=voxel_size,  # Critical for anisotropic voxels!
    allow_degenerate=False
)
```

**Output:**
- `verts`: (N, 3) array of vertex coordinates
- `faces`: (M, 3) array of triangle vertex indices
- `normals`: (N, 3) array of vertex normals
- `values`: (N,) array of interpolated values

**Plotly format:**
```python
go.Mesh3d(
    x=verts[:, 0],  # X coordinates
    y=verts[:, 1],  # Y coordinates
    z=verts[:, 2],  # Z coordinates
    i=faces[:, 0],  # Triangle vertex 1
    j=faces[:, 1],  # Triangle vertex 2
    k=faces[:, 2],  # Triangle vertex 3
    color='rgb(255, 0, 0)'
)
```

**PyVista format:**
```python
# Need to prepend face count (3 for triangles)
pv_faces = np.hstack([[3] + list(face) for face in faces])
mesh = pv.PolyData(verts, pv_faces)
```

---

## Usage Examples

### Example 1: Basic Plotly Visualization

```python
from core.morphology_3d import label_3d_mitochondria
from core.visualization_3d import visualize_labeled_mitochondria_plotly
import tifffile

# Load segmented z-stack
binary_stack = tifffile.imread("final_images/cells.tif") > 0

# Label in 3D
labeled, count = label_3d_mitochondria(binary_stack, connectivity=3)
print(f"Found {count} mitochondria")

# Visualize
fig = visualize_labeled_mitochondria_plotly(
    labeled,
    voxel_size=(0.5, 0.2, 0.2),  # Confocal typical
    opacity=0.8,
    colormap='hsv'
)

# Display (standalone)
fig.show()

# Or in Streamlit
import streamlit as st
st.plotly_chart(fig, use_container_width=True)
```

### Example 2: Export for Sharing

```python
from core.visualization_3d import export_interactive_html

# Create visualization
fig = visualize_labeled_mitochondria_plotly(labeled)

# Export to HTML
export_interactive_html(
    fig,
    'mitochondria_3d.html',
    include_plotlyjs=True  # Full offline version
)

# Share this HTML file - opens in any browser!
```

### Example 3: Streamlit Integration

```python
# In app.py, Analysis tab

st.header("3D Mitochondrial Network Visualization")

# User controls
opacity = st.slider("Opacity", 0.0, 1.0, 0.8, 0.1)
colormap = st.selectbox("Color Scheme", ['hsv', 'rainbow', 'qualitative'])

# Visualize
if st.button("Generate 3D Visualization"):
    with st.spinner("Extracting 3D meshes..."):
        fig = visualize_labeled_mitochondria_plotly(
            labeled_stack,
            voxel_size=voxel_size,
            opacity=opacity,
            colormap=colormap
        )

    st.plotly_chart(fig, use_container_width=True)

    # Export button
    if st.button("Download Interactive HTML"):
        export_interactive_html(fig, "mito_3d.html", include_plotlyjs=True)
        with open("mito_3d.html", 'rb') as f:
            st.download_button(
                "📥 Download",
                data=f,
                file_name="mitochondria_3d.html",
                mime="text/html"
            )
```

---

## Performance Considerations

### Bottlenecks

1. **Marching cubes**: ~1-2 seconds per mitochondrion
2. **Mesh rendering**: ~0.1 seconds per mesh in browser

### For Large Datasets (>100 mitochondria)

**Option A: Limit visualization**
```python
# Show only top 50 by volume
props = measure_3d_regionprops(labeled)
top_labels = props.nlargest(50, 'volume')['label'].values
labeled_filtered = np.where(np.isin(labeled, top_labels), labeled, 0)
```

**Option B: Reduce mesh resolution**
```python
# Downsample before marching cubes
from scipy.ndimage import zoom
labeled_small = zoom(labeled, 0.5, order=0)  # 50% resolution
```

**Option C: Use level-of-detail**
```python
# Simpler mesh for small objects
verts, faces = measure.marching_cubes(mask, step_size=2)  # Coarser
```

---

## Dependencies

### Already in MoDL requirements.txt:
- ✅ `plotly` - Main visualization library
- ✅ `numpy` - Array operations
- ✅ `scikit-image` - Marching cubes

### Standard library:
- ✅ `colorsys` - HSV to RGB conversion

### Optional (for PyVista):
- ⚪ `pyvista` - Professional 3D visualization
- ⚪ `vtk` - Visualization toolkit (PyVista dependency)

**Recommendation:** Stick with Plotly (already installed) for Phase 1.

---

## Testing

### Test Visualization Functions

```python
def test_visualization_synthetic():
    """Test visualization with synthetic data."""
    # Create 3 spheres
    labeled = np.zeros((50, 100, 100), dtype=int)
    # Sphere 1
    z, y, x = np.ogrid[:50, :100, :100]
    labeled[(z-10)**2 + (y-30)**2 + (x-30)**2 < 5**2] = 1
    # Sphere 2
    labeled[(z-10)**2 + (y-70)**2 + (x-70)**2 < 8**2] = 2
    # Sphere 3
    labeled[(z-30)**2 + (y-50)**2 + (x-50)**2 < 6**2] = 3

    # Visualize
    fig = visualize_labeled_mitochondria_plotly(labeled)

    # Check
    assert len(fig.data) == 3  # 3 meshes
    assert all(trace.type == 'mesh3d' for trace in fig.data)

    # Save for manual inspection
    export_interactive_html(fig, 'test_viz_3_spheres.html')
```

---

## Advantages of This Implementation

### 1. **Dual-Purpose Meshes**
Marching cubes already used for surface area calculation, so visualization reuses same mesh extraction logic. No duplicate computation!

### 2. **Interactive Exploration**
Users can:
- Rotate to see all angles
- Zoom into specific mitochondria
- Toggle individual mitochondria on/off (via legend)
- Hover for ID and properties

### 3. **Publication Ready**
Export high-resolution images:
```python
fig.write_image("figure_3d.png", width=1920, height=1080, scale=2)
```

### 4. **Shareable**
Export standalone HTML that works offline:
```python
export_interactive_html(fig, 'supp_figure_3d.html', include_plotlyjs=True)
```
Perfect for supplementary materials!

---

## Next Steps

1. ✅ Implementation plan updated with visualization requirement
2. ⬜ Implement `core/visualization_3d.py` module
3. ⬜ Add visualization to Streamlit Analysis tab
4. ⬜ Test with real mitochondrial data
5. ⬜ Optimize for large datasets (>50 mitochondria)
6. ⬜ Add export options (PNG, PDF, HTML)

---

## Comparison Table

| Feature | Plotly | PyVista |
|---------|--------|---------|
| **Streamlit Integration** | ⭐⭐⭐⭐⭐ Direct | ⭐⭐ Screenshot mode |
| **Interactivity** | ⭐⭐⭐⭐ Browser-based | ⭐⭐⭐⭐⭐ Native |
| **Setup Complexity** | ⭐⭐⭐⭐⭐ Zero config | ⭐⭐ VTK install |
| **Performance (>100 objects)** | ⭐⭐⭐ Acceptable | ⭐⭐⭐⭐⭐ Excellent |
| **Rendering Quality** | ⭐⭐⭐⭐ Very good | ⭐⭐⭐⭐⭐ Professional |
| **Export Options** | ⭐⭐⭐⭐⭐ HTML, PNG, PDF | ⭐⭐⭐⭐⭐ Many formats |
| **File Size** | ⭐⭐⭐ ~3MB HTML | ⭐⭐⭐⭐ Smaller PNGs |
| **Learning Curve** | ⭐⭐⭐⭐ Easy | ⭐⭐⭐ Moderate |
| **Dependencies** | Already installed | Need to add |

**Winner for MoDL: Plotly** ⭐

---

**Document Version:** 1.0
**Date:** 2025-09-30
**Status:** Ready for Implementation
