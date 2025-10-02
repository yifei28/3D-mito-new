# 3D Analysis: Literature Requirements vs. MoDL Current Capabilities

## Executive Summary

This document compares the 3D mitochondrial analysis capabilities recommended by the literature review against what MoDL currently provides, and outlines what functions need to be implemented.

---

## Literature Requirements for 3D Analysis

Based on the comprehensive literature review (MITOCHONDRIAL_ANALYSIS_LITERATURE_REVIEW.md), here are the **required functions for 3D mitochondrial analysis**:

### Priority 1: Core 3D Morphological Parameters

#### Shape Metrics
1. **Volume** (voxels, μm³)
   - True 3D volume calculation from z-stack
   - Formula: Sum of all voxels × voxel_volume

2. **Surface Area** (voxels, μm²)
   - 3D surface extraction using marching cubes
   - More accurate than summing slice perimeters

3. **Sphericity** (0-1, 1=perfect sphere)
   - Formula: `(π^(1/3) × (6V)^(2/3)) / SA`
   - Measures how close to spherical

4. **Ellipticity** (3D aspect ratio)
   - Ratio of principal axes in 3D
   - Distinguishes spherical vs. elongated

5. **Compactness**
   - Formula: `Volume / Surface_Area`
   - Related to sphericity

#### Intensity Parameters (3D)
6. **Mean 3D Intensity**
7. **Median 3D Intensity**
8. **Standard Deviation 3D**
9. **Integrated Density 3D** (total signal)

### Priority 2: Network Analysis (3D)

Critical for understanding mitochondrial connectivity:

10. **3D Skeleton Extraction**
    - Use `skimage.morphology.skeletonize_3d()`
    - Medial axis transform through 3D volume

11. **Total Skeleton Length** (μm)
    - Sum of all skeleton voxels × spacing

12. **Number of Branches**
    - Count individual branch segments

13. **Number of Branch Points** (junctions)
    - 3D junction detection

14. **Branch Length Distribution**
    - Mean, median, std of branch lengths

15. **Branch Diameter Distribution**
    - Average thickness along branches

16. **Connectivity Index**
    - `Branch_Points / Total_Mitochondria_Count`

17. **Network Fragmentation Index**
    - `Isolated_Mitochondria / Total_Count`

18. **Network Complexity**
    - `Branches / Total_Network_Volume`

### Priority 3: Advanced 3D Features

19. **Fractal Dimension** (3D box-counting)
20. **Lacunarity** (texture measure)
21. **3D Texture Analysis** (GLCM in 3D)
22. **Spatial Distribution**
    - Distance from nucleus
    - Perinuclear vs. peripheral
    - Clustering index

### Priority 4: Classification

23. **Morphological Subtype Classification**
    - Globular/Punctate
    - Short tubular
    - Long tubular
    - Branched/Networked
    - Fragmented
    - Swollen

---

## MoDL Current Capabilities

Based on analysis of `MoDL_pre/morphology analysis.py` and `function_prediction.py`, MoDL currently provides **103 features**, but they are **2D-based** (per-slice analysis).

### Currently Implemented (2D Per-Slice)

#### Basic Shape Metrics (2D) ✅
1. **Area** - `mito_area`
2. **Perimeter** - `mito_perimeter`
3. **Eccentricity** - `mito_eccentricity`
4. **Equivalent Diameter** - `mito_equi_diameter`
5. **Major Axis Length** - `mito_major_axis`
6. **Minor Axis Length** - `mito_minor_axis`
7. **Orientation** - `mito_orientation`
8. **Extent** - `mito_extent`
9. **Solidity** - `mito_solidity`
10. **Euler Number** - `mito_euler_number` (topology)

#### Derived Shape Metrics (2D) ✅
11. **Form Factor** - `mito_form_factor = (Perimeter² / Area) / (4π)`
12. **Roundness** - `mito_roundness = (4/π) × (Area / Major_Axis²)`
13. **Aspect Ratio** - Implicit in `major_axis / minor_axis`

#### Spatial Distribution (2D) ✅
14. **Centroid X** - `mito_centroid_x`
15. **Centroid Y** - `mito_centroid_y`
16. **Distance from Origin** - `mito_distance = sqrt(x² + y²)`
17. **Weighted Centroid X** - `mito_weighted_cent_x` (area-weighted)
18. **Weighted Centroid Y** - `mito_weighted_cent_y`
19. **Weighted Distance** - `mito_weighted_distance`

#### Statistical Moments ✅
20. **Kurtosis X, Y, Squared** - `cell_kurtosis_x/y/squared`
21. **Weighted Kurtosis X, Y, Squared** - `cell_weighted_kurtosis_x/y/squared`
22. **Skewness X, Y, Squared** - `cell_skewness_x/y/squared`
23. **Weighted Skewness X, Y, Squared** - `cell_weighted_skewness_x/y/squared`

#### Network/Branch Analysis (2D Skeleton) ✅
24. **Branch Count** - `mito_branch_count`
25. **Total Branch Length** - `mito_total_branch_length`
26. **Mean Branch Length** - `mito_mean_branch_length`
27. **Median Branch Length** - `mito_median_branch_length`
28. **Std Branch Length** - `mito_std_branch_length`
29. **Mean Branch Angle** - `mito_mean_branch_angle`
30. **Median Branch Angle** - `mito_median_branch_angle`
31. **Std Branch Angle** - `mito_std_branch_angle`

#### Density/Intensity Metrics ✅
32. **Total Density** - `mito_total_density` (sum of distance transform)
33. **Average Density** - `mito_average_density`
34. **Median Density** - `mito_median_density`

#### Network-Level Metrics ✅
35. **Network Orientation** - `cell_network_orientation`
36. **Network Major Axis** - `cell_network_major_axis`
37. **Network Minor Axis** - `cell_network_minor_axis`
38. **Network Eccentricity** - `cell_network_eccentricity`
39. **Network Effective Extent** - `cell_network_effective_extent`
40. **Network Effective Solidity** - `cell_network_effective_solidity`
41. **Network Fractal Dimension** - `cell_network_fractal_dimension` (2D box-counting)

### Aggregation
All metrics calculated as **mean, median, std** across mitochondria per image → **103 features total**

---

## Critical Gap Analysis

### ❌ MISSING: True 3D Analysis

MoDL currently processes **z-stacks slice-by-slice** then combines them, but does **NOT** perform true 3D volumetric analysis:

#### What's Missing:

1. **No 3D Volume Calculation**
   - Currently: Sums 2D areas across slices
   - Should: True 3D voxel counting with z-spacing

2. **No 3D Surface Area**
   - Currently: Not calculated
   - Should: Marching cubes surface extraction

3. **No 3D Sphericity**
   - Currently: Not calculated
   - Should: `(π^(1/3) × (6V)^(2/3)) / SA`

4. **No 3D Skeleton**
   - Currently: 2D skeleton per slice
   - Should: `skimage.morphology.skeletonize_3d()` on full z-stack

5. **No 3D Connectivity Analysis**
   - Currently: Each slice analyzed independently
   - Should: Track mitochondria across z-slices (same object in adjacent slices)

6. **No 3D Branch Points**
   - Currently: 2D branch detection per slice
   - Should: True 3D junction detection

7. **No Morphological Classification**
   - Currently: Only raw features
   - Should: Classify into globular, tubular, branched, etc.

### ⚠️ LIMITATION: 2D Approximations

According to the literature (Paper #5: "2D vs 3D Analysis"):

> **"2D MIC projections can misrepresent morphology"**
> - Overlapping mitochondria appear fused
> - Axial crossings create artifacts
> - Can lead to contradictory conclusions

**Example from Literature:**
- Drp1 knockout MEF cells:
  - **2D analysis:** Appeared fragmented
  - **3D analysis:** Network dissolved but individual size unchanged
  - **Conclusion:** Completely different biological interpretation!

### ✅ STRENGTHS: Comprehensive 2D Features

MoDL's current implementation is excellent for **2D analysis**:
- 103 features is more comprehensive than many tools
- Includes advanced metrics (fractal dimension, branch angles, statistical moments)
- Network analysis at cell level (not just individual mitochondria)
- Well-structured aggregation (mean/median/std)

---

## Required Functions for True 3D Analysis

Based on the gap analysis, here are the **specific functions needed**:

### 1. Core 3D Morphology Module

```python
def measure_3d_volume(binary_3d, voxel_size):
    """
    Calculate true 3D volume.

    Parameters:
    - binary_3d: 3D numpy array (Z, Y, X)
    - voxel_size: (z_spacing, y_spacing, x_spacing) in μm

    Returns:
    - volume in μm³
    """
    pass

def measure_3d_surface_area(binary_3d, voxel_size):
    """
    Calculate 3D surface area using marching cubes.

    Uses skimage.measure.marching_cubes() to extract surface mesh.

    Returns:
    - surface_area in μm²
    """
    pass

def calculate_sphericity(volume, surface_area):
    """
    Sphericity = (π^(1/3) × (6V)^(2/3)) / SA

    Returns:
    - sphericity (0-1, 1=perfect sphere)
    """
    pass

def calculate_compactness(volume, surface_area):
    """
    Compactness = Volume / Surface_Area

    Returns:
    - compactness value
    """
    pass

def measure_3d_ellipticity(binary_3d):
    """
    Calculate 3D aspect ratio from principal axes.

    Uses PCA or moment analysis to find principal axes.

    Returns:
    - ellipticity (longest_axis / shortest_axis)
    """
    pass
```

### 2. 3D Skeleton and Network Analysis Module

```python
def extract_3d_skeleton(binary_3d):
    """
    Extract 3D skeleton using skimage.morphology.skeletonize_3d().

    Returns:
    - skeleton_3d: binary 3D array of skeleton
    """
    pass

def measure_skeleton_length_3d(skeleton_3d, voxel_size):
    """
    Calculate total skeleton length in 3D.

    Accounts for diagonal connections.

    Returns:
    - length in μm
    """
    pass

def detect_3d_branch_points(skeleton_3d):
    """
    Detect branch points (junctions) in 3D skeleton.

    Uses 26-connectivity to find voxels with >2 neighbors.

    Returns:
    - list of (z, y, x) coordinates
    - count of branch points
    """
    pass

def analyze_3d_branches(skeleton_3d, branch_points):
    """
    Extract individual branches and analyze them.

    Returns:
    - branch_count: number of branches
    - branch_lengths: list of lengths
    - branch_diameters: list of average diameters (from distance transform)
    """
    pass

def calculate_connectivity_index(num_branch_points, num_mitochondria):
    """
    Connectivity_Index = Branch_Points / Total_Mitochondria

    Returns:
    - connectivity index (0 = fully fragmented, >1 = highly connected)
    """
    pass

def calculate_fragmentation_index(binary_3d):
    """
    Identify isolated vs. connected mitochondria.

    Fragmentation_Index = Isolated_Count / Total_Count

    Returns:
    - fragmentation_index (0-1)
    """
    pass
```

### 3. 3D Connected Component Analysis Module

```python
def label_3d_mitochondria(binary_3d, connectivity=3):
    """
    Label connected components in 3D.

    Uses scipy.ndimage.label() with 3D connectivity.
    connectivity=3 uses 26-connectivity (face, edge, corner neighbors)

    Returns:
    - labeled_3d: array with unique integer per mitochondrion
    - num_mitochondria: count
    """
    pass

def measure_3d_regionprops(labeled_3d, intensity_3d=None, voxel_size=(1,1,1)):
    """
    Extract 3D region properties for each labeled mitochondrion.

    For each mitochondrion:
    - Volume
    - Surface area
    - Centroid (z, y, x)
    - Bounding box
    - Sphericity
    - Ellipticity
    - Mean/median/std intensity (if intensity_3d provided)

    Returns:
    - DataFrame with one row per mitochondrion
    """
    pass
```

### 4. Classification Module

```python
def classify_mitochondrial_morphology(features_dict):
    """
    Classify mitochondrion into morphological subtype.

    Based on literature (Paper #6), classify into:
    1. Globular: Sphericity >0.7, Ellipticity <2
    2. Short tubular: Ellipticity 2-4, Branch_points=0
    3. Long tubular: Ellipticity >4, Branch_points=0
    4. Branched: Branch_points >0, Ellipticity <6
    5. Networked: Branch_points >2, high connectivity
    6. Swollen: Volume >90th percentile, Sphericity >0.6

    Returns:
    - classification string
    """
    pass

def classify_network_phenotype(connectivity_index, fragmentation_index):
    """
    Classify overall network phenotype.

    Based on literature:
    - Fragmented: connectivity <0.1
    - Intermediate: connectivity 0.1-0.5
    - Networked: connectivity >0.5

    Returns:
    - phenotype string
    """
    pass
```

### 5. Advanced 3D Features Module

```python
def calculate_3d_fractal_dimension(binary_3d):
    """
    3D box-counting fractal dimension.

    Similar to current 2D implementation but extends to 3D.

    Returns:
    - fractal_dimension
    """
    pass

def calculate_3d_lacunarity(binary_3d):
    """
    Measure texture/heterogeneity in 3D.

    Returns:
    - lacunarity value
    """
    pass

def analyze_spatial_distribution_3d(centroids, nucleus_center=None):
    """
    Analyze spatial distribution of mitochondria in 3D.

    If nucleus_center provided:
    - Distance from nucleus
    - Perinuclear vs. peripheral classification

    Returns:
    - distance_from_nucleus (per mitochondrion)
    - clustering_index
    """
    pass

def calculate_3d_texture_glcm(intensity_3d, mask_3d):
    """
    3D GLCM texture analysis.

    Calculates in multiple 3D directions.

    Returns:
    - contrast, correlation, energy, homogeneity, entropy
    """
    pass
```

### 6. Intensity Analysis Module (3D)

```python
def measure_3d_intensity_features(intensity_3d, mask_3d):
    """
    Extract intensity features from 3D volume.

    For each labeled region in mask_3d:
    - Mean intensity
    - Median intensity
    - Std intensity
    - Min/Max intensity
    - Integrated density (total signal)

    Returns:
    - DataFrame with intensity metrics per mitochondrion
    """
    pass
```

### 7. Comparison and Validation Module

```python
def compare_2d_vs_3d(binary_3d, voxel_size):
    """
    Calculate both 2D and 3D metrics for comparison.

    Useful for validating and understanding differences.

    Returns:
    - dict with '2d_metrics' and '3d_metrics'
    """
    pass
```

---

## Implementation Roadmap

### Phase 1: Core 3D Morphology (MVP)
**Goal:** Enable basic true 3D analysis

**Functions to implement:**
1. `label_3d_mitochondria()` - 3D connected components
2. `measure_3d_volume()` - True volume calculation
3. `measure_3d_surface_area()` - Marching cubes
4. `calculate_sphericity()` - Shape metric
5. `measure_3d_regionprops()` - Batch processing
6. CSV export with 3D metrics

**Estimated effort:** 2-3 weeks

**Testing:**
- Synthetic shapes (spheres, ellipsoids, tubes)
- Compare against known volumes
- Benchmark against Mito Hacker, MiNA

### Phase 2: 3D Network Analysis
**Goal:** Understand connectivity

**Functions to implement:**
1. `extract_3d_skeleton()` - 3D skeletonization
2. `measure_skeleton_length_3d()` - True network length
3. `detect_3d_branch_points()` - Junction detection
4. `analyze_3d_branches()` - Branch metrics
5. `calculate_connectivity_index()` - Phenotype metrics
6. `calculate_fragmentation_index()`

**Estimated effort:** 2-3 weeks

**Testing:**
- Known branched structures
- Compare 2D vs 3D branch detection
- Validate against manual annotations

### Phase 3: Classification and Advanced Features
**Goal:** Enable phenotyping

**Functions to implement:**
1. `classify_mitochondrial_morphology()` - Rule-based
2. `classify_network_phenotype()` - Cell-level
3. `calculate_3d_fractal_dimension()` - Complexity
4. `analyze_spatial_distribution_3d()` - Localization
5. Visualization overlays

**Estimated effort:** 2 weeks

### Phase 4: Integration with Streamlit
**Goal:** User-friendly interface

**Features:**
1. Upload segmented z-stacks
2. Configure voxel spacing (critical for μm units!)
3. Select 2D, 3D, or both analysis modes
4. Interactive visualizations
5. Export results (CSV, Excel)
6. Comparison plots (2D vs 3D)

**Estimated effort:** 2 weeks

### Phase 5: Validation and Optimization
**Goal:** Publication-ready

1. Benchmark against literature datasets
2. Performance optimization (GPU acceleration for large z-stacks)
3. Documentation and tutorials
4. Unit tests and CI/CD

**Estimated effort:** 2 weeks

**Total estimated effort:** 10-12 weeks (2.5-3 months)

---

## Key Differences: 2D vs 3D

| Metric | 2D (Current) | 3D (Required) | Impact |
|--------|--------------|---------------|--------|
| **Volume** | Sum of 2D areas | True 3D voxel count | More accurate |
| **Surface Area** | Sum of 2D perimeters | Marching cubes 3D | Accounts for z-dimension |
| **Skeleton** | Per-slice 2D | Continuous 3D | Captures true connectivity |
| **Branch Points** | Per-slice junctions | True 3D junctions | Avoids counting same junction multiple times |
| **Connectivity** | Approximation | True network topology | Critical for phenotyping |
| **Overlaps** | Appear merged | Properly separated | Accurate count |
| **Interpretation** | Can mislead | Biologically accurate | Essential for non-flat cells |

---

## Recommended Libraries

### Core Dependencies (Already in requirements.txt)
- ✅ `scikit-image` - has `skeletonize_3d()`, `marching_cubes()`, `measure.regionprops()`
- ✅ `scipy` - has `ndimage.label()` for 3D
- ✅ `numpy` - core array operations
- ✅ `pandas` - data export

### Additional Dependencies (May Need to Add)
- `networkx` - for graph-based branch analysis (optional but helpful)
- `trimesh` - for advanced 3D mesh operations (optional)
- `plotly` - for 3D interactive visualizations (for Streamlit)

---

## Critical Implementation Notes

### 1. Voxel Spacing
**CRITICAL:** Must account for anisotropic voxel spacing!

Confocal z-stacks typically have:
- XY spacing: 0.1-0.2 μm/pixel
- Z spacing: 0.2-0.5 μm/slice (often 2-5× larger!)

**Implementation:**
```python
voxel_size = (z_spacing, y_spacing, x_spacing)  # in μm
volume_um3 = voxel_count * np.prod(voxel_size)
```

### 2. Memory Considerations
Large z-stacks (e.g., 50 slices × 2048×2048 pixels) can consume significant memory:
- Binary: ~200 MB per z-stack
- Labeled: ~800 MB per z-stack (32-bit labels)
- Skeleton: ~200 MB per z-stack

**Solutions:**
- Process z-stacks in chunks if needed
- Use `dtype=uint16` for labels when possible
- Offer downsampling option for very large images

### 3. Connected Component Labeling
Use appropriate connectivity:
- `connectivity=1` - face neighbors only (6-connectivity)
- `connectivity=2` - face + edge neighbors (18-connectivity)
- `connectivity=3` - face + edge + corner (26-connectivity) **← Recommended**

### 4. Skeleton Branch Detection
3D branch detection is complex:
- Need to check 26 neighbors
- Junction voxels have >2 skeleton neighbors
- May need iterative thinning to ensure single-voxel skeleton

---

## Validation Strategy

### Test Cases

1. **Synthetic Shapes:**
   - Perfect sphere (volume = 4/3πr³, sphericity = 1.0)
   - Ellipsoid (known volume formula)
   - Cylinder (known volume, ellipticity)
   - Branched tube (count branches)

2. **Real Data:**
   - Drp1 knockout MEFs (fragmented phenotype)
   - OPA1 knockout (networked phenotype)
   - Time-lapse fission/fusion

3. **Cross-validation:**
   - Compare against ImageJ/Fiji plugins
   - Compare against MiNA (MATLAB)
   - Compare against Mito Hacker

### Metrics to Validate
- Volume accuracy (within 5% of ground truth)
- Surface area (within 10% - more variable)
- Skeleton length (within 10%)
- Branch point count (exact match)
- Classification agreement (>90% with manual scoring)

---

## Summary Table: Required vs. Current

| Feature Category | Literature Requirement | MoDL Current Status | Priority |
|------------------|------------------------|---------------------|----------|
| 3D Volume | ✅ Required | ❌ Not implemented | 🔴 High |
| 3D Surface Area | ✅ Required | ❌ Not implemented | 🔴 High |
| Sphericity | ✅ Required | ❌ Not implemented | 🔴 High |
| Ellipticity (3D) | ✅ Required | ❌ Not implemented | 🔴 High |
| 3D Skeleton | ✅ Required | ❌ Only 2D | 🔴 High |
| 3D Branch Analysis | ✅ Required | ❌ Only 2D | 🔴 High |
| Connectivity Index | ✅ Required | ❌ Not implemented | 🔴 High |
| Fragmentation Index | ✅ Required | ❌ Not implemented | 🟡 Medium |
| Morphology Classification | ✅ Recommended | ❌ Not implemented | 🟡 Medium |
| 3D Fractal Dimension | ⚪ Optional | ✅ Has 2D version | 🟢 Low |
| 3D Texture (GLCM) | ⚪ Optional | ❌ Not implemented | 🟢 Low |
| Spatial Distribution | ⚪ Optional | ✅ Has 2D version | 🟢 Low |
| 2D Morphology | ✅ Required | ✅ Excellent (103 features) | ✅ Done |
| 2D Network Analysis | ✅ Required | ✅ Implemented | ✅ Done |

---

## Conclusion

**MoDL's current morphology analysis is comprehensive for 2D but lacks true 3D capabilities.**

### Strengths:
- Excellent 2D feature extraction (103 features)
- Advanced metrics (fractal dimension, branch angles, statistical moments)
- Well-structured code and data output

### Critical Gaps:
- No true 3D volume/surface area calculation
- No 3D skeleton extraction
- No 3D connectivity analysis
- No morphological classification

### Recommendation:
**Implement Phase 1 (Core 3D Morphology) as soon as possible** to enable accurate analysis of z-stack data. The current 2D approach can lead to misinterpretation, especially for networked mitochondria.

**Priority order:**
1. 3D connected component labeling
2. 3D volume and surface area
3. 3D skeleton extraction
4. 3D branch point detection
5. Classification system

Once Phase 1 is complete, MoDL will offer best-in-class mitochondrial analysis combining excellent segmentation (U-RNet+) with state-of-the-art 3D morphological analysis.

---

**Document Version:** 1.0
**Date:** 2025-09-30
**Status:** Ready for Implementation Planning
