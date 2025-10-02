# 3D Labeling Methods Guide

## Overview

The MoDL 3D analysis module offers **four different labeling methods** to handle varying mitochondrial network densities and morphologies. Choosing the right method is crucial for accurate segmentation of dense or touching mitochondria.

## When to Use Each Method

| Network Type | Recommended Method | Why? |
|--------------|-------------------|------|
| **Isolated mitochondria** | Connected Components | Fastest, simplest, accurate for well-separated objects |
| **Dense/touching network** | Watershed (Distance Transform) | Separates touching objects by finding mitochondria centers |
| **Slightly touching** | Morphological Opening | Breaks thin connections before labeling |
| **Noisy/complex morphology** | Watershed (H-minima) | Robust to noise, prevents over-segmentation |

---

## Method 1: Connected Components (Default)

### Description
Standard 3D connected component labeling using 26-connectivity (face+edge+corner neighbors).

### How It Works
- Treats all touching voxels as one object
- Simple flood-fill algorithm
- **Problem**: Merges touching mitochondria into single objects

### Best For
- ✅ Isolated, well-separated mitochondria
- ✅ Low-density networks
- ✅ When speed is critical

### Parameters
- **Connectivity**: 26 (face+edge+corner), 18 (face+edge), or 6 (face only)
- **Min volume (voxels)**: Filters out small noise objects

### Example Results
```
Input: 50 touching mitochondria
Output: 20 large merged objects ❌ UNDER-SEGMENTED
```

### When NOT to Use
- ❌ Dense networks with touching mitochondria
- ❌ Tubular networks with contact points
- ❌ Need to count individual mitochondria accurately

---

## Method 2: Watershed (Distance Transform) ⭐ RECOMMENDED for Dense Networks

### Description
Separates touching mitochondria by treating the distance transform as topography and "flooding" from mitochondria centers (local maxima).

### How It Works
1. Compute **distance transform** (distance to nearest background pixel)
2. Find **local maxima** → these are mitochondria centers
3. Use maxima as **seeds (markers)**
4. **"Flood"** from each seed until boundaries meet

### Best For
- ✅ **Dense networks** with many touching mitochondria
- ✅ Tubular mitochondria that touch at multiple points
- ✅ When accurate **mitochondria counting** is critical

### Parameters
- **Min distance between peaks**: Minimum separation between mitochondria centers (in voxels)
  - **Too small** → Over-segmentation (splits single mitochondria)
  - **Too large** → Under-segmentation (misses closely-packed mitochondria)
  - **Recommended**: 5-10 voxels for typical confocal data
- **Min volume (voxels)**: Post-segmentation noise filtering

### Example Results
```
Input: 50 touching mitochondria
Output: 48 individual mitochondria ✅ ACCURATE
```

### Tuning Guide
| Issue | Adjustment |
|-------|-----------|
| Too many small fragments | **Increase** min_distance |
| Missing closely-packed mitochondria | **Decrease** min_distance |
| Still getting noise | **Increase** min_volume |

### Advantages
- ✅ **Separates touching objects**
- ✅ Works natively in 3D
- ✅ Automatic marker generation

### Disadvantages
- ❌ Slower than connected components
- ❌ Requires parameter tuning
- ❌ May over-segment very elongated structures

---

## Method 3: Morphological Opening

### Description
Applies morphological opening (erosion → dilation) to **break thin connections** between mitochondria before labeling.

### How It Works
1. **Erosion**: Shrinks objects, breaks thin connections
2. **Dilation**: Expands objects back to original size
3. **Connected component labeling**: On the opened image

### Best For
- ✅ Slightly touching mitochondria
- ✅ Networks connected by **thin bridges**
- ✅ When you know connections are artifacts (e.g., imaging noise)

### Parameters
- **Opening radius**: Size of spherical structuring element
  - **Larger** → Breaks thicker connections (but may disconnect valid structures!)
  - **Smaller** → More conservative
  - **Recommended**: 2-3 voxels
- **Connectivity**: For final labeling (usually 26)
- **Min volume (voxels)**: Noise filtering

### Example Results
```
Input: 50 mitochondria connected by thin bridges
Output: 45 individual mitochondria ✅ MOSTLY ACCURATE
(May lose some thin tubular structures ⚠️)
```

### ⚠️ WARNING
- **Risk of disconnecting valid tubular mitochondria!**
- Use only when you're confident connections are artifacts
- Start with small opening_radius and increase gradually

### Advantages
- ✅ Simple and fast
- ✅ Effective for thin connections

### Disadvantages
- ❌ **May break valid tubular structures**
- ❌ Not suitable for true tubular networks
- ❌ Irreversible - can't recover broken structures

---

## Method 4: Watershed (H-minima)

### Description
Advanced watershed using **H-minima transform** to suppress shallow minima and reduce over-segmentation caused by noise.

### How It Works
1. Compute distance transform
2. Apply **H-minima**: Removes shallow local minima (noise)
3. Use remaining minima as markers
4. Watershed segmentation

### Best For
- ✅ **Noisy images** (low SNR)
- ✅ Complex mitochondrial morphology
- ✅ When standard watershed over-segments

### Parameters
- **H-value** (0.1 - 1.0): Minima suppression threshold
  - **Lower** (0.1-0.3) → More sensitive, keeps more objects
  - **Higher** (0.5-1.0) → Aggressive noise suppression, fewer objects
  - **Recommended**: Start with 0.3
- **Min volume (voxels)**: Post-segmentation filtering

### Example Results
```
Standard Watershed: 50 touching mito → 75 fragments ❌ OVER-SEGMENTED
H-minima Watershed: 50 touching mito → 48 objects ✅ ACCURATE
```

### Tuning Guide
| Issue | Adjustment |
|-------|-----------|
| Too many small fragments | **Increase** h_value |
| Missing closely-packed mitochondria | **Decrease** h_value |
| Still noisy | Combine with higher min_volume |

### Advantages
- ✅ **Robust to noise**
- ✅ Reduces over-segmentation
- ✅ Good for low-quality images

### Disadvantages
- ❌ **Slower** than standard watershed
- ❌ More parameters to tune
- ❌ May under-segment if h_value too high

---

## Comparison Table

| Feature | Connected Components | Watershed (Distance) | Morphological Opening | Watershed (H-minima) |
|---------|---------------------|----------------------|----------------------|---------------------|
| **Speed** | ⚡⚡⚡ Fastest | ⚡⚡ Fast | ⚡⚡⚡ Fast | ⚡ Slowest |
| **Accuracy (dense)** | ❌ Poor | ✅ Excellent | ⚙️ Good | ✅ Excellent |
| **Noise robustness** | ⚙️ Moderate | ⚙️ Moderate | ❌ Poor | ✅ Excellent |
| **Tubular safety** | ✅ Safe | ✅ Safe | ❌ May break | ✅ Safe |
| **Parameter tuning** | ⚡ Easy | ⚙️ Moderate | ⚡ Easy | ❌ Complex |
| **Over-segmentation risk** | ❌ Low (under-segments) | ⚙️ Moderate | ❌ Low | ⚡ Very Low |

---

## Decision Tree

```
START: Do mitochondria touch each other?
│
├─ NO → Use "Connected Components" (fastest, simplest)
│
└─ YES → Is the image noisy (low SNR)?
    │
    ├─ YES → Use "Watershed (H-minima)" (noise-robust)
    │
    └─ NO → Are connections thin bridges vs. true overlap?
        │
        ├─ Thin bridges → Use "Morphological Opening"
        │                  ⚠️ WARNING: May break valid tubules!
        │
        └─ True overlap/dense → Use "Watershed (Distance Transform)"
                                 ⭐ RECOMMENDED for most dense networks
```

---

## Tips for Parameter Tuning

### 1. Watershed min_distance
Start with **5 voxels**, then:
- **Too fragmented?** → Increase to 8-10
- **Missing objects?** → Decrease to 3-4
- Run on small ROI first to test

### 2. Opening radius
Start with **2 voxels**, then:
- **Still connected?** → Increase to 3-4
- **Lost tubules?** → Decrease to 1
- **Rule of thumb**: radius ≈ half the thinnest connection width

### 3. H-minima h_value
Start with **0.3**, then:
- **Too fragmented?** → Increase to 0.5-0.7
- **Missing objects?** → Decrease to 0.1-0.2
- **Typical range**: 0.2-0.5 for most images

### 4. Min volume (all methods)
- Set to **~10 voxels** for typical confocal
- If debris remains → increase to 20-50
- If losing small mitochondria → decrease to 5

---

## Validation

To verify your chosen method worked correctly:

1. **Check mitochondria count**
   - Does it match visual inspection?
   - Are touching mitochondria separated?

2. **Examine 3D visualization**
   - Look for over-segmentation (too many fragments)
   - Check if valid tubules were broken

3. **Volume distribution**
   - Should be unimodal (single peak)
   - Bimodal = possible over/under-segmentation

4. **Compare methods**
   - Run 2-3 methods on same image
   - Choose one with most biologically plausible results

---

## References

1. **Watershed Algorithm**
   - Vincent & Soille (1991) IEEE Trans PAMI 13(6): 583-598

2. **Distance Transform**
   - Borgefors (1986) Computer Vision, Graphics, and Image Processing 34(3): 344-371

3. **H-minima Transform**
   - Soille (1999) Morphological Image Analysis, Springer

4. **Application to Mitochondria**
   - Lihavainen et al. (2017) PLoS Comput Biol 13(2): e1005036

---

## Quick Reference Card

| Your Situation | Use This Method | Key Parameter |
|----------------|-----------------|---------------|
| Isolated mitochondria | Connected Components | connectivity=3 |
| Dense network, clear boundaries | Watershed (Distance) | min_distance=5 |
| Thin artificial connections | Morphological Opening | opening_radius=2 |
| Noisy/low-quality image | Watershed (H-minima) | h_value=0.3 |
| **Not sure?** | **Watershed (Distance)** | **min_distance=5** |

---

## License

Part of the MoDL (Mitochondrial Deep Learning) project.
