# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MoDL is a deep learning-based software package for mitochondrial segmentation and function prediction in live-cell images. The project consists of two main components:

1. **Segmentation (MoDL_seg)**: Uses a U-Net variant (U-RNet+) to segment mitochondria from microscopy images
2. **Function Prediction (MoDL_pre)**: Uses ensemble ML models (XGBoost + LightGBM) to predict mitochondrial functions based on morphological features
3. **Streamlit Web Interface (app.py)**: User-friendly web application for running segmentation and analysis

## System Requirements

- Python 3.8.0+ (Python 3.10.0 recommended for development)
- TensorFlow 2.15.0 (or 2.5.0 for GPU support)
- Windows 11 recommended (tested platform)
- CUDA-enabled GPU highly recommended for segmentation

## Installation

```bash
pip install -r requirements.txt

# Optional: For GPU support (TensorFlow 2.5.0)
pip install tensorflow-gpu==2.5.0
```

## Key Commands

### Streamlit Web Interface (Recommended)
```bash
streamlit run app.py
```
This launches a web interface with:
- Image upload or folder selection
- Progress tracking with visual feedback
- Results preview and download
- Processing history tracking

### Data Preparation
```bash
# Convert training images/labels to .npy format
python MoDL_seg/data_load.py
```

### Model Training
```bash
# Train segmentation model (outputs U-RNet+.hdf5 to model/ directory)
python MoDL_seg/train.py

# Train function prediction models (outputs .pkl files to model/ directory)
python MoDL_pre/train.py
```

### Segmentation (Command Line)
```bash
# Segment mitochondria from test images
python MoDL_seg/segment_predict.py
```

**Important**: Place test images (2048×2048 pixels) in `images/` directory before running. Results saved to `final_images/` as z-stack TIFFs.

### Morphology Analysis
```bash
# Extract 103 morphological features from segmented images
python MoDL_pre/morphology analysis.py
```

### Function Prediction
```bash
# Predict mitochondrial functions (MMP, ATP, ROS, respiration, mitophagy)
python MoDL_pre/function_prediction.py
```
This will prompt for cell line selection (HeLa, HepG2, U87, L02, 143B).

## Architecture Overview

### Segmentation Pipeline (MoDL_seg/)

**Key Files:**
- `segment_predict.py`: Main prediction script with multi-scale cropping/stitching workflow
- `preprocess.py`: Handles image resizing and format conversion (imported by segment_predict.py)
- `postprocess.py`: Combines processed TIF slices into z-stack output (imported by segment_predict.py)
- `train.py`: Model training with U-Net architecture
- `data_load.py`: Data preprocessing and .npy conversion
- `ResUnet.py`: ResNet-style blocks for U-Net
- `CBAM_attention.py`: Attention mechanism module

**Multi-scale Stitching Strategy:**

The segmentation uses a unique anti-seam artifact approach:

1. **Input**: 2048×2048 raw images from `images/` → resized to `testraw/`
2. **Triple Cropping**: Each image cropped into 512×512 patches in three overlapping grids:
   - `44`: 4×4 grid (16 patches) - standard grid
   - `43`: 4×3 grid (12 patches) - vertically offset by 1/8 image height
   - `34`: 3×4 grid (12 patches) - horizontally offset by 1/8 image width
3. **Patches**: Saved to `test/test_44/`, `test/test_43/`, `test/test_34/`
4. **Prediction**: U-Net model predicts on each patch
   - Raw predictions: `npydata/npydata_XX/imgs_mask_test.npy`
   - Binary masks (threshold 0.7): `results/results_XX/bw/`
   - Pseudo-color: `results/results_XX/pseudo/`
5. **Stitching**: Patches reassembled to 2048×2048:
   - `results/results_XX/bw_stitch/` and `results/results_XX/pseudo_stitch/`
6. **Merging**: Three stitched versions merged using bitwise operations to eliminate seam artifacts:
   - Final output: `final_results/bw/` (binary) and `final_results/pseudo/` (pseudo-color)
7. **Post-processing**:
   - Resized to target resolution (default 1590×1590, configurable via `final_img_dim`)
   - Z-slices combined into final z-stack TIFF: `final_images/`

### Function Prediction Pipeline (MoDL_pre/)

**Key Files:**
- `function_prediction.py`: Main prediction script with 3-level stacking ensemble
- `morphology analysis.py`: Extracts 103 morphological features from segmented images

**Workflow:**

1. **Input**: Segmented binary masks from `final_results/bw/`
2. **Cropping**: Images cropped to 512×512 patches → `final_results/512x512_pixels/`
3. **Feature Extraction** (`morphology analysis.py`):
   - Analyzes each patch to extract 103 features
   - Includes shape metrics, branch analysis, spatial distribution, network properties
   - Outputs:
     - `Distinct image test.csv` (aggregated features per image)
     - `Distinct mitochondria test.tsv` (per-mitochondrion raw data)
4. **Function Prediction** (`function_prediction.py`):
   - Loads cell-line-specific models from `model/{cell_line}/`
   - Uses 3-level ensemble for each function (MMP, ATP, ROS, respiration, mitophagy):
     1. XGBoost base model (xgb1) → predictions
     2. LightGBM meta model (lgb1) trained on xgb1 predictions
     3. XGBoost second-level model (xgb2) trained on combined features + predictions
     4. Final weighted ensemble: 0.44 × lgb1 + 0.56 × xgb2
   - Results grouped by image name and averaged across patches
   - Output: `final_results/function_predictions.csv`

**Feature Categories (103 features):**
- Basic shape metrics: area, eccentricity, solidity, extent, perimeter, major/minor axis
- Branch analysis: count, length (mean/median/std), angles (mean/median/std)
- Spatial distribution: centroids, distances, weighted centroids, kurtosis, skewness
- Network properties: orientation, major/minor axis, eccentricity, effective extent/solidity, fractal dimension
- Density metrics: total, average, median pixel density

### Streamlit Web Interface (app.py)

**Core Module:**
- `core/segmentation.py`: Refactored segmentation logic callable from Streamlit

**Features:**
- **Segmentation Tab**: Upload images or select from folders, run segmentation, download results
- **Analysis Tab**: Placeholder for future morphological analysis integration
- **History Tab**: Tracks processing history in `processing_history.json`
- **Settings Sidebar**: Configure target resolution, threshold, GPU usage
- **Progress Tracking**: Real-time progress bar and status updates
- **Results Management**: Preview, download individual files or ZIP archive

## Directory Structure

```
MoDL/
├── app.py                  # Streamlit web interface
├── core/
│   └── segmentation.py     # Refactored segmentation module for Streamlit
├── MoDL_seg/              # Segmentation module
│   ├── segment_predict.py # Main prediction script
│   ├── preprocess.py      # Image preprocessing utilities
│   ├── postprocess.py     # Z-stack assembly utilities
│   ├── train.py           # Model training
│   ├── data_load.py       # Training data preparation
│   ├── ResUnet.py         # ResNet-style U-Net blocks
│   └── CBAM_attention.py  # Attention mechanism
├── MoDL_pre/              # Function prediction module
│   ├── function_prediction.py    # Main prediction script
│   ├── morphology analysis.py    # Feature extraction
│   └── train.py                  # Model training
├── model/                 # Trained models
│   ├── U-RNet+.hdf5      # Segmentation model (download from Zenodo)
│   └── {cell_line}/      # Function prediction models (.pkl files)
│       ├── HeLa/, HepG2/, U87/, L02/, 143B/
│       └── xgb1_*.pkl, lgb1_*.pkl, xgb2_*.pkl (per function)
├── deform/                # Training data
│   ├── train/            # Training images (512×512)
│   └── label/            # Ground truth labels
├── images/                # Raw input z-stack images for processing (user-provided)
├── testraw/              # Temporary: resized raw images (2048×2048)
├── test/                 # Cropped test patches
│   ├── test_44/, test_43/, test_34/
├── npydata/              # Preprocessed .npy files
│   ├── npydata_44/, npydata_43/, npydata_34/
├── results/              # Intermediate results per cropping strategy
│   ├── results_44/, results_43/, results_34/
│   │   ├── bw/, pseudo/           # Patch predictions
│   │   └── bw_stitch/, pseudo_stitch/  # Stitched full images
├── final_results/        # Final merged segmentation outputs
│   ├── bw/              # Binary masks (2048×2048)
│   ├── pseudo/          # Pseudo-color (2048×2048)
│   ├── 512x512_pixels/  # Cropped patches for morphology analysis
│   └── function_predictions.csv
├── processed_images/     # Temporary: resized slices for final z-stack
├── final_images/         # Final z-stack outputs (target resolution)
├── streamlit_results/    # Streamlit app outputs
└── processing_history.json  # Streamlit processing history
```

## Important Implementation Details

### Critical Path Notes

**Absolute Paths:**
- All Python scripts use hardcoded absolute paths starting with `/Al_Applications/MoDL/`
- When modifying paths, update consistently across all scripts
- Streamlit interface uses relative paths via `os.path.dirname(__file__)`

**Image Processing Flow:**
1. User places images in `images/` directory
2. Script reads from `images/`, processes to `testraw/`
3. Cropping creates patches in `test/test_XX/`
4. Predictions saved to `results/results_XX/`
5. Stitching merges to `final_results/`
6. Final z-stack assembly to `final_images/`

### Configurable Parameters

In `segment_predict.py` (lines 226-229):
```python
input_pixel = 2048      # Input image resolution
output_pixel = 512      # Patch resolution
final_img_dim = 1590    # Final output resolution
z_stack_len = 1         # Z-stack length (currently unused)
```

**Segmentation Threshold** (line 106-107):
- Threshold = 0.7 (masks > 0.7 → 1, else → 0)
- Higher threshold = stricter segmentation

**Crop Boxes** (lines 36-54):
- Defined as fractional coordinates [left, top, right, bottom]
- Modify carefully to maintain overlap strategy

**Stitching Order** (lines 334, 339, 345):
- `order_44`, `order_43`, `order_34` control patch placement order
- Critical for correct reconstruction

### GPU Configuration

Scripts automatically detect and use GPU if available:
```python
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_visible_devices(gpus[0], 'GPU')
else:
    tf.config.set_visible_devices([], 'GPU')  # CPU fallback
```

### Model Files

**Segmentation Model:**
- `model/U-RNet+.hdf5` (download from https://zenodo.org/records/10889134)
- Required for prediction

### Important Gotchas

1. **File Cleanup**: Scripts use `clear_files()` to delete contents of folders before processing
2. **Image Format**: Supports 2D, 3D (z-stack or RGB), and 4D (z-stack with channels) TIFFs
   - RGB/RGBA images automatically converted to grayscale
3. **Z-stack Processing**: Each z-slice processed independently, then combined
4. **Morphology Analysis**: Requires minimum mitochondrial area > 16 pixels
5. **Function Prediction**: Averages predictions across all 512×512 patches of an image
6. **Streamlit**: Uses callbacks for progress tracking; processing runs in main thread

## Common Development Tasks

### Running the Streamlit Interface

```bash
streamlit run app.py
```

Access at http://localhost:8501

### Adding New Cell Line Models

1. Train models using `MoDL_pre/train.py` with cell-specific data
2. Save .pkl models to `model/{new_cell_line}/`
3. Update `function_prediction.py` to add new cell line option (line 836)

### Modifying Image Dimensions

1. Update `input_pixel`, `output_pixel`, `final_img_dim` in `segment_predict.py` (lines 226-228)
2. If changing patch size (512×512):
   - Adjust `crop_boxes` coordinates in `crop_images()` function
   - Update `positions_44`, `positions_43`, `positions_34` arrays (lines 330-345)
   - Update stitching grid dimensions

### Adjusting Segmentation Threshold

Modify line 106-107 in `segment_predict.py`:
```python
imgs_mask_test[imgs_mask_test > 0.7] = 1  # Increase for stricter segmentation
imgs_mask_test[imgs_mask_test <= 0.7] = 0
```
