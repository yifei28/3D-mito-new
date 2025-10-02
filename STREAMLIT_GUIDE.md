# MoDL Streamlit UI - Quick Start Guide

## 🚀 Installation

1. **Install dependencies** (if not already installed):
```bash
pip install -r requirements.txt
```

2. **Ensure the model file exists**:
   - Model should be at: `model/U-RNet+.hdf5`
   - Download from Zenodo if needed: https://zenodo.org/records/10889134

## ▶️ Running the App

From the MoDL directory, run:

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

## 📖 How to Use

### Step 1: Upload Images
- Click "Browse files" or drag & drop TIFF images
- Supports:
  - Single or multiple files
  - Grayscale or RGB images
  - Single slice or z-stack images
  - Various resolutions (will be resized to 2048x2048 internally)

### Step 2: Adjust Settings (Optional)
In the sidebar:
- **Target Resolution**: Final output size (default: 1590px)
- **Segmentation Threshold**: Binary threshold 0-1 (default: 0.7)
- **GPU Acceleration**: Enable/disable GPU (auto-detected)

### Step 3: Run Segmentation
- Click "▶️ Start Segmentation"
- Watch the progress bar
- Wait for completion

### Step 4: Download Results
- Preview results in the app
- Download individual files
- Or download all results as ZIP

## 📂 Output Structure

Results are saved in `streamlit_results/`:
```
streamlit_results/
├── binary_masks/        # Black & white segmentation masks
├── pseudo_color/        # Color-enhanced visualizations
└── [filename]_segmented.tif  # Final z-stack results
```

## 🔧 Troubleshooting

### Model not found
- Ensure `model/U-RNet+.hdf5` exists
- Download from Zenodo if missing

### Out of memory
- Process smaller images
- Reduce number of z-slices
- Disable GPU if using CPU

### Slow processing
- Enable GPU acceleration
- Process fewer files at once
- Check system resources

## 💡 Tips

1. **For best results**: Use images similar to training data (2048x2048 resolution)
2. **GPU highly recommended**: Processing is much faster with GPU
3. **Batch processing**: Upload multiple files at once
4. **Z-stacks**: Automatically detected and processed slice-by-slice

## 🆘 Support

For issues or questions:
- Check CLAUDE.md for code architecture
- See README.md for detailed documentation
- Report issues at: https://github.com/OBPNPU2024/MoDL/issues