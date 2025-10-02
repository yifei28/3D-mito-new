# MoDL Deployment Guide (Non-Docker)

This guide provides step-by-step instructions for deploying the MoDL (Mitochondrial Deep Learning) application without using Docker.

## Prerequisites

### System Requirements
- **Operating System**: Windows 11 (recommended)
- **Python**: Version 3.10.0 (recommended) or 3.8.0+
- **Memory**: At least 4GB RAM (8GB recommended)
- **CPU**: Multi-core processor (4+ cores recommended)
- **GPU**: CUDA-enabled GPU highly recommended for segmentation (optional but significantly faster)
- **Disk Space**: At least 10GB free space

### Software Dependencies
- Python 3.10 with pip
- Git (for cloning the repository)
- curl (optional, for health checks)

---

## Installation Steps

### 1. Clone the Repository

```bash
git clone https://github.com/yifei28/3D-Mito-Analyzer.git
cd 3D-Mito-Analyzer
```

### 2. Set Up Python Environment

It's highly recommended to use a virtual environment to isolate dependencies:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On Linux/macOS:
source venv/bin/activate
```

### 3. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

The `requirements.txt` includes:
- tensorflow==2.15.0 (CPU version)
- opencv-python
- pillow
- tifffile
- imagecodecs
- streamlit>=1.28.0
- scikit-image
- scipy
- pandas
- skan>=0.13.0
- plotly>=5.0.0
- xlsxwriter>=3.0.0
- flask>=2.3.0

### 4. Download Model Files

#### Segmentation Model (Required)
1. Download `U-RNet+.hdf5` from [Zenodo](https://zenodo.org/records/10889134)
2. Place it in the `model/` directory:
   ```
   MoDL/
   └── model/
       └── U-RNet+.hdf5
   ```

### 5. Configure Streamlit (Optional)

Create a Streamlit configuration file at `.streamlit/config.toml`:

```toml
[server]
headless = true
port = 8501
enableCORS = false
enableXsrfProtection = false

[browser]
gatherUsageStats = false

[theme]
primaryColor = "#FF4B4B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"
```

---

## Running the Application

### Streamlit Web Interface (Recommended)

This is the easiest way to use MoDL with a user-friendly web interface.

```bash
# Make sure virtual environment is activated
streamlit run app.py
```

The application will be available at:
- **Web Interface**: http://localhost:8501

**Features**:
- Upload images or select from folders
- Real-time progress tracking
- Results preview and download
- Processing history