"""
Helper script to analyze TIFF file structure and dimensions.
This helps debug image loading issues.
"""

import tifffile
import numpy as np
import os
from glob import glob

def analyze_tiff(file_path):
    """Analyze a TIFF file and print its properties."""
    print("=" * 80)
    print(f"Analyzing: {os.path.basename(file_path)}")
    print("=" * 80)

    try:
        # Read with tifffile
        img = tifffile.imread(file_path)

        print(f"\n[Basic Properties]")
        print(f"  Shape: {img.shape}")
        print(f"  Data type: {img.dtype}")
        print(f"  Number of dimensions: {img.ndim}")
        print(f"  Min value: {img.min()}")
        print(f"  Max value: {img.max()}")
        print(f"  Memory size: {img.nbytes / (1024**2):.2f} MB")

        # Analyze structure
        print(f"\n[Structure Analysis]")
        if img.ndim == 2:
            print(f"  → Single 2D grayscale image ({img.shape[0]}×{img.shape[1]})")
        elif img.ndim == 3:
            # Try to determine if it's a z-stack or multichannel
            dim0, dim1, dim2 = img.shape

            print(f"  → 3D array detected")
            print(f"    - Dimension 0 (axis=0): {dim0}")
            print(f"    - Dimension 1 (axis=1): {dim1}")
            print(f"    - Dimension 2 (axis=2): {dim2}")

            # Check various interpretations
            if dim2 in [1, 3, 4]:
                print(f"  → Likely interpretation: Multichannel image (H×W×C)")
                print(f"    - Height: {dim0}")
                print(f"    - Width: {dim1}")
                print(f"    - Channels: {dim2}")
            elif dim0 in [1, 3, 4]:
                print(f"  → Likely interpretation: Z-stack or multichannel (C×H×W)")
                print(f"    - Slices/Channels: {dim0}")
                print(f"    - Height: {dim1}")
                print(f"    - Width: {dim2}")
            else:
                print(f"  → Likely interpretation: Z-stack (Z×H×W)")
                print(f"    - Number of slices: {dim0}")
                print(f"    - Height: {dim1}")
                print(f"    - Width: {dim2}")
        elif img.ndim == 4:
            print(f"  → 4D array: {img.shape}")
            print(f"    Possible: (Z×H×W×C) or (T×Z×H×W)")

        # Use TiffFile to get metadata
        print(f"\n[TIFF Metadata]")
        with tifffile.TiffFile(file_path) as tif:
            print(f"  Number of pages: {len(tif.pages)}")
            print(f"  Is ImageJ format: {tif.is_imagej}")

            # First page info
            page = tif.pages[0]
            print(f"\n  First page properties:")
            print(f"    - Shape: {page.shape}")
            print(f"    - Image width: {page.imagewidth}")
            print(f"    - Image length (height): {page.imagelength}")
            print(f"    - Samples per pixel: {page.samplesperpixel}")
            print(f"    - Photometric: {page.photometric}")
            print(f"    - Planar config: {page.planarconfig}")

            # Check if it's a stack
            if len(tif.pages) > 1:
                print(f"\n  → This is a multi-page TIFF (likely a z-stack)")
                print(f"    Total pages: {len(tif.pages)}")
            else:
                print(f"\n  → Single-page TIFF")

            # Check ImageJ metadata
            if tif.is_imagej:
                try:
                    ij_meta = tif.imagej_metadata
                    print(f"\n  ImageJ metadata:")
                    for key, value in ij_meta.items():
                        print(f"    - {key}: {value}")
                except:
                    pass

        # Test different loading methods
        print(f"\n[Loading Method Tests]")

        # Method 1: Default
        img1 = tifffile.imread(file_path)
        print(f"  tifffile.imread(): {img1.shape}")

        # Method 2: Force series
        try:
            img2 = tifffile.imread(file_path, series=0)
            print(f"  tifffile.imread(series=0): {img2.shape}")
        except:
            print(f"  tifffile.imread(series=0): Not applicable")

        # Method 3: Check if squeeze helps
        img3 = tifffile.imread(file_path)
        img3_squeezed = np.squeeze(img3)
        print(f"  After np.squeeze(): {img3_squeezed.shape}")

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()

    print("\n")


def main():
    print("\n" + "="*80)
    print("TIFF Structure Analyzer")
    print("="*80 + "\n")

    # Check images folder
    images_path = "D:/Al_Applications/MoDL/images"
    if os.path.exists(images_path):
        tiff_files = glob(os.path.join(images_path, "*.tif")) + glob(os.path.join(images_path, "*.tiff"))

        if not tiff_files:
            print(f"No TIFF files found in {images_path}")
        else:
            print(f"Found {len(tiff_files)} TIFF file(s) in images/\n")
            for tiff_file in tiff_files:
                analyze_tiff(tiff_file)
    else:
        print(f"Images folder not found: {images_path}")

    # Check testraw folder
    testraw_path = "D:/Al_Applications/MoDL/testraw"
    if os.path.exists(testraw_path):
        tiff_files = glob(os.path.join(testraw_path, "*.tif")) + glob(os.path.join(testraw_path, "*.tiff"))

        if tiff_files:
            print(f"\nFound {len(tiff_files)} TIFF file(s) in testraw/\n")
            for tiff_file in tiff_files[:3]:  # Only show first 3 to avoid clutter
                analyze_tiff(tiff_file)
            if len(tiff_files) > 3:
                print(f"... and {len(tiff_files) - 3} more files\n")

    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()