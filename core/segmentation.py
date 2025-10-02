"""
Refactored segmentation logic for MoDL.
This module provides a clean, callable interface for mitochondrial segmentation.
"""

import os
import sys
import shutil
import tempfile
from pathlib import Path
from typing import List, Dict, Optional, Callable
from io import BytesIO

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import cv2
import numpy as np
import tifffile
from PIL import Image
from glob import glob
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array, array_to_img

# Add MoDL_seg to path for imports
modl_seg_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'MoDL_seg')
if modl_seg_path not in sys.path:
    sys.path.insert(0, modl_seg_path)

import preprocess
import postprocess


def natural_sort_key(filepath):
    """Extract numeric value from filename for natural sorting."""
    import re
    basename = os.path.basename(filepath)
    name_without_ext = os.path.splitext(basename)[0]

    # Handle different filename formats:
    # - Simple numbers: "0", "1", "10" -> (0, 0), (1, 0), (10, 0)
    # - Cropped patches: "0(1)", "0(15)", "1(2)" -> (0, 1), (0, 15), (1, 2)
    # - Pseudo files: "pseudo0", "pseudo10" -> (0, 0), (10, 0)

    # Pattern for cropped patches: number(number)
    match = re.match(r'^(\d+)\((\d+)\)$', name_without_ext)
    if match:
        return (int(match.group(1)), int(match.group(2)))

    # Pattern for simple numbers or pseudo files
    match = re.search(r'\d+', name_without_ext)
    if match:
        return (int(match.group()), 0)

    # Fallback
    return (0, 0)


def clear_files(folder):
    """Clear all files in a folder."""
    if os.path.exists(folder):
        for root, dirs, files in os.walk(folder):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    os.remove(file_path)
                except:
                    pass


def setup_gpu(use_gpu=True):
    """Configure GPU settings."""
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus and use_gpu:
        try:
            tf.config.experimental.set_visible_devices(gpus[0], 'GPU')
            return True
        except RuntimeError as e:
            print(f"GPU setup error: {e}")
            return False
    else:
        tf.config.set_visible_devices([], 'GPU')
        return False


def load_segmentation_model(model_path):
    """Load the segmentation model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    return load_model(model_path)


def prepare_image_stack(image_data):
    """
    Prepare image stack from various input formats.
    Handles 2D, 3D, and 4D arrays (grayscale, RGB, z-stacks).
    """
    # Handle different image formats
    if image_data.ndim == 2:
        # Single 2D grayscale image
        stack = np.expand_dims(image_data, axis=0)
    elif image_data.ndim == 3:
        # Check if it's a multichannel image (H×W×C) or z-stack (Z×H×W)
        if image_data.shape[2] in [1, 3, 4]:
            # Multichannel image (H×W×C format) - convert to grayscale
            if image_data.shape[2] == 3:
                # RGB to grayscale conversion (weighted average)
                stack = np.dot(image_data[..., :3], [0.299, 0.587, 0.114]).astype(image_data.dtype)
            elif image_data.shape[2] == 4:
                # RGBA - ignore alpha channel and convert RGB to grayscale
                stack = np.dot(image_data[..., :3], [0.299, 0.587, 0.114]).astype(image_data.dtype)
            elif image_data.shape[2] == 1:
                # Single channel, just remove the channel dimension
                stack = image_data[:, :, 0]

            # Now it's 2D, add z-dimension
            stack = np.expand_dims(stack, axis=0)
        else:
            # True z-stack (Z×H×W format)
            stack = image_data
    elif image_data.ndim == 4:
        # 4D array: (Z×H×W×C) - z-stack with color channels
        if image_data.shape[3] in [3, 4]:
            # RGB or RGBA z-stack - convert each slice to grayscale
            grayscale_slices = []
            for z_idx in range(image_data.shape[0]):
                slice_rgb = image_data[z_idx]
                slice_gray = np.dot(slice_rgb[..., :3], [0.299, 0.587, 0.114]).astype(image_data.dtype)
                grayscale_slices.append(slice_gray)
            stack = np.stack(grayscale_slices, axis=0)
        elif image_data.shape[3] == 1:
            # Single channel with explicit dimension - remove it
            stack = image_data[:, :, :, 0]
        else:
            raise ValueError(f"Unexpected number of channels in 4D array: {image_data.shape[3]}")
    else:
        raise ValueError(f"Unexpected image dimensions: {image_data.shape}")

    return stack


def crop_images(img_paths, input_val, input_pixel, path_save):
    """Crop images into patches for processing."""
    if input_val == "44":
        crop_boxes = [[0, 0, 1 / 4, 1 / 4], [1 / 4, 0, 1 / 2, 1 / 4], [1 / 2, 0, 3 / 4, 1 / 4], [3 / 4, 0, 1, 1 / 4],
                      [0, 1 / 4, 1 / 4, 1 / 2], [1 / 4, 1 / 4, 1 / 2, 1 / 2], [1 / 2, 1 / 4, 3 / 4, 1 / 2],
                      [3 / 4, 1 / 4, 1, 1 / 2],
                      [0, 1 / 2, 1 / 4, 3 / 4], [1 / 4, 1 / 2, 1 / 2, 3 / 4], [1 / 2, 1 / 2, 3 / 4, 3 / 4],
                      [3 / 4, 1 / 2, 1, 3 / 4],
                      [0, 3 / 4, 1 / 4, 1], [1 / 4, 3 / 4, 1 / 2, 1], [1 / 2, 3 / 4, 3 / 4, 1], [3 / 4, 3 / 4, 1, 1]]
    elif input_val == "43":
        crop_boxes = [[0, 1 / 8, 1 / 4, 3 / 8], [1 / 4, 1 / 8, 1 / 2, 3 / 8], [1 / 2, 1 / 8, 3 / 4, 3 / 8],
                      [3 / 4, 1 / 8, 1, 3 / 8], [0, 3 / 8, 1 / 4, 5 / 8], [1 / 4, 3 / 8, 1 / 2, 5 / 8],
                      [1 / 2, 3 / 8, 3 / 4, 5 / 8], [3 / 4, 3 / 8, 1, 5 / 8], [0, 5 / 8, 1 / 4, 7 / 8],
                      [1 / 4, 5 / 8, 1 / 2, 7 / 8], [1 / 2, 5 / 8, 3 / 4, 7 / 8], [3 / 4, 5 / 8, 1, 7 / 8]]
    elif input_val == "34":
        crop_boxes = [[1 / 8, 0, 3 / 8, 1 / 4], [3 / 8, 0, 5 / 8, 1 / 4], [5 / 8, 0, 7 / 8, 1 / 4],
                      [1 / 8, 1 / 4, 3 / 8, 1 / 2], [3 / 8, 1 / 4, 5 / 8, 1 / 2], [5 / 8, 1 / 4, 7 / 8, 1 / 2],
                      [1 / 8, 1 / 2, 3 / 8, 3 / 4], [3 / 8, 1 / 2, 5 / 8, 3 / 4], [5 / 8, 1 / 2, 7 / 8, 3 / 4],
                      [1 / 8, 3 / 4, 3 / 8, 1], [3 / 8, 3 / 4, 5 / 8, 1], [5 / 8, 3 / 4, 7 / 8, 1]]
    else:
        raise ValueError(f"Invalid crop pattern: {input_val}")

    # CRITICAL: No sorting! Use glob's default order (matches the original script)
    raw = glob(os.path.join(img_paths, "*"))
    print(f"[CROP LOG] Cropping pattern {input_val}: Found {len(raw)} files")
    for idx, f in enumerate(raw):
        print(f"[CROP LOG]   [{idx}] {os.path.basename(f)}")
    for i, file in enumerate(raw):
        img = Image.open(file)
        for j, crop_box in enumerate(crop_boxes):
            img_cropped = img.crop([crop_box[0] * input_pixel, crop_box[1] * input_pixel,
                                   crop_box[2] * input_pixel, crop_box[3] * input_pixel]).convert("L")
            img_cropped.save(os.path.join(path_save, f"{i}({j+1})" + ".tif"))


def clear_directory(path):
    """Remove all files from a directory without deleting the directory itself."""
    if os.path.exists(path):
        files = glob(os.path.join(path, "*"))
        for file in files:
            if os.path.isfile(file):
                os.remove(file)


def rename_images(path):
    """Rename images to sequential numbers."""
    # CRITICAL: Must use unsorted glob to match original script behavior!
    # The order_44/43/34 arrays in stitch() depend on this exact glob order
    files = glob(os.path.join(path, "*"))
    print(f"[RENAME LOG] Renaming {len(files)} files in {path}")
    print(f"[RENAME LOG] Files BEFORE rename (glob order - UNSORTED):")
    for idx, f in enumerate(files):
        print(f"[RENAME LOG]   [{idx}] {os.path.basename(f)}")
    for i, file in enumerate(files):
        count = str(i).zfill(4)
        new_filename = os.path.join(path, f"{count}.tif")
        os.rename(file, new_filename)
    print(f"[RENAME LOG] Files AFTER rename: 0000.tif to {count}.tif")


def segment_patches(test_path, model, npy_path, test_save, output_pixel, threshold=0.7):
    """Run segmentation on image patches."""
    print(f"\n[SEGMENT LOG] ========================================")
    print(f"[SEGMENT LOG] test_path: {test_path}")
    i = 0
    # Sort by filename (0000.tif, 0001.tif, etc.) - MUST use natural sorting for correct numerical order
    imgs = sorted(glob(test_path + "*"), key=natural_sort_key)
    print(f"[SEGMENT LOG] Found {len(imgs)} patch files")
    print(f"[SEGMENT LOG] Files in numerical order:")
    for idx, f in enumerate(imgs):
        print(f"[SEGMENT LOG]   [{idx}] {os.path.basename(f)}")

    imgdatas = np.ndarray((len(imgs), output_pixel, output_pixel, 1), dtype=np.uint8)

    for imgname in imgs:
        midname = imgname[imgname.rindex("\\") + 1:] if "\\" in imgname else imgname[imgname.rindex("/") + 1:]
        print(f"[SEGMENT LOG] Processing index {i}: {midname}")
        img = load_img(test_path + midname, color_mode='grayscale')
        img = img_to_array(img)
        imgdatas[i] = img
        i += 1

    np.save(npy_path + 'imgs_test.npy', imgdatas)

    # Normalize and predict
    imgs_test = imgdatas.astype('float32')
    imgs_test /= 255
    mean = imgs_test.mean(axis=0)
    imgs_test -= mean

    imgs_mask_test = model.predict(imgs_test, batch_size=1, verbose=0)
    np.save(npy_path + 'imgs_mask_test.npy', imgs_mask_test)

    # Apply threshold
    imgs_mask_test[imgs_mask_test > threshold] = 1
    imgs_mask_test[imgs_mask_test <= threshold] = 0

    print(f"[SEGMENT LOG] Saving {imgs_mask_test.shape[0]} segmented patches to {test_save}bw/")
    for i in range(imgs_mask_test.shape[0]):
        img = imgs_mask_test[i]
        img = array_to_img(img)
        output_name = test_save + "bw/%d.tif" % i
        img.save(output_name)
        print(f"[SEGMENT LOG] Saved segmentation result: {output_name}")


def color_enhance(img):
    """Apply pseudo-color enhancement."""
    w, h, channel = img.shape
    img_color = np.zeros((w, h, 3), dtype=np.uint8)

    for row in range(w):
        for col in range(h):
            i_gray = img[row][col]
            i_gray1 = np.mean(i_gray)

            if np.any(i_gray < 64):
                img_color[row][col] = [255, i_gray1 * 4, 0]
            elif np.any(i_gray < 128):
                img_color[row][col] = [0, (128 - i_gray1) * 4 - 1, 255]
            elif np.any(i_gray < 192):
                img_color[row][col] = [0, (i_gray1 - 128) * 4, 255]
            else:
                img_color[row][col] = [0, (192 - i_gray1) * 4 - 1, 255]

    return img_color


def process_pseudo(path, pseudo, test_save):
    """Generate pseudo-color images."""
    # CRITICAL: No sorting! Use glob's default order (matches the original script)
    file_list = glob(os.path.join(path, '*'))
    for infile in file_list:
        i = Path(infile).stem
        test_img = cv2.imread(infile, 1)
        pseudo_img = color_enhance(test_img)
        bw_img = cv2.imread(test_save + f'bw/{int(i)}.tif')

        merge = cv2.bitwise_and(pseudo_img, bw_img)
        cv2.imwrite(pseudo + f'pseudo{int(i)}.tif', merge)


def stitch(image_dir, output_dir, positions, order, num_positions):
    """Stitch patches back together."""
    print(f"\n[STITCH LOG] ========================================")
    print(f"[STITCH LOG] image_dir: {image_dir}")
    print(f"[STITCH LOG] output_dir: {output_dir}")
    print(f"[STITCH LOG] num_positions: {num_positions}")

    # Sort by filename (0.tif, 1.tif, 2.tif, etc.)
    image_files = sorted(glob(os.path.join(image_dir, '*')), key=lambda x: int(os.path.splitext(os.path.basename(x))[0].replace('pseudo', '')))
    print(f"[STITCH LOG] Found {len(image_files)} files")
    print(f"[STITCH LOG] Files in numerical order:")
    for idx, f in enumerate(image_files):
        print(f"[STITCH LOG]   [{idx}] {os.path.basename(f)}")

    images = [Image.open(image_file) for image_file in image_files]
    n = len(image_files) // num_positions
    print(f"[STITCH LOG] n = {n} (will create {n} stitched images)")
    print(f"[STITCH LOG] order: {order}")

    for i in range(n):
        new_image = Image.new('RGB', (2048, 2048), 'black')
        print(f"[STITCH LOG] Creating stitched image {i}:")
        for j, pos_index in enumerate(order):
            actual_index = pos_index + num_positions * i
            print(f"[STITCH LOG]   Pasting patch {actual_index} ({os.path.basename(image_files[actual_index])}) at position {positions[j]}")
            new_image.paste(images[actual_index], positions[j])
        output_file = os.path.join(output_dir, str(i) + '.tif')
        new_image.save(output_file)
        print(f"[STITCH LOG] Saved: {output_file}")


def merge_images(input_path, output_path, p_value, z_index, final_img_dim, processed_folder, testraw_dir, results_dir):
    """Merge stitched images from different cropping patterns."""
    num_raw = len(glob(os.path.join(testraw_dir, '*')))
    print(f"[DEBUG] merge_images: num_raw={num_raw}, p_value={p_value}, z_index={z_index}")
    print(f"[DEBUG] testraw path: {testraw_dir}")
    print(f"[DEBUG] testraw files: {glob(os.path.join(testraw_dir, '*'))}")

    for i in range(num_raw):
        path44 = os.path.join(results_dir, 'results_44', input_path, str(i) + '.tif')
        path34 = os.path.join(results_dir, 'results_34', input_path, str(i) + '.tif')
        path43 = os.path.join(results_dir, 'results_43', input_path, str(i) + '.tif')

        print(f"[DEBUG] Reading: {path44}")
        print(f"[DEBUG] File exists: {os.path.exists(path44)}")

        stitch44 = cv2.imread(path44)
        stitch34 = cv2.imread(path34)
        stitch43 = cv2.imread(path43)

        if stitch44 is None or stitch34 is None or stitch43 is None:
            # Skip pseudo-color if files don't exist (they're optional)
            if p_value == "pseudo":
                continue
            else:
                print(f"[ERROR] Failed to read stitched images for i={i}")
                print(f"  stitch44: {'OK' if stitch44 is not None else 'FAILED'}")
                print(f"  stitch34: {'OK' if stitch34 is not None else 'FAILED'}")
                print(f"  stitch43: {'OK' if stitch43 is not None else 'FAILED'}")
                continue

        stitch44 = cv2.bitwise_not(stitch44)
        stitch34 = cv2.bitwise_not(stitch34)
        stitch43 = cv2.bitwise_not(stitch43)

        merge1 = cv2.bitwise_and(stitch44, stitch34)
        merge2 = cv2.bitwise_and(merge1, stitch43)
        merge2 = cv2.bitwise_not(merge2)
        cv2.imwrite(output_path + '/' + str(i) + '.tif', merge2)

        if p_value == "bw" and processed_folder:
            output_name = f"{z_index}.tif"
            output_path_full = os.path.join(processed_folder, output_name)
            resized_img = cv2.resize(merge2, (final_img_dim, final_img_dim), interpolation=cv2.INTER_AREA)
            success = cv2.imwrite(output_path_full, resized_img)
            print(f"[DEBUG] Saved to processed_folder: {output_path_full} (success={success})")


def run_segmentation(
    image_source,
    output_dir: str,
    model_path: str = None,
    target_resolution: int = 1590,
    threshold: float = 0.7,
    use_gpu: bool = True,
    progress_callback: Optional[Callable] = None
) -> Dict[str, List[str]]:
    """
    Run mitochondrial segmentation on TIFF files.

    Args:
        image_source: Either:
            - List of uploaded file objects (with .name and .read() methods)
            - List of file paths (strings)
        output_dir: Directory to save results
        model_path: Path to segmentation model (default: model/U-RNet+.hdf5)
        target_resolution: Final output resolution in pixels
        threshold: Segmentation threshold (0-1)
        use_gpu: Whether to use GPU acceleration
        progress_callback: Optional callback function(current, total, message)

    Returns:
        Dictionary with paths to results:
        {
            'binary_masks': [list of paths],
            'pseudo_color': [list of paths],
            'z_stacks': [list of paths]
        }
    """
    try:
        # Setup
        if progress_callback:
            progress_callback(0, 100, "Initializing...")

        # Configure GPU
        if progress_callback:
            progress_callback(1, 100, "Configuring GPU...")
        gpu_available = setup_gpu(use_gpu)
        if progress_callback:
            gpu_status = "GPU enabled" if gpu_available else "Using CPU"
            progress_callback(2, 100, f"Hardware: {gpu_status}")

        # Load model
        if model_path is None:
            model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model', 'U-RNet+.hdf5')

        if progress_callback:
            progress_callback(3, 100, "Loading segmentation model (this may take 10-30 seconds)...")
        model = load_segmentation_model(model_path)
        if progress_callback:
            progress_callback(7, 100, "Model loaded successfully")

        # Create working directories
        if progress_callback:
            progress_callback(8, 100, "Setting up working directories...")
        work_dir = tempfile.mkdtemp(prefix="modl_work_")
        img_paths = os.path.join(work_dir, "testraw")
        results_dir = os.path.join(work_dir, "results")
        final_results_dir = os.path.join(output_dir, "final_results")
        processed_folder = os.path.join(work_dir, "processed_images")

        os.makedirs(img_paths, exist_ok=True)
        os.makedirs(final_results_dir, exist_ok=True)
        os.makedirs(processed_folder, exist_ok=True)
        if progress_callback:
            progress_callback(10, 100, "Ready to process images")

        # Process each file
        total_files = len(image_source)
        all_results = {'binary_masks': [], 'pseudo_color': [], 'z_stacks': []}

        for file_idx, file_item in enumerate(image_source):
            # Detect if it's a file path or uploaded file object
            if isinstance(file_item, str):
                # It's a file path
                file_path = file_item
                file_name = os.path.basename(file_path)
                if progress_callback:
                    progress_callback(10 + (file_idx * 80 // total_files), 100,
                                    f"Processing {file_name}...")
                # Use file directly from disk
                temp_input = file_path
            else:
                # It's an uploaded file object
                file_name = file_item.name
                if progress_callback:
                    progress_callback(10 + (file_idx * 80 // total_files), 100,
                                    f"Processing {file_name}...")
                # Save uploaded file temporarily
                temp_input = os.path.join(work_dir, file_name)
                with open(temp_input, 'wb') as f:
                    f.write(file_item.read())

            # Load and prepare image
            if progress_callback:
                progress_callback(10 + (file_idx * 80 // total_files), 100,
                                f"Reading {file_name}...")
            stack = tifffile.imread(temp_input)
            stack = prepare_image_stack(stack)

            if progress_callback:
                progress_callback(10 + (file_idx * 80 // total_files) + 2, 100,
                                f"{file_name}: {stack.shape[0]} slice(s) detected")

            # Process each z-slice
            for z in range(stack.shape[0]):
                if progress_callback:
                    progress_callback(10 + (file_idx * 80 // total_files) + 3, 100,
                                    f"Processing slice {z+1}/{stack.shape[0]} of {file_name}")

                # Clear working directories from previous slice to prevent file collisions
                test_folders = ["44", "43", "34"]
                for folder in test_folders:
                    clear_directory(os.path.join(work_dir, f"test_{folder}"))
                    clear_directory(os.path.join(work_dir, f"npydata_{folder}"))
                    # Also clear results folders (critical for merge_images to work correctly)
                    clear_directory(os.path.join(results_dir, f"results_{folder}", "bw"))
                    clear_directory(os.path.join(results_dir, f"results_{folder}", "pseudo"))

                # Clear testraw so only current slice is present
                clear_files(img_paths)

                img = stack[z]
                tifffile.imwrite(os.path.join(img_paths, f"{z}.tif"), img)
                preprocess.modify_tif_dim(img_paths, stack[0].shape[0], 2048)

                # Process with different cropping patterns
                for folder_idx, folder in enumerate(test_folders):
                    if progress_callback:
                        progress_callback(10 + (file_idx * 80 // total_files) + 5 + folder_idx * 5, 100,
                                        f"Slice {z+1}/{stack.shape[0]}: Cropping pattern {folder}")
                    path_save = os.path.join(work_dir, f"test_{folder}")
                    npy_path = os.path.join(work_dir, f"npydata_{folder}")
                    test_save = os.path.join(results_dir, f"results_{folder}")
                    pseudo_save = os.path.join(test_save, "pseudo")

                    os.makedirs(path_save, exist_ok=True)
                    os.makedirs(npy_path, exist_ok=True)
                    os.makedirs(os.path.join(test_save, "bw"), exist_ok=True)
                    os.makedirs(pseudo_save, exist_ok=True)

                    crop_images(img_paths, folder, 2048, path_save)
                    rename_images(path_save)

                    if progress_callback:
                        progress_callback(10 + (file_idx * 80 // total_files) + 10 + folder_idx * 5, 100,
                                        f"Slice {z+1}/{stack.shape[0]}: Running segmentation model ({folder})")
                    segment_patches(path_save + "/", model, npy_path + "/", test_save + "/", 512, threshold)

                    if progress_callback:
                        progress_callback(10 + (file_idx * 80 // total_files) + 12 + folder_idx * 5, 100,
                                        f"Slice {z+1}/{stack.shape[0]}: Generating pseudo-color ({folder})")
                    process_pseudo(path_save, pseudo_save, test_save + "/")

                # Stitch results
                if progress_callback:
                    progress_callback(10 + (file_idx * 80 // total_files) + 30, 100,
                                    f"Slice {z+1}/{stack.shape[0]}: Stitching patches...")
                positions_44 = [(0, 0), (512, 0), (1024, 0), (1536, 0),
                               (0, 512), (512, 512), (1024, 512), (1536, 512),
                               (0, 1024), (512, 1024), (1024, 1024), (1536, 1024),
                               (0, 1536), (512, 1536), (1024, 1536), (1536, 1536)]
                order_44 = [0, 8, 9, 10, 11, 12, 13, 14, 15, 1, 2, 3, 4, 5, 6, 7]

                positions_43 = [(0, 256), (512, 256), (1024, 256), (1536, 256),
                               (0, 768), (512, 768), (1024, 768), (1536, 768),
                               (0, 1280), (512, 1280), (1024, 1280), (1536, 1280)]
                order_43 = [0, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 3]

                positions_34 = [(256, 0), (768, 0), (1280, 0),
                               (256, 512), (768, 512), (1280, 512),
                               (256, 1024), (768, 1024), (1280, 1024),
                               (256, 1536), (768, 1536), (1280, 1536)]
                order_34 = [0, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 3]

                for p in ["bw", "pseudo"]:
                    os.makedirs(os.path.join(final_results_dir, p), exist_ok=True)
                    os.makedirs(os.path.join(results_dir, f"results_44/{p}_stitch"), exist_ok=True)
                    os.makedirs(os.path.join(results_dir, f"results_43/{p}_stitch"), exist_ok=True)
                    os.makedirs(os.path.join(results_dir, f"results_34/{p}_stitch"), exist_ok=True)

                    stitch(os.path.join(results_dir, f"results_44/{p}"),
                          os.path.join(results_dir, f"results_44/{p}_stitch"),
                          positions_44, order_44, 16)
                    stitch(os.path.join(results_dir, f"results_43/{p}"),
                          os.path.join(results_dir, f"results_43/{p}_stitch"),
                          positions_43, order_43, 12)
                    stitch(os.path.join(results_dir, f"results_34/{p}"),
                          os.path.join(results_dir, f"results_34/{p}_stitch"),
                          positions_34, order_34, 12)

                    merge_images(f'{p}_stitch', os.path.join(final_results_dir, p), p, z,
                               target_resolution, processed_folder, img_paths, results_dir)

            # Combine z-stack
            if progress_callback:
                progress_callback(10 + ((file_idx + 1) * 80 // total_files) - 5, 100,
                                f"Combining {stack.shape[0]} slices into z-stack...")
            output_filename = Path(file_name).stem + "_segmented.tif"
            output_path = os.path.join(output_dir, output_filename)
            postprocess.combine_tif_to_zstack(processed_folder, output_path)

            all_results['z_stacks'].append(output_path)
            clear_files(processed_folder)
            if progress_callback:
                progress_callback(10 + ((file_idx + 1) * 80 // total_files), 100,
                                f"✓ Completed {file_name}")

        # Copy final results
        if progress_callback:
            progress_callback(90, 100, "Copying results to output folder...")
        for mask_file in glob(os.path.join(final_results_dir, "bw", "*.tif")):
            dest = os.path.join(output_dir, "binary_masks", os.path.basename(mask_file))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copy(mask_file, dest)
            all_results['binary_masks'].append(dest)

        for pseudo_file in glob(os.path.join(final_results_dir, "pseudo", "*.tif")):
            dest = os.path.join(output_dir, "pseudo_color", os.path.basename(pseudo_file))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copy(pseudo_file, dest)
            all_results['pseudo_color'].append(dest)

        # Cleanup
        shutil.rmtree(work_dir, ignore_errors=True)

        if progress_callback:
            progress_callback(100, 100, "Complete!")

        return all_results

    except Exception as e:
        if progress_callback:
            progress_callback(0, 100, f"Error: {str(e)}")
        raise