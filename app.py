"""
MoDL - Mitochondrial Segmentation Web Interface
Streamlit app with folder selection and file upload options.
"""

import streamlit as st
import os
import sys
from pathlib import Path
import zipfile
from io import BytesIO, StringIO
from glob import glob
import tifffile
import numpy as np
import json
from datetime import datetime
import traceback

# Add core module to path
sys.path.insert(0, os.path.dirname(__file__))

from core.segmentation import run_segmentation
from core.morphology_3d import (
    label_3d_mitochondria,
    measure_3d_regionprops
)
from core.visualization_3d import (
    visualize_labeled_mitochondria_plotly,
    export_interactive_html
)

# Page config
st.set_page_config(
    page_title="MoDL - Mitochondrial Segmentation",
    page_icon="🧬",
    layout="wide"
)


def validate_path(path_str):
    """Validate and sanitize file path."""
    if not path_str:
        return None

    try:
        # Convert to absolute path
        abs_path = os.path.abspath(path_str)

        # Check if path exists
        if not os.path.exists(abs_path):
            return None

        return abs_path
    except:
        return None


def get_image_info(file_path):
    """Get metadata about a TIFF image."""
    try:
        img = tifffile.imread(file_path)
        size_mb = os.path.getsize(file_path) / (1024 * 1024)

        if img.ndim == 2:
            slices = 1
            shape_str = f"{img.shape[0]}×{img.shape[1]}"
        elif img.ndim == 3:
            # Check if it's RGB/RGBA (last dim is 3 or 4) OR if smallest dimension is 3 or 4
            last_dim = img.shape[2]
            smallest_dim = min(img.shape)

            if last_dim in [1, 3, 4] or (smallest_dim in [1, 3, 4] and smallest_dim == last_dim):
                # Multichannel image (RGB/RGBA)
                slices = 1
                shape_str = f"{img.shape[0]}×{img.shape[1]}×{img.shape[2]}ch"
            else:
                # Z-stack
                slices = img.shape[0]
                shape_str = f"{slices}×{img.shape[1]}×{img.shape[2]}"
        elif img.ndim == 4:
            slices = img.shape[0]
            shape_str = f"{slices}×{img.shape[1]}×{img.shape[2]}×{img.shape[3]}ch"
        else:
            slices = "?"
            shape_str = str(img.shape)

        return {
            'slices': slices,
            'size_mb': size_mb,
            'shape': shape_str,
            'valid': True
        }
    except Exception as e:
        return {
            'slices': "?",
            'size_mb': 0,
            'shape': "Error",
            'valid': False,
            'error': str(e)
        }


def log_processing_history(image_names, output_dir, status="success", error_msg=None):
    """Log processed images to history file."""
    history_file = os.path.join(os.path.dirname(__file__), "processing_history.json")

    # Load existing history
    if os.path.exists(history_file):
        with open(history_file, 'r') as f:
            history = json.load(f)
    else:
        history = []

    # Add new entry
    entry = {
        'timestamp': datetime.now().isoformat(),
        'images': image_names,
        'output_dir': output_dir,
        'status': status,
        'num_images': len(image_names)
    }

    if error_msg:
        entry['error'] = error_msg

    history.append(entry)

    # Save updated history
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)


def load_processing_history():
    """Load processing history from file."""
    history_file = os.path.join(os.path.dirname(__file__), "processing_history.json")

    if os.path.exists(history_file):
        with open(history_file, 'r') as f:
            return json.load(f)
    else:
        return []


# Title
st.title("🧬 MoDL - Mitochondrial Analysis")

# Main navigation tabs
tab_segmentation, tab_analysis, tab_network, tab_history = st.tabs([
    "🔬 Segmentation",
    "📊 Morphology Analysis",
    "🕸️ Network Analysis",
    "📜 History"
])

# Sidebar for settings
with st.sidebar:
    st.header("⚙️ Settings")

    target_resolution = st.number_input(
        "Target Resolution (px)",
        min_value=512,
        max_value=2048,
        value=1590,
        step=1,
        help="Final output image resolution in pixels"
    )

    threshold = st.slider(
        "Segmentation Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="Threshold for binary segmentation (higher = stricter)"
    )

    use_gpu = st.checkbox(
        "Use GPU Acceleration",
        value=True,
        help="Automatically uses GPU if available"
    )

    st.divider()
    st.markdown("### 📖 About")
    st.markdown("""
    MoDL uses a U-Net based deep learning model to:
    - Segment mitochondria from microscopy images
    - Generate binary masks
    - Create pseudo-color visualizations
    - Handle z-stack images
    """)

# ============================================================================
# SEGMENTATION TAB
# ============================================================================
with tab_segmentation:
    st.markdown("Segment mitochondria from microscopy images using deep learning.")

    # Main content
    st.header("📁 Image Source")

    # Source type selection
    source_type = st.radio(
        "Choose how to provide images:",
        ["📂 Select from Folder", "📤 Upload Files"],
        horizontal=True,
        help="Folder selection is recommended for large files"
    )

    selected_files = []
    file_source_name = "images"

    if source_type == "📂 Select from Folder":
        st.markdown("---")

        # Preset folders
        col1, col2 = st.columns([3, 1])

        with col1:
            preset_folders = {
                "Images folder": "images",
                "Test data": "test",
                "Custom path...": ""
            }

            folder_choice = st.selectbox(
                "Select a preset folder or choose custom:",
                list(preset_folders.keys())
            )

        # Handle folder path
        if folder_choice == "Custom path...":
            folder_path = st.text_input(
                "Enter folder path:",
                placeholder="e.g., ./images or /absolute/path",
                help="Enter the path to your folder containing TIFF images"
            )
        else:
            folder_path = preset_folders[folder_choice]

        # Validate and list images
        if folder_path:
            # Convert relative paths to absolute
            if not os.path.isabs(folder_path):
                folder_path = os.path.join(os.path.dirname(__file__), folder_path)

            st.info(f"📂 Using folder: `{folder_path}`")
            validated_path = validate_path(folder_path)

            if validated_path and os.path.isdir(validated_path):
                # Find TIFF files
                tiff_files = []
                for ext in ['*.tif', '*.tiff', '*.TIF', '*.TIFF']:
                    tiff_files.extend(glob(os.path.join(validated_path, ext)))

                # Remove duplicates (case-insensitive filesystems may match same file multiple times)
                tiff_files = list(set(tiff_files))

                if tiff_files:
                    st.success(f"✓ Found {len(tiff_files)} TIFF file(s) in folder")

                    # Get info for all files
                    file_info_list = []
                    for tiff_file in tiff_files:
                        info = get_image_info(tiff_file)
                        info['path'] = tiff_file
                        info['name'] = os.path.basename(tiff_file)
                        file_info_list.append(info)

                    # Filter valid files
                    valid_files = [f for f in file_info_list if f['valid']]
                    invalid_files = [f for f in file_info_list if not f['valid']]

                    if invalid_files:
                        st.warning(f"⚠️ {len(invalid_files)} file(s) could not be read and will be skipped")

                    if valid_files:
                        st.subheader("Select Images to Process")

                        # Select all / clear all buttons
                        col1, col2, col3 = st.columns([1, 1, 3])
                        with col1:
                            if st.button("✓ Select All"):
                                for i in range(len(valid_files)):
                                    st.session_state[f"select_{i}"] = True
                                st.rerun()
                        with col2:
                            if st.button("✗ Clear All"):
                                for i in range(len(valid_files)):
                                    st.session_state[f"select_{i}"] = False
                                st.rerun()

                        # Show files with checkboxes
                        for idx, info in enumerate(valid_files):
                            checkbox_key = f"select_{idx}"
                            if checkbox_key not in st.session_state:
                                st.session_state[checkbox_key] = False

                            selected = st.checkbox(
                                f"**{info['name']}**  -  {info['shape']} • {info['slices']} slice(s) • {info['size_mb']:.1f} MB",
                                value=st.session_state[checkbox_key],
                                key=checkbox_key
                            )

                            if selected:
                                selected_files.append(info['path'])

                        if selected_files:
                            st.info(f"📊 {len(selected_files)} image(s) selected for processing")
                        else:
                            st.warning("⚠️ No images selected")
                else:
                    st.warning("⚠️ No TIFF files found in this folder")
            elif validated_path:
                st.error("❌ Path exists but is not a directory")
            else:
                st.error("❌ Folder not found. Please check the path.")

    else:  # Upload Files
        st.markdown("---")
        uploaded_files = st.file_uploader(
            "Choose TIFF files",
            type=['tif', 'tiff'],
            accept_multiple_files=True,
            help="Upload one or more TIFF images (grayscale or RGB, single or multi-slice)"
        )

        if uploaded_files:
            st.success(f"✓ {len(uploaded_files)} file(s) uploaded")

            # Show file info
            with st.expander("📋 Uploaded Files Details"):
                for f in uploaded_files:
                    file_size = len(f.getvalue()) / (1024 * 1024)  # MB
                    st.write(f"- **{f.name}** ({file_size:.2f} MB)")

            selected_files = uploaded_files
            file_source_name = "uploads"

    # Run section
    st.markdown("---")
    st.header("🚀 Process Images")

    # Run button
    run_button = st.button(
        "▶️ Start Segmentation",
        type="primary",
        disabled=(not selected_files)
    )

    if not selected_files and not run_button:
        st.info("👆 Select or upload images above to begin")

    # Processing
    if run_button and selected_files:
        # Create output directory
        output_dir = os.path.join(os.path.dirname(__file__), "streamlit_results", file_source_name)
        os.makedirs(output_dir, exist_ok=True)

        try:
            with st.status("Processing images...", expanded=True) as status:
                # Progress tracking inside status block
                progress_bar = st.progress(0)
                status_text = st.empty()

                def update_progress(current, total, message):
                    """Callback to update UI progress."""
                    progress_bar.progress(current / 100)
                    status_text.text(message)

                # Run segmentation
                results = run_segmentation(
                    image_source=selected_files,
                    output_dir=output_dir,
                    target_resolution=target_resolution,
                    threshold=threshold,
                    use_gpu=use_gpu,
                    progress_callback=update_progress
                )

                status_text.text("✅ Segmentation complete!")
                status.update(label="✅ Processing complete!", state="complete")

            # Log to history
            image_names = [os.path.basename(f) if isinstance(f, str) else f.name for f in selected_files]
            log_processing_history(image_names, output_dir, status="success")

            # Display results
            st.success("🎉 Segmentation completed successfully!")

            st.header("📊 Results")

            # Results summary
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Binary Masks", len(results['binary_masks']))
            with col2:
                st.metric("Pseudo-color", len(results['pseudo_color']))
            with col3:
                st.metric("Z-stacks", len(results['z_stacks']))

            # Preview results
            if results['z_stacks']:
                st.subheader("🖼️ Preview")

                # Show first result
                result_file = results['z_stacks'][0]
                try:
                    img_data = tifffile.imread(result_file)

                    # Display info
                    if img_data.ndim == 3:
                        # Check if RGB or z-stack
                        last_dim = img_data.shape[2]
                        if last_dim in [1, 3, 4]:
                            # RGB/RGBA image
                            st.info(f"Single RGB image: {img_data.shape[0]}×{img_data.shape[1]}×{img_data.shape[2]} channels")
                            st.image(img_data, caption=Path(result_file).name)
                        else:
                            # Z-stack
                            st.info(f"Z-stack with {img_data.shape[0]} slices, {img_data.shape[1]}×{img_data.shape[2]} pixels")
                            # Show middle slice
                            middle_slice = img_data[img_data.shape[0] // 2]
                            st.image(middle_slice, caption=f"{Path(result_file).name} (middle slice)")
                    elif img_data.ndim == 2:
                        st.info(f"Single image: {img_data.shape[0]}×{img_data.shape[1]} pixels")
                        st.image(img_data, caption=Path(result_file).name)
                except Exception as e:
                    st.warning(f"Could not preview image: {e}")

            # Download section
            st.subheader("💾 Download Results")

            # Create ZIP file
            zip_buffer = BytesIO()
            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                # Add all results
                for category, files in results.items():
                    for file_path in files:
                        arcname = os.path.join(category, os.path.basename(file_path))
                        zip_file.write(file_path, arcname)

            zip_buffer.seek(0)

            st.download_button(
                label="📦 Download All Results (ZIP)",
                data=zip_buffer,
                file_name="modl_segmentation_results.zip",
                mime="application/zip"
            )

            # Individual downloads
            with st.expander("📂 Download Individual Files"):
                for z_stack_file in results['z_stacks']:
                    with open(z_stack_file, 'rb') as f:
                        st.download_button(
                            label=f"⬇️ {os.path.basename(z_stack_file)}",
                            data=f,
                            file_name=os.path.basename(z_stack_file),
                            mime="image/tiff",
                            key=f"download_{os.path.basename(z_stack_file)}"
                        )

        except Exception as e:
            st.error(f"❌ Error during processing: {str(e)}")
            with st.expander("🔍 Error Details"):
                st.exception(e)

            # Log error to history
            image_names = [os.path.basename(f) if isinstance(f, str) else f.name for f in selected_files]
            log_processing_history(image_names, output_dir, status="error", error_msg=str(e))

# ============================================================================
# ANALYSIS TAB
# ============================================================================
with tab_analysis:
    st.markdown("Analyze segmented mitochondrial images to extract morphological and functional insights.")

    # Main content
    st.header("📁 Image Source")

    # Source type selection
    analysis_source_type = st.radio(
        "Choose how to provide segmented images:",
        ["📂 Select from Folder", "📤 Upload Files"],
        horizontal=True,
        help="Folder selection is recommended for large files",
        key="analysis_source_type"
    )

    analysis_selected_files = []
    analysis_file_source_name = "analysis_images"

    if analysis_source_type == "📂 Select from Folder":
        st.markdown("---")

        # Preset folders
        col1, col2 = st.columns([3, 1])

        with col1:
            analysis_preset_folders = {
                "Segmentation results": "streamlit_results/images",
                "Final results": "final_results",
                "Custom path...": ""
            }

            analysis_folder_choice = st.selectbox(
                "Select a preset folder or choose custom:",
                list(analysis_preset_folders.keys()),
                key="analysis_folder_choice"
            )

        # Handle folder path
        if analysis_folder_choice == "Custom path...":
            analysis_folder_path = st.text_input(
                "Enter folder path:",
                placeholder="e.g., ./results or /absolute/path",
                help="Enter the path to your folder containing segmented TIFF images",
                key="analysis_folder_path"
            )
        else:
            analysis_folder_path = analysis_preset_folders[analysis_folder_choice]

        # Validate and list images
        if analysis_folder_path:
            # Convert relative paths to absolute
            if not os.path.isabs(analysis_folder_path):
                analysis_folder_path = os.path.join(os.path.dirname(__file__), analysis_folder_path)

            st.info(f"📂 Using folder: `{analysis_folder_path}`")
            validated_analysis_path = validate_path(analysis_folder_path)

            if validated_analysis_path and os.path.isdir(validated_analysis_path):
                # Find TIFF files
                analysis_tiff_files = []
                for ext in ['*.tif', '*.tiff', '*.TIF', '*.TIFF']:
                    analysis_tiff_files.extend(glob(os.path.join(validated_analysis_path, ext)))

                # Remove duplicates
                analysis_tiff_files = list(set(analysis_tiff_files))

                if analysis_tiff_files:
                    st.success(f"✓ Found {len(analysis_tiff_files)} TIFF file(s) in folder")

                    # Get info for all files
                    analysis_file_info_list = []
                    for tiff_file in analysis_tiff_files:
                        info = get_image_info(tiff_file)
                        info['path'] = tiff_file
                        info['name'] = os.path.basename(tiff_file)
                        analysis_file_info_list.append(info)

                    # Filter valid files
                    analysis_valid_files = [f for f in analysis_file_info_list if f['valid']]
                    analysis_invalid_files = [f for f in analysis_file_info_list if not f['valid']]

                    if analysis_invalid_files:
                        st.warning(f"⚠️ {len(analysis_invalid_files)} file(s) could not be read and will be skipped")

                    if analysis_valid_files:
                        st.subheader("Select Image to Analyze")
                        st.info("ℹ️ 3D analysis processes one file at a time for optimal performance")

                        # Radio buttons for single selection
                        file_options = [f"{info['name']}  -  {info['shape']} • {info['slices']} slice(s) • {info['size_mb']:.1f} MB"
                                       for info in analysis_valid_files]

                        selected_idx = st.radio(
                            "Choose one file:",
                            range(len(analysis_valid_files)),
                            format_func=lambda i: file_options[i],
                            key="analysis_file_selection"
                        )

                        if selected_idx is not None:
                            analysis_selected_files.append(analysis_valid_files[selected_idx]['path'])
                            st.success(f"✓ Selected: **{analysis_valid_files[selected_idx]['name']}**")
                else:
                    st.warning("⚠️ No TIFF files found in this folder")
            elif validated_analysis_path:
                st.error("❌ Path exists but is not a directory")
            else:
                st.error("❌ Folder not found. Please check the path.")

    else:  # Upload Files
        st.markdown("---")
        st.info("ℹ️ 3D analysis processes one file at a time for optimal performance")

        analysis_uploaded_file = st.file_uploader(
            "Choose a segmented TIFF file",
            type=['tif', 'tiff'],
            accept_multiple_files=False,
            help="Upload one segmented TIFF z-stack image",
            key="analysis_file_uploader"
        )

        if analysis_uploaded_file:
            file_size = len(analysis_uploaded_file.getvalue()) / (1024 * 1024)  # MB
            st.success(f"✓ Uploaded: **{analysis_uploaded_file.name}** ({file_size:.2f} MB)")

            analysis_selected_files = [analysis_uploaded_file]
            analysis_file_source_name = "analysis_uploads"

    # Analysis section
    st.markdown("---")
    st.header("🧊 3D Morphology Analysis")

    if analysis_selected_files:
        st.markdown("Configure 3D analysis parameters:")

        # Analysis configuration
        col1, col2, col3 = st.columns(3)

        with col1:
            z_spacing = st.number_input(
                "Z-spacing (μm/slice)",
                min_value=0.01,
                max_value=5.0,
                value=0.16,
                step=0.01,
                help="Axial spacing between z-slices (your data: 0.16 μm)",
                key="z_spacing"
            )

        with col2:
            xy_spacing = st.number_input(
                "XY-spacing (μm/pixel)",
                min_value=0.001,
                max_value=1.0,
                value=0.0425,
                step=0.001,
                format="%.4f",
                help="Lateral pixel size (your data: 67.61/1590 = 0.0425 μm)",
                key="xy_spacing"
            )

        with col3:
            min_volume = st.number_input(
                "Min volume (μm³)",
                min_value=0.0,
                max_value=10.0,
                value=0.1,
                step=0.1,
                help="Minimum mitochondrial volume to include (filters debris)",
                key="min_volume"
            )

        # Labeling method selection
        st.markdown("#### 🔬 Labeling Method")

        from core.labeling_methods_3d import LABELING_METHODS

        method_options = list(LABELING_METHODS.keys())
        method_names = [LABELING_METHODS[k]['name'] for k in method_options]
        method_descriptions = [f"{LABELING_METHODS[k]['description']} - Best for: {LABELING_METHODS[k]['best_for']}"
                              for k in method_options]

        selected_method_idx = st.selectbox(
            "Segmentation Method",
            options=range(len(method_options)),
            format_func=lambda i: method_names[i],
            index=0,
            help="Choose labeling strategy based on mitochondrial network density",
            key="labeling_method"
        )

        selected_method_key = method_options[selected_method_idx]
        st.info(f"ℹ️ {method_descriptions[selected_method_idx]}")

        # Method-specific parameters
        col1, col2 = st.columns(2)

        if selected_method_key == 'connected_components':
            with col1:
                connectivity = st.selectbox(
                    "3D Connectivity",
                    options=[3, 2, 1],
                    index=0,
                    format_func=lambda x: {3: "26-connectivity (face+edge+corner)",
                                           2: "18-connectivity (face+edge)",
                                           1: "6-connectivity (face only)"}[x],
                    help="How voxels connect in 3D. 26-connectivity recommended for tubular networks",
                    key="connectivity"
                )
            with col2:
                min_volume_voxels_cc = st.number_input(
                    "Min volume (voxels)",
                    min_value=0,
                    max_value=1000,
                    value=10,
                    step=10,
                    help="Filter out objects smaller than this (noise removal)",
                    key="min_volume_voxels_cc"
                )

        elif selected_method_key == 'watershed_distance':
            with col1:
                min_distance = st.number_input(
                    "Min distance between peaks (voxels)",
                    min_value=1,
                    max_value=50,
                    value=5,
                    step=1,
                    help="Minimum distance between mitochondria centers. Increase if over-segmenting",
                    key="min_distance"
                )
            with col2:
                min_volume_voxels_wd = st.number_input(
                    "Min volume (voxels)",
                    min_value=0,
                    max_value=1000,
                    value=10,
                    step=10,
                    help="Filter out objects smaller than this",
                    key="min_volume_voxels_wd"
                )

        elif selected_method_key == 'morphological_opening':
            with col1:
                opening_radius = st.number_input(
                    "Opening radius (voxels)",
                    min_value=1,
                    max_value=10,
                    value=2,
                    step=1,
                    help="Larger values break thicker connections (may disconnect valid structures!)",
                    key="opening_radius"
                )
            with col2:
                connectivity_mo = st.selectbox(
                    "3D Connectivity",
                    options=[3, 2, 1],
                    index=0,
                    format_func=lambda x: {3: "26-connectivity", 2: "18-connectivity", 1: "6-connectivity"}[x],
                    key="connectivity_mo"
                )
            min_volume_voxels_mo = st.number_input(
                "Min volume (voxels)",
                min_value=0,
                max_value=1000,
                value=10,
                step=10,
                key="min_volume_voxels_mo"
            )

        elif selected_method_key == 'watershed_hminima':
            with col1:
                h_value = st.slider(
                    "H-value (minima suppression)",
                    min_value=0.1,
                    max_value=1.0,
                    value=0.3,
                    step=0.05,
                    help="Higher values = more aggressive noise suppression (less splitting)",
                    key="h_value"
                )
            with col2:
                min_volume_voxels_wh = st.number_input(
                    "Min volume (voxels)",
                    min_value=0,
                    max_value=1000,
                    value=10,
                    step=10,
                    key="min_volume_voxels_wh"
                )

        st.markdown("---")

        # Visualization checkbox
        enable_3d_viz = st.checkbox(
            "Generate 3D Visualization",
            value=True,
            help="Uncheck to skip 3D visualization and speed up analysis",
            key="enable_3d_viz"
        )

        st.markdown("#### ⚡ Performance Options")
        col1, col2 = st.columns(2)

        with col1:
            calculate_surface_area = st.checkbox(
                "Calculate Surface Area & Shape Metrics",
                value=True,
                help="Uncheck for MUCH faster analysis (only volume will be calculated). Surface area calculation uses marching cubes which is slow.",
                key="calculate_surface_area"
            )

        with col2:
            if not calculate_surface_area:
                st.warning("⚡ Fast mode: Only volume will be calculated")

        # Visualization options (only show if enabled)
        if enable_3d_viz:
            with st.expander("🎨 Visualization Settings", expanded=True):
                col1, col2, col3 = st.columns(3)

                with col1:
                    viz_opacity = st.slider(
                        "Mesh Opacity",
                        min_value=0.0,
                        max_value=1.0,
                        value=0.8,
                        step=0.1,
                        key="viz_opacity"
                    )

                with col2:
                    viz_colormap = st.selectbox(
                        "Color Scheme",
                        options=["hsv", "rainbow", "qualitative"],
                        index=0,
                        key="viz_colormap"
                    )

                with col3:
                    max_mito_viz = st.number_input(
                        "Max mitochondria",
                        min_value=10,
                        max_value=200,
                        value=50,
                        step=10,
                        help="Limit to N largest",
                        key="max_mito_viz"
                    )
        else:
            st.info("⚡ 3D visualization disabled - analysis will be faster!")
            # Set default values when visualization is disabled
            viz_opacity = 0.8
            viz_colormap = "hsv"
            max_mito_viz = 50

        # Run analysis button
        if st.button(
            "▶️ Run 3D Analysis",
            type="primary",
            key="run_3d_analysis"
        ):
            # Process the selected file
            if analysis_selected_files:
                file_path = analysis_selected_files[0]
                file_name = os.path.basename(file_path) if isinstance(file_path, str) else file_path.name

                st.markdown(f"### Processing: {file_name}")

                try:
                    # Load z-stack
                    with st.spinner("📂 Loading z-stack..."):
                        if isinstance(file_path, str):
                            # From folder
                            img_stack = tifffile.imread(file_path)
                        else:
                            # From upload
                            img_stack = tifffile.imread(BytesIO(file_path.getvalue()))

                    # Ensure binary
                    binary_stack = img_stack > 0

                    # Check if 3D
                    if binary_stack.ndim == 2:
                        st.error("❌ Single slice image detected. 3D analysis requires z-stack.")
                        st.stop()
                    elif binary_stack.ndim == 3 and binary_stack.shape[0] == 1:
                        st.error("❌ Only 1 slice in z-stack. 3D analysis requires multiple slices.")
                        st.stop()

                    st.info(f"📊 Z-stack shape: {binary_stack.shape} (Z×Y×X)")

                    # 3D labeling - use selected method
                    with st.spinner(f"🔬 Labeling mitochondria using {method_names[selected_method_idx]}..."):
                        labeling_func = LABELING_METHODS[selected_method_key]['function']

                        # Call appropriate function with method-specific parameters
                        if selected_method_key == 'connected_components':
                            labeled_stack, num_mito = labeling_func(
                                binary_stack,
                                connectivity=connectivity,
                                min_volume_voxels=min_volume_voxels_cc
                            )
                        elif selected_method_key == 'watershed_distance':
                            # Pass voxel spacing for proper anisotropic distance calculation
                            voxel_spacing = (z_spacing, xy_spacing, xy_spacing)
                            labeled_stack, num_mito = labeling_func(
                                binary_stack,
                                min_distance=min_distance,
                                min_volume_voxels=min_volume_voxels_wd,
                                spacing=voxel_spacing
                            )
                        elif selected_method_key == 'morphological_opening':
                            labeled_stack, num_mito = labeling_func(
                                binary_stack,
                                opening_radius=opening_radius,
                                connectivity=connectivity_mo,
                                min_volume_voxels=min_volume_voxels_mo
                            )
                        elif selected_method_key == 'watershed_hminima':
                            # Pass voxel spacing for proper anisotropic distance calculation
                            voxel_spacing = (z_spacing, xy_spacing, xy_spacing)
                            labeled_stack, num_mito = labeling_func(
                                binary_stack,
                                h_value=h_value,
                                min_volume_voxels=min_volume_voxels_wh,
                                spacing=voxel_spacing
                            )

                    st.success(f"✅ Found {num_mito} mitochondria")

                    if num_mito == 0:
                        st.warning("⚠️ No mitochondria detected. Try adjusting parameters.")

                    # Calculate 3D morphology
                    spinner_msg = "📐 Calculating 3D morphological properties..." if calculate_surface_area else "⚡ Calculating volumes (fast mode)..."
                    with st.spinner(spinner_msg):
                        voxel_size = (z_spacing, xy_spacing, xy_spacing)
                        props_df = measure_3d_regionprops(
                            labeled_stack,
                            voxel_size=voxel_size,
                            min_volume_um3=min_volume,
                            calculate_surface_area=calculate_surface_area
                        )

                    if len(props_df) == 0:
                        st.warning(f"⚠️ No mitochondria above {min_volume} μm³ threshold.")

                    st.success(f"✅ Analyzed {len(props_df)} mitochondria")

                    # Display results
                    st.markdown("#### 📊 Morphological Properties")

                    # Summary statistics
                    if calculate_surface_area:
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Mitochondria", len(props_df))
                        with col2:
                            st.metric("Mean Volume", f"{props_df['volume_um3'].mean():.2f} μm³")
                        with col3:
                            st.metric("Mean Sphericity", f"{props_df['sphericity'].mean():.3f}")
                        with col4:
                            st.metric("Total Volume", f"{props_df['volume_um3'].sum():.2f} μm³")
                    else:
                        # Fast mode - only volume metrics
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total Mitochondria", len(props_df))
                        with col2:
                            st.metric("Mean Volume", f"{props_df['volume_um3'].mean():.2f} μm³")
                        with col3:
                            st.metric("Total Volume", f"{props_df['volume_um3'].sum():.2f} μm³")

                    # Full data table
                    if calculate_surface_area:
                        st.dataframe(
                            props_df.style.format({
                                'volume_um3': '{:.2f}',
                                'surface_area_um2': '{:.2f}',
                                'sphericity': '{:.3f}',
                                'compactness': '{:.3f}',
                                'surface_to_volume_ratio': '{:.3f}'
                            }),
                            use_container_width=True,
                            height=300
                        )
                    else:
                        # Fast mode - only volume column
                        st.dataframe(
                            props_df.style.format({
                                'volume_um3': '{:.2f}'
                            }),
                            use_container_width=True,
                            height=300
                        )

                    # Volume distribution graph
                    st.markdown("#### 📊 Volume Distribution")

                    import plotly.express as px

                    fig_hist = px.histogram(
                        props_df,
                        x='volume_um3',
                        nbins=30,
                        title='Mitochondrial Volume Distribution',
                        labels={'volume_um3': 'Volume (μm³)', 'count': 'Count'},
                        color_discrete_sequence=['#636EFA']
                    )

                    fig_hist.update_layout(
                        xaxis_title='Volume (μm³)',
                        yaxis_title='Count',
                        showlegend=False,
                        hovermode='x unified'
                    )

                    fig_hist.update_traces(
                        hovertemplate='Volume: %{x:.2f} μm³<br>Count: %{y}<extra></extra>'
                    )

                    st.plotly_chart(fig_hist, width="100%")

                    # Download CSV
                    csv_data = props_df.to_csv(index=False)
                    st.download_button(
                        "📥 Download Results (CSV)",
                        data=csv_data,
                        file_name=f"{Path(file_name).stem}_3d_morphology.csv",
                        mime="text/csv",
                        key="download_csv_analysis"
                    )

                    # 3D Visualization (conditional)
                    if enable_3d_viz:
                        st.markdown("#### 🧊 Interactive 3D Visualization")

                        with st.spinner("🎨 Generating 3D visualization..."):
                            fig = visualize_labeled_mitochondria_plotly(
                                labeled_stack,
                                voxel_size=voxel_size,
                                opacity=viz_opacity,
                                colormap=viz_colormap,
                                max_mitochondria=max_mito_viz
                            )

                        st.plotly_chart(fig, width="100%")

                        # Export HTML
                        html_filename = f"{Path(file_name).stem}_3d_visualization.html"
                        html_path = os.path.join("streamlit_results", html_filename)

                        # Create output directory if needed
                        os.makedirs("streamlit_results", exist_ok=True)

                        export_interactive_html(fig, html_path, include_plotlyjs=True)

                        # Download HTML
                        with open(html_path, 'rb') as f:
                            st.download_button(
                                "📥 Download Interactive 3D (HTML)",
                                data=f,
                                file_name=html_filename,
                                mime="text/html",
                                key="download_html_analysis"
                            )
                    else:
                        st.info("⚡ 3D visualization skipped - analysis completed faster!")

                    st.success(f"✅ Analysis complete for {file_name}")
                    st.markdown("---")

                except Exception as e:
                    st.error(f"❌ Error processing {file_name}: {str(e)}")
                    import traceback
                    with st.expander("🔍 Error Details"):
                        st.code(traceback.format_exc())

    else:
        st.info("👆 Please select images above to perform 3D morphological analysis")

        st.markdown("""
        ### 3D Analysis Features:

        - **True 3D Volume Calculation** - Accounts for anisotropic voxel spacing (Z ≠ XY)
        - **Surface Area** - Using marching cubes algorithm (gold standard)
        - **Sphericity** - Measures how sphere-like each mitochondrion is (0-1)
        - **Compactness** - Volume-to-surface-area ratio
        - **Interactive 3D Visualization** - Rotate, zoom, explore each mitochondrion
        - **Color-coded Networks** - Each mitochondrion in distinct color
        - **Export Options** - CSV data + standalone HTML visualization

        #### Recommended Voxel Spacing:
        - **Confocal microscopy**: Z = 0.3-0.5 μm, XY = 0.1-0.2 μm
        - **Widefield microscopy**: Z = 0.2-0.3 μm, XY = 0.15-0.25 μm
        - **STED/super-resolution**: Z = 0.1-0.2 μm, XY = 0.02-0.05 μm
        """)

# ============================================================================
# NETWORK ANALYSIS TAB
# ============================================================================
with tab_network:
    st.markdown("# 🕸️ Network Analysis")
    st.markdown("""
    Analyze mitochondrial network topology using 3D skeleton-based metrics.

    **What this analyzes:**
    - Skeleton extraction (medial axis)
    - Branch counting and connectivity
    - Junction detection
    - Network fragmentation

    **Requirements:**
    - Segmented z-stack (binary masks from Segmentation tab)
    - Voxel spacing information
    """)

    st.divider()

    # ============================================================================
    # Input Selection
    # ============================================================================
    st.header("📁 Input Data")

    # Input source selection
    input_source = st.radio(
        "Choose input method:",
        ["Select Folder", "Upload Files"],
        horizontal=True,
        key="network_input_method"
    )

    network_selected_files = []
    selected_stack_path = None

    if input_source == "Select Folder":
        st.markdown("---")
        folder_path_net = st.text_input(
            "📂 Folder Path",
            value="streamlit_results/images",
            help="Enter folder path containing segmented TIFF z-stacks",
            key="network_folder_path"
        )

        validated_path_net = None
        if folder_path_net:
            if not os.path.isabs(folder_path_net):
                folder_path_net = os.path.join(os.path.dirname(__file__), folder_path_net)

            if os.path.exists(folder_path_net) and os.path.isdir(folder_path_net):
                validated_path_net = folder_path_net
                st.success(f"✓ Folder found: `{validated_path_net}`")

                # Scan for TIFF files (only in specified folder, not subdirectories)
                tiff_files = []
                try:
                    for file in os.listdir(validated_path_net):
                        file_path = os.path.join(validated_path_net, file)
                        if os.path.isfile(file_path) and file.lower().endswith(('.tif', '.tiff')):
                            tiff_files.append({
                                'path': file_path,
                                'name': file,
                                'relative_path': file
                            })
                except Exception as e:
                    st.error(f"Error scanning folder: {e}")

                if tiff_files:
                    # Get file info
                    network_valid_files = []
                    for file_dict in tiff_files:
                        try:
                            info = get_image_info(file_dict['path'])
                            if info['slices'] > 0:  # Has z-stack
                                network_valid_files.append({
                                    **file_dict,
                                    **info
                                })
                        except Exception as e:
                            st.warning(f"⚠️ Could not read {file_dict['name']}: {e}")

                    if network_valid_files:
                        st.subheader("Select Image to Analyze")
                        st.info("ℹ️ Network analysis processes one file at a time for optimal performance")

                        # Radio buttons for single selection
                        file_options = [f"{info['name']}  -  {info['shape']} • {info['slices']} slice(s) • {info['size_mb']:.1f} MB"
                                       for info in network_valid_files]

                        selected_idx = st.radio(
                            "Choose one file:",
                            range(len(network_valid_files)),
                            format_func=lambda i: file_options[i],
                            key="network_file_selection"
                        )

                        if selected_idx is not None:
                            selected_stack_path = network_valid_files[selected_idx]['path']
                            st.success(f"✓ Selected: **{network_valid_files[selected_idx]['name']}**")
                else:
                    st.warning("⚠️ No TIFF files found in this folder")
            elif validated_path_net:
                st.error("❌ Path exists but is not a directory")
            else:
                st.error("❌ Folder not found. Please check the path.")

    else:  # Upload Files
        st.markdown("---")
        st.info("ℹ️ Network analysis processes one file at a time for optimal performance")

        uploaded_file = st.file_uploader(
            "Choose a segmented TIFF file",
            type=['tif', 'tiff'],
            accept_multiple_files=False,
            help="Upload one binary z-stack (0=background, >0=mitochondria)",
            key="network_file_uploader"
        )

        if uploaded_file:
            file_size = len(uploaded_file.getvalue()) / (1024 * 1024)  # MB
            st.success(f"✓ Uploaded: **{uploaded_file.name}** ({file_size:.2f} MB)")

            # Save temporarily
            temp_dir = os.path.join(os.path.dirname(__file__), "temp")
            os.makedirs(temp_dir, exist_ok=True)
            temp_path = os.path.join(temp_dir, uploaded_file.name)
            with open(temp_path, 'wb') as f:
                f.write(uploaded_file.getvalue())
            selected_stack_path = temp_path

    st.divider()

    # ============================================================================
    # Parameters
    # ============================================================================
    st.header("⚙️ Analysis Parameters")

    # Voxel spacing
    st.subheader("Voxel Spacing")
    st.markdown("Specify physical dimensions for accurate length measurements.")

    col1, col2, col3 = st.columns(3)

    with col1:
        z_spacing_net = st.number_input(
            "Z-spacing (μm/slice)",
            min_value=0.01,
            max_value=5.0,
            value=0.16,
            step=0.01,
            help="Axial distance between z-slices",
            key="network_z_spacing"
        )

    with col2:
        xy_spacing_net = st.number_input(
            "XY-spacing (μm/pixel)",
            min_value=0.001,
            max_value=1.0,
            value=0.0425,
            step=0.001,
            format="%.4f",
            help="Lateral pixel size",
            key="network_xy_spacing"
        )

    with col3:
        aspect_ratio = z_spacing_net / xy_spacing_net
        st.metric("Aspect Ratio", f"{aspect_ratio:.2f}:1:1", help="Z:Y:X ratio")

    st.divider()

    # Network analysis options
    st.subheader("Metrics to Calculate")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Core Metrics** (Fast)")
        calc_skeleton = st.checkbox("Skeleton Length", value=True, key="net_skel", help="Total length of medial axis (μm)")
        calc_junctions = st.checkbox("Branch Points (Junctions)", value=True, key="net_junc", help="Number of 3-way+ junctions")
        calc_branches = st.checkbox("Branch Count", value=True, key="net_branch", help="Number of branch segments")

    with col2:
        st.markdown("**Advanced Metrics** (Slower)")
        calc_branch_stats = st.checkbox("Branch Length Statistics", value=False, key="net_stats", help="Mean/median/std of branch lengths")
        calc_connectivity = st.checkbox("Connectivity & Fragmentation", value=True, key="net_conn", help="Cell-level phenotype metrics")

    st.divider()

    # Filtering
    st.subheader("Filtering Options")

    col1, col2 = st.columns(2)

    with col1:
        min_voxels_net = st.number_input(
            "Min object size (voxels)",
            min_value=1,
            max_value=10000,
            value=10,
            step=10,
            key="net_min_vox"
        )

    with col2:
        min_skel_length = st.number_input(
            "Min skeleton length (μm)",
            min_value=0.0,
            max_value=100.0,
            value=0.5,
            step=0.1,
            key="net_min_len"
        )

    # Labeling method
    st.divider()
    st.subheader("Labeling Method")

    labeling_methods = {
        "Connected Components": "connected",
        "Watershed (Distance) - Recommended for dense networks": "watershed_distance",
        "Morphological Opening": "opening",
        "Watershed (H-minima)": "watershed_hminima"
    }

    labeling_method_display = st.selectbox(
        "Labeling algorithm:",
        list(labeling_methods.keys()),
        index=0,
        key="net_label_method",
        help="See LABELING_METHODS_GUIDE.md for details"
    )

    labeling_method = labeling_methods[labeling_method_display]

    # Method-specific parameters
    if labeling_method == "watershed_distance":
        min_distance_net = st.slider("Min distance between peaks (voxels)", 1, 20, 5, key="net_min_dist")
    elif labeling_method == "opening":
        opening_radius_net = st.slider("Opening radius (voxels)", 1, 10, 2, key="net_opening")
    elif labeling_method == "watershed_hminima":
        h_value_net = st.slider("H-value", 0.1, 1.0, 0.3, 0.05, key="net_h_value")

    st.divider()

    # ============================================================================
    # Run Analysis
    # ============================================================================
    st.header("▶️ Run Analysis")

    if selected_stack_path:
        try:
            img_info = get_image_info(selected_stack_path)
            estimated_objects = 100
            estimated_time = estimated_objects * 0.5

            st.info(f"**Estimated Time:** {estimated_time:.0f}-{estimated_time*2:.0f} seconds (based on ~{estimated_objects} objects)")
        except:
            pass

    run_network_analysis = st.button(
        "🚀 Run Network Analysis",
        type="primary",
        disabled=(selected_stack_path is None),
        use_container_width=True,
        key="run_network_btn"
    )

    if run_network_analysis and selected_stack_path:
        with st.spinner("Running network analysis..."):
            try:
                # Load z-stack
                progress = st.progress(0.0)
                st.info("Loading z-stack...")
                binary_stack = tifffile.imread(selected_stack_path)

                # Prepare image stack (handles 2D, 3D RGB, 3D z-stack, 4D)
                from core.segmentation import prepare_image_stack
                original_shape = binary_stack.shape
                binary_stack = prepare_image_stack(binary_stack)

                # Show conversion info if shape changed
                if binary_stack.shape != original_shape:
                    st.info(f"Converted {original_shape} → {binary_stack.shape} (RGB→grayscale)")

                # Convert to binary
                binary_stack = binary_stack > 0

                st.success(f"✓ Loaded: shape={binary_stack.shape}")
                progress.progress(0.2)

                # Label mitochondria
                st.info("Labeling mitochondria...")
                voxel_spacing = (z_spacing_net, xy_spacing_net, xy_spacing_net)

                from core import labeling_methods_3d

                if labeling_method == "connected":
                    labeled_stack, num_mito = labeling_methods_3d.label_connected_components(
                        binary_stack, connectivity=3, min_volume_voxels=min_voxels_net
                    )
                elif labeling_method == "watershed_distance":
                    labeled_stack, num_mito = labeling_methods_3d.label_watershed_distance(
                        binary_stack, min_distance=min_distance_net,
                        min_volume_voxels=min_voxels_net, spacing=voxel_spacing
                    )
                elif labeling_method == "opening":
                    labeled_stack, num_mito = labeling_methods_3d.label_morphological_opening(
                        binary_stack, opening_radius=opening_radius_net,
                        connectivity=3, min_volume_voxels=min_voxels_net
                    )
                elif labeling_method == "watershed_hminima":
                    labeled_stack, num_mito = labeling_methods_3d.label_watershed_hminima(
                        binary_stack, h_value=h_value_net, min_volume_voxels=min_voxels_net
                    )

                st.success(f"✓ Labeled {num_mito} mitochondria")
                progress.progress(0.4)

                # Run network analysis
                st.info(f"Analyzing network topology...")

                from core.network_analysis_3d import analyze_network_3d

                network_df = analyze_network_3d(
                    labeled_stack,
                    voxel_size=voxel_spacing,
                    min_volume_voxels=min_voxels_net,
                    min_skeleton_length_um=min_skel_length,
                    calculate_branch_lengths=calc_branch_stats,
                    calculate_branch_diameters=False,
                    calculate_connectivity_indices=calc_connectivity
                )

                progress.progress(1.0)
                st.success(f"✓ Analysis complete! {len(network_df)} objects analyzed")

                # Store results
                st.session_state['network_results'] = network_df
                st.session_state['network_params'] = {
                    'voxel_size': voxel_spacing,
                    'labeling_method': labeling_method_display,
                    'input_file': Path(selected_stack_path).name
                }
                st.session_state['binary_stack_net'] = binary_stack  # For visualization

            except Exception as e:
                st.error(f"Analysis failed: {e}")
                import traceback
                st.code(traceback.format_exc())

    st.divider()

    # ============================================================================
    # Results Display
    # ============================================================================
    if 'network_results' in st.session_state:
        st.header("📊 Results")

        df_net = st.session_state['network_results']
        params_net = st.session_state['network_params']

        # Summary
        st.subheader("Summary Statistics")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Mitochondria", len(df_net))

        with col2:
            if 'skeleton_length_um' in df_net.columns:
                st.metric("Mean Skeleton Length", f"{df_net['skeleton_length_um'].mean():.2f} μm")

        with col3:
            if 'junction_count' in df_net.columns:
                st.metric("Total Junctions", int(df_net['junction_count'].sum()))

        with col4:
            if 'branch_count' in df_net.columns:
                st.metric("Total Branches", int(df_net['branch_count'].sum()))

        # Phenotype
        if 'connectivity_index' in df_net.columns:
            st.subheader("Network Phenotype")
            col1, col2 = st.columns(2)

            with col1:
                conn_idx = df_net['connectivity_index'].iloc[0]
                st.metric("Connectivity Index", f"{conn_idx:.3f}")

                if conn_idx < 0.1:
                    phenotype = "🔴 Fragmented"
                elif conn_idx < 0.5:
                    phenotype = "🟡 Intermediate"
                else:
                    phenotype = "🟢 Networked"
                st.info(f"**Phenotype:** {phenotype}")

            with col2:
                if 'fragmentation_index' in df_net.columns:
                    frag_idx = df_net['fragmentation_index'].iloc[0]
                    st.metric("Fragmentation Index", f"{frag_idx:.3f}")

        st.divider()

        # Data table
        st.subheader("Per-Mitochondrion Data")
        st.dataframe(df_net, use_container_width=True, height=400)

        st.divider()

        # Visualizations
        st.subheader("📈 Visualizations")
        import plotly.express as px

        tab_hist_net, tab_scatter_net = st.tabs(["Histograms", "Scatter Plots"])

        with tab_hist_net:
            hist_col = st.selectbox("Metric:", [c for c in df_net.columns if c != 'label'], key="net_hist")
            fig = px.histogram(df_net, x=hist_col, nbins=30, title=f"Distribution of {hist_col}")
            st.plotly_chart(fig, use_container_width=True)

        with tab_scatter_net:
            col1, col2 = st.columns(2)
            with col1:
                x_col = st.selectbox("X-axis:", [c for c in df_net.columns if c != 'label'], key="net_x")
            with col2:
                y_col = st.selectbox("Y-axis:", [c for c in df_net.columns if c != 'label'], index=1, key="net_y")

            fig = px.scatter(df_net, x=x_col, y=y_col, hover_data=['label'])
            st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # 3D Skeleton Visualization
        st.subheader("🕸️ 3D Skeleton Visualization")

        st.markdown("""
        Visualize the skeleton network in 3D with interactive rotation and zoom.
        - **Red circles**: Junction points (branch points)
        - **Blue diamonds**: Endpoints
        - **Lines**: Skeleton segments
        """)

        # Import visualization function
        from core.visualization_3d import visualize_skeleton_network_3d
        from core.network_analysis_3d import extract_3d_skeleton

        # Visualization options
        col1, col2 = st.columns(2)

        with col1:
            show_junctions_viz = st.checkbox("Show Junction Points", value=True, key="viz_junctions")
            line_width_viz = st.slider("Line Width", min_value=1, max_value=10, value=3, key="viz_line_width")

        with col2:
            show_endpoints_viz = st.checkbox("Show Endpoints", value=True, key="viz_endpoints")
            max_mito_viz = st.slider(
                "Max mitochondria to visualize (performance)",
                min_value=1,
                max_value=min(100, len(df_net)),
                value=min(10, len(df_net)),
                key="viz_max_mito"
            )

        if st.button("🎨 Generate 3D Skeleton Visualization", use_container_width=True, key="generate_skeleton_viz"):
            with st.spinner("Generating 3D visualization..."):
                try:
                    # Load binary stack if not already in session
                    if 'binary_stack_net' not in st.session_state:
                        st.error("Binary stack not found. Please re-run the analysis.")
                    else:
                        binary_stack = st.session_state['binary_stack_net']
                        voxel_size = st.session_state['network_params']['voxel_size']

                        # Extract full skeleton
                        st.info("Extracting skeleton from binary stack...")
                        skeleton = extract_3d_skeleton(binary_stack)

                        st.info(f"Generating visualization (showing top {max_mito_viz} mitochondria)...")

                        # Create visualization
                        fig_skeleton = visualize_skeleton_network_3d(
                            skeleton,
                            voxel_size=voxel_size,
                            line_color='rgb(255, 100, 100)',
                            line_width=line_width_viz,
                            show_junction_points=show_junctions_viz,
                            junction_color='rgb(255, 0, 0)',
                            junction_size=8,
                            show_endpoint_markers=show_endpoints_viz,
                            endpoint_color='rgb(0, 150, 255)',
                            endpoint_size=6,
                            title='3D Mitochondrial Skeleton Network'
                        )

                        # Display
                        st.plotly_chart(fig_skeleton, use_container_width=True)

                        # Export option
                        st.markdown("**Export 3D Visualization**")
                        col1, col2 = st.columns(2)

                        with col1:
                            html_buffer = StringIO()
                            fig_skeleton.write_html(html_buffer, include_plotlyjs='cdn')

                            st.download_button(
                                "📥 Download Interactive HTML",
                                html_buffer.getvalue(),
                                file_name=f"skeleton_3d_{params_net['input_file']}.html",
                                mime="text/html",
                                use_container_width=True
                            )

                        with col2:
                            st.info("💡 The HTML file can be opened in any browser for interactive 3D exploration!")

                except Exception as e:
                    st.error(f"Visualization failed: {e}")
                    st.code(traceback.format_exc())

        st.divider()

        # Export
        st.subheader("💾 Export Results")

        col1, col2 = st.columns(2)

        with col1:
            csv_net = df_net.to_csv(index=False)
            st.download_button(
                "📥 Download CSV",
                csv_net,
                file_name=f"network_analysis_{params_net['input_file']}.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col2:
            import io
            import pandas as pd
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
                df_net.to_excel(writer, sheet_name='Network Analysis', index=False)

            st.download_button(
                "📥 Download Excel",
                buffer.getvalue(),
                file_name=f"network_analysis_{params_net['input_file']}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )

# ============================================================================
# HISTORY TAB
# ============================================================================
with tab_history:
    st.markdown("View processing history and track all segmentation runs.")

    # Load history
    history = load_processing_history()

    if not history:
        st.info("📋 No processing history yet. Process some images in the Segmentation tab to see them here!")
    else:
        st.header("📜 Processing History")

        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Runs", len(history))
        with col2:
            successful = sum(1 for h in history if h['status'] == 'success')
            st.metric("Successful", successful)
        with col3:
            failed = sum(1 for h in history if h['status'] == 'error')
            st.metric("Failed", failed)
        with col4:
            total_images = sum(h['num_images'] for h in history)
            st.metric("Total Images", total_images)

        st.markdown("---")

        # Filter options
        col1, col2 = st.columns([2, 1])
        with col1:
            filter_status = st.selectbox(
                "Filter by status:",
                ["All", "Success", "Error"],
                key="history_filter"
            )
        with col2:
            sort_order = st.selectbox(
                "Sort by:",
                ["Newest First", "Oldest First"],
                key="history_sort"
            )

        # Filter and sort
        filtered_history = history
        if filter_status == "Success":
            filtered_history = [h for h in history if h['status'] == 'success']
        elif filter_status == "Error":
            filtered_history = [h for h in history if h['status'] == 'error']

        if sort_order == "Oldest First":
            filtered_history = list(reversed(filtered_history))

        # Display history entries
        st.subheader(f"📊 {len(filtered_history)} Run(s)")

        for idx, entry in enumerate(filtered_history):
            # Parse timestamp
            try:
                timestamp = datetime.fromisoformat(entry['timestamp'])
                time_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")
            except:
                time_str = entry['timestamp']

            # Status indicator
            if entry['status'] == 'success':
                status_icon = "✅"
                status_color = "green"
            else:
                status_icon = "❌"
                status_color = "red"

            # Create expander for each run
            with st.expander(f"{status_icon} **Run {len(filtered_history) - idx}** - {time_str} ({entry['num_images']} image(s))"):
                col1, col2 = st.columns([2, 1])

                with col1:
                    st.markdown(f"**Status:** :{status_color}[{entry['status'].upper()}]")
                    st.markdown(f"**Output Directory:** `{entry['output_dir']}`")
                    st.markdown(f"**Number of Images:** {entry['num_images']}")

                with col2:
                    st.markdown(f"**Timestamp:**")
                    st.code(time_str, language=None)

                # Show image list
                st.markdown("**Processed Images:**")
                for img_name in entry['images']:
                    st.write(f"- {img_name}")

                # Show error if present
                if 'error' in entry:
                    st.markdown("**Error Message:**")
                    st.error(entry['error'])

                # Show output files if directory exists
                if os.path.exists(entry['output_dir']):
                    output_files = glob(os.path.join(entry['output_dir'], '*', '*'))
                    if output_files:
                        st.markdown(f"**Output Files:** {len(output_files)} file(s) generated")

        # Clear history button
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 1, 3])
        with col1:
            if st.button("🗑️ Clear History", type="secondary"):
                history_file = os.path.join(os.path.dirname(__file__), "processing_history.json")
                if os.path.exists(history_file):
                    os.remove(history_file)
                    st.success("History cleared!")
                    st.rerun()

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: gray; font-size: 0.9em;'>
    MoDL - Mitochondrial Segmentation & Function Prediction<br>
    Built with Streamlit • Powered by TensorFlow
</div>
""", unsafe_allow_html=True)