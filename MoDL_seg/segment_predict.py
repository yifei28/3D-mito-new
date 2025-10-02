import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TF info/warning messages
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN optimizations message

import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Suppress TensorFlow logging warnings
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import cv2
import numpy as np
from glob import glob
from pathlib import Path
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import *
from tensorflow.keras.preprocessing.image import load_img, img_to_array, array_to_img
import shutil
import preprocess
import postprocess
import tifffile

def clear_files(folders):
    for root, dirs, files in os.walk(folders):
        for file in files:
            file_path = os.path.join(root, file)
            os.remove(file_path)


# We initially cropped 1 original stack (2048 × 2048 pixel2 resolution) into 16 patches (512 × 512 pixel2 resolution)
# in three ways, later reassembling these segmentation patches to reconstruct a complete image.
def crop_images(input_val):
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

    raw = glob(os.path.join(img_paths, "*"))
    for i, file in enumerate(raw):
        img = Image.open(file)

        for j, crop_box in enumerate(crop_boxes):
            img_cropped = img.crop([crop_box[0] * input_pixel, crop_box[1] * input_pixel, crop_box[2] * input_pixel,
                                    crop_box[3] * input_pixel]).convert("L")
            img_cropped.save(os.path.join(path_save, f"{i}({j+1})" + ".tif"))


def rename_images(path):
    files = glob(os.path.join(path, "*"))
    for i, file in enumerate(files):
        count = str(i).zfill(4)
        new_filename = os.path.join(path, f"{count}.tif")
        os.rename(file, new_filename)


def test(test_path):
    # Create test data
    print(f"\n[SEGMENT LOG] ========================================")
    print(f"[SEGMENT LOG] test_path: {test_path}")
    i = 0
    imgs = glob(test_path + "*")
    print(f"[SEGMENT LOG] Found {len(imgs)} patch files")
    print(f"[SEGMENT LOG] Files in glob order:")
    for idx, f in enumerate(imgs):
        print(f"[SEGMENT LOG]   [{idx}] {os.path.basename(f)}")

    imgdatas = np.ndarray((len(imgs), output_pixel, output_pixel, 1), dtype=np.uint8)
    for imgname in imgs:
        midname = imgname[imgname.rindex("/") + 1:]
        print(f"[SEGMENT LOG] Processing index {i}: {midname}")
        img = load_img('/Al_Applications/MoDL/test/' + midname, color_mode='grayscale')
        img = img_to_array(img)
        imgdatas[i] = img
        i += 1

    np.save(npy_path + 'imgs_test.npy', imgdatas)

    # Convert images to float32 and normalize it
    imgs_test = imgdatas.astype('float32')
    imgs_test /= 255
    mean = imgs_test.mean(axis=0)
    imgs_test -= mean

    # Load the trained model and predict
    model = load_model('/Al_Applications/MoDL/model/U-RNet+.hdf5')
    imgs_mask_test = model.predict(imgs_test, batch_size=1, verbose=1)
    np.save(npy_path + 'imgs_mask_test.npy', imgs_mask_test)
    imgs_mask_test[imgs_mask_test > 0.7] = 1
    imgs_mask_test[imgs_mask_test <= 0.7] = 0
    print(f"[SEGMENT LOG] Saving {imgs_mask_test.shape[0]} segmented patches to {test_save}bw/")
    for i in range(imgs_mask_test.shape[0]):
        img = imgs_mask_test[i]
        img = array_to_img(img)
        output_name = test_save + "bw/%d.tif" % i
        img.save(output_name)
        print(f"[SEGMENT LOG] Saved segmentation result: {output_name}")
    return model


def color_enhance(img):
    w, h, channel = img.shape
    img_color = np.zeros((w, h, 3), dtype=np.uint8)

    for row in range(w):
        for col in range(h):
            i_gray = img[row][col]
            i_gray1 = np.mean(i_gray)

            # Enhance the pixel color based on its grayscale intensity
            if np.any(i_gray < 64):
                img_color[row][col] = [255, i_gray1 * 4, 0]
            elif np.any(i_gray < 128):
                img_color[row][col] = [0, (128 - i_gray1) * 4 - 1, 255]
            elif np.any(i_gray < 192):
                img_color[row][col] = [0, (i_gray1 - 128) * 4, 255]
            else:
                img_color[row][col] = [0, (192 - i_gray1) * 4 - 1, 255]

    b = np.count_nonzero(img_color[:, :, 0])
    g = np.count_nonzero(img_color[:, :, 1])
    r = np.count_nonzero(img_color[:, :, 2])
    return img_color, b, g, r


def process_pseudo(path, pseudo):
    file_list = glob(os.path.join(path, '*'))
    for infile in file_list:
        i = Path(infile).stem
        test_img = cv2.imread(infile, 1)
        pseudo_img, b, g, r = color_enhance(test_img)
        bw_img = cv2.imread(test_save + f'bw/{int(i)}.tif')

        # Merge the color-enhanced image with the binary mask
        merge = cv2.bitwise_and(pseudo_img, bw_img)
        cv2.imwrite(pseudo + f'pseudo{int(i)}.tif', merge)


def stitch(image_dir, output_dir, positions, order, num_positions):
    print(f"\n[STITCH LOG] ========================================")
    print(f"[STITCH LOG] image_dir: {image_dir}")
    print(f"[STITCH LOG] output_dir: {output_dir}")
    print(f"[STITCH LOG] num_positions: {num_positions}")

    image_files = sorted(glob(os.path.join(image_dir, '*')), key=os.path.getctime)
    print(f"[STITCH LOG] Found {len(image_files)} files")
    print(f"[STITCH LOG] Files in order:")
    for idx, f in enumerate(image_files):
        print(f"[STITCH LOG]   [{idx}] {os.path.basename(f)}")

    images = [Image.open(image_file) for image_file in image_files]
    n = len(image_files) // num_positions
    print(f"[STITCH LOG] n = {n} (will create {n} stitched images)")
    print(f"[STITCH LOG] order: {order}")

    for i in range(n):
        new_image = Image.new('RGB', (2048, 2048), 'black')

        # Paste patches onto the new image according to the specified positions and order
        print(f"[STITCH LOG] Creating stitched image {i}:")
        for j, pos_index in enumerate(order):
            actual_index = pos_index + num_positions * i
            print(f"[STITCH LOG]   Pasting patch {actual_index} ({os.path.basename(image_files[actual_index])}) at position {positions[j]}")
            new_image.paste(images[actual_index], positions[j])
        output_file = os.path.join(output_dir, str(i) + '.tif')
        new_image.save(output_file)
        print(f"[STITCH LOG] Saved: {output_file}")


def merge_images(input_path, output_path, img_name, p_value, z_index, final_img_dim, processed_folder):
    num_raw = len(glob('/Al_Applications/MoDL/testraw/*'))
    for i in range(num_raw):
        stitch44 = cv2.imread('/Al_Applications/MoDL/results/results_44/' + input_path + '/' + str(i) + '.tif')
        stitch34 = cv2.imread('/Al_Applications/MoDL/results/results_34/' + input_path + '/' + str(i) + '.tif')
        stitch43 = cv2.imread('/Al_Applications/MoDL/results/results_43/' + input_path + '/' + str(i) + '.tif')

        stitch44 = cv2.bitwise_not(stitch44)
        stitch34 = cv2.bitwise_not(stitch34)
        stitch43 = cv2.bitwise_not(stitch43)

        merge1 = cv2.bitwise_and(stitch44, stitch34)
        merge2 = cv2.bitwise_and(merge1, stitch43)
        merge2 = cv2.bitwise_not(merge2)
        cv2.imwrite(output_path + '/' + str(i) + '.tif', merge2)

        if p_value == "bw":
            assert os.path.exists(processed_folder), "Target folder does not exist."
            output_name = f"{z_index}.tif"
            output_path_full = os.path.join(processed_folder, output_name)
            resized_img = cv2.resize(merge2, (final_img_dim, final_img_dim), interpolation=cv2.INTER_AREA)
            cv2.imwrite(output_path_full, resized_img)
            print(f"Image saved as {output_name} in {processed_folder}")
            

if __name__ == "__main__":
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            tf.config.experimental.set_visible_devices(gpus[0], 'GPU')
        except RuntimeError as e:
            print(e)
    else:
        tf.config.set_visible_devices([], 'GPU')


    # Segment
    img_paths = "/Al_Applications/MoDL/testraw/" # temporary folder for storing processed images
    tif_paths = "/Al_Applications/MoDL/images/" # where the raw image are stored
    input_pixel = 2048
    output_pixel = 512
    final_img_dim = 1590
    z_stack_len = 1

    images = glob(os.path.join(tif_paths, "*.tif"))
    assert len(images) > 0, "No images found in the specified directory."

    processed_folder = "/Al_Applications/MoDL/processed_images/"
    final_images_path = "/Al_Applications/MoDL/final_images/"

    for image_path in images:
        img_name = os.path.basename(image_path)
        print(f"Processing image: {img_name}")
        stack = tifffile.imread(image_path)

        # Handle different image formats
        if stack.ndim == 2:
            # Single 2D grayscale image
            stack = np.expand_dims(stack, axis=0)
            print(f"Single-layer grayscale image detected, reshaped to {stack.shape}")
        elif stack.ndim == 3:
            # Check if it's a multichannel image (H×W×C) or z-stack (Z×H×W)
            if stack.shape[2] in [1, 3, 4]:
                # Multichannel image (H×W×C format) - convert to grayscale
                print(f"Multichannel image detected: {stack.shape} (H×W×C)")
                if stack.shape[2] == 3:
                    # RGB to grayscale conversion (weighted average)
                    stack = np.dot(stack[..., :3], [0.299, 0.587, 0.114]).astype(stack.dtype)
                    print(f"Converted RGB to grayscale: {stack.shape}")
                elif stack.shape[2] == 4:
                    # RGBA - ignore alpha channel and convert RGB to grayscale
                    stack = np.dot(stack[..., :3], [0.299, 0.587, 0.114]).astype(stack.dtype)
                    print(f"Converted RGBA to grayscale: {stack.shape}")
                elif stack.shape[2] == 1:
                    # Single channel, just remove the channel dimension
                    stack = stack[:, :, 0]
                    print(f"Single channel image, reshaped to: {stack.shape}")

                # Now it's 2D, add z-dimension
                stack = np.expand_dims(stack, axis=0)
                print(f"Final shape for processing: {stack.shape}")
            else:
                # True z-stack (Z×H×W format)
                print(f"Z-stack detected with {stack.shape[0]} slices, shape: {stack.shape}")
        elif stack.ndim == 4:
            # 4D array: (Z×H×W×C) - z-stack with color channels
            print(f"4D z-stack detected: {stack.shape} (Z×H×W×C)")
            if stack.shape[3] in [3, 4]:
                # RGB or RGBA z-stack - convert each slice to grayscale
                print(f"Converting {stack.shape[0]} RGB slices to grayscale...")
                grayscale_slices = []
                for z_idx in range(stack.shape[0]):
                    slice_rgb = stack[z_idx]
                    slice_gray = np.dot(slice_rgb[..., :3], [0.299, 0.587, 0.114]).astype(stack.dtype)
                    grayscale_slices.append(slice_gray)
                stack = np.stack(grayscale_slices, axis=0)
                print(f"Converted to grayscale z-stack: {stack.shape}")
            elif stack.shape[3] == 1:
                # Single channel with explicit dimension - remove it
                stack = stack[:, :, :, 0]
                print(f"Single channel z-stack, reshaped to: {stack.shape}")
            else:
                raise ValueError(f"Unexpected number of channels in 4D array: {stack.shape[3]}")
        else:
            raise ValueError(f"Unexpected image dimensions: {stack.shape}")

        for z in range(stack.shape[0]):
            img = stack[z]
            tifffile.imwrite(os.path.join(img_paths, f"{z}.tif"), img)
            preprocess.modify_tif_dim(img_paths, stack[0].shape[0], input_pixel)

            test_folders = ["44", "43", "34"]
            for folder in test_folders:
                path_save = f"/Al_Applications/MoDL/test/test_{folder}/"
                clear_files(path_save)
                npy_path = f"/Al_Applications/MoDL/npydata/npydata_{folder}/"
                clear_files(npy_path)
                test_save = f"/Al_Applications/MoDL/results/results_{folder}/"
                clear_files(test_save)
                pseudo_save = f"/Al_Applications/MoDL/results/results_{folder}/pseudo/"
                clear_files(pseudo_save)

                crop_images(folder)
                rename_images(path_save)
                test(path_save)
                process_pseudo(path_save, pseudo_save)

            # Paste patches onto the new image according to the specified positions and order
            final_results = '/Al_Applications/MoDL/final_results/'

            source_results = {'bw': '/Al_Applications/MoDL/final_results/bw', 'pseudo': '/Al_Applications/MoDL/final_results/pseudo'}
            results_folder = '/Al_Applications/MoDL/results/'
            for category, folder in source_results.items():
                for filename in os.listdir(folder):
                    if filename.endswith('.tif'):
                        src_file_path = os.path.join(folder, filename)
                        results_filename = f"{filename.split('.')[0]}_{category}.tif"
                        dest_file_path = os.path.join(results_folder, results_filename)
                        shutil.copy(src_file_path, dest_file_path)
            print("Images have been saved to 'final_results' and 'results'")

            clear_files(final_results)
            p_values = ["bw", "pseudo"]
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

            for p in p_values:
                stitch(f"/Al_Applications/MoDL/results/results_44/{p}/", f"/Al_Applications/MoDL/results/results_44/{p}_stitch/", positions_44, order_44, 16)
                stitch(f"/Al_Applications/MoDL/results/results_43/{p}/", f"/Al_Applications/MoDL/results/results_43/{p}_stitch/", positions_43, order_43, 12)
                stitch(f"/Al_Applications/MoDL/results/results_34/{p}/", f"/Al_Applications/MoDL/results/results_34/{p}_stitch/", positions_34, order_34, 12)
                merge_images(f'{p}_stitch', f'/Al_Applications/MoDL/final_results/{p}/', img_name, p, z, final_img_dim, processed_folder)

            clear_files(img_paths)
            print(f"Z-slice {z} done")

        # After all z-slices are processed, combine them into a z-stack
        print(f"Combining {stack.shape[0]} slices into z-stack...")
        postprocess.combine_tif_to_zstack(processed_folder, final_images_path + img_name)
        print(f"Z-stack TIFF created successfully at {final_images_path + img_name}")
        clear_files(processed_folder)
        print(f"Image {img_name} done.")
