import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from typing import Tuple


def find_dataset_dir(base_dir: str) -> str:
    """Find the DentalPanoramicXrays dataset directory under common paths.

    Checks common nested locations and returns the first match.
    """
    candidates = [
        os.path.join(base_dir, 'Panoramic Dental X-rays With Segmented Mandibles', 'DentalPanoramicXrays'),
        os.path.join(base_dir, 'Panoramic Dental X-rays With Segmented Mandibles', 'Panoramic Dental X-rays With Segmented Mandibles', 'DentalPanoramicXrays'),
        os.path.join(base_dir, 'DentalPanoramicXrays'),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c

    # fallback: search for folder name anywhere under base_dir
    for root, dirs, files in os.walk(base_dir):
        for d in dirs:
            if d == 'DentalPanoramicXrays':
                return os.path.join(root, d)

    raise FileNotFoundError('Could not find DentalPanoramicXrays dataset directory under ' + base_dir)


def load_data(images_dir: str, seg1_dir: str, seg2_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    images = []
    masks = []

    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f'Images directory not found: {images_dir}')

    image_files = sorted(f for f in os.listdir(images_dir) if f.lower().endswith('.png'))

    for img_file in image_files:
        img_path = os.path.join(images_dir, img_file)
        seg1_path = os.path.join(seg1_dir, img_file)
        seg2_path = os.path.join(seg2_dir, img_file)

        if not (os.path.exists(seg1_path) and os.path.exists(seg2_path)):
            continue

        image = cv2.imread(img_path)
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask1 = cv2.imread(seg1_path, cv2.IMREAD_GRAYSCALE)
        mask2 = cv2.imread(seg2_path, cv2.IMREAD_GRAYSCALE)
        if mask1 is None or mask2 is None:
            continue

        combined = np.zeros_like(mask1, dtype=np.uint8)
        combined[mask1 > 0] = 1
        combined[mask2 > 0] = 2

        images.append(image)
        masks.append(combined)

    return images, masks


def preprocess_image(image: np.ndarray, mask: np.ndarray, target_size=(256, 256)) -> Tuple[np.ndarray, np.ndarray]:
    image_resized = cv2.resize(image, target_size)
    mask_resized = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
    image_norm = image_resized.astype(np.float32) / 255.0
    return image_norm, mask_resized


def preprocess_dataset(images: np.ndarray, masks: np.ndarray, target_size=(256, 256)) -> Tuple[np.ndarray, np.ndarray]:
    pre_images = []
    pre_masks = []
    for img, m in zip(images, masks):
        im, mm = preprocess_image(img, m, target_size)
        pre_images.append(im)
        pre_masks.append(mm)
    return np.array(pre_images), np.array(pre_masks)


def save_numpy(dst_dir: str, X_train, X_val, y_train, y_val):
    os.makedirs(dst_dir, exist_ok=True)
    np.save(os.path.join(dst_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(dst_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(dst_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(dst_dir, 'y_val.npy'), y_val)


def visualize_sample(image: np.ndarray, mask: np.ndarray, preview_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(image)
    axes[0].set_title('Image')
    axes[0].axis('off')
    axes[1].imshow(mask, cmap='gray', vmin=0, vmax=2)
    axes[1].set_title('Mask')
    axes[1].axis('off')
    plt.tight_layout()
    plt.savefig(preview_path)


if __name__ == '__main__':
    base_dir = os.path.dirname(__file__)
    try:
        DATA_DIR = find_dataset_dir(base_dir)
    except FileNotFoundError as e:
        print(e)
        raise SystemExit(1)

    IMAGES_DIR = os.path.join(DATA_DIR, 'Images')
    SEG1_DIR = os.path.join(DATA_DIR, 'Segmentation1')
    SEG2_DIR = os.path.join(DATA_DIR, 'Segmentation2')

    print('Loading data from:', DATA_DIR)
    images, masks = load_data(IMAGES_DIR, SEG1_DIR, SEG2_DIR)
    print(f'Loaded {len(images)} image-mask pairs')

    if len(images) == 0:
        print('No image-mask pairs found. Check dataset paths.')
        raise SystemExit(1)

    print('Preprocessing dataset...')
    X, y = preprocess_dataset(images, masks, target_size=(256, 256))
    print('Preprocessed images shape:', X.shape)
    print('Preprocessed masks shape:', y.shape)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f'Training samples: {len(X_train)}, Validation samples: {len(X_val)}')

    out_dir = os.path.join(base_dir, 'preprocessed')
    save_numpy(out_dir, X_train, X_val, y_train, y_val)
    print('Saved preprocessed arrays to', out_dir)

    preview_path = os.path.join(out_dir, 'sample_preview.png')
    if len(X) > 0:
        visualize_sample((images[0] if len(images)>0 else X[0]), (masks[0] if len(masks)>0 else y[0]), preview_path)
    print('Preview saved to', preview_path)