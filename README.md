# Dental Tooth Detector

Lightweight project to detect and count teeth from panoramic dental X‑rays and provide a starting point for per‑tooth classification.

## Overview
- Purpose: segment teeth and mandible on panoramic X‑rays, count detected teeth, and enable later per‑tooth classification.
- Approach: semantic segmentation (U‑Net starter) → connected components / contour postprocessing → per‑tooth cropping for classification.

## Dataset
Place the dataset inside the repository at:

- `Panoramic Dental X-rays With Segmented Mandibles/DentalPanoramicXrays/Images`
- `Panoramic Dental X-rays With Segmented Mandibles/DentalPanoramicXrays/Segmentation1`
- `Panoramic Dental X-rays With Segmented Mandibles/DentalPanoramicXrays/Segmentation2`

The provided preprocessing script expects matching PNG filenames across these folders.

## Files
- `preprocessdata.py` — load images and segmentation masks, combine classes, resize/normalize, and save preprocessed `.npy` arrays in `preprocessed/`.
- `train.py` — starter PyTorch training script (Simple U‑Net). Reads preprocessed arrays and saves `model.pth`.
- `app.py` — Streamlit inference UI (uses a simple CV fallback if `model.pth` is not present).
- `requirements.txt` — Python dependencies for development and running the app.

## Methodology (high level)
1. Data collection and labeling: panoramic X‑rays + segmentation masks (teeth vs mandible).
2. Preprocessing: resize, normalize images, combine masks into multi‑class labels.
3. Train segmentation model (U‑Net or Mask R‑CNN) using preprocessed arrays.
4. Postprocess segmentation to extract connected components or contours -> count teeth and extract per‑tooth crops.
5. (Optional) Train a per‑tooth classifier on crops to label tooth type.
6. Serve with a lightweight UI (Streamlit) for uploading X‑rays and showing annotated results.

## Setup
1. Create a virtual environment (recommended):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

2. If you want to train locally, install PyTorch appropriate for your machine. Example (CPU-only):

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Run

1. Preprocess dataset (creates `preprocessed/` with `.npy` arrays):

```powershell
python preprocessdata.py
```

2. Train model (after installing PyTorch):

```powershell
python train.py --epochs 20 --batch-size 8 --lr 1e-3
```

3. Run the Streamlit app (inference):

```powershell
streamlit run app.py
```

The app uses a simple computer-vision fallback if `model.pth` is not found. Place a trained `model.pth` in the project root to enable model inference (train.py saves this file when training).

## Evaluation
- Use IoU / Dice for segmentation evaluation.
- Track validation loss during training and save best checkpoints.

## Notes & Tips
- If VS Code shows missing imports (Pylance warnings), ensure the editor selects the same Python interpreter where dependencies were installed (see the `Python: Select Interpreter` command).
- Do not commit secret API keys or credentials into this repo.
- For production, consider more robust models (Mask R‑CNN for instance segmentation), test-time augmentations, and model quantization/ONNX export for faster inference.

## Next steps
- Improve the U‑Net architecture, add data augmentation and Dice/IoU metrics.
- Implement per‑tooth classification pipeline and integrate results into the UI.
- Add unit tests and CI to validate preprocessing and training scripts.

If you want, I can implement evaluation metrics in `train.py` or wire model inference into `app.py` next.
