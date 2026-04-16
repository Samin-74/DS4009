# DS4009: Adversarial Robustness in Chest X-ray Classification

This repository contains the project notebook and generated figures for SDSC4009 (Data Intelligence in Action), Group 8.

## Project Summary

The project evaluates how robust a chest X-ray classifier is under adversarial perturbations.

- Task: Binary classification (`Healthy` vs `Sick`) on NIH ChestX-ray images
- Data subset: `images_010`, `images_011`, `images_012` (27,121 images)
- Model: `DenseNet-121` fine-tuned from ImageNet weights
- Attacks: FGSM, PGD-20, CW

Key reported outcomes:

- Clean test accuracy: `70.43%`
- FGSM attacked accuracy: `52.3%`
- PGD-20 attacked accuracy: `0.0%`
- CW attacked accuracy: `34.7%`

## Repository Contents

- `Notebook.ipynb` - Full end-to-end workflow
- `train_01_learning_curves.png`
- `eval_01_classification_metrics.png`
- `eda_01_label_frequency.png` to `eda_10_split_overview.png`
- `attack_01_accuracy_vs_epsilon.png` to `attack_06_confidence_violin.png`

## Notebook Pipeline

1. Setup and imports
2. Dataset filtering and EDA
3. Preprocessing and train/val/test split (70/15/15)
4. DenseNet-121 training and validation
5. Adversarial attack sweeps (FGSM, PGD-20, CW)
6. Evaluation and visualization

## Run Instructions (Kaggle)

This notebook was developed for Kaggle runtime.

1. Open `Notebook.ipynb` in Kaggle.
2. Attach the NIH Chest X-ray dataset.
3. Ensure `DATA_ROOT` points to:
   - `/kaggle/input/datasets/organizations/nih-chest-xrays/data`
4. Run all cells in order.

The notebook installs `torchattacks` in-cell:

```bash
pip install torchattacks
```

## Run Instructions (Local)

If running locally:

1. Install dependencies (PyTorch, torchvision, pandas, numpy, matplotlib, seaborn, scikit-learn, torchattacks, Pillow).
2. Update paths in `Notebook.ipynb` (`DATA_ROOT`, `IMG_DIRS`, `CSV_PATH`).
3. Run cells sequentially.

## Notes

- Labels are derived from NLP-extracted report labels from NIH metadata.
- Results are intended to evaluate robustness under perturbations, not to provide clinical deployment guidance.

## Contributors

- CHOWDHURY Samin
- AKYNBEKOV Edil
- WILHAM Gabriela Amanda
- TSUI Sze Ching
