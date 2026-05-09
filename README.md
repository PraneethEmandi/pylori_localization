# H. pylori Image Preprocessing Pipeline

This repository contains a unified preprocessing pipeline for preparing an H. pylori detection dataset from positive and negative histopathology image folders.

The pipeline is designed for tiny H. pylori detection in H&E-stained gastric biopsy images. It performs white balancing, optional super-resolution, patch slicing, positive patch extraction, negative patch filtering, and final dataset balancing.

---

## 1. Expected Input Structure

Your raw dataset should follow this structure:

```text
dataset/
├── positive/
│   ├── images/
│   │   ├── image_001.png
│   │   ├── image_002.png
│   │   └── ...
│   └── labels/
│       ├── image_001.txt
│       ├── image_002.txt
│       └── ...
└── negative/
    └── images/
        ├── neg_001.png
        ├── neg_002.png
        └── ...
```

### Positive labels

Positive labels must be in YOLO bounding-box format:

```text
class cx cy w h
```

Example:

```text
0 0.512300 0.431200 0.025000 0.018000
0 0.623100 0.552000 0.020000 0.015000
```

Where:

- `class` is the object class ID.
- `cx`, `cy` are normalized center coordinates.
- `w`, `h` are normalized bounding-box width and height.

Negative images do not need label files.

---

## 2. Pipeline Overview

The preprocessing flow is:

```text
Positive images:
white balance
→ super resolution
→ train/val/test split
→ 224 × 224 slicing
→ keep only patches containing H. pylori
→ convert bbox labels to center-point labels

Negative images:
white balance
→ super resolution
→ train/val/test split
→ 224 × 224 slicing
→ apply threshold filtering using white/texture checks
→ sample negatives to maintain pos:neg = 1:2
```

---

## 3. Output Structure

The final processed dataset is saved as:

```text
preprocessed_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── meta/
    └── summary.json
```

All final images are saved as `.png`.

---

## 4. Final Label Format

The final labels are converted from YOLO bounding boxes to center-point annotations.

Each positive label file contains one or more lines in this format:

```text
x y
```

Example:

```text
112 89
137 94
```

Where:

- `x` is the absolute pixel x-coordinate inside the `224 × 224` patch.
- `y` is the absolute pixel y-coordinate inside the `224 × 224` patch.

Negative patches have empty `.txt` label files.

---

## 5. Installation

Install the required packages:

```bash
pip install opencv-python numpy tqdm pillow torch torchvision super-image
```

If you want to run only a quick test without super-resolution, you can use `--skip-sr`, in which case `super-image` is not required for that run.

---

## 6. Basic Usage

Run the full pipeline:

```bash
python preprocess_hpy_dataset.py \
  --dataset-root /path/to/dataset \
  --output-root /path/to/preprocessed_dataset \
  --clean
```

Example:

```bash
python preprocess_hpy_dataset.py \
  --dataset-root ./dataset \
  --output-root ./preprocessed_dataset \
  --clean
```

---

## 7. Fast Debug Run Without Super-Resolution

Use this when you want to verify the folder structure, labels, slicing, and output generation quickly:

```bash
python preprocess_hpy_dataset.py \
  --dataset-root ./dataset \
  --output-root ./preprocessed_dataset_debug \
  --clean \
  --skip-sr
```

---

## 8. Important Parameters

### Patch size

Default patch size is `224 × 224`.

```bash
--slice-size 224
```

### Positive slicing overlap

Default positive overlap is `20%`.

```bash
--positive-overlap 0.20
```

This is used while slicing annotated positive images. Higher overlap increases the chance of retaining tiny bacteria near patch borders.

### Negative slicing overlap

Default negative overlap is `10%`.

```bash
--negative-overlap 0.10
```

This follows the logic from the negative slicing script.

### Minimum bbox area threshold

Default value is `0.30`.

```bash
--min-area-threshold 0.30
```

A bounding box is kept inside a sliced patch only if at least 30% of the original box area lies inside that patch.

### Negative ratio

Default ratio is:

```text
positive : negative = 1 : 2
```

Command parameter:

```bash
--neg-ratio 2
```

If there are not enough valuable negative patches after filtering, the script will keep all available filtered negatives and print a warning.

---

## 9. Negative Patch Filtering Logic

Negative patches are filtered using two checks:

### 1. White background percentage

Default values:

```bash
--white-threshold 235
--max-white-pct 95.0
```

If more than 95% of the patch is almost white, the patch is discarded as too empty/background-heavy.

### 2. Texture variance

Default value:

```bash
--min-texture-var 20.0
```

The script calculates Laplacian variance. If the patch has very low texture, it is discarded.

This avoids filling the final dataset with blank or almost blank negative patches.

---

## 10. Train/Val/Test Split

Default split:

```text
train = 70%
val   = 15%
test  = 15%
```

Command parameters:

```bash
--train-ratio 0.70
--val-ratio 0.15
```

The test ratio is automatically calculated as:

```text
test = 1 - train_ratio - val_ratio
```

The split is reproducible using:

```bash
--seed 42
```

---

## 11. Intermediate Files

By default, the script creates a temporary working folder:

```text
preprocessed_dataset/_work/
```

This folder stores intermediate white-balanced images, super-resolved images, negative pools, and discarded negatives.

After successful completion, `_work/` is automatically removed.

To keep intermediate files for inspection, use:

```bash
--keep-workdir
```

Example:

```bash
python preprocess_hpy_dataset.py \
  --dataset-root ./dataset \
  --output-root ./preprocessed_dataset \
  --clean \
  --keep-workdir
```

---

## 12. Summary File

After the pipeline completes, a summary file is generated at:

```text
preprocessed_dataset/meta/summary.json
```

It contains:

- input image counts
- processed positive image counts
- processed negative image counts
- number of positive patches kept
- number of empty positive slices discarded
- number of valuable negative patches
- number of discarded negative patches
- final sampled negative counts
- achieved positive-to-negative ratio
- full configuration used for the run

---

## 13. Recommended First Run

Before running the full super-resolution pipeline, first do a debug run:

```bash
python preprocess_hpy_dataset.py \
  --dataset-root ./dataset \
  --output-root ./preprocessed_dataset_debug \
  --clean \
  --skip-sr \
  --keep-workdir
```

Then check:

```text
preprocessed_dataset_debug/images/train/
preprocessed_dataset_debug/labels/train/
preprocessed_dataset_debug/meta/summary.json
```

After verifying that patches and labels look correct, run the full pipeline with super-resolution:

```bash
python preprocess_hpy_dataset.py \
  --dataset-root ./dataset \
  --output-root ./preprocessed_dataset \
  --clean
```

---

## 14. Notes

- YOLO normalized labels remain valid after super-resolution because the coordinates are normalized.
- Final positive labels are center-point annotations, not bounding boxes.
- Final negative labels are empty `.txt` files.
- All final images are saved as `.png`.
- The final dataset is directly usable for center-based detection models such as CenterNet/OCDet-style pipelines.

---

## 15. Common Issues

### Missing labels for positive images

If a positive image does not have a matching `.txt` label file, it will be skipped.

Example:

```text
positive/images/img_001.png
positive/labels/img_001.txt
```

The image stem must match the label stem.

### CUDA out of memory during super-resolution

If super-resolution fails due to GPU memory, try:

```bash
--skip-sr
```

or run on smaller images / patch the SR stage separately.

### Not enough negative patches

If the threshold filter removes too many negative patches, the final ratio may be less than `1:2`.

You can relax the filters using:

```bash
--max-white-pct 98.0
--min-texture-var 10.0
```

---

## 16. Main Command Reference

```bash
python preprocess_hpy_dataset.py \
  --dataset-root ./dataset \
  --output-root ./preprocessed_dataset \
  --slice-size 224 \
  --positive-overlap 0.20 \
  --negative-overlap 0.10 \
  --min-area-threshold 0.30 \
  --train-ratio 0.70 \
  --val-ratio 0.15 \
  --neg-ratio 2 \
  --seed 42 \
  --sr-scale 2 \
  --white-threshold 235 \
  --max-white-pct 95.0 \
  --min-texture-var 20.0 \
  --clean
```
