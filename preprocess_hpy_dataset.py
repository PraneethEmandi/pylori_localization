#!/usr/bin/env python3
"""
Unified preprocessing pipeline for H. pylori detection dataset.

Expected input structure:

    dataset/
      positive/
        images/
        labels/      # YOLO bbox labels: class cx cy w h, normalized
      negative/
        images/

Final output structure:

    preprocessed_dataset/
      images/
        train/*.png
        val/*.png
        test/*.png
      labels/
        train/*.txt  # Center labels: x y, absolute pixel centers in 224x224 patch
        val/*.txt
        test/*.txt
      meta/summary.json

Pipeline:
  Positive images:
    white balance -> super resolution -> train/val/test split -> 224 slicing
    -> keep only positive patches -> convert YOLO bbox labels to center-point labels

  Negative images:
    white balance -> super resolution -> train/val/test split -> 224 slicing
    -> apply white/texture threshold filter from negative slicer -> sample negatives
    -> final pos:neg ratio = 1:2 per split, where possible

Notes:
  - All output images are saved as .png.
  - Positive labels are written in center-point format: one "x y" pair per object.
  - Negative label files are empty .txt files.
  - YOLO normalized labels remain valid after x2 super-resolution because coordinates are normalized.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

try:
    import torch
    from PIL import Image
    from super_image import EdsrModel, ImageLoader
except Exception:  # pragma: no cover - optional until SR is actually invoked
    torch = None
    Image = None
    EdsrModel = None
    ImageLoader = None


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


@dataclass
class PipelineConfig:
    dataset_root: str
    output_root: str
    slice_size: int = 224
    positive_overlap: float = 0.20
    negative_overlap: float = 0.10
    min_area_threshold: float = 0.30
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    neg_ratio: int = 2
    seed: int = 42
    sr_scale: int = 2
    white_threshold: int = 235
    max_white_pct: float = 95.0
    min_texture_var: float = 20.0
    clean: bool = False
    keep_workdir: bool = False
    skip_sr: bool = False


def list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def ensure_final_dirs(output_root: Path) -> None:
    for split in SPLITS:
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    (output_root / "meta").mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# 1. White balance
# -----------------------------------------------------------------------------

def white_balance_image_rgb(img_rgb: np.ndarray) -> np.ndarray:
    """
    Balance stain/background by estimating the bright background from the
    95th percentile grayscale pixels and scaling that background to white.
    """
    img_float = img_rgb.astype(np.float32)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    threshold_val = np.percentile(gray, 95)
    mask = gray >= threshold_val

    if np.sum(mask) == 0:
        return img_rgb

    bg_color = np.mean(img_float[mask], axis=0)
    correction_factor = bg_color / 255.0
    correction_factor[correction_factor == 0] = 1.0

    img_balanced = img_float / correction_factor
    return np.clip(img_balanced, 0, 255).astype(np.uint8)


def white_balance_folder(input_dir: Path, output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = list_images(input_dir)

    count = 0
    for img_path in tqdm(image_paths, desc=f"White balance: {input_dir.name}"):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"[WARN] Could not read image: {img_path}")
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        balanced_rgb = white_balance_image_rgb(img_rgb)
        balanced_bgr = cv2.cvtColor(balanced_rgb, cv2.COLOR_RGB2BGR)

        out_path = output_dir / f"{img_path.stem}.png"
        cv2.imwrite(str(out_path), balanced_bgr)
        count += 1

    return count


# -----------------------------------------------------------------------------
# 2. Super resolution
# -----------------------------------------------------------------------------

def load_edsr_model(scale: int):
    if torch is None or EdsrModel is None:
        raise ImportError(
            "Super-resolution dependencies are missing. Install them with:\n"
            "  pip install super-image torch torchvision pillow\n"
            "or run with --skip-sr for testing."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EdsrModel.from_pretrained("eugenesiow/edsr-base", scale=scale).to(device).eval()
    return model, device


def sr_single_image(in_path: Path, out_path: Path, edsr_model, device: str) -> None:
    base_img = Image.open(in_path).convert("RGB")

    with torch.no_grad():
        inputs = ImageLoader.load_image(base_img).to(device)
        sr_tensor = edsr_model(inputs).detach().cpu()

    sr = sr_tensor.squeeze(0).clamp(0, 1)
    sr_np = (sr.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    sr_bgr = cv2.cvtColor(sr_np, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), sr_bgr)


def sr_folder(input_dir: Path, output_dir: Path, scale: int, skip_sr: bool) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = list_images(input_dir)

    if skip_sr:
        for img_path in tqdm(image_paths, desc=f"Copy without SR: {input_dir.name}"):
            out_path = output_dir / f"{img_path.stem}.png"
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[WARN] Could not read image: {img_path}")
                continue
            cv2.imwrite(str(out_path), img)
        return len(image_paths)

    edsr_model, device = load_edsr_model(scale)
    count = 0
    for img_path in tqdm(image_paths, desc=f"Super resolution x{scale}: {input_dir.name}"):
        out_path = output_dir / f"{img_path.stem}.png"
        try:
            sr_single_image(img_path, out_path, edsr_model, device)
            count += 1
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"[WARN] CUDA OOM on {img_path.name}; skipping this image.")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                print(f"[WARN] SR failed on {img_path.name}: {exc}")
        except Exception as exc:
            print(f"[WARN] SR failed on {img_path.name}: {exc}")

    return count


# -----------------------------------------------------------------------------
# 3. Splitting helpers
# -----------------------------------------------------------------------------

def split_items(items: Sequence, train_ratio: float, val_ratio: float, seed: int):
    items = list(items)
    rng = random.Random(seed)
    rng.shuffle(items)

    total = len(items)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    return {
        "train": items[:train_end],
        "val": items[train_end:val_end],
        "test": items[val_end:],
    }


def split_positive_pairs(img_dir: Path, lbl_dir: Path, train_ratio: float, val_ratio: float, seed: int):
    pairs = []
    for img_path in list_images(img_dir):
        label_path = lbl_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            pairs.append((img_path, label_path))
        else:
            print(f"[WARN] Missing positive label for {img_path.name}; skipping.")
    return split_items(pairs, train_ratio, val_ratio, seed)


def split_negative_images(img_dir: Path, train_ratio: float, val_ratio: float, seed: int):
    return split_items(list_images(img_dir), train_ratio, val_ratio, seed)


# -----------------------------------------------------------------------------
# 4. Positive slicing + bbox-to-center conversion
# -----------------------------------------------------------------------------

def from_yolo(line: str, img_w: int, img_h: int) -> Tuple[int, float, float, float, float]:
    parts = list(map(float, line.strip().split()))
    cls = int(parts[0])
    x_c, y_c, w, h = parts[1], parts[2], parts[3], parts[4]

    w_px = w * img_w
    h_px = h * img_h
    x_c_px = x_c * img_w
    y_c_px = y_c * img_h

    x_min = x_c_px - (w_px / 2.0)
    y_min = y_c_px - (h_px / 2.0)
    x_max = x_c_px + (w_px / 2.0)
    y_max = y_c_px + (h_px / 2.0)
    return cls, x_min, y_min, x_max, y_max


def get_slice_coordinates(img_h: int, img_w: int, slice_size: int, overlap_ratio: float):
    stride = max(1, int(slice_size * (1.0 - overlap_ratio)))

    y_steps: List[int] = []
    x_steps: List[int] = []

    y = 0
    while y < img_h:
        if y + slice_size > img_h:
            y = max(0, img_h - slice_size)
            if not y_steps or y_steps[-1] != y:
                y_steps.append(y)
            break
        y_steps.append(y)
        y += stride

    x = 0
    while x < img_w:
        if x + slice_size > img_w:
            x = max(0, img_w - slice_size)
            if not x_steps or x_steps[-1] != x:
                x_steps.append(x)
            break
        x_steps.append(x)
        x += stride

    return y_steps, x_steps


def read_yolo_boxes(label_path: Path, img_w: int, img_h: int) -> List[Tuple[int, float, float, float, float]]:
    boxes = []
    if not label_path.exists() or label_path.stat().st_size == 0:
        return boxes

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            boxes.append(from_yolo(line, img_w, img_h))

    return boxes


def slice_positive_pair(
    img_path: Path,
    label_path: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    slice_size: int,
    overlap_ratio: float,
    min_area_threshold: float,
    prefix: str,
) -> Tuple[int, int]:
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[WARN] Could not read positive image: {img_path}")
        return 0, 0

    h_img, w_img = img.shape[:2]
    original_h, original_w = h_img, w_img

    pad_bottom = max(0, slice_size - h_img)
    pad_right = max(0, slice_size - w_img)
    if pad_bottom > 0 or pad_right > 0:
        img = cv2.copyMakeBorder(img, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
        h_img, w_img = img.shape[:2]

    boxes = read_yolo_boxes(label_path, original_w, original_h)
    y_points, x_points = get_slice_coordinates(h_img, w_img, slice_size, overlap_ratio)

    positive_count = 0
    empty_discarded = 0
    slice_idx = 0

    for y in y_points:
        for x in x_points:
            patch = img[y : y + slice_size, x : x + slice_size]
            if patch.shape[0] != slice_size or patch.shape[1] != slice_size:
                continue

            centers: List[Tuple[int, int]] = []
            for _cls, bx1, by1, bx2, by2 in boxes:
                ix1, iy1 = max(x, bx1), max(y, by1)
                ix2, iy2 = min(x + slice_size, bx2), min(y + slice_size, by2)

                if ix2 <= ix1 or iy2 <= iy1:
                    continue

                inter_area = (ix2 - ix1) * (iy2 - iy1)
                box_area = max(1e-6, (bx2 - bx1) * (by2 - by1))

                if (inter_area / box_area) >= min_area_threshold:
                    # Center of the clipped/local bbox in 224x224 patch coordinates.
                    local_cx = int(round(((ix1 + ix2) / 2.0) - x))
                    local_cy = int(round(((iy1 + iy2) / 2.0) - y))
                    local_cx = max(0, min(local_cx, slice_size - 1))
                    local_cy = max(0, min(local_cy, slice_size - 1))
                    centers.append((local_cx, local_cy))

            if centers:
                out_name = f"{prefix}_{img_path.stem}_s{slice_idx}.png"
                cv2.imwrite(str(out_img_dir / out_name), patch)
                with open(out_lbl_dir / out_name.replace(".png", ".txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join([f"{cx} {cy}" for cx, cy in centers]))
                positive_count += 1
            else:
                empty_discarded += 1

            slice_idx += 1

    return positive_count, empty_discarded


def process_positive_splits(
    pos_splits: Dict[str, List[Tuple[Path, Path]]],
    output_root: Path,
    cfg: PipelineConfig,
) -> Dict[str, Dict[str, int]]:
    stats: Dict[str, Dict[str, int]] = {}

    for split, pairs in pos_splits.items():
        out_img_dir = output_root / "images" / split
        out_lbl_dir = output_root / "labels" / split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        split_pos = 0
        split_empty = 0
        for img_path, lbl_path in tqdm(pairs, desc=f"Slice positives: {split}"):
            kept, discarded = slice_positive_pair(
                img_path=img_path,
                label_path=lbl_path,
                out_img_dir=out_img_dir,
                out_lbl_dir=out_lbl_dir,
                slice_size=cfg.slice_size,
                overlap_ratio=cfg.positive_overlap,
                min_area_threshold=cfg.min_area_threshold,
                prefix="pos",
            )
            split_pos += kept
            split_empty += discarded

        stats[split] = {
            "positive_patches_kept": split_pos,
            "empty_positive_slices_discarded": split_empty,
        }
        print(f"[POS] {split}: kept={split_pos}, discarded_empty={split_empty}")

    return stats


# -----------------------------------------------------------------------------
# 5. Negative slicing + threshold filtering
# -----------------------------------------------------------------------------

def is_valuable_negative(
    patch: np.ndarray,
    slice_size: int,
    white_threshold: int,
    max_white_pct: float,
    min_texture_var: float,
) -> Tuple[bool, str]:
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

    white_pixels = np.sum(gray > white_threshold)
    white_pct = (white_pixels / float(slice_size * slice_size)) * 100.0

    variance = cv2.Laplacian(gray, cv2.CV_64F).var()

    if white_pct > max_white_pct:
        return False, "too_white"
    if variance < min_texture_var:
        return False, "low_texture"
    return True, "valuable"


def slice_negative_image(
    img_path: Path,
    pool_img_dir: Path,
    pool_lbl_dir: Path,
    discard_img_dir: Path,
    discard_lbl_dir: Path,
    split: str,
    cfg: PipelineConfig,
) -> Tuple[int, int]:
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[WARN] Could not read negative image: {img_path}")
        return 0, 0

    h, w = img.shape[:2]
    slice_size = cfg.slice_size

    if h < slice_size or w < slice_size:
        img = cv2.copyMakeBorder(
            img,
            0,
            max(0, slice_size - h),
            0,
            max(0, slice_size - w),
            cv2.BORDER_CONSTANT,
            value=[255, 255, 255],
        )
        h, w = img.shape[:2]

    stride = max(1, int(slice_size * (1.0 - cfg.negative_overlap)))
    valuable_count = 0
    discard_count = 0
    slice_idx = 0

    for y in range(0, h - slice_size + 1, stride):
        for x in range(0, w - slice_size + 1, stride):
            patch = img[y : y + slice_size, x : x + slice_size]
            if patch.shape[0] != slice_size or patch.shape[1] != slice_size:
                continue

            valuable, reason = is_valuable_negative(
                patch=patch,
                slice_size=slice_size,
                white_threshold=cfg.white_threshold,
                max_white_pct=cfg.max_white_pct,
                min_texture_var=cfg.min_texture_var,
            )

            name = f"neg_{img_path.stem}_s{slice_idx}_{reason}.png"
            if valuable:
                cv2.imwrite(str(pool_img_dir / split / name), patch)
                (pool_lbl_dir / split / name.replace(".png", ".txt")).write_text("")
                valuable_count += 1
            else:
                cv2.imwrite(str(discard_img_dir / split / name), patch)
                (discard_lbl_dir / split / name.replace(".png", ".txt")).write_text("")
                discard_count += 1

            slice_idx += 1

    return valuable_count, discard_count


def process_negative_splits(
    neg_splits: Dict[str, List[Path]],
    work_root: Path,
    cfg: PipelineConfig,
) -> Dict[str, Dict[str, int]]:
    pool_img_dir = work_root / "negative_pool" / "images"
    pool_lbl_dir = work_root / "negative_pool" / "labels"
    discard_img_dir = work_root / "negative_discarded" / "images"
    discard_lbl_dir = work_root / "negative_discarded" / "labels"

    for split in SPLITS:
        (pool_img_dir / split).mkdir(parents=True, exist_ok=True)
        (pool_lbl_dir / split).mkdir(parents=True, exist_ok=True)
        (discard_img_dir / split).mkdir(parents=True, exist_ok=True)
        (discard_lbl_dir / split).mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Dict[str, int]] = {}
    for split, images in neg_splits.items():
        valuable_total = 0
        discarded_total = 0
        for img_path in tqdm(images, desc=f"Slice negatives: {split}"):
            valuable, discarded = slice_negative_image(
                img_path=img_path,
                pool_img_dir=pool_img_dir,
                pool_lbl_dir=pool_lbl_dir,
                discard_img_dir=discard_img_dir,
                discard_lbl_dir=discard_lbl_dir,
                split=split,
                cfg=cfg,
            )
            valuable_total += valuable
            discarded_total += discarded

        stats[split] = {
            "valuable_negative_pool": valuable_total,
            "discarded_negative_slices": discarded_total,
        }
        print(f"[NEG POOL] {split}: valuable={valuable_total}, discarded={discarded_total}")

    return stats


def sample_negatives_to_final(
    work_root: Path,
    output_root: Path,
    positive_stats: Dict[str, Dict[str, int]],
    neg_ratio: int,
    seed: int,
) -> Dict[str, Dict[str, int]]:
    rng = random.Random(seed)
    pool_img_root = work_root / "negative_pool" / "images"
    pool_lbl_root = work_root / "negative_pool" / "labels"

    sampled_stats: Dict[str, Dict[str, int]] = {}

    for split in SPLITS:
        pos_count = positive_stats.get(split, {}).get("positive_patches_kept", 0)
        target_neg = pos_count * neg_ratio

        neg_imgs = list_images(pool_img_root / split)
        rng.shuffle(neg_imgs)

        selected = neg_imgs[: min(target_neg, len(neg_imgs))]
        out_img_dir = output_root / "images" / split
        out_lbl_dir = output_root / "labels" / split

        copied = 0
        for img_path in tqdm(selected, desc=f"Sample final negatives: {split}"):
            lbl_path = pool_lbl_root / split / f"{img_path.stem}.txt"
            shutil.copy2(img_path, out_img_dir / img_path.name)
            if lbl_path.exists():
                shutil.copy2(lbl_path, out_lbl_dir / lbl_path.name)
            else:
                (out_lbl_dir / f"{img_path.stem}.txt").write_text("")
            copied += 1

        sampled_stats[split] = {
            "positive_count": pos_count,
            "target_negative_count": target_neg,
            "available_negative_count": len(neg_imgs),
            "sampled_negative_count": copied,
            "achieved_pos_to_neg_ratio": f"1:{copied / pos_count:.2f}" if pos_count else "NA",
        }

        if copied < target_neg:
            print(
                f"[WARN] {split}: only {copied}/{target_neg} negatives available after filtering. "
                f"Ratio is lower than 1:{neg_ratio}."
            )
        else:
            print(f"[FINAL] {split}: positives={pos_count}, negatives={copied}")

    return sampled_stats


# -----------------------------------------------------------------------------
# 6. Final validation and summary
# -----------------------------------------------------------------------------

def count_files(root: Path, split: str) -> Tuple[int, int]:
    imgs = list_images(root / "images" / split)
    lbls = sorted((root / "labels" / split).glob("*.txt")) if (root / "labels" / split).exists() else []
    return len(imgs), len(lbls)


def write_summary(output_root: Path, cfg: PipelineConfig, summary: dict) -> None:
    summary_path = output_root / "meta" / "summary.json"
    summary["config"] = asdict(cfg)
    summary["final_counts"] = {
        split: {
            "images": count_files(output_root, split)[0],
            "labels": count_files(output_root, split)[1],
        }
        for split in SPLITS
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")


# -----------------------------------------------------------------------------
# 7. Main pipeline
# -----------------------------------------------------------------------------

def run_pipeline(cfg: PipelineConfig) -> None:
    dataset_root = Path(cfg.dataset_root).expanduser().resolve()
    output_root = Path(cfg.output_root).expanduser().resolve()
    work_root = output_root / "_work"

    pos_img_dir = dataset_root / "positive" / "images"
    pos_lbl_dir = dataset_root / "positive" / "labels"
    neg_img_dir = dataset_root / "negative" / "images"

    if not pos_img_dir.exists():
        raise FileNotFoundError(f"Positive image folder not found: {pos_img_dir}")
    if not pos_lbl_dir.exists():
        raise FileNotFoundError(f"Positive label folder not found: {pos_lbl_dir}")
    if not neg_img_dir.exists():
        raise FileNotFoundError(f"Negative image folder not found: {neg_img_dir}")

    if cfg.clean and output_root.exists():
        shutil.rmtree(output_root)

    ensure_final_dirs(output_root)
    reset_dir(work_root)

    summary = {
        "input_counts": {
            "positive_images": len(list_images(pos_img_dir)),
            "positive_labels": len(list(pos_lbl_dir.glob("*.txt"))),
            "negative_images": len(list_images(neg_img_dir)),
        }
    }

    print("\n========== POSITIVE PIPELINE ==========")
    pos_white_dir = work_root / "positive_white"
    pos_sres_dir = work_root / "positive_white_sres"
    white_pos_count = white_balance_folder(pos_img_dir, pos_white_dir)
    sr_pos_count = sr_folder(pos_white_dir, pos_sres_dir, cfg.sr_scale, cfg.skip_sr)

    # Labels are kept separate. Normalized YOLO labels still match SR images.
    pos_splits = split_positive_pairs(
        img_dir=pos_sres_dir,
        lbl_dir=pos_lbl_dir,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
    )
    positive_stats = process_positive_splits(pos_splits, output_root, cfg)

    print("\n========== NEGATIVE PIPELINE ==========")
    neg_white_dir = work_root / "negative_white"
    neg_sres_dir = work_root / "negative_white_sres"
    white_neg_count = white_balance_folder(neg_img_dir, neg_white_dir)
    sr_neg_count = sr_folder(neg_white_dir, neg_sres_dir, cfg.sr_scale, cfg.skip_sr)

    neg_splits = split_negative_images(
        img_dir=neg_sres_dir,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
    )
    negative_pool_stats = process_negative_splits(neg_splits, work_root, cfg)

    print("\n========== FINAL NEGATIVE SAMPLING ==========")
    sampled_negative_stats = sample_negatives_to_final(
        work_root=work_root,
        output_root=output_root,
        positive_stats=positive_stats,
        neg_ratio=cfg.neg_ratio,
        seed=cfg.seed,
    )

    summary.update(
        {
            "processed_counts": {
                "white_balanced_positive_images": white_pos_count,
                "super_resolved_positive_images": sr_pos_count,
                "white_balanced_negative_images": white_neg_count,
                "super_resolved_negative_images": sr_neg_count,
            },
            "positive_stats": positive_stats,
            "negative_pool_stats": negative_pool_stats,
            "sampled_negative_stats": sampled_negative_stats,
            "label_format": "Center labels: each non-empty label file contains one or more lines of 'x y' absolute pixel centers in a 224x224 patch. Negative labels are empty files.",
        }
    )

    write_summary(output_root, cfg, summary)

    if not cfg.keep_workdir:
        shutil.rmtree(work_root, ignore_errors=True)
        print("Temporary work directory removed. Use --keep-workdir to inspect intermediate files.")

    print("\n========== DONE ==========")
    print(f"Final preprocessed dataset: {output_root}")
    print("Output images are .png and labels are center-point .txt files.")


def parse_args() -> PipelineConfig:
    parser = argparse.ArgumentParser(description="Unified H. pylori preprocessing pipeline")
    parser.add_argument("--dataset-root", required=True, help="Path to dataset root containing positive/ and negative/")
    parser.add_argument("--output-root", required=True, help="Path where final preprocessed dataset will be written")

    parser.add_argument("--slice-size", type=int, default=224)
    parser.add_argument("--positive-overlap", type=float, default=0.20)
    parser.add_argument("--negative-overlap", type=float, default=0.10)
    parser.add_argument("--min-area-threshold", type=float, default=0.30)

    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--neg-ratio", type=int, default=2, help="For pos:neg = 1:2, keep this as 2")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--sr-scale", type=int, default=2)
    parser.add_argument("--skip-sr", action="store_true", help="Skip super-resolution and just copy white-balanced images; useful for debugging")

    parser.add_argument("--white-threshold", type=int, default=235)
    parser.add_argument("--max-white-pct", type=float, default=95.0)
    parser.add_argument("--min-texture-var", type=float, default=20.0)

    parser.add_argument("--clean", action="store_true", help="Delete output-root before starting")
    parser.add_argument("--keep-workdir", action="store_true", help="Keep output-root/_work intermediate files")

    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio < 0 or args.train_ratio + args.val_ratio >= 1:
        raise ValueError("Use valid split ratios: train_ratio > 0, val_ratio >= 0, train_ratio + val_ratio < 1")

    return PipelineConfig(**vars(args))


if __name__ == "__main__":
    run_pipeline(parse_args())
