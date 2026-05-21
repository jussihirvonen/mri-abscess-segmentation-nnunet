#!/usr/bin/env python3
"""
Prepare NIfTI cases for nnU-Net training.

Converts a directory of NIfTI cases into nnU-Net raw dataset format with
automatic dataset.json generation and optional geometry verification.

Input format:
    input_dir/
    ├── case001/
    │   ├── t1c.nii.gz        # channel 0
    │   ├── t2.nii.gz          # channel 1 (if multi-channel)
    │   ├── adc.nii.gz         # channel 2 (if multi-channel)
    │   └── seg.nii.gz         # ground truth segmentation
    ├── case002/
    │   └── ...

Output format (nnU-Net standard):
    output_dir/
    ├── dataset.json
    ├── imagesTr/
    │   ├── case001_0000.nii.gz   # channel 0
    │   ├── case001_0001.nii.gz   # channel 1
    │   └── ...
    └── labelsTr/
        ├── case001.nii.gz
        └── ...

Usage:
    python prepare_nnunet_dataset.py \\
        --input_dir /path/to/cases \\
        --output_dir /path/to/nnUNet_raw/Dataset001_NeckAbscess \\
        --channels t1c t2 adc \\
        --seg_file seg.nii.gz \\
        --dataset_name "NeckAbscess" \\
        --verify
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def verify_geometry(images, seg, case_id):
    """Verify that all channel images match segmentation geometry."""
    ref_shape = seg.shape
    ref_affine = seg.affine
    issues = []

    for name, img in images.items():
        if img.shape != ref_shape:
            issues.append(f"{name}: shape {img.shape} != seg shape {ref_shape}")
        if not np.allclose(img.affine, ref_affine, atol=0.01):
            issues.append(f"{name}: affine mismatch with segmentation")

    if issues:
        print(f"  WARNING {case_id} geometry mismatch:")
        for issue in issues:
            print(f"    {issue}")
        return False
    return True


def process_case(case_dir, case_id, channels, seg_file, img_out, lbl_out,
                 do_verify):
    """Process a single case: copy channels and segmentation to nnU-Net format."""
    seg_path = case_dir / seg_file
    if not seg_path.exists():
        return False, f"segmentation not found: {seg_file}"

    # Check all channels exist
    channel_paths = {}
    for ch_name in channels:
        ch_path = case_dir / f"{ch_name}.nii.gz"
        if not ch_path.exists():
            return False, f"channel not found: {ch_name}.nii.gz"
        channel_paths[ch_name] = ch_path

    # Verify geometry if requested
    if do_verify:
        seg_nii = nib.load(str(seg_path))
        channel_niis = {}
        for ch_name, ch_path in channel_paths.items():
            channel_niis[ch_name] = nib.load(str(ch_path))
        if not verify_geometry(channel_niis, seg_nii, case_id):
            return False, "geometry mismatch"

    # Copy channels with nnU-Net naming: case_XXXX.nii.gz
    for idx, ch_name in enumerate(channels):
        src = channel_paths[ch_name]
        dst = img_out / f"{case_id}_{idx:04d}.nii.gz"
        shutil.copy2(str(src), str(dst))

    # Copy segmentation
    dst_seg = lbl_out / f"{case_id}.nii.gz"
    shutil.copy2(str(seg_path), str(dst_seg))

    return True, "ok"


def create_dataset_json(output_dir, channels, dataset_name, n_cases, labels):
    """Create nnU-Net dataset.json."""
    channel_names = {str(i): ch for i, ch in enumerate(channels)}

    dataset_json = {
        "channel_names": channel_names,
        "labels": labels,
        "numTraining": n_cases,
        "file_ending": ".nii.gz",
        "dataset_name": dataset_name,
    }

    json_path = output_dir / "dataset.json"
    with open(json_path, "w") as f:
        json.dump(dataset_json, f, indent=2)

    return json_path


def main():
    parser = argparse.ArgumentParser(
        description="Prepare NIfTI cases for nnU-Net training format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single-channel (T1C only)
  python prepare_nnunet_dataset.py \\
      --input_dir /data/cases --output_dir /data/nnUNet_raw/Dataset001_Abscess \\
      --channels t1c --seg_file seg.nii.gz --dataset_name Abscess

  # Multi-channel (T1C + T2 + ADC)
  python prepare_nnunet_dataset.py \\
      --input_dir /data/cases --output_dir /data/nnUNet_raw/Dataset002_Abscess \\
      --channels t1c t2 adc --seg_file seg.nii.gz --dataset_name Abscess --verify

  # Custom label names
  python prepare_nnunet_dataset.py \\
      --input_dir /data/cases --output_dir /data/nnUNet_raw/Dataset003_Tumor \\
      --channels t1c t2 --seg_file mask.nii.gz --dataset_name Tumor \\
      --label_names background tumor
""",
    )
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory containing case subdirectories")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory (nnU-Net raw dataset path)")
    parser.add_argument("--channels", nargs="+", required=True,
                        help="Channel names in order (filenames without .nii.gz)")
    parser.add_argument("--seg_file", type=str, default="seg.nii.gz",
                        help="Segmentation filename within each case dir (default: seg.nii.gz)")
    parser.add_argument("--dataset_name", type=str, default="Dataset",
                        help="Dataset name for dataset.json")
    parser.add_argument("--label_names", nargs="+", default=["background", "abscess"],
                        help="Label names starting from 0 (default: background abscess)")
    parser.add_argument("--verify", action="store_true",
                        help="Verify geometry consistency across channels")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        print(f"ERROR: Input directory does not exist: {input_dir}")
        sys.exit(1)

    # Create output directories
    img_out = output_dir / "imagesTr"
    lbl_out = output_dir / "labelsTr"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    # Find case directories
    case_dirs = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    if not case_dirs:
        print(f"ERROR: No subdirectories found in {input_dir}")
        sys.exit(1)

    print(f"{'=' * 60}")
    print(f"nnU-Net Dataset Preparation")
    print(f"{'=' * 60}")
    print(f"Input:    {input_dir} ({len(case_dirs)} cases)")
    print(f"Output:   {output_dir}")
    print(f"Channels: {args.channels} ({len(args.channels)}-channel)")
    print(f"Seg file: {args.seg_file}")
    print(f"Verify:   {args.verify}")
    print()

    n_ok = 0
    n_fail = 0
    failed = []

    for case_dir in case_dirs:
        case_id = case_dir.name
        ok, msg = process_case(case_dir, case_id, args.channels, args.seg_file,
                               img_out, lbl_out, args.verify)
        if ok:
            n_ok += 1
        else:
            n_fail += 1
            failed.append(f"{case_id}: {msg}")

        if n_ok % 50 == 0 and n_ok > 0:
            print(f"  Processed {n_ok} cases...")

    # Create labels dict
    labels = {name: idx for idx, name in enumerate(args.label_names)}

    # Create dataset.json
    json_path = create_dataset_json(output_dir, args.channels, args.dataset_name,
                                    n_ok, labels)

    # Summary
    print(f"\n{'=' * 60}")
    print(f"SUMMARY")
    print(f"{'=' * 60}")
    print(f"Successfully prepared: {n_ok} cases")
    print(f"Failed: {n_fail}")

    if failed:
        print(f"\nFailed cases:")
        for f in failed:
            print(f"  {f}")

    # Verify output
    imgs = set()
    for f in img_out.glob("*.nii.gz"):
        # Strip _XXXX.nii.gz suffix to get case ID
        name = f.name
        case = name.rsplit("_", 1)[0]
        imgs.add(case)
    lbls = set(f.stem.replace(".nii", "") for f in lbl_out.glob("*.nii.gz"))
    matched = imgs & lbls

    print(f"\nOutput verification:")
    print(f"  Image cases:  {len(imgs)}")
    print(f"  Label cases:  {len(lbls)}")
    print(f"  Matched:      {len(matched)}")
    print(f"  dataset.json: {json_path}")

    print(f"\nNext steps:")
    print(f"  nnUNetv2_plan_and_preprocess -d <DATASET_ID> --verify_dataset_integrity")
    print(f"  nnUNetv2_train <DATASET_ID> 3d_fullres <FOLD> --npz")


if __name__ == "__main__":
    main()
