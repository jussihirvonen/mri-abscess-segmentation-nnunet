#!/usr/bin/env python3
"""
Evaluate nnU-Net segmentation: overlap figures, morphometrics, and agreement.

Analyses:
  1. Dice coefficient per case
  2. Morphometric features: volume (mL), sphericity, compactness
  3. Rim-to-center (RTC) T1C signal intensity ratio (when --images_dir provided)
  4. Overlap figures with background image (red=manual only, blue=pred only, green=overlap)
  5. Correlation plots: manual vs predicted (volume, sphericity, compactness, RTC)
  6. Bland-Altman plots: volume, sphericity, compactness, RTC
  7. ICC(2,1) with 95% CI
  8. Dice vs features scatter
  8. Summary CSV

Usage:
    python evaluate_segmentation.py \\
        --predictions_dir /path/to/predictions \\
        --ground_truth_dir /path/to/ground_truth \\
        --output_dir /path/to/output

    python evaluate_segmentation.py \\
        --predictions_dir /path/to/predictions \\
        --ground_truth_dir /path/to/ground_truth \\
        --images_dir /path/to/background_images \\
        --output_dir /path/to/output \\
        --fold all
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import f as f_dist, pearsonr, spearmanr
from skimage import measure
import warnings

warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial'],
    'font.size': 11,
})


# ═══════════════════════════════════════════════════════════════════════════
# Morphometric Features
# ═══════════════════════════════════════════════════════════════════════════

def compute_morphometrics(mask, zooms):
    """
    Compute volume, sphericity, and compactness from a binary mask.

    Volume: sum of voxels * voxel volume
    Sphericity: (pi^(1/3) * (6V)^(2/3)) / A  (1.0 = perfect sphere)
    Compactness: volume / bounding_box_volume
    """
    voxel_vol_mm3 = float(np.prod(zooms))
    n_voxels = int(mask.sum())

    if n_voxels == 0:
        return {'volume_ml': 0, 'sphericity': np.nan, 'compactness': np.nan,
                'surface_area_mm2': np.nan, 'n_voxels': 0}

    volume_mm3 = n_voxels * voxel_vol_mm3
    volume_ml = volume_mm3 / 1000.0

    # Surface area via marching cubes
    try:
        verts, faces, _, _ = measure.marching_cubes(
            mask.astype(float), level=0.5, spacing=zooms)
        surface_area = measure.mesh_surface_area(verts, faces)
    except Exception:
        surface_area = np.nan

    # Sphericity
    if surface_area and surface_area > 0 and not np.isnan(surface_area):
        sphericity = (np.pi ** (1/3) * (6 * volume_mm3) ** (2/3)) / surface_area
        sphericity = min(sphericity, 1.0)
    else:
        sphericity = np.nan

    # Compactness = volume / bounding_box_volume
    bbox = np.argwhere(mask)
    bbox_min = bbox.min(axis=0)
    bbox_max = bbox.max(axis=0) + 1
    bbox_size = bbox_max - bbox_min
    bbox_vol = float(np.prod(bbox_size))
    compactness = n_voxels / bbox_vol if bbox_vol > 0 else 0

    return {
        'volume_ml': volume_ml,
        'sphericity': float(sphericity),
        'compactness': float(compactness),
        'surface_area_mm2': float(surface_area) if not np.isnan(surface_area) else np.nan,
        'n_voxels': n_voxels,
    }


def compute_dice(mask1, mask2):
    """Dice coefficient between two binary masks."""
    intersection = np.sum(mask1 & mask2)
    total = np.sum(mask1) + np.sum(mask2)
    if total == 0:
        return 0.0
    return 2.0 * intersection / total


def compute_rtc_2d(image, mask):
    """
    Rim-to-center T1C signal intensity ratio using 2D in-plane operations.

    The rim is defined by dilating the mask by 5 iterations using a 2D
    in-plane structuring element (3x3x1) and subtracting the original mask.
    The center is defined by eroding the mask by 3 iterations with the same
    element. Two-dimensional operations avoid artifacts from anisotropic
    voxel dimensions typical of clinical MRI (0.3-0.6 mm in-plane,
    4-5 mm through-plane). For small masks where erosion leaves fewer than
    50 voxels, the full mask interior is used as the center.

    Returns rim_mean / center_mean, or NaN if computation is not possible.
    """
    if mask.sum() < 20 or image.shape != mask.shape:
        return np.nan

    # 2D in-plane structuring element
    struct_2d = np.zeros((3, 3, 1), dtype=bool)
    struct_2d[:, :, 0] = True

    # Rim: dilate mask, subtract original
    dilated = ndimage.binary_dilation(mask, structure=struct_2d, iterations=5)
    rim = dilated & ~mask

    # Center: erode mask (fallback to full interior if too small)
    eroded = ndimage.binary_erosion(mask, structure=struct_2d, iterations=3)
    center = eroded if eroded.sum() >= 50 else mask.copy()

    if rim.sum() < 5 or center.sum() < 5:
        return np.nan

    rim_mean = image[rim].mean()
    center_mean = image[center].mean()
    if center_mean == 0:
        return np.nan

    return rim_mean / center_mean


# ═══════════════════════════════════════════════════════════════════════════
# Overlap Figures
# ═══════════════════════════════════════════════════════════════════════════

def create_overlap_figure(manual_nii, pred_nii, case_id, output_path,
                          bg_data=None):
    """
    Create overlap figure showing segmentation agreement.

    Colors: red=manual only, blue=predicted only, green=overlap.
    Optional grayscale background image (e.g. T1C).
    """
    manual = manual_nii.get_fdata() > 0.5
    pred = pred_nii.get_fdata() > 0.5

    # Find slices with any mask
    slices_with_mask = []
    for z in range(manual.shape[2]):
        if manual[:, :, z].any() or pred[:, :, z].any():
            slices_with_mask.append(z)

    if not slices_with_mask:
        return

    n_slices = len(slices_with_mask)
    ncols = min(6, n_slices)
    nrows = (n_slices + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.5, nrows * 2.5))
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes[np.newaxis, :]
    elif ncols == 1:
        axes = axes[:, np.newaxis]

    dice = compute_dice(manual, pred)

    for idx, z in enumerate(slices_with_mask):
        row, col = idx // ncols, idx % ncols
        ax = axes[row, col]

        m_slice = np.rot90(manual[:, :, z], k=-1).astype(float)
        p_slice = np.rot90(pred[:, :, z], k=-1).astype(float)

        # Background as grayscale RGB
        if bg_data is not None and bg_data.shape[2] > z:
            bg = np.rot90(bg_data[:, :, z], k=-1).astype(float)
            p2, p98 = np.percentile(bg, (2, 98))
            bg = np.clip((bg - p2) / (p98 - p2 + 1e-8), 0, 1)
            rgb = np.stack([bg, bg, bg], axis=-1)
        else:
            rgb = np.zeros((*m_slice.shape, 3))

        # Color overlay with alpha blending
        alpha = 0.45
        overlap = (m_slice > 0) & (p_slice > 0)
        manual_only = (m_slice > 0) & (p_slice == 0)
        pred_only = (m_slice == 0) & (p_slice > 0)

        for ch_vals, region in [
            ([0, 0.8, 0], overlap),       # Green = overlap
            ([0.9, 0, 0], manual_only),    # Red = manual only
            ([0, 0.3, 0.9], pred_only),    # Blue = predicted only
        ]:
            for c in range(3):
                rgb[:, :, c][region] = ((1 - alpha) * rgb[:, :, c][region]
                                        + alpha * ch_vals[c])

        rgb = np.clip(rgb, 0, 1)
        ax.imshow(rgb)
        ax.set_title(f'z={z}', fontsize=8)
        ax.axis('off')

    # Hide empty subplots
    for idx in range(n_slices, nrows * ncols):
        row, col = idx // ncols, idx % ncols
        axes[row, col].axis('off')

    fig.suptitle(f'{case_id} — Dice={dice:.3f}\n'
                 'Green=overlap, Red=manual only, Blue=predicted only',
                 fontsize=10, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# Bland-Altman Plot
# ═══════════════════════════════════════════════════════════════════════════

def bland_altman_plot(ax, manual, pred, title, unit=''):
    """Bland-Altman plot on given axes."""
    manual = np.array(manual)
    pred = np.array(pred)
    mean_vals = (manual + pred) / 2
    diff_vals = pred - manual

    mean_diff = np.mean(diff_vals)
    std_diff = np.std(diff_vals, ddof=1)
    loa_upper = mean_diff + 1.96 * std_diff
    loa_lower = mean_diff - 1.96 * std_diff

    ax.scatter(mean_vals, diff_vals, alpha=0.6, s=25, edgecolors='k',
               linewidths=0.3)
    ax.axhline(mean_diff, color='blue', linestyle='-', lw=1.5,
               label=f'Mean: {mean_diff:.3f}')
    ax.axhline(loa_upper, color='red', linestyle='--', lw=1,
               label=f'+1.96 SD: {loa_upper:.3f}')
    ax.axhline(loa_lower, color='red', linestyle='--', lw=1,
               label=f'-1.96 SD: {loa_lower:.3f}')
    ax.axhline(0, color='grey', linestyle=':', lw=0.5)
    ax.set_xlabel(f'Mean of manual and predicted'
                  f'{" (" + unit + ")" if unit else ""}')
    ax.set_ylabel(f'Predicted - Manual'
                  f'{" (" + unit + ")" if unit else ""}')
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)


# ═══════════════════════════════════════════════════════════════════════════
# ICC(2,1) — Two-way random, single measures, absolute agreement
# ═══════════════════════════════════════════════════════════════════════════

def icc_2_1(rater1, rater2):
    """
    ICC(2,1): two-way random effects, single measures, absolute agreement.

    Returns (icc, ci_lower, ci_upper).
    """
    rater1 = np.array(rater1, dtype=float)
    rater2 = np.array(rater2, dtype=float)

    n = len(rater1)
    k = 2

    data = np.column_stack([rater1, rater2])
    grand_mean = data.mean()
    row_means = data.mean(axis=1)
    col_means = data.mean(axis=0)

    SS_total = np.sum((data - grand_mean) ** 2)
    SS_rows = k * np.sum((row_means - grand_mean) ** 2)
    SS_cols = n * np.sum((col_means - grand_mean) ** 2)
    SS_error = SS_total - SS_rows - SS_cols

    MS_rows = SS_rows / (n - 1)
    MS_cols = SS_cols / (k - 1)
    MS_error = SS_error / ((n - 1) * (k - 1))

    icc = (MS_rows - MS_error) / (MS_rows + (k - 1) * MS_error
                                   + k * (MS_cols - MS_error) / n)

    # 95% CI: ICC(A,1) absolute-agreement interval (McGraw & Wong 1996) with
    # Satterthwaite degrees of freedom. A previous version used F = MS_rows /
    # MS_error, a consistency-type interval that is inconsistent with the
    # absolute-agreement point estimate and, under rater bias, could yield a
    # lower confidence limit exceeding the point estimate.
    if MS_error == 0 or icc >= 1.0:
        return float(icc), float("nan"), float("nan")

    a_ = (k * icc) / (n * (1 - icc))
    b_ = 1 + (k * icc * (n - 1)) / (n * (1 - icc))
    v = (a_ * MS_cols + b_ * MS_error) ** 2 / (
        (a_ * MS_cols) ** 2 / (k - 1) + (b_ * MS_error) ** 2 / ((n - 1) * (k - 1)))

    F_lower = f_dist.ppf(0.975, n - 1, v)
    F_upper = f_dist.ppf(0.975, v, n - 1)

    ci_lower = max(n * (MS_rows - F_lower * MS_error) /
                   (F_lower * (k * MS_cols + (k * n - k - n) * MS_error) + n * MS_rows), 0)
    ci_upper = min(n * (F_upper * MS_rows - MS_error) /
                   (k * MS_cols + (k * n - k - n) * MS_error + n * F_upper * MS_rows), 1)

    return float(icc), float(ci_lower), float(ci_upper)


# ═══════════════════════════════════════════════════════════════════════════
# Main Analysis
# ═══════════════════════════════════════════════════════════════════════════

def find_prediction_files(predictions_dir, ground_truth_dir):
    """Match prediction files to ground truth files by case ID."""
    pred_files = sorted(predictions_dir.glob("*.nii.gz"))
    gt_files = {f.stem.replace('.nii', ''): f
                for f in ground_truth_dir.glob("*.nii.gz")}

    matched = []
    for pred_path in pred_files:
        case_id = pred_path.stem.replace('.nii', '')
        if case_id in gt_files:
            matched.append((case_id, pred_path, gt_files[case_id]))

    return matched


def find_background_image(images_dir, case_id):
    """Find background image for a case (first NIfTI found or t1c.nii.gz)."""
    if images_dir is None:
        return None

    # Try case subdirectory first (e.g. images_dir/case001/t1c.nii.gz)
    case_subdir = images_dir / case_id
    if case_subdir.is_dir():
        for name in ["t1c.nii.gz", "T1C.nii.gz", "t1.nii.gz"]:
            p = case_subdir / name
            if p.exists():
                return nib.load(str(p)).get_fdata()
        # Fallback: first NIfTI in case subdir
        niis = sorted(case_subdir.glob("*.nii.gz"))
        if niis:
            return nib.load(str(niis[0])).get_fdata()

    # Try flat directory (e.g. images_dir/case001_0000.nii.gz)
    flat = images_dir / f"{case_id}_0000.nii.gz"
    if flat.exists():
        return nib.load(str(flat)).get_fdata()

    # Try direct match
    direct = images_dir / f"{case_id}.nii.gz"
    if direct.exists():
        return nib.load(str(direct)).get_fdata()

    return None


def analyze(predictions_dir, ground_truth_dir, images_dir, output_dir, prefix):
    """Run complete analysis for one set of predictions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    overlap_dir = output_dir / "overlap_figures"
    overlap_dir.mkdir(parents=True, exist_ok=True)

    matched = find_prediction_files(predictions_dir, ground_truth_dir)
    if not matched:
        print(f"  No matching cases found between predictions and ground truth")
        return None

    print(f"\n{'=' * 60}")
    print(f"Analyzing {prefix} — {len(matched)} cases")
    print(f"{'=' * 60}")

    rows = []

    for case_id, pred_path, gt_path in matched:
        manual_nii = nib.load(str(gt_path))
        pred_nii = nib.load(str(pred_path))
        manual_mask = manual_nii.get_fdata() > 0.5
        pred_mask = pred_nii.get_fdata() > 0.5
        zooms = manual_nii.header.get_zooms()

        # Dice
        dice = compute_dice(manual_mask, pred_mask)

        # Morphometrics
        manual_morph = compute_morphometrics(manual_mask, zooms)
        pred_morph = compute_morphometrics(pred_mask, zooms)

        # Background image (for overlap figures and RTC computation)
        bg_data = find_background_image(images_dir, case_id)

        # RTC ratio (requires T1C image)
        if bg_data is not None:
            rtc_manual = compute_rtc_2d(bg_data.astype(float), manual_mask)
            rtc_pred = compute_rtc_2d(bg_data.astype(float), pred_mask)
        else:
            rtc_manual = np.nan
            rtc_pred = np.nan

        row = {
            'case_id': case_id,
            'dice': dice,
            'manual_vol_ml': manual_morph['volume_ml'],
            'pred_vol_ml': pred_morph['volume_ml'],
            'manual_sphericity': manual_morph['sphericity'],
            'pred_sphericity': pred_morph['sphericity'],
            'manual_compactness': manual_morph['compactness'],
            'pred_compactness': pred_morph['compactness'],
            'manual_rtc': rtc_manual,
            'pred_rtc': rtc_pred,
            'manual_surface_mm2': manual_morph['surface_area_mm2'],
            'pred_surface_mm2': pred_morph['surface_area_mm2'],
            'vol_diff_ml': pred_morph['volume_ml'] - manual_morph['volume_ml'],
            'vol_diff_pct': (100 * (pred_morph['volume_ml']
                                    - manual_morph['volume_ml'])
                             / manual_morph['volume_ml']
                             if manual_morph['volume_ml'] > 0 else 0),
        }
        rows.append(row)

        # Overlap figure
        create_overlap_figure(manual_nii, pred_nii, case_id,
                              overlap_dir / f"{case_id}_overlap.png",
                              bg_data=bg_data)

        rtc_str = (f"  RTC={rtc_manual:.2f}/{rtc_pred:.2f}"
                   if not np.isnan(rtc_manual) else "")
        print(f"  {case_id}: Dice={dice:.3f}  "
              f"Vol={manual_morph['volume_ml']:.1f}/"
              f"{pred_morph['volume_ml']:.1f} mL  "
              f"Sph={manual_morph['sphericity']:.3f}/"
              f"{pred_morph['sphericity']:.3f}  "
              f"Comp={manual_morph['compactness']:.3f}/"
              f"{pred_morph['compactness']:.3f}"
              f"{rtc_str}")

    if not rows:
        print("  No cases processed")
        return None

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / f"{prefix}_morphometrics.csv", index=False)

    # ── Summary statistics ────────────────────────────────────────────────
    print(f"\n{'─' * 50}")
    print(f"Summary (n={len(df)})")
    print(f"  Dice: {df['dice'].mean():.3f} +/- {df['dice'].std():.3f} "
          f"(median {df['dice'].median():.3f}, "
          f"range {df['dice'].min():.3f}–{df['dice'].max():.3f})")
    print(f"  Volume manual: {df['manual_vol_ml'].median():.1f} mL "
          f"(IQR {df['manual_vol_ml'].quantile(0.25):.1f}–"
          f"{df['manual_vol_ml'].quantile(0.75):.1f})")
    print(f"  Volume pred:   {df['pred_vol_ml'].median():.1f} mL "
          f"(IQR {df['pred_vol_ml'].quantile(0.25):.1f}–"
          f"{df['pred_vol_ml'].quantile(0.75):.1f})")

    # ── ICC ───────────────────────────────────────────────────────────────
    icc_metrics = [
        ('Volume (mL)', 'manual_vol_ml', 'pred_vol_ml'),
        ('Sphericity', 'manual_sphericity', 'pred_sphericity'),
        ('Compactness', 'manual_compactness', 'pred_compactness'),
        ('RTC ratio', 'manual_rtc', 'pred_rtc'),
    ]

    icc_results = {}
    for name, col_m, col_p in icc_metrics:
        valid = df.dropna(subset=[col_m, col_p])
        if len(valid) >= 5:
            icc_val, ci_lo, ci_hi = icc_2_1(valid[col_m].values,
                                             valid[col_p].values)
            icc_results[name] = {'icc': icc_val, 'ci_lower': ci_lo,
                                 'ci_upper': ci_hi, 'n': len(valid)}
            print(f"  ICC(2,1) {name}: {icc_val:.3f} "
                  f"(95% CI {ci_lo:.3f}–{ci_hi:.3f}), n={len(valid)}")
        else:
            print(f"  ICC(2,1) {name}: insufficient data (n={len(valid)})")

    # ── Correlation plots (1×4) ───────────────────────────────────────────
    corr_metrics = [
        ('manual_vol_ml', 'pred_vol_ml', 'Volume', 'mL'),
        ('manual_sphericity', 'pred_sphericity', 'Sphericity', ''),
        ('manual_compactness', 'pred_compactness', 'Compactness', ''),
        ('manual_rtc', 'pred_rtc', 'RTC ratio', ''),
    ]
    # Drop RTC if no valid data (images_dir not provided)
    corr_metrics = [(m, p, l, u) for m, p, l, u in corr_metrics
                    if len(df.dropna(subset=[m, p])) >= 5]
    ncm = len(corr_metrics)
    fig, axes = plt.subplots(1, ncm, figsize=(5 * ncm, 5))
    if ncm == 1:
        axes = [axes]

    for ax, (col_m, col_p, label, unit) in zip(axes, corr_metrics):
        valid = df.dropna(subset=[col_m, col_p])
        x, y = valid[col_m].values, valid[col_p].values

        ax.scatter(x, y, alpha=0.6, s=30, edgecolors='k', linewidths=0.3)

        # Identity line
        lims = [min(x.min(), y.min()), max(x.max(), y.max())]
        margin = (lims[1] - lims[0]) * 0.05
        lims = [lims[0] - margin, lims[1] + margin]
        ax.plot(lims, lims, 'k--', lw=1, alpha=0.5, label='Identity')

        r_p, p_p = pearsonr(x, y)
        r_s, p_s = spearmanr(x, y)
        icc_info = icc_results.get(f'{label} ({unit})' if unit else label,
                                   icc_results.get(f'{label} (mL)',
                                                   icc_results.get(label, {})))
        icc_val = icc_info.get('icc', np.nan) if icc_info else np.nan

        textstr = f'r={r_p:.3f} (p={p_p:.1e})\n\u03c1={r_s:.3f}\nICC={icc_val:.3f}'
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
                va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        unit_str = f' ({unit})' if unit else ''
        ax.set_xlabel(f'Manual {label}{unit_str}')
        ax.set_ylabel(f'Predicted {label}{unit_str}')
        ax.set_title(f'{label}: Manual vs Predicted')
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)

    plt.suptitle(f'{prefix} — Correlation (n={len(df)})',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_correlation.png",
                dpi=150, bbox_inches='tight')
    plt.close()

    # ── Bland-Altman plots (1×4) ──────────────────────────────────────────
    ba_metrics = [(m, p, l, u) for m, p, l, u in [
        ('manual_vol_ml', 'pred_vol_ml', 'Volume', 'mL'),
        ('manual_sphericity', 'pred_sphericity', 'Sphericity', ''),
        ('manual_compactness', 'pred_compactness', 'Compactness', ''),
        ('manual_rtc', 'pred_rtc', 'RTC ratio', ''),
    ] if len(df.dropna(subset=[m, p])) >= 5]
    nbm = len(ba_metrics)
    fig, axes = plt.subplots(1, nbm, figsize=(5 * nbm, 5))
    if nbm == 1:
        axes = [axes]

    for ax, (col_m, col_p, label, unit) in zip(axes, ba_metrics):
        valid = df.dropna(subset=[col_m, col_p])
        bland_altman_plot(ax, valid[col_m].values, valid[col_p].values,
                          label, unit)

    plt.suptitle(f'{prefix} — Bland-Altman (n={len(df)})',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_bland_altman.png",
                dpi=150, bbox_inches='tight')
    plt.close()

    # ── Dice vs features scatter ──────────────────────────────────────────
    dice_metrics = [(c, l) for c, l in [
        ('manual_vol_ml', 'Volume (mL)'),
        ('manual_sphericity', 'Sphericity'),
        ('manual_compactness', 'Compactness'),
        ('manual_rtc', 'RTC ratio'),
    ] if len(df.dropna(subset=[c, 'dice'])) >= 5]
    ndm = len(dice_metrics)
    fig, axes = plt.subplots(1, ndm, figsize=(5 * ndm, 5))
    if ndm == 1:
        axes = [axes]

    for ax, (col, label) in zip(axes, dice_metrics):
        valid = df.dropna(subset=[col, 'dice'])
        x, y = valid[col].values, valid['dice'].values
        ax.scatter(x, y, alpha=0.6, s=30, edgecolors='k', linewidths=0.3)
        rho, p = spearmanr(x, y)
        stars = ('***' if p < 0.001 else '**' if p < 0.01
                 else '*' if p < 0.05 else 'ns')
        ax.set_xlabel(f'Manual {label}')
        ax.set_ylabel('Dice Coefficient')
        ax.set_title(f'Dice vs {label}')
        ax.text(0.05, 0.05, f'\u03c1={rho:.3f} ({stars})',
                transform=ax.transAxes, fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        ax.grid(alpha=0.3)

    plt.suptitle(f'{prefix} — Dice vs Features (n={len(df)})',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_dice_vs_features.png",
                dpi=150, bbox_inches='tight')
    plt.close()

    # ── Save ICC summary ──────────────────────────────────────────────────
    icc_rows = []
    for name, vals in icc_results.items():
        icc_rows.append({'metric': name, **vals})
    if icc_rows:
        pd.DataFrame(icc_rows).to_csv(output_dir / f"{prefix}_icc.csv",
                                      index=False)

    print(f"\nSaved to {output_dir}/")
    print(f"  {prefix}_morphometrics.csv")
    print(f"  {prefix}_correlation.png")
    print(f"  {prefix}_bland_altman.png")
    print(f"  {prefix}_dice_vs_features.png")
    if icc_rows:
        print(f"  {prefix}_icc.csv")
    print(f"  overlap_figures/ ({len(matched)} images)")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate nnU-Net segmentation: morphometrics, ICC, "
                    "Bland-Altman, overlap figures",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic evaluation
  python evaluate_segmentation.py \\
      --predictions_dir /path/to/predictions \\
      --ground_truth_dir /path/to/ground_truth \\
      --output_dir /path/to/output

  # With background images for overlap figures
  python evaluate_segmentation.py \\
      --predictions_dir /path/to/predictions \\
      --ground_truth_dir /path/to/ground_truth \\
      --images_dir /path/to/nifti_images \\
      --output_dir /path/to/output

  # nnU-Net cross-validation (all folds)
  python evaluate_segmentation.py \\
      --predictions_dir /path/to/nnunet_results/Dataset001/.../fold_0/validation \\
      --ground_truth_dir /path/to/ground_truth \\
      --output_dir /path/to/output \\
      --fold all
""",
    )
    parser.add_argument("--predictions_dir", type=str, required=True,
                        help="Directory containing predicted segmentation NIfTIs")
    parser.add_argument("--ground_truth_dir", type=str, required=True,
                        help="Directory containing ground truth segmentation NIfTIs")
    parser.add_argument("--images_dir", type=str, default=None,
                        help="Directory with T1C images for overlap figures "
                             "and RTC ratio computation (optional)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for results")
    parser.add_argument("--fold", default=None,
                        help="Fold number or 'all' for nnU-Net CV structure. "
                             "If set, predictions_dir should be the nnU-Net "
                             "trainer directory containing fold_X/ subdirs")
    parser.add_argument("--prefix", type=str, default=None,
                        help="Output file prefix (default: auto-generated)")
    args = parser.parse_args()

    predictions_dir = Path(args.predictions_dir)
    ground_truth_dir = Path(args.ground_truth_dir)
    images_dir = Path(args.images_dir) if args.images_dir else None
    output_dir = Path(args.output_dir)

    if not predictions_dir.exists():
        print(f"ERROR: Predictions directory not found: {predictions_dir}")
        sys.exit(1)
    if not ground_truth_dir.exists():
        print(f"ERROR: Ground truth directory not found: {ground_truth_dir}")
        sys.exit(1)

    if args.fold is not None:
        # nnU-Net cross-validation mode
        if args.fold == 'all':
            folds = list(range(5))
        else:
            folds = [int(args.fold)]

        all_dfs = []
        for fold in folds:
            fold_pred_dir = predictions_dir / f"fold_{fold}" / "validation"
            if not fold_pred_dir.exists():
                print(f"  Fold {fold}: predictions not found at "
                      f"{fold_pred_dir}, skipping")
                continue

            prefix = args.prefix or f"fold{fold}"
            fold_output = output_dir / f"fold{fold}_analysis"
            df = analyze(fold_pred_dir, ground_truth_dir, images_dir,
                         fold_output, prefix)
            if df is not None:
                df['fold'] = fold
                all_dfs.append(df)

        # Combined analysis across folds
        if len(all_dfs) > 1:
            combined = pd.concat(all_dfs, ignore_index=True)
            combined_dir = output_dir / "combined_analysis"
            combined_dir.mkdir(parents=True, exist_ok=True)

            combined.to_csv(combined_dir / "combined_morphometrics.csv",
                            index=False)

            print(f"\n{'=' * 60}")
            print(f"COMBINED ANALYSIS — {len(combined)} cases "
                  f"across {len(all_dfs)} folds")
            print(f"{'=' * 60}")
            print(f"  Dice: {combined['dice'].mean():.3f} +/- "
                  f"{combined['dice'].std():.3f}")

            for name, col_m, col_p in [
                ('Volume (mL)', 'manual_vol_ml', 'pred_vol_ml'),
                ('Sphericity', 'manual_sphericity', 'pred_sphericity'),
                ('Compactness', 'manual_compactness', 'pred_compactness'),
                ('RTC ratio', 'manual_rtc', 'pred_rtc'),
            ]:
                valid = combined.dropna(subset=[col_m, col_p])
                if len(valid) >= 5:
                    icc_val, ci_lo, ci_hi = icc_2_1(valid[col_m].values,
                                                     valid[col_p].values)
                    print(f"  ICC(2,1) {name}: {icc_val:.3f} "
                          f"(95% CI {ci_lo:.3f}–{ci_hi:.3f}), n={len(valid)}")

            # Combined correlation plot
            comb_corr = [(m, p, l, u) for m, p, l, u in [
                ('manual_vol_ml', 'pred_vol_ml', 'Volume', 'mL'),
                ('manual_sphericity', 'pred_sphericity', 'Sphericity', ''),
                ('manual_compactness', 'pred_compactness', 'Compactness', ''),
                ('manual_rtc', 'pred_rtc', 'RTC ratio', ''),
            ] if len(combined.dropna(subset=[m, p])) >= 5]
            ncc = len(comb_corr)
            fig, axes = plt.subplots(1, ncc, figsize=(5 * ncc, 5))
            if ncc == 1:
                axes = [axes]
            for ax, (col_m, col_p, label, unit) in zip(axes, comb_corr):
                valid = combined.dropna(subset=[col_m, col_p])
                x, y = valid[col_m].values, valid[col_p].values
                ax.scatter(x, y, alpha=0.5, s=25, edgecolors='k',
                           linewidths=0.3)
                lims = [min(x.min(), y.min()), max(x.max(), y.max())]
                margin = (lims[1] - lims[0]) * 0.05
                lims = [lims[0] - margin, lims[1] + margin]
                ax.plot(lims, lims, 'k--', lw=1, alpha=0.5)
                r_p, _ = pearsonr(x, y)
                r_s, _ = spearmanr(x, y)
                icc_val, _, _ = (icc_2_1(x, y) if len(x) >= 5
                                 else (np.nan, 0, 0))
                ax.text(0.05, 0.95,
                        f'r={r_p:.3f}\n\u03c1={r_s:.3f}\nICC={icc_val:.3f}',
                        transform=ax.transAxes, fontsize=9, va='top',
                        bbox=dict(boxstyle='round', facecolor='wheat',
                                  alpha=0.8))
                unit_str = f' ({unit})' if unit else ''
                ax.set_xlabel(f'Manual {label}{unit_str}')
                ax.set_ylabel(f'Predicted {label}{unit_str}')
                ax.set_title(label)
                ax.set_xlim(lims)
                ax.set_ylim(lims)
                ax.set_aspect('equal')
                ax.grid(alpha=0.3)
            plt.suptitle(f'Combined — Correlation (n={len(combined)})',
                         fontsize=13, fontweight='bold')
            plt.tight_layout()
            plt.savefig(combined_dir / "combined_correlation.png",
                        dpi=150, bbox_inches='tight')
            plt.close()

            # Combined Bland-Altman
            comb_ba = [(m, p, l, u) for m, p, l, u in [
                ('manual_vol_ml', 'pred_vol_ml', 'Volume', 'mL'),
                ('manual_sphericity', 'pred_sphericity', 'Sphericity', ''),
                ('manual_compactness', 'pred_compactness', 'Compactness', ''),
                ('manual_rtc', 'pred_rtc', 'RTC ratio', ''),
            ] if len(combined.dropna(subset=[m, p])) >= 5]
            ncb = len(comb_ba)
            fig, axes = plt.subplots(1, ncb, figsize=(5 * ncb, 5))
            if ncb == 1:
                axes = [axes]
            for ax, (col_m, col_p, label, unit) in zip(axes, comb_ba):
                valid = combined.dropna(subset=[col_m, col_p])
                bland_altman_plot(ax, valid[col_m].values,
                                 valid[col_p].values, label, unit)
            plt.suptitle(f'Combined — Bland-Altman (n={len(combined)})',
                         fontsize=13, fontweight='bold')
            plt.tight_layout()
            plt.savefig(combined_dir / "combined_bland_altman.png",
                        dpi=150, bbox_inches='tight')
            plt.close()

            print(f"\nCombined results saved to {combined_dir}/")

    else:
        # Direct prediction directory mode
        prefix = args.prefix or "segmentation"
        analyze(predictions_dir, ground_truth_dir, images_dir,
                output_dir, prefix)


if __name__ == '__main__':
    main()
