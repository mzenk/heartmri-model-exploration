"""Per-structure segmentation and clinical metrics in native space."""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk
from cinema import LV_LABEL, MYO_LABEL, RV_LABEL

STRUCTURES = {"RV": RV_LABEL, "MYO": MYO_LABEL, "LV": LV_LABEL}
MYO_DENSITY = 1.05  # g/ml


def _arr(img: sitk.Image) -> np.ndarray:
    return np.transpose(sitk.GetArrayFromImage(img))


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float("nan") if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def hd95(pred: np.ndarray, gt: np.ndarray, spacing: tuple[float, ...]) -> float:
    """Symmetric 95th percentile Hausdorff distance in mm (nan if either is empty)."""
    if pred.sum() == 0 or gt.sum() == 0:
        return float("nan")
    from scipy import ndimage

    # Crop to the bounding box of pred | gt plus a 1-voxel margin. Exact: all surface voxels (and so all
    # nearest surface points) lie inside it, and the margin keeps the erosion identical. ~10-30x faster on
    # large fields of view, where the heart is a small part of the image.
    nz = np.argwhere(pred | gt)
    lo = np.maximum(nz.min(0) - 1, 0)
    hi = np.minimum(nz.max(0) + 2, pred.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    pred, gt = pred[box], gt[box]

    def surf(m):
        return m & ~ndimage.binary_erosion(m)

    sp, sg = surf(pred), surf(gt)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    d = np.concatenate([dt_g[sp], dt_p[sg]])
    return float(np.percentile(d, 95))


def volume_ml(mask: np.ndarray, spacing: tuple[float, ...]) -> float:
    return float(mask.sum() * np.prod(spacing) / 1000.0)


def structure_metrics(pred: sitk.Image, gt: sitk.Image) -> list[dict]:
    """One dict per structure: dice, hd95, predicted/GT volume."""
    p, g = _arr(pred), _arr(gt)
    sp = pred.GetSpacing()
    rows = []
    for name, v in STRUCTURES.items():
        pm, gm = p == v, g == v
        rows.append(
            {
                "structure": name,
                "dice": dice(pm, gm),
                "hd95": hd95(pm, gm, sp),
                "vol_pred_ml": volume_ml(pm, sp),
                "vol_gt_ml": volume_ml(gm, sp),
            }
        )
    return rows


def slice_position_dice(pred: sitk.Image, gt: sitk.Image, label: int) -> dict[str, float]:
    """Dice split into base / mid / apex thirds of the GT-covered slices (z sorted as stored).

    Slice ordering (base->apex vs apex->base) is not standardised across datasets, so the ends are reported as
    `end_lo` / `end_hi` plus `mid`; the analysis decides which end is basal via LV area.
    """
    p, g = _arr(pred) == label, _arr(gt) == label
    zs = np.where(g.any(axis=(0, 1)))[0]
    if len(zs) < 3:
        return {}
    thirds = np.array_split(zs, 3)
    out = {}
    for key, z in zip(("end_lo", "mid", "end_hi"), thirds, strict=True):
        out[key] = dice(p[..., z], g[..., z])
    return out


def ejection_fraction(edv: float, esv: float) -> float:
    return float("nan") if edv <= 0 else 100.0 * (edv - esv) / edv
