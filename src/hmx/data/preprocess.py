"""Mapping between native image space and CineMA model space (1x1x10 mm, 192x192 xy crop, [0,1] intensity).

Mirrors `cinema.data.{acdc,mnms}.preprocess`, but
- the crop centre is a free parameter (CineMA's own preprocessing uses the *ground-truth* LV centre at ED,
  which is not available at test time; see `hmx.models.cinema.CinemaSegmenter` for the GT-free 2-pass crop),
- predictions can be mapped back to the native grid so that every model is evaluated in native space.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk  # noqa: N813
from cinema import LV_LABEL
from cinema.data.sitk import clip_and_normalise_intensity_3d, resample_spacing_3d

MODEL_SPACING = (1.0, 1.0, 10.0)
MODEL_XY = 192
MODEL_Z = 16


@dataclass
class ModelSpaceImage:
    array: np.ndarray  # (x, y, z) float32 in [0, 1], xy == MODEL_XY (after crop/pad), z <= MODEL_Z
    reference: sitk.Image  # geometry of `array` (cropped / padded resampled grid)


def resample_to_model_spacing(frame: sitk.Image, is_label: bool = False) -> sitk.Image:
    return resample_spacing_3d(frame, is_label=is_label, target_spacing=MODEL_SPACING)


def normalise(frame: sitk.Image) -> sitk.Image:
    """Percentile clip + rescale to [0,1], then quantise to uint8 like CineMA's saved preprocessed data."""
    img = sitk.Cast(frame, sitk.sitkFloat32)
    # CineMA's default clip range (0.95 / 99.5 percentiles), computed here as plain floats: with numpy>=2,
    # np.percentile returns np.float32, which SimpleITK's Clamp rejects.
    arr = sitk.GetArrayFromImage(img)
    rng = (float(np.percentile(arr, 0.95)), float(np.percentile(arr, 99.5)))
    img = clip_and_normalise_intensity_3d(img, intensity_range=rng)
    img = sitk.Cast(sitk.RescaleIntensity(img, 0, 255), sitk.sitkUInt8)
    return sitk.Cast(img, sitk.sitkFloat32) / 255.0


def _crop_bounds_1d(center: float, length: int, target: int) -> tuple[int, int]:
    """Lower/upper crop sizes for a window of `target` voxels centred at `center` (index units)."""
    if length <= target:
        return 0, 0
    lower = int(np.ceil(center - target / 2.0))
    lower = min(max(lower, 0), length - target)
    return lower, length - target - lower


def crop_xy(image: sitk.Image, center_phys: tuple[float, float, float] | None, target: int = MODEL_XY) -> sitk.Image:
    """Crop xy to `target` around a physical point (None = image centre), then pad (at the end) if smaller."""
    size = image.GetSize()
    if center_phys is None:
        cidx = [(s - 1) / 2.0 for s in size]
    else:
        cidx = image.TransformPhysicalPointToContinuousIndex(center_phys)
    lo, up = [0, 0, 0], [0, 0, 0]
    for i in range(2):
        lo[i], up[i] = _crop_bounds_1d(cidx[i], size[i], target)
    image = sitk.Crop(image, lo, up)
    pad = [max(target - image.GetSize()[i], 0) if i < 2 else 0 for i in range(3)]
    if any(pad):
        image = sitk.ConstantPad(image, [0, 0, 0], pad, 0.0)
    return image


def to_model_space(frame: sitk.Image, center_phys: tuple[float, float, float] | None) -> ModelSpaceImage:
    img = normalise(resample_to_model_spacing(frame, is_label=False))
    img = crop_xy(img, center_phys)
    arr = np.transpose(sitk.GetArrayFromImage(img)).astype(np.float32)  # (x, y, z)
    if arr.shape[2] > MODEL_Z:
        raise ValueError(f"{arr.shape[2]} slices after resampling exceed model capacity {MODEL_Z}")
    return ModelSpaceImage(array=arr, reference=img)


def label_center_phys(label: sitk.Image, label_value: int = LV_LABEL) -> tuple[float, float, float] | None:
    """Physical centre of the bounding box of `label_value` (None if absent)."""
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.Cast(label == label_value, sitk.sitkUInt8))
    if not stats.HasLabel(1):
        return None
    x, y, z, sx, sy, sz = stats.GetBoundingBox(1)
    cidx = (x + (sx - 1) / 2.0, y + (sy - 1) / 2.0, z + (sz - 1) / 2.0)
    return label.TransformContinuousIndexToPhysicalPoint(cidx)


def array_to_image(arr: np.ndarray, reference: sitk.Image) -> sitk.Image:
    """(x, y, z) numpy -> sitk with reference geometry."""
    img = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(arr)))
    img.CopyInformation(reference)
    return img


def labels_to_native(pred: np.ndarray, reference: sitk.Image, native: sitk.Image) -> sitk.Image:
    """Nearest-neighbour resample a model-space label map onto the native 3D grid (zeros outside the crop)."""
    lab = array_to_image(pred.astype(np.uint8), reference)
    return sitk.Resample(lab, native, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


def probs_to_native(probs: np.ndarray, reference: sitk.Image, native: sitk.Image) -> np.ndarray:
    """Linear resample of (C, x, y, z) probabilities onto the native grid -> (C, x, y, z) float32.

    Outside the crop, background probability is 1.
    """
    out = []
    for c in range(probs.shape[0]):
        ch = array_to_image(probs[c].astype(np.float32), reference)
        default = 1.0 if c == 0 else 0.0
        r = sitk.Resample(ch, native, sitk.Transform(), sitk.sitkLinear, default, sitk.sitkFloat32)
        out.append(np.transpose(sitk.GetArrayFromImage(r)))
    return np.stack(out).astype(np.float32)


def gt_crop_window_xy(
    gt_ed: np.ndarray, zooms: tuple[float, ...], size_mm: float = MODEL_XY * MODEL_SPACING[0]
) -> tuple[slice, slice]:
    """In-plane window of `size_mm` centred on the GT LV bounding box at ED, in native voxels (x, y).

    The same window CineMA's "gt" crop uses, for running other models (nnU-Net) on CineMA's field of view.
    `gt_ed` is an (x, y, z) label array; the window is clipped to the image (no padding).
    """
    lv = np.argwhere(gt_ed == LV_LABEL)
    out = []
    for ax in (0, 1):
        n = gt_ed.shape[ax]
        if not len(lv):
            out.append(slice(0, n))
            continue
        center = (lv[:, ax].min() + lv[:, ax].max()) / 2
        half = size_mm / zooms[ax] / 2
        out.append(slice(max(int(np.floor(center - half)), 0), min(int(np.ceil(center + half)), n)))
    return out[0], out[1]
