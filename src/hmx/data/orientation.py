"""Short-axis slice order (base->apex vs apex->base) from the NIfTI header.

CineMA was finetuned on ACDC, whose volumes are stored base first, and is sensitive to the slice order:
on apex-first M&Ms volumes it is markedly worse (see the report). The heart's long axis points from the base
towards the patient's left, anterior and inferior, so the sign of the slice direction projected onto that
direction tells the stored order. On M&Ms this agrees with the GT-derived order in 320/320 labelled cases.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk

APEX_DIR_RAS = np.array([-1.0, 1.0, -1.0]) / np.sqrt(3)  # base -> apex in RAS+ (left, anterior, inferior)


def slices_run_toward_apex(affine: np.ndarray) -> bool | None:
    """True if increasing slice index moves towards the apex (base first); None if header is uninformative.

    ACDC headers carry no patient orientation (axis-aligned affine), so they return None.
    """
    rot = np.asarray(affine, dtype=float)[:3, :3]
    if np.allclose(rot - np.diag(np.diag(rot)), 0, atol=1e-6):
        return None
    n = rot[:, 2] / np.linalg.norm(rot[:, 2])
    return bool(n @ APEX_DIR_RAS > 0)


def needs_flip(affine: np.ndarray) -> bool:
    """Flip to base-first order only when the header says the volume is stored apex first."""
    return slices_run_toward_apex(affine) is False


def flip_slices(img: sitk.Image) -> sitk.Image:
    """Reverse the slice (z) order of a 3D image, keeping its grid information."""
    arr = sitk.GetArrayFromImage(img)[::-1].copy()  # array is (z, y, x)
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(img)
    return out
