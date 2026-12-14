"""Case indexing and loading for ACDC and M&Ms.

All labels are mapped to the CineMA convention on load: RV=1, MYO=2, LV=3 (see `cinema.RV_LABEL` etc.).
Frame indices (`ed_index`, `es_index`) are always 0-based.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml
from cinema.data.acdc import ACDC_LABEL_MAP
from cinema.data.mnms import MNMS_LABEL_MAP

sitk.ProcessObject_SetGlobalWarningDisplay(False)

REPO_ROOT = Path(__file__).resolve().parents[3]

# ACDC groups use "RV" for abnormal right ventricle; M&Ms uses "ARV". Harmonise to M&Ms naming.
ACDC_PATHOLOGY_MAP = {"NOR": "NOR", "DCM": "DCM", "HCM": "HCM", "MINF": "MINF", "RV": "ARV"}
MNMS_SPLIT_DIRS = {"train": "Training/Labeled", "val": "Validation", "test": "Testing"}


def load_paths(config: Path | None = None) -> dict[str, Path]:
    config = config or REPO_ROOT / "configs" / "paths.yaml"
    raw = yaml.safe_load(config.read_text())
    out = {}
    for k, v in raw.items():
        p = Path(v).expanduser()
        out[k] = p if p.is_absolute() else REPO_ROOT / p
    return out


def _read_acdc_cfg(path: Path) -> dict[str, str]:
    return dict(line.split(": ", 1) for line in path.read_text().splitlines() if ": " in line)


def index_acdc(root: Path) -> pd.DataFrame:
    """One row per ACDC patient (train = 100, test = 50)."""
    rows = []
    for split, sub in (("train", "training"), ("test", "testing")):
        for cfg_path in sorted((root / sub).glob("patient*/Info.cfg")):
            d = _read_acdc_cfg(cfg_path)
            pid = cfg_path.parent.name
            ed, es = int(d["ED"]), int(d["ES"])  # 1-based frame numbers in ACDC
            rows.append(
                {
                    "dataset": "acdc",
                    "pid": pid,
                    "split": split,
                    "pathology": ACDC_PATHOLOGY_MAP[d["Group"]],
                    "vendor": "A",  # Siemens (1.5T Aera / 3T Trio Tim)
                    "vendor_name": "Siemens",
                    "centre": "ACDC",
                    "age": float("nan"),
                    "sex": None,
                    "height": float(d["Height"]),
                    "weight": float(d["Weight"]),
                    "n_frames": int(d["NbFrame"]),
                    "ed_index": ed - 1,
                    "es_index": es - 1,
                    "image_path": str(cfg_path.parent / f"{pid}_4d.nii.gz"),
                    "ed_gt_path": str(cfg_path.parent / f"{pid}_frame{ed:02d}_gt.nii.gz"),
                    "es_gt_path": str(cfg_path.parent / f"{pid}_frame{es:02d}_gt.nii.gz"),
                }
            )
    df = pd.DataFrame(rows)
    df["complete"] = df.apply(
        lambda r: all(Path(r[c]).exists() for c in ("image_path", "ed_gt_path", "es_gt_path")), axis=1
    )
    return df


def index_mnms(root: Path, meta_csv: Path) -> pd.DataFrame:
    """One row per M&Ms subject listed in the metadata csv (345 open-access subjects)."""
    meta = pd.read_csv(meta_csv).iloc[:, 1:]
    meta = meta.rename(
        columns={
            "External code": "pid",
            "VendorName": "vendor_name",
            "Vendor": "vendor",
            "Centre": "centre",
            "ED": "ed_index",
            "ES": "es_index",
            "Age": "age",
            "Pathology": "pathology",
            "Sex": "sex",
            "Height": "height",
            "Weight": "weight",
        },
        errors="raise",
    )
    split_of = {}
    for split, sub in MNMS_SPLIT_DIRS.items():
        d = root / sub
        if d.exists():
            split_of.update({p.name: split for p in d.iterdir() if p.is_dir()})
    meta["split"] = meta["pid"].map(split_of)
    meta["dataset"] = "mnms"
    meta["centre"] = meta["centre"].astype(str)
    meta["n_frames"] = pd.NA

    def _path(r: pd.Series, suffix: str) -> str | None:
        if pd.isna(r["split"]):
            return None
        return str(root / MNMS_SPLIT_DIRS[r["split"]] / r["pid"] / f"{r['pid']}_{suffix}.nii.gz")

    meta["image_path"] = meta.apply(_path, axis=1, suffix="sa")
    meta["ed_gt_path"] = meta.apply(_path, axis=1, suffix="sa_gt")  # 4D label, ED/ES frames filled
    meta["es_gt_path"] = meta["ed_gt_path"]
    meta["complete"] = meta.apply(
        lambda r: (
            r["image_path"] is not None and Path(r["image_path"]).exists() and Path(r["ed_gt_path"]).exists()
        ),
        axis=1,
    )
    return meta


def index_edes(root: Path) -> pd.DataFrame:
    """Index the compact ED/ES export (scripts/export_edes.py): 2-frame images, frame 0 = ED, 1 = ES."""
    df = pd.read_csv(root / "edes_metadata.csv")
    df["format"] = "edes"
    df["image_path"] = df["image_rel"].map(lambda p: str(root / p))
    df["ed_gt_path"] = df["gt_rel"].map(lambda p: str(root / p))
    df["es_gt_path"] = df["ed_gt_path"]
    df["ed_index"], df["es_index"] = 0, 1
    df["complete"] = True
    df["centre"] = df["centre"].astype(str)
    return df


def index_all(paths: dict[str, Path] | None = None) -> pd.DataFrame:
    paths = paths or load_paths()
    if "edes_root" in paths:
        return index_edes(paths["edes_root"])
    df = pd.concat(
        [index_acdc(paths["acdc_root"]), index_mnms(paths["mnms_root"], paths["mnms_meta"])],
        ignore_index=True,
    )
    df["case_id"] = df["dataset"] + "/" + df["pid"]
    return df


@dataclass
class Case:
    """A cine SAX study in native resolution. Labels in CineMA convention."""

    case_id: str
    image: sitk.Image  # 4D (x, y, z, t), float32
    ed_index: int
    es_index: int
    gt: dict[str, sitk.Image] = field(default_factory=dict)  # {"ed": 3D uint8, "es": 3D uint8}
    meta: dict = field(default_factory=dict)
    affine: np.ndarray | None = None  # original NIfTI affine (4x4), used when saving predictions for viewers

    def frame(self, t: int) -> sitk.Image:
        return self.image[:, :, :, t]

    @property
    def n_frames(self) -> int:
        return self.image.GetSize()[3]


def _relabel(label: sitk.Image, label_map: dict[int, int]) -> sitk.Image:
    return sitk.ChangeLabel(sitk.Cast(label, sitk.sitkUInt8), {int(k): int(v) for k, v in label_map.items()})


def read_nifti_grid(path: str | Path, dtype=np.float32) -> sitk.Image:
    """Read a NIfTI file as a sitk image on its voxel grid (header zooms as spacing, zero origin, identity).

    Some M&Ms headers have non-orthonormal direction cosines that ITK refuses to read. All our processing
    (resampling, cropping, metrics) only needs voxel spacing, and image and label are loaded the same way, so
    they always share a grid. Predictions are stored on this same native voxel grid.
    """
    nii = nib.load(str(path))
    arr = np.asanyarray(nii.dataobj).astype(dtype)
    zooms = [float(z) for z in nii.header.get_zooms()[:3]]
    img = sitk.GetImageFromArray(np.ascontiguousarray(arr.T), isVector=False)
    img.SetSpacing(zooms + [1.0] * (arr.ndim - 3))
    return img


def save_label_nifti(arr_xyz: np.ndarray, affine: np.ndarray, path: str | Path) -> None:
    """Save a (x, y, z[, t]) uint8 label array on the native voxel grid with the source image's affine."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(arr_xyz.astype(np.uint8), affine), str(path))


def load_gt(row: pd.Series | dict) -> dict[str, sitk.Image]:
    """ED/ES ground truth only (CineMA label convention), without loading the 4D image."""
    row = dict(row)
    if row.get("format") == "edes":
        lab = read_nifti_grid(row["ed_gt_path"], np.uint8)
        return {"ed": lab[:, :, :, 0], "es": lab[:, :, :, 1]}
    if row["dataset"] == "acdc":
        return {
            ph: _relabel(read_nifti_grid(row[f"{ph}_gt_path"], np.uint8), ACDC_LABEL_MAP)
            for ph in ("ed", "es")
        }
    lab4d = read_nifti_grid(row["ed_gt_path"], np.uint8)
    return {ph: _relabel(lab4d[:, :, :, int(row[f"{ph}_index"])], MNMS_LABEL_MAP) for ph in ("ed", "es")}


def load_case(row: pd.Series | dict, with_gt: bool = True) -> Case:
    row = dict(row)
    image = read_nifti_grid(row["image_path"])
    if image.GetDimension() != 4:
        raise ValueError(f"{row['case_id']}: expected 4D cine, got {image.GetDimension()}D")
    gt = {}
    if with_gt and row.get("format") == "edes":
        gt = load_gt(row)
    elif with_gt:
        if row["dataset"] == "acdc":
            for ph in ("ed", "es"):
                gt[ph] = _relabel(read_nifti_grid(row[f"{ph}_gt_path"], np.uint8), ACDC_LABEL_MAP)
        else:
            lab4d = read_nifti_grid(row["ed_gt_path"], np.uint8)
            for ph in ("ed", "es"):
                gt[ph] = _relabel(lab4d[:, :, :, int(row[f"{ph}_index"])], MNMS_LABEL_MAP)
    return Case(
        case_id=row["case_id"],
        image=image,
        ed_index=int(row["ed_index"]),
        es_index=int(row["es_index"]),
        gt=gt,
        affine=nib.load(row["image_path"]).affine,
        meta={k: v for k, v in row.items() if not k.endswith("_path")},
    )
