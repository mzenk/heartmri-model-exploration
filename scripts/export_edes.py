"""Export a compact ED/ES-only copy of ACDC test + all labelled M&Ms (for upload to Kaggle).

Layout: <out>/<piece>/<dataset>__<pid>_{img,gt}.nii.gz with 4D arrays (x, y, z, 2): frame 0 = ED, 1 = ES.
Labels are converted to the CineMA convention (RV=1, MYO=2, LV=3). Original header/affine are kept.
<out>/edes_metadata.csv holds all case metadata (+ original ED/ES frame indices) and relative paths.
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from cinema.data.acdc import ACDC_LABEL_MAP
from cinema.data.mnms import MNMS_LABEL_MAP
from tqdm import tqdm

from hmx.data.datasets import index_all


def relabel(a: np.ndarray, m: dict) -> np.ndarray:
    # some M&Ms label files are float64 with values like 1.00000002 -> round before matching
    a = np.rint(a).astype(np.uint8)
    out = np.zeros_like(a, dtype=np.uint8)
    for k, v in m.items():
        out[a == k] = v
    return out


def piece_of(r) -> str:
    if r.dataset == "acdc":
        return "acdc_test"
    return "mnms_test" if r.split == "test" else "mnms_trainval"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("~/Datasets/kaggle_edes").expanduser())
    args = ap.parse_args()
    idx = index_all()
    idx = idx[idx.complete & ~((idx.dataset == "acdc") & (idx.split == "train"))].copy()
    rows = []
    for _, r in tqdm(idx.iterrows(), total=len(idx)):
        piece = piece_of(r)
        (args.out / piece).mkdir(parents=True, exist_ok=True)
        img = nib.load(r.image_path)
        arr = np.asanyarray(img.dataobj)[..., [r.ed_index, r.es_index]]
        if r.dataset == "acdc":
            gts = [np.asanyarray(nib.load(r[f"{ph}_gt_path"]).dataobj) for ph in ("ed", "es")]
            gt = relabel(np.stack(gts, -1), ACDC_LABEL_MAP)
        else:
            gt4d = np.asanyarray(nib.load(r.ed_gt_path).dataobj)
            gt = relabel(gt4d[..., [r.ed_index, r.es_index]], MNMS_LABEL_MAP)
        hdr = img.header.copy()
        stem = f"{piece}/{r.dataset}__{r.pid}"
        nib.save(nib.Nifti1Image(arr, img.affine, hdr), str(args.out / f"{stem}_img.nii.gz"))
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(gt, img.affine, hdr), str(args.out / f"{stem}_gt.nii.gz"))
        meta = {k: v for k, v in r.items() if not k.endswith("_path") and k != "complete"}
        meta.update(
            orig_ed_index=r.ed_index,
            orig_es_index=r.es_index,
            orig_n_frames=img.shape[3],
            image_rel=f"{stem}_img.nii.gz",
            gt_rel=f"{stem}_gt.nii.gz",
        )
        rows.append(meta)
    import pandas as pd

    pd.DataFrame(rows).to_csv(args.out / "edes_metadata.csv", index=False)
    print(f"exported {len(rows)} cases to {args.out}")


if __name__ == "__main__":
    main()
