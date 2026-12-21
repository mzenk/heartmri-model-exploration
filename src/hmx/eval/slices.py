"""Per-slice metrics along the apex-base axis for all predictions under <out>/predictions.

  <out>/results/slices.parquet  one row per model x crop x case x phase x structure x slice (+ case metadata)

For each structure and phase, slices are placed on a normalised apex->base axis over that structure's own
GT extent: p = 0 at the most apical GT slice, p = 1 at the most basal one. Bins: "below_apex" (p < 0),
"Q1".."Q4" (apex -> base quarters of the GT extent), "above_base" (p > 1). Outside the GT extent Dice is
undefined; use `pred_ml` (predicted volume on that slice) or `pred_ml > 0` instead.

Apex-base direction (`base_first`, source in `base_first_src`): from the NIfTI header where it carries the
patient orientation (all M&Ms; matches the GT-derived order in 320/320 cases, see hmx.data.orientation),
else from the GT (ACDC): the heart cross-section (LV + MYO + RV) is larger at the base, so the mean area at
ED over the first and last third of its extent decides. Area rules alone fail on edge cases: LV area on
dilated LVs whose stack misses the apex (ACDC patient047), total area where the GT RV stops below the base
(M&Ms D3O9U9, L1Q9V8).

Usage: python -m hmx.eval.slices --out outputs [--workers 4] [--force]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

from hmx.data.datasets import index_all, load_gt, load_paths, read_nifti_grid
from hmx.data.orientation import slices_run_toward_apex
from hmx.eval.evaluate import _model_seed
from hmx.eval.metrics import STRUCTURES

META_COLS = ["case_id", "dataset", "split", "pathology", "vendor"]
BINS = ["below_apex", "Q1", "Q2", "Q3", "Q4", "above_base"]


def _arr(img: sitk.Image) -> np.ndarray:
    return np.transpose(sitk.GetArrayFromImage(img))  # (x, y, z)


def base_first_from_gt(heart_ed: np.ndarray) -> bool | None:
    """True if slice index increases from base to apex: mean heart area (any label) over the first third of
    its extent is larger than over the last third. None if the heart covers fewer than 2 slices."""
    area = heart_ed.sum((0, 1)).astype(float)
    zs = np.nonzero(area)[0]
    if len(zs) < 2:
        return None
    k = max(len(zs) // 3, 1)
    return bool(area[zs[:k]].mean() > area[zs[-k:]].mean())


def position_bins(z: np.ndarray, gt_zs: np.ndarray, base_first: bool) -> tuple[np.ndarray, np.ndarray]:
    """Normalised apex->base position p and bin label for slices z, given a structure's GT slices."""
    lo, hi = gt_zs.min(), gt_zs.max()
    if hi == lo:  # single-slice structure: inside slice in the middle, outside slices by side, p undefined
        toward_apex = (z - lo) * (1 if base_first else -1) > 0
        labels = np.where(z == lo, "Q2", np.where(toward_apex, "below_apex", "above_base"))
        return np.where(z == lo, 0.5, np.nan), labels
    apex, base = (hi, lo) if base_first else (lo, hi)
    p = (z - apex) / (base - apex)
    labels = np.array(BINS[1:5], dtype=object)[np.clip(np.floor(p * 4), 0, 3).astype(int)]
    labels[p < 0] = "below_apex"
    labels[p > 1] = "above_base"
    return p, labels


def slice_rows(task: tuple[dict, list[tuple[str, str, Path]]]) -> list[dict]:
    row, preds = task
    gt = load_gt(row)
    g = {ph: _arr(gt[ph]) for ph in ("ed", "es")}
    sx, sy, sz = gt["ed"].GetSpacing()
    vox_ml = sx * sy * sz / 1000.0
    bf_hdr = slices_run_toward_apex(nib.load(row["image_path"]).affine)
    bf, bf_src = (bf_hdr, "header") if bf_hdr is not None else (base_first_from_gt(g["ed"] > 0), "gt_area")
    out = []
    if bf is None:
        return out
    for model, crop, pdir in preds:
        base, seed = _model_seed(model)
        key = {"model": model, "model_base": base, "seed": seed, "crop": crop, "case_id": row["case_id"]}
        for ph in ("ed", "es"):
            p_arr = _arr(read_nifti_grid(pdir / f"{row['pid']}_{ph}.nii.gz", np.uint8))
            for s, v in STRUCTURES.items():
                gm, pm = g[ph] == v, p_arr == v
                ga, pa, ta = gm.sum((0, 1)), pm.sum((0, 1)), (gm & pm).sum((0, 1))
                gt_zs = np.nonzero(ga)[0]
                if not len(gt_zs):
                    continue
                z = np.arange(gm.shape[2])
                pos, labels = position_bins(z, gt_zs, bf)
                denom = ga + pa
                d = np.where(denom > 0, 2 * ta / np.maximum(denom, 1), np.nan)
                for k in z:
                    out.append({
                        **key, "phase": ph, "structure": s, "z": int(k), "n_gt_slices": len(gt_zs),
                        "p": float(pos[k]), "bin": labels[k], "gt_ml": float(ga[k] * vox_ml),
                        "pred_ml": float(pa[k] * vox_ml), "tp_ml": float(ta[k] * vox_ml), "dice": float(d[k]),
                        "base_first": bf, "base_first_src": bf_src,
                    })  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--paths", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="recompute all, ignoring the cache")
    args = ap.parse_args()
    out = Path(args.out)
    idx = index_all(load_paths(Path(args.paths)) if args.paths else None).set_index("case_id", drop=False)
    cache = out / "results" / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    groups: dict[tuple[str, str], list[Path]] = {}
    for pdir in sorted((out / "predictions").glob("*/*/*")):
        groups.setdefault(tuple(pdir.parts[-3:-1]), []).append(pdir)
    tasks: dict[str, list] = {}
    stale = []
    for (model, crop), pdirs in groups.items():
        files = [f for d in pdirs for f in d.glob("*_es.nii.gz")]
        cp = cache / f"{model}__{crop}__slices.parquet"
        if not args.force and cp.exists() and cp.stat().st_mtime > max(f.stat().st_mtime for f in files):
            continue
        stale.append((model, crop))
        for f in files:
            cid = f"{f.parent.name}/{f.name.removesuffix('_es.nii.gz')}"
            tasks.setdefault(cid, []).append((model, crop, f.parent))
    print(f"slices for {len(stale)} stale (model, crop) groups, {len(tasks)} cases", flush=True)
    rows = []
    if tasks:
        work = [(idx.loc[cid].to_dict(), preds) for cid, preds in tasks.items()]
        with ProcessPoolExecutor(args.workers) as ex:
            for r in tqdm(ex.map(slice_rows, work, chunksize=2), total=len(work), mininterval=30):
                rows += r
    new = pd.DataFrame(rows)
    for model, crop in stale:
        sel = new[(new.model == model) & (new.crop == crop)]
        sel.to_parquet(cache / f"{model}__{crop}__slices.parquet", index=False)
    parts = [pd.read_parquet(cache / f"{m}__{c}__slices.parquet") for m, c in groups]
    meta = idx[META_COLS].reset_index(drop=True)
    df = pd.concat(parts, ignore_index=True).merge(meta, on="case_id", how="left")
    df["bin"] = pd.Categorical(df["bin"], BINS, ordered=True)
    df.to_parquet(out / "results" / "slices.parquet", index=False)
    print(f"wrote {len(df)} slice rows to {out / 'results' / 'slices.parquet'}")


if __name__ == "__main__":
    main()
