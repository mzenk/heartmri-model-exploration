"""Compute metrics for all predictions under <out>/predictions and write tidy tables.

  <out>/results/metrics.parquet   one row per model x crop x case x phase x structure (+ case metadata, stats)
  <out>/results/clinical.parquet  one row per model x crop x case: EDV/ESV/EF (LV, RV), LV mass, pred vs GT

Raw per-(model, crop) results are cached in <out>/results/cache/ and recomputed only when that model's
predictions are newer than its cache file (or with --force).

Usage: python -m hmx.eval.evaluate --out outputs [--workers 4] [--force]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from hmx.data.datasets import index_all, load_gt, load_paths, read_nifti_grid
from hmx.eval.metrics import MYO_DENSITY, ejection_fraction, structure_metrics

META_COLS = [
    "case_id",
    "dataset",
    "pid",
    "split",
    "pathology",
    "vendor",
    "vendor_name",
    "centre",
    "age",
    "sex",
    "height",
    "weight",
]


def _model_seed(model: str) -> tuple[str, int | None]:
    # cinema_acdc_s0 -> ("cinema_acdc", 0)
    if "_s" in model and model.rsplit("_s", 1)[1].isdigit():
        base, s = model.rsplit("_s", 1)
        return base, int(s)
    return model, None


def eval_case(task: tuple[dict, list[tuple[str, str, Path]]]) -> tuple[list[dict], list[dict]]:
    row, preds = task
    gt = load_gt(row)
    rows, clin = [], []
    for model, crop, pdir in preds:
        base, seed = _model_seed(model)
        key = {"model": model, "model_base": base, "seed": seed, "crop": crop, "case_id": row["case_id"]}
        vols = {}
        for ph in ("ed", "es"):
            pred = read_nifti_grid(pdir / f"{row['pid']}_{ph}.nii.gz", np.uint8)
            pred.CopyInformation(gt[ph])
            for m in structure_metrics(pred, gt[ph]):
                rows.append({**key, "phase": ph, **m})
                vols[(m["structure"], ph)] = (m["vol_pred_ml"], m["vol_gt_ml"])
        c = dict(key)
        for src, i in (("pred", 0), ("gt", 1)):
            for s in ("LV", "RV"):
                edv, esv = vols[(s, "ed")][i], vols[(s, "es")][i]
                c[f"{s.lower()}_edv_{src}"], c[f"{s.lower()}_esv_{src}"] = edv, esv
                c[f"{s.lower()}_ef_{src}"] = ejection_fraction(edv, esv)
            c[f"lv_mass_{src}"] = vols[("MYO", "ed")][i] * MYO_DENSITY
        clin.append(c)
    return rows, clin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--paths", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="recompute all metrics, ignoring the cache")
    args = ap.parse_args()
    out = Path(args.out)

    idx = index_all(load_paths(Path(args.paths)) if args.paths else None).set_index("case_id", drop=False)
    cache = out / "results" / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    # group prediction dirs by (model, crop); skip groups whose cache is newer than all their predictions
    groups: dict[tuple[str, str], list[Path]] = {}
    for pdir in sorted((out / "predictions").glob("*/*/*")):
        groups.setdefault(tuple(pdir.parts[-3:-1]), []).append(pdir)
    tasks: dict[str, list] = {}
    stale = []
    for (model, crop), pdirs in groups.items():
        files = [f for d in pdirs for f in d.glob("*_es.nii.gz")]
        cm = cache / f"{model}__{crop}__metrics.parquet"
        if not args.force and cm.exists() and cm.stat().st_mtime > max(f.stat().st_mtime for f in files):
            continue
        stale.append((model, crop))
        for f in files:
            pid = f.name.removesuffix("_es.nii.gz")
            tasks.setdefault(f"{f.parent.name}/{pid}", []).append((model, crop, f.parent))
    print(
        f"evaluating {stale or 'nothing'} ({len(tasks)} cases); cached: {sorted(set(groups) - set(stale))}",
        flush=True,
    )
    work = [(idx.loc[cid].to_dict(), preds) for cid, preds in tasks.items()]
    rows, clin = [], []
    if work:
        with ProcessPoolExecutor(args.workers) as ex:
            for r, c in tqdm(ex.map(eval_case, work, chunksize=2), total=len(work)):
                rows += r
                clin += c
    new_m, new_c = pd.DataFrame(rows), pd.DataFrame(clin)
    for model, crop in stale:
        pd.DataFrame(new_m[(new_m.model == model) & (new_m.crop == crop)]).to_parquet(
            cache / f"{model}__{crop}__metrics.parquet", index=False
        )
        pd.DataFrame(new_c[(new_c.model == model) & (new_c.crop == crop)]).to_parquet(
            cache / f"{model}__{crop}__clinical.parquet", index=False
        )
    keys = [f"{m}__{c}" for m, c in groups]
    raw_m = pd.concat([pd.read_parquet(cache / f"{k}__metrics.parquet") for k in keys], ignore_index=True)
    # storage-order slice-position columns from older caches (replaced by hmx.eval.slices)
    raw_m = raw_m.drop(columns=[c for c in raw_m.columns if c.startswith("dice_end_") or c == "dice_mid"])
    raw_c = pd.concat([pd.read_parquet(cache / f"{k}__clinical.parquet") for k in keys], ignore_index=True)

    meta = idx[META_COLS].reset_index(drop=True)
    metrics = raw_m.merge(meta, on="case_id", how="left")
    clinical = raw_c.merge(meta, on="case_id", how="left")

    # attach per-phase uncertainty stats from inference records
    recs = [json.loads(line) for p in (out / "records").glob("*__shard*.jsonl") for line in p.open()]
    if recs:
        rec = pd.DataFrame(recs).drop_duplicates(["model", "crop", "case_id", "phase"], keep="last")
        stat_cols = [c for c in rec.columns if c.startswith(("entropy", "soft_hard"))]
        metrics = metrics.merge(
            rec[["model", "crop", "case_id", "phase", *stat_cols]],
            on=["model", "crop", "case_id", "phase"],
            how="left",
        )
    res = out / "results"
    metrics.to_parquet(res / "metrics.parquet", index=False)
    clinical.to_parquet(res / "clinical.parquet", index=False)
    print(metrics.groupby(["model", "crop", "dataset", "structure"])["dice"].mean().unstack().round(3))
    print(f"wrote {len(metrics)} metric rows, {len(clinical)} clinical rows to {res}")


if __name__ == "__main__":
    main()
