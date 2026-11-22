"""Compute metrics for all predictions under <out>/predictions and write tidy tables.

  <out>/results/metrics.parquet   one row per model x crop x case x phase x structure (+ case metadata, stats)
  <out>/results/clinical.parquet  one row per model x crop x case: EDV/ESV/EF (LV, RV), LV mass, pred vs GT

Usage: python -m hmx.eval.evaluate --out outputs [--workers 4]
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
from hmx.eval.metrics import MYO_DENSITY, ejection_fraction, slice_position_dice, structure_metrics

META_COLS = ["case_id", "dataset", "pid", "split", "pathology", "vendor", "vendor_name", "centre", "age", "sex",
             "height", "weight"]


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
                pos = slice_position_dice(pred, gt[ph], {"RV": 1, "MYO": 2, "LV": 3}[m["structure"]])
                rows.append({**key, "phase": ph, **m, **{f"dice_{k}": v for k, v in pos.items()}})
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
    args = ap.parse_args()
    out = Path(args.out)

    idx = index_all(load_paths(Path(args.paths)) if args.paths else None).set_index("case_id", drop=False)
    # collect available predictions per case
    tasks: dict[str, list] = {}
    for pdir in sorted((out / "predictions").glob("*/*/*")):
        model, crop, dataset = pdir.parts[-3:]
        for f in pdir.glob("*_es.nii.gz"):
            pid = f.name.removesuffix("_es.nii.gz")
            tasks.setdefault(f"{dataset}/{pid}", []).append((model, crop, pdir))
    work = [(idx.loc[cid].to_dict(), preds) for cid, preds in tasks.items()]
    rows, clin = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for r, c in tqdm(ex.map(eval_case, work, chunksize=2), total=len(work)):
            rows += r
            clin += c
    meta = idx[META_COLS].reset_index(drop=True)
    metrics = pd.DataFrame(rows).merge(meta, on="case_id", how="left")
    clinical = pd.DataFrame(clin).merge(meta, on="case_id", how="left")

    # attach per-phase uncertainty stats from inference records
    recs = [json.loads(line) for p in (out / "records").glob("*__shard*.jsonl") for line in p.open()]
    if recs:
        rec = pd.DataFrame(recs).drop_duplicates(["model", "crop", "case_id", "phase"], keep="last")
        stat_cols = [c for c in rec.columns if c.startswith(("entropy", "soft_hard"))]
        metrics = metrics.merge(rec[["model", "crop", "case_id", "phase", *stat_cols]],
                                on=["model", "crop", "case_id", "phase"], how="left")
    res = out / "results"
    res.mkdir(parents=True, exist_ok=True)
    metrics.to_parquet(res / "metrics.parquet", index=False)
    clinical.to_parquet(res / "clinical.parquet", index=False)
    print(metrics.groupby(["model", "crop", "dataset", "structure"])["dice"].mean().unstack().round(3))
    print(f"wrote {len(metrics)} metric rows, {len(clinical)} clinical rows to {res}")


if __name__ == "__main__":
    main()
