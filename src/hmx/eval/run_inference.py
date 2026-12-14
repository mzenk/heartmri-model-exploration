"""Batch inference: models x cases -> native-space masks, uncertainty stats and encoder embeddings.

Runs unchanged locally (CPU) or on Kaggle (GPU). Loops over cases in the outer loop so each study is loaded
and preprocessed once and shared by all checkpoints. Resumable (skips finished case x model x crop) and
shardable (`--shard i/n`) so long jobs can be split across sessions.

Outputs under --out:
  predictions/<model>/<crop>/<dataset>/<pid>_{ed,es}.nii.gz      uint8, CineMA labels (RV=1, MYO=2, LV=3)
  predictions/<model>/<crop>/<dataset>/<pid>_cine.nii.gz         uint8 4D, only with --cine (for --cine-crop)
  records/<model>__<crop>__<shard>.jsonl                         per case x phase: crop centre, stats, timing
  embeddings/<model>__<crop>/<dataset>_<pid>.npz                 ed/es embeddings (+ per-frame if --cine)

Crop modes: "gt" = CineMA's protocol (crop centred on the GT LV at ED; uses label information!),
"iter" = GT-free iterative re-centring. See hmx.models.cinema.

--orient header: volumes whose header says they are stored apex first are flipped to base first (CineMA's
training order) before inference, and the predictions are flipped back. Outputs are tagged "<crop>-bf".

Example:
  python -m hmx.eval.run_inference --models cinema_acdc cinema_mnms --seeds 0 1 2 \
      --datasets acdc mnms --crops gt --cine --out outputs
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk  # noqa: N813
import torch
from tqdm import tqdm

from hmx.data.datasets import index_all, load_case, load_paths, save_label_nifti
from hmx.data.orientation import flip_slices, needs_flip
from hmx.models.cinema import CinemaSegmenter


def to_arr(img: sitk.Image) -> np.ndarray:
    return np.transpose(sitk.GetArrayFromImage(img))


def select_cases(args) -> pd.DataFrame:
    idx = index_all(load_paths(Path(args.paths)) if args.paths else None)
    idx = idx[idx.complete & idx.dataset.isin(args.datasets)]
    if args.splits:
        idx = idx[idx.split.isin(args.splits)]
    # ACDC train cases were used to finetune cinema_acdc; keep them only if explicitly requested
    if not args.include_acdc_train:
        idx = idx[~((idx.dataset == "acdc") & (idx.split == "train"))]
    if args.limit:
        idx = idx.groupby("dataset", group_keys=False).head(args.limit)
    i, n = map(int, args.shard.split("/"))
    return idx.iloc[i::n]


class Job:
    """Output bookkeeping for one (model, crop) pair."""

    def __init__(
        self, seg: CinemaSegmenter, crop: str, out: Path, shard_tag: str, cine: bool, orient: str = "asis"
    ):
        self.seg, self.crop, self.out, self.cine, self.orient = seg, crop, out, cine, orient
        self.tag = crop if orient == "asis" else f"{crop}-bf"  # output crop tag
        self.rec_path = out / "records" / f"{seg.name}__{self.tag}__{shard_tag}.jsonl"
        self.rec_path.parent.mkdir(parents=True, exist_ok=True)

    def pred_dir(self, row) -> Path:
        return self.out / "predictions" / self.seg.name / self.tag / row.dataset

    def emb_path(self, row) -> Path:
        return self.out / "embeddings" / f"{self.seg.name}__{self.tag}" / f"{row.dataset}_{row.pid}.npz"

    def done(self, row) -> bool:
        ok = self.emb_path(row).exists() and (self.pred_dir(row) / f"{row.pid}_es.nii.gz").exists()
        return ok and (not self.cine or (self.pred_dir(row) / f"{row.pid}_cine.nii.gz").exists())

    def run(self, row, case, frames_all: list[sitk.Image] | None, batch_size: int) -> None:
        t0 = time.time()
        flip = self.orient == "header" and needs_flip(case.affine)
        fz = flip_slices if flip else (lambda img: img)
        frames = {"ed": fz(case.frame(case.ed_index)), "es": fz(case.frame(case.es_index))}
        gt_ed = case.gt.get("ed")
        # one crop centre per study, determined at ED (as in CineMA preprocessing)
        center = self.seg.crop_center(frames["ed"], self.crop, None if gt_ed is None else fz(gt_ed))
        t_center = time.time() - t0
        preds = dict(zip(("ed", "es"), self.seg.predict_many(list(frames.values()), center), strict=True))
        pdir = self.pred_dir(row)
        emb, recs = {}, []
        for ph, p in preds.items():
            save_label_nifti(to_arr(fz(p.label)), case.affine, pdir / f"{row.pid}_{ph}.nii.gz")
            emb[ph] = p.embedding
            recs.append(
                {
                    "model": self.seg.name,
                    "crop": self.tag,
                    "flipped": flip,
                    "case_id": row.case_id,
                    "dataset": row.dataset,
                    "pid": row.pid,
                    "phase": ph,
                    "crop_center": None if center is None else list(center),
                    "t_center_s": t_center,
                    **p.stats,
                }
            )
        if self.cine and frames_all is not None:
            cine = self.seg.predict_many([fz(f) for f in frames_all], center, batch_size=batch_size)
            save_label_nifti(
                np.stack([to_arr(fz(p.label)) for p in cine], axis=-1),
                case.affine,
                pdir / f"{row.pid}_cine.nii.gz",
            )
            emb["cine"] = np.stack([p.embedding for p in cine])
            for r in recs:
                r["cine_entropy_mean_fg"] = [p.stats["entropy_mean_fg"] for p in cine]
        ep = self.emb_path(row)
        ep.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ep, **emb)
        dt = time.time() - t0
        with self.rec_path.open("a") as f:
            for r in recs:
                f.write(json.dumps({**r, "t_total_s": dt}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["cinema_acdc"], help="cinema_<trained_on>")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--datasets", nargs="+", default=["acdc", "mnms"])
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--include-acdc-train", action="store_true")
    ap.add_argument("--crops", nargs="+", default=["gt"], choices=["gt", "iter", "2pass", "center"])
    ap.add_argument(
        "--orient",
        choices=["asis", "header"],
        default="asis",
        help="header: flip apex-first volumes to base first (outputs tagged <crop>-bf)",
    )
    ap.add_argument("--cine", action="store_true", help="also segment every frame (only for --cine-crop)")
    ap.add_argument("--cine-crop", default="gt")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="max cases per dataset (debug)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--paths", default=None, help="paths.yaml (default: configs/paths.yaml)")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    cases = select_cases(args)
    out = Path(args.out)
    shard_tag = "shard" + args.shard.replace("/", "of")
    segs = [
        CinemaSegmenter(m.removeprefix("cinema_"), seed=s, device=args.device)
        for m in args.models
        for s in args.seeds
    ]
    jobs = [
        Job(seg, crop, out, shard_tag, cine=args.cine and crop == args.cine_crop, orient=args.orient)
        for seg in segs
        for crop in args.crops
    ]
    print(f"{len(cases)} cases x {len(jobs)} jobs on {segs[0].device}", flush=True)
    t_start = time.time()
    n_err = 0
    for k, (_, row) in enumerate(tqdm(cases.iterrows(), total=len(cases), mininterval=30)):
        todo = [j for j in jobs if not j.done(row)]
        if not todo:
            continue
        try:
            case = load_case(row)
            frames_all = [case.frame(t) for t in range(case.n_frames)] if any(j.cine for j in todo) else None
            for j in todo:
                j.run(row, case, frames_all, args.batch_size)
        except Exception as e:  # keep going; failures are listed in errors.jsonl
            with (out / "records" / f"errors__{shard_tag}.jsonl").open("a") as f:
                f.write(json.dumps({"case_id": row.case_id, "error": repr(e)}) + "\n")
            print(f"ERROR {row.case_id}: {e!r}", flush=True)
            n_err += 1
            if n_err == k + 1 >= 5:  # systematic failure (environment / code), not a bad case: stop early
                raise RuntimeError(f"first {n_err} cases all failed; last error: {e!r}") from e
        if k % 20 == 0:
            print(f"[{k + 1}/{len(cases)}] {time.time() - t_start:.0f}s elapsed", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
