"""Gate check + CPU timing: CineMA-ACDC on a few ACDC test cases, GT crop vs GT-free 2-pass crop."""

import argparse
import time

import pandas as pd
import torch

from hmx.data.datasets import index_all, load_case
from hmx.eval.metrics import structure_metrics
from hmx.models.cinema import CinemaSegmenter

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--crops", nargs="+", default=["gt", "iter"])
ap.add_argument("--dataset", default="acdc", choices=["acdc", "mnms"])
args = ap.parse_args()
torch.set_num_threads(args.threads)

idx = index_all()
if args.dataset == "acdc":
    rows = idx[(idx.dataset == "acdc") & (idx.split == "test")].head(args.n)
else:  # n cases per vendor
    m = idx[(idx.dataset == "mnms") & idx.complete]
    rows = m.groupby("vendor", group_keys=False).apply(lambda g: g.sample(args.n, random_state=0))
t0 = time.time()
seg = CinemaSegmenter("acdc", seed=0, device="cpu")
print(f"model load {time.time() - t0:.1f}s")

res, times = [], {"load": 0.0, "pass1": 0.0, "pass2": 0.0}
for _, r in rows.iterrows():
    t = time.time()
    case = load_case(r)
    times["load"] += time.time() - t
    for ph in ("ed", "es"):
        frame = case.frame(case.ed_index if ph == "ed" else case.es_index)
        gt = case.gt[ph]
        for mode in args.crops:
            t = time.time()
            c = seg.crop_center(frame, mode, gt)
            if mode != "gt":
                times["pass1"] += time.time() - t
            t = time.time()
            pred = seg.predict(frame, c)
            times["pass2"] += time.time() - t
            for m in structure_metrics(pred.label, gt):
                res.append({"pid": r.pid, "vendor": r.vendor, "phase": ph, "crop": mode, **m})
df = pd.DataFrame(res)
print(df.pivot_table(index=["crop", "phase"], columns="structure", values="dice").round(3))
if args.dataset == "mnms":
    print(df.pivot_table(index=["vendor"], columns=["crop", "structure"], values="dice").round(3))
    low = df[df.dice < 0.5]
    if len(low):
        print("low dice:\n", low[["pid", "vendor", "phase", "crop", "structure", "dice"]])
n_vol = len(rows) * 2
print(
    {k: round(v / n_vol, 2) for k, v in times.items()},
    "s per volume (pass2 counted for both crop modes -> /2)",
)
