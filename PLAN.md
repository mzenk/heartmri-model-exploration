# Plan and status

Living document: goals, decisions (with reasons), what is done, findings so far, next steps.
Deferred ideas live in [BACKLOG.md](BACKLOG.md); setup and layout in [README.md](README.md).
Last updated: 2026-12-21.

## Goal

Analyse properties of the cardiac cine-MRI foundation model [CineMA](https://github.com/mathpluscode/CineMA)
with lightweight experiments that need little or no GPU training. Experiment package 1:

1. **Explorer app** to browse studies by subgroup or segmentation performance, view frames with GT and
   predicted overlays, and compare models.
2. **Robustness:** how well do segmentation models trained on ACDC transfer to M&Ms, by vendor, centre,
   pathology, age and sex?
3. **Baselines:** CineMA finetuned on ACDC (primary), nnU-Net trained on ACDC, CineMA finetuned on M&Ms
   (in-domain upper bound).
4. **Failure detection:** do embedding distance, seed disagreement or predictive entropy flag poor
   segmentations?
5. **Report** with plots and descriptions (`reports/`).

## Data and models

| | Details |
|---|---|
| ACDC | 100 train / 50 test, Siemens only, stored base first. Only the 50 test cases are evaluated (CineMA-ACDC and nnU-Net were trained on the train set). |
| M&Ms | 320 labelled subjects (train 150 / val 34 / test 136). Vendors A Siemens 95, B Philips 125, C GE 50, D Canon 50. Vendor and centre are confounded: A = centre 1, B = centres 2+3, C = centre 4, D = centre 5. All 320 are out-of-distribution for ACDC models. |
| CineMA | ConvUNetR SAX segmentation, finetuned checkpoints from HF `mathpluscode/CineMA`: `acdc_sax` and `mnms_sax`, 3 seeds each (`_s0/_s1/_s2`). |
| nnU-Net | v1 `Task027_ACDC` weights (Zenodo 4003545, CC BY-NC): 2d + 3d_fullres ensemble, 5 folds, TTA, postprocessing; trained on all 100 ACDC train cases. No training needed. |

Labels use the CineMA/ACDC convention RV=1, MYO=2, LV=3 (M&Ms is relabelled at load time).

## Decisions

| Decision | Reason |
|---|---|
| Inference on Kaggle GPUs (T4), one-off, outputs saved and reused; evaluation, app and analysis locally on CPU | Local CPU needs ~5 s per CineMA forward pass (~8 h for the full job); the local AMD RX 580 has no ROCm support. |
| Upload only ED/ES frames (compact export, 1.1 GB, private Kaggle dataset) | Full cine (16 GB) was too slow to upload and overflowed /tmp. Only ED/ES have GT. Full-cine segmentation is deferred (BACKLOG). |
| Kaggle kernels install `hmx` from this public repo at a pinned commit | Every Kaggle run is traceable to a commit; no opaque code payloads. Builder refuses dirty or unpushed `src/`. |
| nnU-Net from public weights instead of training | Official ACDC weights exist; avoids GPU training. |
| First runs use CineMA's own protocol: crop 192 mm around the **GT** LV centre at ED | Reproduces the paper's setting quickly. This is label leakage, not mentioned in the CineMA paper, and favours CineMA over nnU-Net (full image). The report must say so. GT-free (`iter`) and like-for-like (nnU-Net on the GT crop) runs follow. |
| GT-free crop = iterative re-centring (`iter`) | The 2-pass sliding-window crop failed: the model hallucinates LVs off-centre (positional prior). Iterative re-centring converges in ~2 iterations and matched the GT crop on a small CPU benchmark. |
| Metrics on the native image grid (predictions mapped back with nearest neighbour) | Clinically meaningful; includes the resampling round-trip loss (measured, see findings). |
| CineMA-M&Ms compared only on the M&Ms **test** split | It was trained on M&Ms train/val. |
| Seeds averaged per case before aggregating | Report seed mean; seed spread is used for failure detection. |
| Streamlit app | Fast to build; enough for local exploration. |

## Status

**Done**
- Repo, data loaders, preprocessing, metrics (Dice, HD95, slice-position Dice, volumes, EF, LV mass), tests,
  pre-commit (ruff).
- Kaggle pipeline (`kaggle/build_kernel.py`), compact export (`scripts/export_edes.py`).
- Inference, all 50 ACDC test + 320 M&Ms cases at ED and ES (model[crop tag]):
  - CineMA-ACDC and CineMA-M&Ms, 3 seeds each: GT crop in stored slice order (`gt`); GT crop and GT-free
    crop in base-first order (`gt-bf`, `iter-bf`; Kaggle commit 7c521aa).
  - nnU-Net-ACDC: full image (`full`) and CineMA's 192 mm GT-centred window, pasted back (`gt`).
- Evaluation → `outputs/results/{metrics,clinical}.parquet` (`python -m hmx.eval.evaluate`, ~3 min for all
  models after the HD95 speed-up) and per-slice metrics → `outputs/results/slices.parquet`
  (`python -m hmx.eval.slices`, ~1.5 min). Both cache per model and crop.
- App: filters, ranking by model/structure/phase/metric, mouse-wheel slice browsing, error maps, overlays.

Slice-position analyses use `slices.parquet` (apex/base-aware).

## Findings so far

Dice, seed-averaged. Preliminary: no confidence intervals yet.

**1. In-domain (ACDC test), mean over ED and ES:**

| Model | LV | MYO | RV |
|---|---|---|---|
| CineMA-ACDC (GT crop) | 0.93 | 0.88 | 0.91 |
| nnU-Net-ACDC (full image) | 0.95 | 0.91 | 0.93 |

nnU-Net is slightly better in-domain even though CineMA gets the GT-centred crop.

**2. Transfer to the M&Ms test split:**

| Phase | Model | LV | MYO | RV |
|---|---|---|---|---|
| ED | CineMA-ACDC | 0.90 | 0.78 | 0.82 |
| ED | nnU-Net-ACDC | 0.85 | 0.64 | 0.79 |
| ED | CineMA-M&Ms (upper bound) | 0.93 | 0.82 | 0.90 |
| ES | CineMA-ACDC | 0.80 | 0.82 | 0.74 |
| ES | nnU-Net-ACDC | 0.78 | 0.73 | 0.73 |
| ES | CineMA-M&Ms (upper bound) | 0.88 | 0.85 | 0.85 |

- The transfer gap is largest at ES (LV, RV). CineMA-ACDC overestimates LV volume at ES by 13–27% (median)
  for vendors A–C.

**3. By vendor (M&Ms test split, mean over ED and ES):**

| Vendor | Structure | CineMA-ACDC | nnU-Net-ACDC | CineMA-M&Ms |
|---|---|---|---|---|
| A (Siemens) | LV / MYO / RV | 0.83 / 0.68 / 0.73 | 0.91 / 0.80 / 0.87 | 0.92 / 0.81 / 0.86 |
| B (Philips) | LV / MYO / RV | 0.84 / 0.82 / 0.77 | 0.73 / 0.59 / 0.66 | 0.91 / 0.86 / 0.88 |
| C (GE) | LV / MYO / RV | 0.83 / 0.81 / 0.80 | 0.81 / 0.67 / 0.79 | 0.89 / 0.82 / 0.86 |
| D (Canon) | LV / MYO / RV | 0.87 / 0.81 / 0.79 | 0.86 / 0.75 / 0.79 | 0.90 / 0.83 / 0.88 |

- On non-Siemens vendors CineMA-ACDC is far more robust than nnU-Net. nnU-Net fails (Dice < 0.5) on
  vendor B MYO in 35% of case-phases, CineMA at most 7% for any vendor and structure. Caveat: part of this
  may be CineMA's GT crop; the nnU-Net GT-crop run will tell.
- On Siemens (vendor A, same vendor as ACDC) the picture flips: nnU-Net nearly reaches the in-domain upper
  bound, CineMA-ACDC is far behind. So vendor A's low CineMA Dice is not an annotation issue.
- By pathology (CineMA-ACDC, all M&Ms): HCM and ARV transfer worst (RV ≈ 0.71), DCM and HHD best.

**4. CineMA has a slice-order prior (main finding so far).**
- ACDC is stored base first (149/150). In M&Ms the share stored **apex** first is A 81%, B 99%, C 46%,
  D 42%.
- Within every vendor, CineMA-ACDC is worse on apex-first volumes (RV: A 0.69 vs 0.82, C 0.73 vs 0.86,
  D 0.68 vs 0.86). nnU-Net shows no consistent effect (it is trained with mirroring augmentation).
- Causal test: flipping 10 apex-first vendor A cases to base first improved every case (mean over ED/ES:
  LV 0.79 → 0.84, MYO 0.70 → 0.76, RV 0.72 → 0.86).
- The stored order can be read GT-free from the NIfTI affine (long axis points left/anterior/inferior); it
  matches the GT-derived order in 320/320 labelled M&Ms cases. ACDC headers carry no orientation, so ACDC
  is kept as stored. Implemented as `--orient header` (`src/hmx/data/orientation.py`).
- Full re-run in base-first order (`gt-bf`) confirms it on all vendors, including vendor B, whose
  apparently decent score had hidden the same deficit. M&Ms test, mean over ED and ES, stored → base first:

  | Vendor | LV | MYO | RV |
  |---|---|---|---|
  | A | 0.83 → 0.87 | 0.68 → 0.73 | 0.73 → 0.83 |
  | B | 0.84 → 0.90 | 0.82 → 0.85 | 0.77 → 0.87 |
  | C | 0.83 → 0.88 | 0.81 → 0.83 | 0.80 → 0.86 |
  | D | 0.87 → 0.90 | 0.81 → 0.83 | 0.79 → 0.87 |

  By phase, RV goes from 0.82 to 0.90 (ED) and 0.74 to 0.83 (ES); LV at ES from 0.80 to 0.86. CineMA-ACDC
  then comes within 0.01–0.03 of the in-domain CineMA-M&Ms upper bound, and no structure fails (Dice < 0.5)
  in more than 1% of case-phases. ACDC (not flipped) and CineMA-M&Ms (trained on both orders) are unchanged.
- What remains: vendor A MYO (CineMA-ACDC 0.73 vs nnU-Net 0.80 and CineMA-M&Ms 0.80).

**6. CineMA's GT-centred crop makes no practical difference.** The GT-free iterative crop (`iter-bf`)
matches the GT crop (`gt-bf`) to within 0.001 Dice for every model, vendor and structure. Its centres differ
from the GT ones by a median of 1.3 mm (max 6.8 mm), negligible against a 192 mm window. The label leakage
is a protocol flaw worth reporting, but it does not inflate CineMA's results.

**7. nnU-Net on CineMA's crop (`nnunet_acdc[gt]`): field of view matters, both ways.**
- It removes nnU-Net's vendor B failures (MYO Dice < 0.5 in 35% → 4% of case-phases; LV 0.73 → 0.90), so
  those came from structures outside the heart region in the wide field of view.
- But it hurts elsewhere: vendor A MYO 0.80 → 0.65 (21% failures), ACDC test MYO 0.91 → 0.84. nnU-Net was
  trained on full images, and a crop changes its input (field of view, per-image intensity normalisation),
  so this is not a clean like-for-like comparison either. Fair comparison: CineMA `iter-bf` vs nnU-Net
  `full`, both GT-free.

**8. Where along the apex-base axis errors happen** (`slices.parquet`, per-slice Dice within each
structure's own GT extent, quarters Q1 apex → Q4 base; test splits):
- The apical quarter is the weakest for every model and structure; RV Q1 is the worst bin overall (ACDC:
  0.64–0.80, M&Ms: 0.59–0.74 for the GT-free / base-first protocols).
- The slice-order prior hits the apex hardest: CineMA-ACDC M&Ms RV Q1 0.48 (stored) → 0.74 (base first),
  LV Q1 0.74 → 0.82; mid-ventricular quarters change by ≤ 0.06.
- nnU-Net (full) on M&Ms is lower in *all* quarters (MYO 0.63–0.71), consistent with failures that are not
  position-specific.
- Beyond the GT extent, over-extension at the **base** dominates: on the slice just above the GT base,
  models predict LV/MYO in 31–62% of M&Ms case-phases (CineMA-ACDC `gt-bf` 51%, ~6 ml; CineMA-M&Ms 31%,
  ~3 ml), RV in 19–40% (stored-order CineMA-ACDC: 72%, ~9.5 ml). Below the apex: 12–29%, < 1 ml.
- Even in-domain on ACDC, 34–42% of case-phases have LV/MYO predicted above the GT base: the basal cut-off
  is ambiguous. Models also over-extend beyond the *other* dataset's base in both directions (CineMA-M&Ms on
  ACDC: 51–58%), so this looks like a protocol/appearance mismatch at the base, not one dataset annotating
  "more basal" than the other.
- Some M&Ms annotations stop the RV several slices below the LV base (e.g. D3O9U9, L1Q9V8), which is the
  RV ambiguity at the base in the labels themselves.

**5. Ruled out as causes of the vendor A deficit:**
- Field of view, in-plane spacing, slice thickness, slice count: no meaningful correlation with Dice within
  vendor A (|Spearman| ≤ 0.26).
- In-plane orientation: the RV lies on the same side of the LV in nearly all cases of all groups.
- Resampling to 10 mm slices: pushing the GT through the same round trip costs 0.03 MYO Dice on vendor A
  on average (≈ 0.10 for 8 mm slices, nothing at 9.6 mm), but the CineMA–nnU-Net gap persists at 9.6 mm
  (MYO 0.72 vs 0.83).

**9. Report tables (steps 1–4, `reports/results.md` from `reports/make_report.py`; primary GT-free protocols):**
- Subgroups: CineMA-ACDC is lowest on vendor A for all structures (regression on 320 M&Ms cases: B/C/D
  +0.03–0.09 Dice vs A, all significant); nnU-Net-ACDC has the opposite pattern (B worst, −0.15 to −0.23).
  Pathology and sex effects are small for CineMA (|β| ≤ 0.04); age −0.003 to −0.006 Dice per decade.
- Slice position: Q1 (apex) is the worst quarter for every model and structure. On M&Ms the
  above-base slice gets a prediction in 50% (LV/MYO) and 39% (RV) of case-phases for CineMA-ACDC
  (stored order: 72–79%), with ~4–6 ml per slice; inside the extent the area error is near 0 except
  RV Q4 (−1.6 ml, under-segmentation at the base).
- Clinical (M&Ms test): LVEF bias −0.2% (LoA ±11) for CineMA-ACDC vs +0.7% (±10) nnU-Net; LV mass bias
  +12 g for both CineMA models vs +3 g for nnU-Net (but nnU-Net LoA twice as wide).
- Vendor A MYO: over-segmentation dominates (median MYO volume +15%, FP 31% vs FN 22% of GT volume),
  worst at the apex (Q1 Dice 0.60 vs 0.77–0.81 for B–D). Worst cases show a too-thick, outward epicardial
  contour. The resampling round trip of the GT has zero median volume bias, so it is not the cause.

## Next steps

Steps 1–4 (slice-position figures, vendor A MYO, statistics, clinical metrics) are done: see finding 9
and `reports/results.md`. Discuss them before continuing.

5. **Failure detection:** encoder-embedding distance to the ACDC distribution (kNN, Mahalanobis), seed
   disagreement, mean entropy; evaluate with Spearman vs Dice, AUROC for Dice < threshold, AURC. Needs ACDC
   **train** embeddings as the reference distribution: not on Kaggle (only ACDC test was exported), but
   100 cases × 2 frames run locally on CPU in ~20 min per seed.
6. **Features:** UMAP of embeddings coloured by vendor/pathology; linear probe for vendor.
7. **Report** in `reports/`, stating the GT-crop protocol and the slice-order sensitivity prominently.
   Primary comparison: CineMA `iter-bf` vs nnU-Net `full` (both GT-free), CineMA-M&Ms `iter-bf` as upper
   bound; the other protocols as ablations.
