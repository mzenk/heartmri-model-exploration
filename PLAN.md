# Plan and status

Living document: goals, decisions (with reasons), what is done, findings so far, next steps.
Deferred ideas live in [BACKLOG.md](BACKLOG.md); setup and layout in [README.md](README.md).
Last updated: 2026-12-14.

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
- Inference, all 50 ACDC test + 320 M&Ms cases at ED and ES:
  - CineMA-ACDC and CineMA-M&Ms, 3 seeds each, GT crop, stored slice order (tag `gt`).
  - nnU-Net-ACDC, full image (tag `full`).
- Evaluation → `outputs/results/{metrics,clinical}.parquet` (per-model cache, `python -m hmx.eval.evaluate`).
- App: filters, ranking by model/structure/phase/metric, mouse-wheel slice browsing, error maps, overlays.

**Running** (Kaggle, commit 7c521aa)
- `cinema-inference-bf`: all 6 CineMA model-seeds in base-first slice order (`--orient header`), GT crop
  and GT-free `iter` crop (tags `gt-bf`, `iter-bf`).
- `nnunet-inference-gtcrop`: nnU-Net on CineMA's 192 mm GT-centred window, pasted back into the full image
  (tag `gt`).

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
- Open question: vendor B is almost entirely apex first, yet CineMA-ACDC does relatively well there, so
  slice order does not explain everything.

**5. Ruled out as causes of the vendor A deficit:**
- Field of view, in-plane spacing, slice thickness, slice count: no meaningful correlation with Dice within
  vendor A (|Spearman| ≤ 0.26).
- In-plane orientation: the RV lies on the same side of the LV in nearly all cases of all groups.
- Resampling to 10 mm slices: pushing the GT through the same round trip costs 0.03 MYO Dice on vendor A
  on average (≈ 0.10 for 8 mm slices, nothing at 9.6 mm), but the CineMA–nnU-Net gap persists at 9.6 mm
  (MYO 0.72 vs 0.83).

## Next steps

1. **Evaluate the running jobs** and compare four protocols: CineMA stored order vs base first; CineMA GT
   crop vs `iter` crop; nnU-Net full image vs GT crop. Questions: how much of the vendor A gap does the
   slice-order fix close? How much of CineMA's advantage on vendors B–D is the GT crop?
2. **Vendor B:** why does CineMA cope with apex-first Philips data? Check the base-first results there.
3. **Statistics:** per-subgroup bootstrap CIs (case-level resampling); regression on per-case Dice
   (`dice ~ model × vendor + pathology + age_bin + sex + phase + slice_order`, cluster by case). Pool small
   pathologies (AHS, IHD, LVNC) into "other / unseen".
4. **Clinical metrics:** EDV, ESV, EF (LV, RV) and LV mass vs GT, Bland–Altman.
5. **Failure detection:** encoder-embedding distance to the ACDC distribution (kNN, Mahalanobis), seed
   disagreement, mean entropy; evaluate with Spearman vs Dice, AUROC for Dice < threshold, AURC. Needs ACDC
   **train** embeddings as the reference distribution: not on Kaggle (only ACDC test was exported), but
   100 cases × 2 frames run locally on CPU in ~20 min per seed.
6. **Features:** UMAP of embeddings coloured by vendor/pathology; linear probe for vendor.
7. **Report** in `reports/`, stating the GT-crop protocol and the slice-order sensitivity prominently.
