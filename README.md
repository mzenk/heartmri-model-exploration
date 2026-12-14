# heartmri-model-exploration

Lightweight experiments on the cardiac cine-MRI foundation model [CineMA](https://github.com/mathpluscode/CineMA). They need little or no GPU training:

- **Robustness:** how well segmentation models trained on ACDC transfer to M&Ms, broken down by vendor, centre, pathology, age and sex.
- **Baselines:** CineMA finetuned on ACDC, CineMA finetuned on M&Ms as an in-domain upper bound, and nnU-Net (official v1 ACDC weights).
- **Failure detection:** do embedding distance, seed disagreement or predictive entropy flag poor segmentations?
- **Explorer app:** a Streamlit app to browse studies by subgroup or performance, view cine frames with GT and predicted overlays, and compare models.

Plan, decisions, status and findings so far: [PLAN.md](PLAN.md). Deferred ideas: [BACKLOG.md](BACKLOG.md).

## Setup

```bash
uv sync                    # Python 3.11, CPU PyTorch, cinema from GitHub
uv run pytest -q tests     # needs the datasets, see configs/paths.yaml
uv run pre-commit install  # ruff lint + format and basic hygiene checks on every commit
```

Datasets (not included): [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/) and [M&Ms](https://www.ub.edu/mnms/). Set their locations in `configs/paths.yaml`.

## Layout

| Path | Contents |
|---|---|
| `src/hmx/data` | ACDC / M&Ms indexing and loading (labels in CineMA convention RV=1, MYO=2, LV=3), model-space preprocessing |
| `src/hmx/models/cinema.py` | CineMA SAX segmentation adapter; crop modes `gt` (CineMA protocol), `iter` (GT-free) |
| `src/hmx/eval` | batch inference (`run_inference`), metrics, evaluation tables (`evaluate`) |
| `app/streamlit_app.py` | explorer app: `uv run streamlit run app/streamlit_app.py -- --out outputs` |
| `kaggle/build_kernel.py` | builds Kaggle GPU kernels for CineMA and nnU-Net v1 inference |
| `scripts/` | CPU benchmark, compact ED/ES export for upload |

## Note on CineMA's evaluation protocol

CineMA's preprocessing crops each image to 192×192 mm **around the ground-truth LV centre** at end-diastole. That uses label information at test time. The ACDC-finetuned model is also sensitive to off-centre hearts. This repo evaluates both the original protocol (`--crops gt`) and a GT-free iterative re-centring crop (`--crops iter`).

## Licences

Code: MIT. ACDC data is CC BY-NC-SA 4.0. The nnU-Net ACDC weights (Zenodo 4003545) are CC BY-NC 4.0.
