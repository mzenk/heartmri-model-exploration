"""Cine MRI explorer: browse cases by subgroup / performance, view cine + segmentations, compare models.

uv run streamlit run app/streamlit_app.py -- --out outputs
"""

from __future__ import annotations

import argparse
import io
import re
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import streamlit as st
from slice_viewer import Panel, png_data_url, slice_viewer  # app/ is on sys.path under `streamlit run`

from hmx.data.datasets import index_all, load_gt, read_nifti_grid

COLORS = {1: (108, 142, 191), 2: (214, 182, 86), 3: (130, 179, 102)}  # RV, MYO, LV (CineMA colours)
NAMES = {1: "RV", 2: "MYO", 3: "LV"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    args, _ = ap.parse_known_args()
    return args


# ---------------------------------------------------------------------------------------------- data access
@st.cache_data
def load_index() -> pd.DataFrame:
    return index_all().set_index("case_id", drop=False)


@st.cache_data
def load_metrics(out: str) -> pd.DataFrame:
    p = Path(out) / "results" / "metrics.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


@st.cache_data(max_entries=4)
def load_image(path: str) -> np.ndarray:
    import SimpleITK as sitk

    return np.transpose(sitk.GetArrayFromImage(read_nifti_grid(path)))  # (x, y, z, t)


@st.cache_data(max_entries=8)
def load_label(path: str) -> np.ndarray | None:
    import SimpleITK as sitk

    if not Path(path).exists():
        return None
    return np.transpose(sitk.GetArrayFromImage(read_nifti_grid(path, np.uint8)))


@st.cache_data(max_entries=4)
def load_gt_arrays(case_id: str) -> dict[str, np.ndarray]:
    import SimpleITK as sitk

    row = load_index().loc[case_id]
    return {k: np.transpose(sitk.GetArrayFromImage(v)) for k, v in load_gt(row).items()}


def available_preds(out: Path) -> list[tuple[str, str]]:
    return sorted({(p.parts[-2], p.parts[-1]) for p in (out / "predictions").glob("*/*")})


def pred_path(out: Path, model: str, crop: str, case_id: str, kind: str) -> str:
    dataset, pid = case_id.split("/")
    return str(out / "predictions" / model / crop / dataset / f"{pid}_{kind}.nii.gz")


CROP_PREFERENCE = ["gt-bf", "gt", "full"]  # most relevant first; other crops rank after these


def default_models(preds: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """One (model, crop) per base model (name without `_s<seed>`): preferred crop, then lowest seed."""

    def rank(mc: tuple[str, str]) -> tuple[int, int]:
        seed = re.search(r"_s(\d+)$", mc[0])
        crop = CROP_PREFERENCE.index(mc[1]) if mc[1] in CROP_PREFERENCE else len(CROP_PREFERENCE)
        return crop, int(seed.group(1)) if seed else 0

    best: dict[str, tuple[str, str]] = {}
    for mc in sorted(preds, key=rank):
        best.setdefault(re.sub(r"_s\d+$", "", mc[0]), mc)
    return sorted(best.values())


# ---------------------------------------------------------------------------------------------- rendering
def window(img2d: np.ndarray, lo: float, hi: float) -> np.ndarray:
    x = np.clip((img2d - lo) / max(hi - lo, 1e-6), 0, 1)
    return (x * 255).astype(np.uint8)


def overlay(gray: np.ndarray, lab: np.ndarray | None, alpha: float, contour: bool = False) -> np.ndarray:
    rgb = np.repeat(gray[..., None], 3, -1).astype(np.float32)
    if lab is not None:
        for v, c in COLORS.items():
            m = lab == v
            if contour:
                from scipy.ndimage import binary_erosion

                m = m & ~binary_erosion(m)
                rgb[m] = c
            else:
                rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(c)
    return rgb.astype(np.uint8).transpose(1, 0, 2)  # (y, x, 3) for display


def error_map(gray: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    rgb = np.repeat(gray[..., None], 3, -1).astype(np.float32) * 0.6
    fp = (pred > 0) & (pred != gt)
    fn = (gt > 0) & (pred != gt)
    rgb[fn] = (230, 60, 60)  # missed / wrong class at GT location
    rgb[fp & (gt == 0)] = (60, 140, 230)  # false positive on background
    return rgb.astype(np.uint8).transpose(1, 0, 2)


def slice_dice(pred: np.ndarray, gt: np.ndarray) -> str:
    """Per-structure Dice of one 2D slice ('–' where the structure is absent in both)."""
    parts = []
    for v in (3, 2, 1):  # LV, MYO, RV
        p, g = pred == v, gt == v
        denom = p.sum() + g.sum()
        parts.append(f"{NAMES[v]} {2 * (p & g).sum() / denom:.2f}" if denom else f"{NAMES[v]} –")
    return "slice: " + " · ".join(parts)


@st.cache_data(max_entries=16, show_spinner=False)
def render_panels(
    out: str,
    case_id: str,
    t: int,
    shown: tuple[tuple[str, str], ...],
    alpha: float,
    contour: bool,
    show_err: bool,
) -> list[Panel]:
    """All slices of frame t for Image, GT and each model, as PNG data URLs (captions without metrics)."""
    row = load_index().loc[case_id]
    img = load_image(row.image_path)
    gt = load_gt_arrays(case_id)
    n_z = img.shape[2]
    ed, es = int(row.ed_index), int(row.es_index)
    phase_key = "ed" if t == ed else "es" if t == es else None
    grays = []
    for z in range(n_z):  # window per slice over all frames, as before
        lo, hi = np.percentile(img[..., z, :], [1, 99.5])
        grays.append(window(img[..., z, t], lo, hi))
    gt_lab = gt[phase_key] if phase_key else None

    def panel(title: str, imgs: list[np.ndarray], scaps: list[str] | None = None) -> Panel:
        return {
            "title": title,
            "images": [png_data_url(x) for x in imgs],
            "slice_captions": scaps,
            "caption": "",
        }

    panels = [panel("Image", [overlay(g, None, 0) for g in grays])]
    if gt_lab is None:
        panels.append(panel("GT: n/a for this frame", [overlay(g, None, 0) for g in grays]))
    else:
        panels.append(panel("GT", [overlay(g, gt_lab[..., z], alpha, contour) for z, g in enumerate(grays)]))
    for m, c in shown:
        title = f"{m} [{c}]"
        lab = load_label(pred_path(Path(out), m, c, case_id, phase_key)) if phase_key else None
        if lab is None:  # fall back to the cine prediction
            cine = load_label(pred_path(Path(out), m, c, case_id, "cine"))
            lab = cine[..., t] if cine is not None else None
        if lab is None:
            panels.append(panel(f"{title}: n/a for this frame", [overlay(g, None, 0) for g in grays]))
            continue
        scaps = [slice_dice(lab[..., z], gt_lab[..., z]) for z in range(n_z)] if gt_lab is not None else None
        if show_err and gt_lab is not None:
            imgs = [error_map(g, lab[..., z], gt_lab[..., z]) for z, g in enumerate(grays)]
            panels.append(panel(f"{title} errors", imgs, scaps))
        else:
            panels.append(
                panel(title, [overlay(g, lab[..., z], alpha, contour) for z, g in enumerate(grays)], scaps)
            )
    return panels


def to_gif(frames: list[np.ndarray], fps: int) -> bytes:
    buf = io.BytesIO()
    imageio.mimsave(buf, frames, format="GIF", duration=1000 / fps, loop=0)
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------- app
def main() -> None:
    st.set_page_config(page_title="Cine MRI explorer", layout="wide")
    out = Path(parse_args().out)
    idx = load_index()
    metrics = load_metrics(str(out))
    preds = available_preds(out)

    # ---------------- sidebar: filters
    sb = st.sidebar
    sb.header("Filters")
    datasets = sb.multiselect("Dataset", sorted(idx.dataset.unique()), default=sorted(idx.dataset.unique()))
    sel = idx[idx.dataset.isin(datasets) & idx.complete]
    for col in ("split", "vendor", "pathology", "sex"):
        vals = sorted(v for v in sel[col].dropna().unique())
        if vals:
            chosen = sb.multiselect(col.capitalize(), vals, default=vals)
            sel = sel[sel[col].isin(chosen) | sel[col].isna()]
    ages = sel.age.dropna()
    if len(ages) and ages.min() < ages.max():  # a slider needs min < max
        lo, hi = sb.slider("Age", int(ages.min()), int(ages.max()), (int(ages.min()), int(ages.max())))
        sel = sel[sel.age.isna() | sel.age.between(lo, hi)]

    sb.header("Models")
    labels = [f"{m} [{c}]" for m, c in preds]
    default = [f"{m} [{c}]" for m, c in default_models(preds)]
    shown = sb.multiselect("Show predictions of", labels, default=default)
    shown = [preds[labels.index(s)] for s in shown]

    # ---------------- case table with performance
    st.subheader(f"Cases ({len(sel)})")
    table = sel[["case_id", "dataset", "split", "vendor", "pathology", "sex", "age"]].reset_index(drop=True)
    if not metrics.empty and shown:
        rank_model = st.selectbox("Rank by model", [f"{m} [{c}]" for m, c in shown])
        m_name, m_crop = shown[[f"{m} [{c}]" for m, c in shown].index(rank_model)]
        c1, c2, c3, c4, c5 = st.columns([2, 2, 2, 1, 1], vertical_alignment="bottom")
        structure = c1.selectbox("Structure", ["mean", "LV", "MYO", "RV"])
        phase = c2.selectbox("Phase", ["both", "ed", "es"])
        metric = c3.selectbox("Metric", ["dice", "hd95"])
        mm = metrics[(metrics.model == m_name) & (metrics.crop == m_crop)]
        if phase != "both":
            mm = mm[mm.phase == phase]
        if structure != "mean":
            mm = mm[mm.structure == structure]
        per_case = mm.groupby("case_id")[metric].mean().rename(metric)
        unc = (
            mm.groupby("case_id")["entropy_mean_fg"].mean().rename("entropy_fg")
            if "entropy_mean_fg" in mm
            else None
        )
        table = table.join(per_case, on="case_id")
        if unc is not None:
            table = table.join(unc, on="case_id")
        table = table.sort_values(metric, ascending=(metric == "dice"), na_position="last")
        vals = table[metric].dropna()
        if len(vals):  # defaults: full range of the current values (rounded outwards); NaN rows stay visible
            digits, step = (3, 0.01) if metric == "dice" else (1, 1.0)
            vmin = float(np.floor(vals.min() * 10**digits) / 10**digits)
            vmax = float(np.ceil(vals.max() * 10**digits) / 10**digits)
            fmt, rk = (
                f"%.{digits}f",
                f"{metric}_{vmin}_{vmax}",
            )  # new defaults whenever the value range changes
            lo = c4.number_input(f"{metric} min", value=vmin, step=step, format=fmt, key=f"rng_lo_{rk}")
            hi = c5.number_input(f"{metric} max", value=vmax, step=step, format=fmt, key=f"rng_hi_{rk}")
            table = table[table[metric].isna() | table[metric].between(lo, hi)]
    st.dataframe(table, hide_index=True, width="stretch", height=260)
    if table.empty:
        return
    case_id = st.selectbox("Case", table.case_id.tolist())
    viewer(out, case_id, tuple(shown), metrics)


@st.fragment
def viewer(out: Path, case_id: str, shown: tuple[tuple[str, str], ...], metrics: pd.DataFrame) -> None:
    """Slice viewer + cine playback; a fragment, so syncing the scrolled slice reruns only this part."""
    row = load_index().loc[case_id]
    img = load_image(row.image_path)
    n_z, n_t = img.shape[2], img.shape[3]
    ed, es = int(row.ed_index), int(row.es_index)
    st.subheader(
        f"{case_id} — {row.pathology}, vendor {row.vendor}, ED={ed} ES={es}, {n_t} frames, {n_z} slices"
    )

    c2, c3, c4 = st.columns([4, 1, 1])
    t_mode = c2.radio("Frame", ["ED", "ES", "any"], horizontal=True)
    t = ed if t_mode == "ED" else es if t_mode == "ES" else c2.slider("t", 0, n_t - 1, ed)
    alpha = c3.slider("Opacity", 0.0, 1.0, 0.45)
    contour = c4.checkbox("Contours")
    show_err = c4.checkbox("Error map")

    phase_key = "ed" if t == ed else "es" if t == es else None
    panels = [p.copy() for p in render_panels(str(out), case_id, t, shown, alpha, contour, show_err)]
    if not metrics.empty and phase_key:  # case-level metrics below each model panel
        for p, (m, c) in zip(panels[2:], shown, strict=True):
            r = metrics[
                (metrics.model == m)
                & (metrics.crop == c)
                & (metrics.case_id == case_id)
                & (metrics.phase == phase_key)
            ]
            p["caption"] = (
                "case: " + " · ".join(f"{s.structure} {s.dice:.3f}" for s in r.itertuples()) if len(r) else ""
            )
    z = slice_viewer(panels, n_z=n_z, key=f"slices_{case_id}")

    # ---------------- cine playback
    cine_box = st.expander(
        "Cine playback (current slice)", expanded=False, key="cine_open", on_change="rerun"
    )
    if not cine_box.open:  # only build the GIF while the expander is open
        return
    with cine_box:
        lo, hi = np.percentile(img[..., z, :], [1, 99.5])
        src = st.selectbox("Overlay", ["none"] + [f"{m} [{c}]" for m, c in shown])
        fps = st.slider("fps", 2, 30, 12)
        cine = None
        if src != "none":
            m, c = shown[[f"{m} [{c}]" for m, c in shown].index(src)]
            cine = load_label(pred_path(out, m, c, case_id, "cine"))
            if cine is None:
                st.info("No cine prediction for this model (run inference with --cine).")
        frames = [
            overlay(window(img[..., z, k], lo, hi), None if cine is None else cine[..., z, k], alpha, contour)
            for k in range(n_t)
        ]
        st.image(to_gif(frames, fps), caption=f"slice {z}, {n_t} frames")
        if cine is not None:
            vols = {NAMES[v]: (cine == v).reshape(-1, n_t).sum(0) for v in (1, 3)}
            st.line_chart(pd.DataFrame(vols), x_label="frame", y_label="voxels (∝ volume)")


if __name__ == "__main__":
    main()
