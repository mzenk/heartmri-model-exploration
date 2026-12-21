"""Generate reports/results.md + figures from outputs/results/*.parquet (steps 1-4 of PLAN.md).

  uv run python reports/make_report.py [--out outputs]

Sections: overall + ablations, subgroups (bootstrap CIs, regression), slice position, clinical agreement
(Bland-Altman), vendor A myocardium. Figures with patient images go to reports/figures/cases/ (git-ignored).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import statsmodels.formula.api as smf

from hmx.analysis.stats import bland_altman, mean_ci
from hmx.data.datasets import index_all, load_case, read_nifti_grid

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"

# primary protocols (both GT-free) + upper bound; colours fixed per entity (validated categorical palette)
PRIMARY = {
    "CineMA-ACDC": ("cinema_acdc", "iter-bf"),
    "nnU-Net-ACDC": ("nnunet_acdc", "full"),
    "CineMA-M&Ms": ("cinema_mnms", "iter-bf"),
}
STORED = {"CineMA-ACDC, stored order": ("cinema_acdc", "gt")}
ABLATIONS = {
    "CineMA-ACDC · GT crop · stored order": ("cinema_acdc", "gt"),
    "CineMA-ACDC · GT crop · base first": ("cinema_acdc", "gt-bf"),
    "CineMA-ACDC · GT-free · base first": ("cinema_acdc", "iter-bf"),
    "nnU-Net-ACDC · full image": ("nnunet_acdc", "full"),
    "nnU-Net-ACDC · GT crop": ("nnunet_acdc", "gt"),
    "CineMA-M&Ms · GT crop · stored order": ("cinema_mnms", "gt"),
    "CineMA-M&Ms · GT-free · base first": ("cinema_mnms", "iter-bf"),
}
COLORS = {"CineMA-ACDC": "#257de0", "nnU-Net-ACDC": "#f47230", "CineMA-M&Ms": "#00b894",
          "CineMA-ACDC, stored order": "#f2a600"}  # fmt: skip
STRUCTS = ["LV", "MYO", "RV"]
RARE = {"AHS", "IHD", "LVNC"}
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
    "lines.linewidth": 1.5, "lines.markersize": 5,
})  # fmt: skip


# ------------------------------------------------------------------------------------------- data
def label_protocols(df: pd.DataFrame, protos: dict[str, tuple[str, str]]) -> pd.DataFrame:
    parts = [df[(df.model_base == m) & (df.crop == c)].assign(proto=name) for name, (m, c) in protos.items()]
    return pd.concat(parts, ignore_index=True)


def cohort(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if name == "ACDC test":
        return df[df.dataset == "acdc"]
    if name == "M&Ms test":
        return df[(df.dataset == "mnms") & (df.split == "test")]
    if name == "M&Ms all":  # all labelled M&Ms: out of distribution for ACDC-trained models only
        return df[(df.dataset == "mnms") & ~df.proto.str.startswith("CineMA-M&Ms")]
    raise ValueError(name)


def load(out: Path) -> dict[str, pd.DataFrame]:
    res = out / "results"
    m = pd.read_parquet(res / "metrics.parquet")
    keys = ["model_base", "crop", "case_id", "phase", "structure"]
    meta = ["dataset", "split", "vendor", "pathology", "age", "sex"]
    # seed mean per case (CineMA has 3 seeds; nnU-Net one ensemble)
    cm = m.groupby(keys, dropna=False).agg(dice=("dice", "mean"), hd95=("hd95", "mean"),
                                           vol_pred=("vol_pred_ml", "mean"), vol_gt=("vol_gt_ml", "first"),
                                           **{c: (c, "first") for c in meta}).reset_index()  # fmt: skip
    cm["path_grp"] = cm.pathology.where(~cm.pathology.isin(RARE), "Rare (AHS/IHD/LVNC)")
    cl = pd.read_parquet(res / "clinical.parquet")
    vcols = [c for c in cl.columns if c.endswith(("_edv_pred", "_esv_pred", "_mass_pred"))]
    gcols = [c for c in cl.columns if c.endswith("_gt")]
    cl = (
        cl.groupby(["model_base", "crop", "case_id"])
        .agg(**{c: (c, "mean") for c in vcols}, **{c: (c, "first") for c in gcols + meta})
        .reset_index()
    )
    for s in ("lv", "rv"):  # EF from seed-averaged volumes
        cl[f"{s}_ef_pred"] = 100 * (cl[f"{s}_edv_pred"] - cl[f"{s}_esv_pred"]) / cl[f"{s}_edv_pred"]
    sl = pd.read_parquet(res / "slices.parquet")
    return {"cm": cm, "cl": cl, "sl": sl}


# ------------------------------------------------------------------------------------------- helpers
def fmt_ci(r) -> str:
    return f"{r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"


def _flat(ix: pd.Index) -> pd.Index:
    if isinstance(ix, pd.MultiIndex):
        return pd.Index([" · ".join(str(x).upper() if x in ("ed", "es") else str(x) for x in t) for t in ix])
    return ix


def md_table(df: pd.DataFrame, index: bool = True) -> str:
    df = df.copy()
    df.index, df.columns = _flat(df.index), _flat(df.columns)
    return df.to_markdown(index=index) + "\n"


def save(fig, name: str) -> str:
    path = FIG / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{name}"


# ------------------------------------------------------------------------------------------- sections
def section_overall(cm: pd.DataFrame) -> str:
    out = ["## 1. Overall performance\n",
           "Mean Dice [95% bootstrap CI over cases], seeds averaged per case. Primary protocols are GT-free: "
           "CineMA with iterative re-centring in base-first slice order, nnU-Net on the full image. "
           "CineMA-M&Ms is the in-domain upper bound (M&Ms test only).\n"]  # fmt: skip
    d = label_protocols(cm, PRIMARY)
    for coh in ["ACDC test", "M&Ms test", "M&Ms all"]:
        c = cohort(d, coh)
        r = mean_ci(c, ["proto", "phase", "structure"], "dice")
        r["v"] = r.apply(fmt_ci, axis=1)
        t = r.pivot_table(index=["phase", "proto"], columns="structure", values="v", aggfunc="first")[STRUCTS]
        n = c.case_id.nunique()
        out += [f"\n**{coh}** (n = {n} cases)\n\n", md_table(t)]
        h = c.groupby(["proto", "phase", "structure"]).hd95.median().unstack("structure")[STRUCTS].round(1)
        out += ["\nMedian HD95 (mm):\n\n", md_table(h)]
    # ablations
    a = label_protocols(cm, ABLATIONS)
    rows = []
    for coh in ["ACDC test", "M&Ms test"]:
        c = cohort(a, coh) if coh != "M&Ms all" else a
        g = c.groupby(["proto", "structure", "case_id"]).dice.mean().groupby(["proto", "structure"]).mean()
        rows.append(g.unstack("structure")[STRUCTS].round(3).add_prefix(f"{coh} · "))
    t = pd.concat(rows, axis=1).reindex(list(ABLATIONS))
    mn = a[a.dataset == "mnms"]
    fail = (
        mn.assign(f=mn.dice < 0.5).groupby(["proto", "structure"]).f.mean().unstack()[STRUCTS] * 100
    ).round(1)
    t = t.join(fail.add_prefix("M&Ms all · % fail · ").reindex(list(ABLATIONS)))
    out += ["\n### Ablations\n\n",
            "Mean Dice over ED and ES (per case, then over cases). `% fail`: share of case-phases with "
            "Dice < 0.5 on all 320 M&Ms cases (in-distribution for CineMA-M&Ms on train/val).\n\n",
            md_table(t)]  # fmt: skip
    return "".join(out)


def forest(ax, r: pd.DataFrame, cats: list[tuple[str, str]], protos: list[str]) -> None:
    """Dot + CI per (group, level) row, one dot per protocol, offset vertically."""
    ys = {c: i for i, c in enumerate(cats)}
    off = np.linspace(-0.22, 0.22, len(protos))
    for k, p in enumerate(protos):
        q = r[r.proto == p]
        for _, row in q.iterrows():
            y = ys[(row.group, row.level)] + off[k]
            ax.plot([row.lo, row.hi], [y, y], color=COLORS[p], lw=1.5, solid_capstyle="round")
            ax.plot(row["mean"], y, "o", color=COLORS[p], mec="white", mew=1, ms=5, label=p)
    ax.set_yticks(range(len(cats)), [f"{lvl}" for _, lvl in cats])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def section_subgroups(cm: pd.DataFrame) -> str:
    out = ["## 2. Subgroups\n"]
    d = label_protocols(cm, PRIMARY)
    t = cohort(d, "M&Ms test").copy()
    t["age_grp"] = pd.cut(t.age, [0, 45, 60, 120], labels=["<45", "45–59", "≥60"], right=False).astype(str)
    groups = {"Vendor": "vendor", "Pathology": "path_grp", "Sex": "sex", "Age": "age_grp"}
    rs, cats = [], []
    for gname, col in groups.items():
        r = mean_ci(t, ["proto", "structure", col], "dice").rename(columns={col: "level"})
        r["group"] = gname
        rs.append(r)
        lv = ["<45", "45–59", "≥60"] if col == "age_grp" else sorted(t[col].dropna().unique(), key=str)
        cats += [(gname, x) for x in lv]
    r = pd.concat(rs)
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.32 * len(cats) + 1.2), sharey=True)
    protos = list(PRIMARY)
    for ax, s in zip(axes, STRUCTS, strict=True):
        forest(ax, r[r.structure == s], cats, protos)
        ax.set_title(s, color=TEXT, loc="left", fontweight="bold")
        ax.set_xlabel("Dice (mean over ED, ES)")
        b = 0
        for gname in groups:  # group separators
            b += sum(1 for g, _ in cats if g == gname)
            ax.axhline(b - 0.5, color=GRID, lw=0.8)
    h, lab = axes[0].get_legend_handles_labels()
    uniq = dict(zip(lab, h, strict=True))
    fig.legend(uniq.values(), uniq.keys(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    for gname in groups:
        first = next(i for i, (g, _) in enumerate(cats) if g == gname)
        axes[0].annotate(
            gname,
            (0, first),
            xycoords=("axes fraction", "data"),
            xytext=(-62, 0),
            textcoords="offset points",
            fontweight="bold",
            va="center",
            ha="right",
            color=TEXT,
        )
    fig.suptitle("")
    p = save(fig, "subgroups_mnms_test.png")
    n = t.drop_duplicates("case_id").groupby("vendor").size().to_dict()
    out += [
        f"\n![Subgroups]({p})\n\n",
        f"M&Ms test split (n = {t.case_id.nunique()}; vendors {n}), mean Dice over ED and ES with 95% "
        "bootstrap CIs. Groups are small (vendor A 16 cases, ARV 6, rare pathologies 6): read widths.\n\n",
    ]
    r["v"] = r.apply(fmt_ci, axis=1)
    tab = r.pivot_table(index=["group", "level"], columns=["structure", "proto"], values="v", aggfunc="first")
    out += ["<details><summary>Table</summary>\n\n", md_table(tab), "\n</details>\n\n"]

    # regression on all 320 M&Ms cases for the ACDC-trained models
    out += ["### Regression (ACDC-trained models, all 320 M&Ms cases)\n\n",
            "OLS per model and structure on case-phase Dice: `dice ~ vendor (ref A) + pathology (ref NOR) "
            "+ age (per decade) + sex (ref F) + phase (ref ED)`, standard errors clustered by case. "
            "Coefficients are Dice differences [95% CI]; descriptive, not causal (vendor = centre, and "
            "pathology is unevenly spread over vendors).\n\n"]  # fmt: skip
    a = cohort(d, "M&Ms all").copy()
    a["age_dec"] = a.age / 10
    coefs = {}
    for p in ("CineMA-ACDC", "nnU-Net-ACDC"):
        for s in STRUCTS:
            x = a[(a.proto == p) & (a.structure == s)].dropna(subset=["dice"])
            f = smf.ols(
                "dice ~ C(vendor, Treatment('A')) + C(path_grp, Treatment('NOR')) + age_dec"
                " + C(sex, Treatment('F')) + C(phase, Treatment('ed'))",
                data=x,
            )
            fit = f.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x.case_id)[0]})
            ci = fit.conf_int()
            star = np.where(fit.pvalues < 0.05, "*", "")
            coefs[(p, s)] = [f"{b:+.3f} [{lo:+.3f}, {hi:+.3f}]{st}" for b, lo, hi, st in
                             zip(fit.params, ci[0], ci[1], star, strict=True)]  # fmt: skip
            names = fit.params.index
    tab = pd.DataFrame(coefs, index=[n.replace("C(", "").replace(", Treatment('A'))", "").replace(
        ", Treatment('NOR'))", "").replace(", Treatment('F'))", "").replace(", Treatment('ed'))", "")
        for n in names])  # fmt: skip
    out += [md_table(tab), "\n`*` p < 0.05.\n"]
    return "".join(out)


def section_slices(sl: pd.DataFrame) -> str:
    out = ["## 3. Where along the apex-base axis errors happen\n\n",
           "Per-slice metrics on each structure's own GT extent, split into apex→base quarters Q1–Q4, plus the "
           "slice directly beyond the GT extent (below apex / above base). Seeds and slices are averaged per "
           "case, then over cases (95% bootstrap CI over cases).\n"]  # fmt: skip
    protos = {**PRIMARY, **STORED}
    s = label_protocols(sl, protos)
    s = s[s.split == "test"]
    s["cohort"] = np.where(s.dataset == "acdc", "ACDC test", "M&Ms test")
    # adjacent slice beyond the GT extent
    o = s[s.bin.isin(["below_apex", "above_base"])].copy()
    o["dist"] = np.where(o.bin == "above_base", o.p - 1, -o.p)
    k = ["proto", "seed", "case_id", "phase", "structure", "bin"]
    o = o.loc[o.groupby(k, observed=True, dropna=False).dist.idxmin()]
    o["pred_any"] = (o.pred_ml > 0.1).astype(float)
    ins = s[s.bin.isin(["Q1", "Q2", "Q3", "Q4"])].copy()
    both = pd.concat([ins, o])
    both["err_ml"] = both.pred_ml - both.gt_ml
    order = ["below_apex", "Q1", "Q2", "Q3", "Q4", "above_base"]
    xl = ["below\napex", "Q1\napex", "Q2", "Q3", "Q4\nbase", "above\nbase"]
    figs = {}
    for metric, ylabel, bins, fname in [
        ("dice", "per-slice Dice", order[1:5], "slices_dice.png"),
        ("err_ml", "area error per slice, pred − GT (ml)", order, "slices_area_error.png"),
        ("pred_any", "share of case-phases with a prediction\non the slice beyond the GT extent", order[::5],
         "slices_beyond_extent.png"),
    ]:  # fmt: skip
        b = both[both.bin.isin(bins)]
        r = mean_ci(b, ["cohort", "proto", "structure", "bin"], metric)
        fig, axes = plt.subplots(
            2, 3, figsize=(11, 6), sharex=True, sharey="row" if metric != "dice" else False
        )
        for i, coh in enumerate(["ACDC test", "M&Ms test"]):
            for j, st in enumerate(STRUCTS):
                ax = axes[i, j]
                x = np.arange(len(bins))
                for kp, p in enumerate(protos):
                    q = (
                        r[(r.cohort == coh) & (r.proto == p) & (r.structure == st)]
                        .set_index("bin")
                        .reindex(bins)
                    )
                    if q["mean"].isna().all():
                        continue
                    if metric == "pred_any":  # two categories: grouped bars
                        w = 0.18
                        xx = x + (kp - 1.5) * (w + 0.02)
                        ax.bar(xx, q["mean"], w, color=COLORS[p], label=p)
                        ax.errorbar(
                            xx,
                            q["mean"],
                            yerr=[q["mean"] - q.lo, q.hi - q["mean"]],
                            fmt="none",
                            ecolor=TEXT2,
                            elinewidth=0.8,
                            capsize=0,
                        )
                    else:
                        ax.errorbar(
                            x,
                            q["mean"],
                            yerr=[q["mean"] - q.lo, q.hi - q["mean"]],
                            color=COLORS[p],
                            marker="o",
                            ms=5,
                            mec="white",
                            mew=1,
                            capsize=0,
                            label=p,
                        )
                if metric == "err_ml":
                    ax.axhline(0, color=TEXT2, lw=0.8)
                ax.set_xticks(x, [xl[order.index(bb)] for bb in bins])
                ax.set_title(f"{coh} · {st}", loc="left", color=TEXT, fontsize=9)
                if j == 0:
                    ax.set_ylabel(ylabel)
        h, lab = axes[1, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03))
        fig.tight_layout()
        figs[metric] = (save(fig, fname), r)
    out += [f"\n![Per-slice Dice]({figs['dice'][0]})\n\n",
            "On ACDC, CineMA-ACDC and its stored-order variant coincide (ACDC volumes are not flipped).\n\n",
            f"![Area error]({figs['err_ml'][0]})\n\n",
            "Outside the GT extent the area error equals the predicted volume (GT is empty there).\n\n",
            f"![Beyond extent]({figs['pred_any'][0]})\n\n",
            "Share of case-phases where a model predicts > 0.1 ml of the structure on the slice directly beyond "
            "the GT extent (only case-phases whose stack extends beyond the GT).\n\n"]  # fmt: skip
    for metric, title in [
        ("dice", "Per-slice Dice"),
        ("err_ml", "Area error (ml)"),
        ("pred_any", "Beyond extent"),
    ]:
        r = figs[metric][1].copy()
        r["v"] = r["mean"].round(3).astype(str) + " (n=" + r.n.astype(str) + ")"
        tab = r.pivot_table(index=["cohort", "structure", "bin"], columns="proto", values="v", aggfunc="first",
                            observed=True)  # fmt: skip
        out += [f"<details><summary>Table: {title}</summary>\n\n", md_table(tab), "\n</details>\n\n"]
    return "".join(out)


def section_clinical(cl: pd.DataFrame) -> str:
    out = ["## 4. Clinical agreement (Bland–Altman)\n\n",
           "Bias (pred − GT) and 95% limits of agreement; CineMA volumes averaged over seeds, EF from the "
           "averaged volumes. LV mass = MYO volume at ED × 1.05 g/ml.\n\n"]  # fmt: skip
    d = label_protocols(cl, PRIMARY)
    measures = {"LVEDV (ml)": "lv_edv", "LVESV (ml)": "lv_esv", "LVEF (%)": "lv_ef", "RVEDV (ml)": "rv_edv",
                "RVESV (ml)": "rv_esv", "RVEF (%)": "rv_ef", "LV mass (g)": "lv_mass"}  # fmt: skip
    rows = []
    for coh in ["ACDC test", "M&Ms test"]:
        c = cohort(d, coh)
        for p in PRIMARY:
            q = c[c.proto == p]
            for mname, col in measures.items():
                ba = bland_altman(q[f"{col}_pred"], q[f"{col}_gt"])
                rows.append({"cohort": coh, "proto": p, "measure": mname,
                             "v": f"{ba['bias']:+.1f} [{ba['loa_lo']:+.1f}, {ba['loa_hi']:+.1f}]"})  # fmt: skip
    t = pd.DataFrame(rows).pivot_table(
        index=["cohort", "measure"], columns="proto", values="v", aggfunc="first"
    )
    t = t.reindex(columns=list(PRIMARY))
    out += [md_table(t)]
    c = cohort(d, "M&Ms test")
    show = {"LVEF (%)": "lv_ef", "RVEF (%)": "rv_ef", "LV mass (g)": "lv_mass"}
    fig, axes = plt.subplots(3, 3, figsize=(11, 9), sharey="row", sharex="row")
    for i, (mname, col) in enumerate(show.items()):
        for j, p in enumerate(PRIMARY):
            ax = axes[i, j]
            q = c[c.proto == p]
            mean = (q[f"{col}_pred"] + q[f"{col}_gt"]) / 2
            diff = q[f"{col}_pred"] - q[f"{col}_gt"]
            ba = bland_altman(q[f"{col}_pred"], q[f"{col}_gt"])
            ax.scatter(mean, diff, s=14, color=COLORS[p], edgecolor="white", linewidth=0.6, alpha=0.85)
            ax.axhline(0, color=TEXT2, lw=0.8)
            ax.axhline(ba["bias"], color=TEXT, lw=1.2)
            for v in (ba["loa_lo"], ba["loa_hi"]):
                ax.axhline(v, color=TEXT, lw=0.8, ls="--")
            ax.annotate(f"bias {ba['bias']:+.1f}\nLoA [{ba['loa_lo']:+.1f}, {ba['loa_hi']:+.1f}]", (0.02, 0.97),
                        xycoords="axes fraction", va="top", fontsize=8, color=TEXT)  # fmt: skip
            if i == 0:
                ax.set_title(p, loc="left", color=TEXT, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{mname}\npred − GT")
            ax.set_xlabel(f"mean of pred and GT {mname}")
    fig.tight_layout()
    out += [
        f"\n![Bland-Altman]({save(fig, 'bland_altman_mnms_test.png')})\n\n",
        "M&Ms test split. Solid line: bias; dashed: 95% limits of agreement.\n",
    ]
    return "".join(out)


def section_vendor_a(cm: pd.DataFrame, sl: pd.DataFrame, out_dir: Path) -> str:
    out = ["## 5. Vendor A myocardium\n\n",
           "After the slice-order fix, vendor A MYO is the largest remaining gap for CineMA-ACDC. "
           "Decomposition of the MYO error per vendor (M&Ms test): volume bias, and missed (FN) vs extra (FP) "
           "MYO as a share of the GT MYO volume, summed over slices; seeds averaged.\n\n"]  # fmt: skip
    s = label_protocols(sl, PRIMARY)
    s = s[(s.dataset == "mnms") & (s.split == "test") & (s.structure == "MYO")]
    agg = s.groupby(["proto", "seed", "case_id", "phase", "vendor"], dropna=False)[
        ["gt_ml", "pred_ml", "tp_ml"]
    ].sum()
    agg = agg.groupby(["proto", "case_id", "phase", "vendor"]).mean().reset_index()
    agg["vol_bias_%"] = 100 * (agg.pred_ml - agg.gt_ml) / agg.gt_ml
    agg["FN_%"] = 100 * (agg.gt_ml - agg.tp_ml) / agg.gt_ml
    agg["FP_%"] = 100 * (agg.pred_ml - agg.tp_ml) / agg.gt_ml
    t = agg.groupby(["vendor", "proto"])[["vol_bias_%", "FN_%", "FP_%"]].median().round(1).unstack("proto")
    out += ["Median over case-phases:\n\n", md_table(t)]
    # per-quarter MYO Dice by vendor (CineMA-ACDC vs nnU-Net)
    q = s[s.bin.isin(["Q1", "Q2", "Q3", "Q4"])]
    t2 = (q.groupby(["proto", "vendor", "bin", "case_id"], observed=True).dice.mean()
          .groupby(["proto", "vendor", "bin"], observed=True).mean().unstack("bin").round(3))  # fmt: skip
    out += ["\nMYO per-slice Dice by quarter (apex Q1 → base Q4):\n\n", md_table(t2)]
    # worst vendor A cases for CineMA-ACDC (all M&Ms vendor A), image panels -> git-ignored folder
    d = label_protocols(cm, PRIMARY)
    w = d[(d.dataset == "mnms") & (d.vendor == "A") & (d.structure == "MYO") & (d.proto == "CineMA-ACDC")]
    worst = w.groupby("case_id").dice.mean().sort_values().head(4)
    idx = index_all().set_index("case_id", drop=False)
    fig, axes = plt.subplots(len(worst), 4, figsize=(10, 2.6 * len(worst)))
    for i, (cid, dsc) in enumerate(worst.items()):
        row = idx.loc[cid]
        case = load_case(row)
        img = np.transpose(sitk.GetArrayFromImage(case.frame(case.ed_index)))
        gt = np.transpose(sitk.GetArrayFromImage(case.gt["ed"]))
        zs = np.nonzero((gt == 2).any((0, 1)))[0]
        z = zs[len(zs) // 2]
        pid = row.pid
        preds = {"CineMA-ACDC": f"cinema_acdc_s0/iter-bf/mnms/{pid}_ed.nii.gz",
                 "nnU-Net-ACDC": f"nnunet_acdc/full/mnms/{pid}_ed.nii.gz"}  # fmt: skip
        lo, hi = np.percentile(img[..., z], [1, 99.5])
        ys, xs = np.nonzero((gt[..., z] > 0).T)
        pad = 25
        box = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
        panels = [("image", None), ("GT", gt[..., z])]
        for name, rel in preds.items():
            panels.append((name, np.transpose(sitk.GetArrayFromImage(read_nifti_grid(out_dir / "predictions" / rel,
                                                                                     np.uint8)))[..., z]))  # fmt: skip
        for j, (title, lab) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(np.clip((img[..., z].T - lo) / (hi - lo), 0, 1)[box], cmap="gray")
            if lab is not None:
                ax.contour((lab.T == 2)[box], levels=[0.5], colors=["#f2a600"], linewidths=1.2)
                ax.contour((lab.T == 3)[box], levels=[0.5], colors=["#00b894"], linewidths=0.8)
            ax.set_title(
                f"{cid} · MYO Dice {dsc:.2f}" if j == 0 else title, loc="left", fontsize=8, color=TEXT
            )
            ax.axis("off")
    fig.tight_layout()
    p = save(fig, "cases/vendor_a_worst_myo.png")
    out += [f"\nWorst vendor A cases for CineMA-ACDC (ED, mid-ventricular slice; MYO contour yellow, LV aqua; "
            f"seed 0): `reports/{p}` (local only, not committed).\n"]  # fmt: skip
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    out = Path(args.out)
    d = load(out)
    parts = [
        "# Results: ACDC → M&Ms transfer of CineMA vs nnU-Net\n\n",
        "_Generated by `reports/make_report.py` from `outputs/results/*.parquet`; do not edit by hand. "
        "Context, decisions and caveats: [PLAN.md](../PLAN.md)._\n\n",
        "Caveats: metrics on the native image grid; CineMA results are means over 3 seeds; vendor and centre "
        "are confounded in M&Ms (A = centre 1, B = centres 2+3, C = 4, D = 5).\n\n",
        section_overall(d["cm"]),
        section_subgroups(d["cm"]),
        section_slices(d["sl"]),
        section_clinical(d["cl"]),
        section_vendor_a(d["cm"], d["sl"], out),
    ]  # fmt: skip
    (HERE / "results.md").write_text("\n".join(parts))
    print(f"wrote {HERE / 'results.md'}")


if __name__ == "__main__":
    main()
