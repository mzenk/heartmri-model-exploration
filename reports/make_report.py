"""Generate reports/results.md + figures from outputs/results/*.parquet (steps 1-4 of PLAN.md).

  uv run python reports/make_report.py [--out outputs]

Sections: overall + ablations, subgroups (bootstrap CIs, regression), slice position, clinical agreement
(Bland-Altman), vendor A myocardium, case lists for the app. Figures with patient images go to reports/figures/cases/ (git-ignored).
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
    "nnU-Net-ACDC": ("nnunet_acdc", "full"),
    "CineMA-ACDC": ("cinema_acdc", "iter-bf"),
    "CineMA-M&Ms": ("cinema_mnms", "iter-bf"),
}
# focus: the two ACDC-trained models, compared on all 320 M&Ms cases; CineMA-M&Ms (test split only) where needed
ACDC_TRAINED = {k: v for k, v in PRIMARY.items() if k != "CineMA-M&Ms"}
STORED = {"CineMA-ACDC, stored order": ("cinema_acdc", "gt")}
ABLATIONS = {
    "nnU-Net-ACDC · full image": ("nnunet_acdc", "full"),
    "nnU-Net-ACDC · GT crop": ("nnunet_acdc", "gt"),
    "CineMA-ACDC · GT crop · stored order": ("cinema_acdc", "gt"),
    "CineMA-ACDC · GT crop · base first": ("cinema_acdc", "gt-bf"),
    "CineMA-ACDC · GT-free · base first": ("cinema_acdc", "iter-bf"),
}
COHORTS = ["ACDC test", "M&Ms all"]  # the two rows of every comparison figure
COLORS = {"CineMA-ACDC": "#257de0", "nnU-Net-ACDC": "#f47230", "CineMA-M&Ms": "#00b894",
          "CineMA-ACDC, stored order": "#f2a600"}  # fmt: skip
STRUCTS = ["LV", "MYO", "RV"]
BIN_ORDER = ["below_apex", "Q1", "Q2", "Q3", "Q4", "above_base"]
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
           "nnU-Net on the full image, CineMA with iterative re-centring in base-first slice order.\n"]  # fmt: skip
    for coh, protos in [("ACDC test", ACDC_TRAINED), ("M&Ms all", ACDC_TRAINED), ("M&Ms test", PRIMARY)]:
        c = cohort(label_protocols(cm, protos), coh)
        r = mean_ci(c, ["proto", "phase", "structure"], "dice")
        r["v"] = r.apply(fmt_ci, axis=1)
        t = r.pivot_table(index=["phase", "proto"], columns="structure", values="v", aggfunc="first")[STRUCTS]
        t = t.reindex([(ph, p) for ph in ("ed", "es") for p in protos])
        n = c.case_id.nunique()
        note = {"M&Ms all": " — all labelled M&Ms cases, out of distribution for both models",
                "M&Ms test": " — test split only, with CineMA-M&Ms as the in-domain upper bound"}.get(coh, "")  # fmt: skip
        out += [f"\n**{coh}** (n = {n} cases){note}\n\n", md_table(t)]
        h = c.groupby(["proto", "phase", "structure"]).hd95.median().unstack("structure")[STRUCTS].round(1)
        h = h.reindex([(p, ph) for p in protos for ph in ("ed", "es")])
        out += ["\nMedian HD95 (mm):\n\n", md_table(h)]
    # ablations
    a = label_protocols(cm, ABLATIONS)
    rows = []
    for coh in COHORTS:
        c = cohort(a, coh)
        g = c.groupby(["proto", "structure", "case_id"]).dice.mean().groupby(["proto", "structure"]).mean()
        rows.append(g.unstack("structure")[STRUCTS].round(3).add_prefix(f"{coh} · "))
    t = pd.concat(rows, axis=1).reindex(list(ABLATIONS))
    mn = cohort(a, "M&Ms all")
    fail = (
        mn.assign(f=mn.dice < 0.5).groupby(["proto", "structure"]).f.mean().unstack()[STRUCTS] * 100
    ).round(1)
    t = t.join(fail.add_prefix("M&Ms all · % fail · ").reindex(list(ABLATIONS)))
    # CineMA-M&Ms order sensitivity (one sentence; test split only)
    u = label_protocols(cm, {"stored": ("cinema_mnms", "gt"), "bf": ("cinema_mnms", "iter-bf")})
    u = cohort(u.assign(proto="x" + u.proto), "M&Ms test")
    um = u.groupby(["proto", "structure"]).dice.mean().unstack()[STRUCTS].round(3)
    out += ["\n### Ablations\n\n",
            "Mean Dice over ED and ES (per case, then over cases). `% fail`: share of case-phases with "
            "Dice < 0.5.\n\n", md_table(t),
            "\nFor comparison, CineMA-M&Ms (trained on both slice orders) is insensitive to the order: M&Ms test "
            f"LV/MYO/RV {'/'.join(f'{v:.3f}' for v in um.loc['xstored'])} in stored order vs "
            f"{'/'.join(f'{v:.3f}' for v in um.loc['xbf'])} base first.\n"]  # fmt: skip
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
    d = label_protocols(cm, ACDC_TRAINED)
    t = cohort(d, "M&Ms all").copy()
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
    protos = list(ACDC_TRAINED)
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
    p = save(fig, "subgroups_mnms.png")
    n = t.drop_duplicates("case_id").groupby("vendor").size().to_dict()
    out += [
        f"\n![Subgroups]({p})\n\n",
        f"All labelled M&Ms cases (n = {t.case_id.nunique()}; vendors {n}), mean Dice over ED and ES with 95% "
        "bootstrap CIs over cases. Some groups are small (see the table for n): read the CI widths.\n\n",
    ]
    r["v"] = r.apply(fmt_ci, axis=1)
    tab = r.pivot_table(index=["group", "level"], columns=["structure", "proto"], values="v", aggfunc="first")
    nn = r.drop_duplicates(["group", "level"]).set_index(["group", "level"]).n
    tab[("n", "cases")] = nn.reindex(tab.index).to_numpy()
    out += ["<details><summary>Table</summary>\n\n", md_table(tab), "\n</details>\n\n"]

    # regression on all 320 M&Ms cases for the ACDC-trained models
    a = cohort(d, "M&Ms all").copy()
    a["age_dec"] = a.age / 10
    coefs, vend = {}, []
    for p in ACDC_TRAINED:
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
            raw = x.groupby(["vendor", "case_id"]).dice.mean().groupby("vendor").mean()
            for v in ("B", "C", "D"):
                vend.append({"proto": p, "structure": s, "vendor": v, "raw": raw[v] - raw["A"],
                             "adj": fit.params[f"C(vendor, Treatment('A'))[T.{v}]"]})  # fmt: skip
    vend = pd.DataFrame(vend)
    shift = (vend.adj - vend.raw).abs().max()
    vt = vend.assign(v=vend.apply(lambda r: f"{r.raw:+.3f} / {r.adj:+.3f}", axis=1)).pivot_table(
        index="vendor", columns=["proto", "structure"], values="v", aggfunc="first"
    )
    vt = vt.reindex(columns=[(p, st) for p in ACDC_TRAINED for st in STRUCTS])
    tab = pd.DataFrame(coefs, index=[n.replace("C(", "").replace(", Treatment('A'))", "").replace(
        ", Treatment('NOR'))", "").replace(", Treatment('F'))", "").replace(", Treatment('ed'))", "")
        for n in names])  # fmt: skip
    out += ["### Adjusted vendor effects\n\n",
            "Pathology, age and sex are unevenly spread over vendors, so a regression per model and structure "
            "(all 320 M&Ms cases; vendor + pathology + age + sex + phase, case-clustered SEs) checks whether they "
            f"explain the vendor differences. They do not: adjusting moves no vendor effect by more than "
            f"{shift:.3f} Dice. Vendor stays confounded with centre and scanner settings.\n\n",
            "Dice difference vs vendor A, raw / adjusted:\n\n", md_table(vt),
            "\n<details><summary>Full regression table</summary>\n\n",
            "OLS on case-phase Dice: `dice ~ vendor (ref A) + pathology (ref NOR) + age (per decade) + sex (ref F) "
            "+ phase (ref ED)`; coefficients [95% CI], `*` p < 0.05.\n\n", md_table(tab), "\n</details>\n"]  # fmt: skip
    return "".join(out)


def error_regions(s: pd.DataFrame) -> pd.DataFrame:
    """Share of total FN+FP volume per apex-base region (all slices), per cohort, protocol, structure."""
    e = s.assign(err=(s.gt_ml - s.tp_ml) + (s.pred_ml - s.tp_ml))
    g = e.groupby(["cohort", "proto", "structure", "bin"], observed=True).err.sum()
    share = (100 * g / g.groupby(["cohort", "proto", "structure"]).transform("sum")).round(1)
    t = share.unstack("bin")[BIN_ORDER]
    t.columns = ["below apex", "Q1 apex", "Q2", "Q3", "Q4 base", "above base"]
    per_case = e.groupby(["cohort", "proto", "structure", "seed", "case_id", "phase"], dropna=False).err.sum()
    t["mean FN+FP per case-phase (ml)"] = per_case.groupby(["cohort", "proto", "structure"]).mean().round(1)
    order = [(c, p, st) for c in COHORTS for st in STRUCTS for p in s.proto.unique()]
    return t.reindex([o for o in order if o in t.index]).add_suffix("")


def section_slices(sl: pd.DataFrame) -> str:
    out = ["## 3. Where along the apex-base axis errors happen\n\n",
           "Per-slice metrics on each structure's own GT extent, split into apex→base quarters Q1–Q4, plus the "
           "slice directly beyond the GT extent (below apex / above base). Seeds and slices are averaged per "
           "case, then over cases (95% bootstrap CI over cases).\n"]  # fmt: skip
    protos = {**ACDC_TRAINED, **STORED}
    s = label_protocols(sl, protos)
    s["cohort"] = np.where(s.dataset == "acdc", "ACDC test", "M&Ms all")
    regions = error_regions(s)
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
        fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey="col")
        for i, coh in enumerate(COHORTS):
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
                        w = 0.24
                        xx = x + (kp - (len(protos) - 1) / 2) * (w + 0.02)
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
        fig.legend(h, lab, loc="upper center", ncol=len(protos), bbox_to_anchor=(0.5, 1.03))
        fig.tight_layout()
        figs[metric] = (save(fig, fname), r)
    out += [f"\n![Per-slice Dice]({figs['dice'][0]})\n\n",
            "On ACDC, CineMA-ACDC and its stored-order variant coincide (ACDC volumes are not flipped).\n\n",
            f"![Area error]({figs['err_ml'][0]})\n\n",
            "Outside the GT extent the area error equals the predicted volume (GT is empty there).\n\n",
            f"![Beyond extent]({figs['pred_any'][0]})\n\n",
            "Share of case-phases where a model predicts > 0.1 ml of the structure on the slice directly beyond "
            "the GT extent (only case-phases whose stack extends beyond the GT).\n\n",
            "### Where the error volume is\n\n",
            "Error volume = missed + extra voxels (FN + FP, ml), summed over **all** slices of each region and "
            "over cases; share of the total per model and structure. Predictions beyond the GT extent count "
            "fully as errors here (as they do in the case-level Dice).\n\n", md_table(regions)]  # fmt: skip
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


def section_clinical(cl: pd.DataFrame, sl: pd.DataFrame) -> str:
    out = ["## 4. Clinical agreement (Bland–Altman)\n\n",
           "Bias (pred − GT) and 95% limits of agreement; CineMA volumes averaged over seeds, EF from the "
           "averaged volumes. LV mass = MYO volume at ED × 1.05 g/ml, so its bias is the ED MYO volume "
           "bias × 1.05.\n\n"]  # fmt: skip
    d = label_protocols(cl, ACDC_TRAINED)
    measures = {"LVEDV (ml)": "lv_edv", "LVESV (ml)": "lv_esv", "LVEF (%)": "lv_ef", "RVEDV (ml)": "rv_edv",
                "RVESV (ml)": "rv_esv", "RVEF (%)": "rv_ef", "LV mass (g)": "lv_mass"}  # fmt: skip
    rows = []
    for coh in COHORTS:
        c = cohort(d, coh)
        for p in ACDC_TRAINED:
            q = c[c.proto == p]
            for mname, col in measures.items():
                ba = bland_altman(q[f"{col}_pred"], q[f"{col}_gt"])
                rows.append({"cohort": coh, "proto": p, "measure": mname,
                             "v": f"{ba['bias']:+.1f} [{ba['loa_lo']:+.1f}, {ba['loa_hi']:+.1f}]"})  # fmt: skip
    t = pd.DataFrame(rows).pivot_table(
        index=["cohort", "measure"], columns="proto", values="v", aggfunc="first"
    )
    t = t.reindex(columns=list(ACDC_TRAINED), index=[(c, m) for c in COHORTS for m in measures])
    out += [md_table(t)]
    c = cohort(d, "M&Ms all")
    show = {"LVEF (%)": "lv_ef", "RVEF (%)": "rv_ef", "LV mass (g)": "lv_mass"}
    fig, axes = plt.subplots(3, 2, figsize=(8.5, 9), sharey="row", sharex="row")
    for i, (mname, col) in enumerate(show.items()):
        for j, p in enumerate(ACDC_TRAINED):
            ax = axes[i, j]
            q = c[c.proto == p]
            mean = (q[f"{col}_pred"] + q[f"{col}_gt"]) / 2
            diff = q[f"{col}_pred"] - q[f"{col}_gt"]
            ba = bland_altman(q[f"{col}_pred"], q[f"{col}_gt"])
            ax.scatter(mean, diff, s=12, color=COLORS[p], edgecolor="white", linewidth=0.5, alpha=0.8)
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
        f"\n![Bland-Altman]({save(fig, 'bland_altman_mnms.png')})\n\n",
        f"All labelled M&Ms cases (n = {c.case_id.nunique()}). Solid line: bias; dashed: 95% limits of "
        "agreement.\n\n",
    ]
    # LV mass bias decomposed by apex-base region (sums exactly to the mass bias)
    s = label_protocols(sl, ACDC_TRAINED)
    s = s[(s.structure == "MYO") & (s.phase == "ed")]
    s = s.assign(
        region=np.select(
            [s.bin == "above_base", s.bin == "below_apex"], ["above base", "below apex"], "inside GT extent"
        ),
        dvol=s.pred_ml - s.gt_ml,
        vendor=s.vendor.where(s.dataset == "mnms", "ACDC"),
    )
    g = s.groupby(["proto", "seed", "case_id", "vendor", "region"], dropna=False).dvol.sum()
    g = g.groupby(["proto", "case_id", "vendor", "region"]).mean().unstack("region").fillna(0) * 1.05
    g["total"] = g.sum(axis=1)
    cols = ["inside GT extent", "above base", "below apex", "total"]
    by_v = g.groupby(["vendor", "proto"]).mean()[cols]
    allm = g[g.index.get_level_values("vendor") != "ACDC"].groupby("proto").mean()[cols]
    allm.index = pd.MultiIndex.from_tuples([("M&Ms all", p) for p in allm.index])
    tab = pd.concat([by_v.loc[["ACDC"]], allm, by_v.drop(index="ACDC")])
    tab = tab.reindex([(v, p) for v in tab.index.get_level_values(0).unique() for p in ACDC_TRAINED]).round(1)
    out += ["### LV mass bias by region (g)\n\n",
            "Mean (pred − GT) mass of the MYO predicted on slices inside the GT extent, above the GT base and "
            "below the GT apex; the columns add up to the LV mass bias. A small total can hide opposite errors "
            "(missed myocardium inside, extra above the base).\n\n", md_table(tab)]  # fmt: skip
    return "".join(out)


def section_vendor_a(cm: pd.DataFrame, sl: pd.DataFrame, out_dir: Path) -> str:
    out = ["## 5. Vendor A myocardium\n\n",
           "After the slice-order fix, vendor A MYO is the largest remaining gap for CineMA-ACDC. "
           "Decomposition of the MYO error per vendor (all labelled M&Ms cases): volume bias, and missed (FN) vs "
           "extra (FP) MYO as a share of the GT MYO volume, summed over slices; extra MYO split into slices "
           "inside the GT extent and beyond it; seeds averaged.\n\n"]  # fmt: skip
    s = label_protocols(sl, ACDC_TRAINED)
    s = s[(s.dataset == "mnms") & (s.structure == "MYO")]
    s = s.assign(fp=s.pred_ml - s.tp_ml, fn=s.gt_ml - s.tp_ml,
                 fp_out=np.where(s.bin.isin(["below_apex", "above_base"]), s.pred_ml - s.tp_ml, 0.0))  # fmt: skip
    agg = s.groupby(["proto", "seed", "case_id", "phase", "vendor"], dropna=False)[
        ["gt_ml", "pred_ml", "fp", "fn", "fp_out"]
    ].sum()
    agg = agg.groupby(["proto", "case_id", "phase", "vendor"]).mean().reset_index()
    agg["vol bias %"] = 100 * (agg.pred_ml - agg.gt_ml) / agg.gt_ml
    agg["FN %"] = 100 * agg.fn / agg.gt_ml
    agg["FP inside %"] = 100 * (agg.fp - agg.fp_out) / agg.gt_ml
    agg["FP beyond %"] = 100 * agg.fp_out / agg.gt_ml
    cols = ["vol bias %", "FN %", "FP inside %", "FP beyond %"]
    t = agg.groupby(["vendor", "proto"])[cols].median().round(1)
    t = t.reindex([(v, p) for v in sorted(agg.vendor.unique()) for p in ACDC_TRAINED])
    out += ["Median over case-phases (the medians of the parts need not add up):\n\n", md_table(t)]
    # per-quarter MYO Dice by vendor (CineMA-ACDC vs nnU-Net)
    q = s[s.bin.isin(["Q1", "Q2", "Q3", "Q4"])]
    t2 = (q.groupby(["proto", "vendor", "bin", "case_id"], observed=True).dice.mean()
          .groupby(["proto", "vendor", "bin"], observed=True).mean().unstack("bin").round(3))  # fmt: skip
    t2 = t2.reindex([(p, v) for p in ACDC_TRAINED for v in sorted(q.vendor.unique())])
    out += ["\nMYO per-slice Dice by quarter (apex Q1 → base Q4):\n\n", md_table(t2)]
    # worst vendor A cases for CineMA-ACDC (all M&Ms vendor A), image panels -> git-ignored folder
    d = label_protocols(cm, ACDC_TRAINED)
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
        preds = {"nnU-Net-ACDC": f"nnunet_acdc/full/mnms/{pid}_ed.nii.gz",
                 "CineMA-ACDC": f"cinema_acdc_s0/iter-bf/mnms/{pid}_ed.nii.gz"}  # fmt: skip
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


def section_cases(cm: pd.DataFrame, cl: pd.DataFrame, sl: pd.DataFrame) -> str:
    """Case lists to open in the explorer app (type the case id into its searchable "Case" box)."""
    out = ["## 6. Cases worth a look in the explorer\n\n",
           "Type the case id into the app's *Case* box. Models in the app: `nnunet_acdc [full]` and "
           "`cinema_acdc_s0..2 [iter-bf]` (stored order: `[gt]`). Dice values are means over structures and "
           "phases (CineMA: over seeds). ACDC test and all labelled M&Ms cases.\n\n"]  # fmt: skip
    k = 6
    d = label_protocols(cm, {**ACDC_TRAINED, **STORED})
    dm = d.groupby(["case_id", "proto"]).dice.mean().unstack("proto")
    per_s = d[d.proto == "CineMA-ACDC"].groupby(["case_id", "structure"]).dice.mean().unstack()
    meta = (
        d.drop_duplicates("case_id")
        .set_index("case_id")[["vendor", "pathology", "phase"]]
        .drop(columns="phase")
    )
    meta["vendor"] = meta.vendor.where(meta.index.str.startswith("mnms"), "ACDC")
    base = meta.join(dm.rename(columns={"nnU-Net-ACDC": "Dice nnU-Net", "CineMA-ACDC": "Dice CineMA",
                                        "CineMA-ACDC, stored order": "Dice CineMA stored"}))  # fmt: skip
    base["Δ CineMA − nnU-Net"] = base["Dice CineMA"] - base["Dice nnU-Net"]
    # MYO+LV+RV volume predicted above the GT base at ED, CineMA-ACDC
    s = label_protocols(sl, {"CineMA-ACDC": ACDC_TRAINED["CineMA-ACDC"]})
    above = (s[(s.bin == "above_base")].groupby(["seed", "case_id"]).pred_ml.sum()
             .groupby("case_id").mean())  # fmt: skip
    c = label_protocols(cl, ACDC_TRAINED)
    mass = c.assign(e=c.lv_mass_pred - c.lv_mass_gt).pivot_table(index="case_id", columns="proto", values="e")
    lists = [
        ("CineMA-ACDC much better than nnU-Net", base.sort_values("Δ CineMA − nnU-Net", ascending=False), None),
        ("nnU-Net much better than CineMA-ACDC", base.sort_values("Δ CineMA − nnU-Net"), None),
        ("Worst cases for CineMA-ACDC", base.sort_values("Dice CineMA"), None),
        ("Largest slice-order effect (CineMA-ACDC base first vs stored order)",
         base.assign(**{"Δ order": base["Dice CineMA"] - base["Dice CineMA stored"]}).sort_values(
             "Δ order", ascending=False), "Δ order"),
        ("Worst MYO for CineMA-ACDC on vendor A",
         base[base.vendor == "A"].join(per_s.MYO.rename("MYO Dice CineMA")).sort_values("MYO Dice CineMA"),
         "MYO Dice CineMA"),
        ("Most tissue predicted above the GT base (CineMA-ACDC, all structures, ED+ES, ml)",
         base.join(above.rename("ml above base")).sort_values("ml above base", ascending=False), "ml above base"),
        ("Largest LV mass overestimate, CineMA-ACDC (g)",
         base.join(mass["CineMA-ACDC"].rename("mass err CineMA")).sort_values("mass err CineMA", ascending=False),
         "mass err CineMA"),
        ("Largest LV mass underestimate, nnU-Net (g)",
         base.join(mass["nnU-Net-ACDC"].rename("mass err nnU-Net")).sort_values("mass err nnU-Net"),
         "mass err nnU-Net"),
    ]  # fmt: skip
    cols = ["vendor", "pathology", "Dice nnU-Net", "Dice CineMA"]
    for title, t, extra in lists:
        t = t.head(k)[cols + ([extra] if extra else ["Δ CineMA − nnU-Net"])]
        out += [f"**{title}**\n\n", md_table(t.round(3)), "\n"]
    out += ["**Subgroups to browse** (app sidebar filters): vendor B with `nnunet_acdc [full]` (its weakest "
            "vendor); vendor A, structure MYO, with `cinema_acdc [iter-bf]`; vendors A/B in stored order "
            "(`cinema_acdc [gt]` vs `[iter-bf]`; mostly apex-first stacks), sorted by RV Dice at ES; "
            "ARV (CineMA's lowest MYO pathology).\n"]  # fmt: skip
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
        section_clinical(d["cl"], d["sl"]),
        section_vendor_a(d["cm"], d["sl"], out),
        section_cases(d["cm"], d["cl"], d["sl"]),
    ]  # fmt: skip
    (HERE / "results.md").write_text("\n".join(parts))
    print(f"wrote {HERE / 'results.md'}")


if __name__ == "__main__":
    main()
