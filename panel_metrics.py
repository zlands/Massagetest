#!/usr/bin/env python3
"""
P02 bilateral / repeatability %-diff PANEL — the user's 29-metric spec (+F_start).
=================================================================================

Four diverging bar plots, bars COLORED BY CATEGORY, metrics running top->bottom:
  * R-retest vs Left   — median, and mean
  * R-pre   vs R-retest — median, and mean   (repeatability)

%-diff convention:  (A - B) / mean(|A|,|B|) * 100.

Metric aggregation respects the chosen statistic (median|mean) for per-speckle /
per-pull central-tendency measures.  Fit-based (decay slopes, shear) and
extreme-based (reach, near-field max) measures are the same under either stat.

Displacement from REST, Euclidean, loading-phase interp_at_force (reproduce_metrics).
Probe measures are the ground-truth delivery_metrics. Shear tau/gamma/G use the
axial-gradient gamma of cat.shear_modulus (the P2-V definition), distinct from the
V2 section 7 cross-shear du_x/dy.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import calibration as cal
import massage_analysis as ma
import catalog as cat
import reproduce_metrics as rm

CAT_DIR = cat.CAT_DIR
SIG = ma.FORCE_SIGNAL
PROBE = os.path.join(ma.ROOT, "ProbeData")
# Delivery-metrics stems per role (P02 default; ma.configure() repoints these
# per participant via discovery). May be absent for a participant with no
# precomputed delivery files — probe metrics then fall back to NaN.
ROLE_PROBE = {"R_pre": "p02-r-pre-i", "L": "p02-left-i-pre", "R": "p02-r-inf-retest"}


def _deliv(role):
    """Ground-truth delivery_metrics for a role, or None if unavailable.
    'R' reuses the 'R_pre' file when no retest delivery exists (basic mode)."""
    stem = ROLE_PROBE.get(role) or (ROLE_PROBE.get("R_pre") if role == "R" else None)
    if stem:
        p = os.path.join(PROBE, f"{stem}_delivery_metrics.csv")
        if os.path.exists(p):
            return pd.read_csv(p)
    return None

CAT_COLOR = {
    "Displacement": "#2471a3",   # blue
    "Displacement ΔF": "#5bc0de",  # light blue/teal (start-relative twin)
    "Probe": "#333333",          # black
    "Decay": "#d4a017",          # mustard
    "Ratio": "#e8820c",          # orange
    "Ratio ΔF": "#f6b26b",       # light orange (start-relative twin)
    "Mechanical": "#7d3c98",     # purple
    "Cross-side": "#2e8b57",     # green
    "Speckle stiffness": "#4d4d4d",  # dark gray
    "Reach": "#9aa0a6",          # gray
}

_DT_CACHE = {}


def _dt(trial):
    k = id(trial)
    if k not in _DT_CACHE:
        _DT_CACHE[k] = rm.disp_table(trial)
    return _DT_CACHE[k]

# metric display order + category (names must match keys produced in trial_metrics)
METRICS = [
    ("d at 5N (primary)", "Displacement"),
    ("d at 10N (primary)", "Displacement"),
    ("d at 12N (primary)", "Displacement"),
    ("d at 15N (primary)", "Displacement"),
    ("d at 17N (primary)", "Displacement"),
    ("peak displacement (primary)", "Displacement"),
    ("near-row disp at 15N", "Displacement"),
    ("far-row disp at 15N", "Displacement"),
    ("near:far ratio at 15N", "Displacement"),
    ("d at start+5N (primary)", "Displacement ΔF"),
    ("d at start+10N (primary)", "Displacement ΔF"),
    ("near-row disp at start+10N", "Displacement ΔF"),
    ("far-row disp at start+10N", "Displacement ΔF"),
    ("near:far ratio at start+10N", "Displacement ΔF"),
    ("peak Fxy_global", "Probe"),
    ("F_at_start (pull-start bias)", "Probe"),
    ("probe disp at peak F", "Probe"),
    ("probe disp max", "Probe"),
    ("|y-decay slope| T1", "Decay"),
    ("|transmission slope| 15N", "Decay"),
    ("speckle/probe ratio T1 @12N", "Ratio"),
    ("speckle/probe ratio T1 @15N", "Ratio"),
    ("speckle/probe ratio T1 @maxF", "Ratio"),
    ("speckle/probe ratio T1 @start+5N", "Ratio ΔF"),
    ("speckle/probe ratio T1 @start+10N", "Ratio ΔF"),
    ("shear stress τ @12N", "Mechanical"),
    ("shear strain γ @12N", "Mechanical"),
    ("shear modulus G", "Mechanical"),
    ("non-stim disp @12N (overall)", "Cross-side"),
    ("non-stim disp @15N (overall)", "Cross-side"),
    ("k @ [12,15]N near-row", "Speckle stiffness"),
    ("k @ [12,15]N far-row", "Speckle stiffness"),
    ("k @ [10,17]N near-row", "Speckle stiffness"),
    ("k @ [10,17]N far-row", "Speckle stiffness"),
    ("near-field max disp @15N", "Reach"),
    ("reach abs @15N", "Reach"),
    ("reach rel20 @15N", "Reach"),
]


def _agg(series, stat):
    v = pd.Series(series, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if not len(v):
        return np.nan
    return float(v.median() if stat == "median" else v.mean())


def _far_row(trial):
    rest = cat.classify(trial); pr = rest[rest.side == trial.primary]
    _, tcy = cal.thumb_midpoint(trial.thumbs)
    return int(pr.groupby("row")["cy_rest"].mean().sub(tcy).abs().idxmax())


def trial_metrics(trial, role, stat) -> dict:
    dt = _dt(trial)
    prim = dt[(dt.primary) & (dt.side == trial.primary)].copy()
    t1 = prim[prim.tier == 1]
    near, far = cat.near_row(trial), _far_row(trial)
    near_sub, far_sub = prim[prim.row == near], prim[prim.row == far]
    pk = cat.peak_disp(trial); pkp = pk[(pk.side == trial.primary) & pk.primary]
    deliv = _deliv(role)
    sh = cat.shear_modulus(trial, 12)
    ns = dt[dt.tier == 4]

    rest = cat.classify(trial).set_index("square_id")
    tcx, tcy = cal.thumb_midpoint(trial.thumbs); pxmm = trial.cal[trial.primary].px_per_cm / 10.0
    ydist = {s: abs(rest.loc[s, "cy_rest"] - tcy) / pxmm for s in prim.square_id.unique()}
    edist = {s: np.hypot(rest.loc[s, "cx_rest"] - tcx, rest.loc[s, "cy_rest"] - tcy) / pxmm
             for s in prim.square_id.unique()}

    S = lambda s: _agg(s, stat)

    def ksec(sub, F1, F2):
        dd = sub[f"d_at_{F2}N"] - sub[f"d_at_{F1}N"]
        k = (F2 - F1) / dd.where(dd > 1e-4)
        return S(k)

    def slope(xs, ys):
        m = np.isfinite(xs) & np.isfinite(ys)
        if m.sum() < 3:
            return np.nan
        return float(np.polyfit(xs[m], ys[m], 1)[0])

    v = {}
    # Displacement
    for N in (5, 10, 12, 15, 17):
        v[f"d at {N}N (primary)"] = S(prim[f"d_at_{N}N"])
    v["peak displacement (primary)"] = S(pkp["peak_disp_cm"])
    v["near-row disp at 15N"] = S(near_sub["d_at_15N"])
    v["far-row disp at 15N"] = S(far_sub["d_at_15N"])
    v["near:far ratio at 15N"] = (v["near-row disp at 15N"] / v["far-row disp at 15N"]
                                  if v["far-row disp at 15N"] else np.nan)
    # Displacement ΔF — start-relative twin (F_at_start + ΔN)
    for dN in (5, 10):
        v[f"d at start+{dN}N (primary)"] = S(prim[f"d_at_start+{dN}N"])
    v["near-row disp at start+10N"] = S(near_sub["d_at_start+10N"])
    v["far-row disp at start+10N"] = S(far_sub["d_at_start+10N"])
    v["near:far ratio at start+10N"] = (v["near-row disp at start+10N"] /
                                        v["far-row disp at start+10N"]
                                        if v["far-row disp at start+10N"] else np.nan)
    # Probe (ground truth, 3 pulls); NaN where delivery metrics are unavailable
    v["peak Fxy_global"] = S(deliv["F_max_N"]) if deliv is not None else np.nan
    v["F_at_start (pull-start bias)"] = S(pd.Series(list(rm._baseline(trial).values())))
    v["probe disp at peak F"] = S(deliv["d_at_Fmax_cm"]) if deliv is not None else np.nan
    v["probe disp max"] = S(deliv["d_peak_3D_cm"]) if deliv is not None else np.nan
    # Decay (fits; stat-invariant)
    yv = pkp.assign(yd=pkp.square_id.map(ydist))
    v["|y-decay slope| T1"] = abs(slope(yv["yd"].to_numpy(), yv["peak_dy_cm"].to_numpy()))
    tv = prim.assign(ed=prim.square_id.map(edist))
    v["|transmission slope| 15N"] = abs(slope(tv["ed"].to_numpy(), tv["d_at_15N"].to_numpy()))
    # Ratio (tier-1)
    v["speckle/probe ratio T1 @12N"] = S(t1["d_at_12N"] / t1["dprobe_at_12N"])
    v["speckle/probe ratio T1 @15N"] = S(t1["d_at_15N"] / t1["dprobe_at_15N"])
    v["speckle/probe ratio T1 @maxF"] = S(t1["d_at_maxF"] / t1["dprobe_at_maxF"])
    for dN in (5, 10):
        v[f"speckle/probe ratio T1 @start+{dN}N"] = S(
            t1[f"d_at_start+{dN}N"] / t1[f"dprobe_at_start+{dN}N"])
    # Mechanical (shear triple; single value)
    v["shear stress τ @12N"] = sh["tau_kPa"]
    v["shear strain γ @12N"] = sh["gamma"]
    v["shear modulus G"] = sh["G_kPa"]
    # Cross-side (non-stim, tier 4)
    v["non-stim disp @12N (overall)"] = S(ns["d_at_12N"])
    v["non-stim disp @15N (overall)"] = S(ns["d_at_15N"])
    # Speckle stiffness (secant between two force levels)
    v["k @ [12,15]N near-row"] = ksec(near_sub, 12, 15)
    v["k @ [12,15]N far-row"] = ksec(far_sub, 12, 15)
    v["k @ [10,17]N near-row"] = ksec(near_sub, 10, 17)
    v["k @ [10,17]N far-row"] = ksec(far_sub, 10, 17)
    # Reach
    nfmax = prim["d_at_15N"].max()
    v["near-field max disp @15N"] = float(nfmax) if np.isfinite(nfmax) else np.nan
    resp_abs = prim[prim["d_at_15N"] >= 0.2]
    v["reach abs @15N"] = float(max((edist[s] for s in resp_abs.square_id), default=np.nan))
    thr = 0.2 * nfmax if np.isfinite(nfmax) else np.nan
    resp_rel = prim[prim["d_at_15N"] >= thr]
    v["reach rel20 @15N"] = float(max((edist[s] for s in resp_rel.square_id), default=np.nan))
    return v


def raw_distributions(trial, role) -> dict:
    """Per-observation arrays per metric (for boxplots). Only distributional
    metrics (per-speckle or per-pull); scalar fits/extremes are excluded."""
    dt = _dt(trial)
    prim = dt[(dt.primary) & (dt.side == trial.primary)].copy()
    t1 = prim[prim.tier == 1]
    near, far = cat.near_row(trial), _far_row(trial)
    near_sub, far_sub = prim[prim.row == near], prim[prim.row == far]
    pk = cat.peak_disp(trial); pkp = pk[(pk.side == trial.primary) & pk.primary]
    deliv = _deliv(role)
    ns = dt[dt.tier == 4]

    def arr(s):
        return pd.Series(s, dtype=float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy()

    def ksec(sub, F1, F2):
        d = sub[f"d_at_{F2}N"] - sub[f"d_at_{F1}N"]
        return arr((F2 - F1) / d.where(d > 1e-4))

    d = {}
    for N in (5, 10, 12, 15, 17):
        d[f"d at {N}N (primary)"] = arr(prim[f"d_at_{N}N"])
    d["peak displacement (primary)"] = arr(pkp["peak_disp_cm"])
    d["near-row disp at 15N"] = arr(near_sub["d_at_15N"])
    d["far-row disp at 15N"] = arr(far_sub["d_at_15N"])
    for dN in (5, 10):
        d[f"d at start+{dN}N (primary)"] = arr(prim[f"d_at_start+{dN}N"])
    d["near-row disp at start+10N"] = arr(near_sub["d_at_start+10N"])
    d["far-row disp at start+10N"] = arr(far_sub["d_at_start+10N"])
    d["speckle/probe ratio T1 @12N"] = arr(t1["d_at_12N"] / t1["dprobe_at_12N"])
    d["speckle/probe ratio T1 @15N"] = arr(t1["d_at_15N"] / t1["dprobe_at_15N"])
    d["speckle/probe ratio T1 @maxF"] = arr(t1["d_at_maxF"] / t1["dprobe_at_maxF"])
    for dN in (5, 10):
        d[f"speckle/probe ratio T1 @start+{dN}N"] = arr(
            t1[f"d_at_start+{dN}N"] / t1[f"dprobe_at_start+{dN}N"])
    d["non-stim disp @12N (overall)"] = arr(ns["d_at_12N"])
    d["non-stim disp @15N (overall)"] = arr(ns["d_at_15N"])
    d["k @ [12,15]N near-row"] = ksec(near_sub, 12, 15)
    d["k @ [12,15]N far-row"] = ksec(far_sub, 12, 15)
    d["k @ [10,17]N near-row"] = ksec(near_sub, 10, 17)
    d["k @ [10,17]N far-row"] = ksec(far_sub, 10, 17)
    d["peak Fxy_global"] = arr(deliv["F_max_N"]) if deliv is not None else arr([])
    d["F_at_start (pull-start bias)"] = arr(pd.Series(list(rm._baseline(trial).values())))
    d["probe disp at peak F"] = arr(deliv["d_at_Fmax_cm"]) if deliv is not None else arr([])
    d["probe disp max"] = arr(deliv["d_peak_3D_cm"]) if deliv is not None else arr([])
    return d


def plot_boxgrid(name="P02_metric_boxgrid.png"):
    """One boxplot axis per metric (own y-range): R-pre, R-retest, L."""
    roles = [("R_pre", "R-pre", "#8d6e63"), ("R", "R-ret", cat.SIDE_COLOR["R"]),
             ("L", "L", cat.SIDE_COLOR["L"])]
    dists = {r: raw_distributions(cat._load(r), r) for r, _, _ in roles}
    metrics = [m for m, _ in METRICS if m in dists["R"]]      # distributional only
    ncol = 5; nrow = int(np.ceil(len(metrics) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.8 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, m in zip(axes, metrics):
        data = [dists[r][m] for r, _, _ in roles]
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False)
        for patch, (_, _, c) in zip(bp["boxes"], roles):
            patch.set_facecolor(c); patch.set_alpha(0.45)
        for med in bp["medians"]:
            med.set_color("#111")
        for i, (r, _, c) in enumerate(roles, start=1):
            y = dists[r][m]
            if len(y):
                ax.scatter(np.random.normal(i, 0.05, len(y)), y, s=6, color=c,
                           alpha=0.5, zorder=3, edgecolors="none")
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels([lab for _, lab, _ in roles], fontsize=7)
        ax.set_title(m, fontsize=8, fontweight="bold")
        ax.tick_params(axis="y", labelsize=7); ax.grid(alpha=0.2, axis="y")
    for ax in axes[len(metrics):]:
        ax.axis("off")
    fig.suptitle("P02  Per-metric distribution boxplots — R-pre · R-retest · L "
                 "(each axis own range; points = raw speckles/pulls)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    os.makedirs(CAT_DIR, exist_ok=True)
    p = os.path.join(CAT_DIR, name.replace("P02", ma.PARTICIPANT))
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    return p


def _breakdown_frame(trial, col):
    """Per (pull, speckle) values of `col` for primary side, with tier/row.
    `col` may be a disp_table column or the derived 'ratio15'/'ratio_s10'."""
    dt = _dt(trial)
    prim = dt[(dt.primary) & (dt.side == trial.primary)].copy()
    prim["ratio15"] = prim["d_at_15N"] / prim["dprobe_at_15N"]
    prim["ratio_s10"] = prim["d_at_start+10N"] / prim["dprobe_at_start+10N"]
    prim = prim.replace([np.inf, -np.inf], np.nan)
    return prim[["pull", "square_id", "tier", "row", col]].rename(columns={col: "v"})


def _grouped_boxes(ax, groups, gR, gL, labels, xlabel, colA, colB):
    pos = np.arange(len(groups)); w = 0.36
    def draw(data, off, color):
        data = [d if len(d) else np.array([np.nan]) for d in data]
        bp = ax.boxplot(data, positions=pos + off, widths=w, patch_artist=True,
                        showfliers=False, manage_ticks=False)
        for b in bp["boxes"]:
            b.set_facecolor(color); b.set_alpha(0.45)
        for m in bp["medians"]:
            m.set_color("#111")
        for i, d in enumerate(data):
            d = d[np.isfinite(d)]
            if len(d):
                ax.scatter(np.random.normal(pos[i] + off, 0.04, len(d)), d, s=7,
                           color=color, alpha=0.55, zorder=3, edgecolors="none")
    draw(gR, -0.19, colA); draw(gL, +0.19, colB)
    ax.set_xticks(pos); ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel(xlabel); ax.grid(alpha=0.2, axis="y")


def plot_breakdown(col, label, name, roleA="R", roleB="L",
                   labA="R (retest)", labB="L", colA=None, colB=None):
    colA = colA or cat.SIDE_COLOR["R"]; colB = colB or cat.SIDE_COLOR["L"]
    R, L = cat._load(roleA), cat._load(roleB)
    fR, fL = _breakdown_frame(R, col), _breakdown_frame(L, col)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))

    # (a) by tier
    tiers = [1, 2, 3]
    gR = [fR[fR.tier == t]["v"].dropna().to_numpy() for t in tiers]
    gL = [fL[fL.tier == t]["v"].dropna().to_numpy() for t in tiers]
    _grouped_boxes(axes[0], tiers, gR, gL, [f"T{t}" for t in tiers], "tier", colA, colB)
    axes[0].set_title("by tier", fontweight="bold"); axes[0].set_ylabel(label)

    # (b) by row
    rows = sorted(set(fR.row) | set(fL.row))
    gR = [fR[fR.row == r]["v"].dropna().to_numpy() for r in rows]
    gL = [fL[fL.row == r]["v"].dropna().to_numpy() for r in rows]
    _grouped_boxes(axes[1], rows, gR, gL, [f"r{r}" for r in rows], "row", colA, colB)
    axes[1].set_title("by row", fontweight="bold")

    # (c) by tier+row (common cells, sorted)
    cells = sorted(set(zip(fR.tier, fR.row)) | set(zip(fL.tier, fL.row)))
    gR = [fR[(fR.tier == t) & (fR.row == r)]["v"].dropna().to_numpy() for t, r in cells]
    gL = [fL[(fL.tier == t) & (fL.row == r)]["v"].dropna().to_numpy() for t, r in cells]
    _grouped_boxes(axes[2], cells, gR, gL, [f"T{t}·r{r}" for t, r in cells], "tier · row", colA, colB)
    axes[2].set_title("by tier + row (≈ single speckle/cell)", fontweight="bold")
    for lab in axes[2].get_xticklabels():
        lab.set_rotation(45); lab.set_ha("right")

    h = [plt.Rectangle((0, 0), 1, 1, color=colA),
         plt.Rectangle((0, 0), 1, 1, color=colB)]
    axes[0].legend(h, [labA, labB], fontsize=9, loc="upper right")
    fig.suptitle(f"P02  {label} — speckle distributions split by tier / row / tier+row "
                 f"({labA} vs {labB})", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(CAT_DIR, exist_ok=True)
    p = os.path.join(CAT_DIR, name.replace("P02", ma.PARTICIPANT))
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig)
    return p


def _pct(a, b):
    if not (np.isfinite(a) and np.isfinite(b)) or (abs(a) + abs(b)) == 0:
        return np.nan
    return (a - b) / ((abs(a) + abs(b)) / 2) * 100


def build_table(stat) -> pd.DataFrame:
    vals = {r: trial_metrics(cat._load(r), r, stat) for r in ("R", "L", "R_pre")}
    rows = []
    for name, catg in METRICS:
        R, L, Rp = vals["R"][name], vals["L"][name], vals["R_pre"][name]
        rows.append(dict(metric=name, category=catg, R=R, L=L, R_pre=Rp,
                         pct_bilat=_pct(R, L), pct_repeat=_pct(Rp, R)))
    return pd.DataFrame(rows)


def plot_panel(df, pct_col, a_lab, b_lab, title, name):
    y = np.arange(len(df))[::-1]
    pct = df[pct_col].to_numpy()
    lim = max(np.nanpercentile(np.abs(pct[np.isfinite(pct)]), 92) * 1.25, 10) if np.isfinite(pct).any() else 10
    fig, ax = plt.subplots(figsize=(11, 0.4 * len(df) + 2.4))
    colors = [CAT_COLOR[c] for c in df["category"]]
    ax.barh(y, np.clip(pct, -lim, lim), color=colors, edgecolor="#222", linewidth=0.4)
    for yi, val in zip(y, pct):
        if not np.isfinite(val):
            ax.text(0, yi, " n/a", va="center", ha="left", fontsize=7, color="#888"); continue
        clip = abs(val) > lim
        xt = np.clip(val, -lim * 0.98, lim * 0.98)
        tag = f"{val:+.0f}%" + ("▸" if clip and val > 0 else ("◂" if clip else ""))
        ax.text(xt + (lim * 0.02 if val >= 0 else -lim * 0.02), yi, tag, va="center",
                ha="left" if val >= 0 else "right", fontsize=7.5, fontweight="bold")
    # category separators
    cats = df["category"].to_numpy()
    for i in np.where(cats[:-1] != cats[1:])[0]:
        ax.axhline((y[i] + y[i + 1]) / 2, color="#ddd", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(df["metric"], fontsize=8)
    ax.axvline(0, color="#333", lw=1); ax.set_xlim(-lim, lim)
    ax.set_xlabel(f"% difference   (A−B)/mean(|A|,|B|)×100      "
                  f"[◀ {b_lab} higher | {a_lab} higher ▶]")
    ax.set_title(title, fontweight="bold")
    ax.grid(alpha=0.2, axis="x")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CAT_COLOR.values()]
    ax.legend(handles, CAT_COLOR.keys(), loc="lower right", fontsize=7, framealpha=0.9, ncol=2)
    fig.tight_layout()
    os.makedirs(CAT_DIR, exist_ok=True)
    p = os.path.join(CAT_DIR, name.replace("P02", ma.PARTICIPANT))
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    for t in ma.TRIALS:
        if t.speckle is None:
            t.load()
    out = {}
    for stat in ("median", "mean"):
        df = build_table(stat)
        out[stat] = df
        df.to_csv(os.path.join(CAT_DIR, f"P02_panel_{stat}.csv"), index=False)
        plot_panel(df, "pct_bilat", "R-retest", "Left",
                   f"P02  Bilateral %-diff: R-retest vs Left — 30 metrics ({stat})",
                   f"P02_panel_bilateral_{stat}.png")
        plot_panel(df, "pct_repeat", "R-pre", "R-retest",
                   f"P02  Repeatability %-diff: R-pre vs R-retest — 30 metrics ({stat})",
                   f"P02_panel_repeatability_{stat}.png")
    print("boxgrid:", os.path.basename(plot_boxgrid()))
    reps = [("d_at_15N", "d at 15N (cm)", "d15N"),
            ("d_at_start+10N", "d at start+10N (cm)", "dstart10N"),
            ("ratio15", "speckle/probe ratio @15N", "ratio15N")]
    for col, lab, tag in reps:        # bilateral: R-retest vs L
        print("breakdown:", os.path.basename(
            plot_breakdown(col, lab, f"P02_breakdown_{tag}.png")))
    for col, lab, tag in reps:        # repeatability: R-pre vs R-retest
        print("breakdown:", os.path.basename(
            plot_breakdown(col, lab, f"P02_breakdown_{tag}_repeat.png",
                           roleA="R_pre", roleB="R", labA="R-pre", labB="R-retest",
                           colA="#8d6e63", colB=cat.SIDE_COLOR["R"])))
    # print the mean table for inspection
    pd.set_option("display.width", 170, "display.max_rows", 60)
    print(out["mean"][["category", "metric", "R", "L", "pct_bilat", "R_pre", "pct_repeat"]]
          .round(3).to_string(index=False))
