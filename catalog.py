#!/usr/bin/env python3
"""
P02 figure catalog — builders for the P2-* development figures.
===============================================================

Each figure has its own `fig_P2x_*` function. Shared conventions live here so
every figure agrees (see the catalog doc for the authoritative list):

* Primary speckles : |cx_rest - thumb_cx| <= 150 px.
* Row numbering    : 50-px cy bins, BOTTOM-most occupied bin = row 9
                     (row = bin + 9 - bin.max()). Reproduces "R rows 5-9,
                     L rows 4-9" for P02.
* Tiers (primary)  : T1 <= 25 px, T2 <= 75 px, T3 <= 150 px, T4 (non-stim) > 150.
* PXMM             : per-side stencil calibration (px_per_cm / 10), from
                     calibration.py.
* Pull is in -Y (image Y) for P02; shear uses the Y-COMPONENT |dy_px| / PXMM.

Reuses the loaders / calibration / sync from the core pipeline modules.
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

CAT_DIR = os.path.join(ma.ROOT, "catalog")

# Tier band half-widths (px) from the thumb column: T1/T2/T3; beyond = T4 non-stim.
TIER_EDGES_PX = (40.0, 80.0, 170.0)

# tier -> (color, marker size, label)
TIER_STYLE = {
    1: ("#b2182b", 120, f"T1 (±{int(TIER_EDGES_PX[0])} px)"),
    2: ("#ef8a62", 80,  f"T2 (±{int(TIER_EDGES_PX[1])} px)"),
    3: ("#fddbc7", 55,  f"T3 (±{int(TIER_EDGES_PX[2])} px)"),
    4: ("#9aa0a6", 28,  f"T4 non-stim (>{int(TIER_EDGES_PX[2])} px)"),
}
SIDE_COLOR = {"R": "#c0392b", "L": "#2471a3"}
FORCE_SIGNAL = ma.FORCE_SIGNAL

# Trial roles. R is represented by the RETEST; the original R is kept for the
# repeatability comparison. (ma.TRIALS = [Right pre, Left pre, Right retest].)
ROLE_INDEX = {"R": 2, "L": 1, "R_pre": 0}


# --------------------------------------------------------------------------- #
# Shared helpers                                                               #
# --------------------------------------------------------------------------- #

def catalog_rows(cy_rest: np.ndarray) -> np.ndarray:
    """50-px cy bins; bottom-most occupied bin = row 9 (catalog convention)."""
    b = (np.asarray(cy_rest, float) / 50.0).astype(int)
    return b + 9 - b.max()


def classify(trial: ma.Trial) -> pd.DataFrame:
    """One row per speckle: side, rest position, x_dist_px, tier, primary, row.

    Rows and tiers are computed per side, relative to the thumb-contact cx.
    """
    rest = cal.rest_positions(trial.speckle)
    tcx, tcy = cal.thumb_midpoint(trial.thumbs)
    rest["x_dist_px"] = (rest["cx_rest"] - tcx).abs()
    e1, e2, e3 = TIER_EDGES_PX
    rest["tier"] = np.where(rest.x_dist_px <= e1, 1,
                   np.where(rest.x_dist_px <= e2, 2,
                   np.where(rest.x_dist_px <= e3, 3, 4)))
    rest["primary"] = rest["x_dist_px"] <= e3
    rest["row"] = -1
    for side, g in rest.groupby("side"):
        rest.loc[g.index, "row"] = catalog_rows(g["cy_rest"].to_numpy())
    rest.attrs["tcx"], rest.attrs["tcy"] = tcx, tcy
    return rest


def _load(role_or_index) -> ma.Trial:
    idx = ROLE_INDEX[role_or_index] if isinstance(role_or_index, str) else role_or_index
    t = ma.TRIALS[idx]
    if t.speckle is None:
        t.load()
    return t


# --------------------------------------------------------------------------- #
# Force / displacement infrastructure (shared by many figures)                #
# --------------------------------------------------------------------------- #

def sync_map(trial: ma.Trial):
    """Linear camera->probe clock map (a, b): t_probe = a * t_cam + b.

    Fit on each pull's rise/drop half-max inflections of the force signal
    (probe clock) and the primary-side median speckle disp (camera clock).
    """
    tf = trial.force["t_s"].to_numpy(); yf = trial.force[FORCE_SIGNAL].to_numpy()
    fwin = ma._force_time_windows(trial)
    summ = ma._speckle_summary(trial, side=trial.primary)
    tc = summ["t_sec"].to_numpy(); yc = summ["disp_cm_median"].to_numpy()
    cwin = ma._speckle_time_windows(trial)
    cam, probe = [], []
    for pull in (1, 2, 3):
        if pull in fwin and pull in cwin:
            fr = ma._pull_inflections(tf, yf, *fwin[pull])
            cr = ma._pull_inflections(tc, yc, *cwin[pull])
            cam += list(cr); probe += list(fr)
    a, b = np.polyfit(np.array(cam), np.array(probe), 1)
    return float(a), float(b)


def _frame_time(trial: ma.Trial) -> pd.DataFrame:
    return trial.speckle.drop_duplicates("frame")[["frame", "t_sec"]].sort_values("t_sec")


def probe_tip_disp(trial: ma.Trial) -> pd.DataFrame:
    """Flock tip straight-line (Euclidean, cm) displacement from each pull's
    start sample, on the probe clock. Returns t_s, contact_id, tip_disp_cm."""
    f = trial.flock.copy()
    f["tip_disp_cm"] = np.nan
    for cid in (1, 2, 3):
        m = f["contact_id"] == cid
        if not m.any():
            continue
        g = f.loc[m, ["tip_x_cm", "tip_y_cm", "tip_z_cm"]].to_numpy()
        d = np.linalg.norm(g - g[0], axis=1)
        f.loc[m, "tip_disp_cm"] = d
    return f[["t_s", "contact_id", "tip_disp_cm"]]


def sample_at_force(trial: ma.Trial, level):
    """Per-speckle displacement sampled at a force level during each pull.

    `level` is a force in N (sampled at the first loading crossing of that level)
    or "max" (each pull's peak force). Uses the sync map to convert the probe
    time of the crossing to the nearest camera frame. Returns one row per
    (pull, speckle) with tier/row/side plus speckle disp (px & cm, magnitude and
    |dy|) and the probe tip disp (cm) at that instant.
    """
    a, b = sync_map(trial)
    tf = trial.force["t_s"].to_numpy(); F = trial.force[FORCE_SIGNAL].to_numpy()
    cid = trial.force["contact_id"].to_numpy()
    tip = probe_tip_disp(trial)
    ft = _frame_time(trial)
    cls = classify(trial).set_index("square_id")
    scale = {s: c.px_per_cm for s, c in trial.cal.items()}

    rows = []
    for pull in (1, 2, 3):
        w = np.where(cid == pull)[0]
        if len(w) == 0:
            continue
        Fw = F[w]; kpk = int(np.argmax(Fw))
        if level == "max":
            t_probe = tf[w[kpk]]; Fval = Fw[kpk]
        else:
            load = w[:kpk + 1]
            hit = np.where(F[load] >= level)[0]
            if len(hit) == 0:
                continue
            t_probe = tf[load[hit[0]]]; Fval = level
        # probe tip disp at this instant
        tm = tip[tip["contact_id"] == pull]
        tip_cm = float(np.interp(t_probe, tm["t_s"], tm["tip_disp_cm"]))
        # nearest camera frame
        t_cam = (t_probe - b) / a
        fr = int(ft.iloc[(ft["t_sec"] - t_cam).abs().argmin()]["frame"])
        sp = trial.speckle[trial.speckle["frame"] == fr]
        for r in sp.itertuples():
            if r.square_id not in cls.index:
                continue
            c = cls.loc[r.square_id]
            ppc = scale.get(r.side, np.nan)        # pixels per cm for this side
            rows.append(dict(
                pull=pull, square_id=r.square_id, side=r.side,
                tier=int(c.tier), row=int(c.row), primary=bool(c.primary),
                F=Fval, frame=fr,
                disp_px=r.disp_px, dy_px=abs(r.dy_px),
                disp_cm=r.disp_px / ppc if ppc else np.nan,
                dy_cm=abs(r.dy_px) / ppc if ppc else np.nan,
                tip_cm=tip_cm,
            ))
    return pd.DataFrame(rows)


def peak_disp(trial: ma.Trial) -> pd.DataFrame:
    """Per (pull, speckle) peak displacement over that pull's camera window."""
    ev = trial.events.pivot(index="pull", columns="type", values="frame")
    cls = classify(trial).set_index("square_id")
    scale = {s: c.px_per_cm for s, c in trial.cal.items()}
    rows = []
    for pull in ev.index:
        cs, ce = ev.loc[pull, "contact_start"], ev.loc[pull, "contact_end"]
        seg = trial.speckle[(trial.speckle["frame"] >= cs) &
                            (trial.speckle["frame"] <= ce)]
        for sid, g in seg.groupby("square_id"):
            if sid not in cls.index:
                continue
            c = cls.loc[sid]; ppc = scale.get(g["side"].iloc[0], np.nan)
            rows.append(dict(
                pull=int(pull), square_id=sid, side=g["side"].iloc[0],
                tier=int(c.tier), row=int(c.row), primary=bool(c.primary),
                peak_disp_px=g["disp_px"].max(), peak_dy_px=g["dy_px"].abs().max(),
                peak_disp_cm=g["disp_px"].max() / ppc if ppc else np.nan,
                peak_dy_cm=g["dy_px"].abs().max() / ppc if ppc else np.nan,
            ))
    return pd.DataFrame(rows)


def _savefig(fig, name: str) -> str:
    os.makedirs(CAT_DIR, exist_ok=True)
    path = os.path.join(CAT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# P2-A — Row definition                                                        #
# --------------------------------------------------------------------------- #

def fig_P2A_row_definition(name: str = "P02_row_definition_v5.png") -> str:
    """How rows and tiers are defined on the primary (pulled) side.

    One panel per pulled side (R-pull, L-pull). Shows each primary-side speckle
    at rest coloured by tier, the 50-px row bins with bottom-up numbering (row 9
    at the bottom), the thumb-contact column, and the T1/T2/T3 band edges at
    ±25/75/150 px. The full grid (incl. non-stim) is shown faint for context.
    """
    trials = [(_load("R"), "Right pull (retest)"), (_load("L"), "Left pull")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))

    for ax, (t, title) in zip(axes, trials):
        rest = classify(t)
        tcx, tcy = rest.attrs["tcx"], rest.attrs["tcy"]
        side = t.primary
        pxmm = t.cal[side].px_per_cm / 10.0
        prim = rest[rest["side"] == side]
        other = rest[rest["side"] != side]

        # tier band shading (vertical), centred on the thumb column
        e1, e2, e3 = TIER_EDGES_PX
        for half, col in [(e3, "#f3f6f9"), (e2, "#e8eef4"), (e1, "#dbe6f0")]:
            ax.axvspan(tcx - half, tcx + half, color=col, zorder=0)
        for half in TIER_EDGES_PX:
            for s in (-1, 1):
                ax.axvline(tcx + s * half, color="#9bb4c9", lw=0.8, ls=":", zorder=1)
        ax.axvline(tcx, color="#6b7b8c", lw=1.0, zorder=1)

        # 50-px row bins + numbers (bottom-up, bottom = 9)
        cy = prim["cy_rest"]
        bmin, bmax = int(cy.min() // 50), int(cy.max() // 50)
        xlo, xhi = prim["cx_rest"].min() - 60, prim["cx_rest"].max() + 60
        for b in range(bmin, bmax + 1):
            y0 = b * 50
            ax.axhline(y0, color="#cfd6dd", lw=0.7, zorder=1)
            row_no = b + 9 - bmax
            ax.text(xlo, y0 + 25, f"row {row_no}", va="center", ha="left",
                    fontsize=9, color="#55606b", zorder=5)

        # non-stim / other-side speckles (context)
        ax.scatter(other["cx_rest"], other["cy_rest"], s=22, facecolors="none",
                   edgecolors="#c3c9cf", linewidths=0.8, zorder=2,
                   label="other-side / non-stim")

        # primary speckles coloured by tier
        for tier in (1, 2, 3, 4):
            sub = prim[prim["tier"] == tier]
            if not len(sub):
                continue
            c, sz, lab = TIER_STYLE[tier]
            ax.scatter(sub["cx_rest"], sub["cy_rest"], s=sz, color=c,
                       edgecolors="#333", linewidths=0.5, zorder=3, label=lab)

        # thumbs at begin
        b = t.thumbs[t.thumbs["stage"] == "begin"]
        ax.scatter(b["x"], b["y"], marker="*", s=160, color="#111", zorder=4,
                   label="thumbs (begin)")

        ax.set_aspect("equal")
        ax.set_xlim(xlo, xhi)
        ax.invert_yaxis()
        ax.set_title(f"{title} — primary side {side}\n"
                     f"{pxmm:.2f} px/mm   rows {prim['row'].min()}–{prim['row'].max()}",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("cx_rest (px)   —   thumb column at center")
        ax.set_ylabel("cy_rest (px, image)   —   head is up, row 9 at bottom")
        ax.grid(alpha=0.12)
        ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9)

    fig.suptitle("P2-A  Row & tier definition — P02   "
                 "(50-px rows, bottom = row 9; tiers ±25/75/150 px of thumb)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _savefig(fig, name)


def near_row(trial: ma.Trial) -> int:
    """Row whose speckles sit closest (in cy) to the thumb y — strongest band."""
    rest = classify(trial); tcy = rest.attrs["tcy"]
    prim = rest[rest["side"] == trial.primary]
    g = prim.groupby("row")["cy_rest"].mean()
    return int((g - tcy).abs().idxmin())


# --------------------------------------------------------------------------- #
# P2-B — Peak displacement by row, three tiers                                 #
# --------------------------------------------------------------------------- #

def fig_P2B_peak_by_row_tiers(name="P02_peak_disp_by_row_tiers_v2.png"):
    """Peak |Δy| (cm) by row, grouped by tier, primary side. Pooled over pulls."""
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (t, title) in zip(axes, trials):
        pk = peak_disp(t); pk = pk[(pk.side == t.primary) & (pk.primary)]
        agg = (pk.groupby(["row", "tier"])["peak_dy_cm"]
               .agg(["mean", "std"]).reset_index())
        rows = sorted(pk["row"].unique()); width = 0.25
        for j, tier in enumerate((1, 2, 3)):
            sub = agg[agg.tier == tier].set_index("row").reindex(rows)
            x = np.arange(len(rows)) + (j - 1) * width
            ax.bar(x, sub["mean"], width, yerr=sub["std"], capsize=2,
                   color=TIER_STYLE[tier][0], label=TIER_STYLE[tier][2])
        ax.set_xticks(np.arange(len(rows))); ax.set_xticklabels(rows)
        ax.set_title(f"{title} — side {t.primary}", fontweight="bold")
        ax.set_xlabel("row (bottom-up, 9 = bottom)"); ax.grid(alpha=0.2, axis="y")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("peak |Δy| (cm)")
    fig.suptitle("P2-B  Peak displacement by row × tier — P02", fontsize=13,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name)


# --------------------------------------------------------------------------- #
# P2-E — Per-speckle consistency across pulls                                  #
# --------------------------------------------------------------------------- #

def fig_P2E_consistency(name="P02_consistency.png"):
    """Each primary speckle's peak |Δy| across the three pulls, by tier."""
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (t, title) in zip(axes, trials):
        pk = peak_disp(t); pk = pk[(pk.side == t.primary) & (pk.primary)]
        cvs = []
        for sid, g in pk.groupby("square_id"):
            g = g.sort_values("pull")
            if len(g) < 2:
                continue
            c = TIER_STYLE[int(g.tier.iloc[0])][0]
            ax.plot(g["pull"], g["peak_dy_cm"], "-o", color=c, alpha=0.6, ms=4, lw=1)
            m = g["peak_dy_cm"].mean()
            if m > 0:
                cvs.append(100 * g["peak_dy_cm"].std() / m)
        ax.set_title(f"{title} — side {t.primary}   (median speckle CV "
                     f"{np.median(cvs):.0f}%)", fontweight="bold")
        ax.set_xlabel("pull"); ax.set_xticks([1, 2, 3]); ax.grid(alpha=0.2)
    axes[0].set_ylabel("peak |Δy| (cm)")
    for tier in (1, 2, 3):
        axes[0].plot([], [], "-o", color=TIER_STYLE[tier][0], label=TIER_STYLE[tier][2])
    axes[0].legend(fontsize=8)
    fig.suptitle("P2-E  Per-speckle consistency across pulls — P02", fontsize=13,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name)


# --------------------------------------------------------------------------- #
# P2-G — Diagnostic time series                                                #
# --------------------------------------------------------------------------- #

def fig_P2G_diagnostic(name="P02_diagnostic_timeseries_v5.png"):
    """Force + near-row median speckle |Δy| on the synced probe clock, primary."""
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for ax1, (t, title) in zip(axes, trials):
        a, b = sync_map(t); nr = near_row(t)
        tf = t.force["t_s"].to_numpy(); yf = t.force[FORCE_SIGNAL].to_numpy()
        rest = classify(t)
        ids = rest[(rest.side == t.primary) & (rest.row == nr)]["square_id"]
        ppc = t.cal[t.primary].px_per_cm
        sp = t.speckle[t.speckle.square_id.isin(ids)]
        g = (sp.assign(dy_cm=sp.dy_px.abs() / ppc)
             .groupby("frame").agg(t_sec=("t_sec", "first"),
                                   dy=("dy_cm", "median")).reset_index())
        ax1.plot(tf, yf, color="#333", lw=1.2, label=f"force ({FORCE_SIGNAL})")
        ax1.set_ylabel("force (N)"); ax1.grid(alpha=0.2)
        ax2 = ax1.twinx()
        ax2.plot(a * g["t_sec"] + b, g["dy"], color="#1f77b4", lw=1.6,
                 label=f"near-row (row {nr}) median |Δy|")
        ax2.set_ylabel("|Δy| (cm)", color="#1f77b4")
        for i, p in enumerate((1, 2, 3)):
            w = t.force.loc[t.force.contact_id == p, "t_s"]
            if len(w):
                ax1.axvspan(w.iloc[0], w.iloc[-1], color=ma.PULL_COLORS[i],
                            alpha=0.12)
        l1, lb1 = ax1.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
        ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8)
        ax1.set_title(f"{title} — side {t.primary}, near row {nr}", fontweight="bold")
        ax1.set_xlabel("probe time t_s (s)")
    fig.suptitle("P2-G  Diagnostic time series — P02", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _savefig(fig, name)


# --------------------------------------------------------------------------- #
# P2-H — 3D probe-tip trajectory per pull                                      #
# --------------------------------------------------------------------------- #

def fig_P2H_probe_3d(name="P02_probe_3d_trajectory_v2.png"):
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    fig = plt.figure(figsize=(13, 6))
    for k, (t, title) in enumerate(trials):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        for i, p in enumerate((1, 2, 3)):
            g = t.flock[t.flock.contact_id == p]
            if not len(g):
                continue
            ax.plot(g.tip_x_cm, g.tip_y_cm, g.tip_z_cm, color=ma.PULL_COLORS[i],
                    lw=1.5, label=f"pull {p}")
            ax.scatter(g.tip_x_cm.iloc[0], g.tip_y_cm.iloc[0], g.tip_z_cm.iloc[0],
                       color=ma.PULL_COLORS[i], marker="o", s=25)
        ax.set_title(f"{title} — side {t.primary}", fontweight="bold")
        ax.set_xlabel("tip x (cm)"); ax.set_ylabel("tip y (cm)")
        ax.set_zlabel("tip z (cm)"); ax.legend(fontsize=8)
    fig.suptitle("P2-H  Probe tip 3D trajectory per pull — P02", fontsize=13,
                 fontweight="bold")
    fig.tight_layout()
    return _savefig(fig, name)


# --------------------------------------------------------------------------- #
# P2-M — Speckle disp vs probe tip disp                                        #
# --------------------------------------------------------------------------- #

def fig_P2M_speckle_vs_probe(name="P02-M_v2_speckle_vs_probe.png"):
    """Tier-1 median |Δy| (cm) vs probe tip disp (cm), swept over force."""
    levels = [6, 8, 10, 12, 15, "max"]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for role, lab in [("R", "Right (retest)"), ("L", "Left")]:
        t = _load(role); xs, ys = [], []
        for lv in levels:
            df = sample_at_force(t, lv)
            t1 = df[(df.tier == 1) & (df.primary)]
            if len(t1):
                xs.append(t1.tip_cm.median()); ys.append(t1.dy_cm.median())
        ax.plot(xs, ys, "-o", color=SIDE_COLOR[t.primary], label=lab)
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], "k:", lw=1, label="1:1 (speckle = probe)")
    ax.set_xlabel("probe tip disp (cm)"); ax.set_ylabel("tier-1 median |Δy| (cm)")
    ax.set_title("P2-M  Speckle vs probe-tip displacement — P02\n"
                 "(swept 6–15 N and max F)", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout()
    return _savefig(fig, name)


# --------------------------------------------------------------------------- #
# P2-N — Speckle/probe ratio boxplot (Tier 1)                                  #
# --------------------------------------------------------------------------- #

def fig_P2N_ratio_box(name="P02-N_v2_speckle_probe_ratio.png"):
    levels = [12, 15, "max"]
    data, labels, colors = [], [], []
    med = {}
    for lv in levels:
        for role in ("R", "L"):
            t = _load(role); df = sample_at_force(t, lv)
            t1 = df[(df.tier == 1) & (df.primary)]
            r = (t1.dy_cm / t1.tip_cm).to_numpy()
            data.append(r); colors.append(SIDE_COLOR[t.primary])
            labels.append(f"{'12N' if lv==12 else '15N' if lv==15 else 'maxF'}\n{role}")
            med[(lv, role)] = np.median(r)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    for i, r in enumerate(data):
        ax.text(i + 1, np.median(r), f"{np.median(r):.2f}", ha="center",
                va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticklabels(labels); ax.set_ylabel("speckle |Δy| / probe tip disp")
    ax.set_title("P2-N  Tier-1 speckle/probe ratio — P02 (R = retest)\n"
                 "ground-truth-validated probe tip (matches delivery_metrics)",
                 fontweight="bold")
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    return _savefig(fig, name)


# --------------------------------------------------------------------------- #
# P2-S — Non-stimulus side drop-off                                            #
# --------------------------------------------------------------------------- #

def fig_P2S_nonstim(name="P02-S_nonstimulus_dropoff.png"):
    """Peak |Δy| of non-stim (opposite-side) speckles by row, R-pull vs L-pull."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for role, lab in [("R", "R-pull (retest)"), ("L", "L-pull")]:
        t = _load(role)
        pk = peak_disp(t); ns = pk[pk.side != t.primary]       # opposite cluster
        g = ns.groupby("row")["peak_dy_cm"].mean()
        ax.plot(g.index, g.values, "-o", color=SIDE_COLOR[t.primary], label=lab)
    ax.set_xlabel("row (bottom-up)"); ax.set_ylabel("non-stim peak |Δy| (cm)")
    ax.set_title("P2-S  Non-stimulus side drop-off — P02", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout()
    return _savefig(fig, name)


# --------------------------------------------------------------------------- #
# P2-O1..O4 — Data overview                                                    #
# --------------------------------------------------------------------------- #

def fig_P2O1_force_ts(name="P02-O1_force_timeseries.png"):
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
    for ax, (t, title) in zip(axes, trials):
        ax.plot(t.force.t_s, t.force[FORCE_SIGNAL], color="#333", lw=1.1)
        for i, p in enumerate((1, 2, 3)):
            w = t.force.loc[t.force.contact_id == p, "t_s"]
            if len(w):
                ax.axvspan(w.iloc[0], w.iloc[-1], color=ma.PULL_COLORS[i], alpha=0.14)
        ax.set_title(f"{title} — side {t.primary}", fontweight="bold")
        ax.set_ylabel(f"{FORCE_SIGNAL} (N)"); ax.grid(alpha=0.2)
    axes[-1].set_xlabel("probe time t_s (s)")
    fig.suptitle("P2-O1  Force time series — P02", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _savefig(fig, name)


def fig_P2O2_tip_topdown(name="P02-O2_tip_topdown_global.png"):
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (t, title) in zip(axes, trials):
        for i, p in enumerate((1, 2, 3)):
            g = t.flock[t.flock.contact_id == p]
            if len(g):
                ax.plot(g.tip_x_cm, g.tip_y_cm, color=ma.PULL_COLORS[i], lw=1.4,
                        label=f"pull {p}")
        ax.set_aspect("equal"); ax.set_title(f"{title} — side {t.primary}",
                                             fontweight="bold")
        ax.set_xlabel("tip x (cm)"); ax.set_ylabel("tip y (cm)")
        ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.suptitle("P2-O2  Probe tip top-down (global) — P02", fontsize=13,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name)


def fig_P2O3_fd_box(name="P02-O3_fd_boxplots.png"):
    """Boxplots of peak F and peak probe-tip disp per pull, R vs L."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fvals, dvals, labs, cols = [], [], [], []
    for role in ("R", "L"):
        t = _load(role); tip = probe_tip_disp(t)
        fpk = [t.force.loc[t.force.contact_id == p, FORCE_SIGNAL].max() for p in (1, 2, 3)]
        dpk = [tip.loc[tip.contact_id == p, "tip_disp_cm"].max() for p in (1, 2, 3)]
        fvals.append(fpk); dvals.append(dpk); labs.append(f"{role}\n({t.primary})")
        cols.append(SIDE_COLOR[t.primary])
    for ax, vals, ylab in [(axes[0], fvals, "peak F (N)"),
                           (axes[1], dvals, "peak tip disp (cm)")]:
        bp = ax.boxplot(vals, patch_artist=True, widths=0.5)
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(0.55)
        ax.set_xticklabels(labs); ax.set_ylabel(ylab); ax.grid(alpha=0.2, axis="y")
    fig.suptitle("P2-O3  Per-pull F / displacement boxplots — P02", fontsize=13,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name)


def fig_P2O4_table(name="P02-O4_per_pull_table.png"):
    rows = []
    for role in ("R", "L"):
        t = _load(role); tip = probe_tip_disp(t)
        for p in (1, 2, 3):
            fseg = t.force.loc[t.force.contact_id == p, FORCE_SIGNAL]
            dseg = tip.loc[tip.contact_id == p, "tip_disp_cm"]
            rows.append([f"{role} ({t.primary})", p, round(fseg.max(), 1),
                         round(dseg.max(), 2), round(t.cal[t.primary].px_per_cm, 1)])
    df = pd.DataFrame(rows, columns=["trial", "pull", "peakF_N", "peak_tip_cm",
                                     "px_per_cm"])
    fig, ax = plt.subplots(figsize=(8, 3.2)); ax.axis("off")
    tbl = ax.table(cellText=df.values, colLabels=df.columns, loc="center",
                   cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 1.5)
    ax.set_title("P2-O4  Per-pull summary — P02", fontweight="bold")
    fig.tight_layout()
    return _savefig(fig, name)


# --------------------------------------------------------------------------- #
# Repeatability — R (pre) vs R (retest)                                        #
# --------------------------------------------------------------------------- #

def fig_repeatability(name="P02_R_vs_retest_repeatability.png"):
    """Right side pre vs retest: by-row, per-speckle, ratio, and summary."""
    t0, t1 = _load("R_pre"), _load("R")           # pre, retest
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # (a) peak |Δy| by row
    ax = axes[0, 0]
    for t, lab, col in [(t0, "R pre", "#8d6e63"), (t1, "R retest", "#c0392b")]:
        pk = peak_disp(t); pk = pk[(pk.side == t.primary) & pk.primary]
        g = pk.groupby("row")["peak_dy_cm"].mean()
        ax.plot(g.index, g.values, "-o", color=col, label=lab)
    ax.set_title("(a) Peak |Δy| by row", fontweight="bold")
    ax.set_xlabel("row"); ax.set_ylabel("peak |Δy| (cm)"); ax.grid(alpha=0.25)
    ax.legend()

    # (b) per-speckle peak |Δy| pre vs retest (matched by square_id)
    ax = axes[0, 1]
    p0 = (peak_disp(t0).query("side==@t0.primary & primary")
          .groupby("square_id")["peak_dy_cm"].mean())
    p1 = (peak_disp(t1).query("side==@t1.primary & primary")
          .groupby("square_id")["peak_dy_cm"].mean())
    m = pd.concat([p0.rename("pre"), p1.rename("retest")], axis=1).dropna()
    ax.scatter(m["pre"], m["retest"], s=40, color="#c0392b", edgecolors="#333")
    lim = float(np.nanmax(m.values)) * 1.1
    ax.plot([0, lim], [0, lim], "k:", lw=1)
    r = m["pre"].corr(m["retest"])
    mad = (m["retest"] - m["pre"]).abs().mean()
    ax.set_title(f"(b) Per-speckle peak |Δy|  (r={r:.2f}, MAD={mad:.2f} cm, "
                 f"n={len(m)})", fontweight="bold")
    ax.set_xlabel("R pre (cm)"); ax.set_ylabel("R retest (cm)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.grid(alpha=0.25)

    # (c) tier-1 ratio by force level
    ax = axes[1, 0]
    levels = [12, 15, "max"]; x = np.arange(len(levels)); w = 0.38
    for j, (t, lab, col) in enumerate([(t0, "R pre", "#8d6e63"),
                                       (t1, "R retest", "#c0392b")]):
        meds = []
        for lv in levels:
            d = sample_at_force(t, lv); d = d[(d.tier == 1) & d.primary]
            meds.append(np.median(d.dy_cm / d.tip_cm))
        ax.bar(x + (j - 0.5) * w, meds, w, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(["12 N", "15 N", "max F"])
    ax.set_ylabel("tier-1 speckle/probe ratio"); ax.set_title("(c) Ratio by force",
                                                              fontweight="bold")
    ax.grid(alpha=0.2, axis="y"); ax.legend()

    # (d) summary text
    ax = axes[1, 1]; ax.axis("off")
    lines = ["Repeatability — R pre vs R retest", ""]
    for t, lab in [(t0, "pre"), (t1, "retest")]:
        fpk = [float(t.force.loc[t.force.contact_id == p, FORCE_SIGNAL].max())
               for p in (1, 2, 3)]
        lines.append(f"{lab:7s}: peakF/pull = {[round(v, 1) for v in fpk]} N, "
                     f"px/cm = {t.cal[t.primary].px_per_cm:.2f}")
    lines += ["", f"per-speckle peak |Δy|:  r = {r:.2f},  MAD = {mad:.2f} cm",
              f"(n = {len(m)} matched tier1–3 speckles)"]
    ax.text(0.02, 0.95, "\n".join(lines), va="top", ha="left", fontsize=11,
            family="monospace")
    fig.suptitle("P02  Right-side repeatability: pre vs retest", fontsize=14,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _savefig(fig, name)


# --------------------------------------------------------------------------- #
BUILDERS = [
    ("P2-A", fig_P2A_row_definition),
    ("P2-B", fig_P2B_peak_by_row_tiers),
    ("P2-E", fig_P2E_consistency),
    ("P2-G", fig_P2G_diagnostic),
    ("P2-H", fig_P2H_probe_3d),
    ("P2-M", fig_P2M_speckle_vs_probe),
    ("P2-N", fig_P2N_ratio_box),
    ("P2-S", fig_P2S_nonstim),
    ("P2-O1", fig_P2O1_force_ts),
    ("P2-O2", fig_P2O2_tip_topdown),
    ("P2-O3", fig_P2O3_fd_box),
    ("P2-O4", fig_P2O4_table),
    ("REPEAT", fig_repeatability),
]


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    for tag, fn in BUILDERS:
        try:
            print(f"{tag:7s} ->", os.path.basename(fn()))
        except Exception as e:
            print(f"{tag:7s} FAILED: {type(e).__name__}: {e}")
