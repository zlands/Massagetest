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
    if isinstance(role_or_index, str):
        role = role_or_index
        # When the right-side retest wasn't collected, "R" falls back to the
        # right-side pre trial so bilateral (R vs L) analysis still runs.
        if role == "R" and role not in ma.ROLE_INDEX:
            role = "R_pre"
        idx = ma.ROLE_INDEX[role]
    else:
        idx = role_or_index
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
    # Always return the full column schema, so an empty result (e.g. a force
    # level no pull reaches) still supports d.tier / d.primary filtering.
    cols = ["pull", "square_id", "side", "tier", "row", "primary", "F", "frame",
            "disp_px", "dy_px", "disp_cm", "dy_cm", "tip_cm"]
    return pd.DataFrame(rows, columns=cols)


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
    name = name.replace("P02", ma.PARTICIPANT)      # per-participant filenames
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


# =========================================================================== #
# Extra helpers for the remaining figures                                     #
# =========================================================================== #

def ydist_mm(trial: ma.Trial, cy_rest, side):
    """|cy_rest - thumb_cy| in mm for a side."""
    _, tcy = cal.thumb_midpoint(trial.thumbs)
    ppc = trial.cal[side].px_per_cm
    return np.abs(np.asarray(cy_rest) - tcy) / ppc * 10.0


def dist_mm(trial: ma.Trial, cx_rest, cy_rest, side):
    """Euclidean distance (mm) from the thumb midpoint."""
    tcx, tcy = cal.thumb_midpoint(trial.thumbs)
    ppc = trial.cal[side].px_per_cm
    return np.hypot(np.asarray(cx_rest) - tcx, np.asarray(cy_rest) - tcy) / ppc * 10.0


def thumb_chord_mm(trial: ma.Trial) -> float:
    """Mean distance (mm) between the two thumbs at begin, on the primary side."""
    b = trial.thumbs[trial.thumbs["stage"] == "begin"]
    ppc = trial.cal[trial.primary].px_per_cm
    ds = []
    for pull, g in b.groupby("pull"):
        if len(g) == 2:
            p = g[["x", "y"]].to_numpy()
            ds.append(np.hypot(*(p[0] - p[1])))
    return float(np.mean(ds)) / ppc * 10.0


def frame_at_force(trial: ma.Trial, level) -> dict:
    """Camera frame nearest the (loading) crossing of `level` N (or 'max')."""
    a, b = sync_map(trial)
    tf = trial.force["t_s"].to_numpy(); F = trial.force[FORCE_SIGNAL].to_numpy()
    cid = trial.force["contact_id"].to_numpy(); ft = _frame_time(trial)
    out = {}
    for pull in (1, 2, 3):
        w = np.where(cid == pull)[0]
        if not len(w):
            continue
        Fw = F[w]; kpk = int(np.argmax(Fw))
        if level == "max":
            t_probe = tf[w[kpk]]
        else:
            load = w[:kpk + 1]; hit = np.where(F[load] >= level)[0]
            if not len(hit):
                continue
            t_probe = tf[load[hit[0]]]
        t_cam = (t_probe - b) / a
        out[pull] = int(ft.iloc[(ft["t_sec"] - t_cam).abs().argmin()]["frame"])
    return out


def tier1_stiffness(trial: ma.Trial, levels=(6, 8, 10, 12, 15)) -> pd.DataFrame:
    """Per tier-1 speckle: slope of F (N) vs speckle |Δy| (cm) = stiffness N/cm."""
    recs = {}
    for lv in levels:
        d = sample_at_force(trial, lv)
        for r in d[(d.tier == 1) & d.primary].itertuples():
            recs.setdefault((r.square_id, r.row), []).append((r.dy_cm, lv))
    rows = []
    for (sid, row), pts in recs.items():
        pts = np.array(pts)
        if len(pts) >= 3 and np.ptp(pts[:, 0]) > 1e-6:
            k = np.polyfit(pts[:, 0], pts[:, 1], 1)[0]     # N per cm
            rows.append(dict(square_id=sid, row=row, k_Ncm=k))
    return pd.DataFrame(rows)


def stiffness_by_row_tier(trial: ma.Trial, tier: int,
                          levels=(6, 8, 10, 12, 15)) -> pd.DataFrame:
    recs = {}
    for lv in levels:
        d = sample_at_force(trial, lv)
        for r in d[(d.tier == tier) & d.primary].itertuples():
            recs.setdefault((r.square_id, r.row), []).append((r.dy_cm, lv))
    rows = []
    for (sid, row), pts in recs.items():
        pts = np.array(pts)
        if len(pts) >= 3 and np.ptp(pts[:, 0]) > 1e-6:
            rows.append(dict(square_id=sid, row=row,
                             k_Ncm=np.polyfit(pts[:, 0], pts[:, 1], 1)[0]))
    return pd.DataFrame(rows)


def shear_modulus(trial: ma.Trial, level=12):
    """Secant shear modulus G (kPa) from tau/gamma using the Y-component.

    tau   = F / A,  A = thumb_chord_mm * 20 mm (contact patch).
    gamma = du/dy  = |slope of |Δy|(mm) vs y-distance(mm)| over primary speckles
            (surface shear-strain approximation).
    """
    side = trial.primary
    chord = thumb_chord_mm(trial)
    A_m2 = (chord * 1e-3) * (20.0 * 1e-3)              # m^2
    tau = level / A_m2                                  # Pa
    d = sample_at_force(trial, level); prim = d[(d.side == side) & d.primary]
    y = ydist_mm(trial, None, side) if False else None
    yy = np.abs(prim["dy_cm"].to_numpy()) * 10.0        # |Δy| in mm
    # y-distance per speckle
    rest = classify(trial).set_index("square_id")
    yd = np.array([ydist_mm(trial, rest.loc[s, "cy_rest"], side)
                   for s in prim["square_id"]])
    slope = np.polyfit(yd, yy, 1)[0]                    # du/dy (mm/mm)
    gamma = abs(slope)
    G = tau / gamma if gamma > 0 else np.nan            # Pa
    return dict(G_kPa=G / 1e3, tau_kPa=tau / 1e3, gamma=gamma,
                chord_mm=chord, A_m2=A_m2)


def reach_radius(trial: ma.Trial, level=15, thresh_cm=0.2) -> float:
    """Farthest Euclidean distance (mm) of a primary speckle still responding
    (|Δy| >= thresh_cm) at the given force. ASSUMED threshold (flagged)."""
    d = sample_at_force(trial, level); prim = d[(d.side == trial.primary) & d.primary]
    rest = classify(trial).set_index("square_id")
    resp = prim[prim["dy_cm"] >= thresh_cm]
    if not len(resp):
        return np.nan
    dists = [dist_mm(trial, rest.loc[s, "cx_rest"], rest.loc[s, "cy_rest"],
                     trial.primary) for s in resp["square_id"]]
    return float(np.max(dists))


# =========================================================================== #
# P2-C  By-row displacement at a force sweep                                   #
# =========================================================================== #

def fig_P2C_by_row_force(name="P02_by_row_force_levels.png"):
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    levels = [12, 15, "max"]; cols = ["#74add1", "#4575b4", "#313695"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (t, title) in zip(axes, trials):
        for lv, c in zip(levels, cols):
            d = sample_at_force(t, lv); d = d[(d.side == t.primary) & d.primary]
            g = d.groupby("row")["dy_cm"].mean()
            ax.plot(g.index, g.values, "-o", color=c,
                    label=f"{'max F' if lv=='max' else str(lv)+' N'}")
        ax.set_title(f"{title} — side {t.primary}", fontweight="bold")
        ax.set_xlabel("row (bottom-up)"); ax.grid(alpha=0.25); ax.legend()
    axes[0].set_ylabel("mean |Δy| (cm)")
    fig.suptitle("P2-C  By-row displacement at a force sweep — P02", fontsize=13,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name)


# =========================================================================== #
# P2-D  Transmission fit (exponential decay of disp with distance)            #
# =========================================================================== #

def fig_P2D_transmission(name="P02_transmission_fit.png"):
    """Peak |Δy| vs y-distance from thumb with an exponential-decay fit.
    disp = A*exp(-d/lambda); lambda = transmission length constant (mm)."""
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for role in ("R", "L"):
        t = _load(role); pk = peak_disp(t); pk = pk[(pk.side == t.primary) & pk.primary]
        rest = classify(t).set_index("square_id")
        yd = np.array([ydist_mm(t, rest.loc[s, "cy_rest"], t.primary)
                       for s in pk["square_id"]])
        u = pk["peak_dy_cm"].to_numpy() * 10.0        # mm
        ok = u > 0.1
        lam = -1.0 / np.polyfit(yd[ok], np.log(u[ok]), 1)[0]
        A = np.exp(np.polyfit(yd[ok], np.log(u[ok]), 1)[1])
        xs = np.linspace(0, yd.max(), 100)
        c = SIDE_COLOR[t.primary]
        ax.scatter(yd, u, s=35, color=c, alpha=0.6, edgecolors="#333",
                   label=f"{role}  (λ = {lam:.0f} mm)")
        ax.plot(xs, A * np.exp(-xs / lam), color=c, lw=2)
    ax.set_xlabel("y-distance from thumb (mm)"); ax.set_ylabel("peak |Δy| (mm)")
    ax.set_title("P2-D  Transmission fit (exp. decay) — P02", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout()
    return _savefig(fig, name)


# =========================================================================== #
# P2-I  Within-row tier comparison across force levels                        #
# =========================================================================== #

def fig_P2I_within_row_tier(name="P02_within_row_tier.png"):
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    levels = [12, 15, "max"]; cols = ["#74add1", "#4575b4", "#313695"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (t, title) in zip(axes, trials):
        for lv, c in zip(levels, cols):
            d = sample_at_force(t, lv); d = d[(d.side == t.primary) & d.primary]
            g = d.groupby("tier")["dy_cm"].mean().reindex([1, 2, 3])
            ax.plot([1, 2, 3], g.values, "-o", color=c,
                    label=f"{'max F' if lv=='max' else str(lv)+' N'}")
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["T1", "T2", "T3"])
        ax.set_title(f"{title} — side {t.primary}", fontweight="bold")
        ax.set_xlabel("tier"); ax.grid(alpha=0.25); ax.legend()
    axes[0].set_ylabel("mean |Δy| (cm)")
    fig.suptitle("P2-I  Within-row tier comparison across force levels — P02",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name)


# =========================================================================== #
# P2-J  Within-pull y-decay colored by tier                                   #
# =========================================================================== #

def fig_P2J_y_decay(name="P02_dy_decay_per_pull.png"):
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    slopes = {}
    for ax, (t, title) in zip(axes, trials):
        pk = peak_disp(t); pk = pk[(pk.side == t.primary) & pk.primary]
        rest = classify(t).set_index("square_id")
        yd = np.array([ydist_mm(t, rest.loc[s, "cy_rest"], t.primary)
                       for s in pk["square_id"]])
        u = pk["peak_dy_cm"].to_numpy()
        for tier in (1, 2, 3):
            mt = pk["tier"].to_numpy() == tier
            ax.scatter(yd[mt], u[mt], s=40, color=TIER_STYLE[tier][0],
                       edgecolors="#333", label=TIER_STYLE[tier][2])
        sl = np.polyfit(yd, u, 1)[0]; slopes[t.primary] = sl
        xs = np.linspace(0, yd.max(), 50)
        ax.plot(xs, np.polyval(np.polyfit(yd, u, 1), xs), "k--", lw=1.5)
        ax.set_title(f"{title} — side {t.primary}  (slope {sl*10:.3f} cm/cm)",
                     fontweight="bold")
        ax.set_xlabel("y-distance from thumb (mm)"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    axes[0].set_ylabel("peak |Δy| (cm)")
    ratio = slopes.get("R", np.nan) / slopes.get("L", np.nan)
    fig.suptitle(f"P2-J  Within-pull y-decay by tier — P02   "
                 f"(R/L slope ratio ≈ {ratio:.1f}×)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name)


# =========================================================================== #
# P2-K  Within-pull x-decay within each row                                    #
# =========================================================================== #

def fig_P2K_x_decay(name="P02_dx_decay_per_pull.png"):
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (t, title) in zip(axes, trials):
        tcx, _ = cal.thumb_midpoint(t.thumbs); ppc = t.cal[t.primary].px_per_cm
        ev = t.events.pivot(index="pull", columns="type", values="frame")
        rest = classify(t); rest = rest[(rest.side == t.primary) & rest.primary]
        rows = sorted(rest["row"].unique())
        cmap = plt.cm.viridis(np.linspace(0, 1, len(rows)))
        for ri, row in enumerate(rows):
            ids = rest[rest.row == row]["square_id"]
            xs, dxs = [], []
            for sid in ids:
                g = t.speckle[t.speckle.square_id == sid]
                xr = (g["cx_rest"].iloc[0] - tcx) / ppc * 10.0
                dxmax = g["dx_px"].abs().max() / ppc * 10.0
                xs.append(xr); dxs.append(dxmax)
            order = np.argsort(xs)
            ax.plot(np.array(xs)[order], np.array(dxs)[order], "-o",
                    color=cmap[ri], label=f"row {row}", ms=4)
        ax.axvline(0, color="#888", lw=0.8)
        ax.set_title(f"{title} — side {t.primary}", fontweight="bold")
        ax.set_xlabel("x-distance from thumb (mm)"); ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=2)
    axes[0].set_ylabel("peak |Δx| (mm)")
    fig.suptitle("P2-K  Within-row x-decay — P02 (weak; gradient is in y)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name)


# =========================================================================== #
# P2-L  F-d plot with corrected probe pipeline                                 #
# =========================================================================== #

def fig_P2L_fd(name="P02-L_v2_fd_probe_vs_speckles.png"):
    """Force vs displacement: probe tip (cm) and tier-1 median speckle |Δy| (cm)."""
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    levels = [6, 8, 10, 12, 15, "max"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, (t, title) in zip(axes, trials):
        tip = probe_tip_disp(t)
        for i, p in enumerate((1, 2, 3)):
            m = t.force.contact_id == p
            d = tip[tip.contact_id == p]
            ax.plot(d["tip_disp_cm"], t.force.loc[m, FORCE_SIGNAL],
                    color="#aaaaaa", lw=1, alpha=0.7,
                    label="probe tip (per pull)" if p == 1 else None)
        xs, ys = [], []
        for lv in levels:
            s = sample_at_force(t, lv); s = s[(s.tier == 1) & s.primary]
            if len(s):
                xs.append(s["dy_cm"].median())
                ys.append(s["F"].median() if lv != "max"
                          else t.force.loc[t.force.contact_id > 0, FORCE_SIGNAL].max())
        ax.plot(xs, ys, "-o", color=SIDE_COLOR[t.primary], lw=2,
                label="tier-1 speckle |Δy|")
        ax.set_title(f"{title} — side {t.primary}", fontweight="bold")
        ax.set_xlabel("displacement (cm)"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    axes[0].set_ylabel(f"force {FORCE_SIGNAL} (N)")
    fig.suptitle("P2-L  Force–displacement: probe vs speckles — P02",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name)


# =========================================================================== #
# P2-P  Ratio vs y-distance scatter                                           #
# =========================================================================== #

def fig_P2P_ratio_vs_ydist(name="P02-P_ratio_vs_ydist.png"):
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    levels = [12, 15, "max"]; cols = ["#74add1", "#4575b4", "#313695"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, (t, title) in zip(axes, trials):
        rest = classify(t).set_index("square_id")
        for lv, c in zip(levels, cols):
            d = sample_at_force(t, lv); d = d[(d.side == t.primary) & d.primary]
            yd = np.array([ydist_mm(t, rest.loc[s, "cy_rest"], t.primary)
                           for s in d["square_id"]])
            ratio = (d["dy_cm"] / d["tip_cm"]).to_numpy()
            order = np.argsort(yd)
            ax.scatter(yd, ratio, s=25, color=c, alpha=0.6,
                       label=f"{'max F' if lv=='max' else str(lv)+' N'}")
        ax.set_title(f"{title} — side {t.primary}", fontweight="bold")
        ax.set_xlabel("y-distance from thumb (mm)"); ax.grid(alpha=0.25); ax.legend()
    axes[0].set_ylabel("speckle/probe ratio")
    fig.suptitle("P2-P  Ratio vs y-distance — P02", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name)


# =========================================================================== #
# P2-R  Reach radius at 15 N                                                   #
# =========================================================================== #

def fig_P2R_reach(name="P02-R_reach_radius.png", thresh_cm=0.2):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for role in ("R", "L"):
        t = _load(role); d = sample_at_force(t, 15); d = d[(d.side == t.primary) & d.primary]
        rest = classify(t).set_index("square_id")
        dd = np.array([dist_mm(t, rest.loc[s, "cx_rest"], rest.loc[s, "cy_rest"],
                               t.primary) for s in d["square_id"]])
        u = d["dy_cm"].to_numpy(); c = SIDE_COLOR[t.primary]
        order = np.argsort(dd)
        ax.plot(dd[order], u[order], "-o", color=c, alpha=0.7, label=f"{role}")
        rr = reach_radius(t, 15, thresh_cm)
        ax.axvline(rr, color=c, ls="--", lw=1.5)
        ax.text(rr, ax.get_ylim()[1] * 0.9, f" {role} reach {rr:.0f} mm",
                color=c, fontsize=9)
    ax.axhline(thresh_cm, color="#888", ls=":", lw=1, label=f"threshold {thresh_cm} cm")
    ax.set_xlabel("distance from thumb (mm)"); ax.set_ylabel("|Δy| at 15 N (cm)")
    ax.set_title("P2-R  Reach radius at 15 N — P02  (reach = farthest responding "
                 "speckle)", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout()
    return _savefig(fig, name)


# =========================================================================== #
# P2-T  Per-speckle F-d stiffness (tier 1)                                     #
# =========================================================================== #

def fig_P2T_stiffness(name="P02-T_speckle_stiffness.png"):
    trials = [(_load("R"), "Right (retest)"), (_load("L"), "Left")]
    levels = [6, 8, 10, 12, 15]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for col, (t, title) in enumerate(trials):
        axfd, axk = axes[0, col], axes[1, col]
        pts_by = {}
        for lv in levels:
            d = sample_at_force(t, lv); d = d[(d.tier == 1) & d.primary]
            for r in d.itertuples():
                pts_by.setdefault(r.square_id, []).append((r.dy_cm, lv))
        ks = []
        for sid, pts in pts_by.items():
            pts = np.array(pts)
            if len(pts) < 3:
                continue
            axfd.plot(pts[:, 0], pts[:, 1], "o", ms=3, alpha=0.5,
                      color=SIDE_COLOR[t.primary])
            k, b0 = np.polyfit(pts[:, 0], pts[:, 1], 1)
            xs = np.linspace(pts[:, 0].min(), pts[:, 0].max(), 10)
            axfd.plot(xs, k * xs + b0, color=SIDE_COLOR[t.primary], lw=0.8, alpha=0.5)
            ks.append(k)
        axfd.set_title(f"{title} — tier-1 F–d", fontweight="bold")
        axfd.set_xlabel("|Δy| (cm)"); axfd.set_ylabel("F (N)"); axfd.grid(alpha=0.2)
        axk.hist(ks, bins=8, color=SIDE_COLOR[t.primary], alpha=0.7, edgecolor="#333")
        axk.axvline(np.median(ks), color="k", ls="--",
                    label=f"median {np.median(ks):.1f} N/cm")
        axk.set_title(f"{title} — stiffness distribution", fontweight="bold")
        axk.set_xlabel("stiffness (N/cm)"); axk.set_ylabel("count")
        axk.legend(); axk.grid(alpha=0.2)
    fig.suptitle("P2-T  Per-speckle F–d stiffness (tier 1) — P02", fontsize=13,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _savefig(fig, name)


# =========================================================================== #
# P2-T2  Stiffness R vs L per common row (tier 1 / tier 2)                     #
# =========================================================================== #

def _fig_T2(tier, name):
    tR, tL = _load("R"), _load("L")
    kR = stiffness_by_row_tier(tR, tier).groupby("row")["k_Ncm"].median()
    kL = stiffness_by_row_tier(tL, tier).groupby("row")["k_Ncm"].median()
    rows = sorted(set(kR.index) & set(kL.index))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(rows)); w = 0.38
    ax.bar(x - w / 2, [kR.get(r, np.nan) for r in rows], w,
           color=SIDE_COLOR["R"], label="R (retest)")
    ax.bar(x + w / 2, [kL.get(r, np.nan) for r in rows], w,
           color=SIDE_COLOR["L"], label="L")
    ax.set_xticks(x); ax.set_xticklabels(rows)
    ax.set_xlabel("common row"); ax.set_ylabel("stiffness (N/cm)")
    ax.set_title(f"P2-T2  Stiffness R vs L per common row — tier {tier} — P02",
                 fontweight="bold")
    ax.grid(alpha=0.2, axis="y"); ax.legend()
    fig.tight_layout()
    return _savefig(fig, name)


def fig_P2T2_tier1(name="P02-T2_stiffness_tier1.png"):
    return _fig_T2(1, name)


def fig_P2T2_tier2(name="P02-T2_stiffness_tier2.png"):
    return _fig_T2(2, name)


# =========================================================================== #
# P2-U  Bilateral comparison summary  (R retest vs L)                          #
# =========================================================================== #

def bilateral_metrics() -> pd.DataFrame:
    """R(retest) vs L metric table with pct = (R-L)/mean(|R|,|L|)*100."""
    tR, tL = _load("R"), _load("L")

    def peak_t1(t):
        pk = peak_disp(t); return pk[(pk.side == t.primary) & (pk.tier == 1)]["peak_dy_cm"].mean()

    def peak_all(t):
        pk = peak_disp(t); return pk[(pk.side == t.primary) & pk.primary]["peak_dy_cm"].mean()

    def ratio(t, lv):
        d = sample_at_force(t, lv); d = d[(d.tier == 1) & d.primary]
        return float(np.median(d["dy_cm"] / d["tip_cm"]))

    def stiff(t):
        return float(tier1_stiffness(t)["k_Ncm"].median())

    rows = [
        ("peak |Δy| tier1 (cm)", peak_t1(tR), peak_t1(tL)),
        ("peak |Δy| primary (cm)", peak_all(tR), peak_all(tL)),
        ("ratio @12N", ratio(tR, 12), ratio(tL, 12)),
        ("ratio @15N", ratio(tR, 15), ratio(tL, 15)),
        ("ratio @maxF", ratio(tR, "max"), ratio(tL, "max")),
        ("tier1 stiffness (N/cm)", stiff(tR), stiff(tL)),
        ("reach @15N (mm)", reach_radius(tR, 15), reach_radius(tL, 15)),
        ("shear G @12N (kPa)", shear_modulus(tR, 12)["G_kPa"],
         shear_modulus(tL, 12)["G_kPa"]),
    ]
    df = pd.DataFrame(rows, columns=["metric", "R", "L"])
    df["pct_diff"] = (df["R"] - df["L"]) / ((df["R"].abs() + df["L"].abs()) / 2) * 100
    return df


def _bar_pct(df, title, name):
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(df) + 2))
    y = np.arange(len(df))[::-1]
    colors = ["#c0392b" if v > 0 else "#2471a3" for v in df["pct_diff"]]
    ax.barh(y, df["pct_diff"], color=colors)
    for yi, v in zip(y, df["pct_diff"]):
        ax.text(v + (2 if v >= 0 else -2), yi, f"{v:+.0f}%", va="center",
                ha="left" if v >= 0 else "right", fontsize=9, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(df["metric"])
    ax.axvline(0, color="#333", lw=1)
    pad = max(df["pct_diff"].abs().max() * 1.3, 5)
    ax.set_xlim(-pad, pad)
    ax.set_xlabel("bilateral % diff   (R−L)/mean(|R|,|L|)×100     "
                  "[red = R higher, blue = L higher]")
    ax.set_title(title, fontweight="bold")
    ax.grid(alpha=0.2, axis="x")
    fig.tight_layout()
    return _savefig(fig, name)


def fig_P2U_summary(name="P02-U_bilateral_summary.png"):
    return _bar_pct(bilateral_metrics(), "P2-U  Bilateral comparison (R retest vs L) — P02", name)


def fig_P2U_A(name="P02-U-A_highlevel.png"):
    df = bilateral_metrics()
    key = ["peak |Δy| tier1 (cm)", "ratio @15N", "tier1 stiffness (N/cm)",
           "reach @15N (mm)", "shear G @12N (kPa)"]
    return _bar_pct(df[df.metric.isin(key)].reset_index(drop=True),
                    "P2-U-A  Bilateral — high-level metrics — P02", name)


def fig_P2U_B(name="P02-U-B_full.png"):
    return _bar_pct(bilateral_metrics(), "P2-U-B  Bilateral — full metric set — P02", name)


def fig_P2U_C(name="P02-U-C_heatmap.png"):
    """Heatmap of pct diff for force-dependent metrics across force levels."""
    tR, tL = _load("R"), _load("L")
    levels = [12, 15, "max"]
    met = ["|Δy| tier1", "|Δy| primary", "ratio"]
    M = np.zeros((len(met), len(levels)))
    for j, lv in enumerate(levels):
        dR = sample_at_force(tR, lv); dL = sample_at_force(tL, lv)
        for i, mname in enumerate(met):
            if mname == "|Δy| tier1":
                R = dR[(dR.tier == 1) & dR.primary]["dy_cm"].mean()
                L = dL[(dL.tier == 1) & dL.primary]["dy_cm"].mean()
            elif mname == "|Δy| primary":
                R = dR[dR.primary]["dy_cm"].mean(); L = dL[dL.primary]["dy_cm"].mean()
            else:
                R = np.median(dR[(dR.tier == 1) & dR.primary].eval("dy_cm/tip_cm"))
                L = np.median(dL[(dL.tier == 1) & dL.primary].eval("dy_cm/tip_cm"))
            M[i, j] = (R - L) / ((abs(R) + abs(L)) / 2) * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-60, vmax=60, aspect="auto")
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(["12 N", "15 N", "max F"])
    ax.set_yticks(range(len(met))); ax.set_yticklabels(met)
    for i in range(len(met)):
        for j in range(len(levels)):
            ax.text(j, i, f"{M[i,j]:+.0f}%", ha="center", va="center", fontsize=10)
    fig.colorbar(im, label="% diff (R−L)/mean×100")
    ax.set_title("P2-U-C  Bilateral % diff heatmap — P02", fontweight="bold")
    fig.tight_layout()
    return _savefig(fig, name)


# =========================================================================== #
# P2-V v2  Shear stress / strain / modulus (Y displacement)                    #
# =========================================================================== #

def fig_P2V_shear(name="P02-V_v2_shear_y_disp.png"):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    res = {role: shear_modulus(_load(role), 12) for role in ("R", "L")}
    labels = ["R (retest)", "L"]; cols = [SIDE_COLOR["R"], SIDE_COLOR["L"]]
    for ax, key, ylab, scale in [
        (axes[0], "tau_kPa", "shear stress τ (kPa)", 1),
        (axes[1], "gamma", "shear strain γ (–)", 1),
        (axes[2], "G_kPa", "shear modulus G (kPa)", 1)]:
        vals = [res["R"][key], res["L"][key]]
        ax.bar(labels, vals, color=cols)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3g}", ha="center", va="bottom", fontweight="bold")
        ax.set_ylabel(ylab); ax.grid(alpha=0.2, axis="y")
    axes[2].set_title(f"G: L / R ≈ {res['L']['G_kPa']/res['R']['G_kPa']:.1f}×",
                      fontsize=10)
    fig.suptitle("P2-V v2  Shear stress/strain/modulus (Y displacement) at 12 N — P02",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _savefig(fig, name)


# =========================================================================== #
# P2-W  Reach radius calculation diagram                                       #
# =========================================================================== #

def fig_P2W_reach_calc(name="P02-W_reach_radius_calc.png"):
    t = _load("R"); d = sample_at_force(t, 15); d = d[(d.side == t.primary) & d.primary]
    rest = classify(t).set_index("square_id")
    tcx, tcy = cal.thumb_midpoint(t.thumbs); ppc = t.cal[t.primary].px_per_cm
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    resp = d[d.dy_cm >= 0.2]
    for s in d["square_id"]:
        c = rest.loc[s]
        xmm = (c.cx_rest - tcx) / ppc * 10; ymm = (c.cy_rest - tcy) / ppc * 10
        val = d[d.square_id == s]["dy_cm"].iloc[0]
        ax.scatter(xmm, ymm, s=40 + 300 * val, color="#c0392b" if val >= 0.2 else "#bbb",
                   alpha=0.6, edgecolors="#333")
    rr = reach_radius(t, 15, 0.2)
    ax.add_patch(plt.Circle((0, 0), rr, fill=False, color="#c0392b", lw=2, ls="--"))
    ax.plot(0, 0, "k*", ms=18)
    ax.annotate(f"reach radius = {rr:.0f} mm", (0, 0), (rr * 0.4, rr * 0.6),
                arrowprops=dict(arrowstyle="->"), fontsize=11, fontweight="bold")
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xlabel("x from thumb (mm)"); ax.set_ylabel("y from thumb (mm)")
    ax.set_title("P2-W  Reach-radius calculation (R, 15 N) — P02\n"
                 "marker size ∝ |Δy|; reach = farthest speckle with |Δy| ≥ 0.2 cm",
                 fontweight="bold")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _savefig(fig, name)


# =========================================================================== #
# P2-X v2  Per-pull speckle snapshots, all speckles + tiers                    #
# =========================================================================== #

def fig_P2X_snapshots(name="P02-X_v2_all_speckles.png"):
    trials = [(_load("R"), "R"), (_load("L"), "L")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for rowi, (t, rlab) in enumerate(trials):
        cls = classify(t).set_index("square_id")
        tcx, tcy = cal.thumb_midpoint(t.thumbs)
        f15 = frame_at_force(t, 15); fmx = frame_at_force(t, "max")
        for col, pull in enumerate((1, 2, 3)):
            ax = axes[rowi, col]
            for half in TIER_EDGES_PX:
                for s in (-1, 1):
                    ax.axvline(tcx + s * half, color="#cdd7e0", lw=0.7, ls=":")
            p15 = t.speckle[t.speckle.frame == f15.get(pull, -1)].set_index("square_id")
            ppk = t.speckle[t.speckle.frame == fmx.get(pull, -1)].set_index("square_id")
            for sid, c in cls.iterrows():
                base = TIER_STYLE[int(c.tier)][1]
                col_s = (SIDE_COLOR[t.primary] if (c.primary and c.side == t.primary)
                         else "#9aa0a6")
                ax.scatter(c.cx_rest, c.cy_rest, s=base, facecolors="none",
                           edgecolors="#bbb", linewidths=0.8, zorder=2)
                if sid in ppk.index:
                    xp, yp = ppk.loc[sid, "cx"], ppk.loc[sid, "cy"]
                    if sid in p15.index:
                        ax.scatter(p15.loc[sid, "cx"], p15.loc[sid, "cy"], s=base,
                                   color=col_s, alpha=0.4, zorder=3)
                    ax.scatter(xp, yp, s=base, color=col_s, zorder=4,
                               edgecolors="#333", linewidths=0.4)
                    ax.annotate("", (xp, yp), (c.cx_rest, c.cy_rest),
                                arrowprops=dict(arrowstyle="->", color=col_s,
                                                lw=0.6, alpha=0.7), zorder=1)
            ax.plot(tcx, tcy, "k*", ms=12, zorder=5)
            ax.set_aspect("equal"); ax.invert_yaxis()
            ax.set_title(f"{rlab}-pull  pull {pull}", fontweight="bold")
            ax.set_xlabel("cx (px)"); ax.grid(alpha=0.15)
    fig.suptitle("P2-X v2  Per-pull speckle snapshots (rest → F15 → peak), all "
                 "speckles + tiers — P02", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _savefig(fig, name)


# =========================================================================== #
# P2-Y  Baseline-force-relative (ΔF) measurement                              #
# =========================================================================== #

def _baseline_force(trial, pull):
    seg = trial.force.loc[trial.force.contact_id == pull, FORCE_SIGNAL]
    return float(seg.iloc[0]) if len(seg) else np.nan


def fig_P2Y_baseline(name="P02-Y_baseline_relative.png",
                     csv="P02_delta_force.csv"):
    trials = [(_load("R"), "R"), (_load("L"), "L")]
    # build tier-1 |Δy| vs dF table across a fine force sweep
    recs = []
    sweep = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, "max"]
    for t, rlab in trials:
        base = {p: _baseline_force(t, p) for p in (1, 2, 3)}
        for lv in sweep:
            d = sample_at_force(t, lv)
            if d.empty:
                continue                      # this trial never reaches level lv
            d = d[(d.tier == 1) & d.primary]
            for r in d.itertuples():
                recs.append(dict(side=rlab, pull=r.pull, square_id=r.square_id,
                                 F=r.F, F_baseline=base[r.pull],
                                 dF=r.F - base[r.pull], dy_cm=r.dy_cm))
    tab = pd.DataFrame(recs, columns=["side", "pull", "square_id", "F",
                                      "F_baseline", "dF", "dy_cm"])
    tab.to_csv(os.path.join(CAT_DIR if os.path.isdir(CAT_DIR) else ma.ROOT, csv),
               index=False)
    os.makedirs(CAT_DIR, exist_ok=True)
    tab.to_csv(os.path.join(CAT_DIR, csv), index=False)

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.1])
    for rowi, (t, rlab) in enumerate(trials):
        base = {p: _baseline_force(t, p) for p in (1, 2, 3)}
        for col, pull in enumerate((1, 2, 3)):
            ax = fig.add_subplot(gs[rowi, col])
            sub = tab[(tab.side == rlab) & (tab.pull == pull)]
            for sid, g in sub.groupby("square_id"):
                g = g.sort_values("dF")
                ax.plot(g["dF"], g["dy_cm"], "-", color=SIDE_COLOR[rlab],
                        alpha=0.35, lw=0.8)
            ax.axvline(5, color="#444", ls="--", lw=1)
            ax.axvline(10, color="#444", ls=":", lw=1)
            ax.set_title(f"{rlab}-pull  pull {pull}   "
                         f"F_base={base[pull]:.1f} N", fontsize=9, fontweight="bold")
            if col == 0:
                ax.set_ylabel("tier1 |Δy| (cm)")
            ax.set_xlabel("ΔF = F − F_baseline (N)"); ax.grid(alpha=0.2)
    # bottom summary boxplot
    axb = fig.add_subplot(gs[2, :])
    specs = [("ΔF=+5", "dF", 5), ("ΔF=+10", "dF", 10), ("F=12", "F", 12),
             ("F=15", "F", 15)]
    data, labels, colors = [], [], []
    for rlab in ("R", "L"):
        for lab, coln, val in specs:
            sub = tab[tab.side == rlab]
            if sub.empty:
                continue
            idx = (sub[coln] - val).abs().groupby([sub.square_id, sub.pull]).idxmin()
            near = sub.loc[idx.values]
            arr = near["dy_cm"].to_numpy()
            if not len(arr):
                continue
            data.append(arr); labels.append(f"{rlab}\n{lab}")
            colors.append(SIDE_COLOR[rlab])
    if data:
        bp = axb.boxplot(data, patch_artist=True)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c); patch.set_alpha(0.55)
        axb.set_xticklabels(labels)
    else:
        axb.text(0.5, 0.5, "no force-sampled tier-1 data", ha="center",
                 va="center", transform=axb.transAxes, color="#888")
    axb.set_ylabel("tier1 |Δy| (cm)")
    axb.set_title("ΔF-relative vs absolute-F (pooled tier-1)", fontweight="bold")
    axb.grid(alpha=0.2, axis="y")
    fig.suptitle("P2-Y  Baseline-force-relative (ΔF) measurement — P02",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _savefig(fig, name)


# =========================================================================== #
# P2-Z  Shear stress/strain/modulus explainer                                 #
# =========================================================================== #

def fig_P2Z_explained(name="P02-Z_shear_explained.png"):
    rR = shear_modulus(_load("R"), 12); rL = shear_modulus(_load("L"), 12)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    txt = [
        ("Shear stress  τ = F / A",
         f"F = Fxy_global (tangential, in-plane)\n"
         f"A = thumb_chord × 20 mm (contact patch)\n\n"
         f"P02 @12 N:\n  R: chord {rR['chord_mm']:.0f} mm → τ {rR['tau_kPa']:.1f} kPa\n"
         f"  L: chord {rL['chord_mm']:.0f} mm → τ {rL['tau_kPa']:.1f} kPa"),
        ("Shear strain  γ = du/dy",
         f"surface approximation:\n"
         f"slope of |Δy|(mm) vs y-distance(mm)\n\n"
         f"P02 @12 N:\n  R: γ = {rR['gamma']:.4f}\n  L: γ = {rL['gamma']:.4f}\n\n"
         f"(steeper decay ⇒ larger γ ⇒ softer)"),
        ("Shear modulus  G = τ / γ",
         f"secant modulus at the chosen force\n\n"
         f"P02 @12 N:\n  R: G = {rR['G_kPa']:.0f} kPa\n  L: G = {rL['G_kPa']:.0f} kPa\n"
         f"  L / R ≈ {rL['G_kPa']/rR['G_kPa']:.1f}× stiffer"),
    ]
    for ax, (title, body) in zip(axes, txt):
        ax.axis("off")
        ax.text(0.5, 0.95, title, ha="center", va="top", fontsize=13,
                fontweight="bold", transform=ax.transAxes)
        ax.text(0.05, 0.78, body, ha="left", va="top", fontsize=11,
                family="monospace", transform=ax.transAxes)
    caveats = ("Assumptions & caveats:\n"
               "1. Contact area A is ASSUMED (chord × 20 mm) — ±25% in G.\n"
               "2. γ is a SURFACE shear-strain approximation (du/dy).\n"
               "3. Through-depth strain ignored; G is a 2-D surface estimate.\n"
               "4. Y-component vs magnitude ~ identical for tier 1.\n"
               "5. F is in-plane tangential (Fxy_global), not Fz.\n"
               "6. G is the SECANT modulus at the chosen force — nonlinear tissue "
               "means one G is misleading without stating F.")
    fig.text(0.05, 0.02, caveats, ha="left", va="bottom", fontsize=9,
             family="monospace")
    fig.suptitle("P2-Z  How shear stress, strain & modulus are computed — P02",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.2, 1, 0.95))
    return _savefig(fig, name)


# =========================================================================== #
# FN-1..FN-4 — notebook figures (per-trial, mode-aware)                        #
# =========================================================================== #

def trial_roles():
    """(role, label) for every loaded trial; pre/retest included when present."""
    if ma.retest_present():
        return [("R_pre", "R (pre)"), ("L", "L"), ("R", "R (retest)")]
    return [("R", "R"), ("L", "L")]


def fig_sel_tiers_rows(name="P02_FN1_tiers_rows_per_trial.png"):
    """FN-1 (P2-A form) — speckle selection in tiers & rows, one panel per trial."""
    roles = trial_roles()
    fig, axes = plt.subplots(1, len(roles), figsize=(6.5 * len(roles), 7),
                             squeeze=False)
    axes = axes[0]
    for ax, (role, lab) in zip(axes, roles):
        t = _load(role); rest = classify(t)
        tcx = rest.attrs["tcx"]; side = t.primary
        pxmm = t.cal[side].px_per_cm / 10.0
        prim = rest[rest.side == side]; other = rest[rest.side != side]
        for half, c in [(TIER_EDGES_PX[2], "#f3f6f9"),
                        (TIER_EDGES_PX[1], "#e8eef4"),
                        (TIER_EDGES_PX[0], "#dbe6f0")]:
            ax.axvspan(tcx - half, tcx + half, color=c, zorder=0)
        for half in TIER_EDGES_PX:
            for s in (-1, 1):
                ax.axvline(tcx + s * half, color="#9bb4c9", lw=0.8, ls=":", zorder=1)
        ax.axvline(tcx, color="#6b7b8c", lw=1.0, zorder=1)
        cy = prim.cy_rest; bmax = int(cy.max() // 50)
        # widen x so the non-stimulus cluster is visible (not clipped to primary)
        xlo = rest.cx_rest.min() - 60; xhi = rest.cx_rest.max() + 60
        xlab = prim.cx_rest.min() - 55
        for b in range(int(cy.min() // 50), bmax + 1):
            y0 = b * 50; ax.axhline(y0, color="#cfd6dd", lw=0.7, zorder=1)
            ax.text(xlab, y0 + 25, f"row {b + 9 - bmax}", va="center", ha="left",
                    fontsize=8, color="#55606b", zorder=5)
        ax.scatter(other.cx_rest, other.cy_rest, s=40, color="#8a9097",
                   edgecolors="#333", linewidths=0.4, alpha=0.9, zorder=2,
                   label="non-stimulus side")
        for tier in (1, 2, 3, 4):
            sub = prim[prim.tier == tier]
            if len(sub):
                c, sz, tl = TIER_STYLE[tier]
                ax.scatter(sub.cx_rest, sub.cy_rest, s=sz, color=c,
                           edgecolors="#333", linewidths=0.5, zorder=3, label=tl)
        bg = t.thumbs[t.thumbs.stage == "begin"]
        ax.scatter(bg.x, bg.y, marker="*", s=160, color="#111", zorder=4,
                   label="thumbs (begin)")
        ax.set_aspect("equal"); ax.set_xlim(xlo, xhi); ax.invert_yaxis()
        ax.set_title(f"{lab} — side {side}\n{pxmm:.2f} px/mm   "
                     f"rows {int(prim.row.min())}–{int(prim.row.max())}",
                     fontsize=10, fontweight="bold")
        ax.set_xlabel("cx_rest (px) — thumb col centred"); ax.grid(alpha=0.12)
        ax.legend(loc="lower right", fontsize=7)
    axes[0].set_ylabel("cy_rest (px) — head up, row 9 bottom")
    fig.suptitle("FN-1  Speckle selection: tiers & rows (per trial) — P02",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name)


def fig_rest_max_snapshots(role, name=None):
    """FN-2 (P2-X form) — per-pull speckles rest → max movement + thumb, one trial."""
    import matplotlib.lines as mlines
    t = _load(role)
    cls = classify(t).set_index("square_id")
    tcx, tcy = cal.thumb_midpoint(t.thumbs)
    fmx = frame_at_force(t, "max")
    pulls = [p for p in (1, 2, 3) if p in fmx]
    fig, axes = plt.subplots(1, len(pulls), figsize=(5.2 * len(pulls), 6),
                             squeeze=False)
    axes = axes[0]
    for ax, pull in zip(axes, pulls):
        for half in TIER_EDGES_PX:
            for s in (-1, 1):
                ax.axvline(tcx + s * half, color="#cdd7e0", lw=0.7, ls=":")
        ppk = t.speckle[t.speckle.frame == fmx[pull]].set_index("square_id")
        for sid, c in cls.iterrows():
            base = TIER_STYLE[int(c.tier)][1]
            col_s = (SIDE_COLOR[t.primary] if (c.primary and c.side == t.primary)
                     else "#9aa0a6")
            ax.scatter(c.cx_rest, c.cy_rest, s=base, facecolors="none",
                       edgecolors="#bbb", linewidths=0.8, zorder=2)
            if sid in ppk.index:
                xp, yp = ppk.loc[sid, "cx"], ppk.loc[sid, "cy"]
                ax.scatter(xp, yp, s=base, color=col_s, zorder=4,
                           edgecolors="#333", linewidths=0.4)
                ax.annotate("", (xp, yp), (c.cx_rest, c.cy_rest),
                            arrowprops=dict(arrowstyle="->", color=col_s,
                                            lw=0.6, alpha=0.7), zorder=1)
        bg = t.thumbs[(t.thumbs.stage == "begin") & (t.thumbs.pull == pull)]
        ax.scatter(bg.x, bg.y, marker="*", s=170, color="#111", zorder=5)
        ax.plot(tcx, tcy, "k+", ms=8, zorder=5)
        ax.set_aspect("equal"); ax.invert_yaxis()
        ax.set_title(f"pull {pull}", fontweight="bold")
        ax.set_xlabel("cx (px)"); ax.grid(alpha=0.15)
    axes[0].set_ylabel("cy (px)")
    pr = [mlines.Line2D([], [], marker="o", ls="", mfc="none", mec="#bbb",
                        label="rest"),
          mlines.Line2D([], [], marker="o", ls="", mfc=SIDE_COLOR[t.primary],
                        mec="#333", label="max movement"),
          mlines.Line2D([], [], marker="*", ls="", mfc="#111", mec="#111",
                        ms=12, label="thumb (begin)")]
    axes[-1].legend(handles=pr, loc="lower right", fontsize=7.5)
    fig.suptitle(f"FN-2  Per-pull speckles rest → max + thumb — {role} "
                 f"(side {t.primary}) — P02", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name or f"P02_FN2_rest_max_{role.lower()}.png")


def fig_rest_max_all(name=None):
    """Build FN-2 for every loaded trial; return the last path."""
    paths = [fig_rest_max_snapshots(role) for role, _ in trial_roles()]
    return paths[-1]


def _pull_stiffness(t, pull):
    """Loading-phase slope of F vs probe-tip disp (N/cm) for one pull."""
    f = t.force[t.force.contact_id == pull]
    d = probe_tip_disp(t); d = d[d.contact_id == pull]
    if len(f) < 4 or len(d) < 2:
        return np.nan
    F = f[FORCE_SIGNAL].to_numpy()
    tipc = np.interp(f["t_s"].to_numpy(), d["t_s"].to_numpy(),
                     d["tip_disp_cm"].to_numpy())
    k = int(np.argmax(F))
    if k < 3 or np.ptp(tipc[:k + 1]) < 1e-6:
        return np.nan
    return float(np.polyfit(tipc[:k + 1], F[:k + 1], 1)[0])


def fig_probe_overview(name="P02_FN3_probe_overview.png"):
    """FN-3 (P2-L + P2-O3 form) — per-pull F–d traces + peakF/disp/stiffness boxplots."""
    roles = trial_roles()
    fig = plt.figure(figsize=(5 * max(len(roles), 3), 9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.32)
    top = gs[0].subgridspec(1, len(roles), wspace=0.25)
    bot = gs[1].subgridspec(1, 3, wspace=0.3)

    peakF, peakD, stiff, labs, cols = [], [], [], [], []
    for i, (role, lab) in enumerate(roles):
        t = _load(role); tip = probe_tip_disp(t)
        ax = fig.add_subplot(top[0, i])
        pf, pd_, ks = [], [], []
        for j, p in enumerate((1, 2, 3)):
            f = t.force[t.force.contact_id == p]; d = tip[tip.contact_id == p]
            if not len(f) or not len(d):
                continue
            tipc = np.interp(f["t_s"].to_numpy(), d["t_s"].to_numpy(),
                             d["tip_disp_cm"].to_numpy())
            ax.plot(tipc, f[FORCE_SIGNAL].to_numpy(), color=ma.PULL_COLORS[j],
                    lw=1.3, label=f"pull {p}")
            pf.append(float(f[FORCE_SIGNAL].max()))
            pd_.append(float(d["tip_disp_cm"].max()))
            k = _pull_stiffness(t, p)
            if np.isfinite(k):
                ks.append(k)
        ax.set_title(f"{lab} — side {t.primary}", fontweight="bold", fontsize=10)
        ax.set_xlabel("probe tip disp (cm)"); ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        if i == 0:
            ax.set_ylabel(f"force {FORCE_SIGNAL} (N)")
        peakF.append(pf or [np.nan]); peakD.append(pd_ or [np.nan])
        stiff.append(ks or [np.nan]); labs.append(lab)
        cols.append(SIDE_COLOR[t.primary])

    for ax, vals, ylab, title in [
            (fig.add_subplot(bot[0, 0]), peakF, "peak F (N)", "peak force"),
            (fig.add_subplot(bot[0, 1]), peakD, "peak tip disp (cm)", "peak displacement"),
            (fig.add_subplot(bot[0, 2]), stiff, "stiffness (N/cm)", "probe stiffness")]:
        bp = ax.boxplot(vals, patch_artist=True, widths=0.55)
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(0.55)
        for i, v in enumerate(vals):
            ax.scatter([i + 1] * len(v), v, s=18, color="#333", zorder=3)
        ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(labs)
        ax.set_ylabel(ylab); ax.set_title(title, fontweight="bold", fontsize=10)
        ax.grid(alpha=0.2, axis="y")
    fig.suptitle("FN-3  Probe overview: per-pull F–d traces + peak F / displacement / "
                 "stiffness — P02", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _savefig(fig, name)


def _loglin_fit(d_mm, u_mm):
    """Transmission fit = ordinary least-squares linear regression of ln(disp)
    on distance:  ln u = ln A - d/lambda.  So the *decay constant* lambda is
    just -1/slope of that straight line, and A is exp(intercept).

    Returns dict(A, lam, slope, intercept, r2, n) or None if too few points.
    lambda (mm) = distance over which displacement falls to 1/e (~37%).
    """
    ok = u_mm > 0.1
    if ok.sum() < 3:
        return None
    x = np.asarray(d_mm)[ok]; y = np.log(np.asarray(u_mm)[ok])
    slope, intercept = np.polyfit(x, y, 1)
    yhat = slope * x + intercept
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    lam = -1.0 / slope if slope < 0 else np.nan
    return dict(A=float(np.exp(intercept)), lam=float(lam), slope=float(slope),
                intercept=float(intercept), r2=float(r2), n=int(ok.sum()))


def _trans_points(t, lv, tiers):
    """(y-distance mm, |Δy| mm) for primary speckles in `tiers` at force `lv`."""
    rest = classify(t).set_index("square_id")
    d = sample_at_force(t, lv)
    d = d[(d.side == t.primary) & d.primary & d.tier.isin(tiers)]
    if not len(d):
        return np.array([]), np.array([])
    yd = np.array([ydist_mm(t, rest.loc[s, "cy_rest"], t.primary)
                   for s in d.square_id]).ravel()
    return yd, d["dy_cm"].to_numpy() * 10.0


def fig_transmission_by_force(name="P02_FN4_transmission_by_force.png",
                              tiers=(1, 2, 3), tier_label="tiers 1–3 (primary)"):
    """FN-4 (P2-D form) — speckle-matched transmission fit at each force level.

    The transmission *fit* is an OLS linear regression of ln|Δy| on y-distance
    (top-right panel shows this explicitly); the exponential curve disp =
    A·e^(−d/λ) is that same line in linear space, and λ = −1/slope is the decay
    length constant. Primary speckles only (no non-stimulus); `tiers` selects
    which primary tiers are pooled.
    """
    roles = trial_roles()
    levels = [12, 15, "max"]
    lvcol = {12: "#74add1", 15: "#4575b4", "max": "#313695"}
    mrole = "R" if ma.retest_present() else roles[0][0]
    fig = plt.figure(figsize=(6 * len(roles), 13))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.8, 1.05, 0.72], hspace=0.42)
    topgs = gs[0].subgridspec(1, 2, wspace=0.2, width_ratios=[1.35, 1])

    # (top-left) how each force level is sampled
    axm = fig.add_subplot(topgs[0, 0])
    t0 = _load(mrole)
    tf = t0.force["t_s"].to_numpy(); F = t0.force[FORCE_SIGNAL].to_numpy()
    cid = t0.force["contact_id"].to_numpy()
    axm.plot(tf, F, color="#333", lw=1.0)
    for lv in (12, 15):
        axm.axhline(lv, color=lvcol[lv], ls="--", lw=1, label=f"{lv} N")
    first = True
    for p in (1, 2, 3):
        w = np.where(cid == p)[0]
        if not len(w):
            continue
        Fw = F[w]; kpk = int(np.argmax(Fw))
        axm.scatter(tf[w[kpk]], Fw[kpk], color=lvcol["max"], s=50, zorder=5,
                    marker="^", label="max F" if first else None)
        for lv in (12, 15):
            hit = np.where(Fw[:kpk + 1] >= lv)[0]
            if len(hit):
                axm.scatter(tf[w[hit[0]]], lv, color=lvcol[lv], s=40, zorder=5,
                            edgecolors="#111")
        first = False
    axm.set_title(f"How each force level is sampled ({mrole}): first loading "
                  "crossing → synced camera frame → |Δy|",
                  fontweight="bold", fontsize=9.5)
    axm.set_xlabel("probe time t_s (s)"); axm.set_ylabel(f"{FORCE_SIGNAL} (N)")
    axm.grid(alpha=0.2); axm.legend(fontsize=8, loc="upper right")

    # (top-right) the fit itself: OLS linear regression of ln|Δy| on distance
    axd = fig.add_subplot(topgs[0, 1])
    yd, u = _trans_points(t0, "max", tiers)
    fit = _loglin_fit(yd, u)
    ok = u > 0.1
    axd.scatter(yd[ok], np.log(u[ok]), s=24, color=lvcol["max"], alpha=0.6,
                edgecolors="#333", linewidths=0.3)
    if fit:
        xs = np.linspace(0, yd.max(), 50)
        axd.plot(xs, fit["slope"] * xs + fit["intercept"], color="#111", lw=2)
        axd.text(0.04, 0.06,
                 f"ln|Δy| = {fit['intercept']:.2f} − d/{fit['lam']:.0f}\n"
                 f"slope = {fit['slope']:.4f} mm⁻¹\n"
                 f"λ = −1/slope = {fit['lam']:.0f} mm\n"
                 f"R² = {fit['r2']:.2f}  (n={fit['n']})",
                 transform=axd.transAxes, fontsize=8.5, va="bottom",
                 family="monospace",
                 bbox=dict(boxstyle="round", fc="#f5f7fa", ec="#bbb"))
    axd.set_title(f"The fit = OLS linear regression in log space ({mrole}, max F)",
                  fontweight="bold", fontsize=9.5)
    axd.set_xlabel("y-distance from thumb (mm)"); axd.set_ylabel("ln |Δy|  (mm)")
    axd.grid(alpha=0.25)

    # (bottom) transmission fits per trial, one exp curve per force level
    bot = gs[1].subgridspec(1, len(roles), wspace=0.25)
    for i, (role, lab) in enumerate(roles):
        ax = fig.add_subplot(bot[0, i])
        t = _load(role)
        for lv in levels:
            yd, u = _trans_points(t, lv, tiers)
            if not len(yd):
                continue
            c = lvcol[lv]; lvl = "max F" if lv == "max" else f"{lv} N"
            ax.scatter(yd, u, s=26, color=c, alpha=0.55, edgecolors="#333",
                       linewidths=0.3)
            fit = _loglin_fit(yd, u)
            if fit and np.isfinite(fit["lam"]):
                xs = np.linspace(0, yd.max(), 100)
                ax.plot(xs, fit["A"] * np.exp(-xs / fit["lam"]), color=c, lw=2,
                        label=f"{lvl}:  λ={fit['lam']:.0f} mm, R²={fit['r2']:.2f}")
            else:
                ax.plot([], [], color=c, label=lvl)
        ax.set_title(f"{lab} — side {t.primary}", fontweight="bold", fontsize=10)
        ax.set_xlabel("y-distance from thumb (mm)"); ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, title=tier_label, title_fontsize=7.5)
        if i == 0:
            ax.set_ylabel("speckle |Δy| at force (mm)")

    # (row 3) bilateral boxplot — R vs L transmitted |Δy| at each force level
    import matplotlib.patches as mpatches
    axb = fig.add_subplot(gs[2])
    tR = _load("R"); tL = _load("L")
    rlab = "R (retest)" if ma.retest_present() else "R"
    for k, lv in enumerate(levels):
        _, uR = _trans_points(tR, lv, tiers)
        _, uL = _trans_points(tL, lv, tiers)
        for u, off, side in [(uR, -0.19, "R"), (uL, 0.19, "L")]:
            if not len(u):
                continue
            bp = axb.boxplot([u], positions=[k + off], widths=0.33,
                             patch_artist=True, manage_ticks=False)
            bp["boxes"][0].set_facecolor(SIDE_COLOR[side])
            bp["boxes"][0].set_alpha(0.6)
            bp["medians"][0].set_color("#111")
        if len(uR) and len(uL):
            mr, ml = np.median(uR), np.median(uL)
            pct = (mr - ml) / (0.5 * (abs(mr) + abs(ml))) * 100
            ytxt = max(np.percentile(uR, 90), np.percentile(uL, 90)) * 1.08
            axb.text(k, ytxt, f"R−L {pct:+.0f}%", ha="center",
                     fontsize=9, fontweight="bold", color="#333")
    axb.set_xticks(range(len(levels)))
    axb.set_xticklabels(["12 N", "15 N", "max F"])
    axb.set_ylabel("speckle |Δy| (mm)")
    axb.set_title(f"Bilateral transmission: {rlab} vs L per force level "
                  "(primary speckles)", fontweight="bold", fontsize=10)
    axb.grid(alpha=0.2, axis="y")
    axb.legend(handles=[mpatches.Patch(color=SIDE_COLOR["R"], alpha=0.6, label=rlab),
                        mpatches.Patch(color=SIDE_COLOR["L"], alpha=0.6, label="L")],
               fontsize=8, loc="upper right")

    fig.suptitle(f"FN-4  Speckle-matched transmission fit at each force level — "
                 f"{tier_label}   (disp = A·e^(−d/λ), λ = −1/slope of ln|Δy| vs d) — P02",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _savefig(fig, name)


def fig_transmission_tier1(name="P02_FN4b_transmission_tier1.png"):
    """FN-4b — same transmission fit using TIER-1 speckles only (central column)."""
    return fig_transmission_by_force(name=name, tiers=(1,),
                                     tier_label="tier 1 only (primary)")


# --------------------------------------------------------------------------- #
BUILDERS = [
    ("FN-1", fig_sel_tiers_rows),
    ("FN-2", fig_rest_max_all),
    ("FN-3", fig_probe_overview),
    ("FN-4", fig_transmission_by_force),
    ("FN-4b", fig_transmission_tier1),
    ("P2-A", fig_P2A_row_definition),
    ("P2-B", fig_P2B_peak_by_row_tiers),
    ("P2-C", fig_P2C_by_row_force),
    ("P2-D", fig_P2D_transmission),
    ("P2-E", fig_P2E_consistency),
    ("P2-G", fig_P2G_diagnostic),
    ("P2-H", fig_P2H_probe_3d),
    ("P2-I", fig_P2I_within_row_tier),
    ("P2-J", fig_P2J_y_decay),
    ("P2-K", fig_P2K_x_decay),
    ("P2-L", fig_P2L_fd),
    ("P2-M", fig_P2M_speckle_vs_probe),
    ("P2-N", fig_P2N_ratio_box),
    ("P2-P", fig_P2P_ratio_vs_ydist),
    ("P2-R", fig_P2R_reach),
    ("P2-S", fig_P2S_nonstim),
    ("P2-T", fig_P2T_stiffness),
    ("P2-T2a", fig_P2T2_tier1),
    ("P2-T2b", fig_P2T2_tier2),
    ("P2-U", fig_P2U_summary),
    ("P2-U-A", fig_P2U_A),
    ("P2-U-B", fig_P2U_B),
    ("P2-U-C", fig_P2U_C),
    ("P2-V2", fig_P2V_shear),
    ("P2-W", fig_P2W_reach_calc),
    ("P2-X2", fig_P2X_snapshots),
    ("P2-Y", fig_P2Y_baseline),
    ("P2-Z", fig_P2Z_explained),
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
