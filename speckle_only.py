#!/usr/bin/env python3
"""
Speckle-only pipeline — manual (hand-delivered) pulls, no linked force data.
===========================================================================

The manual set (``ManualSpeckleData/``) has the SAME speckle schema as the
instrumented set (``SpeckleData/``) but no probe / force / flock recordings,
because the pull is delivered by hand rather than by our instrument. This
module keeps every measure and figure that needs only speckle tracking, and
reuses the *identical* calibration / tier / row / peak / transmission helpers
from ``catalog`` so numbers translate one-to-one between the two sets.

What carries over (speckle-only):
  * per-side stencil px->cm calibration and the calibration diagnostic
  * tier (T1/T2/T3 + non-stim) and bottom-up 50-px row definition
  * per-pull snapshots: rest -> PEAK movement + thumb placement
  * peak |Δy| by row x tier, and per-speckle consistency across pulls
  * transmission fit: peak |Δy| vs y-distance, disp = A·e^(-d/λ)
    (fit = OLS linear regression of ln|Δy| on distance, λ = -1/slope)
  * non-stimulus side drop-off
  * bilateral (R vs L) %-diff summary of the speckle-only metrics

What is dropped (needs force): everything sampled "at a force level"
(sample_at_force, F-d traces, speckle/probe ratio, stiffness N/cm, shear G,
clock sync). "Max movement" here means each pull's PEAK speckle displacement
inside its contact window, not the force peak.
"""

from __future__ import annotations

import os
import glob

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches

import calibration as cal
import massage_analysis as ma            # reuse _tokens for discovery
import catalog as cat                    # reuse the speckle-only helpers

TIER_EDGES_PX = cat.TIER_EDGES_PX
TIER_STYLE = cat.TIER_STYLE
SIDE_COLOR = cat.SIDE_COLOR

# Filled by configure():
DIR: str = ""
CAT_DIR: str = ""
PARTICIPANT: str = "P2"
TRIALS: list = []                        # [(role, label, SpeckleTrial)]


# --------------------------------------------------------------------------- #
# Speckle-only trial                                                          #
# --------------------------------------------------------------------------- #

class SpeckleTrial:
    """Duck-types enough of ma.Trial for the catalog speckle helpers:
    .speckle .events .thumbs .cal .primary  (no force / flock)."""

    def __init__(self, label: str, stem: str, folder: str):
        self.label = label
        self.speckle_stem = stem
        self.slug = stem.lower()
        self.folder = folder
        self.speckle = self.events = self.thumbs = None
        self.cal = self.primary = None

    def load(self) -> "SpeckleTrial":
        f = lambda suf: os.path.join(self.folder, f"{self.speckle_stem}{suf}")
        self.speckle = pd.read_csv(f("_raw.csv"))
        self.events = pd.read_csv(f("_events.csv"))
        self.thumbs = pd.read_csv(f("_thumbs.csv"))
        self.cal = cal.calibrate_trial(self.speckle, self.thumbs)
        tcx, _ = cal.thumb_midpoint(self.thumbs)
        self.primary = cal.primary_side(self.cal, tcx)
        scale = {s: c.px_per_cm for s, c in self.cal.items()}
        self.speckle["disp_cm"] = (self.speckle["disp_px"]
                                   / self.speckle["side"].map(scale))
        return self


def configure(manual_dir: str):
    """Point the speckle-only pipeline at a ManualSpeckleData folder."""
    global DIR, CAT_DIR, PARTICIPANT, TRIALS
    DIR = manual_dir if os.path.isabs(manual_dir) else os.path.join(ma.HERE, manual_dir)
    CAT_DIR = os.path.join(DIR, "catalog")
    stems = sorted(os.path.basename(p)[:-len("_raw.csv")]
                   for p in glob.glob(os.path.join(DIR, "*_raw.csv")))
    PARTICIPANT = (os.path.basename(stems[0]).split("-")[0].upper() if stems else "P2")
    TRIALS = []
    for s in stems:
        side = ma._tokens(s)["side"] or "?"
        role = side if side in ("R", "L") else "?"
        label = f"{'Right' if side == 'R' else 'Left' if side == 'L' else side} (manual)"
        TRIALS.append((role, label, SpeckleTrial(label, s, DIR)))
    # R first (red), then L (blue), to match the instrumented figures
    TRIALS.sort(key=lambda rt: {"R": 0, "L": 1}.get(rt[0], 2))
    return TRIALS


def check_files(verbose: bool = True) -> dict:
    """Confirm the three required speckle files exist for each discovered trial."""
    rep = {}
    for role, label, t in TRIALS:
        status = {suf: os.path.exists(os.path.join(DIR, f"{t.speckle_stem}{suf}"))
                  for suf in ("_raw.csv", "_events.csv", "_thumbs.csv")}
        rep[role] = dict(label=label, stem=t.speckle_stem,
                         present=all(status.values()), status=status)
    if verbose:
        print(f"Speckle-file check  —  {DIR}")
        for role, label, t in TRIALS:
            r = rep[role]
            print(f"  [{'OK ' if r['present'] else 'MISSING':>7}] {role:3s} {label}"
                  f"   ({t.speckle_stem})")
            for suf, ok in r["status"].items():
                if not ok:
                    print(f"            └─ missing {t.speckle_stem}{suf}")
    return rep


def _loaded():
    out = []
    for role, label, t in TRIALS:
        if t.speckle is None:
            t.load()
        out.append((role, label, t))
    return out


def _save(fig, name: str) -> str:
    name = name.replace("P2_", f"{PARTICIPANT}_")
    os.makedirs(CAT_DIR, exist_ok=True)
    p = os.path.join(CAT_DIR, name)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def _far_row(trial) -> int:
    rest = cat.classify(trial); pr = rest[rest.side == trial.primary]
    _, tcy = cal.thumb_midpoint(trial.thumbs)
    return int(pr.groupby("row")["cy_rest"].mean().sub(tcy).abs().idxmax())


def peak_frame(trial, pull: int) -> int:
    """Frame of PEAK mean primary-side displacement inside a pull's contact
    window (the speckle-only stand-in for 'max movement')."""
    ev = trial.events.pivot(index="pull", columns="type", values="frame")
    cs, ce = int(ev.loc[pull, "contact_start"]), int(ev.loc[pull, "contact_end"])
    seg = trial.speckle[(trial.speckle.frame >= cs) & (trial.speckle.frame <= ce)
                        & (trial.speckle.side == trial.primary)]
    g = seg.groupby("frame")["disp_px"].mean()
    return int(g.idxmax()) if len(g) else cs


# --------------------------------------------------------------------------- #
# Core — speckle displacement vs camera time, with contact windows            #
# --------------------------------------------------------------------------- #

def fig_disp_time(name="P2_MS0_disp_time.png"):
    tl = _loaded()
    fig, axes = plt.subplots(len(tl), 1, figsize=(11, 3.6 * len(tl)),
                             squeeze=False, sharex=False)
    for ax, (role, label, t) in zip(axes[:, 0], tl):
        ev = t.events.pivot(index="pull", columns="type", values="frame")
        prim = t.speckle[(t.speckle.side == t.primary)]
        g = prim.groupby("t_sec")["disp_cm"].mean()
        ax.plot(g.index, g.values, color=SIDE_COLOR.get(t.primary, "#444"), lw=1.3)
        f2t = t.speckle.drop_duplicates("frame").set_index("frame")["t_sec"]
        for pull in ev.index:
            cs, ce = ev.loc[pull, "contact_start"], ev.loc[pull, "contact_end"]
            if cs in f2t.index and ce in f2t.index:
                ax.axvspan(f2t[cs], f2t[ce], color="#f0c27b", alpha=0.35, zorder=0)
                ax.text((f2t[cs] + f2t[ce]) / 2, ax.get_ylim()[1] * 0.92,
                        f"pull {pull}", ha="center", fontsize=8, color="#8a6d3b")
        ax.set_title(f"{label} — side {t.primary}", fontweight="bold", fontsize=10)
        ax.set_ylabel("mean primary |disp| (cm)"); ax.grid(alpha=0.2)
    axes[-1, 0].set_xlabel("camera time t_sec (s)")
    fig.suptitle(f"MS-0  Speckle displacement vs time (3 pulls / trial) — "
                 f"{PARTICIPANT} (manual)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# MS-1 — tiers & rows selection per trial (= FN-1 / P2-A), non-stim shown      #
# --------------------------------------------------------------------------- #

def fig_tiers_rows(name="P2_MS1_tiers_rows.png"):
    tl = _loaded()
    fig, axes = plt.subplots(1, len(tl), figsize=(6.5 * len(tl), 7), squeeze=False)
    for ax, (role, label, t) in zip(axes[0], tl):
        rest = cat.classify(t); tcx = rest.attrs["tcx"]; side = t.primary
        pxmm = t.cal[side].px_per_cm / 10.0
        prim = rest[rest.side == side]; other = rest[rest.side != side]
        for half, c in [(TIER_EDGES_PX[2], "#f3f6f9"), (TIER_EDGES_PX[1], "#e8eef4"),
                        (TIER_EDGES_PX[0], "#dbe6f0")]:
            ax.axvspan(tcx - half, tcx + half, color=c, zorder=0)
        for half in TIER_EDGES_PX:
            for s in (-1, 1):
                ax.axvline(tcx + s * half, color="#9bb4c9", lw=0.8, ls=":", zorder=1)
        ax.axvline(tcx, color="#6b7b8c", lw=1.0, zorder=1)
        cy = prim.cy_rest; bmax = int(cy.max() // 50)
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
                c, sz, tlab = TIER_STYLE[tier]
                ax.scatter(sub.cx_rest, sub.cy_rest, s=sz, color=c,
                           edgecolors="#333", linewidths=0.5, zorder=3, label=tlab)
        bg = t.thumbs[t.thumbs.stage == "begin"]
        ax.scatter(bg.x, bg.y, marker="*", s=160, color="#111", zorder=4,
                   label="thumbs (begin)")
        ax.set_aspect("equal"); ax.set_xlim(xlo, xhi); ax.invert_yaxis()
        ax.set_title(f"{label} — side {side}\n{pxmm:.2f} px/mm   "
                     f"rows {int(prim.row.min())}–{int(prim.row.max())}",
                     fontsize=10, fontweight="bold")
        ax.set_xlabel("cx_rest (px) — thumb col centred"); ax.grid(alpha=0.12)
        ax.legend(loc="lower right", fontsize=7)
    axes[0][0].set_ylabel("cy_rest (px) — head up, row 9 bottom")
    fig.suptitle(f"MS-1  Speckle selection: tiers & rows — {PARTICIPANT} (manual)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# MS-2 — per-pull speckles rest -> PEAK movement + thumb (= FN-2 / P2-X)       #
# --------------------------------------------------------------------------- #

def fig_rest_peak(role, name=None):
    t = dict((r, (lab, tr)) for r, lab, tr in _loaded())[role]
    label, trial = t
    cls = cat.classify(trial).set_index("square_id")
    tcx, tcy = cal.thumb_midpoint(trial.thumbs)
    pulls = sorted(trial.events["pull"].unique())
    fig, axes = plt.subplots(1, len(pulls), figsize=(5.2 * len(pulls), 6),
                             squeeze=False)
    for ax, pull in zip(axes[0], pulls):
        fr = peak_frame(trial, pull)
        for half in TIER_EDGES_PX:
            for s in (-1, 1):
                ax.axvline(tcx + s * half, color="#cdd7e0", lw=0.7, ls=":")
        ppk = trial.speckle[trial.speckle.frame == fr].set_index("square_id")
        for sid, c in cls.iterrows():
            base = TIER_STYLE[int(c.tier)][1]
            col_s = (SIDE_COLOR[trial.primary] if (c.primary and c.side == trial.primary)
                     else "#9aa0a6")
            ax.scatter(c.cx_rest, c.cy_rest, s=base, facecolors="none",
                       edgecolors="#bbb", linewidths=0.8, zorder=2)
            if sid in ppk.index:
                xp, yp = ppk.loc[sid, "cx"], ppk.loc[sid, "cy"]
                ax.scatter(xp, yp, s=base, color=col_s, zorder=4,
                           edgecolors="#333", linewidths=0.4)
                ax.annotate("", (xp, yp), (c.cx_rest, c.cy_rest),
                            arrowprops=dict(arrowstyle="->", color=col_s, lw=0.6,
                                            alpha=0.7), zorder=1)
        bg = trial.thumbs[(trial.thumbs.stage == "begin") & (trial.thumbs.pull == pull)]
        ax.scatter(bg.x, bg.y, marker="*", s=170, color="#111", zorder=5)
        ax.plot(tcx, tcy, "k+", ms=8, zorder=5)
        ax.set_aspect("equal"); ax.invert_yaxis()
        ax.set_title(f"pull {pull}", fontweight="bold")
        ax.set_xlabel("cx (px)"); ax.grid(alpha=0.15)
    axes[0][0].set_ylabel("cy (px)")
    pr = [mlines.Line2D([], [], marker="o", ls="", mfc="none", mec="#bbb", label="rest"),
          mlines.Line2D([], [], marker="o", ls="", mfc=SIDE_COLOR[trial.primary],
                        mec="#333", label="peak movement"),
          mlines.Line2D([], [], marker="*", ls="", mfc="#111", mec="#111", ms=12,
                        label="thumb (begin)")]
    axes[0][-1].legend(handles=pr, loc="lower right", fontsize=7.5)
    fig.suptitle(f"MS-2  Per-pull speckles rest → peak + thumb — {label} "
                 f"(side {trial.primary}) — {PARTICIPANT}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, name or f"P2_MS2_rest_peak_{role.lower()}.png")


def fig_rest_peak_all():
    paths = [fig_rest_peak(role) for role, _, _ in TRIALS]
    return paths[-1]


# --------------------------------------------------------------------------- #
# MS-3 — peak |Δy| by row x tier (= P2-B)                                      #
# --------------------------------------------------------------------------- #

def fig_peak_by_row_tier(name="P2_MS3_peak_by_row_tier.png"):
    tl = _loaded()
    fig, axes = plt.subplots(1, len(tl), figsize=(6.5 * len(tl), 5), sharey=True,
                             squeeze=False)
    for ax, (role, label, t) in zip(axes[0], tl):
        pk = cat.peak_disp(t); pk = pk[(pk.side == t.primary) & pk.primary]
        agg = pk.groupby(["row", "tier"])["peak_dy_cm"].agg(["mean", "std"]).reset_index()
        rows = sorted(pk["row"].unique()); width = 0.25
        for j, tier in enumerate((1, 2, 3)):
            sub = agg[agg.tier == tier].set_index("row").reindex(rows)
            x = np.arange(len(rows)) + (j - 1) * width
            ax.bar(x, sub["mean"], width, yerr=sub["std"], capsize=2,
                   color=TIER_STYLE[tier][0], label=TIER_STYLE[tier][2])
        ax.set_xticks(np.arange(len(rows))); ax.set_xticklabels(rows)
        ax.set_title(f"{label} — side {t.primary}", fontweight="bold")
        ax.set_xlabel("row (bottom-up, 9 = bottom)"); ax.grid(alpha=0.2, axis="y")
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel("peak |Δy| (cm)")
    fig.suptitle(f"MS-3  Peak displacement by row × tier — {PARTICIPANT} (manual)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# MS-4 — per-speckle consistency across pulls (= P2-E)                         #
# --------------------------------------------------------------------------- #

def fig_consistency(name="P2_MS4_consistency.png"):
    tl = _loaded()
    fig, axes = plt.subplots(1, len(tl), figsize=(6.5 * len(tl), 5), sharey=True,
                             squeeze=False)
    for ax, (role, label, t) in zip(axes[0], tl):
        pk = cat.peak_disp(t); pk = pk[(pk.side == t.primary) & pk.primary]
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
        ax.set_title(f"{label} — side {t.primary}   (median speckle CV "
                     f"{np.median(cvs):.0f}%)", fontweight="bold")
        ax.set_xlabel("pull"); ax.set_xticks(sorted(pk['pull'].unique())); ax.grid(alpha=0.2)
    axes[0][0].set_ylabel("peak |Δy| (cm)")
    for tier in (1, 2, 3):
        axes[0][0].plot([], [], "-o", color=TIER_STYLE[tier][0], label=TIER_STYLE[tier][2])
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"MS-4  Per-speckle consistency across pulls — {PARTICIPANT} (manual)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# MS-5 — transmission fit at peak + bilateral boxplot (= P2-D + FN-4 at peak)  #
# --------------------------------------------------------------------------- #

def _peak_points(trial, tiers):
    pk = cat.peak_disp(trial)
    pk = pk[(pk.side == trial.primary) & pk.primary & pk.tier.isin(tiers)]
    rest = cat.classify(trial).set_index("square_id")
    yd = np.array([cat.ydist_mm(trial, rest.loc[s, "cy_rest"], trial.primary)
                   for s in pk.square_id]).ravel()
    return yd, pk["peak_dy_cm"].to_numpy() * 10.0


def fig_transmission(name="P2_MS5_transmission_peak.png", tiers=(1, 2, 3),
                     tier_label="tiers 1–3 (primary)"):
    tl = _loaded()
    fig = plt.figure(figsize=(6 * len(tl), 11))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.82, 1.05, 0.72], hspace=0.42)
    topgs = gs[0].subgridspec(1, 2, wspace=0.22, width_ratios=[1, 1])

    # (top-left) the fit itself: OLS linear regression of ln|Δy| on distance
    r0 = tl[0]
    axd = fig.add_subplot(topgs[0, 0])
    yd, u = _peak_points(r0[2], tiers)
    fit = cat._loglin_fit(yd, u); ok = u > 0.1
    axd.scatter(yd[ok], np.log(u[ok]), s=24, color=SIDE_COLOR[r0[2].primary],
                alpha=0.6, edgecolors="#333", linewidths=0.3)
    if fit:
        xs = np.linspace(0, yd.max(), 50)
        axd.plot(xs, fit["slope"] * xs + fit["intercept"], color="#111", lw=2)
        axd.text(0.04, 0.06, f"ln|Δy| = {fit['intercept']:.2f} − d/{fit['lam']:.0f}\n"
                 f"slope = {fit['slope']:.4f} mm⁻¹\nλ = −1/slope = {fit['lam']:.0f} mm\n"
                 f"R² = {fit['r2']:.2f}  (n={fit['n']})", transform=axd.transAxes,
                 fontsize=8.5, va="bottom", family="monospace",
                 bbox=dict(boxstyle="round", fc="#f5f7fa", ec="#bbb"))
    axd.set_title(f"The fit = OLS linear regression in log space ({r0[0]})",
                  fontweight="bold", fontsize=9.5)
    axd.set_xlabel("y-distance from thumb (mm)"); axd.set_ylabel("ln |Δy|  (mm)")
    axd.grid(alpha=0.25)

    # (top-right) peak |Δy| vs distance with exp-decay fit, both sides overlaid
    axo = fig.add_subplot(topgs[0, 1])
    for role, label, t in tl:
        yd, u = _peak_points(t, tiers)
        c = SIDE_COLOR[t.primary]; fit = cat._loglin_fit(yd, u)
        axo.scatter(yd, u, s=20, color=c, alpha=0.45, edgecolors="none")
        if fit and np.isfinite(fit["lam"]):
            xs = np.linspace(0, yd.max(), 100)
            axo.plot(xs, fit["A"] * np.exp(-xs / fit["lam"]), color=c, lw=2,
                     label=f"{role}: λ={fit['lam']:.0f} mm, R²={fit['r2']:.2f}")
    axo.set_title("Transmission: peak |Δy| vs distance (both sides)",
                  fontweight="bold", fontsize=9.5)
    axo.set_xlabel("y-distance from thumb (mm)"); axo.set_ylabel("peak |Δy| (mm)")
    axo.grid(alpha=0.25); axo.legend(fontsize=8)

    # (middle) per-trial scatter + fit
    mid = gs[1].subgridspec(1, len(tl), wspace=0.25)
    for i, (role, label, t) in enumerate(tl):
        ax = fig.add_subplot(mid[0, i])
        yd, u = _peak_points(t, tiers); c = SIDE_COLOR[t.primary]
        ax.scatter(yd, u, s=26, color=c, alpha=0.55, edgecolors="#333", linewidths=0.3)
        fit = cat._loglin_fit(yd, u)
        if fit and np.isfinite(fit["lam"]):
            xs = np.linspace(0, yd.max(), 100)
            ax.plot(xs, fit["A"] * np.exp(-xs / fit["lam"]), color=c, lw=2,
                    label=f"λ={fit['lam']:.0f} mm, R²={fit['r2']:.2f}")
        ax.set_title(f"{label} — side {t.primary}", fontweight="bold", fontsize=10)
        ax.set_xlabel("y-distance from thumb (mm)"); ax.grid(alpha=0.25)
        ax.legend(fontsize=8, title=tier_label, title_fontsize=7.5)
        if i == 0:
            ax.set_ylabel("peak |Δy| (mm)")

    # (bottom) bilateral boxplot — R vs L peak |Δy| (overall & tier 1)
    axb = fig.add_subplot(gs[2])
    groups = [("all primary", (1, 2, 3)), ("tier 1", (1,))]
    for k, (glab, gt) in enumerate(groups):
        vals = {}
        for role, label, t in tl:
            _, u = _peak_points(t, gt); vals[role] = u
        for role, off in (("R", -0.19), ("L", 0.19)):
            if role in vals and len(vals[role]):
                bp = axb.boxplot([vals[role]], positions=[k + off], widths=0.33,
                                 patch_artist=True, manage_ticks=False)
                bp["boxes"][0].set_facecolor(SIDE_COLOR[role]); bp["boxes"][0].set_alpha(0.6)
                bp["medians"][0].set_color("#111")
        if "R" in vals and "L" in vals and len(vals["R"]) and len(vals["L"]):
            mr, ml = np.median(vals["R"]), np.median(vals["L"])
            pct = (mr - ml) / (0.5 * (abs(mr) + abs(ml))) * 100
            ytxt = max(np.percentile(vals["R"], 90), np.percentile(vals["L"], 90)) * 1.08
            axb.text(k, ytxt, f"R−L {pct:+.0f}%", ha="center", fontsize=9,
                     fontweight="bold", color="#333")
    axb.set_xticks(range(len(groups))); axb.set_xticklabels([g[0] for g in groups])
    axb.set_ylabel("peak |Δy| (mm)")
    axb.set_title("Bilateral peak displacement: R vs L (primary speckles)",
                  fontweight="bold", fontsize=10)
    axb.grid(alpha=0.2, axis="y")
    axb.legend(handles=[mpatches.Patch(color=SIDE_COLOR["R"], alpha=0.6, label="R"),
                        mpatches.Patch(color=SIDE_COLOR["L"], alpha=0.6, label="L")],
               fontsize=8, loc="upper right")

    fig.suptitle(f"MS-5  Transmission fit at peak — {tier_label}   "
                 f"(disp = A·e^(−d/λ), λ = −1/slope of ln|Δy| vs d) — {PARTICIPANT}",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, name)


def fig_transmission_tier1(name="P2_MS5b_transmission_tier1.png"):
    return fig_transmission(name=name, tiers=(1,), tier_label="tier 1 only (primary)")


# --------------------------------------------------------------------------- #
# MS-6 — non-stimulus side drop-off by row (= P2-S)                            #
# --------------------------------------------------------------------------- #

def fig_nonstim(name="P2_MS6_nonstim_dropoff.png"):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for role, label, t in _loaded():
        pk = cat.peak_disp(t); ns = pk[pk.side != t.primary]
        g = ns.groupby("row")["peak_dy_cm"].mean()
        ax.plot(g.index, g.values, "-o", color=SIDE_COLOR[t.primary], label=label)
    ax.set_xlabel("row (bottom-up)"); ax.set_ylabel("non-stim peak |Δy| (cm)")
    ax.set_title(f"MS-6  Non-stimulus side drop-off — {PARTICIPANT} (manual)",
                 fontweight="bold")
    ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# MS-7 — bilateral speckle-only summary (%-diff R vs L)                        #
# --------------------------------------------------------------------------- #

def speckle_metrics(trial) -> dict:
    pk = cat.peak_disp(trial); pkp = pk[(pk.side == trial.primary) & pk.primary]
    t1 = pkp[pkp.tier == 1]
    near, far = cat.near_row(trial), _far_row(trial)
    rest = cat.classify(trial).set_index("square_id")
    yd, u = _peak_points(trial, (1, 2, 3))
    fit = cat._loglin_fit(yd, u)
    slope = np.polyfit(yd, u, 1)[0] if len(yd) > 2 else np.nan
    ns = pk[pk.tier == 4]
    nf = pkp.groupby("square_id")["peak_dy_cm"].max()
    thr = 0.2 * nf.max() if len(nf) else np.nan
    edist = {s: cat.dist_mm(trial, rest.loc[s, "cx_rest"], rest.loc[s, "cy_rest"],
                            trial.primary) for s in nf.index}
    reach = max((edist[s] for s in nf[nf >= thr].index), default=np.nan)
    nearv = pkp[pkp.row == near]["peak_dy_cm"].mean()
    farv = pkp[pkp.row == far]["peak_dy_cm"].mean()
    return {
        "peak |Δy| overall": pkp["peak_dy_cm"].mean(),
        "peak |Δy| tier1": t1["peak_dy_cm"].mean(),
        "peak disp magnitude": pkp["peak_disp_cm"].mean(),
        "near-row peak |Δy|": nearv,
        "far-row peak |Δy|": farv,
        "near:far ratio": nearv / farv if farv else np.nan,
        "transmission λ (mm)": fit["lam"] if fit else np.nan,
        "|y-decay slope|": abs(slope),
        "non-stim peak |Δy|": ns["peak_dy_cm"].mean(),
        "reach @peak (mm)": reach,
        "thumb chord (mm)": cat.thumb_chord_mm(trial),
    }


def bilateral_table() -> pd.DataFrame:
    by = {role: speckle_metrics(t) for role, label, t in _loaded()}
    R, L = by.get("R", {}), by.get("L", {})
    rows = []
    for m in (R or L):
        r, l = R.get(m, np.nan), L.get(m, np.nan)
        pct = ((r - l) / (0.5 * (abs(r) + abs(l))) * 100
               if np.isfinite(r) and np.isfinite(l) and (abs(r) + abs(l)) > 0 else np.nan)
        rows.append(dict(metric=m, R=r, L=l, pct_RL=pct))
    return pd.DataFrame(rows)


def fig_bilateral_summary(name="P2_MS7_bilateral_summary.png"):
    df = bilateral_table()
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(df) + 2))
    y = np.arange(len(df))[::-1]
    ax.barh(y, df["pct_RL"], color=np.where(df["pct_RL"] >= 0, SIDE_COLOR["R"],
                                            SIDE_COLOR["L"]), alpha=0.75)
    for yi, (_, r) in zip(y, df.iterrows()):
        ax.text(r["pct_RL"] + (1.5 if r["pct_RL"] >= 0 else -1.5), yi,
                f"{r['pct_RL']:+.0f}%  (R {r['R']:.2f} / L {r['L']:.2f})",
                va="center", ha="left" if r["pct_RL"] >= 0 else "right", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(df["metric"])
    ax.axvline(0, color="#333", lw=1)
    ax.set_xlabel("bilateral %-diff   (R − L) / mean(|R|,|L|) × 100")
    ax.set_title(f"MS-7  Bilateral speckle-only summary — {PARTICIPANT} (manual)\n"
                 "positive = Right larger", fontweight="bold")
    ax.grid(alpha=0.2, axis="x")
    lim = np.nanmax(np.abs(df["pct_RL"])) * 1.45 if len(df) else 1
    ax.set_xlim(-lim, lim)
    fig.tight_layout()
    return _save(fig, name)


BUILDERS = [
    ("MS-0", fig_disp_time),
    ("MS-1", fig_tiers_rows),
    ("MS-2", fig_rest_peak_all),
    ("MS-3", fig_peak_by_row_tier),
    ("MS-4", fig_consistency),
    ("MS-5", fig_transmission),
    ("MS-5b", fig_transmission_tier1),
    ("MS-6", fig_nonstim),
    ("MS-7", fig_bilateral_summary),
]


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    configure("P02-ANALYSIS-12-7/ManualSpeckleData")
    check_files()
    for tag, fn in BUILDERS:
        try:
            print(f"{tag:6s} ->", os.path.basename(fn()))
        except Exception as e:
            import traceback
            print(f"{tag:6s} FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
