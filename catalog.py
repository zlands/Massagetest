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

# tier -> (color, marker size, label)
TIER_STYLE = {
    1: ("#b2182b", 120, "T1 (±25 px)"),
    2: ("#ef8a62", 80,  "T2 (±75 px)"),
    3: ("#fddbc7", 55,  "T3 (±150 px)"),
    4: ("#9aa0a6", 28,  "T4 non-stim (>150 px)"),
}
SIDE_COLOR = {"R": "#c0392b", "L": "#2471a3"}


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
    e1, e2, e3 = cal.TIER_EDGES_PX
    rest["tier"] = np.where(rest.x_dist_px <= e1, 1,
                   np.where(rest.x_dist_px <= e2, 2,
                   np.where(rest.x_dist_px <= e3, 3, 4)))
    rest["primary"] = rest["x_dist_px"] <= e3
    rest["row"] = -1
    for side, g in rest.groupby("side"):
        rest.loc[g.index, "row"] = catalog_rows(g["cy_rest"].to_numpy())
    rest.attrs["tcx"], rest.attrs["tcy"] = tcx, tcy
    return rest


def _load(cfg_index: int) -> ma.Trial:
    t = ma.TRIALS[cfg_index]
    if t.speckle is None:
        t.load()
    return t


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
    trials = [(_load(0), "Right pull"), (_load(1), "Left pull")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))

    for ax, (t, title) in zip(axes, trials):
        rest = classify(t)
        tcx, tcy = rest.attrs["tcx"], rest.attrs["tcy"]
        side = t.primary
        pxmm = t.cal[side].px_per_cm / 10.0
        prim = rest[rest["side"] == side]
        other = rest[rest["side"] != side]

        # tier band shading (vertical), centred on the thumb column
        for half, col in [(150, "#f3f6f9"), (75, "#e8eef4"), (25, "#dbe6f0")]:
            ax.axvspan(tcx - half, tcx + half, color=col, zorder=0)
        for half in (25, 75, 150):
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


if __name__ == "__main__":
    print("wrote", fig_P2A_row_definition())
