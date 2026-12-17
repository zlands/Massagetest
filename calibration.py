#!/usr/bin/env python3
"""
Per-trial, per-side pixel->cm calibration from the speckle stencil geometry.
===========================================================================

The camera is repositioned between trials and the back is curved, so the
pixel<->cm scale differs for every side, every participant and every trial.
There is no stored calibration in the data (``px_per_cm`` is null, all cm
columns are empty), so we recover it from *known stencil geometry*.

Stencil geometry (physical, mm)
-------------------------------
Nine rows of dots in a 4,3,4,3,... pattern.

    * Within a row, adjacent dots are  30 mm  apart (center-to-center).
    * Consecutive same-count rows (e.g. 4-row to next 4-row) are 34 mm apart.
    * A 3-row sits halfway between the 4-rows above/below it, offset sideways
      by half a dot: a 3-row dot is 15 mm to the side and 17 mm down from the
      nearest 4-row dot  (17 = 34/2, 15 = 30/2).

So the three center-to-center spacings between neighbouring dots are:

    HORIZONTAL (same row, adjacent dots)      : 30.00 mm
    DIAGONAL   (4-row dot <-> nearest 3-row)  : hypot(15,17) = 22.67 mm   <- the true nearest neighbours
    VERTICAL   (same column, skip a row)      : 34.00 mm

Method
------
For each side of each trial:
  1. take each speckle's *rest* pixel position (cx_rest, cy_rest),
  2. connect neighbouring speckles with a Delaunay triangulation,
  3. classify every edge as H / D / V from its pixel angle and length,
  4. divide each edge's pixel length by its known mm length -> local px/mm,
  5. reject outliers, and take the median as that side's calibration.

Because the scale is measured on many local pairs spread across the grid, the
spread of those per-pair values *is* the spatial variance introduced by camera
angle and back curvature -- which the diagnostic figure draws.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

# --- stencil physical spacings (mm) --------------------------------------- #
HORIZ_MM = 30.0
DIAG_MM = float(np.hypot(15.0, 17.0))      # 22.67 mm — nearest neighbour
VERT_MM = 34.0

# Tier band half-widths (px) relative to the thumb midpoint, from the
# classification spec (|cx_rest - tcx|).
TIER_EDGES_PX = (25.0, 75.0, 150.0)


@dataclass
class SideCal:
    """Calibration result for one side (R or L) of one trial."""
    side: str
    px_per_cm: float            # headline scale (median of all accepted edges)
    px_per_cm_cv: float         # coeff. of variation across pairs (%) = variance
    n_edges: int
    edges: pd.DataFrame         # per-edge: a,b,d_px,ang,cls,mm,pxmm,ok
    pts: np.ndarray             # rest positions used (N,2)
    ids: np.ndarray             # square_id for each point
    tcx: float
    tcy: float


# --------------------------------------------------------------------------- #
# Rest positions, thumb anchor, speckle classification                        #
# --------------------------------------------------------------------------- #

def rest_positions(speckle: pd.DataFrame) -> pd.DataFrame:
    """One row per speckle: square_id, side, cx_rest, cy_rest.

    Speckles that were never located (NaN rest position — e.g. a square that
    stays occluded) are dropped: they cannot be calibrated, tiered or rowed,
    and a NaN point crashes the calibration hull. Dropping them here keeps
    calibration and classify() consistent on which speckles exist."""
    return (speckle.drop_duplicates("square_id")
            [["square_id", "side", "cx_rest", "cy_rest"]]
            .dropna(subset=["cx_rest", "cy_rest"])
            .reset_index(drop=True))


def thumb_midpoint(thumbs: pd.DataFrame) -> tuple[float, float]:
    """Thumb contact midpoint (tcx, tcy) from the 'begin' landmarks."""
    b = thumbs[thumbs["stage"] == "begin"]
    return float(b["x"].mean()), float(b["y"].mean())


def assign_rows(cy: np.ndarray) -> np.ndarray:
    """Row number per speckle, numbered so the row nearest the head (smallest
    cy, top of image) is the HIGHEST number and counting *up* from the bottom,
    per the stated convention ("lowest y pixel value is closest to the head and
    our row 9 ... count up from the farthest down row").

    Rows are ~17 mm (~48 px) apart, so we cluster cy with a gap threshold of
    25 px (half a row) rather than fixed binning, which would merge rows. The
    topmost visible cluster is anchored to row 9.
    """
    order = np.argsort(cy)
    rows = np.zeros(len(cy), dtype=int)
    cluster = 0
    rows[order[0]] = 0
    for k in range(1, len(order)):
        if cy[order[k]] - cy[order[k - 1]] > 25.0:   # new row (gap)
            cluster += 1
        rows[order[k]] = cluster
    # cluster 0 = smallest cy = topmost = nearest head -> highest row no. (9).
    return 9 - rows


def classify_speckles(rest: pd.DataFrame, tcx: float, tcy: float) -> pd.DataFrame:
    """Add tier (1-4), row (bottom-up), and primary(bool) per the spec."""
    out = rest.copy()
    out["x_dist_px"] = (out["cx_rest"] - tcx).abs()
    e1, e2, e3 = TIER_EDGES_PX
    out["tier"] = np.where(out["x_dist_px"] <= e1, 1,
                   np.where(out["x_dist_px"] <= e2, 2,
                   np.where(out["x_dist_px"] <= e3, 3, 4)))
    out["primary"] = out["x_dist_px"] <= e3          # T1-3
    out["row"] = -1
    for side, g in out.groupby("side"):
        out.loc[g.index, "row"] = assign_rows(g["cy_rest"].to_numpy())
    return out


# --------------------------------------------------------------------------- #
# Calibration core                                                            #
# --------------------------------------------------------------------------- #

def _delaunay_edges(pts: np.ndarray) -> list[tuple[int, int]]:
    tri = Delaunay(pts)
    E = set()
    for s in tri.simplices:
        for i in range(3):
            a, b = sorted((int(s[i]), int(s[(i + 1) % 3])))
            E.add((a, b))
    return sorted(E)


def calibrate_points(pts: np.ndarray) -> pd.DataFrame:
    """Return a per-edge table with class, known mm, and local px/mm.

    Edges are classified by angle (0deg = image-horizontal, 90deg = vertical)
    and matched to the known spacing whose predicted pixel length (using a
    rough horizontal scale) is closest. Local px/mm = pixel length / known mm.
    """
    edges = _delaunay_edges(pts)
    dx = pts[[b for _, b in edges], 0] - pts[[a for a, _ in edges], 0]
    dy = pts[[b for _, b in edges], 1] - pts[[a for a, _ in edges], 1]
    d_px = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(np.abs(dy), np.abs(dx)))

    df = pd.DataFrame({"a": [a for a, _ in edges], "b": [b for _, b in edges],
                       "d_px": d_px, "ang": ang})

    # Rough horizontal scale from near-horizontal edges (angle < 20 deg).
    h = df[df["ang"] < 20.0]
    s0 = (np.median(h["d_px"]) / HORIZ_MM) if len(h) else (np.median(d_px) / HORIZ_MM)

    def classify(r):
        cands = []
        if r.ang < 25:  cands.append((abs(r.d_px - s0 * HORIZ_MM), HORIZ_MM, "H"))
        if 30 < r.ang < 68: cands.append((abs(r.d_px - s0 * DIAG_MM), DIAG_MM, "D"))
        if r.ang > 70:  cands.append((abs(r.d_px - s0 * VERT_MM), VERT_MM, "V"))
        if not cands:   # between gates: fall back to nearest of H/D
            cands = [(abs(r.d_px - s0 * HORIZ_MM), HORIZ_MM, "H"),
                     (abs(r.d_px - s0 * DIAG_MM), DIAG_MM, "D")]
        _, mm, lab = min(cands)
        return pd.Series({"mm": mm, "cls": lab})

    df[["mm", "cls"]] = df.apply(classify, axis=1)
    df["pxmm"] = df["d_px"] / df["mm"]

    # Robust outlier rejection (MAD) — drops stray boundary edges.
    med = df["pxmm"].median()
    mad = (df["pxmm"] - med).abs().median() or 1e-9
    df["ok"] = (df["pxmm"] - med).abs() <= 4.0 * mad
    return df


def calibrate_trial(speckle: pd.DataFrame, thumbs: pd.DataFrame
                    ) -> dict[str, SideCal]:
    """Calibrate every side present in a trial. Returns {side: SideCal}."""
    rest = rest_positions(speckle)
    tcx, tcy = thumb_midpoint(thumbs)
    out = {}
    for side, g in rest.groupby("side"):
        g = g.reset_index(drop=True)
        pts = g[["cx_rest", "cy_rest"]].to_numpy(dtype=float)
        if len(pts) < 5:
            continue
        edges = calibrate_points(pts)
        ok = edges[edges["ok"]]
        pxmm = ok["pxmm"]
        out[side] = SideCal(
            side=side,
            px_per_cm=float(pxmm.median() * 10.0),
            px_per_cm_cv=float(100.0 * pxmm.std() / pxmm.mean()),
            n_edges=int(len(ok)),
            edges=edges, pts=pts, ids=g["square_id"].to_numpy(),
            tcx=tcx, tcy=tcy,
        )
    return out


def primary_side(cal: dict[str, SideCal], tcx: float) -> str:
    """The pulled (stimulated) side = the one whose dots sit under the thumb."""
    return min(cal, key=lambda s: abs(np.median(cal[s].pts[:, 0]) - tcx))


# --------------------------------------------------------------------------- #
# Diagnostic figure                                                           #
# --------------------------------------------------------------------------- #

def plot_calibration_diagnostic(trial_label: str, cal: dict[str, SideCal],
                                out_path: str) -> str:
    """Per-side map of the local px/cm on every speckle pair, to show variance.

    Each accepted pair is drawn as a line between the two speckles, coloured by
    its local px/cm. A tight single colour = uniform scale; a colour gradient =
    real spatial variation from camera angle / back curvature.
    """
    sides = list(cal)
    fig, axes = plt.subplots(1, len(sides), figsize=(6.2 * len(sides), 6.4),
                             squeeze=False)
    axes = axes[0]

    # Shared colour scale across sides for honest comparison.
    allpx = np.concatenate([(c.edges.loc[c.edges.ok, "pxmm"] * 10).to_numpy()
                            for c in cal.values()])
    vmin, vmax = np.percentile(allpx, [5, 95])

    for ax, side in zip(axes, sides):
        c = cal[side]
        pts, e = c.pts, c.edges[c.edges.ok]
        segs = [[pts[int(r.a)], pts[int(r.b)]] for r in e.itertuples()]
        vals = (e["pxmm"] * 10).to_numpy()
        lc = LineCollection(segs, cmap="viridis", array=vals,
                            norm=plt.Normalize(vmin, vmax), lw=3, zorder=2)
        ax.add_collection(lc)
        ax.scatter(pts[:, 0], pts[:, 1], s=28, color="#222", zorder=3)
        ax.plot(c.tcx, c.tcy, "*", ms=20, color="#d1495b", zorder=4,
                label="thumb midpoint")

        ax.set_aspect("equal")
        ax.invert_yaxis()                    # image coords: y down
        ax.set_title(f"side {side}\n"
                     f"{c.px_per_cm:.2f} px/cm  (±{c.px_per_cm_cv:.1f}% over "
                     f"{c.n_edges} pairs)", fontsize=11, fontweight="bold")
        ax.set_xlabel("cx_rest (px)")
        ax.set_ylabel("cy_rest (px)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.2)

    cbar = fig.colorbar(lc, ax=list(axes), fraction=0.035, pad=0.02)
    cbar.set_label("local calibration (px/cm) per speckle pair")
    fig.suptitle(f"Pixel→cm calibration variance — {trial_label}",
                 fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
