#!/usr/bin/env python3
"""
Generate the P02-style force-linked bilateral PANEL for every participant.
==========================================================================

The "P02 panel" (``panel_metrics.build_table``) is the 37-metric force-linked
bilateral table — displacement sampled at force levels, probe ground-truth,
decay slopes, speckle/probe ratios, shear mechanics, cross-side, speckle
stiffness and reach — with

    pct_bilat  = (R − L) / mean(|R|,|L|) × 100     (positive = Right larger)

where R is the retest trial when one exists (P02, P09), else the pre trial, and
pct_repeat = (R_pre − R)/mean×100 is the within-side repeatability.

For each participant this configures the master pipeline (``ma.configure`` →
discovery links speckle↔probe↔delivery and repoints the downstream modules),
builds the mean and median panels, writes them into that participant's
``catalog/`` folder as ``<PID>_panel_{mean,median}.csv`` and the bilateral
bar figure, and collects a combined ``pct_bilat`` matrix (metric × participant)
into ``mobility_analysis/tables/panel_pct_bilat_all.csv``.

Run:  python panel_all.py
Requires the force pipeline (reproduce_metrics, delivery_metrics) — i.e. each
participant's ProbeData must be present (it is for P02, P05–P10).
"""
from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd

import massage_analysis as ma
import catalog as cat                 # noqa: F401  (imported so configure can repoint it)
import reproduce_metrics as rm        # noqa: F401
import panel_metrics as pm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_TAB = os.path.join(HERE, "mobility_analysis", "tables")

# participant -> analysis folder (same roster as mobility_compare)
PARTICIPANTS = {
    "P02": "P02-ANALYSIS-12-7",
    "P05": "Participants/P05",
    "P06": "Participants/P6",
    "P07": "Participants/P07",
    "P08": "Participants/P8",
    "P09": "P09",
    "P10": "Participants/P10 ANALYSIS",
}


def build_one(pid: str, folder: str):
    """Configure the pipeline for one participant and return its mean/median panels."""
    ma.configure(folder)
    pm._DT_CACHE.clear()                       # drop cached disp tables of the last trial
    roles = {r: ma.TRIALS[i].speckle_stem for r, i in ma.ROLE_INDEX.items()}
    cat_dir = os.path.join(ma.ROOT, "catalog")
    os.makedirs(cat_dir, exist_ok=True)
    panels = {}
    for stat in ("mean", "median"):
        df = pm.build_table(stat)
        df.to_csv(os.path.join(cat_dir, f"{pid}_panel_{stat}.csv"), index=False)
        panels[stat] = df
    # bilateral bar figure (mean) into the participant's catalog
    pm.plot_panel(panels["mean"], "pct_bilat", "R", "Left",
                  f"{pid}  Bilateral %-diff: R vs Left — force-linked panel (mean)",
                  "P02_panel_bilateral_mean.png")
    return panels, roles


def main():
    warnings.filterwarnings("ignore")
    os.makedirs(OUT_TAB, exist_ok=True)
    mean_panels = {}
    for pid, folder in PARTICIPANTS.items():
        try:
            panels, roles = build_one(pid, folder)
            mean_panels[pid] = panels["mean"]
            n_ok = int(panels["mean"]["pct_bilat"].notna().sum())
            print(f"[OK] {pid:4s} roles={roles}  pct_bilat {n_ok}/{len(panels['mean'])}")
        except Exception as e:
            import traceback
            print(f"[FAIL] {pid}: {type(e).__name__}: {e}")
            traceback.print_exc()

    if not mean_panels:
        return
    base = next(iter(mean_panels.values()))[["metric", "category"]].copy()
    wide = base.copy()
    for pid, df in mean_panels.items():
        wide[pid] = df.set_index("metric")["pct_bilat"].reindex(base["metric"]).to_numpy()
    wide.to_csv(os.path.join(OUT_TAB, "panel_pct_bilat_all.csv"), index=False)
    print("\nwrote mobility_analysis/tables/panel_pct_bilat_all.csv")
    pd.set_option("display.width", 200, "display.max_rows", 60)
    print(wide.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
