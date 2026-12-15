#!/usr/bin/env python3
"""
V2 mechanics families §5–§9  (long_metrics_reference_V2.md).
============================================================

Built on the same loading-phase, sync-aligned, from-rest convention as
reproduce_metrics.py.  All per (side, pull) unless noted.

  §5 SPECKLE STIFFNESS   k_speckle_Ncm = slope(F_sp vs d_cm) over loading,
                         with R²; aggregated median per side × tier.
  §6 STRAIN (pairwise)   strain_axial_ij = (d_j − d_i)/baseline_ij between
                         T1 speckles separated in y; strain_T1_mean/max.
  §7 SHEAR               shear_dux_dy  = slope(dx_px vs cy_rest at peak)/PXMM
                         (doc-literal) AND shear_gamma = slope(dx vs cy) in
                         consistent units (dimensionless) with shear_angle_deg.
  §8 Y-DECAY             slope/intercept of d_at_15N vs y_dist_mm; y_reach_mm
                         where the fit falls to 0.05 cm.
  §9 NON-STIM / CROSS    tier-4 displacement at peak (mean/median/max),
                         nonstim_to_primary_ratio, k_nonstim, cross_ratio.

NOTE on §7: the doc writes `slope(cy_rest, dx_px)[0] / PXMM`. With cy_rest in
px and dx_px in px the raw slope is already the dimensionless shear γ
(du_x/dy); dividing by PXMM (px/mm) rescales it by ~1/2.8 per mm and makes the
arctan() "angle" not a true angle. We report BOTH the doc-literal value and the
dimensionless γ / angle, and flag which to keep.  V2 defines shear STRAIN only
(no τ/γ modulus), so it supersedes the earlier ad-hoc "shear G".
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

SIG = ma.FORCE_SIGNAL
CAT_DIR = cat.CAT_DIR
SIDE_COLOR = cat.SIDE_COLOR


# --------------------------------------------------------------------------- #
# Shared per-speckle loading-phase series                                      #
# --------------------------------------------------------------------------- #

def speckle_loading(trial):
    """List of per (pull, speckle) records with loading-phase arrays.

    Each record: pull, square_id, side, tier, row, primary, cx_rest, cy_rest,
    ppc (px/cm), pxmm (px/mm), and arrays over the LOADING phase (up to peak
    F_sp): Fsp, d_cm (Euclidean from rest), dx_px, dy_px; plus peak-frame
    scalars dx_px_peak, dy_px_peak, d_cm_peak.
    """
    a, b = cat.sync_map(trial)
    tf = trial.force["t_s"].to_numpy(); F = trial.force[SIG].to_numpy()
    ev = trial.events.pivot(index="pull", columns="type", values="frame")
    cls = cat.classify(trial).set_index("square_id")
    scale = {s: c.px_per_cm for s, c in trial.cal.items()}
    out = []
    for pull in ev.index:
        cs, ce = int(ev.loc[pull, "contact_start"]), int(ev.loc[pull, "contact_end"])
        seg = trial.speckle[(trial.speckle.frame >= cs) & (trial.speckle.frame <= ce)]
        for sid, g in seg.groupby("square_id"):
            if sid not in cls.index:
                continue
            c = cls.loc[sid]; ppc = scale.get(g.side.iloc[0], np.nan)
            if not ppc or len(g) < 2:
                continue
            g = g.sort_values("t_sec")
            tp = a * g["t_sec"].to_numpy() + b
            Fsp = np.interp(tp, tf, F)
            pk = int(np.argmax(Fsp))
            dcm = g["disp_px"].to_numpy() / ppc
            dxp = g["dx_px"].to_numpy(); dyp = g["dy_px"].to_numpy()
            out.append(dict(
                pull=int(pull), square_id=sid, side=g.side.iloc[0],
                tier=int(c.tier), row=int(c.row), primary=bool(c.primary),
                cx_rest=float(c.cx_rest), cy_rest=float(c.cy_rest),
                ppc=ppc, pxmm=ppc / 10.0,
                Fsp=Fsp[:pk + 1], d_cm=dcm[:pk + 1],
                dx_px=dxp[:pk + 1], dy_px=dyp[:pk + 1],
                dx_px_peak=float(dxp[pk]), dy_px_peak=float(dyp[pk]),
                d_cm_peak=float(dcm[pk])))
    return out


def _tcy(trial):
    return cal.thumb_midpoint(trial.thumbs)[1]


# --------------------------------------------------------------------------- #
# §5 Speckle stiffness                                                         #
# --------------------------------------------------------------------------- #

def speckle_stiffness(recs) -> pd.DataFrame:
    rows = []
    for r in recs:
        d, f = r["d_cm"], r["Fsp"]
        if len(d) >= 3 and np.ptp(d) > 1e-4:
            k, b0 = np.polyfit(d, f, 1)
            pred = k * d + b0
            ss = np.sum((f - f.mean()) ** 2)
            r2 = 1 - np.sum((f - pred) ** 2) / ss if ss > 0 else np.nan
            rows.append(dict(pull=r["pull"], square_id=r["square_id"], side=r["side"],
                             tier=r["tier"], row=r["row"], primary=r["primary"],
                             k_speckle_Ncm=float(k), k_speckle_R2=float(r2)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# §6 Pairwise axial strain within tier-1                                       #
# --------------------------------------------------------------------------- #

def strain_t1(recs, trial, min_dy_px=20.0) -> pd.DataFrame:
    """Intra-T1 pairwise axial strain per pull (pairs separated in y)."""
    pxmm = recs[0]["pxmm"] if recs else np.nan
    rows = []
    byp = {}
    for r in recs:
        if r["primary"] and r["tier"] == 1 and r["side"] == trial.primary:
            byp.setdefault(r["pull"], []).append(r)
    for pull, items in byp.items():
        strains = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                dcy = abs(a["cy_rest"] - b["cy_rest"])
                if dcy < min_dy_px:
                    continue
                baseline_cm = dcy / a["pxmm"] / 10.0          # px/pxmm=mm, /10=cm
                # order near->far from thumb so stretch (far moves less) has sign
                near, far = (a, b) if abs(a["cy_rest"] - _tcy(trial)) < abs(b["cy_rest"] - _tcy(trial)) else (b, a)
                s = (near["d_cm_peak"] - far["d_cm_peak"]) / baseline_cm
                strains.append(s)
        if strains:
            strains = np.array(strains)
            rows.append(dict(pull=pull, strain_T1_mean=float(np.mean(strains)),
                             strain_T1_max=float(np.max(strains)),
                             n_pairs=len(strains)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# §7 Shear dux/dy                                                              #
# --------------------------------------------------------------------------- #

def shear(recs, trial, tier_only=False) -> pd.DataFrame:
    rows = []
    byp = {}
    for r in recs:
        if r["side"] != trial.primary or not r["primary"]:
            continue
        if tier_only and r["tier"] != 1:
            continue
        byp.setdefault(r["pull"], []).append(r)
    for pull, items in byp.items():
        if len(items) < 3:
            continue
        cy = np.array([r["cy_rest"] for r in items])
        dx = np.array([r["dx_px_peak"] for r in items])
        pxmm = items[0]["pxmm"]
        slope_raw = np.polyfit(cy, dx, 1)[0]            # px per px = dimensionless γ
        rows.append(dict(pull=pull,
                         shear_dux_dy_doc=float(slope_raw / pxmm),   # doc-literal
                         shear_gamma=float(slope_raw),               # dimensionless
                         shear_angle_deg=float(np.degrees(np.arctan(slope_raw))),
                         n=len(items)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# §8 Y-decay                                                                   #
# --------------------------------------------------------------------------- #

def y_decay(trial, thresh_cm=0.05) -> pd.DataFrame:
    """Per side (pooled pulls): slope/intercept of d_at_15N vs y_dist_mm, reach."""
    dt = rm.disp_table(trial)
    prim = dt[(dt.primary) & (dt.side == trial.primary)].copy()
    rest = cat.classify(trial).set_index("square_id")
    tcy = _tcy(trial); pxmm = trial.cal[trial.primary].px_per_cm / 10.0
    prim["y_dist_mm"] = prim["square_id"].map(
        lambda s: abs(rest.loc[s, "cy_rest"] - tcy) / pxmm)
    g = prim.dropna(subset=["d_at_15N"])
    if len(g) < 3:
        return pd.DataFrame()
    slope, intercept = np.polyfit(g["y_dist_mm"], g["d_at_15N"], 1)
    reach = (thresh_cm - intercept) / slope if slope != 0 else np.nan
    return pd.DataFrame([dict(side=trial.primary,
                              y_decay_slope_cm_per_mm=float(slope),
                              y_decay_intercept_cm=float(intercept),
                              y_reach_mm=float(reach))])


# --------------------------------------------------------------------------- #
# §9 Non-stimulus / cross-side                                                 #
# --------------------------------------------------------------------------- #

def nonstim(recs, trial) -> pd.DataFrame:
    rows = []
    byp = {}
    for r in recs:
        byp.setdefault(r["pull"], []).append(r)
    for pull, items in byp.items():
        t4 = [r["d_cm_peak"] for r in items if r["tier"] == 4]
        t1 = [r["d_cm_peak"] for r in items if r["tier"] == 1 and r["primary"]
              and r["side"] == trial.primary]
        opp = [r["d_cm_peak"] for r in items if r["side"] != trial.primary]
        # k_nonstim: slope F vs mean-T4 d over loading (pooled T4 points)
        t4recs = [r for r in items if r["tier"] == 4]
        kns = np.nan
        if t4recs:
            dd = np.concatenate([r["d_cm"] for r in t4recs])
            ff = np.concatenate([r["Fsp"] for r in t4recs])
            if np.ptp(dd) > 1e-4:
                kns = float(np.polyfit(dd, ff, 1)[0])
        rows.append(dict(
            pull=pull,
            d_nonstim_mean_cm=float(np.mean(t4)) if t4 else np.nan,
            d_nonstim_med_cm=float(np.median(t4)) if t4 else np.nan,
            d_nonstim_max_cm=float(np.max(t4)) if t4 else np.nan,
            nonstim_to_primary_ratio=(float(np.mean(t4) / np.mean(t1))
                                      if t4 and t1 else np.nan),
            k_nonstim_Ncm=kns,
            cross_ratio=(float(np.mean(opp) / np.mean(t1)) if opp and t1 else np.nan)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Assemble + bilateral summary                                                 #
# --------------------------------------------------------------------------- #

def compute(role):
    t = cat._load(role)
    recs = speckle_loading(t)
    ks = speckle_stiffness(recs)
    return dict(
        trial=t, recs=recs, ks=ks,
        strain=strain_t1(recs, t), shear=shear(recs, t),
        shear_t1=shear(recs, t, tier_only=True),
        ydecay=y_decay(t), nonstim=nonstim(recs, t))


def bilateral_summary(R, L) -> pd.DataFrame:
    def m(df, col):
        return float(df[col].mean()) if (df is not None and len(df) and col in df) else np.nan

    def kmed(ks, tier):
        s = ks[(ks.tier == tier) & ks.primary]["k_speckle_Ncm"]
        return float(s.median()) if len(s) else np.nan

    rows = []
    def add(metric, rv, lv, units=""):
        pct = (rv - lv) / ((abs(rv) + abs(lv)) / 2) * 100 if np.isfinite(rv) and np.isfinite(lv) and (abs(rv) + abs(lv)) else np.nan
        rows.append(dict(metric=metric, R=rv, L=lv, pct_diff=pct, units=units))

    add("k_speckle_med_T1 (N/cm)", kmed(R["ks"], 1), kmed(L["ks"], 1), "N/cm")
    add("k_speckle_med_T2 (N/cm)", kmed(R["ks"], 2), kmed(L["ks"], 2), "N/cm")
    add("k_speckle_med_T3 (N/cm)", kmed(R["ks"], 3), kmed(L["ks"], 3), "N/cm")
    add("strain_T1_mean", m(R["strain"], "strain_T1_mean"), m(L["strain"], "strain_T1_mean"))
    add("strain_T1_max", m(R["strain"], "strain_T1_max"), m(L["strain"], "strain_T1_max"))
    add("shear_gamma (primary)", m(R["shear"], "shear_gamma"), m(L["shear"], "shear_gamma"))
    add("shear_angle_deg (primary)", m(R["shear"], "shear_angle_deg"), m(L["shear"], "shear_angle_deg"), "deg")
    add("shear_gamma (T1)", m(R["shear_t1"], "shear_gamma"), m(L["shear_t1"], "shear_gamma"))
    add("shear_dux_dy_doc (primary)", m(R["shear"], "shear_dux_dy_doc"), m(L["shear"], "shear_dux_dy_doc"))
    add("y_decay_slope (cm/mm)", m(R["ydecay"], "y_decay_slope_cm_per_mm"), m(L["ydecay"], "y_decay_slope_cm_per_mm"), "cm/mm")
    add("y_reach_mm", m(R["ydecay"], "y_reach_mm"), m(L["ydecay"], "y_reach_mm"), "mm")
    add("d_nonstim_mean (cm)", m(R["nonstim"], "d_nonstim_mean_cm"), m(L["nonstim"], "d_nonstim_mean_cm"), "cm")
    add("nonstim_to_primary_ratio", m(R["nonstim"], "nonstim_to_primary_ratio"), m(L["nonstim"], "nonstim_to_primary_ratio"))
    add("cross_ratio", m(R["nonstim"], "cross_ratio"), m(L["nonstim"], "cross_ratio"))
    return pd.DataFrame(rows)


def long_table(results) -> pd.DataFrame:
    rows = []
    for role, res in results.items():
        side = res["trial"].primary
        for name, df, grp in [("ks", res["ks"], "speckle_stiffness"),
                              ("strain", res["strain"], "strain"),
                              ("shear", res["shear"], "shear"),
                              ("ydecay", res["ydecay"], "decay"),
                              ("nonstim", res["nonstim"], "nonstim")]:
            if df is None or not len(df):
                continue
            d = df.copy(); d["role"] = role; d["side"] = side; d["group"] = grp
            rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# --------------------------------------------------------------------------- #
# Figures                                                                      #
# --------------------------------------------------------------------------- #

def fig_summary(R, L, summ, name="P02_v2_mechanics_summary.png"):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) speckle stiffness median by tier
    ax = axes[0, 0]
    tiers = [1, 2, 3]; w = 0.38
    for off, res, lab in [(-w / 2, R, "R (retest)"), (w / 2, L, "L")]:
        ks = res["ks"]
        vals = [ks[(ks.tier == t) & ks.primary]["k_speckle_Ncm"].median() for t in tiers]
        ax.bar(np.array(tiers) + off, vals, w, color=SIDE_COLOR[res["trial"].primary], label=lab)
    ax.set_xticks(tiers); ax.set_xticklabels(["T1", "T2", "T3"])
    ax.set_ylabel("median k_speckle (N/cm)"); ax.set_title("§5 Speckle stiffness by tier", fontweight="bold")
    ax.grid(alpha=0.2, axis="y"); ax.legend()

    # (b) shear: dx_px at peak vs cy_rest with fit
    ax = axes[0, 1]
    for res, lab in [(R, "R (retest)"), (L, "L")]:
        t = res["trial"]; recs = [r for r in res["recs"]
                                  if r["side"] == t.primary and r["primary"]]
        cy = np.array([r["cy_rest"] for r in recs]); dx = np.array([r["dx_px_peak"] for r in recs])
        c = SIDE_COLOR[t.primary]
        ax.scatter(cy, dx, s=18, color=c, alpha=0.5)
        if len(cy) > 2:
            k, b0 = np.polyfit(cy, dx, 1)
            xs = np.linspace(cy.min(), cy.max(), 50)
            ax.plot(xs, k * xs + b0, color=c, lw=2,
                    label=f"{lab}: γ={res['shear']['shear_gamma'].mean():.3f}, "
                          f"{res['shear']['shear_angle_deg'].mean():.1f}°")
    ax.set_xlabel("cy_rest (px)"); ax.set_ylabel("dx_px at peak force")
    ax.set_title("§7 Shear du_x/dy (slope = γ)", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    # (c) y-decay fit
    ax = axes[1, 0]
    for res, lab in [(R, "R (retest)"), (L, "L")]:
        t = res["trial"]; dt = rm.disp_table(t)
        prim = dt[(dt.primary) & (dt.side == t.primary)].copy()
        rest = cat.classify(t).set_index("square_id"); tcy = _tcy(t); pxmm = t.cal[t.primary].px_per_cm / 10
        yd = prim["square_id"].map(lambda s: abs(rest.loc[s, "cy_rest"] - tcy) / pxmm)
        c = SIDE_COLOR[t.primary]
        ax.scatter(yd, prim["d_at_15N"], s=18, color=c, alpha=0.5)
        yv = res["ydecay"]
        if len(yv):
            sl = yv["y_decay_slope_cm_per_mm"].iloc[0]; ic = yv["y_decay_intercept_cm"].iloc[0]
            xs = np.linspace(0, np.nanmax(yd), 50)
            ax.plot(xs, sl * xs + ic, color=c, lw=2,
                    label=f"{lab}: reach {yv['y_reach_mm'].iloc[0]:.0f} mm")
    ax.axhline(0.05, color="#888", ls=":", lw=1, label="0.05 cm threshold")
    ax.set_xlabel("y-distance from thumb (mm)"); ax.set_ylabel("d at 15 N (cm)")
    ax.set_title("§8 Y-decay (falloff with distance)", fontweight="bold")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    # (d) non-stim vs primary
    ax = axes[1, 1]
    cats = ["T1 primary", "non-stim (T4)"]; w = 0.38
    for off, res, lab in [(-w / 2, R, "R (retest)"), (w / 2, L, "L")]:
        recs = res["recs"]; t = res["trial"]
        t1 = np.mean([r["d_cm_peak"] for r in recs if r["tier"] == 1 and r["primary"] and r["side"] == t.primary])
        t4 = np.nanmean(res["nonstim"]["d_nonstim_mean_cm"])
        ax.bar(np.array([0, 1]) + off, [t1, t4], w, color=SIDE_COLOR[t.primary], label=lab)
    ax.set_xticks([0, 1]); ax.set_xticklabels(cats)
    ax.set_ylabel("mean peak d_cm (cm)")
    ax.set_title("§9 Non-stim leakage vs primary", fontweight="bold")
    ax.grid(alpha=0.2, axis="y"); ax.legend()

    fig.suptitle("P02  V2 mechanics families §5–§9  (R retest vs L)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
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
    R = compute("R"); L = compute("L")
    summ = bilateral_summary(R, L)
    pd.set_option("display.width", 160)
    print(summ.round(3).to_string(index=False))
    os.makedirs(CAT_DIR, exist_ok=True)
    long_table({"R": R, "L": L}).to_csv(
        os.path.join(CAT_DIR, "P02_v2_mechanics_long.csv"), index=False)
    summ.to_csv(os.path.join(CAT_DIR, "P02_v2_mechanics_bilateral.csv"), index=False)
    print("\nfigure:", os.path.basename(fig_summary(R, L, summ)))
