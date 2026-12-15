#!/usr/bin/env python3
"""
V2-aligned speckle-displacement reproduction (long_metrics_reference_V2.md).
============================================================================

Implements §4 of the V2 doc faithfully, with the TWO displacement techniques:

  4a ABSOLUTE force threshold:  d_at_<N>N  = interp_at_force(F_sp, d_cm, N)
                                for N ∈ {5,10,12,15,17}; d_at_maxF at peak F.
  4b START-RELATIVE threshold:  d_at_start+<ΔN>N = interp_at_force(
                                F_sp, d_cm, F_at_start + ΔN) for ΔN ∈ {5,10,15}.
                                Robust when the contact window starts
                                mid-engagement (F_at_start ≠ 0).
  4c RATIO:  ratio = d_speckle / d_probe at the SAME threshold (tier-1 primary).

Conventions (all per the V2 doc):
  * d_cm  = Euclidean speckle displacement FROM REST (disp_px / PXMM). Both
            techniques measure from rest; 4b only shifts the force THRESHOLD.
  * interp_at_force(F, val, Ft): within the loading phase only (samples up to
            argmax(F)), linearly interpolate `val` at the first crossing of Ft.
            NaN if the pull never reaches Ft.
  * F_sp  = probe force interpolated onto each speckle's time via the sync map.
  * F_at_start = Fxy_global at the contact onset (first contact_id sample of the
            cleaned force). The force stream all_contacts indexes is not shipped,
            so this is our reproducible stand-in; it matches the reference R
            baseline (~6.7 N) and runs ~1.3 N under it on L (~7.7 vs 9.0 N).
  * tiers/rows per catalog.py; aggregation = MEAN (STAT="median" available for
    an apples-to-apples check vs the median-based cohort table). CV = 100·sd/|m|.

Run:  python reproduce_metrics.py
Writes (catalog/):  P02_metrics_mean_long.csv, P02_vs_reference.csv,
                    P02_vs_reference.png  (+ *_median.csv with STAT=median)
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

import calibration as cal
import massage_analysis as ma
import catalog as cat

SIG = ma.FORCE_SIGNAL
CAT_DIR = cat.CAT_DIR
ABS_LEVELS = [5, 10, 12, 15, 17]
START_DELTAS = [5, 10, 15]      # +15 reached only on higher-force pulls (often NaN)
STAT = "mean"                       # "mean" (default) or "median"


# --------------------------------------------------------------------------- #
# V2 §4 core: interp_at_force on each speckle's loading-phase force-aligned     #
# series (Euclidean displacement from rest), plus the paired probe tip.         #
# --------------------------------------------------------------------------- #

def _interp_at_force(F, val, Ft):
    F = np.asarray(F, float); val = np.asarray(val, float)
    m = np.isfinite(F) & np.isfinite(val); F, val = F[m], val[m]
    if len(F) < 2:
        return np.nan
    pk = int(np.argmax(F)); F, val = F[:pk + 1], val[:pk + 1]     # loading phase
    if F[-1] < Ft:
        return np.nan
    hit = np.where(F >= Ft)[0]
    if not len(hit):
        return np.nan
    i = int(hit[0])
    if i == 0:
        return float(val[0])
    f0, f1 = F[i - 1], F[i]
    return float(val[i] if f1 == f0 else val[i - 1] + (Ft - f0) / (f1 - f0) * (val[i] - val[i - 1]))


def _at_maxF(F, val):
    F = np.asarray(F, float); val = np.asarray(val, float)
    m = np.isfinite(F) & np.isfinite(val); F, val = F[m], val[m]
    if not len(F):
        return np.nan
    return float(val[int(np.argmax(F))])


def _baseline(trial) -> dict:
    """F_at_start per pull = Fxy_global at the cleaned contact onset."""
    return {p: float(trial.force.loc[trial.force.contact_id == p, SIG].iloc[0])
            for p in (1, 2, 3)}


def disp_table(trial) -> pd.DataFrame:
    """One row per (pull, speckle) with every 4a/4b measure + paired dprobe."""
    a, b = cat.sync_map(trial)
    tf = trial.force["t_s"].to_numpy(); F = trial.force[SIG].to_numpy()
    ev = trial.events.pivot(index="pull", columns="type", values="frame")
    cls = cat.classify(trial).set_index("square_id")
    scale = {s: c.px_per_cm for s, c in trial.cal.items()}
    tip = cat.probe_tip_disp(trial)
    base = _baseline(trial)
    rows = []
    for pull in ev.index:
        cs, ce = int(ev.loc[pull, "contact_start"]), int(ev.loc[pull, "contact_end"])
        seg = trial.speckle[(trial.speckle.frame >= cs) & (trial.speckle.frame <= ce)]
        tm = tip[tip.contact_id == pull]
        has_tip = len(tm) >= 2
        fs = base.get(pull, np.nan)
        for sid, g in seg.groupby("square_id"):
            if sid not in cls.index:
                continue
            c = cls.loc[sid]; ppc = scale.get(g.side.iloc[0], np.nan)
            if not ppc:
                continue
            g = g.sort_values("t_sec")
            tp = a * g["t_sec"].to_numpy() + b
            Fsp = np.interp(tp, tf, F)
            d_cm = g["disp_px"].to_numpy() / ppc                 # Euclidean, from rest
            tipv = (np.interp(tp, tm["t_s"].to_numpy(), tm["tip_disp_cm"].to_numpy())
                    if has_tip else np.full(len(tp), np.nan))
            rec = dict(pull=int(pull), square_id=sid, side=g.side.iloc[0],
                       tier=int(c.tier), row=int(c.row), primary=bool(c.primary),
                       F_at_start=fs)
            for N in ABS_LEVELS:                                  # 4a absolute
                rec[f"d_at_{N}N"] = _interp_at_force(Fsp, d_cm, N)
                rec[f"dprobe_at_{N}N"] = _interp_at_force(Fsp, tipv, N)
            rec["d_at_maxF"] = _at_maxF(Fsp, d_cm)
            rec["dprobe_at_maxF"] = _at_maxF(Fsp, tipv)
            for dN in START_DELTAS:                               # 4b start-relative
                rec[f"d_at_start+{dN}N"] = _interp_at_force(Fsp, d_cm, fs + dN)
                rec[f"dprobe_at_start+{dN}N"] = _interp_at_force(Fsp, tipv, fs + dN)
            rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Aggregation: MEAN (or median) + CV + n, pooled / by row / by tier            #
# --------------------------------------------------------------------------- #

def _agg(series) -> tuple[float, float, int]:
    v = np.asarray(series, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, 0
    m = float(np.median(v) if STAT == "median" else np.mean(v))
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    cv = 100 * sd / abs(m) if abs(m) > 1e-9 else np.nan
    return m, cv, len(v)


def _emit(recs, family, metric, scope, group, values, units):
    m, cv, n = _agg(values)
    recs.append(dict(family=family, metric=metric, scope=scope, group=str(group),
                     value=m, cv_pct=cv, n=n, units=units))


ABS_MEASURES = [f"d_at_{N}N" for N in ABS_LEVELS] + ["d_at_maxF"]
START_MEASURES = [f"d_at_start+{dN}N" for dN in START_DELTAS]
RATIO_SPECS = (
    [(f"d_at_{N}N", f"dprobe_at_{N}N", f"ratio_at_{N}N") for N in (12, 15)]
    + [("d_at_maxF", "dprobe_at_maxF", "ratio_at_maxF")]
    + [(f"d_at_start+{dN}N", f"dprobe_at_start+{dN}N", f"ratio_at_start+{dN}N")
       for dN in START_DELTAS]
)


def side_records(trial, sidelab) -> list[dict]:
    recs = []
    dt = disp_table(trial)
    prim = dt[(dt.primary) & (dt.side == trial.primary)]
    t1 = prim[prim.tier == 1]

    # ---- 4a absolute & 4b start-relative speckle displacement ----
    for col in ABS_MEASURES + START_MEASURES:
        fam = "start_disp" if "start" in col else "absolute_disp"
        _emit(recs, fam, f"{col}_primary", "pooled", "all", prim[col], "cm")
        _emit(recs, fam, f"{col}_tier1", "pooled", "all", t1[col], "cm")
        for rw, g in prim.groupby("row"):
            _emit(recs, fam, f"{col}_primary", "by_row", rw, g[col], "cm")
        for tr, g in prim.groupby("tier"):
            _emit(recs, fam, f"{col}_primary", "by_tier", tr, g[col], "cm")

    # ---- 4c ratios (tier-1 primary), pooled + by row ----
    for dcol, pcol, name in RATIO_SPECS:
        r = (t1[dcol] / t1[pcol]).replace([np.inf, -np.inf], np.nan)
        _emit(recs, "ratio", name, "pooled", "all", r, "")
        t1r = t1.assign(_r=r)
        for rw, g in t1r.groupby("row"):
            _emit(recs, "ratio", name, "by_row", rw, g["_r"], "")

    # ---- spatial: near / far row at 12 & 15 N ----
    near = cat.near_row(trial)
    far = int(prim.groupby("row")["d_at_15N"].mean().index.to_series()
              .pipe(lambda s: s).max())   # placeholder; replaced below
    # far row = primary row with greatest y-distance from thumb
    rest = cat.classify(trial); pr = rest[rest.side == trial.primary]
    _, tcy = cal.thumb_midpoint(trial.thumbs)
    far = int(pr.groupby("row")["cy_rest"].mean().sub(tcy).abs().idxmax())
    for lv in (12, 15):
        col = f"d_at_{lv}N"
        _emit(recs, "spatial", f"near_d_at_{lv}N", "pooled", "near",
              prim[prim.row == near][col], "cm")
        _emit(recs, "spatial", f"far_d_at_{lv}N", "pooled", "far",
              prim[prim.row == far][col], "cm")
    recs.append(dict(family="spatial", metric="near_row_id", scope="pooled",
                     group="near", value=float(near), cv_pct=np.nan, n=1, units="row"))
    recs.append(dict(family="spatial", metric="far_row_id", scope="pooled",
                     group="far", value=float(far), cv_pct=np.nan, n=1, units="row"))

    # ---- cross_side: non-stim (tier 4) at 12 & 15 N ----
    ns = dt[dt.tier == 4]
    for lv in (12, 15):
        col = f"d_at_{lv}N"
        _emit(recs, "cross_side", f"cross_d_at_{lv}N", "pooled", "all", ns[col], "cm")
        for rw, g in ns.groupby("row"):
            _emit(recs, "cross_side", f"cross_d_at_{lv}N", "by_row", rw, g[col], "cm")

    # ---- probe (per-pull): F_max, F_at_start ----
    fmax = pd.Series([trial.force.loc[trial.force.contact_id == p, SIG].max()
                      for p in (1, 2, 3)])
    fstart = pd.Series(list(_baseline(trial).values()))
    _emit(recs, "probe", "F_max", "pooled", "all", fmax, "N")
    _emit(recs, "probe", "F_at_start", "pooled", "all", fstart, "N")

    # ---- mechanical: thumb chord & contact area (shear G deferred to §7) ----
    b = trial.thumbs[trial.thumbs["stage"] == "begin"]; ppc = trial.cal[trial.primary].px_per_cm
    chords = []
    for _, g in b.groupby("pull"):
        if len(g) == 2:
            p = g[["x", "y"]].to_numpy(); chords.append(np.hypot(*(p[0] - p[1])) / ppc * 10)
    chords = pd.Series(chords)
    _emit(recs, "mechanical", "thumb_chord", "pooled", "all", chords, "mm")
    _emit(recs, "mechanical", "contact_area_A", "pooled", "all", chords * 20 / 100.0, "cm2")

    for r in recs:
        r["pid"] = ma.PARTICIPANT; r["sidelab"] = sidelab
    return recs


# --------------------------------------------------------------------------- #
# Reference comparison (cohort V1 table — median-based)                         #
# --------------------------------------------------------------------------- #

REF_PATH = os.path.join(ma.HERE, "reference_cohort_metrics_long.csv")

# reference metric (after stripping _median) -> our pooled metric name
REF2OURS = {
    "d_peak_primary": "d_at_maxF_primary",
    "d_at_dF5N_primary": "d_at_start+5N_primary",
    "d_at_dF10N_primary": "d_at_start+10N_primary",
    "d_at_dF5N_tier1": "d_at_start+5N_tier1",
    "d_at_dF10N_tier1": "d_at_start+10N_tier1",
    "near_row_d_at_12N": "near_d_at_12N",
    "near_row_d_at_15N": "near_d_at_15N",
    "far_row_d_at_12N": "far_d_at_12N",
    "far_row_d_at_15N": "far_d_at_15N",
    "speckle_probe_ratio_T1_at_12N": "ratio_at_12N",
    "speckle_probe_ratio_T1_at_15N": "ratio_at_15N",
    "peak_Fxy": "F_max",
    "F_baseline": "F_at_start",
}


def build(write=True):
    for t in ma.TRIALS:
        if t.speckle is None:
            t.load()
    R, L, Rp = cat._load("R"), cat._load("L"), cat._load("R_pre")
    rec = side_records(R, "R") + side_records(L, "L") + side_records(Rp, "R_pre")
    long = pd.DataFrame(rec)[["pid", "sidelab", "family", "metric", "scope",
                              "group", "value", "cv_pct", "n", "units"]]

    idx = ["pid", "family", "metric", "scope", "group", "units"]
    val = long.pivot_table(index=idx, columns="sidelab", values="value", aggfunc="first")
    cvp = long.pivot_table(index=idx, columns="sidelab", values="cv_pct", aggfunc="first")
    npv = long.pivot_table(index=idx, columns="sidelab", values="n", aggfunc="first")
    wide = val.copy()
    for s in ("R", "L", "R_pre"):
        if s in cvp:
            wide[f"cv_{s}"] = cvp[s]
        if s in npv:
            wide[f"n_{s}"] = npv[s]
    wide = wide.reset_index()
    wide["pct_RL"] = (wide["R"] - wide["L"]) / ((wide["R"].abs() + wide["L"].abs()) / 2) * 100

    if write:
        os.makedirs(CAT_DIR, exist_ok=True)
        suffix = "" if STAT == "mean" else "_median"
        long.to_csv(os.path.join(CAT_DIR, f"P02_metrics_{STAT}_long.csv"), index=False)

    cmp = None
    if os.path.exists(REF_PATH):
        # Compare only when the reference table has this participant (P02 here);
        # a new participant simply skips the comparison figure.
        ref = pd.read_csv(REF_PATH); ref = ref[ref.pid == ma.PARTICIPANT].copy()
        ref["mb"] = ref["metric"].str.replace("_median", "", regex=False)
        ref["ours"] = ref["mb"].map(lambda m: REF2OURS.get(m, m))
        pooled = wide[wide.scope == "pooled"]
        rows = []
        for _, rr in ref.iterrows():
            cand = pooled[pooled.metric == rr["ours"]]
            if not len(cand):
                continue
            c = cand.iloc[0]
            rows.append(dict(
                family=rr["family"], ref_metric=rr["metric"].replace("_median", ""),
                our_metric=rr["ours"], units=rr["units"],
                ref_R=rr["R"], our_R=c["R"], ref_L=rr["L"], our_L=c["L"],
                ref_pct=rr["pct"], our_pct=c["pct_RL"],
                cv_R=c.get("cv_R", np.nan), cv_L=c.get("cv_L", np.nan)))
        cmp = pd.DataFrame(rows)
        if write and len(cmp):
            suffix = "" if STAT == "mean" else "_median"
            cmp.to_csv(os.path.join(CAT_DIR, f"P02_vs_reference{suffix}.csv"), index=False)
    return long, wide, cmp


def plot_comparison(cmp, name="P02_vs_reference.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    disp = cmp[cmp.family.isin(["absolute_disp", "start_disp", "spatial",
                                "cross_side"])].dropna(subset=["ref_R", "our_R"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    xr, yr = disp["ref_R"].to_numpy(float), disp["our_R"].to_numpy(float)
    xl, yl = disp["ref_L"].to_numpy(float), disp["our_L"].to_numpy(float)
    ax1.scatter(xr, yr, s=45, color=cat.SIDE_COLOR["R"], label="R (retest)", edgecolors="#333", zorder=3)
    ax1.scatter(xl, yl, s=45, color=cat.SIDE_COLOR["L"], label="L", edgecolors="#333", zorder=3)
    allx = np.concatenate([xr, xl]); ally = np.concatenate([yr, yl])
    ok = np.isfinite(allx) & np.isfinite(ally) & (allx > 0)
    sl = np.sum(allx[ok] * ally[ok]) / np.sum(allx[ok] ** 2)
    lim = max(np.nanmax(ally), np.nanmax(allx)) * 1.05
    ax1.plot([0, lim], [0, lim], "k:", lw=1, label="1:1")
    ax1.plot([0, lim], [0, sl * lim], color="#555", lw=1.5, ls="--", label=f"fit: ours ≈ {sl:.2f}× ref")
    ax1.set_xlabel("reference (median) disp (cm)"); ax1.set_ylabel("ours disp (cm)")
    ax1.set_title("Displacement: ours vs reference", fontweight="bold")
    ax1.set_xlim(0, lim); ax1.set_ylim(0, lim); ax1.grid(alpha=0.25); ax1.legend(fontsize=9)
    d = cmp.dropna(subset=["ref_pct", "our_pct"]).reset_index(drop=True)
    d = d[d.ref_pct.abs() < 199]
    y = np.arange(len(d))[::-1]; h = 0.38
    ax2.barh(y + h / 2, d["ref_pct"], h, color="#9aa0a6", label="reference (median)")
    ax2.barh(y - h / 2, d["our_pct"], h, color="#3b6ea5", label="ours")
    ax2.axvline(0, color="#333", lw=1); ax2.set_yticks(y)
    ax2.set_yticklabels(d["our_metric"], fontsize=6.5)
    ax2.set_xlabel("bilateral % diff (R−L)/mean×100")
    ax2.set_title("Bilateral %-diff: ref vs ours", fontweight="bold")
    ax2.grid(alpha=0.2, axis="x"); ax2.legend(fontsize=9, loc="lower right")
    fig.suptitle("P02  reproduce_metrics (V2 4a/4b) vs reference cohort table",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(CAT_DIR, exist_ok=True)
    p = os.path.join(CAT_DIR, name.replace("P02", ma.PARTICIPANT))
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def _print_cmp(cmp, header):
    print(f"\n===== {header} =====")
    pd.set_option("display.width", 200, "display.max_rows", 200)
    show = cmp[["family", "our_metric", "ref_R", "our_R", "cv_R",
                "ref_L", "our_L", "cv_L", "ref_pct", "our_pct"]].copy()
    for c in ["ref_R", "our_R", "cv_R", "ref_L", "our_L", "cv_L", "ref_pct", "our_pct"]:
        show[c] = show[c].astype(float).round(2)
    print(show.to_string(index=False))
    dd = cmp.dropna(subset=["ref_pct", "our_pct"]); dd = dd[dd.ref_pct.abs() < 199]
    agree = int((np.sign(dd.ref_pct) == np.sign(dd.our_pct)).sum())
    print(f"bilateral direction agrees on {agree}/{len(dd)} metrics")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    STAT = "mean"
    long, wide, cmp = build()
    print(f"long rows: {len(long)}   wide rows: {len(wide)}")
    if cmp is not None and len(cmp):
        _print_cmp(cmp, "MEAN (V2 4a/4b) vs reference")
        print("figure:", os.path.basename(plot_comparison(cmp)))
    STAT = "median"
    long_m, wide_m, cmp_m = build(write=True)
    if cmp_m is not None and len(cmp_m):
        _print_cmp(cmp_m, "MEDIAN (V2 4a/4b) vs reference")
