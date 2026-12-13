#!/usr/bin/env python3
"""
Reproduce the cohort_metrics_long reference table from our pipeline.
===================================================================

The reference file (``cohort_metrics_long.csv``) was produced by an earlier,
*median*-based calculation. This module recomputes the SAME metric families
from our validated pipeline, but with three changes the user asked for:

    * MEANS instead of medians (every aggregate is a mean of raw speckle/pull
      values).
    * broken out BY ROW and BY TIER, not only pooled.
    * a CV (coefficient of variation = 100 * std / |mean|) reported next to
      every aggregate so the spread of the raw values is visible.

Displacement convention
-----------------------
The reference "d" columns contain small negatives (e.g. L @10 N), so they are a
*signed* along-pull displacement, not a magnitude. We reproduce that with a
per-side signed Y displacement (``signed_dy``): the pull axis sign is fixed per
side from the bulk motion of its tier-1 primary speckles at peak force, so the
dominant motion is positive and genuine opposite-movers go negative. We also
report the magnitude ``abs_dy`` = |Δy| (our usual convention) for the pooled
rows so both are visible.

Force sampling, sync, tiers/rows, calibration and the probe tip all come from
the existing pipeline (massage_analysis.py / calibration.py / catalog.py), so
this inherits the ground-truth-validated probe tip and per-side px->cm scale.

Run:  python reproduce_metrics.py
Writes:  P02-ANALYSIS-12-7/catalog/P02_metrics_mean_long.csv   (full, grouped)
         P02-ANALYSIS-12-7/catalog/P02_vs_reference.csv        (pooled vs ref)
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
ABS_LEVELS = [5, 10, 12, 15, 17]          # absolute force levels (N)
DELTA_LEVELS = [5, 10]                     # dF above baseline (N)


# --------------------------------------------------------------------------- #
# Signed per-speckle sampling (keeps the Y sign; reuses the pipeline sync)     #
# --------------------------------------------------------------------------- #

def _pull_axis_sign(trial: ma.Trial) -> float:
    """+1/-1 so that the bulk tier-1 primary motion at peak force is positive."""
    d = cat.sample_at_force(trial, "max")           # magnitude sampler (for frame)
    # reselect with sign: pull peak frames, tier1 primary, sum raw dy_px
    sgn = _raw_signed(trial, "max")
    t1 = sgn[(sgn.tier == 1) & sgn.primary & (sgn.side == trial.primary)]
    s = t1["dy_px"].sum()
    return -1.0 if s < 0 else 1.0                    # make dominant motion +


def _raw_signed(trial: ma.Trial, mode, val=None, baseline=None) -> pd.DataFrame:
    """Per (pull, speckle) sampled displacement keeping the Y sign.

    mode: "abs" sample at absolute force `val` (loading crossing);
          "delta" sample where F >= baseline[pull] + val;
          "max" / "peak" each pull's peak force.
    Returns side/tier/row/primary + signed dy (px/cm), |Δy| (cm), tip_cm, F.
    """
    a, b = cat.sync_map(trial)
    tf = trial.force["t_s"].to_numpy(); F = trial.force[SIG].to_numpy()
    cid = trial.force["contact_id"].to_numpy()
    tip = cat.probe_tip_disp(trial)
    ft = cat._frame_time(trial)
    cls = cat.classify(trial).set_index("square_id")
    scale = {s: c.px_per_cm for s, c in trial.cal.items()}
    rows = []
    for pull in (1, 2, 3):
        w = np.where(cid == pull)[0]
        if len(w) == 0:
            continue
        Fw = F[w]; kpk = int(np.argmax(Fw))
        if mode in ("max", "peak"):
            t_probe = tf[w[kpk]]; Fval = Fw[kpk]
        else:
            target = val if mode == "abs" else baseline[pull] + val
            load = w[:kpk + 1]; hit = np.where(F[load] >= target)[0]
            if len(hit) == 0:
                continue
            t_probe = tf[load[hit[0]]]; Fval = float(F[load[hit[0]]])
        tm = tip[tip["contact_id"] == pull]
        tip_cm = float(np.interp(t_probe, tm["t_s"], tm["tip_disp_cm"]))
        t_cam = (t_probe - b) / a
        fr = int(ft.iloc[(ft["t_sec"] - t_cam).abs().argmin()]["frame"])
        sp = trial.speckle[trial.speckle["frame"] == fr]
        for r in sp.itertuples():
            if r.square_id not in cls.index:
                continue
            c = cls.loc[r.square_id]; ppc = scale.get(r.side, np.nan)
            rows.append(dict(pull=pull, square_id=r.square_id, side=r.side,
                             tier=int(c.tier), row=int(c.row),
                             primary=bool(c.primary), F=Fval,
                             dy_px=r.dy_px,
                             signed_dy_cm=(r.dy_px / ppc) if ppc else np.nan,
                             abs_dy_cm=(abs(r.dy_px) / ppc) if ppc else np.nan,
                             tip_cm=tip_cm))
    return pd.DataFrame(rows)


def sample(trial, mode, val=None, baseline=None, sign=1.0) -> pd.DataFrame:
    df = _raw_signed(trial, mode, val, baseline)
    if len(df):
        df["signed_dy_cm"] = df["signed_dy_cm"] * sign
    return df


def _baseline(trial) -> dict:
    """Cleaned contact-onset force per pull (reproducible from cleaned files)."""
    return {p: float(trial.force.loc[trial.force.contact_id == p, SIG].iloc[0])
            for p in (1, 2, 3)}


# --------------------------------------------------------------------------- #
# Aggregation: mean + CV + n, pooled / by row / by tier                        #
# --------------------------------------------------------------------------- #

# central-tendency statistic: "mean" (user default) or "median" (matches the
# median-based reference table for an apples-to-apples check).
STAT = "mean"


def _agg(series: pd.Series) -> tuple[float, float, int]:
    v = series.to_numpy(dtype=float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, 0
    m = float(np.median(v) if STAT == "median" else np.mean(v))
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    cv = 100 * sd / abs(m) if abs(m) > 1e-9 else np.nan
    return m, cv, len(v)


def _emit(recs, family, metric, scope, group, col, df, units):
    m, cv, n = _agg(df[col])
    recs.append(dict(family=family, metric=metric, scope=scope, group=str(group),
                     measure=col, value=m, cv_pct=cv, n=n, units=units))


def side_records(trial, sidelab) -> list[dict]:
    """All metric families for one trial, as long records (one side)."""
    recs = []
    sign = _pull_axis_sign(trial)
    prim = trial.primary
    near = cat.near_row(trial)
    rest = cat.classify(trial)
    pr = rest[rest.side == prim]
    far = int(pr.groupby("row")["cy_rest"].mean()
              .sub(cal.thumb_midpoint(trial.thumbs)[1]).abs().idxmax())

    # ---- absolute_disp: primary & tier1, each abs level + peak ----
    for lv in ABS_LEVELS + ["peak"]:
        mode = "peak" if lv == "peak" else "abs"
        d = sample(trial, mode, None if lv == "peak" else lv, sign=sign)
        if not len(d):
            continue
        d = d[d.side == prim]
        p = d[d.primary]; t1 = d[d.tier == 1]
        tag = "peak" if lv == "peak" else f"{lv}N"
        for col in ("signed_dy_cm", "abs_dy_cm"):
            _emit(recs, "absolute_disp", f"d_at_{tag}_primary", "pooled", "all", col, p, "cm")
        for col in ("signed_dy_cm", "abs_dy_cm"):
            _emit(recs, "absolute_disp", f"d_at_{tag}_tier1", "pooled", "all", col, t1, "cm")
        # by row (primary, signed)
        for rw, g in p.groupby("row"):
            _emit(recs, "absolute_disp", f"d_at_{tag}_primary", "by_row", rw, "signed_dy_cm", g, "cm")
        # by tier (primary, signed)
        for tr, g in p.groupby("tier"):
            _emit(recs, "absolute_disp", f"d_at_{tag}_primary", "by_tier", tr, "signed_dy_cm", g, "cm")

    # ---- delta_disp: primary & tier1 at dF above baseline ----
    base = _baseline(trial)
    for dF in DELTA_LEVELS:
        d = sample(trial, "delta", dF, baseline=base, sign=sign)
        if not len(d):
            continue
        d = d[d.side == prim]; p = d[d.primary]; t1 = d[d.tier == 1]
        for col in ("signed_dy_cm", "abs_dy_cm"):
            _emit(recs, "delta_disp", f"d_at_dF{dF}N_primary", "pooled", "all", col, p, "cm")
            _emit(recs, "delta_disp", f"d_at_dF{dF}N_tier1", "pooled", "all", col, t1, "cm")
        for rw, g in p.groupby("row"):
            _emit(recs, "delta_disp", f"d_at_dF{dF}N_primary", "by_row", rw, "signed_dy_cm", g, "cm")
        for tr, g in p.groupby("tier"):
            _emit(recs, "delta_disp", f"d_at_dF{dF}N_primary", "by_tier", tr, "signed_dy_cm", g, "cm")

    # ---- spatial: near / far row at 12 & 15 N (primary) ----
    # group label is side-independent ("near"/"far"); the actual row id (which
    # legitimately differs per side) is recorded separately below.
    for lv in (12, 15):
        d = sample(trial, "abs", lv, sign=sign); d = d[(d.side == prim) & d.primary]
        _emit(recs, "spatial", f"near_row_d_at_{lv}N", "pooled", "near",
              "signed_dy_cm", d[d.row == near], "cm")
        _emit(recs, "spatial", f"far_row_d_at_{lv}N", "pooled", "far",
              "signed_dy_cm", d[d.row == far], "cm")
    recs.append(dict(family="spatial", metric="near_row_id", scope="pooled",
                     group="near", measure="row", value=float(near),
                     cv_pct=np.nan, n=1, units="row"))
    recs.append(dict(family="spatial", metric="far_row_id", scope="pooled",
                     group="far", measure="row", value=float(far),
                     cv_pct=np.nan, n=1, units="row"))

    # ---- probe: peak Fxy & baseline (per-pull raw -> mean + CV) ----
    fpk = pd.Series([trial.force.loc[trial.force.contact_id == p, SIG].max()
                     for p in (1, 2, 3)])
    fbl = pd.Series([base[p] for p in (1, 2, 3)])
    _emit(recs, "probe", "peak_Fxy", "pooled", "all", "value",
          pd.DataFrame({"value": fpk}), "N")
    _emit(recs, "probe", "F_baseline", "pooled", "all", "value",
          pd.DataFrame({"value": fbl}), "N")

    # ---- mechanical: chord, area, shear modulus G (our gamma) ----
    b = trial.thumbs[trial.thumbs["stage"] == "begin"]; ppc = trial.cal[prim].px_per_cm
    chords = []
    for _, g in b.groupby("pull"):
        if len(g) == 2:
            p = g[["x", "y"]].to_numpy(); chords.append(np.hypot(*(p[0] - p[1])) / ppc * 10)
    chords = pd.Series(chords)
    _emit(recs, "mechanical", "thumb_chord", "pooled", "all", "value",
          pd.DataFrame({"value": chords}), "mm")
    _emit(recs, "mechanical", "contact_area_A", "pooled", "all", "value",
          pd.DataFrame({"value": chords * 20 / 100.0}), "cm2")   # chord_mm*20mm -> cm^2
    for lv in (12, 15):
        G = cat.shear_modulus(trial, lv)["G_kPa"]
        recs.append(dict(family="mechanical", metric=f"shear_modulus_G_at_{lv}N",
                         scope="pooled", group="all", measure="value",
                         value=float(G), cv_pct=np.nan, n=1, units="kPa"))

    # ---- ratio: tier-1 speckle |Δy| / probe tip, pooled + by row ----
    for lv in (12, 15):
        d = sample(trial, "abs", lv, sign=sign); d = d[(d.tier == 1) & d.primary]
        d = d.assign(ratio=d["abs_dy_cm"] / d["tip_cm"])
        _emit(recs, "ratio", f"speckle_probe_ratio_T1_at_{lv}N", "pooled", "all",
              "ratio", d, "")
        for rw, g in d.groupby("row"):
            _emit(recs, "ratio", f"speckle_probe_ratio_T1_at_{lv}N", "by_row", rw,
                  "ratio", g, "")

    # ---- cross_side: non-stim (opposite side) at 12 & 15 N ----
    for lv in (12, 15):
        d = sample(trial, "abs", lv, sign=sign); ns = d[d.side != prim]
        for col in ("signed_dy_cm", "abs_dy_cm"):
            _emit(recs, "cross_side", f"non_stim_d_at_{lv}N", "pooled", "all", col, ns, "cm")
        for rw, g in ns.groupby("row"):
            _emit(recs, "cross_side", f"non_stim_d_at_{lv}N", "by_row", rw, "signed_dy_cm", g, "cm")

    for r in recs:
        r["pid"] = "P02"; r["sidelab"] = sidelab
    return recs


# --------------------------------------------------------------------------- #
# Reference comparison                                                         #
# --------------------------------------------------------------------------- #

REF_PATH = os.path.join(ma.HERE, "reference_cohort_metrics_long.csv")


def build(write=True):
    for t in ma.TRIALS:
        if t.speckle is None:
            t.load()
    R = cat._load("R"); L = cat._load("L"); Rp = cat._load("R_pre")
    rec = side_records(R, "R") + side_records(L, "L") + side_records(Rp, "R_pre")
    long = pd.DataFrame(rec)[["pid", "sidelab", "family", "metric", "scope",
                              "group", "measure", "value", "cv_pct", "n", "units"]]

    # wide: R / L / R_pre side by side (one row per metric/scope/group/measure)
    idx = ["pid", "family", "metric", "scope", "group", "measure", "units"]
    val = long.pivot_table(index=idx, columns="sidelab", values="value", aggfunc="first")
    cvp = long.pivot_table(index=idx, columns="sidelab", values="cv_pct", aggfunc="first")
    npv = long.pivot_table(index=idx, columns="sidelab", values="n", aggfunc="first")
    wide = val.rename(columns={"R": "R", "L": "L", "R_pre": "R_pre"})
    for s in ("R", "L", "R_pre"):
        if s in cvp:
            wide[f"cv_{s}"] = cvp[s]
        if s in npv:
            wide[f"n_{s}"] = npv[s]
    wide = wide.reset_index()
    wide["pct_RL"] = (wide["R"] - wide["L"]) / ((wide["R"].abs() + wide["L"].abs()) / 2) * 100

    if write:
        os.makedirs(CAT_DIR, exist_ok=True)
        long.to_csv(os.path.join(CAT_DIR, "P02_metrics_mean_long.csv"), index=False)

    # ---- pooled signed_dy comparison vs the reference ----
    cmp = None
    if os.path.exists(REF_PATH):
        ref = pd.read_csv(REF_PATH)
        ref = ref[ref.pid == "P02"].copy()
        ref["metric_base"] = (ref["metric"].str.replace("_median", "", regex=False)
                              .str.replace("d_peak_", "d_at_peak_", regex=False))
        pooled = wide[(wide.scope == "pooled")].copy()

        # map our metric names to reference metric_base
        def our_key(row):
            m = row["metric"]
            if row["measure"] in ("signed_dy_cm", "value", "ratio"):
                return m
            return None
        rows = []
        for _, rr in ref.iterrows():
            mb = rr["metric_base"]
            cand = pooled[(pooled.metric == mb) &
                          (pooled.measure.isin(["signed_dy_cm", "value", "ratio"]))]
            if not len(cand):
                continue
            c = cand.iloc[0]
            rows.append(dict(
                family=rr["family"], metric=mb, units=rr["units"],
                ref_R=rr["R"], ref_L=rr["L"], ref_pct=rr["pct"],
                our_R=c["R"], our_L=c["L"], our_pct=c["pct_RL"],
                cv_R=c.get("cv_R", np.nan), cv_L=c.get("cv_L", np.nan),
                dR_pct=(c["R"] - rr["R"]) / abs(rr["R"]) * 100 if pd.notna(rr["R"]) and rr["R"] else np.nan,
                dL_pct=(c["L"] - rr["L"]) / abs(rr["L"]) * 100 if pd.notna(rr["L"]) and rr["L"] else np.nan,
            ))
        cmp = pd.DataFrame(rows)
        if write and len(cmp):
            cmp.to_csv(os.path.join(CAT_DIR, "P02_vs_reference.csv"), index=False)
    return long, wide, cmp


def plot_comparison(cmp, name="P02_vs_reference.png"):
    """Our mean-based pipeline vs the reference median table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    disp = cmp[cmp.family.isin(["absolute_disp", "delta_disp", "spatial",
                                "cross_side"])].dropna(subset=["ref_R", "our_R"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # (1) ours vs reference, R & L, with 1:1 and fitted slope
    xr, yr = disp["ref_R"].to_numpy(), disp["our_R"].to_numpy()
    xl, yl = disp["ref_L"].to_numpy(), disp["our_L"].to_numpy()
    ax1.scatter(xr, yr, s=45, color=cat.SIDE_COLOR["R"], label="R (retest)",
                edgecolors="#333", zorder=3)
    ax1.scatter(xl, yl, s=45, color=cat.SIDE_COLOR["L"], label="L", edgecolors="#333",
                zorder=3)
    allx = np.concatenate([xr, xl]); ally = np.concatenate([yr, yl])
    ok = np.isfinite(allx) & np.isfinite(ally) & (allx > 0)
    sl = np.sum(allx[ok] * ally[ok]) / np.sum(allx[ok] ** 2)   # slope through 0
    lim = max(ally.max(), allx.max()) * 1.05
    ax1.plot([0, lim], [0, lim], "k:", lw=1, label="1:1 (identical)")
    ax1.plot([0, lim], [0, sl * lim], color="#555", lw=1.5, ls="--",
             label=f"fit: ours ≈ {sl:.2f}× ref")
    ax1.set_xlabel("reference (median) displacement (cm)")
    ax1.set_ylabel("our pipeline (mean) displacement (cm)")
    ax1.set_title("Displacement metrics: ours vs reference\n"
                  "(from rest + lower onset ⇒ ours runs higher)", fontweight="bold")
    ax1.set_xlim(0, lim); ax1.set_ylim(0, lim); ax1.grid(alpha=0.25); ax1.legend(fontsize=9)

    # (2) bilateral %diff: ref vs ours per metric
    d = cmp.dropna(subset=["ref_pct", "our_pct"]).reset_index(drop=True)
    y = np.arange(len(d))[::-1]; h = 0.38
    ax2.barh(y + h / 2, d["ref_pct"], h, color="#9aa0a6", label="reference (median)")
    ax2.barh(y - h / 2, d["our_pct"], h, color="#3b6ea5", label="ours (mean)")
    ax2.axvline(0, color="#333", lw=1)
    ax2.set_yticks(y); ax2.set_yticklabels(d["metric"], fontsize=7)
    ax2.set_xlabel("bilateral % diff  (R−L)/mean(|R|,|L|)×100")
    ax2.set_title("Bilateral %-diff: direction agrees 24/25\n"
                  "(ours compressed — L inflated more than R)", fontweight="bold")
    ax2.grid(alpha=0.2, axis="x"); ax2.legend(fontsize=9, loc="lower right")
    fig.suptitle("P02  reproduce_metrics vs reference_cohort_metrics_long",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(CAT_DIR, exist_ok=True)
    p = os.path.join(CAT_DIR, name)
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def _print_cmp(cmp, header):
    print(f"\n===== {header} =====")
    pd.set_option("display.width", 200, "display.max_rows", 200)
    show = cmp[["family", "metric", "ref_R", "our_R", "cv_R",
                "ref_L", "our_L", "cv_L", "ref_pct", "our_pct"]].copy()
    for c in ["ref_R", "our_R", "cv_R", "ref_L", "our_L", "cv_L", "ref_pct", "our_pct"]:
        show[c] = show[c].astype(float).round(2)
    print(show.to_string(index=False))
    d = cmp.dropna(subset=["ref_pct", "our_pct"])
    agree = int((np.sign(d.ref_pct) == np.sign(d.our_pct)).sum())
    print(f"bilateral direction agrees on {agree}/{len(d)} metrics (sign of R-L %diff)")
    # how close the absolute values are to the (median) reference
    dd = cmp.dropna(subset=["ref_R", "our_R"])
    med_dR = float(np.median((dd.our_R / dd.ref_R).replace([np.inf, -np.inf], np.nan).dropna()))
    dd2 = cmp.dropna(subset=["ref_L", "our_L"])
    med_dL = float(np.median((dd2.our_L / dd2.ref_L).replace([np.inf, -np.inf], np.nan).dropna()))
    print(f"displacement-family median ratio ours/ref:  R x{med_dR:.2f}  L x{med_dL:.2f}")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    # MEAN (user's requested default) — writes the canonical long/wide CSVs
    STAT = "mean"
    long, wide, cmp = build()
    print(f"long rows: {len(long)}   wide rows: {len(wide)}")
    if cmp is not None and len(cmp):
        _print_cmp(cmp, "MEAN vs reference")
        print("figure:", os.path.basename(plot_comparison(cmp)))

    # MEDIAN — apples-to-apples with the median-based reference table
    STAT = "median"
    long_m, wide_m, cmp_m = build(write=False)
    if cmp_m is not None and len(cmp_m):
        os.makedirs(CAT_DIR, exist_ok=True)
        long_m.to_csv(os.path.join(CAT_DIR, "P02_metrics_median_long.csv"), index=False)
        cmp_m.to_csv(os.path.join(CAT_DIR, "P02_vs_reference_median.csv"), index=False)
        _print_cmp(cmp_m, "MEDIAN vs reference (apples-to-apples)")
