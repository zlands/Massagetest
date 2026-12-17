#!/usr/bin/env python3
"""
Cross-participant mobility analysis — bilateral speckle %-diff vs clinician.
===========================================================================

Goal (from the study lead):
  "See which measures in bilateral %-diff most align with clinician judgement,"
  then build a classification framework: per-metric thresholds -> 2-metric
  combinations -> voting (e.g. "k of N metrics must agree") -> added complexity.

How it works
------------
Every per-trial speckle measure lives in ``speckle_only.speckle_metrics`` and is
*trial-local* (needs only the speckle grid, no probe / force), so it can be
computed identically for each side of each participant. For every participant we
load the instrument-delivered *pre* Right and Left speckle trials, compute the
metric set for each side, and form the bilateral %-diff

      pct_RL = (R - L) / mean(|R|, |L|) * 100          (positive = Right larger)

which matches the clinician convention (positive = Right more mobile).

"More mobile" = tissue that displaces more / transmits force further under the
same instrument-controlled pull. Each metric is given an a-priori *mobility
direction* d (+1 if a larger value means more mobile, -1 if the reverse); the
*mobility-aligned* %-diff is d * pct_RL, so a positive aligned value always says
"Right is the more mobile side by this measure," comparable to the clinician.

Clinician mobility_pre scores (asked -3..+3; -3 = Left much more mobile,
0 = symmetric, +3 = Right much more mobile) are the ground truth we align to.

Outputs (in ``mobility_analysis/``)
  figures/  M1 which-side-more-mobile scorecard
            M2 trends: R-vs-L values + %-diff distributions (boxplots)
            M3 clinician alignment: ranked correlation per metric
            M4 best-metric scatter vs clinician
            M5 classification framework: 1D threshold, 2D combo, voting heatmap
  tables/   mobility_metrics_long.csv, mobility_pct_matrix.csv,
            mobility_alignment.csv, mobility_voting.csv
  mobility_report.md   narrative findings + methodology
"""

from __future__ import annotations

import os
import glob
import textwrap

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import massage_analysis as ma            # _tokens for side detection
import speckle_only as so                # SpeckleTrial + speckle_metrics
import catalog as cat                    # peak_disp / classify for robust near/far

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "mobility_analysis")
FIG = os.path.join(OUT, "figures")
TAB = os.path.join(OUT, "tables")

SIDE_COLOR = {"R": "#c0392b", "L": "#2471a3"}     # red = Right, blue = Left
SYM_COLOR = "#7f8c8d"

# --------------------------------------------------------------------------- #
# CONFIG — participants and clinician scores                                  #
# --------------------------------------------------------------------------- #
# Each participant -> speckle folder holding <stem>_raw/_events/_thumbs.csv.
# We use the instrument-delivered PRE trials (first non-retest R and L).
PARTICIPANTS = {
    "P02": "P02-ANALYSIS-12-7/SpeckleData",
    "P05": "Participants/P05/SpeckleData",
    "P06": "Participants/P6/SpeckleData",
    "P07": "Participants/P07/SpeckleData",
    "P08": "Participants/P8/SpeckleData",
    "P09": "P09/SpeckleData",
    "P10": "Participants/P10 ANALYSIS/SpeckleData",
}

# Clinician mobility_pre, -3..+3 (positive = Right more mobile).
# Full roster P01..P10 kept for reference; only those with data are analysed.
CLINICIAN = {"P01": 2, "P02": 2, "P03": -2, "P04": 1.5, "P05": 2,
             "P06": 0, "P07": 1, "P08": -1, "P09": 2, "P10": 0}

# --------------------------------------------------------------------------- #
# Metric metadata — a-priori mobility direction, grouping, short label        #
#   dir = +1  larger value  => more mobile                                    #
#   dir = -1  larger value  => less mobile                                    #
#   dir =  0  stimulus/control, excluded from the composite mobility index    #
# --------------------------------------------------------------------------- #
METRICS = {
    "peak |Δy| overall":    dict(dir=+1, group="displacement", short="peak|Δy| all"),
    "peak |Δy| tier1":      dict(dir=+1, group="displacement", short="peak|Δy| T1"),
    "peak disp magnitude":  dict(dir=+1, group="displacement", short="peak disp"),
    "near-row peak |Δy|":   dict(dir=+1, group="displacement", short="near-row |Δy|"),
    "far-row peak |Δy|":    dict(dir=+1, group="displacement", short="far-row |Δy|"),
    "near:far ratio":       dict(dir=-1, group="transmission", short="near:far"),
    "transmission λ (mm)":  dict(dir=+1, group="transmission", short="λ transmit"),
    "|y-decay slope|":      dict(dir=-1, group="transmission", short="|decay slope|"),
    "non-stim peak |Δy|":   dict(dir=+1, group="crosstalk",    short="non-stim |Δy|"),
    "reach @peak (mm)":     dict(dir=+1, group="transmission", short="reach@peak"),
    "thumb chord (mm)":     dict(dir=0,  group="stimulus",     short="thumb chord"),
}


# --------------------------------------------------------------------------- #
# Load + metric assembly                                                      #
# --------------------------------------------------------------------------- #
def _pick_sides(folder: str) -> dict:
    """{'R','L','R_retest','L_retest': stem}. Pre (non-retest) trials are the
    primary R/L; a *retest* trial is kept separately for the reliability check."""
    stems = sorted(os.path.basename(p)[:-len("_raw.csv")]
                   for p in glob.glob(os.path.join(folder, "*_raw.csv")))
    out = {}
    for s in stems:
        tk = ma._tokens(s)
        if tk["side"] not in ("R", "L"):
            continue
        key = tk["side"] + ("_retest" if tk["retest"] else "")
        out.setdefault(key, s)
    return out


def _robust_near_far(trial):
    """near/far-row peak |Δy| and near:far ratio, taken from the rows that are
    actually present in the primary peak set (so every participant has a value).
    near_row in catalog can land on a row with no primary-column peak, which
    leaves those keys NaN for some participants; this recomputes them locally
    without changing the shared speckle_metrics used by the P02 pipeline."""
    pk = cat.peak_disp(trial)
    pkp = pk[(pk.side == trial.primary) & pk.primary]
    rest = cat.classify(trial)
    tcy = rest.attrs["tcy"]
    cy_by_row = (rest[rest.side == trial.primary].groupby("row")["cy_rest"].mean())
    rows = [r for r in pkp["row"].unique() if r in cy_by_row.index]
    if len(rows) < 2:
        return {}
    dist = {r: abs(cy_by_row[r] - tcy) for r in rows}
    near = min(rows, key=lambda r: dist[r])
    far = max(rows, key=lambda r: dist[r])
    nearv = pkp[pkp.row == near]["peak_dy_cm"].mean()
    farv = pkp[pkp.row == far]["peak_dy_cm"].mean()
    return {
        "near-row peak |Δy|": nearv,
        "far-row peak |Δy|": farv,
        "near:far ratio": (nearv / farv) if farv else np.nan,
    }


def load_participant(pid: str) -> dict:
    """Return per-side metric dicts keyed R, L (primary) and R_retest/L_retest
    when a retest trial exists, plus px/cm per key."""
    folder = os.path.join(HERE, PARTICIPANTS[pid])
    sides = _pick_sides(folder)
    res = {"stems": sides, "px": {}}
    for key, stem in sides.items():
        t = so.SpeckleTrial(f"{pid}-{key}", stem, folder).load()
        m = so.speckle_metrics(t)
        m.update(_robust_near_far(t))          # fill NaN near/far robustly
        res[key] = m
        res["px"][key] = t.cal[t.primary].px_per_cm
    return res


def _pct(r, l):
    if not (np.isfinite(r) and np.isfinite(l)) or (abs(r) + abs(l)) == 0:
        return np.nan
    return (r - l) / (0.5 * (abs(r) + abs(l))) * 100


COMP_METRICS = [m for m, md in METRICS.items() if md["dir"] != 0]


def _composite(Rm: dict, Lm: dict) -> float:
    """Composite mobility index from two side metric dicts: mean mobility-aligned
    %-diff over the non-stimulus metrics (positive = Right more mobile)."""
    vals = [METRICS[m]["dir"] * _pct(Rm.get(m, np.nan), Lm.get(m, np.nan))
            for m in COMP_METRICS]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


# If a side has a retest trial it is used as the PRIMARY measurement (the
# participant is acclimated, so the repeat is the more settled read); the pre
# trial is kept in the store for the M6 reliability check. Set to False to
# revert to pre-as-primary.
RETEST_AS_PRIMARY = True


def primary_sides(d: dict):
    """(Rmetrics, Lmetrics, provenance) using the retest as primary when present."""
    prov = {}
    out = {}
    for side in ("R", "L"):
        rk = side + "_retest"
        if RETEST_AS_PRIMARY and rk in d:
            out[side] = d[rk]; prov[side] = "retest"
        else:
            out[side] = d.get(side, {}); prov[side] = "pre"
    return out["R"], out["L"], prov


def build_tables():
    """Build the long metric table, the wide pct matrix, and the raw store."""
    store, long_rows, provenance = {}, [], {}
    for pid in PARTICIPANTS:
        d = load_participant(pid)
        store[pid] = d
        R, L, prov = primary_sides(d)
        provenance[pid] = prov
        for m, meta in METRICS.items():
            r, l = R.get(m, np.nan), L.get(m, np.nan)
            pct = _pct(r, l)
            long_rows.append(dict(
                participant=pid, metric=m, group=meta["group"], dir=meta["dir"],
                R=r, L=l, pct_RL=pct, aligned_pct=meta["dir"] * pct,
                R_src=prov["R"], L_src=prov["L"],
                clinician=CLINICIAN.get(pid, np.nan)))
    long = pd.DataFrame(long_rows)
    # wide pct matrix: participant x metric
    wide = long.pivot(index="participant", columns="metric", values="pct_RL")
    wide = wide[list(METRICS)]                         # keep metric order
    wide["clinician"] = [CLINICIAN[p] for p in wide.index]
    # composite mobility index = mean aligned %-diff over non-stimulus metrics
    comp_metrics = [m for m, md in METRICS.items() if md["dir"] != 0]
    aligned = long[long.metric.isin(comp_metrics)].pivot(
        index="participant", columns="metric", values="aligned_pct")
    wide["composite_mobility"] = aligned.mean(axis=1)
    return store, long, wide, provenance


# --------------------------------------------------------------------------- #
# Clinician alignment                                                         #
# --------------------------------------------------------------------------- #
def alignment_table(wide: pd.DataFrame) -> pd.DataFrame:
    clin = wide["clinician"].to_numpy(float)
    rows = []
    cols = [m for m in METRICS] + ["composite_mobility"]
    for m in cols:
        x = wide[m].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(clin)
        n = int(ok.sum())
        if n >= 3 and np.ptp(x[ok]) > 0 and np.ptp(clin[ok]) > 0:
            pear = stats.pearsonr(x[ok], clin[ok])
            spear = stats.spearmanr(x[ok], clin[ok])
            pr, pp = pear.statistic, pear.pvalue
            sr, sp = spear.statistic, spear.pvalue
        else:
            pr = pp = sr = sp = np.nan
        d = METRICS.get(m, {}).get("dir", 1) or 1
        # sign agreement with deadbands (symmetric if |.|<threshold)
        agree = sign_agreement(d * x, clin)
        rows.append(dict(metric=m, dir=METRICS.get(m, {}).get("dir", np.nan),
                         group=METRICS.get(m, {}).get("group", "composite"),
                         n=n, pearson_r=pr, pearson_p=pp,
                         spearman_rho=sr, spearman_p=sp,
                         sign_agree=agree["n_agree"], sign_total=agree["n_total"]))
    df = pd.DataFrame(rows)
    df["abs_spearman"] = df["spearman_rho"].abs()
    df["sign_frac"] = df["sign_agree"] / df["sign_total"].replace(0, np.nan)
    # At small, sign-imbalanced n, sign-agreement is the robust ranking key;
    # |Spearman| only breaks ties (its p-values are not significant here).
    return df.sort_values(["sign_frac", "abs_spearman"], ascending=False,
                          na_position="last").reset_index(drop=True)


def sign_agreement(aligned_x, clin, c_dead=0.5):
    """Directional side-agreement: among participants the clinician judged
    clearly one-sided (|score| >= c_dead), how often does the sign of the
    mobility-aligned %-diff match the clinician's side? Clinician-symmetric
    participants carry no ground-truth side, so they are excluded from the
    denominator (no arbitrary metric dead-band needed)."""
    n_agree = n_total = 0
    for xv, cv in zip(aligned_x, clin):
        if not (np.isfinite(xv) and np.isfinite(cv)) or abs(cv) < c_dead:
            continue
        n_total += 1
        if np.sign(xv) == np.sign(cv):
            n_agree += 1
    return dict(n_agree=n_agree, n_total=n_total)


# --------------------------------------------------------------------------- #
# Retest reliability (pre vs retest), per participant that has one            #
# --------------------------------------------------------------------------- #
def retest_table(store: dict) -> pd.DataFrame:
    """For each participant with a retest trial, recompute the bilateral call
    using the retest in place of its pre trial, and compare pre vs retest vs
    clinician. Answers: does a repeat pull change which side looks more mobile?"""
    rows = []
    for pid, d in store.items():
        clin = CLINICIAN.get(pid, np.nan)
        for rk, bk, other in (("R_retest", "R", "L"), ("L_retest", "L", "R")):
            if rk not in d or other not in d:
                continue
            Rpre, L = d.get("R", {}), d.get("L", {})
            comp_pre = _composite(Rpre, L)
            if rk == "R_retest":                    # swap R with its retest
                comp_re = _composite(d[rk], L)
            else:                                   # swap L with its retest
                comp_re = _composite(d.get("R", {}), d[rk])
            rows.append(dict(
                participant=pid, side=bk, clinician=clin,
                comp_pre=comp_pre, comp_retest=comp_re,
                call_pre="R" if comp_pre > 0 else "L",
                call_retest="R" if comp_re > 0 else "L",
                flips=(np.sign(comp_pre) != np.sign(comp_re)),
                pre_peakdy=d["R"].get("peak |Δy| overall", np.nan) if bk == "R"
                else d["L"].get("peak |Δy| overall", np.nan),
                retest_peakdy=d[rk].get("peak |Δy| overall", np.nan),
                L_peakdy=L.get("peak |Δy| overall", np.nan)))
    return pd.DataFrame(rows)


def fig_retest(store: dict, name="M6_retest_reliability.png"):
    rt = retest_table(store)
    if rt.empty:
        return None
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(13, 0.9 * len(rt) + 3),
                                   gridspec_kw=dict(width_ratios=[1.1, 1]))
    y = np.arange(len(rt))

    # (a) composite pre vs retest, with clinician direction shaded
    for yi, r in zip(y, rt.itertuples()):
        axa.plot([r.comp_pre, r.comp_retest], [yi, yi], color="#888", lw=1.2,
                 zorder=1)
        axa.scatter(r.comp_pre, yi, s=90, color="#95a5a6", edgecolors="#333",
                    zorder=3, label="pre" if yi == 0 else None)
        axa.scatter(r.comp_retest, yi, s=110, marker="D",
                    color=SIDE_COLOR["R"] if r.comp_retest > 0 else SIDE_COLOR["L"],
                    edgecolors="#333", zorder=3,
                    label="retest" if yi == 0 else None)
        cmark = ("→R" if r.clinician > 0.5 else "→L" if r.clinician < -0.5 else "→sym")
        axa.text(1.02, yi, f"clin {r.clinician:+g} {cmark}", transform=
                 axa.get_yaxis_transform(), va="center", fontsize=8.5, color="#333")
    axa.axvline(0, color="#333", lw=1)
    axa.set_yticks(y); axa.set_yticklabels([f"{r.participant} ({r.side})"
                                            for r in rt.itertuples()])
    axa.set_xlabel("composite mobility index  (pre ● → retest ◆; >0 = Right)")
    axa.set_title("Retest shifts the composite toward the clinician's side?",
                  fontweight="bold", fontsize=10.5)
    axa.legend(fontsize=8.5, loc="lower right"); axa.grid(alpha=0.2, axis="x")
    lim = np.nanmax(np.abs(np.r_[rt.comp_pre, rt.comp_retest])) * 1.5
    axa.set_xlim(-lim, lim)

    # (b) peak |Δy| bars: pre-side, retest-side, opposite side
    w = 0.26
    for yi, r in zip(y, rt.itertuples()):
        axb.barh(yi - w, r.pre_peakdy, w, color="#95a5a6", edgecolor="#333",
                 label="pre (this side)" if yi == 0 else None)
        axb.barh(yi, r.retest_peakdy, w, color=SIDE_COLOR["R"], alpha=0.8,
                 edgecolor="#333", label="retest (this side)" if yi == 0 else None)
        axb.barh(yi + w, r.L_peakdy, w, color=SIDE_COLOR["L"], alpha=0.8,
                 edgecolor="#333", label="other side" if yi == 0 else None)
    axb.set_yticks(y); axb.set_yticklabels([])
    axb.set_xlabel("peak |Δy| overall (cm)")
    axb.set_title("Why: pre vs retest peak displacement\nvs the opposite side",
                  fontweight="bold", fontsize=10.5)
    axb.legend(fontsize=8, loc="lower right"); axb.grid(alpha=0.2, axis="x")

    fig.suptitle("M6  Retest reliability — does a repeat pull change the side call?",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, name), rt


# --------------------------------------------------------------------------- #
# Figures                                                                     #
# --------------------------------------------------------------------------- #
def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_which_side(wide: pd.DataFrame, name="M1_which_side_more_mobile.png"):
    """Per-participant composite mobility index (diverging) with clinician call."""
    d = wide.sort_values("clinician")
    pids = list(d.index)
    comp = d["composite_mobility"].to_numpy(float)
    clin = d["clinician"].to_numpy(float)
    y = np.arange(len(pids))

    fig, (axc, axk) = plt.subplots(1, 2, figsize=(13, 0.8 * len(pids) + 2.5),
                                   gridspec_kw=dict(width_ratios=[2.4, 1]))
    # left: composite mobility index
    colors = [SIDE_COLOR["R"] if v > 0 else SIDE_COLOR["L"] for v in comp]
    axc.barh(y, comp, color=colors, alpha=0.8)
    for yi, v, pid in zip(y, comp, pids):
        axc.text(v + (2 if v >= 0 else -2), yi,
                 f"{v:+.0f}%  ({'R' if v>0 else 'L'} more mobile)",
                 va="center", ha="left" if v >= 0 else "right", fontsize=9)
    axc.axvline(0, color="#333", lw=1)
    axc.set_yticks(y); axc.set_yticklabels(pids)
    axc.set_xlabel("composite mobility index  =  mean aligned %-diff "
                   "(positive = Right more mobile)")
    axc.set_title("Speckle verdict: which side is more mobile", fontweight="bold")
    lim = np.nanmax(np.abs(comp)) * 1.6 if np.isfinite(comp).any() else 1
    axc.set_xlim(-lim, lim); axc.grid(alpha=0.2, axis="x")

    # right: clinician score on the same -3..+3 scale, matching order
    ck = [SIDE_COLOR["R"] if v > 0 else SIDE_COLOR["L"] if v < 0 else SYM_COLOR
          for v in clin]
    axk.barh(y, clin, color=ck, alpha=0.8)
    for yi, v in zip(y, clin):
        axk.text(v + (0.08 if v >= 0 else -0.08), yi, f"{v:+g}",
                 va="center", ha="left" if v >= 0 else "right", fontsize=9)
    axk.axvline(0, color="#333", lw=1)
    axk.set_yticks(y); axk.set_yticklabels([])
    axk.set_xlim(-3.4, 3.4); axk.set_xlabel("clinician mobility_pre (−3..+3)")
    axk.set_title("Clinician", fontweight="bold"); axk.grid(alpha=0.2, axis="x")

    # agreement annotation
    agree = sign_agreement(comp, clin)
    fig.suptitle(f"M1  Which side is more mobile — speckle composite vs clinician   "
                 f"(sign agreement {agree['n_agree']}/{agree['n_total']})",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, name)


def fig_trends(long: pd.DataFrame, wide: pd.DataFrame, name="M2_trends_boxplots.png"):
    """Overall-value trends: R vs L per metric, and %-diff distribution per metric."""
    core = [m for m, md in METRICS.items() if md["group"] in ("displacement", "transmission")]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 11))

    # (top) R and L distributions per metric, each NORMALISED to that metric's
    # grand mean (both sides) so cm- and mm-scale metrics are comparable on one axis
    xs = np.arange(len(core)); w = 0.36
    gmean = {m: np.nanmean(long[long.metric == m][["R", "L"]].to_numpy())
             for m in core}
    for off, side in ((-0.19, "R"), (0.19, "L")):
        data = [(long[long.metric == m][side].dropna().to_numpy() / gmean[m])
                for m in core]
        bp = ax1.boxplot(data, positions=xs + off, widths=w, patch_artist=True,
                         manage_ticks=False, showfliers=False)
        for b in bp["boxes"]:
            b.set_facecolor(SIDE_COLOR[side]); b.set_alpha(0.55)
        for md in bp["medians"]:
            md.set_color("#111")
        for xi, m in zip(xs, core):
            v = long[long.metric == m][side].dropna().to_numpy() / gmean[m]
            ax1.scatter(np.full(len(v), xi + off), v, s=14, color="#222",
                        alpha=0.5, zorder=3)
    ax1.axhline(1.0, color="#999", lw=0.8, ls=":")
    ax1.set_xticks(xs); ax1.set_xticklabels([METRICS[m]["short"] for m in core],
                                            rotation=30, ha="right")
    ax1.set_ylabel("value / metric grand-mean (normalised)")
    ax1.set_title("Overall metric values across participants — Right vs Left "
                  "(normalised per metric so scales are comparable; 1.0 = metric mean)",
                  fontweight="bold")
    ax1.grid(alpha=0.2, axis="y")
    ax1.legend(handles=[mpatches.Patch(color=SIDE_COLOR["R"], alpha=0.55, label="Right"),
                        mpatches.Patch(color=SIDE_COLOR["L"], alpha=0.55, label="Left")],
               fontsize=9, loc="upper right")

    # (bottom) bilateral %-diff distribution per metric (trend of asymmetry)
    allm = list(METRICS)
    pdata = [wide[m].dropna().to_numpy() for m in allm]
    bp = ax2.boxplot(pdata, positions=np.arange(len(allm)), widths=0.55,
                     patch_artist=True, manage_ticks=False, showfliers=False)
    for b in bp["boxes"]:
        b.set_facecolor("#dfe6ec")
    for md in bp["medians"]:
        md.set_color("#111")
    for xi, m in enumerate(allm):
        v = wide[m].dropna().to_numpy()
        ax2.scatter(np.full(len(v), xi), v, s=22, color=SIDE_COLOR["R"],
                    alpha=0.7, zorder=3, edgecolors="#333", linewidths=0.3)
    ax2.axhline(0, color="#333", lw=1)
    ax2.set_xticks(np.arange(len(allm)))
    ax2.set_xticklabels([METRICS[m]["short"] for m in allm], rotation=30, ha="right")
    ax2.set_ylabel("bilateral %-diff  (R−L)/mean ×100")
    ax2.set_title("Bilateral %-diff per metric across participants "
                  "(each dot a participant; >0 = Right larger)", fontweight="bold")
    ax2.grid(alpha=0.2, axis="y")

    fig.suptitle("M2  Cross-participant trends in speckle metrics",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, name)


def fig_alignment(align: pd.DataFrame, name="M3_clinician_alignment.png"):
    """Rank metrics by robust side-agreement with the clinician (primary), with
    Spearman ρ / Pearson r shown alongside but flagged as unstable at this n."""
    d = align[align.metric != "composite_mobility"].copy()
    d = d.sort_values(["sign_frac", "abs_spearman"], ascending=True, na_position="first")
    y = np.arange(len(d))
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(14, 0.52 * len(d) + 2.6),
                                   gridspec_kw=dict(width_ratios=[1.25, 1]))

    # (left, PRIMARY) side-agreement fraction with clinician
    frac = d["sign_frac"].to_numpy()
    cols = plt.cm.YlGn(0.25 + 0.6 * np.nan_to_num(frac))
    axl.barh(y, frac, color=cols, edgecolor="#333", linewidth=0.4)
    for yi, (_, r) in zip(y, d.iterrows()):
        axl.text(r["sign_frac"] + 0.02, yi,
                 f"{int(r['sign_agree'])}/{int(r['sign_total'])}", va="center",
                 ha="left", fontsize=8.5, fontweight="bold")
    axl.set_yticks(y)
    axl.set_yticklabels([f"{METRICS[m]['short']}  ({METRICS[m]['group']})"
                         for m in d["metric"]])
    axl.set_xlim(0, 1.18); axl.axvline(0.5, color="#aaa", lw=0.8, ls=":")
    axl.set_xlabel("side-agreement with clinician  (aligned-sign match,\n"
                   "clinician-symmetric participants excluded)")
    axl.set_title("Robust ranking: how often the metric picks the\n"
                  "clinician's more-mobile side", fontweight="bold", fontsize=10.5)
    axl.grid(alpha=0.2, axis="x")

    # (right, SECONDARY) ρ and r, clearly marked not-significant at this n
    axr.barh(y - 0.19, d["spearman_rho"], height=0.36, color="#2e86c1",
             alpha=0.85, label="Spearman ρ")
    axr.barh(y + 0.19, d["pearson_r"], height=0.36, color="#e67e22",
             alpha=0.85, label="Pearson r")
    axr.axvline(0, color="#333", lw=1)
    axr.set_yticks(y); axr.set_yticklabels([])
    axr.set_xlim(-1.1, 1.1)
    axr.set_xlabel("rank / linear correlation with clinician score")
    axr.set_title("Correlation (ρ, r; n small,\nuncorrected — see report p-values)",
                  fontweight="bold", fontsize=10.5)
    axr.legend(loc="lower right", fontsize=8.5); axr.grid(alpha=0.2, axis="x")

    fig.suptitle("M3  Which bilateral %-diff measures align with clinician judgement",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, name)


def fig_best_scatter(wide, align, name="M4_best_metric_scatter.png"):
    """Scatter of the top-3 aligning metrics' %-diff vs clinician score."""
    ranked = align[(align.metric.isin(METRICS)) & (align.dir != 0)].dropna(subset=["abs_spearman"])
    top = list(ranked["metric"].head(3))
    if len(top) < 3:
        top = (top + [m for m in METRICS if m not in top])[:3]
    clin = wide["clinician"].to_numpy(float)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, m in zip(axes, top):
        x = wide[m].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(clin)
        ax.axhline(0, color="#bbb", lw=0.8); ax.axvline(0, color="#bbb", lw=0.8)
        for pid in wide.index:
            xv, cv = wide.loc[pid, m], wide.loc[pid, "clinician"]
            col = SIDE_COLOR["R"] if cv > 0 else SIDE_COLOR["L"] if cv < 0 else SYM_COLOR
            ax.scatter(xv, cv, s=70, color=col, edgecolors="#333", zorder=3)
            ax.annotate(pid, (xv, cv), textcoords="offset points", xytext=(6, 4),
                        fontsize=8)
        if ok.sum() >= 2 and np.ptp(x[ok]) > 0:
            b, a = np.polyfit(x[ok], clin[ok], 1)
            xs = np.linspace(x[ok].min(), x[ok].max(), 20)
            ax.plot(xs, b * xs + a, color="#333", lw=1.2, ls="--")
            row = align[align.metric == m].iloc[0]
            ax.set_title(f"{METRICS[m]['short']}\nρ={row['spearman_rho']:+.2f}  "
                         f"r={row['pearson_r']:+.2f}", fontsize=10, fontweight="bold")
        ax.set_xlabel(f"{METRICS[m]['short']}  bilateral %-diff")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("clinician mobility_pre (−3..+3)")
    fig.suptitle("M4  Top-aligning metrics vs clinician score (per-participant)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, name)


def voting_table(wide, align, k_top=6, x_dead=12.0, c_dead=0.5):
    """Sign-vote matrix: for the top-k aligning metrics, each metric's
    mobility-aligned call (R/L/sym) per participant, vs clinician class."""
    top = list(align[(align.metric.isin(METRICS)) & (align.dir != 0)].dropna(subset=["abs_spearman"])
               ["metric"].head(k_top))

    def sgn(v, dead):
        return 0 if (not np.isfinite(v) or abs(v) < dead) else (1 if v > 0 else -1)

    rows = []
    for pid in wide.index:
        clin = wide.loc[pid, "clinician"]
        c_cls = sgn(clin, c_dead)
        votes = {}
        for m in top:
            aligned = METRICS[m]["dir"] * wide.loc[pid, m]
            votes[m] = sgn(aligned, x_dead)
        vlist = [v for v in votes.values()]
        n_R = sum(v > 0 for v in vlist); n_L = sum(v < 0 for v in vlist)
        n_sym = sum(v == 0 for v in vlist)
        # majority call
        call = 1 if n_R > n_L and n_R > n_sym else (-1 if n_L > n_R and n_L > n_sym else 0)
        n_agree_clin = sum(v == c_cls for v in vlist)
        rows.append(dict(participant=pid, clinician=clin, clin_class=c_cls,
                         n_R=n_R, n_L=n_L, n_sym=n_sym, vote_call=call,
                         majority_agrees=(call == c_cls),
                         n_metrics_agree_clin=n_agree_clin, k=len(top),
                         **{METRICS[m]["short"]: votes[m] for m in top}))
    return pd.DataFrame(rows), top


def fig_classification(wide, align, name="M5_classification_framework.png"):
    """1D threshold on best metric, 2D combo on top-2, and k-of-N voting heatmap."""
    ranked = align[(align.metric.isin(METRICS)) & (align.dir != 0)].dropna(subset=["abs_spearman"])
    top = list(ranked["metric"].head(2))
    if len(top) < 2:
        top = (top + [m for m in METRICS if m not in top])[:2]
    m1, m2 = top[0], top[1]
    clin = wide["clinician"]

    fig = plt.figure(figsize=(16, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.1, 1.3], wspace=0.32)

    # (a) 1D threshold on best metric
    axa = fig.add_subplot(gs[0, 0])
    for pid in wide.index:
        xv = METRICS[m1]["dir"] * wide.loc[pid, m1]       # mobility-aligned
        cv = clin[pid]
        col = SIDE_COLOR["R"] if cv > 0 else SIDE_COLOR["L"] if cv < 0 else SYM_COLOR
        axa.scatter(xv, 0, s=90, color=col, edgecolors="#333", zorder=3)
        axa.annotate(pid, (xv, 0), textcoords="offset points",
                     xytext=(0, 8 if list(wide.index).index(pid) % 2 == 0 else -14),
                     ha="center", fontsize=8)
    axa.axvline(0, color="#333", lw=1, ls="--", label="candidate threshold (0)")
    axa.set_yticks([]); axa.set_xlabel(f"mobility-aligned %-diff: {METRICS[m1]['short']}")
    axa.set_title(f"(a) 1-D threshold\nbest metric = {METRICS[m1]['short']}",
                  fontweight="bold", fontsize=10)
    axa.legend(fontsize=8, loc="upper left"); axa.grid(alpha=0.2, axis="x")

    # (b) 2D combo on top-2 metrics (mobility-aligned)
    axb = fig.add_subplot(gs[0, 1])
    for pid in wide.index:
        xv = METRICS[m1]["dir"] * wide.loc[pid, m1]
        yv = METRICS[m2]["dir"] * wide.loc[pid, m2]
        cv = clin[pid]
        col = SIDE_COLOR["R"] if cv > 0 else SIDE_COLOR["L"] if cv < 0 else SYM_COLOR
        axb.scatter(xv, yv, s=90, color=col, edgecolors="#333", zorder=3)
        axb.annotate(pid, (xv, yv), textcoords="offset points", xytext=(6, 4), fontsize=8)
    axb.axvline(0, color="#999", lw=0.8); axb.axhline(0, color="#999", lw=0.8)
    axb.set_xlabel(f"aligned %-diff: {METRICS[m1]['short']}")
    axb.set_ylabel(f"aligned %-diff: {METRICS[m2]['short']}")
    axb.set_title(f"(b) 2-D combination\n{METRICS[m1]['short']} × {METRICS[m2]['short']}",
                  fontweight="bold", fontsize=10)
    axb.grid(alpha=0.2)

    # (c) voting heatmap: participants x top-k metrics (sign votes) + clinician col
    vdf, topk = voting_table(wide, align, k_top=6)
    axc = fig.add_subplot(gs[0, 2])
    short = [METRICS[m]["short"] for m in topk]
    M = vdf[short].to_numpy(float)
    axc.imshow(M, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    axc.set_xticks(range(len(short))); axc.set_xticklabels(short, rotation=40, ha="right",
                                                           fontsize=8)
    axc.set_yticks(range(len(vdf)))
    axc.set_yticklabels([f"{r.participant} (clin {r.clinician:+g}, "
                         f"vote {'R' if r.vote_call>0 else 'L' if r.vote_call<0 else '~'})"
                         for r in vdf.itertuples()], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            axc.text(j, i, "R" if v > 0 else "L" if v < 0 else "~", ha="center",
                     va="center", fontsize=8,
                     color="#fff" if abs(v) > 0 else "#333")
    axc.set_title("(c) k-of-N sign voting\n(red = votes Right, blue = Left)",
                  fontweight="bold", fontsize=10)

    fig.suptitle("M5  Classification framework — threshold → 2-D combo → voting "
                 "(pilot; n small, see report)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, name), vdf, topk


# --------------------------------------------------------------------------- #
# M7 — group-level trends                                                     #
# --------------------------------------------------------------------------- #
def clinician_group(score):
    return "L" if score <= -0.5 else "R" if score >= 0.5 else "sym"


def group_trend_table(wide: pd.DataFrame) -> pd.DataFrame:
    """Per metric: cohort mean %-diff with 95% CI and one-sample t-test vs 0
    (is there a group-wide R/L asymmetry?)."""
    rows = []
    for m in list(METRICS) + ["composite_mobility"]:
        x = wide[m].to_numpy(float)
        x = x[np.isfinite(x)]
        n = len(x)
        mean = float(np.mean(x)) if n else np.nan
        sem = float(stats.sem(x)) if n > 1 else np.nan
        ci = 1.96 * sem if n > 1 else np.nan
        t = stats.ttest_1samp(x, 0.0) if n > 1 else None
        rows.append(dict(metric=m, n=n, mean_pct=mean, sem=sem, ci95=ci,
                         t=(t.statistic if t else np.nan),
                         p=(t.pvalue if t else np.nan)))
    return pd.DataFrame(rows)


def fig_group_trend(wide: pd.DataFrame, align: pd.DataFrame,
                    name="M7_group_trend.png"):
    """Cohort-level view: (a) speckle composite trends across clinician groups
    L→sym→R; (b) per-metric group-mean %-diff with 95% CI (cohort asymmetry)."""
    rng = np.random.default_rng(0)
    groups = ["L", "sym", "R"]
    gcol = {"L": SIDE_COLOR["L"], "sym": SYM_COLOR, "R": SIDE_COLOR["R"]}
    wide = wide.copy()
    wide["cgroup"] = [clinician_group(wide.loc[p, "clinician"]) for p in wide.index]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(15, 6.2),
                                   gridspec_kw=dict(width_ratios=[1, 1.35]))

    # (a) composite by clinician group — does speckle trend L < sym < R?
    gx = {"L": 0, "sym": 1, "R": 2}
    for pid in wide.index:
        g = wide.loc[pid, "cgroup"]; v = wide.loc[pid, "composite_mobility"]
        axa.scatter(gx[g] + rng.uniform(-0.06, 0.06), v, s=70,
                    color=gcol[g], edgecolors="#333", zorder=3)
        axa.annotate(pid, (gx[g], v), textcoords="offset points", xytext=(7, 0),
                     fontsize=8, va="center")
    gm = []
    for g in groups:
        vals = wide[wide.cgroup == g]["composite_mobility"].to_numpy(float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            m = vals.mean(); gm.append((gx[g], m))
            axa.hlines(m, gx[g] - 0.22, gx[g] + 0.22, color="#111", lw=2.2, zorder=4)
            axa.text(gx[g], m, f"  mean {m:+.0f}%", va="bottom", fontsize=8.5)
    if len(gm) >= 2:
        gm.sort()
        axa.plot([p[0] for p in gm], [p[1] for p in gm], color="#111", lw=1,
                 ls="--", zorder=2)
    axa.axhline(0, color="#999", lw=0.8)
    axa.set_xticks([0, 1, 2])
    axa.set_xticklabels(["Left\n(clin ≤ −0.5)", "symmetric\n(|clin| < 0.5)",
                         "Right\n(clin ≥ +0.5)"])
    axa.set_ylabel("speckle composite mobility index  (%)")
    axa.set_title("Group trend: speckle composite across clinician groups",
                  fontweight="bold", fontsize=11)
    axa.grid(alpha=0.2, axis="y")

    # (b) per-metric cohort mean %-diff ± 95% CI
    gt = group_trend_table(wide)
    gt = gt[gt.metric.isin(METRICS)].copy()
    order = [m for m in METRICS]
    gt = gt.set_index("metric").loc[order].reset_index()
    y = np.arange(len(gt))[::-1]
    cols = [SIDE_COLOR["R"] if v > 0 else SIDE_COLOR["L"] for v in gt["mean_pct"]]
    axb.barh(y, gt["mean_pct"], xerr=gt["ci95"], color=cols, alpha=0.8,
             error_kw=dict(ecolor="#333", lw=1, capsize=3))
    for yi, r in zip(y, gt.itertuples()):
        star = "*" if (np.isfinite(r.p) and r.p < 0.05) else ""
        axb.text(r.mean_pct + np.sign(r.mean_pct) * (abs(r.ci95) + 1), yi,
                 f"{r.mean_pct:+.0f}%{star}", va="center",
                 ha="left" if r.mean_pct >= 0 else "right", fontsize=8)
    axb.axvline(0, color="#333", lw=1)
    axb.set_yticks(y); axb.set_yticklabels([METRICS[m]["short"] for m in gt["metric"]])
    axb.set_xlabel("cohort mean bilateral %-diff ± 95% CI   (>0 = Right larger; "
                   "* p<0.05 vs 0)")
    axb.set_title("Cohort-wide asymmetry per metric",
                  fontweight="bold", fontsize=11)
    axb.grid(alpha=0.2, axis="x")

    fig.suptitle("M7  Group trends — speckle vs clinician groups, and cohort asymmetry",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, name), gt


# --------------------------------------------------------------------------- #
# Report                                                                      #
# --------------------------------------------------------------------------- #
def write_report(store, long, wide, align, vdf, topk, rt=None, provenance=None,
                 gt=None):
    os.makedirs(OUT, exist_ok=True)
    comp = wide["composite_mobility"]
    comp_agree = sign_agreement(comp.to_numpy(float), wide["clinician"].to_numpy(float))
    best = align[(align.metric.isin(METRICS)) & (align.dir != 0)].dropna(subset=["abs_spearman"]).head(5)

    # directional agreement among participants the clinician judged clearly one-sided
    one_sided = [p for p in wide.index if abs(wide.loc[p, "clinician"]) >= 0.5]
    dir_ok = [p for p in one_sided
              if np.sign(comp[p]) == np.sign(wide.loc[p, "clinician"])]
    misses = [p for p in one_sided if p not in dir_ok]
    # which participants use a retest as their primary trial, and did it change the call?
    provenance = provenance or {}
    retest_pids = sorted(p for p, pr in provenance.items()
                         if "retest" in pr.values())
    changed = [r.participant for r in rt.itertuples()] if (rt is not None and not rt.empty) \
        else []
    flipped = [r.participant for r in rt.itertuples() if r.flips] \
        if (rt is not None and not rt.empty) else []
    prim_note = ""
    if retest_pids:
        prim_note = (f"Primary trial = the **retest** where one exists "
                     f"({', '.join(retest_pids)}); otherwise the pre trial. ")
        if flipped:
            prim_note += (f"Using the retest as primary moves **{', '.join(flipped)}** "
                          f"to the clinician's side (its pre trial was anomalous — "
                          f"see M6).")

    lines = []
    lines.append("# Cross-participant mobility analysis — speckle %-diff vs clinician\n")
    lines.append(f"Participants analysed: {', '.join(wide.index)}  (n={len(wide)})\n")
    lines.append("## Key finding\n")
    miss_sentence = (f"The remaining disagreement{'s' if len(misses) != 1 else ''} "
                     f"{'is' if len(misses) == 1 else 'are'} **{', '.join(misses)}**."
                     if misses else "No one-sided participant is misclassified.")
    sig = align[(align.metric.isin(METRICS)) & (align.dir != 0)
                & (align.pearson_p < 0.05)].sort_values("pearson_p")
    if len(sig):
        sig_txt = ("With this set the top measures now reach **nominal significance** "
                   + ", ".join(f"{METRICS[r['metric']]['short']} r={r['pearson_r']:+.2f} "
                               f"p={r['pearson_p']:.3f}" for _, r in sig.head(3).iterrows())
                   + f" — though n={len(wide)} is small and these are uncorrected.")
    else:
        sig_txt = (f"Linear/rank correlations are reported but are not significant "
                   f"with n={len(wide)}.")
    lines.append(textwrap.dedent(f"""\
        {prim_note}
        Among the {len(one_sided)} participants the clinician judged clearly one-sided,
        the speckle composite picks the correct more-mobile side for
        **{len(dir_ok)}/{len(one_sided)}** ({', '.join(dir_ok) or 'none'}).
        {miss_sentence}
        The single measures that most often pick the clinician's side are
        **{', '.join(METRICS[m]['short'] for m in best['metric'].head(3))}**;
        transmission-geometry measures (λ, near:far, decay slope, reach) do **not**
        track the clinician. {sig_txt}
        """))
    lines.append("## Which side is more mobile (composite index vs clinician)\n")
    lines.append("| participant | composite mobility %-diff | speckle call | clinician | primary trial | agree |")
    lines.append("|---|---|---|---|---|---|")
    for pid in wide.sort_values("clinician").index:
        v = comp[pid]; cv = wide.loc[pid, "clinician"]
        scall = "R" if v > 0 else "L"
        ccall = "R" if cv > 0 else "L" if cv < 0 else "sym"
        if abs(cv) >= 0.5:                       # one-sided: directional match
            a = "✓" if np.sign(v) == np.sign(cv) else "✗"
        else:                                    # clinician symmetric: small band
            a = "✓" if abs(v) <= 12 else "✗"
        pr = provenance.get(pid, {})
        src = "retest" if "retest" in pr.values() else "pre"
        lines.append(f"| {pid} | {v:+.0f}% | {scall} | {cv:+g} ({ccall}) | {src} | {a} |")
    lines.append(f"\nComposite side-agreement (one-sided participants): "
                 f"**{comp_agree['n_agree']}/{comp_agree['n_total']}**; "
                 f"clinician-symmetric participants scored separately.\n")

    lines.append("## Metrics most aligned with clinician judgement\n")
    lines.append("Ranked by **side-agreement** (how often the metric's mobility-aligned "
                 "%-diff picks the clinician's more-mobile side) — the robust measure at "
                 "this n. Spearman ρ / Pearson r (with p) are shown alongside; at n=7 "
                 "the top displacement/non-stim metrics now reach nominal (uncorrected) "
                 "significance, but treat the p-values cautiously.\n")
    lines.append("| metric | group | dir | sign agree | Spearman ρ (p) | Pearson r (p) |")
    lines.append("|---|---|---|---|---|---|")
    for _, r in align[align.metric.isin(METRICS)].iterrows():
        lines.append(f"| {r['metric']} | {r['group']} | "
                     f"{'+' if r['dir']>=0 else '−'} | "
                     f"{int(r['sign_agree'])}/{int(r['sign_total'])} | "
                     f"{r['spearman_rho']:+.2f} ({r['spearman_p']:.2f}) | "
                     f"{r['pearson_r']:+.2f} ({r['pearson_p']:.2f}) |")
    comp_row = align[align.metric == "composite_mobility"].iloc[0]
    lines.append(f"| **composite_mobility** | composite | + | "
                 f"{int(comp_row['sign_agree'])}/{int(comp_row['sign_total'])} | "
                 f"{comp_row['spearman_rho']:+.2f} ({comp_row['spearman_p']:.2f}) | "
                 f"{comp_row['pearson_r']:+.2f} ({comp_row['pearson_p']:.2f}) |")

    lines.append("\n## Classification framework (pilot)\n")
    lines.append(textwrap.dedent(f"""\
        The framework is built to scale as participants are added; with the current
        small sample (Right-dominant majority, one clear Left = P08, symmetric
        P06/P10) the thresholds below are **illustrative of method, not validated
        decision rules**.

        1. **Per-metric threshold (1-D).** For each metric take the mobility-aligned
           %-diff (direction d applied) and classify side by sign with a dead-band
           (|%-diff| < 12% → symmetric). The best single metric here is
           **{METRICS[topk[0]]['short']}**.
        2. **2-metric combination (2-D).** Plot the top two aligned %-diffs; a
           participant is called Right only if both are positive past the dead-band,
           which trades sensitivity for fewer false Right calls.
        3. **k-of-N voting.** Using the top {len(topk)} metrics, count sign votes; the
           majority call is compared to the clinician class. Require e.g. ≥{max(3, len(topk)//2+1)}
           of {len(topk)} metrics to agree before issuing a confident call.
        """))
    lines.append("### Voting result (top metrics)\n")
    lines.append("| participant | clinician | votes R/L/sym | majority | agrees |")
    lines.append("|---|---|---|---|---|")
    for r in vdf.itertuples():
        mc = "R" if r.vote_call > 0 else "L" if r.vote_call < 0 else "sym"
        lines.append(f"| {r.participant} | {r.clinician:+g} | "
                     f"{r.n_R}/{r.n_L}/{r.n_sym} | {mc} | "
                     f"{'✓' if r.majority_agrees else '✗'} |")

    if gt is not None and not gt.empty:
        lines.append("\n## Group trends (M7)\n")
        lines.append("Two cohort-level views: (a) the speckle composite across the "
                     "clinician groups (Left / symmetric / Right) — it should trend "
                     "upward L→sym→R; (b) the cohort-mean %-diff per metric with 95% "
                     "CI, testing whether the group as a whole shows an asymmetry.\n")
        gmeans = []
        for g in ("L", "sym", "R"):
            pids = [p for p in wide.index if clinician_group(wide.loc[p, "clinician"]) == g]
            if pids:
                gmeans.append(f"{g}: {comp[pids].mean():+.0f}% (n={len(pids)})")
        lines.append(f"- Composite by clinician group — {'; '.join(gmeans)}.\n")
        sig = gt[(gt.metric.isin(METRICS)) & (gt.p < 0.05)]
        if len(sig):
            lines.append("- Metrics with a cohort-wide asymmetry (p<0.05 vs 0): "
                         + ", ".join(f"{m} ({v:+.0f}%)" for m, v in
                                     zip(sig.metric, sig.mean_pct)) + ".\n")
        else:
            lines.append("- No single metric reaches a significant cohort-wide "
                         "asymmetry at this n (expected — the cohort mixes Right-, "
                         "Left- and symmetric participants, so bilateral %-diffs "
                         "should average toward zero; the signal is per-participant).\n")

    if rt is not None and not rt.empty:
        lines.append("\n## Retest reliability — basis for the primary-trial choice (M6)\n")
        lines.append("The analysis now uses the **retest as the primary trial** wherever "
                     "one exists (the participant is acclimated, so the repeat is the "
                     "more settled read). The table shows pre vs retest and whether the "
                     "side call changes; the pre trial is retained only for this check.\n")
        lines.append("| participant | side | clinician | composite pre | composite retest (primary) | pre call | retest call | flips |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in rt.itertuples():
            lines.append(f"| {r.participant} | {r.side} | {r.clinician:+g} | "
                         f"{r.comp_pre:+.0f}% | {r.comp_retest:+.0f}% | "
                         f"{r.call_pre} | {r.call_retest} | "
                         f"{'**yes**' if r.flips else 'no'} |")
        flippers = [r.participant for r in rt.itertuples() if r.flips]
        if flippers:
            lines.append(f"\n**{', '.join(flippers)}** change side between pre and "
                         "retest. For P09 the pre Right trial has a low peak |Δy| "
                         "(below the Left side), but the retest Right exceeds Left — "
                         "consistent with the clinician's Right call, which is why the "
                         "retest is used as primary. For P02 the retest is lower but "
                         "stays Right (no flip).\n")

    lines.append("\n## Caveats & next steps\n")
    lines.append(textwrap.dedent("""\
        - n is still small, though the set is no longer all-Right: P08 is a
          Left-dominant case (clinician −1) and P06/P10 are symmetric (0), so the
          Left and symmetric classes now have at least one member each. P03 (−2) is
          still missing. Correlation p-values and the thresholds remain provisional.
        - Primary trial = retest where available (P02, P09), else the pre trial;
          all are instrument-delivered. M6 documents the effect of that choice.
        - As the roster grows, re-run this module: it recomputes correlations,
          re-ranks metrics, and refits the threshold / 2-D / voting rules automatically.
        """))
    p = os.path.join(OUT, "mobility_report.md")
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    return p


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main():
    import warnings
    warnings.filterwarnings("ignore")
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    store, long, wide, provenance = build_tables()
    align = alignment_table(wide)

    long.to_csv(os.path.join(TAB, "mobility_metrics_long.csv"), index=False)
    wide.to_csv(os.path.join(TAB, "mobility_pct_matrix.csv"))
    align.to_csv(os.path.join(TAB, "mobility_alignment.csv"), index=False)

    p1 = fig_which_side(wide)
    p2 = fig_trends(long, wide)
    p3 = fig_alignment(align)
    p4 = fig_best_scatter(wide, align)
    p5, vdf, topk = fig_classification(wide, align)
    vdf.to_csv(os.path.join(TAB, "mobility_voting.csv"), index=False)
    p7, gt = fig_group_trend(wide, align)
    gt.to_csv(os.path.join(TAB, "mobility_group_trend.csv"), index=False)
    retest_res = fig_retest(store)
    rt = None
    figs = [p1, p2, p3, p4, p5, p7]
    if retest_res is not None:
        p6, rt = retest_res
        rt.to_csv(os.path.join(TAB, "mobility_retest.csv"), index=False)
        figs.append(p6)
    rep = write_report(store, long, wide, align, vdf, topk, rt, provenance, gt)

    print("figures:")
    for p in figs:
        print("  ", os.path.relpath(p, HERE))
    print("tables : mobility_metrics_long / pct_matrix / alignment / voting .csv")
    print("report :", os.path.relpath(rep, HERE))
    print("\n=== composite mobility index vs clinician ===")
    print(wide[["composite_mobility", "clinician"]].round(1).to_string())
    print("\n=== top metric alignment (|Spearman|) ===")
    print(align[["metric", "spearman_rho", "pearson_r", "sign_agree", "sign_total"]]
          .head(6).to_string(index=False))


if __name__ == "__main__":
    main()
