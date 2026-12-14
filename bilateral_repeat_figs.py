#!/usr/bin/env python3
"""
Bilateral (R-retest vs L) and repeatability (R-pre vs R-retest) %-diff plots,
plus a by-row x by-tier speckle-displacement-at-force comparison.
=============================================================================

The 16 metrics are the doc's own measures, in three groups:

  * per-pull PROBE ground truth (delivery_metrics.csv, mean over the 3 pulls):
      F_max_N, d_peak_3D_cm, d_at_Fmax_cm, F_at_dpeak_N, F_overshoot_N,
      t_to_Fmax_s, t_to_dpeak_s, duration_s, rate_dF_dt_N_per_s,
      rate_dd_dt_cm_per_s, work_Ncm, impulse_Ns                       (12)
  * STIFFNESS (k_report.csv, Fxy_global):  k_mean_Ncm                  (1)
  * per-speckle tier-1 RATIO (our pipeline, mean over tier-1 primary):
      ratio_at_12N, ratio_at_15N, ratio_at_maxF                       (3)

%-diff convention:  (A - B) / (mean(|A|,|B|)) * 100.
  bilateral     A = R-retest, B = L
  repeatability A = R-pre,    B = R-retest
Diverging horizontal bars, grouped by category, running top->bottom.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import catalog as cat
import massage_analysis as ma

CAT_DIR = cat.CAT_DIR
PROBE = os.path.join(ma.ROOT, "ProbeData")

# probe-stem per role for the delivery_metrics / k_report files
ROLE_PROBE = {"R_pre": "p02-r-pre-i", "L": "p02-left-i-pre", "R": "p02-r-inf-retest"}

# the 16 metrics: (key, label, category, source)
DELIVERY = [
    ("F_max_N", "F_max", "Force"),
    ("F_at_dpeak_N", "F @ d-peak", "Force"),
    ("F_overshoot_N", "F overshoot", "Force"),
    ("d_peak_3D_cm", "d_peak 3D", "Displacement"),
    ("d_at_Fmax_cm", "d @ F-max", "Displacement"),
    ("t_to_Fmax_s", "t→F-max", "Timing"),
    ("t_to_dpeak_s", "t→d-peak", "Timing"),
    ("duration_s", "duration", "Timing"),
    ("rate_dF_dt_N_per_s", "dF/dt", "Rate"),
    ("rate_dd_dt_cm_per_s", "dd/dt", "Rate"),
    ("work_Ncm", "work", "Energy"),
    ("impulse_Ns", "impulse", "Energy"),
]
CAT_ORDER = ["Force", "Displacement", "Timing", "Rate", "Energy", "Stiffness", "Ratio"]


def delivery_means(role) -> dict:
    df = pd.read_csv(os.path.join(PROBE, f"{ROLE_PROBE[role]}_delivery_metrics.csv"))
    return {k: float(df[k].mean()) for k, _, _ in DELIVERY}


def k_mean(role) -> float:
    kr = pd.read_csv(os.path.join(PROBE, f"{ROLE_PROBE[role]}_k_report.csv"))
    return float(kr.loc[kr.signal == "Fxy_global", "k_mean_Ncm"].iloc[0])


def ratio_means(role) -> dict:
    """tier-1 primary mean of |Δy|/probe-tip at 12/15 N and max F."""
    t = cat._load(role)
    out = {}
    for lv, tag in [(12, "ratio_at_12N"), (15, "ratio_at_15N"), ("max", "ratio_at_maxF")]:
        d = cat.sample_at_force(t, lv); d = d[(d.tier == 1) & d.primary]
        out[tag] = float((d["dy_cm"] / d["tip_cm"]).mean())
    return out


def metric_table() -> pd.DataFrame:
    rows = []
    vals = {r: {**delivery_means(r), "k_mean_Ncm": k_mean(r), **ratio_means(r)}
            for r in ("R_pre", "L", "R")}
    spec = ([(k, lab, c) for k, lab, c in DELIVERY]
            + [("k_mean_Ncm", "k_mean (Fxy)", "Stiffness")]
            + [("ratio_at_12N", "ratio @12N", "Ratio"),
               ("ratio_at_15N", "ratio @15N", "Ratio"),
               ("ratio_at_maxF", "ratio @maxF", "Ratio")])
    for k, lab, c in spec:
        rows.append(dict(key=k, label=lab, category=c,
                         R=vals["R"][k], L=vals["L"][k], R_pre=vals["R_pre"][k]))
    df = pd.DataFrame(rows)
    df["category"] = pd.Categorical(df["category"], CAT_ORDER, ordered=True)
    return df.sort_values(["category"]).reset_index(drop=True)


def _pct(a, b):
    return (a - b) / ((abs(a) + abs(b)) / 2) * 100 if (abs(a) + abs(b)) else np.nan


def _diverging(df, col_a, col_b, title, name, cA, cB, labA, labB):
    pct = df.apply(lambda r: _pct(r[col_a], r[col_b]), axis=1).to_numpy()
    y = np.arange(len(df))[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 0.42 * len(df) + 2.2))
    colors = [cA if v >= 0 else cB for v in pct]
    lim = ax_lim(pct)
    ax.barh(y, np.clip(pct, -lim, lim), color=colors, edgecolor="#333", linewidth=0.4)
    for yi, v in zip(y, pct):
        clipped = abs(v) > lim
        xt = np.clip(v, -lim * 0.98, lim * 0.98)
        txt = f"{v:+.0f}%" + ("▸" if clipped and v > 0 else ("◂" if clipped else ""))
        ax.text(xt + (1.5 if v >= 0 else -1.5), yi, txt, va="center",
                ha="left" if v >= 0 else "right", fontsize=8, fontweight="bold")
    # category separators + labels
    cats = df["category"].astype(str).to_numpy()
    seen = {}
    for i, c in enumerate(cats):
        seen.setdefault(c, []).append(y[i])
    for c, ys in seen.items():
        ax.text(-lim * 1.18, np.mean(ys), c, va="center", ha="right",
                fontsize=9, fontweight="bold", color="#444")
    bounds = np.where(cats[:-1] != cats[1:])[0]
    for bnd in bounds:
        ax.axhline((y[bnd] + y[bnd + 1]) / 2, color="#ddd", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(df["label"], fontsize=8.5)
    ax.axvline(0, color="#333", lw=1)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(f"% difference   (A−B)/mean(|A|,|B|)×100      "
                  f"[◀ {labB} higher | {labA} higher ▶]")
    ax.set_title(title, fontweight="bold")
    ax.grid(alpha=0.2, axis="x")
    fig.tight_layout()
    os.makedirs(CAT_DIR, exist_ok=True)
    p = os.path.join(CAT_DIR, name)
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p, pct


def ax_lim(pct):
    """Robust axis half-range: ignore a lone outlier (use 2nd-largest)."""
    a = np.sort(np.abs(pct[np.isfinite(pct)]))
    v = a[-2] if len(a) >= 2 else a[-1]
    return max(v * 1.3, 10)


def fig_bilateral():
    df = metric_table()
    return _diverging(df, "R", "L",
                      "Bilateral %-diff: R-retest vs Left — P02  (16 metrics)",
                      "P02_bilateral_16metrics.png",
                      cat.SIDE_COLOR["R"], cat.SIDE_COLOR["L"], "R-retest", "Left")


def fig_repeatability():
    df = metric_table()
    return _diverging(df, "R_pre", "R",
                      "Repeatability %-diff: R-pre vs R-retest — P02  (16 metrics)",
                      "P02_repeatability_16metrics.png",
                      "#8d6e63", "#c0392b", "R-pre", "R-retest")


def fig_row_tier_disp(level=12):
    """Per-speckle |Δy| (cm) at `level` N by (tier,row) cell, R vs L.

    Combining tier AND row isolates ~one speckle per cell (e.g. T1·row5), so
    this shows individual speckle responses side by side.
    """
    R = cat._load("R"); L = cat._load("L")
    recs = []
    for t, side in [(R, "R"), (L, "L")]:
        d = cat.sample_at_force(t, level); d = d[(d.side == t.primary) & d.primary]
        g = (d.groupby(["tier", "row"])
             .agg(dy=("dy_cm", "mean"), n=("dy_cm", "size")).reset_index())
        g["side"] = side
        recs.append(g)
    tab = pd.concat(recs, ignore_index=True)
    cells = sorted(set(zip(tab.tier, tab.row)))
    labels = [f"T{tt}·r{rr}" for tt, rr in cells]
    x = np.arange(len(cells)); w = 0.4
    fig, ax = plt.subplots(figsize=(max(10, 0.5 * len(cells)), 5.5))
    for side, off, col in [("R", -w / 2, cat.SIDE_COLOR["R"]),
                           ("L", +w / 2, cat.SIDE_COLOR["L"])]:
        sub = tab[tab.side == side].set_index(["tier", "row"])
        vals = [sub.loc[c, "dy"] if c in sub.index else np.nan for c in cells]
        ns = [int(sub.loc[c, "n"]) if c in sub.index else 0 for c in cells]
        bars = ax.bar(x + off, vals, w, color=col,
                      label=f"{side} ({'retest' if side=='R' else 'left'})")
        for xi, v, nn in zip(x + off, vals, ns):
            if np.isfinite(v):
                ax.text(xi, v, str(nn), ha="center", va="bottom", fontsize=6.5,
                        color="#555")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(f"mean |Δy| at {level} N (cm)")
    ax.set_xlabel("tier · row cell   (numbers above bars = speckles in cell)")
    ax.set_title(f"P02  Speckle displacement at {level} N by tier × row, R vs L\n"
                 "(tier+row combined ≈ one speckle per cell)", fontweight="bold")
    ax.grid(alpha=0.2, axis="y"); ax.legend()
    fig.tight_layout()
    os.makedirs(CAT_DIR, exist_ok=True)
    p = os.path.join(CAT_DIR, f"P02_disp_by_tier_row_{level}N.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    pb, pctb = fig_bilateral()
    pr, pctr = fig_repeatability()
    p12 = fig_row_tier_disp(12)
    p15 = fig_row_tier_disp(15)
    df = metric_table()
    df["pct_bilat"] = df.apply(lambda r: _pct(r.R, r.L), axis=1).round(1)
    df["pct_repeat"] = df.apply(lambda r: _pct(r.R_pre, r.R), axis=1).round(1)
    pd.set_option("display.width", 160)
    print(df[["category", "label", "R", "L", "R_pre", "pct_bilat", "pct_repeat"]]
          .to_string(index=False))
    med_rep = np.nanmedian(np.abs(df["pct_repeat"]))
    print(f"\nmedian |repeatability %-diff| across 16 metrics: {med_rep:.1f}%")
    for p in (pb, pr, p12, p15):
        print("figure:", os.path.basename(p))
