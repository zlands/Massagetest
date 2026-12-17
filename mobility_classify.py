#!/usr/bin/env python3
"""
Classification views for the mobility analysis.
===============================================

Builds two deliverables on top of ``mobility_compare``:

  C1  single-variate classification grid — one panel per speckle feature,
      each a 1-D threshold classifier (predict Right / symmetric / Left from
      that feature's mobility-aligned bilateral %-diff), so you can see which
      single features separate the clinician groups.

  C2  2x2 grid of 2-D classifiers — selected feature pairs crossed with
      different classification *techniques* (LDA, logistic regression, k-NN,
      linear SVM), with decision regions and accuracy, to show how adding a
      second feature and changing technique changes the separation.

Target = the clinician's 3 groups:  Left (score <= -0.5), symmetric
(|score| < 0.5), Right (score >= +0.5).
Features = each metric's mobility-aligned %-diff (direction applied, so
positive always means "Right-ward"); the stimulus-only thumb-chord metric is
excluded. Primary trial follows mobility_compare (retest where available).

n is tiny (7), so accuracies are illustrative: resubstitution (fit and score on
all) is optimistic, leave-one-out (LOO) is pessimistic — the Left group has a
single member, so its LOO fold is always wrong. Both are shown.

Requires scikit-learn (pip install scikit-learn) in addition to the
mobility_compare dependencies.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut, cross_val_score

import mobility_compare as mc

OUT = mc.OUT
FIG = mc.FIG
TAB = mc.TAB

# 3-class colours (fill = light, point = solid)
CLS = ["L", "sym", "R"]
CLS_SOLID = {"L": mc.SIDE_COLOR["L"], "sym": mc.SYM_COLOR, "R": mc.SIDE_COLOR["R"]}
CLS_LIGHT = {"L": "#d6e4ef", "sym": "#ecedee", "R": "#f3dcd8"}
DEAD = 10.0                       # +/- %-diff dead-band for the 1-D "symmetric" call


# --------------------------------------------------------------------------- #
# Feature matrix                                                              #
# --------------------------------------------------------------------------- #
def feature_frame():
    """Return (X df: participant x aligned-%-diff feature, y: clinician group,
    clin: raw score). Features are mobility-aligned (direction applied)."""
    store, long, wide, prov = mc.build_tables()
    feats = [m for m, md in mc.METRICS.items() if md["dir"] != 0]
    X = long[long.metric.isin(feats)].pivot(index="participant",
                                             columns="metric", values="aligned_pct")
    X = X[feats]                                   # keep order
    X["composite"] = wide["composite_mobility"]
    clin = wide["clinician"]
    y = pd.Series([mc.clinician_group(clin[p]) for p in X.index], index=X.index)
    return X, y, clin, prov


def _short(col):
    return "composite" if col == "composite" else mc.METRICS[col]["short"]


# --------------------------------------------------------------------------- #
# C1 — single-variate classification grid                                     #
# --------------------------------------------------------------------------- #
# Each feature is classified with a scale-invariant 1-D LDA (same classifier
# family as C2), so features are compared on separability, not on their %-scale.

def _lda1d():
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())


def _loo_acc(clf, Xa, y):
    try:
        return float(cross_val_score(clf, Xa, y, cv=LeaveOneOut()).mean())
    except Exception:
        return np.nan


def single_variate_table(X, y):
    yv = y.to_numpy()
    osm = yv != "sym"
    rows = []
    for col in X.columns:
        Xa = X[[col]].to_numpy(float)
        clf = _lda1d().fit(Xa, yv)
        pred = clf.predict(Xa)
        rows.append(dict(
            feature=col, short=_short(col),
            n_correct=int((pred == yv).sum()),
            acc=float(np.mean(pred == yv)),
            acc_onesided=float(np.mean(pred[osm] == yv[osm])) if osm.any() else np.nan,
            loo=_loo_acc(_lda1d(), Xa, yv)))
    return pd.DataFrame(rows).sort_values(["acc", "loo", "acc_onesided"],
                                          ascending=False).reset_index(drop=True)


def _draw_1d_bands(ax, clf, xmax):
    xs = np.linspace(-xmax, xmax, 400)
    pr = clf.predict(xs.reshape(-1, 1))
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and pr[j + 1] == pr[i]:
            j += 1
        ax.axvspan(xs[i], xs[min(j + 1, len(xs) - 1)], color=CLS_LIGHT[pr[i]], zorder=0)
        i = j + 1


def fig_single_variate(X, y, clin, name="C1_singlevariate_grid.png"):
    svt = single_variate_table(X, y)
    cols = list(svt["feature"]); yv = y.to_numpy()
    ncol = 4
    nrow = int(np.ceil(len(cols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 2.9 * nrow),
                             squeeze=False)
    xmax = np.nanmax(np.abs(X[cols].to_numpy())) * 1.1
    for k, col in enumerate(cols):
        ax = axes[k // ncol][k % ncol]
        Xa = X[[col]].to_numpy(float)
        clf = _lda1d().fit(Xa, yv)
        _draw_1d_bands(ax, clf, xmax)
        pred = clf.predict(Xa)
        for i, p in enumerate(X.index):
            true = y[p]; cv = clin[p]; ok = (pred[i] == true)
            ax.scatter(X[col][p], cv, s=70, color=CLS_SOLID[true],
                       edgecolors="#111" if ok else "#f1c40f",
                       linewidths=0.8 if ok else 2.2, zorder=3)
            ax.annotate(p, (X[col][p], cv), textcoords="offset points",
                        xytext=(5, 3), fontsize=7)
        ax.axvline(0, color="#999", lw=0.7); ax.axhline(0, color="#ccc", lw=0.6)
        r = svt[svt.feature == col].iloc[0]
        loo_txt = f" · LOO {r['loo']:.0%}" if np.isfinite(r["loo"]) else ""
        ax.set_title(f"{r['short']}   {r['n_correct']}/{len(y)}{loo_txt}",
                     fontsize=9.3, fontweight="bold")
        ax.set_xlim(-xmax, xmax); ax.set_ylim(-3.3, 3.3)
        ax.tick_params(labelsize=7)
        if k % ncol == 0:
            ax.set_ylabel("clinician", fontsize=8)
    for k in range(len(cols), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    handles = [mpatches.Patch(color=CLS_SOLID[c], label={"L": "Left", "sym":
               "symmetric", "R": "Right"}[c]) for c in CLS]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="#fff", mec="#f1c40f",
                   mew=2.2, label="misclassified"))
    axes[0][ncol - 1].legend(handles=handles, fontsize=7.5, loc="lower right")
    fig.suptitle("C1  Single-variate classification — each feature's mobility-aligned "
                 "%-diff via 1-D LDA (scale-invariant)\n(background = predicted band: "
                 "Left | symmetric | Right; point at clinician truth; yellow ring = "
                 "misclassified; title = resub correct / 7 · LOO)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p, svt


# --------------------------------------------------------------------------- #
# C2 — 2-D classifier grid (different techniques)                             #
# --------------------------------------------------------------------------- #
def _clf(kind):
    if kind == "LDA":
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    if kind == "Logistic":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=1000, C=2.0))
    if kind == "k-NN (k=3)":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
    if kind == "Linear SVM":
        return make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))
    raise ValueError(kind)


def _acc(clf, X2, y):
    clf.fit(X2, y)
    resub = clf.score(X2, y)
    classes, counts = np.unique(y, return_counts=True)
    loo = (cross_val_score(clf, X2, y, cv=LeaveOneOut()).mean()
           if counts.min() >= 2 or len(y) > 3 else np.nan)
    return resub, loo


def _panel_2d(ax, X, y, clin, fcols, kind):
    X2 = X[list(fcols)].to_numpy(float)
    clf = _clf(kind)
    resub, loo = _acc(clf, X2, y)
    clf.fit(X2, y)
    # decision regions
    pad = 0.12
    x0, x1 = X2[:, 0].min(), X2[:, 0].max()
    y0, y1 = X2[:, 1].min(), X2[:, 1].max()
    mx, my = (x1 - x0) * pad + 5, (y1 - y0) * pad + 5
    xx, yy = np.meshgrid(np.linspace(x0 - mx, x1 + mx, 300),
                         np.linspace(y0 - my, y1 + my, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = clf.predict(grid)
    cls_order = ["L", "sym", "R"]
    zi = np.array([cls_order.index(c) for c in zz]).reshape(xx.shape)
    ax.contourf(xx, yy, zi, levels=[-0.5, 0.5, 1.5, 2.5],
                colors=[CLS_LIGHT["L"], CLS_LIGHT["sym"], CLS_LIGHT["R"]], alpha=0.8)
    pred = clf.predict(X2)
    for i, p in enumerate(X.index):
        true = y[p]; ok = (pred[i] == true)
        ax.scatter(X2[i, 0], X2[i, 1], s=85, color=CLS_SOLID[true],
                   edgecolors="#111" if ok else "#f1c40f",
                   linewidths=0.9 if ok else 2.4, zorder=3)
        ax.annotate(p, (X2[i, 0], X2[i, 1]), textcoords="offset points",
                    xytext=(6, 3), fontsize=7.5)
    ax.axvline(0, color="#aaa", lw=0.6); ax.axhline(0, color="#aaa", lw=0.6)
    ax.set_xlabel(f"{_short(fcols[0])}  (aligned %-diff)", fontsize=8.5)
    ax.set_ylabel(f"{_short(fcols[1])}  (aligned %-diff)", fontsize=8.5)
    loo_txt = f", LOO {loo:.0%}" if np.isfinite(loo) else ""
    ax.set_title(f"{kind}: {_short(fcols[0])} × {_short(fcols[1])}\n"
                 f"resub {resub:.0%}{loo_txt}", fontsize=9.5, fontweight="bold")
    ax.tick_params(labelsize=7)
    return dict(technique=kind, f1=_short(fcols[0]), f2=_short(fcols[1]),
                resub=resub, loo=loo)


def fig_2d_grid(X, y, clin, pairs_techniques, name="C2_2d_technique_grid.png"):
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    recs = []
    for ax, (fcols, kind) in zip(axes.ravel(), pairs_techniques):
        recs.append(_panel_2d(ax, X, y, clin, fcols, kind))
    handles = [mpatches.Patch(color=CLS_SOLID[c], label={"L": "Left", "sym":
               "symmetric", "R": "Right"}[c]) for c in CLS]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="#fff", mec="#f1c40f",
                   mew=2.4, label="misclassified"))
    axes[0][0].legend(handles=handles, fontsize=8, loc="best")
    fig.suptitle("C2  2-D classification — feature pairs × techniques "
                 "(shaded = predicted region; point = clinician truth)\n"
                 "resub = fit-and-score all 7 (optimistic); LOO = leave-one-out "
                 "(pessimistic; Left has n=1)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p, pd.DataFrame(recs)


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main():
    import warnings
    warnings.filterwarnings("ignore")
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    X, y, clin, prov = feature_frame()

    p1, svt = fig_single_variate(X, y, clin)
    svt.to_csv(os.path.join(TAB, "classify_singlevariate.csv"), index=False)

    # 2-D grid: compare both features and techniques
    #   A vs B  -> feature effect (LDA fixed)
    #   A vs C  -> technique effect (features fixed)
    #   A vs D  -> strong vs weak features
    top = "near-row peak |Δy|"; disp = "peak |Δy| overall"; cross = "non-stim peak |Δy|"
    weak = ("transmission λ (mm)", "reach @peak (mm)")
    pairs_techniques = [
        ((top, disp), "LDA"),            # A: two strong displacement features, linear
        ((disp, cross), "LDA"),          # B: complementary pair (displacement × crosstalk)
        ((top, disp), "k-NN (k=3)"),     # C: same as A, non-parametric technique
        (weak, "LDA"),                   # D: weak transmission pair (contrast)
    ]
    p2, c2 = fig_2d_grid(X, y, clin, pairs_techniques)
    c2.to_csv(os.path.join(TAB, "classify_2d.csv"), index=False)

    print("figures:")
    for p in (p1, p2):
        print("  ", os.path.relpath(p, mc.HERE))
    print("\n=== single-variate accuracy (3-class, n=7) ===")
    print(svt[["short", "n_correct", "acc", "acc_onesided", "loo"]].round(2).to_string(index=False))
    print("\n=== 2-D technique grid ===")
    print(c2.to_string(index=False))


if __name__ == "__main__":
    main()
