#!/usr/bin/env python3
"""
Device vs manual cross-comparison — calibration, bilateral asymmetry,
speckle traces, and a speckle→force estimate calibrated on shared rows.
=======================================================================

Two P02 sets of the same lateral pull:
  * DEVICE   — instrument-delivered, HAS synced force (``SpeckleData`` +
               ``ProbeData``), loaded through ``massage_analysis`` / ``catalog``.
  * MANUAL   — hand-delivered, speckle only (``ManualSpeckleData``), loaded
               through ``speckle_only``.

Everything reuses the shared definitions (calibration, tiers, rows, peak,
transmission) so the two sets are measured identically.

Figures
  CX-CAL : pixel→cm calibration (per-edge stencil scale) for both sets & sides,
           with the Right-manual vs Right-device px/cm comparison.
  CX-BIL : bilateral (R−L) %-diff — device-force vs device-speckle vs
           manual-speckle, to see how speckle asymmetry relates to force
           asymmetry.
  CX-TRC : speckle displacement traces (shared rows 6–9) device vs manual,
           per side, over the normalised pull.
  CX-FIT : speckle→force calibration. On the DEVICE, rows 6–9 give a tight
           displacement↔force law F = f(Δ); fit by OLS (linear through origin
           and power), anchored at 12 N / 15 N / peak, with RMSE. Applying
           f(Δ) to the MANUAL rows-6–9 displacement yields an estimated force
           trace and peak — a force estimate from speckle alone.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

import massage_analysis as ma
import catalog as cat
import calibration as cal
import speckle_only as so

SHARED_ROWS = (6, 7, 8, 9)
FORCE_LEVELS = (12.0, 15.0, "max")
SIDE_COLOR = cat.SIDE_COLOR
SET_STYLE = {"device": dict(color="#117a65", marker="o", ls="-"),
             "manual": dict(color="#b9770e", marker="s", ls="--")}
CLS_COLOR = {"H": "#2471a3", "D": "#8e44ad", "V": "#c0392b"}
CLS_X = {"H": 0, "D": 1, "V": 2}
CLS_LABEL = {"H": "horiz\n30 mm", "D": "diag\n22.67 mm", "V": "vert\n34 mm"}

CX_DIR: str = ""
MANUAL_DIR: str = ""


def configure(manual_dir="P02-ANALYSIS-12-7/ManualSpeckleData"):
    """Device stays on P02 (massage_analysis default); point manual loader."""
    global CX_DIR, MANUAL_DIR
    so.configure(manual_dir)
    MANUAL_DIR = so.DIR
    CX_DIR = os.path.join(ma.ROOT, "catalog", "compare")
    os.makedirs(CX_DIR, exist_ok=True)
    return CX_DIR


def _save(fig, name):
    p = os.path.join(CX_DIR, name)
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def device_trials() -> dict:
    """{'R': trial, 'L': trial} from the instrumented set (with force)."""
    out = {}
    for role in ("R", "L"):
        t = cat._load(role)
        out[role] = t
    return out


def manual_trials() -> dict:
    return {r: t for r, l, t in so._loaded()}


# --------------------------------------------------------------------------- #
# Pixel -> cm calibration                                                      #
# --------------------------------------------------------------------------- #

def px_table() -> pd.DataFrame:
    rows = []
    for setname, trials in (("device", device_trials()), ("manual", manual_trials())):
        for role, t in trials.items():
            c = t.cal[t.primary]
            rows.append(dict(set=setname, side=role, primary=t.primary,
                             px_per_cm=c.px_per_cm, px_per_mm=c.px_per_cm / 10.0,
                             cv_pct=c.px_per_cm_cv, n_edges=c.n_edges))
    df = pd.DataFrame(rows)
    # Right manual vs Right device similarity
    try:
        dr = df[(df["set"] == "device") & (df.side == "R")]["px_per_cm"].iloc[0]
        mr = df[(df["set"] == "manual") & (df.side == "R")]["px_per_cm"].iloc[0]
        df.attrs["R_pct_diff"] = (mr - dr) / (0.5 * (mr + dr)) * 100
    except Exception:
        df.attrs["R_pct_diff"] = np.nan
    return df


def fig_calibration_pxcm(name="CX_CAL_pixel_to_cm.png"):
    dt, mt = device_trials(), manual_trials()
    cells = [("device", "R", dt.get("R")), ("device", "L", dt.get("L")),
             ("manual", "R", mt.get("R")), ("manual", "L", mt.get("L"))]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (setname, role, t) in zip(axes.ravel(), cells):
        if t is None:
            ax.set_visible(False); continue
        c = t.cal[t.primary]
        ed = c.edges[c.edges["ok"]] if "ok" in c.edges else c.edges
        for clsname, g in ed.groupby("cls"):
            jitter = (np.random.RandomState(0).rand(len(g)) - 0.5) * 0.3
            ax.scatter(np.full(len(g), CLS_X.get(clsname, 3)) + jitter, g["pxmm"],
                       s=22, color=CLS_COLOR.get(clsname, "#888"), alpha=0.6,
                       edgecolors="none", label=CLS_LABEL.get(clsname, clsname).split("\n")[0])
        pxmm = c.px_per_cm / 10.0
        ax.axhline(pxmm, color="#111", lw=1.6)
        ax.text(0.02, 0.96, f"{c.px_per_cm:.2f} px/cm   ({pxmm:.3f} px/mm)\n"
                f"CV {c.px_per_cm_cv:.1f}%   n={c.n_edges} edges",
                transform=ax.transAxes, va="top", fontsize=9, family="monospace",
                bbox=dict(boxstyle="round", fc="#f5f7fa", ec="#bbb"))
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels([CLS_LABEL["H"], CLS_LABEL["D"],
                                                      CLS_LABEL["V"]], fontsize=8)
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(f"{setname} — {role} (side {t.primary})", fontweight="bold")
        ax.set_ylabel("px / mm  (per stencil edge)"); ax.grid(alpha=0.2, axis="y")
        ax.legend(fontsize=7.5, loc="lower right")
    df = px_table()
    pct = df.attrs.get("R_pct_diff", np.nan)
    fig.suptitle("CX-CAL  Pixel → cm calibration (stencil-edge scale)   —   "
                 f"Right manual vs device: {pct:+.1f}% px/cm",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# Bilateral diff — force vs speckle                                            #
# --------------------------------------------------------------------------- #

def device_force_metrics(trial) -> dict:
    F = trial.force
    peaks = [F[F.contact_id == p][cat.FORCE_SIGNAL].max() for p in (1, 2, 3)]
    tip = cat.probe_tip_disp(trial)
    tips = [tip[tip.contact_id == p]["tip_disp_cm"].max() for p in (1, 2, 3)]
    peaks, tips = np.array(peaks), np.array(tips)
    stiff = peaks / np.where(tips > 0, tips, np.nan)
    return {"peak force (N)": float(np.nanmean(peaks)),
            "probe tip disp (cm)": float(np.nanmean(tips)),
            "stiffness (N/cm)": float(np.nanmean(stiff))}


def _pct(R, L):
    if np.isfinite(R) and np.isfinite(L) and (abs(R) + abs(L)) > 0:
        return (R - L) / (0.5 * (abs(R) + abs(L))) * 100
    return np.nan


def bilateral_frames():
    dt, mt = device_trials(), manual_trials()
    # speckle metrics (identical definition) for both sets
    dev_sp = {r: so.speckle_metrics(dt[r]) for r in ("R", "L") if r in dt}
    man_sp = {r: so.speckle_metrics(mt[r]) for r in ("R", "L") if r in mt}
    keys = ["peak |Δy| overall", "peak |Δy| tier1", "near-row peak |Δy|",
            "far-row peak |Δy|", "transmission λ (mm)", "non-stim peak |Δy|",
            "reach @peak (mm)"]
    sp_rows = []
    for k in keys:
        sp_rows.append(dict(metric=k,
                            device=_pct(dev_sp["R"][k], dev_sp["L"][k]),
                            manual=_pct(man_sp["R"][k], man_sp["L"][k])))
    sp = pd.DataFrame(sp_rows)
    # force metrics (device only)
    dev_f = {r: device_force_metrics(dt[r]) for r in ("R", "L") if r in dt}
    fkeys = ["peak force (N)", "probe tip disp (cm)", "stiffness (N/cm)"]
    f_rows = [dict(metric=k, device_force=_pct(dev_f["R"][k], dev_f["L"][k]))
              for k in fkeys]
    # reference: device-speckle peak |Δy| diff
    f_rows.append(dict(metric="peak |Δy| (speckle)",
                       device_force=_pct(dev_sp["R"]["peak |Δy| overall"],
                                         dev_sp["L"]["peak |Δy| overall"])))
    fdf = pd.DataFrame(f_rows)
    return sp, fdf


def fig_bilateral_compare(name="CX_BIL_bilateral_compare.png"):
    sp, fdf = bilateral_frames()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 6))
    # left: speckle bilateral diff device vs manual
    y = np.arange(len(sp)); h = 0.38
    axL.barh(y + h / 2, sp["device"], h, color=SET_STYLE["device"]["color"],
             alpha=0.8, label="device speckle")
    axL.barh(y - h / 2, sp["manual"], h, color=SET_STYLE["manual"]["color"],
             alpha=0.8, label="manual speckle")
    axL.set_yticks(y); axL.set_yticklabels(sp["metric"])
    axL.axvline(0, color="#333", lw=1); axL.invert_yaxis()
    axL.set_xlabel("bilateral %-diff   (R−L)/mean(|R|,|L|)×100")
    axL.set_title("Speckle asymmetry: device vs manual", fontweight="bold")
    axL.grid(alpha=0.2, axis="x"); axL.legend(fontsize=9)
    # right: device force diff + device-speckle reference
    y2 = np.arange(len(fdf))
    colors = ["#2c3e50"] * (len(fdf) - 1) + [SET_STYLE["device"]["color"]]
    axR.barh(y2, fdf["device_force"], 0.6, color=colors, alpha=0.85)
    vmax = np.nanmax(np.abs(fdf["device_force"])) * 1.35
    for yi, v in zip(y2, fdf["device_force"]):
        axR.text(v + (0.03 * vmax if v >= 0 else -0.03 * vmax), yi, f"{v:+.0f}%",
                 va="center", ha="left" if v >= 0 else "right", fontsize=9)
    axR.set_yticks(y2); axR.set_yticklabels(fdf["metric"])
    axR.axvline(0, color="#333", lw=1); axR.invert_yaxis()
    axR.set_xlim(-vmax, vmax)
    axR.set_xlabel("bilateral %-diff")
    axR.set_title("Device: force asymmetry vs speckle asymmetry", fontweight="bold")
    axR.grid(alpha=0.2, axis="x")
    fig.suptitle("CX-BIL  Bilateral (R−L) asymmetry — how speckle relates to force",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# Shared-row displacement traces + displacement↔force                          #
# --------------------------------------------------------------------------- #

def _rows_ids(trial, rows):
    cls = cat.classify(trial).set_index("square_id")
    return set(cls[(cls.row.isin(rows)) & (cls.primary)].index)


def rows_trace(trial, rows=SHARED_ROWS):
    """Per-pull normalised-time trace of mean shared-row primary disp (cm)."""
    ids = _rows_ids(trial, rows)
    ppc = trial.cal[trial.primary].px_per_cm
    ev = trial.events.pivot(index="pull", columns="type", values="frame")
    ft = trial.speckle.drop_duplicates("frame").set_index("frame")["t_sec"]
    out = []
    for p in ev.index:
        cs, ce = int(ev.loc[p, "contact_start"]), int(ev.loc[p, "contact_end"])
        seg = trial.speckle[(trial.speckle.frame >= cs) & (trial.speckle.frame <= ce)
                            & (trial.speckle.square_id.isin(ids))]
        g = seg.groupby("frame")["disp_px"].mean() / ppc
        if not len(g):
            continue
        t = ft.reindex(g.index).to_numpy(); d = g.to_numpy()
        tn = (t - t.min()) / (t.max() - t.min()) if t.max() > t.min() else t * 0
        out.append(pd.DataFrame(dict(pull=p, t_norm=tn, disp_cm=d)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def device_disp_force(trial, rows=SHARED_ROWS):
    """DEVICE only: (pull, disp_cm, F_N) over each pull's loading, shared rows."""
    a, b = cat.sync_map(trial)
    ids = _rows_ids(trial, rows)
    ppc = trial.cal[trial.primary].px_per_cm
    ev = trial.events.pivot(index="pull", columns="type", values="frame")
    ft = trial.speckle.drop_duplicates("frame").set_index("frame")["t_sec"]
    F = trial.force
    rows_out = []
    for p in (1, 2, 3):
        if p not in ev.index:
            continue
        cs, ce = int(ev.loc[p, "contact_start"]), int(ev.loc[p, "contact_end"])
        seg = trial.speckle[(trial.speckle.frame >= cs) & (trial.speckle.frame <= ce)
                            & (trial.speckle.square_id.isin(ids))]
        g = seg.groupby("frame")["disp_px"].mean() / ppc
        for fr, disp in g.items():
            tp = a * float(ft[fr]) + b
            Fv = float(np.interp(tp, F["t_s"], F[cat.FORCE_SIGNAL]))
            rows_out.append(dict(pull=p, frame=int(fr), disp_cm=float(disp), F_N=Fv))
    return pd.DataFrame(rows_out)


def fit_disp_force(df):
    d = df["disp_cm"].to_numpy(); f = df["F_N"].to_numpy()
    m = (d > 0.05) & (f > 0.3)
    d, f = d[m], f[m]
    k = float(np.sum(d * f) / np.sum(d * d))              # linear, through origin
    rmse_lin = float(np.sqrt(np.mean((f - k * d) ** 2)))
    lb = np.polyfit(np.log(d), np.log(f), 1)
    a_p, b_p = float(np.exp(lb[1])), float(lb[0])
    rmse_pow = float(np.sqrt(np.mean((f - a_p * d ** b_p) ** 2)))
    ss = np.sum((f - f.mean()) ** 2)
    r2_lin = 1 - np.sum((f - k * d) ** 2) / ss
    return dict(k=k, rmse_lin=rmse_lin, r2_lin=float(r2_lin),
                a=a_p, b=b_p, rmse_pow=rmse_pow, n=int(m.sum()))


def force_anchors(trial, rows=SHARED_ROWS):
    """Device shared-row mean disp at each force level (12/15/peak N)."""
    out = []
    ids = _rows_ids(trial, rows)
    for lv in FORCE_LEVELS:
        s = cat.sample_at_force(trial, lv)
        s = s[s.square_id.isin(ids)]
        if not len(s):
            continue
        out.append(dict(level=("peak" if lv == "max" else f"{int(lv)} N"),
                        disp_cm=s["disp_cm"].mean(), F_N=s["F"].mean()))
    return pd.DataFrame(out)


def fig_traces_compare(name="CX_TRC_traces.png"):
    dt, mt = device_trials(), manual_trials()
    sides = [r for r in ("R", "L") if r in dt and r in mt]
    fig, axes = plt.subplots(1, len(sides), figsize=(7 * len(sides), 5.5),
                             squeeze=False, sharey=True)
    for ax, role in zip(axes[0], sides):
        for setname, trials in (("device", dt), ("manual", mt)):
            tr = rows_trace(trials[role])
            st = SET_STYLE[setname]
            for p, g in tr.groupby("pull"):
                g = g.sort_values("t_norm")
                ax.plot(g["t_norm"], g["disp_cm"], color=st["color"], ls=st["ls"],
                        lw=1.3, alpha=0.5)
            # mean envelope
            if len(tr):
                bins = np.linspace(0, 1, 21)
                tr["bin"] = pd.cut(tr["t_norm"], bins, labels=(bins[:-1] + 0.025))
                mu = tr.groupby("bin", observed=True)["disp_cm"].mean()
                ax.plot(mu.index.astype(float), mu.values, color=st["color"],
                        lw=3, marker=st["marker"], ms=4, label=f"{setname} (mean)")
        ax.set_title(f"Side {role} — shared rows {SHARED_ROWS[0]}–{SHARED_ROWS[-1]}",
                     fontweight="bold")
        ax.set_xlabel("normalised pull time (0=contact, 1=release)")
        ax.grid(alpha=0.2); ax.legend(fontsize=9)
    axes[0][0].set_ylabel("mean primary disp (cm)")
    fig.suptitle("CX-TRC  Speckle displacement traces: device vs manual",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, name)


def fig_force_estimate(name="CX_FIT_force_estimate.png"):
    dt, mt = device_trials(), manual_trials()
    sides = [r for r in ("R", "L") if r in dt and r in mt]
    fig = plt.figure(figsize=(7 * len(sides), 12))
    gs = fig.add_gridspec(3, len(sides), hspace=0.42, wspace=0.26,
                          height_ratios=[1.1, 1.0, 0.85])
    summary = {}
    for j, role in enumerate(sides):
        dtrial, mtrial = dt[role], mt[role]
        dfd = device_disp_force(dtrial)
        fit = fit_disp_force(dfd)
        anch = force_anchors(dtrial)
        summary[role] = dict(fit=fit, anchors=anch)

        mtr0 = rows_trace(mtrial)
        man_max = float(mtr0["disp_cm"].max()) if len(mtr0) else dfd["disp_cm"].max()
        dev_max = float(dfd["disp_cm"].max())

        # (row 0) device disp↔force law + fit + anchors
        ax = fig.add_subplot(gs[0, j])
        # extrapolation zone: manual reaches past the device-calibrated range
        if man_max > dev_max:
            ax.axvspan(dev_max, man_max * 1.02, color="#fdece0", zorder=0,
                       label=f"manual range (extrapolated, ×{man_max / dev_max:.1f})")
        ax.scatter(dfd["disp_cm"], dfd["F_N"], s=12, color=SET_STYLE["device"]["color"],
                   alpha=0.35, edgecolors="none", label="device frames")
        xs = np.linspace(0, max(dev_max, man_max) * 1.02, 100)
        ax.plot(xs, fit["k"] * xs, color="#111", lw=2,
                label=f"F = {fit['k']:.1f}·Δ   RMSE {fit['rmse_lin']:.2f} N  R²={fit['r2_lin']:.2f}")
        ax.plot(xs, fit["a"] * xs ** fit["b"], color="#8e44ad", lw=1.6, ls="--",
                label=f"F = {fit['a']:.1f}·Δ^{fit['b']:.2f}   RMSE {fit['rmse_pow']:.2f} N")
        ax.axvline(dev_max, color=SET_STYLE["device"]["color"], lw=1, ls=":")
        if len(anch):
            ax.scatter(anch["disp_cm"], anch["F_N"], s=120, marker="D",
                       color="#c0392b", zorder=5, edgecolors="#111",
                       label="anchors 12/15/peak N")
            for _, r in anch.iterrows():
                ax.annotate(r["level"], (r["disp_cm"], r["F_N"]), fontsize=8,
                            xytext=(4, 4), textcoords="offset points")
        ax.set_title(f"Side {role}: device speckle→force law (rows {SHARED_ROWS[0]}–{SHARED_ROWS[-1]})",
                     fontweight="bold", fontsize=10)
        ax.set_xlabel("mean shared-row disp Δ (cm)"); ax.set_ylabel("force F (N)")
        ax.grid(alpha=0.2); ax.legend(fontsize=7.5, loc="upper left")

        # (row 1) apply law to MANUAL -> estimated force trace
        ax2 = fig.add_subplot(gs[1, j])
        mtr = rows_trace(mtrial)
        est_peaks = []
        for p, g in mtr.groupby("pull"):
            g = g.sort_values("t_norm")
            estF = fit["k"] * g["disp_cm"].to_numpy()
            ax2.plot(g["t_norm"], estF, color=SET_STYLE["manual"]["color"], lw=1.4,
                     alpha=0.7)
            est_peaks.append(float(np.nanmax(estF)))
        ax2.axhspan(0, 0, color="none")
        # device measured peak band for the same side
        dpk = [dtrial.force[dtrial.force.contact_id == p][cat.FORCE_SIGNAL].max()
               for p in (1, 2, 3)]
        ax2.axhline(np.mean(dpk), color=SET_STYLE["device"]["color"], lw=2, ls="-",
                    label=f"device measured peak  {np.mean(dpk):.1f} N")
        ax2.axhline(np.mean(est_peaks), color=SET_STYLE["manual"]["color"], lw=2,
                    ls="--", label=f"manual estimated peak  {np.mean(est_peaks):.1f} N")
        ax2.set_title(f"Side {role}: manual force ESTIMATE from speckle law",
                      fontweight="bold", fontsize=10)
        ax2.set_xlabel("normalised pull time"); ax2.set_ylabel("estimated force (N)")
        ax2.grid(alpha=0.2); ax2.legend(fontsize=8, loc="upper left")
        ratio = man_max / dev_max if dev_max else np.nan
        ax2.text(0.98, 0.04, f"manual Δ ≈ ×{ratio:.1f} device range\n→ estimate is extrapolated",
                 transform=ax2.transAxes, ha="right", va="bottom", fontsize=8,
                 color="#8a4b08", bbox=dict(boxstyle="round", fc="#fdf1e7", ec="#e0b589"))
        summary[role]["manual_est_peak"] = float(np.mean(est_peaks))
        summary[role]["device_meas_peak"] = float(np.mean(dpk))

        # (row 2) device measured vs manual-estimated peak per pull
        ax3 = fig.add_subplot(gs[2, j])
        pulls = [1, 2, 3]
        ax3.bar(np.array(pulls) - 0.2, dpk, 0.38, color=SET_STYLE["device"]["color"],
                alpha=0.85, label="device measured")
        ep = (est_peaks + [np.nan] * 3)[:3]
        ax3.bar(np.array(pulls) + 0.2, ep, 0.38, color=SET_STYLE["manual"]["color"],
                alpha=0.85, label="manual estimated")
        ax3.set_xticks(pulls); ax3.set_xlabel("pull"); ax3.set_ylabel("peak force (N)")
        ax3.set_title(f"Side {role}: peak force per pull", fontweight="bold", fontsize=10)
        ax3.grid(alpha=0.2, axis="y"); ax3.legend(fontsize=8)

    fig.suptitle("CX-FIT  Speckle→force estimate — device law applied to manual "
                 f"(shared rows {SHARED_ROWS[0]}–{SHARED_ROWS[-1]})",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, name), summary


# --------------------------------------------------------------------------- #
# CX-FN2 — in-pull speckle snapshots (rest -> peak), two trials compared        #
# --------------------------------------------------------------------------- #

def _trial_lims(trial, pad=70):
    r = cat.classify(trial)
    th = trial.thumbs[trial.thumbs.stage == "begin"]
    xs = np.r_[r.cx_rest.to_numpy(), th.x.to_numpy()]
    ys = np.r_[r.cy_rest.to_numpy(), th.y.to_numpy()]
    return (xs.min() - pad, xs.max() + pad), (ys.min() - pad, ys.max() + pad)


def _snapshot_cell(ax, trial, pull, xlim, ylim):
    """One rest->peak snapshot for a trial's pull (shared with MS-2 style)."""
    cls = cat.classify(trial).set_index("square_id")
    tcx, tcy = cal.thumb_midpoint(trial.thumbs)
    fr = so.peak_frame(trial, pull)
    for half in cat.TIER_EDGES_PX:
        for s in (-1, 1):
            ax.axvline(tcx + s * half, color="#cdd7e0", lw=0.7, ls=":")
    ppk = trial.speckle[trial.speckle.frame == fr].set_index("square_id")
    for sid, c in cls.iterrows():
        base = cat.TIER_STYLE[int(c.tier)][1]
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
    ax.scatter(bg.x, bg.y, marker="*", s=150, color="#111", zorder=5)
    ax.plot(tcx, tcy, "k+", ms=7, zorder=5)
    ax.set_aspect("equal"); ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.invert_yaxis()
    ax.grid(alpha=0.15)


def fig_snapshot_compare(a_label, a_trial, b_label, b_trial, name, title):
    """2 rows (trial A, trial B) × 3 pulls of rest->peak snapshots."""
    pulls = [1, 2, 3]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    rows = [(a_label, a_trial), (b_label, b_trial)]
    for r, (lab, t) in enumerate(rows):
        xl, yl = _trial_lims(t)
        for c, pull in enumerate(pulls):
            ax = axes[r, c]
            _snapshot_cell(ax, t, pull, xl, yl)
            if r == 0:
                ax.set_title(f"pull {pull}", fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{lab}\n(side {t.primary})", fontweight="bold",
                              fontsize=10)
            ax.set_xlabel("cx (px)" if r == 1 else "")
    leg = [mlines.Line2D([], [], marker="o", ls="", mfc="none", mec="#bbb", label="rest"),
           mlines.Line2D([], [], marker="o", ls="", mfc="#444", mec="#333",
                         label="peak movement (primary)"),
           mlines.Line2D([], [], marker="o", ls="", mfc="#9aa0a6", mec="#333",
                         label="non-stim / other side"),
           mlines.Line2D([], [], marker="*", ls="", mfc="#111", mec="#111", ms=12,
                         label="thumb (begin)")]
    axes[0, 2].legend(handles=leg, loc="lower right", fontsize=7.5)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, name)


def fig_fn2_manual_RL(name="CX_FN2_manual_R_vs_L.png"):
    mt = manual_trials()
    return fig_snapshot_compare("manual R", mt["R"], "manual L", mt["L"], name,
                                "CX-FN2  In-pull speckle movement — manual R vs manual L")


def fig_fn2_R_manual_device(name="CX_FN2_R_manual_vs_device.png"):
    mt, dt = manual_trials(), device_trials()
    return fig_snapshot_compare("manual R", mt["R"], "device R", dt["R"], name,
                                "CX-FN2  In-pull speckle movement — Right: manual vs device")


def fig_fn2_L_manual_device(name="CX_FN2_L_manual_vs_device.png"):
    mt, dt = manual_trials(), device_trials()
    return fig_snapshot_compare("manual L", mt["L"], "device L", dt["L"], name,
                                "CX-FN2  In-pull speckle movement — Left: manual vs device")


def fit_table() -> pd.DataFrame:
    dt = device_trials()
    rows = []
    for role in ("R", "L"):
        if role not in dt:
            continue
        fit = fit_disp_force(device_disp_force(dt[role]))
        rows.append(dict(side=role, k_N_per_cm=round(fit["k"], 2),
                         rmse_lin_N=round(fit["rmse_lin"], 2),
                         r2_lin=round(fit["r2_lin"], 3),
                         power_a=round(fit["a"], 2), power_b=round(fit["b"], 2),
                         rmse_pow_N=round(fit["rmse_pow"], 2), n=fit["n"]))
    return pd.DataFrame(rows)


BUILDERS = [
    ("CX-CAL", fig_calibration_pxcm),
    ("CX-BIL", fig_bilateral_compare),
    ("CX-TRC", fig_traces_compare),
    ("CX-FIT", lambda: fig_force_estimate()[0]),
    ("CX-FN2-RL", fig_fn2_manual_RL),
    ("CX-FN2-R", fig_fn2_R_manual_device),
    ("CX-FN2-L", fig_fn2_L_manual_device),
]


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    configure()
    print(px_table().to_string(index=False))
    print(f"\nRight manual vs device px/cm: {px_table().attrs['R_pct_diff']:+.1f}%\n")
    for tag, fn in BUILDERS:
        try:
            print(f"{tag:7s} ->", os.path.basename(fn()))
        except Exception as e:
            import traceback
            print(f"{tag:7s} FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
    print("\nspeckle→force fits:")
    print(fit_table().to_string(index=False))
