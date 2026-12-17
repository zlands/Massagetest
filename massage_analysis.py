#!/usr/bin/env python3
"""
Massage tissue-assessment analysis — P02 (inferior lateral tissue pull).
=========================================================================

A lateral tissue pull was delivered by hand/device, three pulls in a row per
trial. Two instruments recorded each trial on *separate clocks*:

    * Probe side   : force/torque sensor + magnetic (flock) tracker.
                     Already cleaned, world-rotated, resampled onto one probe
                     clock ``t_s`` (seconds). ``contact_id`` 1/2/3 marks the
                     three pull windows (0 = idle).
    * Camera side  : a 7x7-ish grid of tracked speckles on the skin. One row
                     per (frame, speckle); ``disp_px`` is each speckle's
                     distance from its rest position. Camera clock is
                     ``t_sec`` and is *offset* from the probe clock.

This script produces four things per trial:

    0. CALIBRATION   -- a per-trial, per-side pixel->cm scale recovered from the
                        stencil geometry (see calibration.py), with a diagnostic
                        figure showing how the scale varies across each side.
                        All speckle displacements are reported in CENTIMETRES
                        using this calibration.
    1. FORCE TRACE   -- force magnitude vs time with the 3 pulls highlighted.
    2. SPECKLE DISP  -- every speckle's displacement-from-rest (cm) vs time,
                        with the grid mean AND median overlaid and the 3 pulls
                        marked from the operator event frames.
    3. SYNC          -- force and speckle on a common time axis using the pull
                        *inflection points* that both signals share: a rise at
                        the start of each pull and a steep drop at release.
                        Those landmarks are detected from the signals,
                        matched pull-for-pull, and used to fit a linear
                        camera->probe time map. The speckle side shown is the
                        pulled (primary) side, mean + median, in cm.

Run:  python massage_analysis.py
Figures are written to ./figures/ .
"""

from __future__ import annotations

import os
import re
import glob
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")                       # headless: write files, no display
import matplotlib.pyplot as plt

import calibration as cal                    # stencil-geometry px->cm calibration

# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #

# Resolve paths relative to this file so the script runs from anywhere.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "P02-ANALYSIS-12-7")
SPECKLE_DIR = os.path.join(ROOT, "SpeckleData")
PROBE_DIR = os.path.join(ROOT, "ProbeData")
FIG_DIR = os.path.join(HERE, "figures")

# The force magnitude used as "the" force signal. Fxy_global is the tangential
# (in-plane, world-frame) force -- the same signal the supplied
# delivery_metrics.csv files use as F_signal, so our picture matches the
# precomputed ground truth.
FORCE_SIGNAL = "Fxy_global"


@dataclass
class Trial:
    """One trial = one matched (speckle, probe) pair of recordings."""
    label: str                      # human-readable name for titles / files
    speckle_stem: str               # e.g. "P02-r-pre-inf"  -> *_raw.csv etc.
    probe_stem: str                 # e.g. "pre-r-inf"       -> *_cleaned.csv
    slug: str                       # safe filename stem for output figures

    # Filled in by load():
    force: pd.DataFrame = field(default=None, repr=False)
    flock: pd.DataFrame = field(default=None, repr=False)
    speckle: pd.DataFrame = field(default=None, repr=False)
    events: pd.DataFrame = field(default=None, repr=False)
    thumbs: pd.DataFrame = field(default=None, repr=False)
    cal: dict = field(default=None, repr=False)      # {side: SideCal}
    primary: str = field(default=None, repr=False)   # pulled side, "R"/"L"

    def load(self) -> "Trial":
        """Load the camera files (always) + probe files (if present), then
        calibrate and add disp_cm. Trials with no matched probe load speckle
        only (force/flock stay None) so speckle-only steps still run."""
        if self.probe_stem:
            fpath = os.path.join(PROBE_DIR, f"{self.probe_stem}_force_cleaned.csv")
            lpath = os.path.join(PROBE_DIR, f"{self.probe_stem}_flock_cleaned.csv")
            if os.path.exists(fpath) and os.path.exists(lpath):
                self.force = pd.read_csv(fpath)
                self.flock = pd.read_csv(lpath)
            else:
                print(f"  [warn] {self.label}: probe files for stem "
                      f"'{self.probe_stem}' not found — loading speckle only")
        else:
            print(f"  [warn] {self.label}: no probe trial matched — "
                  "loading speckle only")
        self.speckle = pd.read_csv(
            os.path.join(SPECKLE_DIR, f"{self.speckle_stem}_raw.csv")
        )
        self.events = pd.read_csv(
            os.path.join(SPECKLE_DIR, f"{self.speckle_stem}_events.csv")
        )
        self.thumbs = pd.read_csv(
            os.path.join(SPECKLE_DIR, f"{self.speckle_stem}_thumbs.csv")
        )

        # --- calibrate each side from stencil geometry, convert px -> cm ---
        self.cal = cal.calibrate_trial(self.speckle, self.thumbs)
        tcx, _ = cal.thumb_midpoint(self.thumbs)
        self.primary = cal.primary_side(self.cal, tcx)

        # disp_cm = disp_px / (px per cm for that speckle's side)
        scale = {s: c.px_per_cm for s, c in self.cal.items()}
        self.speckle["disp_cm"] = (
            self.speckle["disp_px"] / self.speckle["side"].map(scale)
        )
        return self


PULL_COLORS = ["#2a7fb8", "#d1495b", "#52a675"]   # one per pull, colourblind-safe

# --------------------------------------------------------------------------- #
# Trial discovery — match speckle / cleaned-probe / delivery files by tokens   #
# so the pipeline runs on any participant with the same folder layout. File    #
# stems differ between the three file families (e.g. for P02 the same right-pre #
# trial is "P02-r-pre-inf" / "pre-r-inf" / "p02-r-pre-i"), so we match on      #
# side / retest / phase / direction tokens rather than exact names.            #
# --------------------------------------------------------------------------- #

def _tokens(stem: str) -> dict:
    s = stem.lower()
    side = ("R" if re.search(r"(^|[-_])(r|right)([-_]|$)", s) else
            "L" if re.search(r"(^|[-_])(l|left)([-_]|$)", s) else None)
    return dict(side=side,
                retest=("retest" in s) or ("retry" in s),
                phase="post" if "post" in s else ("pre" if "pre" in s else None),
                dirs={d for d in ("inf", "sup", "diag", "med", "lat") if d in s})


def _score(a: dict, b: dict) -> int:
    if a["side"] != b["side"]:
        return -1                                   # side mismatch disqualifies
    return (2 + (2 if a["retest"] == b["retest"] else 0)
            + (1 if a["phase"] and a["phase"] == b["phase"] else 0)
            + len(a["dirs"] & b["dirs"]))


def _best(ref: dict, cands: list, used: set):
    scored = sorted(((_score(ref, _tokens(c)), c) for c in cands if c not in used),
                    reverse=True)
    return scored[0][1] if scored and scored[0][0] >= 0 else None


def _stems(folder: str, suffix: str) -> list:
    n = len(suffix)
    return sorted(os.path.basename(p)[:-n]
                  for p in glob.glob(os.path.join(folder, f"*{suffix}")))


def discover():
    """Build (TRIALS, delivery_stems) for the current ROOT by filename tokens."""
    sp = _stems(SPECKLE_DIR, "_raw.csv")
    cleaned = _stems(PROBE_DIR, "_force_cleaned.csv")
    deliv = _stems(PROBE_DIR, "_delivery_metrics.csv")
    trials, used = [], set()
    for s in sp:
        ts = _tokens(s)
        pm = _best(ts, cleaned, used)
        if pm:
            used.add(pm)
        side = ts["side"] or "?"
        tag = "-".join(sorted(ts["dirs"])) or "na"
        suffix = "-retest" if ts["retest"] else ""
        slug = f"{PARTICIPANT}_{side}_{tag}{suffix}".lower()
        label = (f"{'Right' if side == 'R' else 'Left' if side == 'L' else side} — "
                 f"{tag}{' (retest)' if ts['retest'] else ''}")
        trials.append(Trial(label, s, pm, slug))
    return trials, deliv


def _assign_roles(trials: list) -> dict:
    """Map canonical roles to TRIALS indices: L, R_pre (right non-retest),
    R (right retest). A lone right trial becomes R_pre, and R then falls back
    to it (see catalog._load), so bilateral R-vs-L still runs without a retest."""
    idx = {}
    for i, t in enumerate(trials):
        tok = _tokens(t.speckle_stem)
        if tok["side"] == "L":
            idx.setdefault("L", i)
        elif tok["side"] == "R":
            if tok["retest"]:
                idx["R"] = i
            else:
                idx.setdefault("R_pre", i)
    return idx


def _assign_delivery(trials: list, role_index: dict, deliv: list) -> dict:
    out, used = {}, set()
    for role, i in role_index.items():
        m = _best(_tokens(trials[i].speckle_stem), deliv, used)
        if m:
            used.add(m); out[role] = m
    return out


def _repoint_modules():
    """Push the current paths into every already-imported downstream module
    (their CAT_DIR / PROBE / ROLE_PROBE were captured at import time)."""
    import sys
    cat_dir = os.path.join(ROOT, "catalog")
    for name in ("catalog", "reproduce_metrics", "v2_families", "panel_metrics"):
        m = sys.modules.get(name)
        if m is not None and hasattr(m, "CAT_DIR"):
            m.CAT_DIR = cat_dir
    pmod = sys.modules.get("panel_metrics")
    if pmod is not None:
        pmod.PROBE = PROBE_DIR
        pmod.ROLE_PROBE = dict(DELIVERY_STEM)


def configure(analysis_dir: str | None = None):
    """Point the whole pipeline at an analysis folder and (re)discover trials.

    analysis_dir : path (absolute, or relative to this file); None -> the
    bundled P02 dataset. Rebuilds TRIALS / ROLE_INDEX / ROLE_OF / DELIVERY_STEM
    and repoints every already-imported module's output dir, so the advanced
    steps (8-14) run on any participant with the same folder layout.
    """
    global ROOT, SPECKLE_DIR, PROBE_DIR, PARTICIPANT
    global TRIALS, ROLE_INDEX, ROLE_OF, DELIVERY_STEM
    if analysis_dir is None:
        ROOT = os.path.join(HERE, "P02-ANALYSIS-12-7")
    elif os.path.isabs(analysis_dir):
        ROOT = analysis_dir
    else:
        ROOT = os.path.join(HERE, analysis_dir)
    SPECKLE_DIR = os.path.join(ROOT, "SpeckleData")
    PROBE_DIR = os.path.join(ROOT, "ProbeData")
    PARTICIPANT = os.path.basename(os.path.normpath(ROOT)).split("-")[0].upper()
    TRIALS, deliv = discover()
    ROLE_INDEX = _assign_roles(TRIALS)
    ROLE_OF = [next((r for r, j in ROLE_INDEX.items() if j == i), None)
               for i in range(len(TRIALS))]
    DELIVERY_STEM = _assign_delivery(TRIALS, ROLE_INDEX, deliv)
    _repoint_modules()
    return TRIALS


# Module-level state (filled by configure); discover the default P02 dataset
# at import so the module is immediately usable.
TRIALS: list = []
ROLE_INDEX: dict = {}
ROLE_OF: list = []
DELIVERY_STEM: dict = {}
PARTICIPANT = "P02"
try:
    configure(None)
except Exception:                                   # keep import working anyway
    pass


def _trial_files(t: "Trial") -> dict:
    """Required input files for one trial (speckle + cleaned probe)."""
    return {
        "speckle_raw": os.path.join(SPECKLE_DIR, f"{t.speckle_stem}_raw.csv"),
        "events":      os.path.join(SPECKLE_DIR, f"{t.speckle_stem}_events.csv"),
        "thumbs":      os.path.join(SPECKLE_DIR, f"{t.speckle_stem}_thumbs.csv"),
        "force":       os.path.join(PROBE_DIR, f"{t.probe_stem}_force_cleaned.csv"),
        "flock":       os.path.join(PROBE_DIR, f"{t.probe_stem}_flock_cleaned.csv"),
    }


CANON_ROLES = ("R_pre", "L", "R")


def check_files(verbose: bool = True) -> dict:
    """Report, per canonical role, whether all required input files are present."""
    report = {}
    for role in CANON_ROLES:
        if role not in ROLE_INDEX:
            report[role] = dict(label="(not found)", present=False,
                                status={}, files={})
            continue
        t = TRIALS[ROLE_INDEX[role]]
        files = _trial_files(t)
        status = {k: os.path.exists(v) for k, v in files.items()}
        report[role] = dict(label=t.label,
                            present=bool(status) and all(status.values()),
                            status=status, files=files)
    if verbose:
        print(f"Input-file check  —  {ROOT}")
        for role in CANON_ROLES:
            r = report[role]
            print(f"  [{'OK ' if r['present'] else 'MISSING':>7}] {role:6s} {r['label']}")
            for k, ok in r["status"].items():
                if not ok:
                    print(f"            └─ missing {k}: {os.path.basename(r['files'][k])}")
    return report


def resolve_mode(report: dict | None = None):
    """Pick analysis mode from available files.

    'full'   : R_pre, L, R(retest) all present -> bilateral + repeatability.
    'basic'  : R_pre + L present, no retest     -> bilateral only (R = R_pre).
    'incomplete' otherwise.
    Returns (mode, set_of_present_roles).
    """
    report = report or check_files(verbose=False)
    have = {r for r in CANON_ROLES if report[r]["present"]}
    if {"R_pre", "L", "R"} <= have:
        return "full", have
    if {"R_pre", "L"} <= have:
        return "basic", have
    return "incomplete", have


def retest_present() -> bool:
    return "R" in ROLE_INDEX and check_files(verbose=False)["R"]["present"]


# --------------------------------------------------------------------------- #
# Small helpers                                                               #
# --------------------------------------------------------------------------- #

def _smooth(y: np.ndarray, win: int = 7) -> np.ndarray:
    """Odd-length moving-average smoother (edge-padded). Keeps length."""
    y = np.asarray(y, dtype=float)
    if win < 3 or win >= len(y):
        return y
    if win % 2 == 0:
        win += 1
    pad = win // 2
    yp = np.pad(y, pad, mode="edge")
    kern = np.ones(win) / win
    return np.convolve(yp, kern, mode="valid")


def _force_time_windows(trial: Trial) -> dict[int, tuple[float, float]]:
    """Pull start/end times (probe clock) from the force contact_id column."""
    out = {}
    for cid in (1, 2, 3):
        seg = trial.force.loc[trial.force["contact_id"] == cid, "t_s"]
        if len(seg):
            out[cid] = (float(seg.iloc[0]), float(seg.iloc[-1]))
    return out


def _speckle_time_windows(trial: Trial) -> dict[int, tuple[float, float]]:
    """Pull start/end times (camera clock) from the operator event frames.

    Uses contact_start -> contact_end for each pull, translating the marked
    frame to a camera time via the per-frame t_sec column in the raw file.
    """
    # frame -> t_sec lookup (one t_sec per frame; take the first row per frame)
    frame_t = (
        trial.speckle.drop_duplicates("frame")
        .set_index("frame")["t_sec"]
        .to_dict()
    )
    ev = trial.events.pivot(index="pull", columns="type", values="frame")
    out = {}
    for pull, rowvals in ev.iterrows():
        cs, ce = rowvals.get("contact_start"), rowvals.get("contact_end")
        if pd.notna(cs) and pd.notna(ce):
            out[int(pull)] = (frame_t[int(cs)], frame_t[int(ce)])
    return out


def _speckle_summary(trial: Trial, side: str | None = None) -> pd.DataFrame:
    """Per-frame mean & median speckle displacement-from-rest (cm), camera clock.

    If `side` is given ("R"/"L"), only that side's speckles are aggregated.
    """
    sp = trial.speckle
    if side is not None:
        sp = sp[sp["side"] == side]
    g = (
        sp.groupby("frame")
        .agg(t_sec=("t_sec", "first"),
             disp_cm_mean=("disp_cm", "mean"),
             disp_cm_median=("disp_cm", "median"))
        .reset_index()
        .sort_values("t_sec")
    )
    return g


# --------------------------------------------------------------------------- #
# Deliverable 1 — force trace, 3 pulls highlighted                            #
# --------------------------------------------------------------------------- #

def plot_force_trace(trial: Trial) -> str:
    """Force magnitude vs time; the three pull windows shaded + per-pull peaks."""
    f = trial.force
    t = f["t_s"].to_numpy()
    y = f[FORCE_SIGNAL].to_numpy()
    windows = _force_time_windows(trial)

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(t, y, color="#333333", lw=1.1, zorder=3)

    for i, cid in enumerate((1, 2, 3)):
        if cid not in windows:
            continue
        t0, t1 = windows[cid]
        c = PULL_COLORS[i]
        ax.axvspan(t0, t1, color=c, alpha=0.16, zorder=1)
        # mark peak force within the window
        m = (t >= t0) & (t <= t1)
        if m.any():
            pk = np.argmax(y[m])
            tp, yp = t[m][pk], y[m][pk]
            ax.plot(tp, yp, "o", color=c, ms=6, zorder=4)
            ax.annotate(f"pull {cid}\n{yp:.1f} N",
                        (tp, yp), textcoords="offset points", xytext=(0, 8),
                        ha="center", va="bottom", fontsize=9, color=c,
                        fontweight="bold")

    ax.set_title(f"Force trace — {trial.label}", fontsize=12, fontweight="bold")
    ax.set_xlabel("probe time  t_s  (s)")
    ax.set_ylabel(f"force  {FORCE_SIGNAL}  (N)")
    ax.grid(alpha=0.25)
    ax.margins(x=0.01)
    fig.tight_layout()

    path = os.path.join(FIG_DIR, f"01_force_{trial.slug}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Deliverable 2 — all speckles' displacement from rest                        #
# --------------------------------------------------------------------------- #

def plot_speckle_disp(trial: Trial) -> str:
    """Every speckle's distance-from-rest (cm) vs camera time; mean + median."""
    sp = trial.speckle
    windows = _speckle_time_windows(trial)

    fig, ax = plt.subplots(figsize=(11, 4.6))

    # One thin line per speckle (all sides), in cm.
    for sid, g in sp.groupby("square_id"):
        g = g.sort_values("t_sec")
        ax.plot(g["t_sec"], g["disp_cm"], color="#9fb6c4", lw=0.5, alpha=0.6,
                zorder=2)

    # Mean and median across all speckles, bold.
    summ = _speckle_summary(trial)
    ax.plot(summ["t_sec"], summ["disp_cm_mean"], color="#1f3b4d", lw=2.0,
            label="mean of all speckles", zorder=5)
    ax.plot(summ["t_sec"], summ["disp_cm_median"], color="#e07b39", lw=2.0,
            ls="--", label="median of all speckles", zorder=4)

    # Clip wild mistracked speckles (99th pct) so the grid response is readable.
    cap = float(np.nanpercentile(sp["disp_cm"], 99)) * 1.08
    ax.set_ylim(-0.05, cap)

    for i, pull in enumerate((1, 2, 3)):
        if pull not in windows:
            continue
        t0, t1 = windows[pull]
        c = PULL_COLORS[i]
        ax.axvspan(t0, t1, color=c, alpha=0.16, zorder=1)
        ax.text((t0 + t1) / 2, 0.98, f"pull {pull}",
                transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color=c, fontweight="bold")

    ax.set_title(f"Speckle displacement from rest — {trial.label}",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("camera time  t_sec  (s)")
    ax.set_ylabel("displacement from rest  (cm)")
    ax.grid(alpha=0.25)
    ax.margins(x=0.01)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()

    path = os.path.join(FIG_DIR, f"02_speckle_{trial.slug}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Deliverable 3 — sync force & speckle via pull inflection points             #
# --------------------------------------------------------------------------- #

def _cross_time(ts: np.ndarray, ys: np.ndarray, i: int, level: float
                ) -> float:
    """Linear-interpolated time at which the segment ts[i-1..i] crosses level."""
    if i <= 0:
        return float(ts[0])
    y0, y1 = ys[i - 1], ys[i]
    if y1 == y0:
        return float(ts[i])
    frac = (level - y0) / (y1 - y0)
    frac = min(max(frac, 0.0), 1.0)
    return float(ts[i - 1] + frac * (ts[i] - ts[i - 1]))


def _pull_inflections(t: np.ndarray, y: np.ndarray,
                      t0: float, t1: float, pad: float = 0.6
                      ) -> tuple[float, float]:
    """Return (t_rise, t_drop) — the onset and release inflections of one pull.

    Both the force magnitude and the mean speckle displacement share the same
    shape over a pull: a rise from baseline up to a held peak, then a steep
    drop at release. Rather than the (noisy) steepest-slope point, we use each
    pull's **half-maximum edge crossings** — robust, shape-matched landmarks:

        t_rise -- the loading edge crosses 50% of this pull's baseline->peak,
        t_drop -- the release edge falls back through that same 50% level.

    Half-max crossings sit on the steep part of each edge (so they *are* the
    rise/drop the operator sees) but, being defined relative to each signal's
    own baseline and peak, they land at the same physiological instant in both
    the force and the speckle trace even though the two have different units,
    noise and absolute levels. Sub-sample times come from linear interpolation.
    The window is padded slightly so the full rise/drop are inside the view;
    signals are smoothed first to suppress sample noise.
    """
    m = (t >= t0 - pad) & (t <= t1 + pad)
    ts, ys = t[m], _smooth(y[m], win=7)
    if len(ts) < 5:
        return t0, t1

    peak = int(np.argmax(ys))                        # held-peak index
    base = float(np.min(ys[: peak + 1]))             # pre-peak baseline
    level = base + 0.5 * (ys[peak] - base)           # half-max of this pull

    # Rising edge: last up-crossing of `level` at or before the peak.
    t_rise = ts[0]
    for i in range(1, peak + 1):
        if ys[i - 1] < level <= ys[i]:
            t_rise = _cross_time(ts, ys, i, level)
    # Falling edge: first down-crossing of `level` after the peak.
    t_drop = ts[-1]
    for i in range(peak + 1, len(ys)):
        if ys[i - 1] >= level > ys[i]:
            t_drop = _cross_time(ts, ys, i, level)
            break

    return float(t_rise), float(t_drop)


def sync_and_plot(trial: Trial) -> tuple[str, dict]:
    """Align the camera clock to the probe clock using pull inflections.

    For each pull we extract two matched landmarks (rise, drop) from the force
    signal (probe clock) and from the **median** speckle displacement of the
    pulled (primary) side (camera clock). The median is used for landmark
    detection because it is robust to the few speckles that mistrack. Across
    3 pulls that is up to 6 (camera, probe) time pairs; we fit a linear map
    t_probe = a * t_cam + b by least squares and apply it to overlay force and
    speckle on one time axis. Both the mean and median speckle traces (cm) are
    drawn.
    """
    # --- probe-side signal + its inflections ---
    tf = trial.force["t_s"].to_numpy()
    yf = trial.force[FORCE_SIGNAL].to_numpy()
    fwin = _force_time_windows(trial)

    # --- camera-side signal: primary (pulled) side, mean + median in cm ---
    summ = _speckle_summary(trial, side=trial.primary)
    tc = summ["t_sec"].to_numpy()
    yc_mean = summ["disp_cm_mean"].to_numpy()
    yc_med = summ["disp_cm_median"].to_numpy()      # drives landmark detection
    cwin = _speckle_time_windows(trial)

    cam_pts, probe_pts, landmarks = [], [], {}
    for pull in (1, 2, 3):
        if pull not in fwin or pull not in cwin:
            continue
        fr_rise, fr_drop = _pull_inflections(tf, yf, *fwin[pull])
        cr_rise, cr_drop = _pull_inflections(tc, yc_med, *cwin[pull])
        cam_pts += [cr_rise, cr_drop]
        probe_pts += [fr_rise, fr_drop]
        landmarks[pull] = dict(force=(fr_rise, fr_drop), cam=(cr_rise, cr_drop))

    cam_pts = np.array(cam_pts)
    probe_pts = np.array(probe_pts)

    # Linear fit t_probe = a*t_cam + b (least squares over all landmarks).
    a, b = np.polyfit(cam_pts, probe_pts, 1)
    fit = np.poly1d([a, b])
    resid = probe_pts - fit(cam_pts)
    rms = float(np.sqrt(np.mean(resid ** 2)))

    tc_mapped = fit(tc)                       # speckle time -> probe time

    # ---- Figure: overlay on the shared probe clock -----------------------
    fig, ax1 = plt.subplots(figsize=(11, 4.8))

    ax1.plot(tf, yf, color="#333333", lw=1.2, label=f"force ({FORCE_SIGNAL})")
    ax1.set_xlabel("probe time  t_s  (s)   —   speckle mapped onto this axis")
    ax1.set_ylabel("force (N)", color="#333333")
    ax1.grid(alpha=0.22)

    ax2 = ax1.twinx()
    # Every individual primary-side speckle trace (thin), on the synced axis.
    prim = trial.speckle[trial.speckle["side"] == trial.primary]
    for sid, g in prim.groupby("square_id"):
        g = g.sort_values("t_sec")
        ax2.plot(fit(g["t_sec"].to_numpy()), g["disp_cm"].to_numpy(),
                 color="#bcd4e6", lw=0.5, alpha=0.6, zorder=2)
    ax2.plot([], [], color="#bcd4e6", lw=1.0,
             label=f"individual speckles, side {trial.primary}")
    ax2.plot(tc_mapped, yc_med, color="#1f77b4", lw=1.9, zorder=6,
             label=f"median speckle disp, side {trial.primary} (synced)")
    ax2.plot(tc_mapped, yc_mean, color="#2a4d69", lw=1.3, ls="--", zorder=6,
             label=f"mean speckle disp, side {trial.primary} (synced)")
    ax2.set_ylabel("speckle disp from rest (cm)", color="#1f77b4")
    # Robust y-limit: a few speckles mistrack and spike late — clip to the
    # 99th percentile so the real response (and spread) stays readable.
    cap = max(float(np.nanpercentile(prim["disp_cm"], 99)),
              1.2 * float(np.nanmax(yc_med)))
    ax2.set_ylim(-0.03 * cap, cap)

    # Mark the matched landmarks so alignment quality is visible.
    for pull, lm in landmarks.items():
        fr_rise, fr_drop = lm["force"]
        cr_rise, cr_drop = lm["cam"]
        ax1.axvline(fr_rise, color="#52a675", ls="--", lw=1.0, alpha=0.8)
        ax1.axvline(fr_drop, color="#d1495b", ls="--", lw=1.0, alpha=0.8)
        ax2.plot([fit(cr_rise)], [np.interp(cr_rise, tc, yc_med)], "^",
                 color="#52a675", ms=8)
        ax2.plot([fit(cr_drop)], [np.interp(cr_drop, tc, yc_med)], "v",
                 color="#d1495b", ms=8)

    # Proxy legend entries for the landmark markers.
    ax1.plot([], [], color="#52a675", ls="--", label="pull onset (rise)")
    ax1.plot([], [], color="#d1495b", ls="--", label="pull release (drop)")

    lines1, lab1 = ax1.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lab1 + lab2, loc="upper right", fontsize=8.5)

    ax1.set_title(
        f"Force / speckle sync — {trial.label}  (speckle side {trial.primary})\n"
        f"t_probe = {a:.3f}·t_cam + {b:.2f}   "
        f"(camera offset ≈ {b:.1f}s, landmark RMS = {rms*1000:.0f} ms)",
        fontsize=11, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(FIG_DIR, f"03_sync_{trial.slug}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    report = dict(a=a, b=b, rms_ms=rms * 1000,
                  n_landmarks=len(cam_pts), landmarks=landmarks)
    return path, report


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    print(f"Writing figures to: {FIG_DIR}\n")

    for trial in TRIALS:
        trial.load()
        print(f"=== {trial.label} ===")
        print(f"  force rows : {len(trial.force):5d}   "
              f"t_s {trial.force['t_s'].min():.2f}–{trial.force['t_s'].max():.2f}s")
        print(f"  speckles   : {trial.speckle['square_id'].nunique()} tracked, "
              f"{trial.speckle['frame'].nunique()} frames")

        # calibration summary (per side) + diagnostic figure
        for side, c in trial.cal.items():
            star = "  <- pulled" if side == trial.primary else ""
            print(f"  calib side {side}: {c.px_per_cm:5.2f} px/cm "
                  f"(±{c.px_per_cm_cv:.1f}% over {c.n_edges} pairs){star}")
        p0 = cal.plot_calibration_diagnostic(
            trial.label, trial.cal,
            os.path.join(FIG_DIR, f"00_calib_{trial.slug}.png"))

        p1 = plot_force_trace(trial)
        p2 = plot_speckle_disp(trial)
        p3, rep = sync_and_plot(trial)

        print(f"  calib fig  : {os.path.basename(p0)}")
        print(f"  force fig  : {os.path.basename(p1)}")
        print(f"  speckle fig: {os.path.basename(p2)}")
        print(f"  sync fig   : {os.path.basename(p3)}")
        print(f"  sync map   : t_probe = {rep['a']:.3f}·t_cam + {rep['b']:.2f}  "
              f"| offset≈{rep['b']:.2f}s, drift={(rep['a']-1)*100:+.1f}%, "
              f"RMS={rep['rms_ms']:.0f} ms over {rep['n_landmarks']} landmarks\n")


if __name__ == "__main__":
    main()
