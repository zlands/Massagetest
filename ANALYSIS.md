# P02 massage analysis — force / speckle write-up

Analysis of a lateral tissue pull delivered to participant **P02** in the
inferior direction, three pulls per side. Each trial was recorded by two
instruments on **separate clocks**: a hand/device-held **probe** (force +
magnetic tracker) and a **camera** tracking a grid of skin speckles.

Code: [`massage_analysis.py`](massage_analysis.py) + [`calibration.py`](calibration.py)
· Figures: [`figures/`](figures/)

```bash
python massage_analysis.py      # regenerates every figure into ./figures/
```

Per trial it writes four figures: `00_calib_*` (calibration), `01_force_*`
(force trace), `02_speckle_*` (speckle displacement), `03_sync_*` (force/speckle
sync).

---

## 1. Data that gets loaded

For each trial the script loads, per side:

| role | file | key columns used |
|------|------|------------------|
| force (cleaned) | `ProbeData/<stem>_force_cleaned.csv` | `t_s`, `Fxy_global`, `contact_id` |
| flock (cleaned) | `ProbeData/<stem>_flock_cleaned.csv` | `t_s`, `tip_*_cm` |
| speckle (raw)   | `SpeckleData/<stem>_raw.csv` | `frame`, `square_id`, `side`, `disp_px`, `cx_rest`, `cy_rest`, `t_sec` |
| events          | `SpeckleData/<stem>_events.csv` | `pull`, `type`, `frame` |
| thumbs          | `SpeckleData/<stem>_thumbs.csv` | `stage`, `x`, `y` (contact anchor) |

Three trials, with their mismatched camera/probe file stems:

| trial | speckle stem | probe stem | pulled side |
|-------|--------------|------------|:-----------:|
| Right — inferior (pre) | `P02-r-pre-inf` | `pre-r-inf` | R |
| Left — inferior (pre) | `P02-L-pre-inf` | `p02-pre-l-inf` | L |
| Right — inferior (pre, retest) | `P02-r-pre-inf-retest` | `p02-r-inf-retest` | R |

Two clocks matter and are **not** the same: the **probe clock `t_s`** (shared by
force + flock) and the **camera clock `t_sec`** (offset by ~30–250 s and running
at a very slightly different rate). `Fxy_global` (tangential, world-frame force)
is used as *the* force signal, matching the supplied `delivery_metrics.csv`.

---

## 0. Pixel → cm calibration (`calibration.py`, `figures/00_calib_*.png`)

The camera is repositioned between trials and the back is curved, so the
pixel↔cm scale differs for **every side, every trial**. The dataset stores **no**
calibration (`px_per_cm` is null, every cm column is empty), so it is recovered
from the known **stencil geometry**.

**Stencil geometry.** Nine rows of dots, pattern 4,3,4,3,… Within a row adjacent
dots are **30 mm** apart; consecutive same-count rows are **34 mm** apart; a
3-row dot sits **15 mm** to the side and **17 mm** down from the nearest 4-row
dot (= half of 30 and 34). So neighbouring dots sit at three known
center-to-center distances:

| pair type | distance |
|-----------|---------:|
| horizontal (same row, adjacent) | 30.00 mm |
| diagonal (4-row ↔ nearest 3-row) — the true nearest neighbour | 22.67 mm |
| vertical (same column, skip a row) | 34.00 mm |

**Method (per side).** Take each speckle's **rest** pixel position
(`cx_rest`, `cy_rest`); connect neighbours with a Delaunay triangulation;
classify each edge as horizontal / diagonal / vertical from its pixel **angle**
and **length**; divide its pixel length by the matching known mm distance to get
a **local px/mm**; reject outliers (MAD); take the median × 10 as that side's
**px/cm**. Because the scale is measured on many local pairs spread across the
grid, the spread of those values *is* the spatial variance from camera angle and
back curvature — which `00_calib_*` draws (each pair is a line coloured by its
local px/cm; a colour gradient = real spatial variation).

**Results** (median px/cm ± coefficient of variation across pairs):

| trial | side L | side R |
|-------|-------:|-------:|
| Right — inferior (pre) | 28.62 (±10.1 %) | **28.43 (±6.6 %)** |
| Left — inferior (pre) | **27.51 (±8.1 %)** | 28.29 (±9.7 %) |
| Right — inferior (pre, retest) | 28.62 (±9.8 %) | **28.36 (±6.7 %)** |

(Pulled side in **bold**.) All sides land at ~27.5–28.6 px/cm, consistent with
the ~2.80 px/mm figure in the reference notes — but each side is calibrated on
its own geometry, and the ±7–10 % spread confirms the per-trial, per-side
calibration is warranted. Every speckle is then converted
`disp_cm = disp_px / px_per_cm` using **its own side's** scale.

**Speckle naming.** Rows are numbered by clustering `cy_rest` (gaps > 25 px) so
the row nearest the head (smallest `cy`, top of image) is the highest number and
counting runs up from the bottom, per the stated convention. Tiers (T1 ≤ 25 px,
T2 ≤ 75 px, T3 ≤ 150 px, T4 beyond) and primary/secondary (≤ 150 px from the
thumb midpoint = primary) are computed in `calibration.classify_speckles`; the
pulled (primary) side is the one whose dots sit under the thumb midpoint.

---

## 2. Force trace, three pulls (`figures/01_force_*.png`)

Force magnitude vs probe time, each `contact_id` window shaded and its peak
annotated. Peaks match `delivery_metrics.csv` (e.g. right-pre pull 2 ≈ 23 N).
`contact_id` starts mid-engagement at F ≈ 6 N (per the README), so the shaded
band begins partway up each ramp — the full ramp is still visible in the trace.

## 3. Speckle displacement from rest (`figures/02_speckle_*.png`)

Every tracked speckle's distance from rest, now in **cm**, vs camera time — one
thin line per speckle, with the grid **mean** (solid) and **median** (dashed)
overlaid and the three pull windows shaded. Each pull stretches the grid ~1 cm
(mean/median) with individual speckles to ~1.8 cm, relaxing between pulls. The
y-axis is clipped at the 99th percentile so a few late-mistracking speckles don't
dominate the scale.

## 4. Syncing force & speckle (`figures/03_sync_*.png`)

The instruments share no clock, so force and tissue motion are aligned using
landmarks **both** signals contain. Over one pull each has the same shape: a
**rise** from baseline to a held peak, then a **steep drop** at release.

**Landmark detection.** Within each pull, for each signal, we take the two times
it crosses its own **half-maximum** (baseline→peak): once rising (onset), once
falling (release). Half-max crossings sit on the steep edges — so they *are* the
rise/drop — but, defined relative to each signal's own baseline and peak, they
land at the same physical instant in force and in speckle despite different
units and noise. The speckle signal is the **median** of the pulled side's
speckles (robust to mistracks); times are sub-sample interpolated.

**Fit.** Three pulls give six matched `(t_cam, t_probe)` pairs; a least-squares
line `t_probe = a·t_cam + b` maps the camera clock onto the probe clock. The
figure overlays force with the pulled-side speckle **mean + median + all
individual traces** (cm), with onset/release markers so alignment is visible.

| trial | offset `b` (s) | rate `a` (drift) | landmark RMS |
|-------|---------------:|-----------------:|-------------:|
| Right — inferior (pre) | 123.17 | 0.996 (−0.4 %) | 38 ms |
| Left — inferior (pre) | 247.55 | 1.009 (+0.9 %) | 107 ms |
| Right — inferior (pre, retest) | 31.62 | 1.005 (+0.5 %) | 29 ms |

Slopes within ±1 % of 1.0 (clocks run at the same rate, just offset); RMS is
~1–3 camera frames (30 fps ≈ 33 ms). Once aligned, force and tissue rise and
fall together on every pull — and in some pulls the tissue stays displaced after
force drops (soft-tissue creep/hysteresis), visible only on the common axis.

---

## 5. Caveats & next steps

* **Calibration is isotropic + per-side-scalar.** We report one px/cm per side
  (median over all pairs). Horizontal pairs are tightest (CV ~4–7 %); vertical
  pairs read slightly lower, hinting at mild anisotropy from back curvature. For
  sub-grid precision, use each speckle's **local** px/mm (already computed per
  edge in `calibration.calibrate_points`) instead of the side median.
* **Row numbering assumes the topmost visible row is the head row (9).** If a
  trial doesn't capture the head-most row, the absolute row index shifts by a
  constant; the ordering is unaffected.
* **Linear, whole-trial time sync** assumes constant clock drift; residuals are
  small. Per-pull offsets are available in `sync_and_plot`'s `landmarks` dict.
* **A few speckles mistrack late** (spiking well past 1 cm after the pulls);
  plots clip to the 99th percentile. Worth filtering by `conf`/`visible` if used
  quantitatively.
* **Inferior pulls only.** The diagonal pulls from the protocol aren't in these
  files; the pipeline handles them unchanged once added to `TRIALS`.
