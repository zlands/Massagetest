# P02 massage analysis — force / speckle write-up

Analysis of a lateral tissue pull delivered to participant **P02** in the
inferior direction, three pulls per side. Each trial was recorded by two
instruments on **separate clocks**: a hand/device-held **probe** (force +
magnetic tracker) and a **camera** tracking a grid of skin speckles.

Code: [`massage_analysis.py`](massage_analysis.py) · Figures: [`figures/`](figures/)

```bash
python massage_analysis.py      # regenerates every figure into ./figures/
```

---

## 1. Data that gets loaded

For each trial the script loads four cleaned files (paths resolved relative to
`P02-ANALYSIS-12-7/`):

| role | file | key columns used |
|------|------|------------------|
| force (cleaned) | `ProbeData/<stem>_force_cleaned.csv` | `t_s`, `Fxy_global`, `contact_id` |
| flock (cleaned) | `ProbeData/<stem>_flock_cleaned.csv` | `t_s`, `tip_*_cm` (loaded for completeness) |
| speckle (raw)   | `SpeckleData/<stem>_raw.csv` | `frame`, `square_id`, `disp_px`, `t_sec` |
| events          | `SpeckleData/<stem>_events.csv` | `pull`, `type`, `frame` |

The three trials and their (mismatched) file stems:

| trial | speckle stem | probe stem |
|-------|--------------|------------|
| Right — inferior (pre) | `P02-r-pre-inf` | `pre-r-inf` |
| Left — inferior (pre) | `P02-L-pre-inf` | `p02-pre-l-inf` |
| Right — inferior (pre, retest) | `P02-r-pre-inf-retest` | `p02-r-inf-retest` |

Two clocks matter and they are **not** the same:

* **probe clock `t_s`** — seconds, shared by the force and flock files.
* **camera clock `t_sec`** — seconds, offset from the probe clock by ~30–250 s
  depending on trial, and running at a very slightly different rate.

`Fxy_global` (the in-plane, world-frame tangential force) is used as *the*
force signal because it is the same `F_signal` the supplied
`delivery_metrics.csv` files use, so our picture matches the provided ground
truth. The three pull windows come straight from `contact_id` (1/2/3) on the
probe side and from the operator `contact_start → contact_end` event frames on
the camera side.

---

## 2. Deliverable 1 — force trace, three pulls (`figures/01_force_*.png`)

Force magnitude vs probe time, with each `contact_id` window shaded in its own
colour and the peak force of each pull annotated. This is the plainest view of
"the three pulls": you can read peak force per pull and the idle troughs
between them. Peaks match `delivery_metrics.csv` (e.g. right-pre pull 2 ≈ 23 N).

> Note: `contact_id` starts mid-engagement at F ≈ 6 N (not true rest), per the
> README, so the shaded band begins partway up each loading ramp — the full
> ramp from zero is still visible in the trace.

## 3. Deliverable 2 — speckle displacement from rest (`figures/02_speckle_*.png`)

Every tracked speckle's distance from its rest position (`disp_px`) vs camera
time — one thin line per speckle (~48–54 of them), with the mean overlaid bold.
The three operator-marked pull windows are shaded. Each pull shows the whole
grid stretching 0 → ~20–50 px away from rest and relaxing back between pulls.
The spread between speckles shows the strain gradient across the grid (speckles
nearest the pull move most).

## 4. Deliverable 3 — syncing force & speckle (`figures/03_sync_*.png`)

The two instruments share no clock, so to put force and tissue motion on one
axis we align them using landmarks that **both** signals contain. Over a single
pull the force magnitude and the mean speckle displacement have the same shape:
a **rise** from baseline to a held peak, then a **steep drop** at release —
exactly the inflection points described.

**Landmark detection.** Within each pull window, for each signal independently,
the script takes that pull's baseline-to-peak span and records the two times the
signal crosses its own **half-maximum**: once on the way up (onset) and once on
the way down (release). Half-max crossings sit on the steep part of each edge —
so they *are* the rise and the drop — but because they are defined relative to
each signal's own baseline and peak, they fall at the same physical instant in
force and in speckle even though the two have different units and noise. Signals
are lightly smoothed first; crossing times are linearly interpolated between
samples. (An earlier steepest-slope version was abandoned: the bumpy force ramp
made it jump around — see the git history / the RMS improvement below.)

**Fit.** Each pull contributes two matched `(t_cam, t_probe)` pairs, so three
pulls give six. A least-squares line

```
t_probe = a · t_cam + b
```

maps the camera clock onto the probe clock. Applying it to the speckle trace
lets force and speckle be overlaid directly; the green/red markers on the figure
show where the matched onset/release landmarks land so alignment quality is
visible by eye.

**Result** — the fits are consistent and physically sensible (slope ≈ 1, i.e.
the clocks run at essentially the same rate, just offset):

| trial | offset `b` (s) | rate `a` (drift) | landmark RMS |
|-------|---------------:|-----------------:|-------------:|
| Right — inferior (pre) | 123.15 | 0.997 (−0.3 %) | 51 ms |
| Left — inferior (pre) | 247.54 | 1.011 (+1.1 %) | 113 ms |
| Right — inferior (pre, retest) | 31.61 | 1.006 (+0.6 %) | 27 ms |

RMS is the residual of the six landmarks against the fitted line — on the order
of one to three camera frames (the camera runs at 30 fps ≈ 33 ms/frame), which
is about the best achievable given frame quantisation.

**What the synced overlay shows.** Once aligned, force and tissue displacement
rise and fall together on every pull. A real effect is visible too: in some
pulls (e.g. right-pre pull 3) the tissue stays displaced *after* the force has
dropped — soft-tissue creep / hysteresis — which is only observable *because*
the two signals are on a common axis.

---

## 5. Caveats & next steps

* **Linear, whole-trial sync.** One `a·t + b` map per trial assumes constant
  clock drift. Residuals are small, but if you need per-pull precision you could
  fit each pull's offset independently (the landmarks are already computed
  per pull in `sync_and_plot`'s `landmarks` dict).
* **Pixels, not cm.** `px_per_cm` is `null` in the metadata, so speckle motion
  stays in pixels. Add a scale to convert `disp_px` → cm and compare directly
  against the probe tip displacement.
* **Mean speckle as the camera landmark.** The sync uses the mean over all
  speckles. Using only speckles nearest the probe thumbs (`_thumbs.csv`) would
  track the input more tightly if you want to sharpen the onset further.
* **Inferior pulls only.** This dataset contains the inferior-direction pulls;
  the diagonal pulls described in the protocol are not among these files. The
  same script works on them unchanged once their files are added to `TRIALS`.
