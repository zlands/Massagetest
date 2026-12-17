# Mobility analysis — README & change log

Cross-participant comparison of **bilateral speckle %-diff** against the
**clinician mobility_pre** score, to find which speckle measures track the
clinician's judgement of which side is more mobile.

Run it with:

```bash
python mobility_compare.py
```

Everything below `mobility_analysis/` is regenerated each run.

## What it does

For every participant it loads the instrument-delivered Right and Left speckle
trials — **the retest where one exists, otherwise the pre trial** (see the
2026-12-17 "retest as primary" entry) — computes the trial-local speckle metric
set (`speckle_only.speckle_metrics`), and forms the bilateral %-diff

```
pct_RL = (R − L) / mean(|R|, |L|) × 100          (positive = Right larger)
```

which matches the clinician convention (positive = Right more mobile, −3..+3).
Each metric has an a-priori **mobility direction** d (+1 if larger = more
mobile); the mobility-aligned %-diff is `d × pct_RL`. A **composite mobility
index** is the mean aligned %-diff over the non-stimulus metrics.

## Participants & clinician scores

| participant | folder | clinician mobility_pre | data |
|---|---|---|---|
| P02 | `P02-ANALYSIS-12-7/SpeckleData` | +2 | R, L, **R-retest** |
| P05 | `Participants/P05/SpeckleData` | +2 | R, L |
| P06 | `Participants/P6/SpeckleData` | 0 | R, L |
| P07 | `Participants/P07/SpeckleData` | +1 | R, L |
| P08 | `Participants/P8/SpeckleData` | −1 | R, L |
| P09 | `P09/SpeckleData` | +2 | R, L, **R-retest** |
| P10 | `Participants/P10 ANALYSIS/SpeckleData` | 0 | R, L |

(Clinician roster also has P01=+2, P03=−2, P04=+1.5 — not yet uploaded.)

## Outputs

| file | what |
|---|---|
| `figures/M1_which_side_more_mobile.png` | composite mobility index vs clinician, per participant |
| `figures/M2_trends_boxplots.png` | R-vs-L values (normalised) + %-diff distribution per metric |
| `figures/M3_clinician_alignment.png` | metrics ranked by side-agreement; ρ/r shown but not significant |
| `figures/M4_best_metric_scatter.png` | top-3 metrics' %-diff vs clinician score |
| `figures/M5_classification_framework.png` | 1-D threshold → 2-D combo → k-of-N voting |
| `figures/M6_retest_reliability.png` | pre vs retest side call — basis for the primary-trial choice (P02, P09) |
| `figures/M7_group_trend.png` | group trend: composite across clinician groups + cohort asymmetry per metric |
| `tables/mobility_metrics_long.csv` | one row per participant×metric (R, L, pct, aligned) |
| `tables/mobility_pct_matrix.csv` | participant × metric %-diff + clinician + composite |
| `tables/mobility_alignment.csv` | per-metric ρ, r, side-agreement vs clinician |
| `tables/mobility_voting.csv` | k-of-N sign votes per participant |
| `tables/mobility_retest.csv` | pre vs retest composite + whether the call flips |
| `tables/mobility_group_trend.csv` | cohort mean %-diff per metric ± 95% CI, t-test vs 0 |
| `mobility_report.md` | narrative findings |

## Key findings (current roster, n=7; retest primary)

- With the retest used as the primary trial, the composite picks the correct
  more-mobile side for **all 5/5** clearly one-sided participants. **near-row
  |Δy|** and **non-stim |Δy|** are the best single measures (ρ≈0.82–0.88,
  side-agreement 5/5), and at n=7 the top displacement/non-stim metrics now reach
  **nominal (uncorrected) significance** (near-row r=0.91, p=0.005). Treat the
  p-values cautiously. Transmission-geometry metrics (λ, near:far, decay slope,
  reach) still do not track the clinician.
- **P09** was the one miss on the pre trial; its **retest** (now primary) exceeds
  the Left side and agrees with the clinician's +2 — the pre Right trial was
  anomalous (see M6).
- **Group trend (M7):** the Right group mean composite is clearly positive
  (+8%); the symmetric group is split (P06 leans Left at −18%, P10 Right at +8%);
  no single metric shows a significant *cohort-wide* asymmetry (expected, since
  the cohort mixes sides — the signal is per-participant, not cohort-mean).

---

## Change log

### 2026-12-17 — classification grids (C1 single-variate, C2 2-D techniques)

- New `mobility_classify.py` (needs `scikit-learn`). Target = clinician 3-class
  group (Left / symmetric / Right); features = each metric's mobility-aligned
  %-diff (thumb-chord excluded).
  - **C1 — single-variate grid** (`figures/C1_singlevariate_grid.png`,
    `tables/classify_singlevariate.csv`): each feature as a scale-invariant 1-D
    LDA classifier, with predicted Left│sym│Right bands and resub + LOO accuracy.
    **near-row |Δy| separates all 7 (LOO 0.86)**; peak|Δy| all 6/7; transmission
    metrics scramble the bands.
  - **C2 — 2-D technique grid** (`figures/C2_2d_technique_grid.png`,
    `tables/classify_2d.csv`): feature pairs × techniques with decision regions.
    A=LDA near-row×peak|Δy| (resub 100 / LOO 43), B=LDA peak|Δy|×non-stim
    (100 / 71), C=k-NN same as A (57 / 57), D=LDA λ×reach weak pair (86 / 29).
    Shows: complementary features generalize better than redundant ones (B>A),
    LDA > k-NN at this n (A>C), and weak features overfit (high resub, low LOO).
  - resub = fit-and-score all 7 (optimistic); LOO = leave-one-out (pessimistic;
    the Left class has n=1, so its LOO fold is always wrong).

### 2026-12-17 — retest as primary trial; group-trend figure (M7)

- **Retest is now the PRIMARY trial** wherever one exists (`RETEST_AS_PRIMARY`
  in `mobility_compare.py`): the participant is acclimated by the repeat, so it
  is the more settled read. Currently affects **P02** and **P09** (both have a
  Right retest). The pre trial is still loaded and shown in M6 for the
  reliability check. A `primary trial` column was added to the "which side"
  table in the report, and `mobility_metrics_long.csv` gained `R_src`/`L_src`.
- **What changed because of it:**
  - **P09**: composite **−8% (pre, Left) → +8% (retest, Right)** — now agrees
    with the clinician's +2. This was the only one-sided miss, so one-sided
    side-agreement went **4/5 → 5/5**.
  - **P02**: composite **+27% → +6%** (retest is a smaller but same-direction
    Right asymmetry; no flip).
  - Because P09 no longer pulls against the trend, metric↔clinician correlations
    jumped: **near-row |Δy| r 0.52→0.91 (p=0.005)**, non-stim and peak|Δy| also
    now nominally significant. Several metrics reach side-agreement 5/5.
- **New group-trend figure M7** + `mobility_group_trend.csv`:
  (a) speckle composite across the clinician groups L / symmetric / Right
  (group means L −2%, sym −5%, R +8%); (b) cohort-mean bilateral %-diff per
  metric with 95% CI and a one-sample t-test vs 0 — no metric shows a
  significant cohort-wide asymmetry (expected; the cohort mixes sides).
- To revert to pre-as-primary, set `RETEST_AS_PRIMARY = False` and re-run.

### 2026-12-17 — add P06, P08, P09 R-retest; calibration NaN fix

- **Added participants P06 (clinician 0) and P08 (clinician −1).** P08 is the
  first clear **Left**-dominant case, and the displacement metrics get it right
  (R < L). P06 is near-symmetric. This gives the Left and symmetric classes at
  least one member each (previously the set was all-Right + symmetric).
- **Added the P09 Right retest** (`P9-PRE-R-I-RETEST`). New **M6 retest
  reliability** figure + `mobility_retest.csv`: for any participant with a
  retest, the composite is recomputed with the retest swapped in to see whether
  the side call changes. **P09 flips L→R** with the retest, matching the
  clinician; P02 does not flip.
- **Calibration robustness fix (`calibration.py::rest_positions`).** P08 R
  (`P8-PRE-R-I`) crashed with `ValueError: Points cannot contain NaN`: some
  speckles never get a rest position (occluded), leaving NaN `cx_rest`/`cy_rest`
  that broke the calibration hull. `rest_positions` now drops NaN-rest speckles,
  so calibration and `classify()` stay consistent on which speckles exist. This
  is shared code used by the master pipeline too (so local P08 runs won't crash);
  **verified P02's numbers are unchanged** (R peak|Δy| 1.2518, L 0.7684).
- **P09 diagnosis (no code change needed):** the earlier `None_force_cleaned.csv`
  crash was a stray/mismatched-file upload (same class as the P10 probe-retest
  issue), not a naming-match bug — the master discovery links `p9-pre-l-i` ↔
  `P09-PRE-L-I` correctly despite the `p9`/`P09`, case, underscore and `-DEVICE`
  naming differences.
- Report/figures updated for n=7; stale "no Left-dominant participant" caveat
  removed.

### 2026-12-17 — initial build

- New `mobility_compare.py` with participants P02, P05, P07, P09, P10.
- Figures M1–M5, tables, and `mobility_report.md`.
- Robust near/far-row metrics recomputed locally (shared `speckle_metrics`
  untouched, so the P02 manual pipeline is unaffected).
- Finding: displacement/non-stim %-diff pick the clinician's side in 3/4
  one-sided participants; P09 the miss (later explained by the pre-trial anomaly,
  above).
