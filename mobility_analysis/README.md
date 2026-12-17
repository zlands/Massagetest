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

For every participant it loads the instrument-delivered **pre** Right and Left
speckle trials, computes the trial-local speckle metric set
(`speckle_only.speckle_metrics`), and forms the bilateral %-diff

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
| `figures/M6_retest_reliability.png` | pre vs retest side call (P02, P09) |
| `tables/mobility_metrics_long.csv` | one row per participant×metric (R, L, pct, aligned) |
| `tables/mobility_pct_matrix.csv` | participant × metric %-diff + clinician + composite |
| `tables/mobility_alignment.csv` | per-metric ρ, r, side-agreement vs clinician |
| `tables/mobility_voting.csv` | k-of-N sign votes per participant |
| `tables/mobility_retest.csv` | pre vs retest composite + whether the call flips |
| `mobility_report.md` | narrative findings |

## Key findings (current roster, n=7)

- Among the participants the clinician judged clearly one-sided, the composite
  picks the correct more-mobile side for **4/5**; **non-stim |Δy|** and
  **near-row |Δy|** are the best single measures (ρ≈0.6–0.7, side-agreement 4/5).
  Transmission-geometry metrics (λ, near:far, decay slope, reach) do not track
  the clinician.
- **P09 pre vs retest:** the pre Right trial reads *Left*-dominant (disagreeing
  with the clinician's +2), but the **retest Right exceeds Left and agrees**.
  The pre Right trial looks anomalous — see M6 and the retest table. Primary
  analysis still uses the pre trial; consider the retest (or mean of repeats)
  for P09.
- Correlations are not significant at this n; the ranking leads on robust
  side-agreement, not ρ/r.

---

## Change log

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
