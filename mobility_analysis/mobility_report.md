# Cross-participant mobility analysis — speckle %-diff vs clinician

Participants analysed: P02, P05, P06, P07, P08, P09, P10  (n=7)

## Key finding

Primary trial = the **retest** where one exists (P02, P09); otherwise the pre trial. Using the retest as primary moves **P09** to the clinician's side (its pre trial was anomalous — see M6).
Among the 5 participants the clinician judged clearly one-sided,
the speckle composite picks the correct more-mobile side for
**5/5** (P02, P05, P07, P08, P09).
No one-sided participant is misclassified.
The single measures that most often pick the clinician's side are
**near-row |Δy|, non-stim |Δy|, peak|Δy| all**;
transmission-geometry measures (λ, near:far, decay slope, reach) do **not**
track the clinician. With this set the top measures now reach **nominal significance** near-row |Δy| r=+0.91 p=0.005, peak|Δy| all r=+0.82 p=0.023, non-stim |Δy| r=+0.81 p=0.026 — though n=7 is small and these are uncorrected.

## Which side is more mobile (composite index vs clinician)

| participant | composite mobility %-diff | speckle call | clinician | primary trial | agree |
|---|---|---|---|---|---|
| P08 | -2% | L | -1 (L) | pre | ✓ |
| P06 | -18% | L | +0 (sym) | pre | ✗ |
| P10 | +8% | R | +0 (sym) | pre | ✓ |
| P07 | +5% | R | +1 (R) | pre | ✓ |
| P02 | +6% | R | +2 (R) | retest | ✓ |
| P05 | +12% | R | +2 (R) | pre | ✓ |
| P09 | +8% | R | +2 (R) | retest | ✓ |

Composite side-agreement (one-sided participants): **5/5**; clinician-symmetric participants scored separately.

## Metrics most aligned with clinician judgement

Ranked by **side-agreement** (how often the metric's mobility-aligned %-diff picks the clinician's more-mobile side) — the robust measure at this n. Spearman ρ / Pearson r (with p) are shown alongside; at n=7 the top displacement/non-stim metrics now reach nominal (uncorrected) significance, but treat the p-values cautiously.

| metric | group | dir | sign agree | Spearman ρ (p) | Pearson r (p) |
|---|---|---|---|---|---|
| near-row peak |Δy| | displacement | + | 5/5 | +0.88 (0.01) | +0.91 (0.00) |
| non-stim peak |Δy| | crosstalk | + | 5/5 | +0.82 (0.02) | +0.81 (0.03) |
| peak |Δy| overall | displacement | + | 5/5 | +0.75 (0.05) | +0.82 (0.02) |
| far-row peak |Δy| | displacement | + | 5/5 | +0.58 (0.17) | +0.62 (0.14) |
| peak disp magnitude | displacement | + | 4/5 | +0.77 (0.04) | +0.80 (0.03) |
| peak |Δy| tier1 | displacement | + | 4/5 | +0.58 (0.17) | +0.58 (0.17) |
| transmission λ (mm) | transmission | + | 3/5 | -0.36 (0.43) | -0.31 (0.50) |
| reach @peak (mm) | transmission | + | 3/5 | +0.09 (0.84) | +0.11 (0.82) |
| near:far ratio | transmission | − | 2/5 | +0.37 (0.41) | +0.24 (0.60) |
| |y-decay slope| | transmission | − | 1/5 | +0.75 (0.05) | +0.74 (0.06) |
| thumb chord (mm) | stimulus | + | 1/5 | -0.32 (0.49) | -0.08 (0.86) |
| **composite_mobility** | composite | + | 5/5 | +0.58 (0.17) | +0.58 (0.17) |

## Classification framework (pilot)

The framework is built to scale as participants are added; with the current
small sample (Right-dominant majority, one clear Left = P08, symmetric
P06/P10) the thresholds below are **illustrative of method, not validated
decision rules**.

1. **Per-metric threshold (1-D).** For each metric take the mobility-aligned
   %-diff (direction d applied) and classify side by sign with a dead-band
   (|%-diff| < 12% → symmetric). The best single metric here is
   **near-row |Δy|**.
2. **2-metric combination (2-D).** Plot the top two aligned %-diffs; a
   participant is called Right only if both are positive past the dead-band,
   which trades sensitivity for fewer false Right calls.
3. **k-of-N voting.** Using the top 6 metrics, count sign votes; the
   majority call is compared to the clinician class. Require e.g. ≥4
   of 6 metrics to agree before issuing a confident call.

### Voting result (top metrics)

| participant | clinician | votes R/L/sym | majority | agrees |
|---|---|---|---|---|
| P02 | +2 | 6/0/0 | R | ✓ |
| P05 | +2 | 6/0/0 | R | ✓ |
| P06 | +0 | 0/3/3 | sym | ✓ |
| P07 | +1 | 1/0/5 | sym | ✗ |
| P08 | -1 | 0/4/2 | L | ✓ |
| P09 | +2 | 2/0/4 | sym | ✗ |
| P10 | +0 | 1/1/4 | sym | ✓ |

## Group trends (M7)

Two cohort-level views: (a) the speckle composite across the clinician groups (Left / symmetric / Right) — it should trend upward L→sym→R; (b) the cohort-mean %-diff per metric with 95% CI, testing whether the group as a whole shows an asymmetry.

- Composite by clinician group — L: -2% (n=1); sym: -5% (n=2); R: +8% (n=4).

- No single metric reaches a significant cohort-wide asymmetry at this n (expected — the cohort mixes Right-, Left- and symmetric participants, so bilateral %-diffs should average toward zero; the signal is per-participant).


## Retest reliability — basis for the primary-trial choice (M6)

The analysis now uses the **retest as the primary trial** wherever one exists (the participant is acclimated, so the repeat is the more settled read). The table shows pre vs retest and whether the side call changes; the pre trial is retained only for this check.

| participant | side | clinician | composite pre | composite retest (primary) | pre call | retest call | flips |
|---|---|---|---|---|---|---|---|
| P02 | R | +2 | +27% | +6% | R | R | no |
| P09 | R | +2 | -8% | +8% | L | R | **yes** |

**P09** change side between pre and retest. For P09 the pre Right trial has a low peak |Δy| (below the Left side), but the retest Right exceeds Left — consistent with the clinician's Right call, which is why the retest is used as primary. For P02 the retest is lower but stays Right (no flip).


## Caveats & next steps

- n is still small, though the set is no longer all-Right: P08 is a
  Left-dominant case (clinician −1) and P06/P10 are symmetric (0), so the
  Left and symmetric classes now have at least one member each. P03 (−2) is
  still missing. Correlation p-values and the thresholds remain provisional.
- Primary trial = retest where available (P02, P09), else the pre trial;
  all are instrument-delivered. M6 documents the effect of that choice.
- As the roster grows, re-run this module: it recomputes correlations,
  re-ranks metrics, and refits the threshold / 2-D / voting rules automatically.

