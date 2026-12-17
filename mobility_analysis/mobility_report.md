# Cross-participant mobility analysis — speckle %-diff vs clinician

Participants analysed: P02, P05, P06, P07, P08, P09, P10  (n=7)

## Key finding

Among the 5 participants the clinician judged clearly one-sided,
the speckle composite picks the correct more-mobile side for
**4/5** (P02, P05, P07, P08).
The disagreement on the PRE trial
is **P09** —
there every displacement metric says the *opposite* side moved more than
the clinician scored. For **P09** the Right **retest resolves this**: the retest side exceeds the other and agrees with the clinician, so the pre trial is likely anomalous (see the retest section / M6), not a true clinician-vs-speckle mismatch.
The single measures that most often pick the clinician's side are
**non-stim |Δy|, near-row |Δy|, peak|Δy| all**;
transmission-geometry measures (λ, near:far, decay slope, reach) do **not**
track the clinician at this n. Linear/rank correlations are reported but are
not significant with n=7.

## Which side is more mobile (composite index vs clinician)

| participant | composite mobility %-diff | speckle call | clinician | agree |
|---|---|---|---|---|
| P08 | -2% | L | -1 (L) | ✓ |
| P06 | -18% | L | +0 (sym) | ✗ |
| P10 | +8% | R | +0 (sym) | ✓ |
| P07 | +5% | R | +1 (R) | ✓ |
| P02 | +27% | R | +2 (R) | ✓ |
| P05 | +12% | R | +2 (R) | ✓ |
| P09 | -8% | L | +2 (R) | ✗ |

Composite side-agreement (one-sided participants): **4/5**; clinician-symmetric participants scored separately.

## Metrics most aligned with clinician judgement

Ranked by **side-agreement** (how often the metric's mobility-aligned %-diff picks the clinician's more-mobile side) — the robust measure at this n. Spearman ρ / Pearson r are shown but are not significant here.

| metric | group | dir | sign agree | Spearman ρ (p) | Pearson r (p) |
|---|---|---|---|---|---|
| non-stim peak |Δy| | crosstalk | + | 4/5 | +0.69 (0.08) | +0.70 (0.08) |
| near-row peak |Δy| | displacement | + | 4/5 | +0.62 (0.14) | +0.71 (0.07) |
| peak |Δy| overall | displacement | + | 4/5 | +0.43 (0.34) | +0.53 (0.22) |
| far-row peak |Δy| | displacement | + | 4/5 | +0.32 (0.49) | +0.46 (0.30) |
| peak |Δy| tier1 | displacement | + | 3/5 | +0.45 (0.31) | +0.38 (0.41) |
| peak disp magnitude | displacement | + | 3/5 | +0.37 (0.41) | +0.52 (0.23) |
| reach @peak (mm) | transmission | + | 3/5 | -0.09 (0.84) | +0.04 (0.93) |
| transmission λ (mm) | transmission | + | 2/5 | -0.43 (0.34) | -0.27 (0.55) |
| near:far ratio | transmission | − | 2/5 | +0.37 (0.41) | +0.13 (0.79) |
| thumb chord (mm) | stimulus | + | 2/5 | -0.06 (0.90) | -0.07 (0.89) |
| |y-decay slope| | transmission | − | 1/5 | +0.62 (0.14) | +0.68 (0.09) |
| **composite_mobility** | composite | + | 4/5 | +0.45 (0.31) | +0.46 (0.30) |

## Classification framework (pilot)

The framework is built to scale as participants are added; with the current
small sample (Right-dominant majority, one clear Left = P08, symmetric
P06/P10) the thresholds below are **illustrative of method, not validated
decision rules**.

1. **Per-metric threshold (1-D).** For each metric take the mobility-aligned
   %-diff (direction d applied) and classify side by sign with a dead-band
   (|%-diff| < 12% → symmetric). The best single metric here is
   **non-stim |Δy|**.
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
| P09 | +2 | 0/5/1 | L | ✗ |
| P10 | +0 | 1/1/4 | sym | ✓ |

## Retest reliability (pre vs retest)

Primary analysis uses the PRE trial per side. Where a retest exists, the composite is recomputed with the retest swapped in to test whether a repeat pull changes the side call.

| participant | side | clinician | composite pre | composite retest | pre call | retest call | flips |
|---|---|---|---|---|---|---|---|
| P02 | R | +2 | +27% | +6% | R | R | no |
| P09 | R | +2 | -8% | +8% | L | R | **yes** |

**P09** change side when the retest is used. For P09 the pre Right trial has a low peak |Δy| (below the Left side), but the retest Right exceeds Left — consistent with the clinician's Right call. The pre Right trial looks anomalous; flag it for QC and consider using the retest (or the mean of repeats) for that participant.


## Caveats & next steps

- n is still small, though the set is no longer all-Right: P08 is a
  Left-dominant case (clinician −1) and P06/P10 are symmetric (0), so the
  Left and symmetric classes now have at least one member each. P03 (−2) is
  still missing. Correlation p-values and the thresholds remain provisional.
- Primary metrics are instrument-delivered PRE trials; the retest section
  above is a within-side reliability check, not part of the primary ranking.
- As the roster grows, re-run this module: it recomputes correlations,
  re-ranks metrics, and refits the threshold / 2-D / voting rules automatically.

