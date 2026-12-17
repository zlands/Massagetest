# Cross-participant mobility analysis — speckle %-diff vs clinician

Participants analysed: P02, P05, P07, P09, P10  (n=5)

## Key finding

Among the 4 participants the clinician judged clearly one-sided,
the speckle composite picks the correct more-mobile side for
**3/4** (P02, P05, P07).
The disagreement is **P09** — every displacement
metric there says the *opposite* side moved more than the clinician scored,
so it is a consistent dissociation worth checking (side labelling, trial
quality, or a genuine clinician-vs-speckle mismatch), not metric noise.
The single measures that most often pick the clinician's side are
**peak|Δy| all, peak|Δy| T1, near-row |Δy|**;
transmission-geometry measures (λ, near:far, decay slope, reach) do **not**
track the clinician at this n. Linear/rank correlations are reported but are
not significant with n=5.

## Which side is more mobile (composite index vs clinician)

| participant | composite mobility %-diff | speckle call | clinician | agree |
|---|---|---|---|---|
| P10 | +8% | R | +0 (sym) | ✓ |
| P07 | +5% | R | +1 (R) | ✓ |
| P05 | +12% | R | +2 (R) | ✓ |
| P02 | +27% | R | +2 (R) | ✓ |
| P09 | -8% | L | +2 (R) | ✗ |

Composite side-agreement (one-sided participants): **3/4**; clinician-symmetric participants scored separately.

## Metrics most aligned with clinician judgement

Ranked by **side-agreement** (how often the metric's mobility-aligned %-diff picks the clinician's more-mobile side) — the robust measure at this n. Spearman ρ / Pearson r are shown but are not significant here.

| metric | group | dir | sign agree | Spearman ρ (p) | Pearson r (p) |
|---|---|---|---|---|---|
| peak |Δy| overall | displacement | + | 3/4 | +0.34 (0.58) | +0.14 (0.82) |
| peak |Δy| tier1 | displacement | + | 3/4 | +0.34 (0.58) | +0.26 (0.67) |
| near-row peak |Δy| | displacement | + | 3/4 | +0.34 (0.58) | +0.52 (0.37) |
| non-stim peak |Δy| | crosstalk | + | 3/4 | +0.34 (0.58) | +0.35 (0.56) |
| far-row peak |Δy| | displacement | + | 3/4 | -0.11 (0.86) | +0.07 (0.91) |
| near:far ratio | transmission | − | 2/4 | +0.67 (0.22) | +0.68 (0.20) |
| transmission λ (mm) | transmission | + | 2/4 | -0.67 (0.22) | -0.72 (0.17) |
| peak disp magnitude | displacement | + | 2/4 | +0.22 (0.72) | +0.20 (0.74) |
| reach @peak (mm) | transmission | + | 2/4 | -0.22 (0.72) | -0.22 (0.72) |
| thumb chord (mm) | stimulus | + | 2/4 | -0.11 (0.86) | +0.03 (0.96) |
| |y-decay slope| | transmission | − | 1/4 | +0.34 (0.58) | +0.44 (0.46) |
| **composite_mobility** | composite | + | 3/4 | +0.22 (0.72) | +0.10 (0.87) |

## Classification framework (pilot)

The framework is built to scale as participants are added; with the current
small, sign-imbalanced sample (most participants scored Right-mobile, one
symmetric, none Left in this set) the thresholds below are **illustrative of
method, not validated decision rules**.

1. **Per-metric threshold (1-D).** For each metric take the mobility-aligned
   %-diff (direction d applied) and classify side by sign with a dead-band
   (|%-diff| < 12% → symmetric). The best single metric here is
   **peak|Δy| all**.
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
| P05 | +2 | 5/0/1 | R | ✓ |
| P07 | +1 | 1/0/5 | sym | ✗ |
| P09 | +2 | 0/4/2 | L | ✗ |
| P10 | +0 | 2/1/3 | sym | ✓ |

## Caveats & next steps

- n is small and the clinician labels in this set are sign-imbalanced
  (no Left-dominant participant yet, e.g. P03/P08), so correlation p-values
  and any threshold are provisional. Add participants to populate the
  Left and symmetric classes.
- Metrics are instrument-delivered PRE trials only; the same %-diff machinery
  applies to retest/manual trials if a within-side reliability check is wanted.
- As the roster grows, re-run this module: it recomputes correlations,
  re-ranks metrics, and refits the threshold / 2-D / voting rules automatically.

