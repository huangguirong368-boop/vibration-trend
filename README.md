# Vibration Trend Classification and Onset Estimation

Entry for the [make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) — classify an irregularly sampled vibration series as `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and estimate the onset time of a change.

## How it works

`main.py` (Python 3.13, standard library only) works in log space with robust statistics:

1. Detects low inactive (floor) readings and excludes them from active counts.
2. Removes isolated sensor glitches.
3. Applies the insufficient-data rules (too few active readings / too short an active span).
4. Excludes short restart transients and brief operating-level excursions from the changepoint fit.
5. Takes the lowest sustained level as the baseline (all changes are upward).
6. A tail-only departure of 2–5 readings inside 7 days is insufficient data (rule C).
7. A mid-series bump that recovers is a spike (checked before the upward-change branch).
8. A flat-then-linear changepoint fit locates an upward change; the post-change slope separates a flat plateau (step) from a still-rising trend (sustained rise). A rise's onset is the first sustained crossing of the baseline band.

## Run

The grader runs `python3 -P -s main.py` with `MAKEFUN_INPUT_DIR` (default `/input`) containing one `.in` file (JSON lines: `timestamps`, `values`) and writes the matching `.out` file (JSON lines: `label`, `onset_time`) to `MAKEFUN_OUTPUT_DIR` (default `/output`). Deterministic, no network.

## Self-test

8/8 development cases pass against the official checker (onset errors ≤ 0.9 days); 112/140 on a synthetic stress suite written from the competition rules.
