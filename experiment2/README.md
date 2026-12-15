# Experiment 2

## Reproduce the boundary refinement

Use Python 3.12 with the versions in `experiment1/requirements.txt`. The only
data inputs are `targets.csv`, `events.csv` and `event_members.csv` in
`experiment2/results/qualified/validated`. Run from the directory containing
`experiment1/` and `experiment2/`.

```sh
python -m pip install -r experiment1/requirements.txt
python -m experiment2.refine --figures-only
python -m unittest discover -s experiment2/tests
```

The first Python module command redraws the phase diagram and jump magnitudes
from the saved results in `experiment2/results/refined`. To repeat all 104
checks and create fresh tables and figures, choose an empty output directory.

```sh
OPENBLAS_NUM_THREADS=1 python -m experiment2.refine --jobs 4 --output experiment2/results/recheck
```

Use `--input DIRECTORY` for a different copy of the three validated tables.
The command expects the original Experiment 2 design, with at most one
detected exchange per target. It leaves the inputs untouched. An ambiguous
numerical check is recorded as `unresolved` in `audit.csv` and stops the export.

### Results

| Sample | Targets | Checked | Original detections | Combined detections |
| --- | ---: | ---: | ---: | ---: |
| Base grid | 2,550 | 10 | 1,519 | 1,524 |
| Original refinements | 459 | 88 | 233 | 283 |
| Supplemental weights | 6 | 6 | — | 1 |

The combined search finds 1,808 exchanges in 3,015 targets. On the base
grid, 1,026 targets have no detected exchange, including 783 bimodal targets.
At μ = 2.1 the upper bracket is [0.764, 0.765]. At μ = 3 it is
[0.866, 0.867]. The supplemental detection at μ = 5 and w = 0.941 has
critical order 0.0858442. The 201-order sweep alone missed that exchange.
All 48 changes in detection status are bracketed by sampled weights 0.001
apart. Each bracket compares two search outcomes. A finite search can miss
a lower branch or a crossing, so these results do not certify global
optimality or establish continuity.

### Method

1. At each separation with detected exchanges, `continuation.py` starts from
   the two outermost detections on each side. It extrapolates the midpoint
   and squared coordinate differences of the fits in (m, log s), together
   with the critical order. It solves the four stationarity equations and
   the equal-objective equation at steps of 0.00025 in weight. It also
   interpolates for sampled gaps between detections.
2. Every 0.001 in weight, the search checks a candidate with multistart
   optimization on both sides in order. It uses adaptive quadrature to
   refine the crossing and checks for lower competing fits. At the first
   failed continuation step it searches locally around the predicted
   order, clipped to [0, 1]. It re-solves competing stationary fits before
   removing numerical duplicates. The six weights outside the original
   sample also receive a separate sweep starting with 201 orders.
3. For each of the 56 additional exchanges, `direct_check.py` integrates the
   mixture and Gaussian densities directly over the real line. It checks
   the tie, reoptimizes both branches on either side, and requires positive
   Hessian eigenvalues, small gradients and opposite gap signs that clear
   estimated quadrature error. The largest absolute difference in H at a
   tie was below 1.7e-13. The smallest absolute flank difference exceeded
   1.3e-9.

### Files in `experiment2/results/refined`

- `summary.json` contains counts, Python and package versions, and SHA-256
  hashes of the inputs and numerical sources.
- `audit.csv` contains the 104 checks. The independent differences are H
  for the left-hand winner minus H for the right-hand winner at the tie
  and at the two orders `left` and `right` in `events.csv`. The direct Hessian
  and gradient use unscaled (m, log s). The probe curvature is scaled as
  in the original sweep.
- `targets.csv` records the sample in `panel`, the old classification in
  `previous_status` and the combined one in `status`. Original sweep and
  shifted-grid audit fields describe those earlier runs.
- `events.csv` and `event_members.csv` retain every archived row. New IDs
  end in `:weight`. Filter on `kind == "transition"` for the heatmaps.
  The 530 other local crossings do not count as changes of the lowest fit.
- `boundary_brackets.csv` uses all three samples. Only the base grid
  determines cell colours in `figures/figure2_phase_diagram.pdf` and
  `figures/figure3_jump_magnitudes.pdf` (Figures 2 and 6 in the paper).

## Original sweep and shifted-grid audit

Run from the project root with the Experiment 1 Python environment.

```sh
OPENBLAS_NUM_THREADS=1 python -m experiment2.run pilot --output experiment2/results/qualified --jobs 8
OPENBLAS_NUM_THREADS=1 python -m experiment2.archive_check experiment2/results/qualified/archive_crossing_check.csv --jobs 8
OPENBLAS_NUM_THREADS=1 python -m experiment2.run full --output experiment2/results/qualified --jobs 8
```

The sweep commands read Experiment 1's full-run archive. Each stage checkpoints
finished targets in JSON. Use the same output directory to resume an
interrupted run with the same numerical sources and archive checksums.
Use `--output DIRECTORY` for a separate run. Use one coordinator per
output directory.

The pilot compares screening and verification at different order
resolutions. Its report is `qualification.json`. The full sweep writes
targets, minima, transitions, coexistence fits, unresolved intervals,
branch ranges, sampled branch gaps near the boundary, and refined brackets as CSV files. The figure exports use
the earliest verified event for heatmap colour and mark targets with
multiple events. All events remain in the tables. The phase diagram
overlays the analytic modality boundary and the resolved numerical
weight brackets. Boundary diagnostics and selected unresolved paths
are saved separately.

The target status describes detection at the recorded search resolution.
An empty unresolved table does not establish completeness of the search.

For the completed run, apply the independent audit and export the audited
tables and figures to the validated subdirectory.

```sh
run_dir=experiment2/results/qualified
OPENBLAS_NUM_THREADS=1 python -m experiment2.boundary_audit "$run_dir" --jobs 10
python -m experiment2.finalize "$run_dir"
python -m experiment2.landscapes "$run_dir/validated"
```

The qualified sweep tables retain the initial classifications. The validated
tables record subsequent changes and identify the source of each event. The
initial ambiguous path plots document why extra order refinement was needed.
