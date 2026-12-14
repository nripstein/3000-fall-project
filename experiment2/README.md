# Experiment 2

Run from the project root with the Experiment 1 Python environment.

```sh
OPENBLAS_NUM_THREADS=1 python -m experiment2.run pilot --output experiment2/results/qualified --jobs 8
OPENBLAS_NUM_THREADS=1 python -m experiment2.archive_check experiment2/results/qualified/archive_crossing_check.csv --jobs 8
OPENBLAS_NUM_THREADS=1 python -m experiment2.run full --output experiment2/results/qualified --jobs 8
```

Both commands read Experiment 1's full-run archive. Each stage checkpoints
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
