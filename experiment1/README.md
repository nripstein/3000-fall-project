# STA3000 Experiment 1

Use Python 3.12 and install the versions in `requirements.txt`. Run commands from
the project root.

```sh
python -m experiment1.run validate
python -m experiment1.run solve --jobs 4
python -m experiment1.run solve --config experiment1/configs/primary.json --run experiment1/results/primary --jobs 2
python -m experiment1.run solve --config experiment1/configs/primary_dense.json --run experiment1/results/primary_dense --jobs 2
python -m experiment1.run solve --config experiment1/configs/full.json --run experiment1/results/full --jobs 8
python -m experiment1.run plot --run experiment1/results/full
```

The default run directory is `experiment1/results/pilot`. Use a distinct directory
for each configuration and source revision. Repeating a solve with identical
inputs resumes from completed targets. A target writes its completion marker
after its tables are written. Use one solve process per output directory.
`analyze --run <directory>` rebuilds summary tables from completed targets.
`plot --run <directory>` reads those tables and caches the contour surfaces.
Add `--figure1-only` to export the global-only and global/local versions of
Figure 1 as PDF and 600-dpi PNG using the archived minima and coexistence tables.

The production evaluator uses split Gauss–Legendre panels around the Gaussian
peaks and mixture crossover. Increasing the node budget increases polynomial
quadrature order per panel. Independent adaptive Gauss–Kronrod integrates the
tails to infinity and verifies the reported crossings. An optional Gauss–Hermite
implementation is available for diagnostics. Wide Gaussians at large separation
can require many Hermite nodes to resolve the mixture crossover. The
gradient and Hessian differentiate the continuous integral analytically.

`minima.csv` has one row per accepted local minimum and order. Branch and
symmetry IDs are local to a target. The `best` flag includes numerical ties.
Signed means retain all reflected solutions. At order zero the rescaled
objective is forward KL and the unscaled objective is blank.
`events.csv` has crossings, jumps, brackets and numerical errors.
`event_members.csv` links the competing fits to each crossing.
`coverage.csv` records evaluated orders, refinement reasons and search bounds.
`targets.csv` and `unresolved.csv` summarize the transition counts and unresolved
intervals. Each target directory also retains compressed optimizer attempts.
`validation.csv` records independent checks at sampled stationary points.
The manifest records configuration, package versions and a source hash.

The minimum labels refer to the lowest identified local minima under the stated
search coverage. A finite grid can miss a narrow basin or order interval.
The uncertainty columns quantify numerical resolution of the identified
crossing. For symmetric targets the mean jump is measured in absolute mean.
