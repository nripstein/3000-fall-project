# STA3000 fall project

Numerical experiments for Gaussian variational approximations to two-component
Gaussian mixtures under Renyi divergence.

| Experiment | Contents | Main figure |
| --- | --- | --- |
| [1](experiment1/README.md) | Solution paths and branch switches for 66 targets | [Solution paths](experiment1/results/full/figures/figure1_paths_global_local.pdf) |
| [2](experiment2/README.md) | Discontinuity regimes for 2,550 base targets and 459 refinements | [Phase diagram](experiment2/results/qualified/validated/figures/figure2_phase_diagram.pdf) |
| [3](experiment3/README.md) | Average and sampled maximum amortization gaps for continuous interpolants | [Amortization gap](output/pdf/figure4_amortization_gap.pdf) |

## Reproduce figures from saved results

Set up Python with the versions in [experiment1/requirements.txt](experiment1/requirements.txt).
From the repository root, run:

```sh
python -m pip install -r experiment1/requirements.txt
python -m experiment1.run plot --run experiment1/results/full --figure1-only
python -m experiment1.appendix
python -m experiment2.landscapes experiment2/results/qualified/validated
python -m experiment3.plot
```

The Experiment 2 phase and jump-magnitude figures are included in the
validated figure directory. Full-sweep and audit commands are in the
Experiment 2 README. Use a fresh output directory when starting a new
sweep. Per-target checkpoints from the original runs are excluded.

## Saved data

Experiment 1 includes the aggregate tables for all 66 targets. Experiment 2
includes the final target classifications, transition estimates, audit
diagnostics, and the verified sweep minima in compressed CSV format.
See the validated provenance file for supplemental audit fits and the
source of each event. Experiment 3 includes the pilot and full summaries.
A target with no detected switch may have a switch below the search resolution.
