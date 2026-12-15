# STA3000 fall project

Numerical experiments for Gaussian variational approximations to two-component
Gaussian mixtures under Renyi divergence.

| Experiment | Contents | Main figure |
| --- | --- | --- |
| [1](experiment1/README.md) | Solution paths and branch switches for 66 targets | [Solution paths](experiment1/results/full/figures/figure1_paths_global_local.pdf) |
| [2](experiment2/README.md) | Discontinuity regimes for 2,550 base targets, 459 refinements and 6 additional boundary targets | [Phase diagram](experiment2/results/refined/figures/figure2_phase_diagram.pdf) |
| [3](experiment3/README.md) | Average and sampled maximum amortization gaps for continuous interpolants | [Amortization gap](output/pdf/figure4_amortization_gap.pdf) |

## Reproduce figures from saved results

Set up Python with the versions in [experiment1/requirements.txt](experiment1/requirements.txt).
Run these commands from the repository root.

```sh
python -m pip install -r experiment1/requirements.txt
python -m experiment1.run plot --run experiment1/results/full --figure1-only
python -m experiment1.appendix
python -m experiment2.refine --figures-only
python -m experiment2.landscapes experiment2/results/qualified/validated
python -m experiment3.plot
```

The [Experiment 2 instructions](experiment2/README.md) cover the original sweep
and the follow-up search in mixture weight. The latter produces the
[phase diagram](experiment2/results/refined/figures/figure2_phase_diagram.pdf)
and [jump magnitudes](experiment2/results/refined/figures/figure3_jump_magnitudes.pdf)
using three archived CSVs. Per-target checkpoints from the original runs are excluded.

## Saved data

Experiment 1 includes the aggregate tables for all 66 targets. Experiment 2
includes the final target classifications, transition estimates, audit
diagnostics, and the verified sweep minima in compressed CSV format.
The original results remain under `qualified/validated`. See the
[follow-up results](experiment2/results/refined/summary.json) for separate counts
on each grid and the [audit table](experiment2/results/refined/audit.csv) for all
104 targeted checks. Experiment 3 includes the pilot and full summaries.
A target with no detected switch may have a switch below the search resolution.
