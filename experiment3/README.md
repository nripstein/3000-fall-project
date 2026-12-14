# Experiment 3: continuous prediction across a branch switch

Run from the project root using Python 3.12.7 and the Experiment 1
Python dependencies. The saved results and figure were regenerated with
this environment.

    python -m experiment3.run --pilot
    python -m experiment3.run

The runner reads the archived Experiment 1 minima and refined event members.
It uses the equal-weight and 80/20 switches at mu = 3, and the 99/1 target
at the same separation as a no-detection comparison. For the comparison,
the interpolation window is centered at alpha = 0.5 by design.

Outside the window the predictor interpolates the saved lowest fits linearly
in (mean, log standard deviation), separately on either side of each switch.
The symmetric path uses the positive reflected representative. Inside the
window a straight segment joins the two edge predictions in the same coordinates.
Full window widths range from 0.001 to 0.1.

At each evaluation order the reference is a Newton-polished fit seeded from
the archived winning branch. The runner checks curvature and stationarity.
The pointwise excess is alpha times the difference in Experiment 1's scaled
objective H, giving the paper's excess Renyi divergence. Zero is included
as its limiting endpoint. Outside-window interpolation error is included.
The CSV gives a trapezoidal uniform-order average and a sampled maximum,
with two mesh resolutions per setting. Each mesh resolves the bridge
independently of its width. Compare the two resolutions before reporting
precision. Results describe this predictor family relative to identified
minima and do not estimate the best possible continuous predictor.
