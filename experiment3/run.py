"""Measure excess Renyi divergence for continuous predictors built from saved fits."""

import argparse
import csv
from pathlib import Path

import numpy as np

from experiment1.src.objective import Target, evaluate

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiment1/results/full"
TARGETS = ("w50_mu3", "w80_mu3", "w99_mu3")
WIDTHS = (0.1, 0.05, 0.02, 0.01, 0.005, 0.001)


def records(name):
    with (ARCHIVE / name).open() as stream:
        return [row for row in csv.DictReader(stream) if row["target"] in TARGETS]


def path(rows, symmetric):
    points = {}
    for row in rows:
        mean = float(row["m"])
        points[float(row["alpha"])] = (
            abs(mean) if symmetric else mean, np.log(float(row["s"]))
        )
    orders = sorted(points)
    values = np.array([points[a] for a in orders])

    def at(alpha):
        if not orders[0] <= alpha <= orders[-1]:
            raise ValueError("Missing archived branch support")
        return np.array([np.interp(alpha, orders, column) for column in values.T])

    return at


def reference(target, alpha, seed):
    theta = seed.copy()
    for _ in range(8):
        fit = evaluate(target, alpha, theta, nodes=192)
        if np.linalg.eigvalsh(fit.hessian)[0] <= 0:
            raise ArithmeticError("Reference lost positive curvature")
        if np.linalg.norm(fit.gradient) < 1e-9:
            return fit.value
        theta -= np.linalg.solve(fit.hessian, fit.gradient)
    raise ArithmeticError("Reference polish failed")


def gap_curve(target, center, width, left, right, intervals):
    lo, hi = center - width / 2, center + width / 2
    start, end = left(lo), right(hi)
    # Include the window edges and center even for the narrowest bridge.
    orders = np.unique(np.concatenate([
        np.linspace(0, lo, intervals + 1), np.linspace(lo, hi, intervals + 1),
        [center], np.linspace(hi, 1, intervals + 1)
    ]))
    gaps = []
    for alpha in orders:
        seed = (left if alpha <= center else right)(alpha)
        best = reference(target, alpha, seed)
        prediction = seed
        if lo < alpha < hi:
            prediction = start + ((alpha - lo) / width) * (end - start)
        value = evaluate(target, alpha, prediction, nodes=192, hessian=False).value
        gap = alpha * (value - best)
        if gap < -1e-10:
            raise ArithmeticError("Predictor beats archived reference")
        gaps.append(gap)
    return orders, np.asarray(gaps)


def measure(target, center, width, left, right, intervals):
    orders, gaps = gap_curve(target, center, width, left, right, intervals)
    peak = np.argmax(gaps)
    mean_gap = np.dot(np.diff(orders), (gaps[1:] + gaps[:-1]) / 2)
    return mean_gap, gaps[peak], orders[peak]


def switching_paths(rows, event, symmetric):
    center, = {float(r["alpha"]) for r in event}
    left = path([r for r in rows if float(r["alpha"]) < center] +
                [r for r in event if r["order_left"] == "True"], symmetric)
    right = path([r for r in rows if float(r["alpha"]) > center] +
                 [r for r in event if r["order_right"] == "True"], symmetric)
    return center, left, right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    minima = records("minima.csv")
    members = records("event_members.csv")
    output = []
    for name in TARGETS:
        rows = [r for r in minima if r["target"] == name and r["best"] == "True"]
        target = Target(float(rows[0]["w"]), float(rows[0]["mu"]))
        event = [r for r in members if r["target"] == name]
        if name == "w99_mu3":
            if event:
                raise ValueError("Unexpected control event")
            center = 0.5
            left = right = path(rows, False)
        else:
            center, left, right = switching_paths(rows, event, target.w == 0.5)
        for width in ((0.05, 0.005) if args.pilot else WIDTHS):
            for intervals in ((32, 64) if args.pilot else (256, 512)):
                mean, peak, order = measure(target, center, width, left, right, intervals)
                output.append(dict(target=name, center=center, width=width, intervals=intervals,
                                   uniform_mean_gap=mean, sampled_max_gap=peak, peak_alpha=order))
    folder = ROOT / "experiment3/results"
    folder.mkdir(exist_ok=True)
    with (folder / ("pilot.csv" if args.pilot else "full.csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
