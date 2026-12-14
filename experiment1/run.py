"""Command line driver. Run from the project root with python -m experiment1.run."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import platform
import sys
import time
import unittest

import numpy as np
import scipy

from .src.objective import Target, evaluate
from .src.scan import Scan
from .src.search import scale_vector

HERE = Path(__file__).resolve().parent


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def target_name(w, mu):
    return f"w{round(w * 100):02d}_mu{mu:g}"


def solve_target(directory, config, w, mu):
    start = time.monotonic()
    target = Target(w, mu)
    label = target_name(w, mu)
    folder = directory / "targets" / label
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "coverage.json"
    if done.is_file():
        return label, "already complete"
    scan = Scan(target, config["nodes"], config.get("expanded", False))
    scan.sweep(np.linspace(0, 1, config["orders"]), config["audit_stride"], config["refinement_depth"])
    events = scan.events()
    common = dict(w=w, mu=mu, target=label)
    minima = []
    selected_checks = []
    for cell_index, (alpha, entries) in enumerate(sorted(scan.cells.items())):
        upper = min((p.value + p.error for p in entries), default=np.inf)
        for i, p in enumerate(entries):
            p.minimum_id = f"{label}:{cell_index}:{i}"
            if (config["orders"] <= 21 or scan.reasons[alpha] in ("coexistence", "crossing_side")
                    or (scan.audits.get(alpha) and cell_index % 3 == 0)):
                independent = evaluate(target, alpha, p.theta, adaptive=True)
                delta = 2e-5
                dx = np.array([delta, 0.])
                dd = (evaluate(target, alpha, p.theta + dx, adaptive=True).gradient[0] -
                      evaluate(target, alpha, p.theta - dx, adaptive=True).gradient[0]) / (2 * delta)
                discrepancy = abs(p.value-independent.value)
                selected_checks.append(dict(**common, alpha=alpha, minimum_id=p.minimum_id,
                                            adaptive_h=independent.value, objective_disagreement=discrepancy,
                                            adaptive_error=independent.error,
                                            finite_difference_curvature_residual=dd*p.s**2 - 1,
                                            adaptive_gradient_norm=np.linalg.norm(
                                                independent.gradient*scale_vector(target))))
                if discrepancy > max(1e-9, p.error + independent.error) or abs(dd*p.s**2-1) > 2e-5:
                    scan.issues.append(dict(left=alpha, right=alpha, reason="Independent stationary point audit"))
            minima.append(dict(**common, alpha=alpha, source=scan.reasons[alpha], minimum_id=p.minimum_id,
                               branch=p.branch, symmetry_class=p.symmetry, m=p.m, s=p.s,
                               log_s=p.theta[1], h=p.value, f=alpha*p.value if alpha else None,
                               best=p.value-p.error <= upper, error=p.error,
                               gradient=p.gradient, eig_low=p.eig_low, eig_high=p.eig_high,
                               curvature_residual=p.curvature_residual, parameter_error=p.parameter_error,
                               node_budget=p.nodes, supporting_starts=p.supports))

    attempts = []
    for attempt in scan.attempts:
        candidate = attempt.pop("candidate")
        attempts.append(dict(**common, **attempt,
                             minimum_id=getattr(candidate, "minimum_id", None)))
    transitions, members = [], []
    for index, event in enumerate(events):
        event_id = f"{label}:{index}"
        for member in event.pop("members"):
            members.append(dict(**common, event_id=event_id, alpha=event["alpha"],
                                f=event["alpha"] * member["h"], **member))
        transitions.append(dict(**common, event_id=event_id, **event))
    coverage = scan.coverage(events)
    coverage.update(common, elapsed_seconds=time.monotonic()-start,
                    optimizer_evaluations=sum(row["evaluations"] for row in attempts))
    coverage["base_count"] = sum(row["source"] == "base" for row in coverage["cells"])
    layouts = {"minima.csv": minima, "attempts.csv.gz": attempts, "events.csv": transitions,
               "event_members.csv": members, "validation.csv": selected_checks}
    for name, rows in layouts.items():
        write_rows(folder / name, rows, EMPTY_FIELDS.get(name, ()))
    atomic_json(done, coverage)
    return label, coverage["status"]


EMPTY_FIELDS = {
    "events.csv": ("w", "mu", "target", "event_id", "alpha", "kind", "left", "right",
                   "gap_left", "gap_right", "residual", "gap_error", "quadrature_shift", "alpha_error",
                   "jump_m", "jump_s", "abs_jump_m", "abs_jump_s", "third_branch_best"),
    "event_members.csv": ("w", "mu", "target", "event_id", "alpha", "f", "m", "s", "h",
                          "parameter_error", "error", "order_left", "order_right", "branch"),
    "validation.csv": ("w", "mu", "target", "alpha", "minimum_id", "adaptive_h",
                       "objective_disagreement", "adaptive_error", "finite_difference_curvature_residual",
                       "adaptive_gradient_norm"),
}


def write_rows(path, rows, fallback=()):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else fallback)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def analyze(directory):
    coverages = [json.loads(path.read_text()) for path in sorted(directory.glob("targets/*/coverage.json"))]
    if not coverages:
        raise SystemExit("No completed targets")
    manifests = json.loads((directory / "manifest.json").read_text())
    fields = ["w", "mu", "target"]
    write_rows(directory / "coverage.csv",
               [dict(**{key: coverage[key] for key in fields}, **cell)
                for coverage in coverages for cell in coverage["cells"]])
    write_rows(directory / "targets.csv",
               [{key: value for key, value in coverage.items() if key not in {"cells", "issues"}}
                for coverage in coverages])
    write_rows(directory / "unresolved.csv",
               [dict(**{key: coverage[key] for key in fields}, **issue)
                for coverage in coverages for issue in coverage["issues"]], (*fields, "left", "right", "reason"))
    for name in ("minima.csv", "events.csv", "event_members.csv", "validation.csv"):
        rows = [row for c in coverages for row in read_rows(directory / "targets" / c["target"] / name)]
        write_rows(directory / name, rows, EMPTY_FIELDS.get(name, ()))
    completed = sum(c["base_count"] for c in coverages)
    expected = manifests["config"]["orders"] * len(manifests["targets"])
    print(f"Completed {len(coverages)}/{len(manifests['targets'])} targets and {completed}/{expected} base cells",
          flush=True)
    print(f"Verified transitions: {sum(c['transition_count'] for c in coverages)}. "
          f"Targets with unresolved intervals: {sum(bool(c['issues']) for c in coverages)}.", flush=True)


def solve(directory, config, jobs):
    targets = config.get("targets")
    if targets is None:
        targets = [[w/100, mu] for w in config["weights_percent"] for mu in config["separations"]]
    source = hashlib.sha256()
    for path in sorted([HERE / "run.py", *HERE.glob("src/*.py")]):
        source.update(path.read_bytes())
    manifest = dict(config=config, targets=targets, source_sha256=source.hexdigest(),
                    python=sys.version, platform=platform.platform(), numpy=np.__version__,
                    scipy=scipy.__version__, matplotlib=version("matplotlib"))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise SystemExit("Run inputs differ from the existing manifest. Choose a new --run directory.")
    else:
        atomic_json(path, manifest)
    if jobs == 1:
        for w, mu in targets:
            print(*solve_target(directory, config, w, mu), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            tasks = [executor.submit(solve_target, directory, config, w, mu) for w, mu in targets]
            errors = []
            for future in as_completed(tasks):
                try:
                    print(*future.result(), flush=True)
                except Exception as error:
                    errors.append(error)
                    print(repr(error), file=sys.stderr, flush=True)
            if errors:
                raise RuntimeError(f"{len(errors)} targets failed") from errors[0]
    analyze(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "solve", "analyze", "plot"])
    parser.add_argument("--config", type=Path, default=HERE / "configs" / "pilot.json")
    parser.add_argument("--run", type=Path, default=HERE / "results" / "pilot")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--figure1-only", action="store_true", help="Render only the two Figure 1 versions")
    args = parser.parse_args()
    if args.command == "validate":
        suite = unittest.defaultTestLoader.discover(str(HERE / "tests"))
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise SystemExit(1)
    elif args.command == "solve":
        solve(args.run.resolve(), json.loads(args.config.read_text()), args.jobs)
    elif args.command == "analyze":
        analyze(args.run)
    else:
        from .src.plots import plot
        plot(args.run, figure1_only=args.figure1_only)


if __name__ == "__main__":
    main()
