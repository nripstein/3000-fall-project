"""Independently audit selected boundary targets on a shifted order grid."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import numpy as np

from experiment1.run import atomic_json, read_rows
from experiment1.src.objective import evaluate
from experiment1.src.search import scale_vector
from .model import target_at, target_id
from .report import write_table
from .search import RegimeScan


def key(row):
    return round(float(row["w"])*1000), round(float(row["mu"])*1000)


def choose(directory):
    targets = {key(row): row for row in read_rows(directory/"targets.csv")}
    reasons = {}
    brackets = read_rows(directory/"boundary_brackets.csv")
    for row in brackets:
        mu = round(float(row["mu"])*1000)
        if mu in {3000, 4000, 5000, 6000}:
            for edge in ("w_left", "w_right"):
                reasons.setdefault((round(float(row[edge])*1000), mu), set()).add("boundary flank")
    events = {k: [] for k in targets}
    for row in read_rows(directory/"events.csv"):
        if row["kind"] == "transition":
            events[key(row)].append(row)
    positive = [r for group in events.values() for r in group]
    for row in sorted(positive, key=lambda r: float(r["normalized_w2"]))[:8]:
        reasons.setdefault(key(row), set()).add("small jump")
    members = read_rows(directory/"event_members.csv")
    positive_ids = {r["event_id"] for r in positive}
    curved = [r for r in members if r.get("eig_low") and r["event_id"] in positive_ids]
    weak = sorted(curved, key=lambda r: float(r["eig_low"]))
    for k in list(dict.fromkeys(map(key, weak)))[:8]:
        reasons.setdefault(k, set()).add("weak transition curvature")
    for k, row in targets.items():
        if row["status"] == "unresolved":
            reasons.setdefault(k, set()).add("unresolved classification")
    return [(k, targets[k]["status"], events[k], sorted(reasons[k])) for k in sorted(reasons)]


def evaluate_target(directory, task):
    k, previous, event_rows, reasons = task
    path = directory/"boundary_audit_checkpoints"/(target_id(k)+".json")
    if path.exists():
        import json
        return json.loads(path.read_text())
    started = time.monotonic()
    target = target_at(k)
    scan = RegimeScan(target, 96, expanded=True)
    alpha = np.r_[0., (np.arange(400)+.5)/400, 1.]
    scan.sweep(alpha, 20, 3)
    scan.search_close_pairs()
    refined = 0
    for _ in range(2):
        issue_start = len(scan.issues)
        scan.event_jobs()
        windows = {(issue["left"], issue["right"]) for issue in scan.issues[issue_start:]
                   if issue["reason"] == "Winner change without overlapping branches"}
        del scan.issues[issue_start:]
        if not windows:
            break
        for lo, hi in sorted(windows):
            for order in np.linspace(lo, hi, 17)[1:-1]:
                order = float(order)
                scan.add(order, "independent_local_refinement", (lo, hi),
                         audit=order == float((lo+hi)/2))
                refined += 1
        scan.label()
    events = scan.transitions()
    transitions = sorted((r for r in events if r["kind"] == "transition"), key=lambda r: r["alpha"])
    baseline = sorted(event_rows, key=lambda r: float(r["alpha"]))
    status = ("unresolved" if scan.issues else "transition_detected" if transitions
              else "no_transition_detected")
    equal_count = len(transitions) == len(baseline)
    pairs = list(zip(baseline, transitions)) if equal_count else []
    alpha_difference = max((abs(float(a["alpha"])-b["alpha"]) for a, b in pairs), default=None)
    jump_difference = max((abs(float(a["normalized_w2"])-b["normalized_w2"]) for a, b in pairs),
                          default=None)
    candidates = sorted(((order, p) for order, entries in scan.cells.items() for p in entries),
                        key=lambda pair: pair[1].eig_low)[:8]
    checks = []
    axes = scale_vector(target)
    for order, p in candidates:
        result = evaluate(target, order, p.theta, adaptive=True, tolerance=1e-13)
        curvature = np.linalg.eigvalsh(result.hessian * np.outer(axes, axes))[0]
        checks.append(dict(alpha=order, m=p.m, s=p.s, eig_low=p.eig_low,
                           adaptive_eig_low=curvature, gap=abs(result.value-p.value),
                           grad=np.linalg.norm(result.gradient*axes), integration_error=result.error))
    fit_checks_pass = all(c["adaptive_eig_low"] > 0 and c["grad"] < 1e-7 and
                          c["gap"] <= max(1e-9, c["integration_error"]) for c in checks)
    agree = (status == previous and status != "unresolved" and equal_count and fit_checks_pass and
             (alpha_difference is None or alpha_difference <= 1e-6) and
             (jump_difference is None or jump_difference <= 1e-5))
    row = dict(target=target_id(k), w=target.w, mu=target.mu, original_status=previous,
               independent_status=status, original_transition_count=len(baseline),
               independent_transition_count=len(transitions), max_alpha_difference=alpha_difference,
               max_normalized_jump_difference=jump_difference, weak_fit_checks_pass=fit_checks_pass,
               agree=bool(agree), refined_orders=refined, reasons=", ".join(reasons),
               elapsed_seconds=time.monotonic()-started)
    data = dict(summary=row, weak_fits=checks, events=events, issues=scan.issues)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    tasks = choose(args.output)
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {pool.submit(evaluate_target, args.output, task): task for task in tasks}
        for index, future in enumerate(as_completed(jobs), 1):
            try:
                results.append(future.result())
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                k, original, events, reasons = jobs[future]
                results.append(dict(summary=dict(target=target_id(k), w=k[0]/1000, mu=k[1]/1000,
                                                 original_status=original, independent_status="unresolved",
                                                 agree=False, reasons=", ".join(reasons)),
                                    weak_fits=[], events=[], issues=[dict(reason=str(exc))]))
            print(f"independent boundary audit: {index}/{len(tasks)}", flush=True)
    results.sort(key=lambda result: result["summary"]["target"])
    write_table(args.output/"boundary_audit.csv", [r["summary"] for r in results])
    write_table(args.output/"boundary_audit_weak_fits.csv",
                [dict(target=r["summary"]["target"], **p) for r in results for p in r["weak_fits"]])
    atomic_json(args.output/"boundary_audit_details.json", results)


if __name__ == "__main__":
    main()
