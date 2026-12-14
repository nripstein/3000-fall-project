"""Run Experiment 2 using read-only Experiment 1 inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from experiment1.run import atomic_json, read_rows
from .model import jumps, modality, target_at, target_id
from .search import RegimeScan

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "experiment1/results/full"

WEIGHTS = range(500, 991, 10)
SEPARATIONS = range(1000, 6001, 100)
GRID = [(w, mu) for mu in SEPARATIONS for w in WEIGHTS]
PILOT = [(w, mu) for mu in (2100, 2900, 3100, 4100, 5100, 5900)
         for w in (510, 790, 890, 960)]


def archive():
    def key(row):
        return round(float(row["w"])*1000), round(float(row["mu"])*1000)
    records = {}
    for row in read_rows(ARCHIVE/"targets.csv"):
        k = key(row)
        records[k] = dict(key=k, status=row["status"], stage="archive", flags=[], issues=[],
                          modality=modality(float(row["w"]), float(row["mu"])),
                          events=[], minima=[], elapsed_seconds=float(row["elapsed_seconds"]))
    for row in read_rows(ARCHIVE/"minima.csv"):
        report = records[key(row)]
        report["minima"].append({**row, **{name: float(row[name]) for name in
                                            ("alpha", "m", "s", "h", "eig_low", "parameter_error")}})
    members = {}
    for row in read_rows(ARCHIVE/"event_members.csv"):
        members.setdefault(row["event_id"], []).append(row)
    for row in read_rows(ARCHIVE/"events.csv"):
        event = {k: float(v) if v and k not in ("target", "event_id", "kind") else v or None
                 for k, v in row.items()}
        group = members[row["event_id"]]
        first = next(p for p in group if p["order_left"] == "True")
        last = next(p for p in group if p["order_right"] == "True")
        event["members"] = [{**p, "order_left": p["order_left"]=="True",
                             "order_right": p["order_right"]=="True",
                             **{k: float(p[k]) for k in ("m", "s", "h", "f")}} for p in group]
        event.update(jumps(target_at(key(row)), first, last))
        records[key(row)]["events"].append(event)
    return records


def cache_path(directory, key, stage):
    return directory/"checkpoints"/stage/(target_id(key)+".json")


def solve_one(directory, key, stage, orders, neighbors, offset):
    path = cache_path(directory, key, stage)
    if path.exists():
        return json.loads(path.read_text())
    start = time.monotonic()
    target = target_at(key)
    scan = RegimeScan(target, 96, expanded=orders >= 401)
    screening = stage.startswith(("screen", "seed", "pilot_screen", "offset"))
    if screening:
        flags = scan.screen(orders, neighbors=neighbors, offset=offset)
    else:
        scan.sweep(np.linspace(0, 1, orders), 20, 3)
        scan.search_close_pairs()
        flags = []
    events = scan.transitions(verify=not screening)
    count = sum(e.get("kind") == "transition" for e in events)
    status = ("unresolved" if scan.issues else "transition_detected" if count else
              "screened" if screening else "no_transition_detected")
    minima = [dict(alpha=a, branch=p.branch, symmetry_class=p.symmetry, m=p.m, s=p.s,
                   h=p.value, f=a*p.value if a else None, eig_low=p.eig_low, eig_high=p.eig_high,
                   gradient=p.gradient, error=p.error, parameter_error=p.parameter_error,
                   source=scan.reasons[a], audit_level=scan.audits.get(a, 0))
              for a, entries in sorted(scan.cells.items()) for p in entries]
    result = dict(key=key, status=status, modality=modality(target.w, target.mu), stage=stage,
                  orders=orders, flags=flags, issues=scan.issues, events=events, minima=minima,
                  evaluated_orders=len(scan.cells), optimizer_attempts=len(scan.attempts),
                  elapsed_seconds=time.monotonic()-start)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, result)
    return result


def batch(directory, keys, stage, orders, pool, neighbors=None, offset=False):
    jobs = {}
    result = {}
    for key in sorted(set(keys)):
        seeds = () if neighbors is None else neighbors[key]
        future = pool.submit(solve_one, directory, key, stage, orders, seeds, offset)
        jobs[future] = key
    for index, future in enumerate(as_completed(jobs), 1):
        key = jobs[future]
        try:
            result[key] = future.result()
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            result[key] = dict(key=key, status="unresolved", modality=modality(key[0]/1000, key[1]/1000),
                               stage=stage, flags=["target_failure"], issues=[dict(reason=str(exc))],
                               events=[], minima=[], elapsed_seconds=None)
        if index % 50 == 0 or index == len(jobs):
            print(f"{stage}: {index}/{len(jobs)}", flush=True)
    return result


def qualifying(result, reference):
    expected = [e for e in reference["events"] if e.get("kind") == "transition"]
    if not expected:
        return True
    return all(any(e["left"] <= p["alpha"] <= e["right"] for e in result["events"])
               for p in expected) or bool(result["flags"] or result["issues"])


def pilot(directory, baseline, pool):
    expected = batch(directory, PILOT, "pilot_full", 201, pool)
    reference = {**baseline, **expected}
    rows = []
    resolution = 51
    for orders in (51, 101):
        results = batch(directory, reference, f"pilot_screen{orders}", orders, pool)
        missed = [target_id(k) for k, r in results.items() if not qualifying(r, reference[k])]
        archived_crossings = sum(1 for k in baseline if results[k]["events"] and
                                 baseline[k]["status"] == "transition_detected")
        archive_false_candidates = sum(1 for k in baseline if results[k]["events"] and
                                       baseline[k]["status"] == "no_transition_detected")
        rows.append(dict(orders=orders, missed_unflagged=missed, archived_crossings_bracketed=archived_crossings,
                         archive_false_candidates=archive_false_candidates,
                         promotions=sum(needs_verification(r) for r in results.values()),
                         sum_seconds=sum(r["elapsed_seconds"] or 0 for r in results.values())))
        if missed:
            resolution = 101 if orders == 51 else 201
    offset = batch(directory, PILOT, "offset_pilot", min(resolution, 101), pool, offset=True)
    report = dict(screening_orders=resolution, comparisons=rows,
                  pilot_full_seconds=sum(r["elapsed_seconds"] or 0 for r in expected.values()),
                  offset_missed=[target_id(k) for k, r in offset.items() if not qualifying(r, reference[k])])
    report["archive_expected_transitions"] = sum(r["status"] == "transition_detected" for r in baseline.values())
    report["pilot_status_counts"] = {status: sum(r["status"] == status for r in expected.values())
                                     for status in ("transition_detected", "no_transition_detected", "unresolved")}
    if report["offset_missed"]:
        report["screening_orders"] = 201
    atomic_json(directory/"qualification.json", report)
    return report


def needs_verification(result):
    return bool(result["events"] or result["flags"] or result["issues"])


def seeds_for(key, records):
    w, mu = key
    seeds = []
    for neighbor in ((w-10, mu), (w+10, mu), (w, mu-100), (w, mu+100)):
        if neighbor in records:
            series = {}
            for p in records[neighbor]["minima"]:
                series.setdefault(p["alpha"], []).append(np.array([p["m"], np.log(p["s"])]))
            seeds.append(series)
    return seeds


def grid_neighbors(key):
    w, mu = key
    return [(w-10, mu), (w+10, mu), (w, mu-100), (w, mu+100)]


def boundary_keys(records):
    keys = set()
    for mu in SEPARATIONS:
        for lo, hi in zip(WEIGHTS, list(WEIGHTS)[1:]):
            a, b = records[lo, mu]["status"], records[hi, mu]["status"]
            if a != b or "unresolved" in (a, b):
                keys.update((w, mu) for w in range(lo+1, hi))
    return keys


def stratified_audit(records):
    candidates = {}
    for (w, mu), record in sorted(records.items()):
        if record["status"] == "screened" and not needs_verification(record):
            candidates.setdefault((mu//1000, (w-500)//100), []).append((w, mu))
    rng = np.random.default_rng(2026)
    return {keys[i] for keys in candidates.values()
            for i in rng.choice(len(keys), size=max(1, int(np.ceil(.1*len(keys)))), replace=False)}


def full(directory, baseline, qualification, pool):
    orders = qualification["screening_orders"]
    new = set(GRID)-baseline.keys()
    for key in PILOT:
        path = cache_path(directory, key, "pilot_full")
        if path.exists():
            baseline[key] = json.loads(path.read_text())
    new -= baseline.keys()
    screen = batch(directory, new, "screen", orders, pool)
    frozen = {**baseline, **screen}
    seeded = batch(directory, new, "seed", orders, pool,
                   neighbors={k: seeds_for(k, frozen) for k in new})
    for k, result in seeded.items():
        if len(result["minima"]) != len(screen[k]["minima"]) or screen[k]["events"]:
            result["flags"] = sorted(set([*result["flags"], "independent_search_disagreement"]))
    records = {**baseline, **seeded}
    promote = {k for k in new if needs_verification(records[k])}
    audit = stratified_audit(records)
    offset = batch(directory, audit, "offset_audit", 101, pool, offset=True)
    for key, result in offset.items():
        if needs_verification(result):
            promote.update(n for n in grid_neighbors(key) if n in new)
    for key in new:
        if any(n in baseline and baseline[n]["status"] == "transition_detected"
               for n in grid_neighbors(key)):
            promote.add(key)
    frontier = promote | audit
    while frontier:
        checked = batch(directory, frontier, "verify", 201, pool)
        records.update(checked)
        frontier = {n for k, r in checked.items() if r["status"] in ("transition_detected", "unresolved")
                    for n in grid_neighbors(k) if n in new and records[n]["stage"] == "seed"}
    for key in new:
        if records[key]["status"] == "screened":
            records[key]["status"] = "no_transition_detected"
    dense = {k for k in GRID if records[k]["status"] == "unresolved"}
    for key, updated in batch(directory, dense, "dense", 401, pool).items():
        records[key] = reconcile(records[key], updated)
    refined = batch(directory, boundary_keys(records), "boundary", 201, pool)
    records.update(refined)
    for key, updated in batch(directory, [k for k, r in refined.items() if r["status"] == "unresolved"],
                              "boundary_dense", 401, pool).items():
        records[key] = reconcile(records[key], updated)
    return records


def reconcile(previous, updated):
    """Keep verified events visible when a denser search cannot reproduce them."""
    old = [e for e in previous["events"] if e["kind"] == "transition"]
    new = [e for e in updated["events"] if e["kind"] == "transition"]
    for event in old:
        if not any(abs(event["alpha"]-other["alpha"]) <= max(
                1e-6, event["alpha_error"]+other["alpha_error"]) for other in new):
            updated["status"] = "unresolved"
            updated["issues"].append(dict(left=event["left"], right=event["right"],
                                         reason="Dense search did not reproduce a verified event"))
            updated["events"].append(dict(event, prior_stage=previous["stage"]))
    return updated


def manifest(directory):
    checksums = {name: hashlib.sha256((ARCHIVE/name).read_bytes()).hexdigest()
                 for name in ("targets.csv", "minima.csv", "events.csv", "event_members.csv", "manifest.json")}
    source = hashlib.sha256()
    for path in sorted([HERE/"run.py", HERE/"search.py", HERE/"model.py",
                        *(HERE.parent/"experiment1/src").glob("*.py")]):
        source.update(path.read_bytes())
    value = dict(source_sha256=source.hexdigest(), archive_sha256=checksums, python=platform.python_version(),
                 numpy=np.__version__, scipy=scipy.__version__, weights_milli=list(WEIGHTS),
                 separations_milli=list(SEPARATIONS), boundary_weight_step_milli=1,
                 screen_orders=[51, 101], verify_orders=201, dense_orders=401,
                 audit_fraction=.10, node_budget=96, audit_seed=2026)
    path = directory/"manifest.json"
    if path.exists() and json.loads(path.read_text()) != value:
        raise SystemExit("Run manifest changed. Choose a new output directory.")
    atomic_json(path, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "full"])
    parser.add_argument("--output", type=Path, default=HERE/"results")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest(args.output)
    baseline = archive()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        qualification = pilot(args.output, baseline, pool)
        if args.stage == "full":
            from .report import export
            export(args.output, full(args.output, baseline, qualification, pool))


if __name__ == "__main__":
    main()
