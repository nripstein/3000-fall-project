"""Refine the Experiment 2 detection boundary from the validated CSV tables."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import platform

from experiment1.run import atomic_json, read_rows
from .continuation import audit, proposals, seed
from .model import modality, target_id

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/"experiment2/results"
TABLES = ("targets.csv", "events.csv", "event_members.csv")
DETECTED = "transition_detected"
ABSENT = "no_transition_detected"


def key(row):
    return round(1000*float(row["w"])), round(1000*float(row["mu"]))


def read_tables(directory):
    rows, events, members = (read_rows(directory/name) for name in TABLES)
    targets = {key(r): r for r in rows}
    if len(targets) != len(rows) or not targets:
        raise ValueError("Empty or duplicate target list")
    by_id = {e["event_id"]: e for e in events}
    if len(by_id) != len(events):
        raise ValueError("Duplicate event ID")
    fits = defaultdict(list)
    for p in members:
        e = by_id[p["event_id"]]
        if key(p) != key(e) or float(p["alpha"]) != float(e["alpha"]):
            raise ValueError(f"Inconsistent event member for {p['event_id']}")
        fits[p["event_id"]].append(p)
    known = defaultdict(dict)
    for e in events:
        w, mu = key(e)
        if (w, mu) not in targets or e["kind"] not in ("transition", "local_crossing"):
            raise ValueError(f"Invalid event {e['event_id']}")
        if e["kind"] == "transition":
            if w in known[mu]:
                raise ValueError("Weight continuation expects a single transition per target")
            known[mu][w] = seed(fits[e["event_id"]])
    for k, r in targets.items():
        detected = k[0] in known.get(k[1], {})
        if (r["target"] != target_id(k) or r["status"] != (DETECTED if detected else ABSENT)
                or int(r["transition_count"]) != int(detected)):
            raise ValueError(f"Inconsistent or unresolved classification for {k}")
    return targets, events, members, known


def panel(k):
    return "base" if k[0] % 10 == 0 and k[1] % 100 == 0 else "refinement"


def run_checks(targets, known, jobs, directory):
    from .report import write_table

    tasks = [(p, p.key not in targets) for p in proposals(known, targets)]
    if not tasks or len({p.key for p, _ in tasks}) != len(tasks):
        raise ValueError("Empty or duplicate proposal list")
    tasks.sort(key=lambda t: (not t[1], t[0].key))
    print(f"Checking {len(tasks)} targets, including {sum(new for _, new in tasks)} new ones",
          flush=True)
    results = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, (row, events) in enumerate(pool.map(audit, tasks), 1):
            k = key(row)
            row["panel"] = panel(k) if k in targets else "supplemental"
            row["previous_status"] = targets.get(k, {}).get("status", "")
            if events:
                event = events[0]
                for field in ("alpha", "abs_jump_m", "abs_jump_s", "normalized_w2"):
                    row[field] = event[field]
                for side in ("left", "right"):
                    fit = next(p for p in event["members"] if p["order_"+side])
                    row["m_"+side], row["s_"+side] = fit["m"], fit["s"]
            results.append((row, events))
            if i % 10 == 0 or i == len(tasks):
                print(f"Checked {i}/{len(tasks)}", flush=True)
    write_table(directory/"audit.csv", [row for row, _ in results])
    unresolved = [row["target"] for row, _ in results if row["status"] == "unresolved"]
    if unresolved:
        raise ValueError(f"Unresolved targets {unresolved}. See audit.csv")
    return results


def merge(targets, events, members, results):
    for k, row in targets.items():
        row.update(panel=panel(k), previous_status=row["status"], follow_up="")
    for result, additions in results:
        k = key(result)
        common = {field: result[field] for field in ("target", "w", "mu")}
        row = targets.setdefault(k, dict(**common, stage="supplemental", panel="supplemental",
                                        previous_status="", modality=modality(*[n/1000 for n in k])))
        if (row["previous_status"] == DETECTED or len(additions) > 1
                or result["status"] != (DETECTED if additions else ABSENT)):
            raise ValueError(f"Cannot reconcile {k}")
        row.update(status=result["status"], transition_count=len(additions), follow_up=result["method"])
        for event in additions:
            info = dict(**common, stage=row["stage"], event_source="weight_"+result["method"],
                        event_id=row["target"]+":weight", alpha=event["alpha"])
            events.append({**{f: v for f, v in event.items() if f != "members"}, **info})
            members.extend({**p, **info} for p in event["members"])


def summarize(targets):
    def counts(rows):
        return dict(targets=len(rows), detected=sum(r["status"] == DETECTED for r in rows),
                    no_detection=sum(r["status"] == ABSENT for r in rows),
                    bimodal_no_detection=sum(r["modality"] == "bimodal" and r["status"] == ABSENT
                                             for r in rows),
                    previously_detected=sum(r["previous_status"] == DETECTED for r in rows),
                    checked=sum(bool(r["follow_up"]) for r in rows))
    return {name: counts([r for r in targets.values() if r["panel"] == name])
            for name in ("base", "refinement", "supplemental")}


def provenance(source):
    modules = ["experiment1/run.py", "experiment1/src/objective.py", "experiment1/src/search.py",
               "experiment1/src/scan.py", "experiment2/model.py", "experiment2/search.py",
               "experiment2/report.py", "experiment2/continuation.py", "experiment2/direct_check.py",
               "experiment2/refine.py"]
    return dict(python=platform.python_version(),
                packages={n: version(n) for n in ("numpy", "scipy", "matplotlib")},
                input_sha256={n: sha256((source/n).read_bytes()).hexdigest() for n in TABLES},
                source_sha256={n: sha256((ROOT/n).read_bytes()).hexdigest() for n in modules})


def figures(directory):
    from .report import brackets, plot_heatmaps

    targets, events, _, _ = read_tables(directory)
    grid = {k: dict(status=r["status"], events=[]) for k, r in targets.items() if r["panel"] == "base"}
    for e in events:
        if key(e) in grid and e["kind"] == "transition":
            values = {f: float(e[f]) for f in ("alpha", "abs_jump_m", "abs_jump_s", "normalized_w2")}
            grid[key(e)]["events"].append(dict(kind="transition", **values))
    folder = directory/"figures"
    folder.mkdir(exist_ok=True)
    plot_heatmaps(folder, grid, brackets(targets))


def refine(source, directory, jobs):
    from .report import brackets, write_table

    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("Use an empty --output directory to preserve earlier results")
    targets, events, members, known = read_tables(source)
    info = provenance(source)
    results = run_checks(targets, known, jobs, directory)
    merge(targets, events, members, results)
    changes = brackets(targets)
    if any(not b["resolved"] or b["w_right"]-b["w_left"] > .00101 for b in changes):
        raise ValueError("At least one change still needs a finer weight search")
    for name, rows in zip(TABLES, ([targets[k] for k in sorted(targets)], events, members)):
        write_table(directory/name, rows)
    write_table(directory/"boundary_brackets.csv", changes)
    figures(directory)
    panels = summarize(targets)
    atomic_json(directory/"summary.json", dict(panels=panels, brackets=len(changes), **info))
    print(panels, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS/"qualified/validated")
    parser.add_argument("--output", type=Path, default=RESULTS/"refined")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--figures-only", action="store_true",
                        help="Regenerate the two heatmaps from the completed --output directory")
    args = parser.parse_args()
    if args.figures_only:
        if not (args.output/"summary.json").is_file():
            parser.error("--figures-only requires a completed refinement")
        figures(args.output)
    else:
        refine(args.input, args.output, args.jobs)


if __name__ == "__main__":
    main()
