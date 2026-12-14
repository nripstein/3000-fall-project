"""Combine the qualified sweep and the independent boundary audit."""

import argparse
import json
from pathlib import Path

from experiment1.run import atomic_json, read_rows
from .report import export, transition_events
from .run import archive, cache_path, reconcile


def merge_record(scan, audit):
    original = scan["status"]
    scan["status_before_audit"] = original
    summary = audit["summary"]
    scan["audit_outcome"] = "confirmed" if summary["agree"] else "inconclusive"
    if not summary.get("weak_fit_checks_pass", False):
        scan["status"] = "unresolved"
        scan["issues"].append(dict(reason="Independent curvature, gradient, or objective check failed"))
        return scan
    if summary["agree"]:
        return scan

    audited = [dict(event, event_source="shifted_boundary_audit") for event in audit["events"]]
    other = dict(scan, stage="shifted_boundary_audit", status=summary["independent_status"],
                 events=audited, issues=list(audit["issues"]))
    merged = reconcile(scan, other)
    if any(float(summary.get(key) or 0.) > tolerance for key, tolerance in (
            ("max_alpha_difference", 1e-6), ("max_normalized_jump_difference", 1e-5))):
        merged["status"] = "unresolved"
        merged["issues"].append(dict(reason="Independent transition estimate differed"))
    scan["status"], scan["events"], scan["issues"] = merged["status"], merged["events"], merged["issues"]
    if scan["status"] != "unresolved":
        scan["audit_outcome"] = "resolved_with_shifted_grid"
    return scan


def load(directory):
    archived = archive()
    audits = {r["summary"]["target"]: r
              for r in json.loads((directory/"boundary_audit_details.json").read_text())}
    records = {}
    for row in read_rows(directory/"targets.csv"):
        key = round(float(row["w"])*1000), round(float(row["mu"])*1000)
        stage = row["stage"]
        if stage == "archive":
            record = archived[key]
        else:
            path = cache_path(directory, key, stage)
            if path.exists():
                record = json.loads(path.read_text())
            else:
                record = dict(key=key, status="unresolved", modality=row["modality"], stage=stage,
                              flags=["checkpoint_missing"], events=[], minima=[],
                              issues=[dict(reason="No checkpoint for this target")], elapsed_seconds=None)
            # The coordinator may promote the status or retain an earlier event.
            record["status"] = row["status"]
            earlier = {"dense": "verify", "boundary_dense": "boundary"}.get(stage)
            if earlier and row["status"] == "unresolved":
                previous = cache_path(directory, key, earlier)
                if previous.exists():
                    record = reconcile(json.loads(previous.read_text()), record)
        if row["target"] in audits:
            record = merge_record(record, audits[row["target"]])
        records[key] = record
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    records = load(args.run)
    final = args.run/"validated"
    final.mkdir(exist_ok=True)
    export(final, records)
    atomic_json(final/"provenance.json", {
        "qualified_sweep": "../manifest.json", "execution": "../execution_settings.json",
        "qualified_targets": "../targets.csv", "independent_audit": "../boundary_audit_details.json",
        "coexistence_updates": "See event_source in events.csv and event_members.csv.",
        "minima_source": "The verified sweep checkpoints. Supplemental audit fits are in ../boundary_audit_weak_fits.csv.",
        "targets": len(records),
        "events": sum(len(transition_events(r)) for r in records.values())})


if __name__ == "__main__":
    main()
