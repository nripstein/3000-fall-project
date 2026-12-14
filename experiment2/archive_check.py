"""Independently verify archived coexistence brackets with the new event checker."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiment1.src.search import validate
from .model import target_at, target_id
from .report import write_table
from .run import archive
from .search import RegimeScan


def check(task):
    key, events = task
    target = target_at(key)
    rows = []
    for event in events:
        if event["kind"] != "transition":
            continue
        row = dict(target=target_id(key), archived_alpha=event["alpha"])
        scan = RegimeScan(target, 96)
        lo, hi = event["left"], event["right"]
        first = next(p for p in event["members"] if p["order_left"])
        last = next(p for p in event["members"] if p["order_right"])
        try:
            for order in (lo, hi):
                scan.cells[order] = []
                for branch, member in enumerate((first, last)):
                    mean = abs(member["m"]) if target.w == .5 else member["m"]
                    point, status = validate(target, order, np.array([mean, np.log(member["s"])]),
                                             192, tight=True)
                    if point is None:
                        raise ValueError(status)
                    point.branch = point.symmetry = branch
                    scan.cells[order].append(point)
            result = scan.verify_crossing(lo, hi, 0, 1)
            alpha_error = abs(result["alpha"]-event["alpha"])
            jump_error = max(abs(result[k]-event[k]) for k in ("abs_jump_m", "abs_jump_s"))/target.scale
            row.update(verified_alpha=result["alpha"], abs_alpha_difference=alpha_error,
                       standardized_jump_difference=jump_error,
                       status="agree" if result["kind"] == "transition" and alpha_error <= 1e-6
                       and jump_error <= 1e-5 else "disagreement")
        except (ValueError, RuntimeError, ArithmeticError) as error:
            row.update(status="unresolved", reason=str(error))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    tasks = [(key, row["events"]) for key, row in archive().items() if row["events"]]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [row for group in pool.map(check, tasks) for row in group]
    write_table(args.output, rows)
    count = sum(row["status"] == "agree" for row in rows)
    print(f"{count}/{len(rows)} archived transitions independently reproduced")
    if count < len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
