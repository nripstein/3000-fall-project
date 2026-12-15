"""Track coexisting minima in mixture weight, then validate in divergence order."""

from dataclasses import dataclass
from math import log

import numpy as np
from scipy.optimize import root

from experiment1.src.objective import Target, evaluate
from experiment1.src.search import distance, validate
from .direct_check import check
from .model import target_at, target_id
from .search import RegimeScan


@dataclass
class Probe:
    key: tuple  # integer thousandths of (w, mu)
    method: str
    start: np.ndarray  # (m_broad, log s_broad, m_narrow, log s_narrow, alpha)
    candidate: bool


def seed(members):
    """Select the positive representative of a reflected pair if needed."""
    pair = [max((p for p in members if p["order_"+side] == "True"),
                key=lambda p: float(p["m"])) for side in ("left", "right")]
    broad, narrow = sorted(pair, key=lambda r: -float(r["s"]))
    return np.array([float(broad["m"]), log(float(broad["s"])),
                     float(narrow["m"]), log(float(narrow["s"])), float(broad["alpha"])])


def solve(target, start):
    """Find a proposal only. Equal stationary points are spurious roots."""
    def equations(x):
        a, b = [evaluate(target, x[4], v, nodes=256) for v in (x[:2], x[2:4])]
        return np.r_[a.gradient, b.gradient, a.value-b.value]

    try:
        result = root(equations, start, tol=1e-11)
    except (ValueError, FloatingPointError, OverflowError):
        return None  # iterates may leave the admissible parameter domain
    x = result.x
    if not (np.isfinite(x).all() and 0 < x[4] < 1 and x[1]-x[3] > 1e-3
            and np.linalg.norm(result.fun) < 1e-9):
        return None
    for fit in (x[:2], x[2:4]):
        if np.linalg.eigvalsh(evaluate(target, x[4], fit, nodes=256).hessian)[0] <= 0:
            return None
    return x


def predict(x, y, ratio):
    # Squared differences extrapolate more smoothly near a branch merger.
    def coords(z):
        return np.r_[(z[:2]+z[2:4])/2, (z[:2]-z[2:4])**2, z[4]]

    z = coords(x) + ratio*(coords(x)-coords(y))
    offset = .5*np.sign(x[:2]-x[2:4])*np.sqrt(np.maximum(z[2:4], 0))
    return np.r_[z[:2]+offset, z[:2]-offset, z[4]]


def trace(mu, known, direction):
    """Advance in quarter steps, checking every 0.001 and the first failed step."""
    a, b = sorted(known, reverse=direction > 0)[:2]
    x, y = known[a], known[b]
    for w in range(a+direction, 991 if direction > 0 else 499, direction):
        # Keep a prediction for a separate local scan even if continuation fails.
        guess = predict(x, y, (w-a)/(a-b))
        for step in range(3, -1, -1):
            weight = w - direction*step/4
            target = Target(weight/1000, mu/1000)
            est = predict(x, y, (weight-a)/(a-b))
            sol = solve(target, est) if est[1]-est[3] > 1e-3 else None
            if sol is None:
                sol = solve(target, x)
            if sol is None:
                break
            b, a, y, x = a, weight, x, sol
        if sol is None:
            # Do not infer a negative classification from a failed root solve.
            yield Probe((w, mu), "edge_scan", guess, False)
            return
        yield Probe((w, mu), "continuation", x, True)


def proposals(known, sampled):
    """Fill internal holes and probe the outside of each detected interval."""
    sampled = sorted(sampled)
    for mu, row in sorted(known.items()):
        weights = sorted(row)
        if len(weights) < 2:
            raise ValueError(f"Need two crossing weights at mu={mu/1000}")
        for w, m in sampled:
            if m != mu or w in row or not weights[0] < w < weights[-1]:
                continue
            i = np.searchsorted(weights, w)
            a, b = weights[i-1:i+1]
            guess = row[a] + (row[b]-row[a])*((w-a)/(b-a))
            key = (w, mu)
            sol = solve(target_at(key), guess)
            yield Probe(key, "interpolation", guess if sol is None else sol, sol is not None)
        for direction in (-1, 1):
            yield from trace(mu, row, direction)


def polish(scan, seeds=()):
    """Remove numerical duplicates only after re-solving weak stationary fits."""
    for order, entries in scan.cells.items():
        if not seeds and len(entries) < 2:
            continue
        points = []
        for start in [*(p.theta for p in entries), *seeds]:
            p, _ = validate(scan.target, order, start, 192, tight=True, adaptive=True)
            if p is None:
                return False
            if all(distance(scan.target, p.theta, other.theta) > 5e-7 for other in points):
                points.append(p)
        scan.cells[order] = points
    return True


def scan_events(scan):
    scan.search_close_pairs()
    if not polish(scan):
        raise ValueError("Could not revalidate distinct stationary fits")
    scan.label()
    events = [e for e in scan.transitions() if e["kind"] == "transition"]
    if scan.issues or len(events) > 1:
        raise ValueError(f"Ambiguous search: {scan.issues}")
    return events


def verify(target, x):
    """Retain only exchanges on the lowest identified branches."""
    seeds = [x[:2], x[2:4]]
    scan = None
    trials = [(2e-6, False), (2e-7, False), (5e-8, False), (5e-8, True), (1e-8, True)]
    for radius, extra in trials:
        if not radius < x[4] < 1-radius:
            continue
        scan = RegimeScan(target, 96, expanded=True)
        for order in (x[4]-radius, x[4]+radius):
            scan.add(order, "continuation", audit=True, dense=True)
            scan.improve(order, [(v, "coexistence_seed") for v in seeds])
        if extra and not polish(scan, seeds):
            continue
        scan.label()
        events = [e for e in scan.transitions() if e["kind"] == "transition"]
        if not scan.issues and len(events) == 1:
            return events[0], dict(half_width=radius, extra_polish=extra)
    issues = scan.issues if scan else "too close to endpoint"
    raise ValueError(f"Crossing unresolved at {x[4]}: {issues}")


def edge_scan(target, guess):
    """Search either side of the extrapolated order, including KL when clipped."""
    center = float(np.clip(guess[4], 0, 1))
    offsets = np.array([-1e-3, -1e-4, -1e-5, -1e-6, 0., 1e-6, 1e-5, 1e-4, 1e-3])
    scan = RegimeScan(target, 96, expanded=True)
    for order in np.unique(np.clip(center+offsets, 0, 1)):
        scan.add(float(order), "edge", audit=order == center, dense=True)
        scan.improve(float(order), [(guess[:2], "broad"), (guess[2:4], "narrow")])
    scan.continue_paths(sorted(scan.cells))
    scan.label()
    events = scan_events(scan)
    return events, dict(probe_orders=len(scan.cells), probe_left=min(scan.cells),
                        probe_right=max(scan.cells), probe_min_eig=min(
                            p.eig_low for entries in scan.cells.values() for p in entries))


def audit(task):
    probe, supplemental = task
    target = target_at(probe.key)
    result = dict(target=target_id(probe.key), w=target.w, mu=target.mu,
                  method=probe.method, predicted_alpha=probe.start[4])
    try:
        if probe.candidate:
            event, metadata = verify(target, probe.start)
            events = [event]
        else:
            events, metadata = edge_scan(target, probe.start)
        result.update(metadata)
        if supplemental:
            # Off-grid neighbours have no legacy sweep. Give them the same
            # 201-order search as the original boundary refinements.
            scan = RegimeScan(target, 96)
            scan.sweep(np.linspace(0, 1, 201), 20, 3)
            found = scan_events(scan)
            result.update(sweep_orders=len(scan.cells), sweep_transitions=len(found))
            if found and events and abs(found[0]["alpha"]-events[0]["alpha"]) > 1e-6:
                raise ValueError("Supplemental sweep and local fit disagree")
            if found and not events:
                result["method"] = "supplemental_sweep"
                events = found
        if events:
            result.update(check(target, events[0]))
        result["status"] = "transition_detected" if events else "no_transition_detected"
        return result, events
    except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        result.update(status="unresolved", reason=str(exc))
        return result, []
