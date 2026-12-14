"""Staged searches and independent verification of the lower envelope."""

import numpy as np
from scipy.optimize import brentq

from experiment1.src.objective import evaluate
from experiment1.src.scan import Scan
from experiment1.src.search import distance, scale_vector, validate
from .model import jumps


class RegimeScan(Scan):
    def screen(self, orders, neighbors=(), offset=False):
        grid = np.linspace(0, 1, orders)
        if offset:
            grid = np.r_[0., (grid[:-1]+grid[1:])/2, 1.]
        target = self.target
        anchors = [np.array([target.mean, np.log(target.scale)]),
                   np.array([target.mu, 0.]), np.array([-target.mu, 0.])]
        for index, alpha in enumerate(grid):
            alpha = float(alpha)
            if index % 5 == 0 or alpha == 1:
                self.add(alpha, "base", audit=True)
            else:
                self.reasons[alpha] = "base"
                self.improve(alpha, [(theta, "independent") for theta in anchors])
        self.continue_paths(sorted(self.cells))
        independent = {a: len(entries) for a, entries in self.cells.items()}
        if neighbors:
            orders = sorted(self.cells)
            for series in neighbors:
                samples = sorted(series)
                if not samples:
                    continue
                for alpha in orders:
                    nearest = min(samples, key=lambda a: abs(a-alpha))
                    self.improve(alpha, [(theta, "mixture_neighbor") for theta in series[nearest]])
            self.continue_paths(orders)
        self.label()
        flags = set()
        for left, right in zip(sorted(self.cells), sorted(self.cells)[1:]):
            flag = self.suspicious(left, right)
            if flag == "branch_extent":
                a, b = self.representatives(left), self.representatives(right)
                # A branch far above the lowest fit is not a reason by itself to promote.
                close = any(group[k].value - min(p.value for p in group.values()) <= .02
                            for group, other in ((a, b), (b, a)) for k in group.keys()-other.keys())
                if not close:
                    continue
            if flag:
                flags.add(flag)
        if any(independent[a] != len(entries) for a, entries in self.cells.items()):
            flags.add("neighbor_disagreement")
        return sorted(flags)

    def event_jobs(self):
        jobs = []
        orders = sorted(self.cells)
        for left, right in zip(orders, orders[1:]):
            a, b = self.representatives(left), self.representatives(right)
            if not a or not b:
                self.issues.append(dict(left=left, right=right, reason="No validated minimum"))
                continue
            common = a.keys() & b.keys()
            first, last = min(a, key=lambda k: a[k].value), min(b, key=lambda k: b[k].value)
            if first != last and not {first, last} <= common:
                self.issues.append(dict(left=left, right=right, reason="Winner change without overlapping branches"))
            for i in sorted(common):
                for j in sorted(k for k in common if k > i):
                    gaps = a[i].value-a[j].value, b[i].value-b[j].value
                    if gaps[0]*gaps[1] < 0:
                        jobs.append((left, right, i, j))
                    elif first != last and {first, last} == {i, j}:
                        self.issues.append(dict(left=left, right=right, reason="Winner order unresolved"))
        for lo, mid, hi in zip(orders, orders[1:], orders[2:]):
            a, b, c = (self.representatives(alpha) for alpha in (lo, mid, hi))
            common = sorted(a.keys() & b.keys() & c.keys())
            for index, i in enumerate(common):
                for j in common[index+1:]:
                    gaps = [group[i].value-group[j].value for group in (a, b, c)]
                    if (gaps[0]*gaps[2] > 0 and abs(gaps[1]) <= b[i].error+b[j].error
                            and abs(gaps[1]) < min(abs(gaps[0]), abs(gaps[2]))):
                        self.issues.append(dict(left=lo, right=hi, reason="Possible tangency"))
        return jobs

    def search_close_pairs(self):
        """Polish separate seeds without the standard search deduplication radius."""
        orders = sorted(self.cells)
        inserted = False
        for left, right in zip(orders, orders[1:]):
            flag = self.suspicious(left, right)
            if flag not in {"weak_curvature", "branch_extent", "best_branch_change",
                            "small_or_crossing_gap", "sharp_parameter_motion"}:
                continue
            low, high = self.representatives(left), self.representatives(right)
            for alpha in (left, (left+right)/2, right):
                # Keep the order grid intact when no near-degenerate candidate is present.
                if alpha not in self.cells and flag != "weak_curvature":
                    continue
                known = self.cells.get(alpha, [])
                candidates = list(known)
                seeds = [p.theta for p in (*low.values(), *high.values())]
                for p in known:
                    if p.eig_low < .025:
                        axes = scale_vector(self.target)
                        hessian = evaluate(self.target, alpha, p.theta, nodes=192).hessian
                        weak = np.linalg.eigh(hessian * np.outer(axes, axes))[1][:, 0] * axes
                        seeds.extend(p.theta + step*weak for step in (-.003, -.0003, .0003, .003))
                for theta in seeds:
                    if not known and flag != "weak_curvature":
                        continue
                    p, status = validate(self.target, alpha, theta, 192, tight=True)
                    if p is not None and not any(distance(self.target, p.theta, q.theta) <=
                                                 max(1e-9, 5*(p.parameter_error+q.parameter_error))
                                                 for q in candidates):
                        candidates.append(p)
                    elif status == "weak_curvature" and flag == "weak_curvature":
                        self.issues.append(dict(left=left, right=right, reason="Unresolved weak curvature"))
                if candidates and len(candidates) > len(known):
                    self.cells[alpha] = sorted(candidates, key=lambda p: (p.m, p.s))
                    self.reasons.setdefault(alpha, "close_branch_check")
                    inserted = True
        if inserted:
            self.label()

    def verify_crossing(self, left, right, a, b):
        branches = {k: (self.representatives(left)[k], self.representatives(right)[k])
                    for k in (a, b)}
        cache = {}

        def at(alpha, adaptive):
            key = alpha, adaptive
            if key not in cache:
                fraction = (alpha-left)/(right-left)
                fits = []
                for low, high in branches.values():
                    seed = low.theta + fraction*(high.theta-low.theta)
                    p, _ = validate(self.target, alpha, seed, 192, tight=True, adaptive=adaptive)
                    if p is None or distance(self.target, p.theta, seed) > .08:
                        raise ValueError("Branch could not be continued")
                    fits.append(p)
                if distance(self.target, fits[0].theta, fits[1].theta) <= max(
                        1e-9, 5*sum(p.parameter_error for p in fits)):
                    raise ValueError("Competing fits are unresolved in parameter space")
                cache[key] = fits[0].value-fits[1].value, fits
            return cache[key]

        estimate = brentq(lambda alpha: at(alpha, False)[0], left, right, xtol=5e-13)
        alpha = brentq(lambda alpha: at(alpha, True)[0], left, right, xtol=5e-13)
        residual, fits = at(alpha, True)
        for width in (5e-8, 5e-7, 5e-6, 5e-5, 5e-4, right-left):
            lo, hi = max(left, alpha-width), min(right, alpha+width)
            gap_lo, fits_lo = at(lo, True)
            gap_hi, fits_hi = at(hi, True)
            if gap_lo*gap_hi < 0 and all(abs(gap) > sum(p.error for p in pair)
                                         for gap, pair in ((gap_lo, fits_lo), (gap_hi, fits_hi))):
                break
        else:
            raise ValueError("Objective gap signs do not clear numerical error")

        first = 0 if gap_lo < 0 else 1
        kind = "transition"
        third_best = None
        tied = []
        # Include independent starts and landscape seeds without modifying branch IDs.
        probe = Scan(self.target, self.nodes)
        for order, pair, side in ((alpha, fits, None), (lo, fits_lo, first), (hi, fits_hi, 1-first)):
            probe.add(order, "crossing_audit", audit=True, dense=side is None)
            expected = pair[first if side is None else side]
            endpoint = left if order <= alpha else right
            other_endpoint = right if endpoint == left else left
            for seed_order in (endpoint, other_endpoint):
                probe.improve(order, [(p.theta, "tracked_competitor")
                                      for p in self.representatives(seed_order).values()])
            for candidate in probe.representatives_unlabeled(order):
                if any(distance(self.target, candidate.theta, p.theta) <= max(
                        5e-8, 5*(candidate.parameter_error+p.parameter_error)) for p in pair):
                    continue
                alternative, status = validate(self.target, order, candidate.theta, 192,
                                               tight=True, adaptive=True)
                if alternative is None:
                    if candidate.value-candidate.error <= expected.value+expected.error:
                        raise ValueError("Possible lowest competitor: " + status)
                    continue
                delta = alternative.value-expected.value
                error = expected.error+alternative.error
                if side is None:
                    third_best = alternative.value if third_best is None else min(third_best, alternative.value)
                if delta < -error:
                    kind = "local_crossing"
                elif abs(delta) <= error:
                    if side is not None:
                        raise ValueError("Ordering of a third branch is unresolved")
                    tied.append(alternative)

        members = []
        for i, p in enumerate([*fits, *tied]):
            member = dict(m=p.m, s=p.s, h=p.value, f=alpha*p.value, eig_low=p.eig_low,
                          eig_high=p.eig_high, gradient=p.gradient, parameter_error=p.parameter_error,
                          error=p.error, order_left=i == first, order_right=i == 1-first,
                          branch=(a, b)[i] if i < 2 else None)
            members.append(member)
            if self.target.w == .5 and abs(p.m) > 1e-8:
                members.append(dict(member, m=-p.m, reflected=True))
        orders = sorted(self.cells)
        start, end = orders.index(left), orders.index(right)
        while start > 0 and {a, b} <= self.representatives(orders[start-1]).keys():
            start -= 1
        while end+1 < len(orders) and {a, b} <= self.representatives(orders[end+1]).keys():
            end += 1
        error = sum(p.error for p in fits)
        return dict(alpha=alpha, kind=kind, left=lo, right=hi, gap_left=gap_lo, gap_right=gap_hi,
                    gap_error=error, residual=residual, quadrature_shift=abs(alpha-estimate),
                    alpha_error=max(5e-13, error*(hi-lo)/abs(gap_hi-gap_lo), abs(alpha-estimate)),
                    overlap_start=orders[start], overlap_end=orders[end], third_branch_best=third_best,
                    members=members, **jumps(self.target, dict(m=fits[0].m, s=fits[0].s),
                                             dict(m=fits[1].m, s=fits[1].s)))

    def transitions(self, verify=True):
        events = []
        for job in self.event_jobs():
            if not verify:
                left, right, a, b = job
                low, high = self.representatives(left), self.representatives(right)
                if {a, b} == {min(low, key=lambda k: low[k].value), min(high, key=lambda k: high[k].value)}:
                    events.append(dict(left=left, right=right))
                continue
            try:
                events.append(self.verify_crossing(*job))
            except (ValueError, RuntimeError, FloatingPointError) as error:
                self.issues.append(dict(left=job[0], right=job[1], reason=str(error)))
        return events
