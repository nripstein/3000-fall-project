"""Order sweeps, continuation and lower-envelope crossings."""

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.optimize import brentq

from .objective import evaluate
from .search import (audit_points, distance, initial_points, match, search,
                     validate, global_rectangle)


@dataclass
class Scan:
    target: object
    nodes: int
    expanded: bool = False
    cells: dict = field(default_factory=dict)
    attempts: list = field(default_factory=list)
    reasons: dict = field(default_factory=dict)
    audits: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)

    def add(self, alpha, reason, neighbors=(), audit=False, dense=False):
        self.reasons.setdefault(alpha, reason)
        estimates = [(theta, "multistart") for theta in initial_points(self.target, self.expanded)]
        if neighbors:
            estimates.extend((entry.theta, "neighbor") for order in neighbors for entry in self.cells[order])
        if alpha == 0:
            estimates = [(np.array([self.target.mean, np.log(self.target.scale)]), "exact_endpoint")]
        self.improve(alpha, estimates)
        if alpha == 0 and self.cells[alpha]:
            self.cells[alpha][0].theta = estimates[0][0]
        if audit:
            self.audit(alpha, dense)

    def improve(self, alpha, starts):
        minima, attempts = search(self.target, alpha, starts, self.nodes, self.cells.get(alpha))
        self.cells[alpha] = minima
        self.attempts.extend(attempts)

    def audit(self, alpha, dense=False):
        if self.audits.get(alpha, 0) >= (2 if dense else 1):
            return
        upper = min((entry.value + entry.error for entry in self.cells[alpha]), default=np.inf)
        if not np.isfinite(upper):
            upper = evaluate(self.target, alpha, (self.target.mean, np.log(self.target.scale)),
                             adaptive=True).value
        points = audit_points(self.target, alpha, upper, self.nodes, dense)
        self.improve(alpha, [(theta, "dense_landscape" if dense else "landscape") for theta in points])
        self.audits[alpha] = 2 if dense else 1

    def continue_paths(self, orders):
        growth = False
        for sequence, flag in [(orders, "forward"), (orders[::-1], "backward")]:
            for i, (left, right) in enumerate(zip(sequence, sequence[1:])):
                previous = self.cells[left]
                starts = [(entry.theta, flag) for entry in previous]
                if i:
                    older_alpha = sequence[i-1]
                    older = self.cells[older_alpha]
                    for old, new in match(self.target, [p.theta for p in older],
                                          [p.theta for p in previous]):
                        theta = previous[new].theta
                        delta = (theta - older[old].theta) * (right-left) / (left-older_alpha)
                        starts.append((theta + delta, flag + "_secant"))
                count = len(self.cells[right])
                self.improve(right, starts)
                growth |= len(self.cells[right]) > count
        return growth

    def deeper_audit(self):
        """Repeat coverage checks for representative low-separation and imbalanced targets."""
        if (self.target.mu <= 2 and self.target.w in (.5, .8)) or self.target.w == .99:
            orders = [order for order, reason in self.reasons.items() if reason == "base"]
            for order in orders[::max(1, len(orders)//5)]:
                self.audit(order, dense=True)
                self.improve(order, [(theta, "expanded_coverage")
                                     for theta in initial_points(self.target, expanded=True)])

    def label(self):
        next_id = 0
        previous = []
        for order in sorted(self.cells):
            current = self.cells[order]
            for minimum in current:
                minimum.branch = -1
            for i, j in match(self.target, [p.theta for p in previous], [p.theta for p in current]):
                current[j].branch = previous[i].branch
            for minimum in current:
                if minimum.branch < 0:
                    minimum.branch = next_id
                    next_id += 1
            for minimum in current:
                minimum.symmetry = minimum.branch
                if self.target.w == .5 and minimum.m < -1e-6 * self.target.scale:
                    reflected = minimum.theta * [-1, 1]
                    partner = next((p for p in current
                                    if distance(self.target, p.theta, reflected) < 1e-5), None)
                    if partner is not None:
                        minimum.symmetry = partner.branch
            previous = current

    def representatives(self, alpha):
        return {p.branch: p for p in self.cells[alpha] if p.symmetry == p.branch}

    def suspicious(self, left, right):
        a, b = self.representatives(left), self.representatives(right)
        if not a or not b:
            return "missing_minimum"
        if a.keys() != b.keys():
            return "branch_extent"
        first, last = min(a, key=lambda key: a[key].value), min(b, key=lambda key: b[key].value)
        if first != last:
            return "best_branch_change"
        if any(distance(self.target, a[key].theta, b[key].theta) > .08 for key in a):
            return "sharp_parameter_motion"
        if min(p.eig_low for p in [*a.values(), *b.values()]) < .025:
            return "weak_curvature"
        for i, j in combinations(a, 2):
            gap_left, gap_right = a[i].value-a[j].value, b[i].value-b[j].value
            if gap_left * gap_right <= 0 or min(abs(gap_left), abs(gap_right)) < 2e-4:
                return "small_or_crossing_gap"
        return None

    def sweep(self, orders, audit_stride, depth):
        for i, alpha in enumerate(orders):
            self.add(float(alpha), "base", audit=i % audit_stride == 0 or i == len(orders)-1)
        self.deeper_audit()
        for _ in range(3):
            if not self.continue_paths(sorted(self.cells)):
                break
        for _ in range(depth):
            self.label()
            active = sorted(self.cells)
            inserted = []
            for left, right in zip(active, active[1:]):
                reason = self.suspicious(left, right)
                if reason:
                    alpha = (left + right) / 2
                    self.add(alpha, reason, (left, right), audit=True)
                    inserted.append((left, alpha, right))
            if not inserted:
                break
            for left, alpha, right in inserted:
                seeds = [(p.theta, "refined_neighbor") for p in self.cells[alpha]]
                self.improve(left, seeds)
                self.improve(right, seeds)
        self.label()

    def crossing(self, left, right, a, b):
        target = self.target
        template = {key: [self.representatives(order)[key] for order in (left, right)] for key in (a, b)}
        cache = {}

        def at(alpha, adaptive):
            key = (alpha, adaptive)
            if key in cache:
                return cache[key]
            fraction = (alpha-left) / (right-left)
            fits = []
            for endpoints in template.values():
                guess = (1-fraction) * endpoints[0].theta + fraction * endpoints[1].theta
                minimum, _ = validate(target, alpha, guess, 192, tight=True, adaptive=adaptive)
                if minimum is None or distance(target, minimum.theta, guess) > .08:
                    raise ValueError("Branch did not persist during root refinement")
                fits.append(minimum)
            if distance(target, fits[0].theta, fits[1].theta) <= max(
                    1e-5, 5*sum(p.parameter_error for p in fits)):
                raise ValueError("Competing parameters are unresolved")
            result = fits[0].value-fits[1].value, fits
            cache[key] = result
            return result

        def refine(adaptive):
            def gap(alpha):
                return at(alpha, adaptive)[0]
            return brentq(gap, left, right, xtol=5e-13)

        try:
            estimate = refine(False)
            critical = refine(True)
            residual, candidates = at(critical, True)
            probes = None
            # Find the closest bracket whose signs clear independent numerical error.
            for width in (5e-8, 5e-7, 5e-6, 5e-5, 5e-4, right-left):
                lo, hi = max(left, critical-width), min(right, critical+width)
                gap_lo, p_lo = at(lo, True)
                gap_hi, p_hi = at(hi, True)
                if (gap_lo*gap_hi < 0 and abs(gap_lo) > sum(p.error for p in p_lo)
                        and abs(gap_hi) > sum(p.error for p in p_hi)):
                    probes = lo, hi, gap_lo, gap_hi
                    break
            if probes is None:
                raise ValueError("Crossing signs do not clear numerical error")
        except (ValueError, RuntimeError) as error:
            self.issues.append(dict(left=left, right=right, reason=str(error)))
            return None

        self.add(critical, "coexistence", (left, right), audit=True, dense=True)
        entries = []
        for point in self.cells[critical]:
            if target.w == .5 and point.m < -1e-6 * target.scale:
                continue
            polished, status = validate(target, critical, point.theta, 192, tight=True, adaptive=True)
            if polished is None:
                self.issues.append(dict(left=left, right=right, reason="Coexistence audit: " + status))
            else:
                entries.append(polished)
        lo, hi, gap_lo, gap_hi = probes
        error = sum(p.error for p in candidates)
        best = min((p.value for p in entries + candidates))
        global_event = best >= min(p.value for p in candidates) - max(error, 1e-10)
        winners = (a, b) if gap_lo < 0 else (b, a)
        if global_event:
            for order, branch in zip((lo, hi), winners):
                self.add(order, "crossing_side", (left, right), audit=True)
                expected = at(order, True)[1][0 if branch == a else 1]
                for entry in self.representatives_unlabeled(order):
                    if entry.value + entry.error + expected.error < expected.value:
                        global_event = False
                        break
        tied = list(candidates)
        for point in entries:
            if (abs(point.value - candidates[0].value) <= point.error + error and
                    all(distance(target, point.theta, p.theta) > 1e-5 for p in tied)):
                tied.append(point)
        members = []
        for i, p in enumerate(tied):
            label = (a, b)[i] if i < 2 else None
            members.append(dict(**self.member(p), order_left=label == winners[0],
                                order_right=label == winners[1]))
            if target.w == .5 and abs(p.m) > 1e-6 * target.scale:
                members.append(dict(**self.member(p, reflect=True), order_left=label == winners[0],
                                    order_right=label == winners[1]))
        first, last = candidates if winners[0] == a else candidates[::-1]
        jump_m = abs(last.m)-abs(first.m) if target.w == .5 else last.m-first.m
        jump_s = last.s-first.s
        slope = (gap_hi-gap_lo) / (hi-lo)
        return dict(alpha=critical, kind="transition" if global_event else "local_crossing",
                    left=lo, right=hi, gap_left=gap_lo, gap_right=gap_hi,
                    residual=residual, gap_error=error, quadrature_shift=abs(critical-estimate),
                    alpha_error=max(error/abs(slope), abs(critical-estimate), 5e-13),
                    jump_m=jump_m, jump_s=jump_s, abs_jump_m=abs(jump_m), abs_jump_s=abs(jump_s),
                    third_branch_best=min((p.value for p in entries
                                           if all(distance(target, p.theta, other.theta) > 1e-5
                                                  for other in candidates)), default=None),
                    members=members)

    def representatives_unlabeled(self, order):
        return [p for p in self.cells[order] if self.target.w != .5 or p.m >= -1e-6*self.target.scale]

    @staticmethod
    def member(point, reflect=False):
        return dict(m=-point.m if reflect else point.m, s=point.s, h=point.value,
                    parameter_error=point.parameter_error, error=point.error)

    def events(self):
        orders = sorted(self.cells)
        jobs = []
        for left, right in zip(orders, orders[1:]):
            a, b = self.representatives(left), self.representatives(right)
            if not a or not b:
                self.issues.append(dict(left=left, right=right, reason="No validated minimum"))
                continue
            best_left, best_right = min(a, key=lambda k: a[k].value), min(b, key=lambda k: b[k].value)
            common = sorted(a.keys() & b.keys())
            if best_left != best_right and not {best_left, best_right} <= set(common):
                self.issues.append(dict(left=left, right=right, reason="Best branch changed without overlap"))
            for i, j in combinations(common, 2):
                if (a[i].value-a[j].value) * (b[i].value-b[j].value) < 0:
                    jobs.append((left, right, i, j))
                elif best_left != best_right and {i, j} == {best_left, best_right}:
                    self.issues.append(dict(left=left, right=right, reason="Best branches numerically tied"))
        for index in range(1, len(orders)-1):
            left, middle, right = orders[index-1:index+2]
            groups = [self.representatives(order) for order in (left, middle, right)]
            common = set.intersection(*(set(group) for group in groups))
            for i, j in combinations(sorted(common), 2):
                gaps = [group[i].value - group[j].value for group in groups]
                precision = max(1e-10, groups[1][i].error + groups[1][j].error)
                if gaps[0]*gaps[2] > 0 and abs(gaps[1]) <= precision and (
                        abs(gaps[1]) < min(abs(gaps[0]), abs(gaps[2]))):
                    self.issues.append(dict(left=left, right=right,
                                            reason="Possible tangency within objective resolution"))
        # Keep snapshot branch IDs stable throughout root refinement.
        results = [result for job in jobs if (result := self.crossing(*job)) is not None]
        self.label()
        for event in results:
            for member in event["members"]:
                matches = self.cells[event["alpha"]]
                point = min(matches, key=lambda p: distance(self.target, p.theta,
                            np.array([member["m"], np.log(member["s"])])))
                member["branch"] = point.branch
        return results

    def coverage(self, events):
        count = sum(event["kind"] == "transition" for event in events)
        status = "unresolved" if self.issues else ("transition_detected" if count else "no_transition_detected")
        rows = []
        for alpha, entries in sorted(self.cells.items()):
            upper = min((p.value + p.error for p in entries), default=None)
            bounds = global_rectangle(self.target, upper) if upper is not None else (None, None, None)
            rows.append(dict(alpha=alpha, source=self.reasons[alpha], audit_level=self.audits.get(alpha, 0),
                             minimum_count=len(entries), global_abs_m_bound=bounds[0],
                             global_log_s_lower=bounds[1], global_log_s_upper=bounds[2]))
        return dict(status=status, transition_count=count, issues=self.issues, cells=rows)
