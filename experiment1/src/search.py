"""Multistart search, candidate validation and continuation."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize, root

from .objective import evaluate

GRADIENT_TOL = 1e-7
VALUE_TOL = 1e-9


@dataclass
class Minimum:
    theta: np.ndarray
    value: float
    error: float
    gradient: float
    eig_low: float
    eig_high: float
    curvature_residual: float
    parameter_error: float
    nodes: int
    supports: int = 1
    branch: int = -1
    symmetry: int = -1

    @property
    def m(self):
        return float(self.theta[0])

    @property
    def s(self):
        return float(np.exp(self.theta[1]))


def scale_vector(target):
    return np.array([target.scale, 1.])


def distance(target, a, b):
    return np.linalg.norm((a - b) / scale_vector(target))


def initial_points(target, expanded=False):
    means = np.linspace(-target.mu, target.mu, 9 if expanded else 5)
    scales = [.7, 1., target.scale, 1.5 * target.scale]
    if expanded:
        scales += [.45, 2.5 * target.scale]
        means = np.r_[means, -1.5 * target.mu, 1.5 * target.mu]
    points = [(target.mean, np.log(target.scale)), (target.mu, 0.), (-target.mu, 0.)]
    points.extend((m, np.log(s)) for m, s in product(means, scales))
    return [np.array(point) for point in dict.fromkeys(points)]


def global_rectangle(target, upper):
    """Affinity sublevel bound, rounded outward using an incumbent margin."""
    upper = max(0., upper) + 1e-6
    threshold = np.exp(-upper / 2) / np.sqrt(target.weights).sum()
    t = threshold**2
    s_low = t / (1 + np.sqrt(1 - t**2))
    s_high = 1 / s_low
    m_high = target.mu + np.sqrt(-4 * (1 + s_high**2) * np.log(threshold))
    return m_high, np.log(s_low), np.log(s_high)


def fit(target, alpha, start, nodes, *, stationary=False, adaptive=False, tight=False):
    axes = scale_vector(target)

    def ev(scaled, hessian):
        if np.linalg.norm(scaled, np.inf) > 1e4:
            raise ValueError("Optimizer trial outside floating-point search range")
        with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
            return evaluate(target, alpha, scaled * axes, nodes=nodes, adaptive=adaptive,
                            tolerance=1e-13 if tight else 1e-11, hessian=hessian)

    try:
        if stationary:
            def fun(scaled):
                value = ev(scaled, True)
                return value.gradient * axes, value.hessian * np.outer(axes, axes)
            result = root(fun, start / axes, jac=True, tol=1e-10)
        else:
            def fun(scaled):
                value = ev(scaled, False)
                return value.value, value.gradient * axes
            result = minimize(fun, start / axes, jac=True, method="BFGS",
                              options={"gtol": 1e-10 if tight else 1e-8, "maxiter": 120})
        return result.x * axes, str(result.message), result.nfev
    except (ValueError, FloatingPointError, OverflowError) as error:
        return start, str(error), 0


def validate(target, alpha, theta, nodes=96, *, tight=False, adaptive=False):
    axes = scale_vector(target)
    gtol = GRADIENT_TOL / (100 if tight else 1)
    vtol = VALUE_TOL / (100 if tight else 1)
    seed = theta
    high = None
    for count in sorted(set([max(32, nodes // 2), nodes, max(192, nodes * 2), 384, 512])):
        try:
            if high is None:
                high = evaluate(target, alpha, seed, nodes=count)
                continue
            low = high
            if np.linalg.norm(low.gradient * axes) > gtol / 2:
                seed, _, _ = fit(target, alpha, seed, count, stationary=True, tight=tight)
                low = evaluate(target, alpha, seed, nodes=count // 2)
            high = evaluate(target, alpha, seed, nodes=count)
            error = max(abs(high.value - low.value), 2e-14)
            difference = (high.hessian - low.hessian) * np.outer(axes, axes)
            curvature_error = np.linalg.norm(difference, 2)
            residual = np.linalg.norm(high.gradient * axes)
            gradient_error = np.linalg.norm((high.gradient - low.gradient) * axes)
            if residual < gtol and error <= vtol and gradient_error <= gtol:
                break
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return None, "invalid_evaluation"
    else:
        adaptive = True

    if adaptive:
        seed, _, _ = fit(target, alpha, seed, count, stationary=True, adaptive=True, tight=tight)
        high = evaluate(target, alpha, seed, adaptive=True, tolerance=1e-13 if tight else 1e-11)
        independent = evaluate(target, alpha, seed, nodes=512)
        error = max(high.error, abs(high.value - independent.value), 2e-14)
        curvature_error = max(1e-10, np.linalg.norm(
            (high.hessian - independent.hessian) * np.outer(axes, axes), 2))
        residual = np.linalg.norm(high.gradient * axes)
        gradient_error = np.linalg.norm((high.gradient - independent.gradient) * axes)

    eig = np.linalg.eigvalsh(high.hessian * np.outer(axes, axes))
    if residual >= gtol or not np.isfinite(residual):
        return None, "nonstationary"
    if eig[0] < -max(curvature_error, 1e-9):
        return None, "saddle"
    if eig[0] <= max(curvature_error, 1e-9):
        return None, "weak_curvature"
    parameter_error = (residual + gradient_error) / eig[0]
    return Minimum(seed, high.value, error, residual, *eig,
                   high.hessian[0, 0] * np.exp(2 * seed[1]) - 1,
                   parameter_error, count), "minimum"


def audit_points(target, alpha, upper, nodes, dense=False):
    m_high, lo, hi = global_rectangle(target, upper)
    n = 31 if dense else 15
    grids = [(np.linspace(-m_high, m_high, n), np.linspace(lo, hi, n)),
             (np.linspace(-target.mu - 1, target.mu + 1, n),
              np.linspace(np.log(.45), np.log(2.5 * target.scale), n))]
    points = []
    for means, logs in grids:
        if dense:
            means = np.sort(np.r_[means, (means[:-1] + means[1:]) / 2])
            logs = np.sort(np.r_[logs, (logs[:-1] + logs[1:]) / 2])
        values = np.array([[evaluate(target, alpha, (m, log_s), nodes=nodes,
                                     hessian=False).value for log_s in logs] for m in means])
        for i, j in np.ndindex(values.shape):
            value = values[i, j]
            if value <= np.min(values[max(0, i-1):i+2, max(0, j-1):j+2]):
                points.append(np.array([means[i], logs[j]]))
    return points


def search(target, alpha, starts, nodes, minima=None):
    minima = [] if minima is None else minima
    attempts = []
    starts = list(starts)
    for start, source in starts:
        theta, message, nfev = fit(target, alpha, start, nodes)
        candidate = None
        if nfev:
            existing = next((entry for entry in minima
                             if distance(target, theta, entry.theta) < 5e-7), None)
            if existing is not None and existing.eig_low > 1e-5:
                existing.supports += 1
                candidate, status = existing, "duplicate"
            else:
                candidate, status = validate(target, alpha, theta, nodes)
                if candidate is not None:
                    duplicate = next((entry for entry in minima if
                                      distance(target, candidate.theta, entry.theta) < 1e-5
                                      and abs(candidate.value - entry.value) <= candidate.error + entry.error
                                      and (min(candidate.eig_low, entry.eig_low) > 1e-5 or
                                           distance(target, candidate.theta, entry.theta) < 5e-7)), None)
                    if duplicate is None:
                        minima.append(candidate)
                    else:
                        duplicate.supports += 1
                        candidate, status = duplicate, "duplicate"
                elif status == "weak_curvature" and source != "curvature_perturbation":
                    axes = scale_vector(target)
                    hessian = evaluate(target, alpha, theta, nodes=384).hessian * np.outer(axes, axes)
                    direction = np.linalg.eigh(hessian)[1][:, 0] * axes
                    starts.extend((theta + step * direction, "curvature_perturbation")
                                  for step in (-.02, .02))
        else:
            status = "failed"
        attempts.append(dict(alpha=alpha, source=source, start_m=start[0], start_log_s=start[1],
                             final_m=theta[0], final_log_s=theta[1], evaluations=nfev,
                             optimizer_status=message, classification=status, candidate=candidate))

    if target.w == .5:
        for minimum in list(minima):
            if abs(minimum.m) < 1e-6 * target.scale:
                continue
            reflected = minimum.theta * [-1, 1]
            if not any(distance(target, reflected, entry.theta) < 1e-5 for entry in minima):
                partner, _ = validate(target, alpha, reflected, nodes)
                if partner is not None:
                    minima.append(partner)
    minima.sort(key=lambda entry: (entry.m, entry.s))
    return minima, attempts


def match(target, previous, current, gate=.28):
    if not previous or not current:
        return []
    costs = np.array([[distance(target, a, b) for b in current] for a in previous])
    count = len(previous)
    padded = np.column_stack((np.where(costs < gate, costs, 10.), np.full((count, count), gate)))
    rows, cols = linear_sum_assignment(padded)
    return [(i, j) for i, j in zip(rows, cols) if j < len(current) and costs[i, j] < gate]
