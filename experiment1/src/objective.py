"""Deterministic divergence, gradient and Hessian for a two-Gaussian mixture."""

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import roots_hermitenorm, roots_legendre

LOG_NORMALIZER = np.log(2 * np.pi) / 2


@lru_cache
def normal_rule(nodes):
    x, weights = roots_hermitenorm(nodes)
    return x, weights / weights.sum()


@lru_cache
def legendre_rule(nodes):
    return roots_legendre(nodes)


@dataclass(frozen=True)
class Target:
    w: float
    mu: float

    def __post_init__(self):
        if not (0 < self.w < 1 and np.isfinite(self.mu) and self.mu >= 0):
            raise ValueError("Expected 0 < w < 1 and finite mu >= 0")

    @cached_property
    def centers(self):
        return np.array([self.mu, -self.mu])

    @cached_property
    def weights(self):
        return np.array([self.w, 1 - self.w])

    @cached_property
    def log_weights(self):
        return np.log(self.weights)

    @property
    def mean(self):
        return (2 * self.w - 1) * self.mu

    @property
    def scale(self):
        return np.sqrt(1 + 4 * self.w * (1 - self.w) * self.mu**2)

    @cached_property
    def split(self):
        return (self.log_weights[1] - self.log_weights[0]) / (2 * self.mu) if self.mu else 0.

    def log_components(self, x):
        return self.log_weights - .5 * (np.asarray(x)[..., None] - self.centers)**2 - LOG_NORMALIZER

    def log_density(self, x):
        a, b = np.moveaxis(self.log_components(x), -1, 0)
        return np.logaddexp(a, b)

    @cached_property
    def entropy_term(self):
        def integrand(x):
            log_p = self.log_density(x)
            return np.array([np.exp(log_p) * log_p])
        return integrate_panels(integrand, self.centers, [1, 1], self.split, 1e-12)[0][0]


def integrate_panels(fun, centers, scales, split, tolerance):
    centers = np.asarray(centers)
    scales = np.asarray(scales)
    points = np.unique(np.r_[((centers[:, None] + scales[:, None] *
                               np.array([-8, -3, 0, 3, 8])).ravel()), split])
    edges = np.r_[-np.inf, points, np.inf]
    value = error = 0.
    for left, right in zip(edges[:-1], edges[1:]):
        part, estimate = quad_vec(fun, left, right, epsabs=tolerance / len(edges),
                                  epsrel=2e-13, limit=100)
        value = value + part
        error += estimate
    return value, error


@dataclass
class Evaluation:
    value: float
    gradient: np.ndarray
    hessian: np.ndarray | None
    error: float = 0.


def moments(weight, score, jacobian, hessian):
    if hessian:
        second = jacobian + score[..., :, None] * score[..., None, :]
        return weight[..., None] * np.concatenate(
            (np.ones_like(weight)[..., None], score, second.reshape(weight.shape + (4,))), axis=-1)
    return weight[..., None] * np.concatenate((np.ones_like(weight)[..., None], score), axis=-1)


def evaluate(target, alpha, theta, *, nodes=96, adaptive=False, hermite=False, tolerance=1e-11, hessian=True):
    """Evaluate H, with analytic continuous-integral derivatives in (m, log_s)."""
    mean, log_s = theta
    if not (0 <= alpha <= 1 and np.isfinite(mean) and -30 < log_s < 30):
        raise ValueError("Nonfinite parameters, unsafe scale or invalid alpha")
    scale = np.exp(log_s)
    if alpha == 0:
        delta = mean - target.mean
        inv = 1 / scale**2
        second = target.scale**2 + delta**2
        value = target.entropy_term + LOG_NORMALIZER + log_s + .5 * second * inv
        gradient = np.array([delta * inv, 1 - second * inv])
        curvature = np.array([[inv, -2 * delta * inv], [-2 * delta * inv, 2 * second * inv]])
        return Evaluation(value, gradient, curvature if hessian else None)

    beta = 1 - alpha
    variance = 1 / (alpha / scale**2 + beta)
    centers = variance * (alpha * mean / scale**2 + beta * target.centers)
    width = np.sqrt(variance)
    log_mass = (beta * target.log_weights - alpha * log_s + np.log(width)
                - .5 * alpha * beta * variance / scale**2 * (mean - target.centers)**2)
    # The same tilted density can be integrated in x or under Gaussian envelopes.
    near_zero = alpha <= .01
    near_one = beta <= .01

    def terms(x, base=None):
        z = (x - mean) / scale
        log_q = -.5 * z**2 - LOG_NORMALIZER - log_s
        components = target.log_components(x)
        log_p = np.logaddexp(components[..., 0], components[..., 1])
        log_ratio = log_q - log_p
        log_tilt = alpha * log_q + beta * log_p

        if near_one:
            # Fixed standard-normal coordinate removes division by a small beta
            # from both parameter derivatives.
            imbalance = np.tanh(target.mu * (x - target.split))
            slope = x - target.mu * imbalance
            curvature = 1 - target.mu**2 * (1 - imbalance**2)
            displacement = x - mean
            score = np.stack((slope, -1 + slope * displacement), axis=-1)
            jac = None
            if hessian:
                cross = curvature * displacement
                jac = np.stack((curvature, cross, cross,
                                cross * displacement + slope * displacement), axis=-1)
                jac = jac.reshape(x.shape + (2, 2))
            log_base = 0. if base is None else base
            if beta == 0:
                pack = moments(np.exp(log_q - log_base), score, jac, hessian)
                if hessian:
                    pack[..., 3:] = (np.exp(log_q - log_base)[..., None, None] * jac).reshape(x.shape + (4,))
                pack[..., 0] = np.exp(log_q - log_base) * log_ratio
                return pack
            pack = moments(np.exp(log_tilt - log_base), score, jac, False)
            if hessian:
                second = jac - beta * score[..., :, None] * score[..., None, :]
                pack = np.concatenate((pack, (pack[..., :1] * second.reshape(x.shape + (4,)))), axis=-1)
            log_delta = -beta * log_ratio
            pack[..., 0] = stable_difference(log_q - log_base, log_delta) / beta
            return pack

        score = np.stack((z / scale, z**2 - 1), axis=-1)
        jac = None
        if hessian:
            cross = -2 * z / scale
            jac = np.stack((np.full_like(z, -1 / scale**2), cross, cross, -2 * z**2), axis=-1)
            jac = jac.reshape(x.shape + (2, 2))
            jac = jac + (alpha - 1) * score[..., :, None] * score[..., None, :]
        log_base = 0. if base is None else base
        pack = moments(np.exp(log_tilt - log_base), score, jac, hessian)
        if near_zero:
            pack[..., 0] = stable_difference(log_p - log_base, alpha * log_ratio) / alpha
        return pack

    if adaptive:
        def integrand(x):
            return terms(np.asarray(x))
        totals, error = integrate_panels(integrand, np.r_[centers, target.centers, mean],
                                         [width, width, 1, 1, scale], target.split, tolerance)
    elif not hermite:
        error = 0.
        gaussian_centers = np.r_[centers, target.centers, mean]
        widths = np.array([width, width, 1., 1., scale])
        window = np.array([-12., -6., -3., 0., 3., 6., 12.])
        points = (gaussian_centers[:, None] + widths[:, None] * window).ravel()
        split_points = target.split + np.array([-8., -3., -1., 0., 1., 3., 8.]) / max(1., target.mu)
        points = np.unique(np.r_[points, split_points])
        halves = np.diff(points) / 2
        midpoints = points[:-1] + halves
        z, weights = legendre_rule(max(8, nodes // 8))
        x = midpoints[:, None] + halves[:, None] * z
        totals = np.sum((halves[:, None] * weights)[..., None] * terms(x), axis=(0, 1))
    else:
        error = 0.
        z, weights = normal_rule(nodes)
        if near_zero:
            x = target.centers[:, None] + z
            base = target.log_density(x)
            mixture_weights = target.weights
        elif near_one:
            x = mean + scale * z
            base = -.5 * z**2 - LOG_NORMALIZER - log_s
            mixture_weights = 1.
        else:
            x = centers[:, None] + width * z
            base = np.logaddexp.reduce(alpha * (-.5 * ((x - mean) / scale)**2 -
                                                    LOG_NORMALIZER - log_s)[..., None]
                                      + beta * target.log_components(x), axis=-1)
            mixture_weights = np.exp(log_mass)
        quadrature_weights = np.asarray(mixture_weights)[..., None] * weights
        totals = np.sum(quadrature_weights[..., None] * terms(x, base),
                        axis=tuple(range(x.ndim)))

    if alpha == 1:
        return Evaluation(totals[0], totals[1:3], totals[3:].reshape(2, 2) if hessian else None, error)
    if near_zero or near_one:
        delta = alpha if near_zero else beta
        mass = 1 + delta * totals[0]
        value = -np.log1p(delta * totals[0]) / (alpha * beta)
        objective_error = error * delta / (alpha * beta * mass)
    else:
        mass = totals[0]
        value = -np.log(mass) / (alpha * beta)
        objective_error = error / (alpha * beta * mass)
    score = totals[1:3] / mass
    gradient = score / alpha if near_one else -score / beta
    curvature = None
    if hessian:
        second = totals[3:].reshape(2, 2) / mass
        outer = np.outer(score, score)
        curvature = (second + beta * outer) / alpha if near_one else -(second - alpha * outer) / beta
    return Evaluation(value, gradient, curvature, objective_error)


def stable_difference(log_base, delta):
    """Return exp(log_base) * expm1(delta) without a large exp(delta)."""
    return np.sign(delta) * np.exp(log_base + np.maximum(delta, 0)) * (-np.expm1(-np.abs(delta)))
