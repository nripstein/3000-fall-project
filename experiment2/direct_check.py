"""Independent integration of H and its derivatives for two nearby stationary fits."""

from math import exp, log, pi

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import root


def integrate(theta, alpha, w, mu):
    """Integrate in x over R, using neither the sweep evaluator nor its panels."""
    m, log_s = theta
    s = exp(log_s)
    lw, lv = log(w), log(1-w)
    c = 0.5*log(2*pi)

    def terms(x):
        z = (x-m)/s
        log_p = np.logaddexp(lw - (x-mu)**2/2, lv - (x+mu)**2/2) - c
        log_q = -z*z/2 - log_s - c
        mass = exp(alpha*log_q + (1-alpha)*log_p)
        u, v = z/s, z*z-1
        return mass*np.array([1., u, v, -1/s**2 + alpha*u*u,
                              -2*u + alpha*u*v, -2*z*z + alpha*v*v])

    values, error = quad_vec(terms, -np.inf, np.inf, points=[-mu, 0, mu],
                             epsabs=2e-13, epsrel=2e-13)
    mass = values[0]
    u, v, mm, mt, tt = values[1:]/mass
    score = np.array([u, v])
    hessian = (np.array([[mm, mt], [mt, tt]]) - alpha*np.outer(score, score))/(alpha-1)
    scale = alpha*(1-alpha)
    return -log(mass)/scale, score/(alpha-1), hessian, error/(mass*scale)


def check(target, event):
    """Re-optimize on either flank and require a significant change of sign."""
    if not 0 < event["left"] < event["alpha"] < event["right"] < 1:
        raise ValueError("Expected an interior order bracket")
    paths = [next(p for p in event["members"] if p["order_"+side]) for side in ("left", "right")]
    errors, curvature, gradients = [], [], []
    result = {}
    for name in ("alpha", "left", "right"):
        alpha = event[name]

        def objective(x):
            _, g, h, _ = integrate(x, alpha, target.w, target.mu)
            return g, h

        values = []
        for member in paths:
            x = np.array([member["m"], log(member["s"])])
            if name != "alpha":
                x = root(objective, x, jac=True, tol=1e-11).x
            value, grad, hess, err = integrate(x, alpha, target.w, target.mu)
            values.append(value)
            errors.append(err)
            curvature.append(np.linalg.eigvalsh(hess)[0])
            gradients.append(np.linalg.norm(grad))
        result["diff_"+name] = values[0] - values[1]

    result.update(min_eig=min(curvature), max_grad=max(gradients), max_H_error=max(errors))
    if not (np.isfinite([*values, *errors, *curvature, *gradients]).all()
            and min(curvature) > 0 and max(gradients) < 1e-9
            and abs(result["diff_alpha"]) < 1e-10
            and result["diff_left"] < -2*max(errors)
            and result["diff_right"] > 2*max(errors)):
        raise ValueError(f"Independent integration failed: {result}")
    return result
