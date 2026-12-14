import unittest

import numpy as np
from scipy.optimize import minimize

from experiment1.src.objective import Target, evaluate


class ObjectiveTests(unittest.TestCase):
    def test_gaussian_control(self):
        target = Target(.8, 0)
        mean, log_s = .7, np.log(1.3)
        variance = np.exp(2 * log_s)
        for alpha in [0, 1e-10, .005, .1, .5, .98, .995, 1-1e-10, 1]:
            if alpha == 0:
                expected = log_s + (1 + mean**2) / (2 * variance) - .5
            elif alpha == 1:
                expected = .5 * (variance + mean**2 - 1) - log_s
            elif alpha < .5:
                expected = (log_s + np.log1p(alpha * (1 / variance - 1)) / (2 * alpha)) / (1 - alpha)
                expected += mean**2 / (2 * (alpha + (1 - alpha) * variance))
            else:
                expected = (np.log1p((1 - alpha) * (variance - 1)) / (2 * (1 - alpha)) - log_s) / alpha
                expected += mean**2 / (2 * (alpha + (1 - alpha) * variance))
            for adaptive in [False, True]:
                ev = evaluate(target, alpha, (mean, log_s), adaptive=adaptive, nodes=192)
                self.assertAlmostEqual(ev.value, expected, places=10)
                coincident = evaluate(target, alpha, (0, 0), adaptive=adaptive)
                self.assertAlmostEqual(coincident.value, 0., places=10)

    def test_derivatives(self):
        target = Target(.8, 3)
        theta = np.array([.3, .6])
        for alpha in [0, .005, .3, .85, .995, 1]:
            ev = evaluate(target, alpha, theta, adaptive=True)
            for step in [1e-4, 3e-5]:
                grad = []
                hess = []
                for delta in np.eye(2) * step:
                    left = evaluate(target, alpha, theta - delta, adaptive=True)
                    right = evaluate(target, alpha, theta + delta, adaptive=True)
                    grad.append((right.value - left.value) / (2 * step))
                    hess.append((right.gradient - left.gradient) / (2 * step))
                np.testing.assert_allclose(ev.gradient, grad, atol=5e-7)
                np.testing.assert_allclose(ev.hessian, np.array(hess).T, atol=5e-7)

    def test_forward_optimizer(self):
        for target in [Target(.5, 3), Target(.8, 3), Target(.5, 1), Target(.99, 6)]:
            def objective(theta):
                ev = evaluate(target, 0, theta)
                return ev.value, ev.gradient
            fit = minimize(objective, [target.mu, 0.], jac=True, tol=1e-10)
            np.testing.assert_allclose(fit.x, [target.mean, np.log(target.scale)], atol=1e-7)

    def test_independent_and_reflection(self):
        for target in [Target(.5, 3), Target(.8, 3), Target(.5, 1), Target(.99, 6)]:
            for theta in [(target.mean, np.log(target.scale)), (target.mu, 0.),
                          (-target.mu, -.5), (0., np.log(2 * target.scale))]:
                for alpha in [.005, .5, .995, 1]:
                    exact = evaluate(target, alpha, theta, adaptive=True)
                    check = evaluate(target, alpha, theta, nodes=512)
                    self.assertGreaterEqual(exact.value, -1e-11)
                    self.assertAlmostEqual(check.value, exact.value, places=8)
                    reflected = evaluate(Target(1-target.w, target.mu), alpha,
                                         (-theta[0], theta[1]), adaptive=True)
                    self.assertAlmostEqual(exact.value, reflected.value, places=10)
                    np.testing.assert_allclose(exact.gradient, reflected.gradient * [-1, 1], atol=1e-10)
