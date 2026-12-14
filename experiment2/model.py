"""Mixture modality and distances between competing Gaussian fits."""

from math import asinh, hypot, log, sqrt

from experiment1.src.objective import Target


def modality_margin(w, mu):
    if mu <= 1:
        return -abs(w - .5) - (1 - mu)
    a = sqrt((mu - 1) * (mu + 1))
    # Avoid subtracting nearly equal terms when the two turning points merge.
    limit = (a**3 * (2/3 - a*a/5 + 3*a**4/28)
             if a < 1e-3 else mu*a - asinh(a))
    return limit - abs(log(w / (1 - w))) / 2


def modality(w, mu):
    margin = modality_margin(w, mu)
    if mu < 1:
        return "unimodal"
    if abs(margin) <= 5e-14:
        return "boundary"
    return "bimodal" if margin > 0 else "unimodal"


def jumps(target, first, last):
    m1, m2 = float(first["m"]), float(last["m"])
    dm = abs(abs(m2) - abs(m1)) if target.w == .5 else abs(m2 - m1)
    ds = abs(float(last["s"]) - float(first["s"]))
    wasserstein = hypot(dm, ds)
    return dict(abs_jump_m=dm, abs_jump_s=ds, w2=wasserstein, normalized_w2=wasserstein/target.scale)


def target_at(key):
    return Target(key[0]/1000, key[1]/1000)


def target_id(key):
    return f"w{key[0]:03d}_mu{key[1]:04d}"
