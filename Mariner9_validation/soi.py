"""Detect inward SOI crossings inside RK45 dense-output steps."""
import numpy as np
from numpy.polynomial import Chebyshev
from scipy.optimize import brentq


def first_entry(sol, radius):
    """Find first inward crossing of moving Duna's SOI on RK45 interpolant.

    Relative position is quartic in each dense-output step. Find all
    stationary points of squared distance, then bracket the first crossing.
    Exact tangency (no interior) is not entry. Numerical resolution is finite.
    """
    nodes = np.cos(np.pi*np.arange(5)/4)
    for left, right in zip(sol.t[:-1], sol.t[1:]):
        def rel(x):
            y = sol.sol(left+(np.asarray(x)+1)*(right-left)/2)
            return (y[:3]-y[12:15])/radius

        def gap(x):
            return np.linalg.norm(rel(x))-1

        # Fit the exact quartic form of the RK45 continuous extension.
        coords = [Chebyshev.fit(nodes, v, 4, domain=[-1, 1]) for v in rel(nodes)]
        distance2 = sum(c*c for c in coords)
        roots = distance2.deriv().roots()
        interior = sorted(float(z.real) for z in roots
                          if abs(z.imag) < 1e-8 and -1 < z.real < 1)
        points = [-1., *interior, 1.]
        for a, b in zip(points[:-1], points[1:]):
            ga, gb = gap(a), gap(b)
            if ga >= 0 and gb < 0:
                x = brentq(gap, a, b, xtol=1e-13)
                return float(left+(x+1)*(right-left)/2)
    # The terminal event may end exactly at the boundary, with no inside sample.
    if sol.t_events and len(sol.t_events[0]):
        return float(sol.t_events[0][0])
    raise RuntimeError('No inward SOI crossing found')


def check_frames(row, body, state):
    local = state(row, 'r_local_m', 'v_local_m_s')
    planet = state(row, body+'_r_sun_m', body+'_v_sun_m_s')
    common = state(row, 'r_sun_m', 'v_sun_m_s')
    dr = float(np.linalg.norm((local+planet-common)[:3]))
    dv = float(np.linalg.norm((local+planet-common)[3:]))
    if not np.isfinite(dr+dv) or dr > 1 or dv > .01:
        raise ValueError('Inconsistent '+body+' reference frames')
    return dict(position_m=dr, velocity_m_s=dv)


def check_bracket(t, bounds, name):
    if not bounds[0] <= t <= bounds[1]:
        raise RuntimeError(f'{name} outside observed interval: {t}, {bounds}')
