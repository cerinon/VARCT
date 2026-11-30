"""Finite-duration vacuum burn around one central body. All inputs in SI."""
from dataclasses import dataclass
import argparse
import json
from math import isfinite, log, sqrt
import numpy as np
from scipy.integrate import solve_ivp

G0 = 9.80665


@dataclass(frozen=True)
class Engine:
    thrust: float
    isp: float
    dry_mass: float

    def __post_init__(self):
        if not all(isfinite(x) for x in (self.thrust, self.isp, self.dry_mass)):
            raise ValueError('Engine parameters must be finite')
        if self.thrust < 0 or self.isp <= 0 or self.dry_mass <= 0:
            raise ValueError('Require thrust >= 0, Isp > 0, dry_mass > 0')

    @property
    def mdot(self):
        return self.thrust / (self.isp * G0)


@dataclass
class Result:
    t: np.ndarray
    y: np.ndarray  # rows: x, y, z, vx, vy, vz, mass
    powered_time: float
    status: str


def propagate(state, duration, mu, engine, direction='prograde', min_radius=0.,
              rtol=1e-10, atol=1e-7, max_step=10.):
    """Burn for duration or until dry mass; coast thereafter. Stop at min_radius.

    direction: instantaneous prograde/retrograde or fixed inertial 3-vector.
    No atmosphere, staging, attitude dynamics, or SOI changes.
    """
    y0 = np.asarray(state, dtype=float)
    if y0.shape != (7,) or not np.isfinite(y0).all():
        raise ValueError('State must contain seven finite components')
    if not all(isfinite(x) for x in (duration, mu, min_radius, rtol, atol, max_step)):
        raise ValueError('Integration parameters must be finite')
    if duration < 0 or mu < 0 or min_radius < 0 or min(rtol, atol, max_step) <= 0:
        raise ValueError('Invalid integration parameters')
    if y0[6] < engine.dry_mass or np.linalg.norm(y0[:3]) <= min_radius:
        raise ValueError('Invalid initial mass or radius')
    if isinstance(direction, str):
        if direction not in ('prograde', 'retrograde'):
            raise ValueError('Unknown direction')
        fixed = None
    else:
        fixed = np.asarray(direction, dtype=float)
        if fixed.shape != (3,) or not np.isfinite(fixed).all() or np.linalg.norm(fixed) == 0:
            raise ValueError('Direction must be a nonzero finite vector')
        fixed = fixed / np.linalg.norm(fixed)

    def rhs(powered):
        def f(t, y):
            r, v, mass = y[:3], y[3:6], y[6]
            gravity = -mu*r/np.linalg.norm(r)**3 if mu else np.zeros(3)
            if not powered:
                return np.r_[v, gravity, 0.]
            if fixed is None:
                speed = np.linalg.norm(v)
                if speed < 1e-12:
                    raise ValueError('Prograde/retrograde undefined at zero speed')
                u = v/speed * (1 if direction == 'prograde' else -1)
            else:
                u = fixed
            return np.r_[v, gravity + engine.thrust/mass*u, -engine.mdot]
        return f

    def boundary(t, y):
        return np.linalg.norm(y[:3]) - min_radius
    boundary.terminal = True
    boundary.direction = -1

    burn_end = min(duration, (y0[6]-engine.dry_mass)/engine.mdot) if engine.mdot else 0.
    times, states = [0.], [y0.copy()]
    powered_time = 0.
    for start, end, powered in ((0., burn_end, True), (burn_end, duration, False)):
        if end <= start:
            continue
        sol = solve_ivp(rhs(powered), (start, end), states[-1], method='RK45',
                        rtol=rtol, atol=atol, max_step=max_step,
                        events=boundary if min_radius > 0 else None)
        if not sol.success:
            raise RuntimeError(sol.message)
        if powered:
            powered_time = float(sol.t[-1])
            # Exact constant mass-flow law, including a terminal boundary event.
            sol.y[6] = np.maximum(engine.dry_mass, y0[6]-engine.mdot*sol.t)
        times.extend(sol.t[1:])
        states.extend(sol.y.T[1:])
        if sol.status == 1:
            return Result(np.array(times), np.array(states), powered_time, 'radius_limit')
    return Result(np.array(times), np.array(states), powered_time, 'completed')


def orbital_elements(state, mu):
    """Osculating two-body elements; apoapsis None for unbound orbits."""
    if mu <= 0:
        raise ValueError('Positive mu required')
    r, v = np.asarray(state[:3]), np.asarray(state[3:6])
    radius = np.linalg.norm(r)
    h = np.cross(r, v)
    e = np.linalg.norm(np.cross(v, h)/mu-r/radius)
    energy = float(np.dot(v, v)/2-mu/radius)
    p = float(np.dot(h, h)/mu)
    return dict(energy_j_kg=energy, eccentricity=float(e), periapsis_m=p/(1+e),
                apoapsis_m=p/(1-e) if energy < 0 and e < 1 else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--thrust-n', type=float, default=60000.)
    p.add_argument('--isp-s', type=float, default=320.)
    p.add_argument('--mass-kg', type=float, default=6000.)
    p.add_argument('--dry-kg', type=float, default=3000.)
    p.add_argument('--duration-s', type=float, default=60.)
    p.add_argument('--alt-km', type=float, default=80.)
    p.add_argument('--direction', choices=['prograde', 'retrograde'], default='prograde')
    a = p.parse_args()
    mu, radius = 3.5316e12, 600000+a.alt_km*1000
    if radius <= 670000:
        p.error('Initial altitude must be above the atmosphere (70 km)')
    state = [radius, 0, 0, 0, sqrt(mu/radius), 0, a.mass_kg]
    e = Engine(a.thrust_n, a.isp_s, a.dry_kg)
    result = propagate(state, a.duration_s, mu, e, a.direction, min_radius=670000.)
    end = result.y[-1]
    print(json.dumps(dict(status=result.status, elapsed_s=float(result.t[-1]),
                          powered_time_s=result.powered_time, fuel_kg=state[6]-end[6],
                          ideal_engine_dv_m_s=e.isp*G0*log(state[6]/end[6]),
                          final_state=end.tolist(), initial_orbit=orbital_elements(state, mu),
                          final_orbit=orbital_elements(end, mu)), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
