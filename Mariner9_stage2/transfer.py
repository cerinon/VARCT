"""First-order circular, coplanar Kerbin–Duna transfer; SI units."""
import argparse
import json
from math import sqrt, pi, degrees, radians, expm1, log, isfinite

G0 = 9.80665
MU_SUN = 1.1723328e18
MU_KERBIN = 3.5316e12
MU_DUNA = 3.0136321e11
R_KERBIN = 600000.0
R_DUNA = 320000.0
A_KERBIN = 13599840256.0
A_DUNA = 20726155264.0


def plan(h1=80000.0, h2=100000.0, phase_deg=None):
    if not all(isfinite(x) for x in (h1, h2)) or h1 < 70000 or h2 < 50000:
        raise ValueError('Parking orbits must be outside the stock atmospheres')
    r1, r2 = R_KERBIN+h1, R_DUNA+h2
    if r1 >= 84159286 or r2 >= 47921949:
        raise ValueError('Parking orbit must be inside the sphere of influence')
    a = (A_KERBIN+A_DUNA)/2
    n1 = sqrt(MU_SUN/A_KERBIN**3)
    n2 = sqrt(MU_SUN/A_DUNA**3)
    t = pi*sqrt(a**3/MU_SUN)
    phase = (pi-n2*t) % (2*pi)
    vinf1 = sqrt(MU_SUN*(2/A_KERBIN-1/a))-sqrt(MU_SUN/A_KERBIN)
    vinf2 = sqrt(MU_SUN/A_DUNA)-sqrt(MU_SUN*(2/A_DUNA-1/a))
    dv1 = sqrt(vinf1**2+2*MU_KERBIN/r1)-sqrt(MU_KERBIN/r1)
    dv2 = sqrt(vinf2**2+2*MU_DUNA/r2)-sqrt(MU_DUNA/r2)
    result = dict(transfer_axis_m=a, transfer_time_s=t, transfer_days_6h=t/21600,
                  target_phase_deg=degrees(phase), synodic_period_s=2*pi/(n1-n2),
                  departure_vinf_m_s=vinf1, arrival_vinf_m_s=vinf2,
                  departure_dv_m_s=dv1, capture_dv_m_s=dv2, total_dv_m_s=dv1+dv2)
    if phase_deg is not None:
        if not isfinite(phase_deg):
            raise ValueError('Phase must be finite')
        offset = (radians(phase_deg)-phase) % (2*pi)
        if min(offset, 2*pi-offset) < 1e-12:
            offset = 0.0
        result['wait_s'] = offset/(n1-n2)
    return result


def fuel_budget(mass, dry_mass, isp, thrust, delta_vs):
    """One stage, constant vacuum Isp/thrust, no staging or gravity losses."""
    if not all(isfinite(x) for x in (mass, dry_mass, isp, thrust)) or not (mass >= dry_mass > 0 and isp > 0 and thrust > 0):
        raise ValueError('Require mass >= dry_mass > 0, Isp > 0, thrust > 0')
    c = isp*G0
    mdot = thrust/c
    initial = mass
    burns = []
    for dv in delta_vs:
        if not isfinite(dv) or dv < 0:
            raise ValueError('Delta-v must be finite and nonnegative')
        required = -mass*expm1(-dv/c)
        feasible = required <= mass-dry_mass + 1e-9
        if not feasible:
            burns.append(dict(dv_m_s=dv, feasible=False, required_fuel_kg=required,
                              available_fuel_kg=mass-dry_mass))
            break
        mass = max(dry_mass, mass-required)
        burns.append(dict(dv_m_s=dv, feasible=True, fuel_kg=required,
                          burn_time_s=required/mdot, final_mass_kg=mass))
    return dict(initial_available_dv_m_s=c*log(initial/dry_mass),
                all_feasible=all(b['feasible'] for b in burns), burns=burns,
                remaining_fuel_kg=mass-dry_mass, remaining_dv_m_s=c*log(mass/dry_mass))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kerbin-alt-km', type=float, default=80)
    p.add_argument('--duna-alt-km', type=float, default=100)
    p.add_argument('--phase-deg', type=float, help='Current Duna longitude minus Kerbin longitude, prograde')
    p.add_argument('--mass-kg', type=float)
    p.add_argument('--dry-kg', type=float)
    p.add_argument('--isp-s', type=float)
    p.add_argument('--thrust-n', type=float)
    a = p.parse_args()
    result = plan(a.kerbin_alt_km*1000, a.duna_alt_km*1000, a.phase_deg)
    engine = (a.mass_kg, a.dry_kg, a.isp_s, a.thrust_n)
    if any(x is not None for x in engine):
        if any(x is None for x in engine):
            p.error('Provide all four engine and mass arguments')
        result['fuel'] = fuel_budget(*engine, [result['departure_dv_m_s'], result['capture_dv_m_s']])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
