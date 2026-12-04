"""Replay vacuum arcs using measured thrust as input, not measured trajectory."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

G0 = 9.80665
AX = 'xyz'


def vectors(d, name):
    return d[[f'{name}_{a}' for a in AX]].to_numpy(float)


def mass_flow(s):
    return sum(e['thrust_N'] / (G0 * e['isp_s']) for e in json.loads(s)
               if e['thrust_N'] > 0)


def replay(d, mu, powered):
    t = d.UT_s.to_numpy() - d.UT_s.iloc[0]
    r, v = vectors(d, 'r_local_m'), vectors(d, 'v_local_m_s')
    m = d.mass_kg.to_numpy()
    if powered:
        f = vectors(d, 'thrust_est_local_N')
        flow = np.array([mass_flow(s) for s in d.engines_json])
    def rhs(s, y):
        a = -mu*y[:3]/np.linalg.norm(y[:3])**3
        q = 0.
        if powered:
            a += np.array([np.interp(s, t, f[:, i]) for i in range(3)])/y[6]
            q = np.interp(s, t, flow)
        return np.r_[y[3:6], a, -q]
    sol = solve_ivp(rhs, (0, t[-1]), np.r_[r[0], v[0], m[0]], t_eval=t,
                    rtol=1e-10, atol=1e-7, max_step=.25 if powered else np.inf)
    if not sol.success:
        raise RuntimeError(sol.message)
    dr = np.linalg.norm(sol.y[:3].T-r, axis=1)
    dv = np.linalg.norm(sol.y[3:6].T-v, axis=1)
    dm = sol.y[6]-m
    result = dict(body=d.body.iloc[0], powered=bool(powered), rows=len(d),
                  start_UT_s=float(d.UT_s.iloc[0]), duration_s=float(t[-1]),
                  position_rms_m=float(np.sqrt(np.mean(dr**2))), position_final_m=float(dr[-1]),
                  velocity_rms_m_s=float(np.sqrt(np.mean(dv**2))), velocity_final_m_s=float(dv[-1]),
                  mass_final_error_kg=float(dm[-1]), measured_fuel_kg=float(m[0]-m[-1]),
                  modeled_fuel_kg=float(m[0]-sol.y[6,-1]))
    trace = pd.DataFrame(dict(UT_s=d.UT_s.to_numpy(), position_error_m=dr,
                              velocity_error_m_s=dv, mass_error_kg=dm))
    return result, trace


def arcs(d, bodies):
    # Split on rejected samples, stage/body changes, engine on/off and large gaps.
    active = d.thrust_N > .1
    above = np.array([a >= bodies[b]['atmosphere_m'] for a,b in zip(d.altitude_m,d.body)])
    good = ((d.UT_span_s >= 0) & (d.UT_span_s <= .1) & (d.body == d.body_end)
            & (d.stage == d.stage_end) & above)
    good &= ~active | (~d.packed & (d.thrust_quality == 'single_nozzle_per_engine')
                       & np.isfinite(vectors(d,'thrust_est_local_N')).all(axis=1))
    gap = np.where(active, 1., np.where(d.body=='Sun', 1e7, 7200.))
    split = ((d.body != d.body.shift()) | (d.stage != d.stage.shift()) |
             (active != active.shift()) | (d.dry_mass_kg.diff().abs() > .1) |
             ((d.body != 'Sun') & ((~good) | (~good.shift(fill_value=False)))) |
             (d.UT_s.diff() < 0) | (d.UT_s.diff() > gap))
    for _, x in d[good].groupby(split.cumsum()[good]):
        x = x.drop_duplicates('UT_s')
        if len(x) < 10 or x.UT_s.iloc[-1]-x.UT_s.iloc[0] < 2:
            continue
        yield x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path, help='02_Final_telemetry directory')
    p.add_argument('--out', type=Path, default=Path('results'))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary, traces = [], []
    for f in sorted(a.data.glob('*.csv')):
        d = pd.read_csv(f)
        bodies = json.loads(f.with_suffix('.json').read_text())['bodies']
        for x in arcs(d, bodies):
            info, trace = replay(x, bodies[x.body.iloc[0]]['mu_m3_s2'], x.thrust_N.iloc[0] > .1)
            info['source'] = f.name
            info['arc'] = len(summary)+1
            summary.append(info)
            trace['arc'] = info['arc']
            traces.append(trace)
    if not summary:
        raise ValueError('No valid arcs found')
    pd.DataFrame(summary).to_csv(a.out/'arc_summary.csv', index=False)
    pd.concat(traces).to_csv(a.out/'errors.csv', index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == '__main__':
    main()
