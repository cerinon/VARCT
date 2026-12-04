"""Predict Kerbin escape and Duna encounter from one post-burn KSP state."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from soi import first_entry, check_frames, check_bracket


def state(row, r, v):
    return np.array([row[f'{name}_{a}'] for name in (r, v) for a in 'xyz'])


def gravity(y, mu):
    return np.r_[y[3:6], -mu*y[:3]/np.linalg.norm(y[:3])**3]


def predict(data, rtol=1e-12):
    d = pd.read_csv(data)
    b = json.loads(data.with_suffix('.json').read_text())['bodies']
    k, s, u = (b[n]['mu_m3_s2'] for n in ('Kerbin','Sun','Duna'))
    rk, rd = b['Kerbin']['soi_m'], b['Duna']['soi_m']
    last_burn = d[(d.body=='Kerbin') & (d.thrust_N>.1)].UT_s.max()
    initial = d[(d.body=='Kerbin') & (d.body_end=='Kerbin') & d.packed &
                (d.UT_span_s==0) & (d.UT_s>last_burn) & (d.thrust_N==0)].iloc[0]
    arrival = d[(d.body=='Duna') & (d.body_end=='Duna') & (d.UT_span_s==0)].iloc[0]
    t0 = initial.UT_s
    t_obs = arrival.UT_s-t0
    x = state(initial,'r_local_m','v_local_m_s')
    p = state(initial,'kerbin_r_sun_m','kerbin_v_sun_m_s')
    q = state(initial,'duna_r_sun_m','duna_v_sun_m_s')
    frame_checks = dict(Kerbin=check_frames(initial, 'kerbin', state),
                        Duna=check_frames(arrival, 'duna', state))

    def rhs(mu):
        return lambda t,y: np.r_[gravity(y[:6],mu),gravity(y[6:12],s),gravity(y[12:18],s)]

    def escape(t,y):
        return np.linalg.norm(y[:3])-rk
    escape.terminal, escape.direction = True, 1

    def encounter(t,y):
        return np.linalg.norm(y[:3]-y[12:15])-rd
    encounter.terminal, encounter.direction = True, -1

    def solve(mu, interval, y, event=None, step=1000, require_event=True):
        sol = solve_ivp(rhs(mu),interval,y,events=event,rtol=rtol,atol=1e-7,
                        max_step=step,dense_output=True)
        if not sol.success or (require_event and event is not None and sol.status!=1):
            raise RuntimeError('Integration or expected SOI event failed: '+sol.message)
        return sol

    a = solve(k,(0,t_obs),np.r_[x,p,q],escape,500)
    y = a.y[:,-1].copy()
    y[:6] += y[6:12]
    c = solve(s,(a.t[-1],t_obs+86400),y,encounter,20000,require_event=False)
    entry = first_entry(c, rd)
    y = c.sol(entry).copy()
    y[:6] -= y[12:18]
    if entry>t_obs:
        raise RuntimeError('Predicted entry later than first recorded Duna state')
    z = solve(u,(entry,t_obs),y,step=500).y[:6,-1]
    obs = state(arrival,'r_local_m','v_local_m_s')
    # Recorded samples bracket the real events, rather than give exact event times.
    k_last = d[d.body=='Kerbin'].iloc[-1]
    sun_first = d[d.body=='Sun'].iloc[0]
    sun_last = d[d.body=='Sun'].iloc[-1]
    escape_bounds = [float(k_last.UT_s),float(sun_first.UT_end_s)]
    encounter_bounds = [float(sun_last.UT_s),float(arrival.UT_end_s)]
    check_bracket(t0+a.t[-1], escape_bounds, 'Kerbin escape')
    check_bracket(t0+entry, encounter_bounds, 'Duna entry')
    result = dict(frame_checks=frame_checks, event_brackets_passed=True, initial_sample=int(initial['sample']),initial_UT_s=float(t0),
                  escape_UT_s=float(t0+a.t[-1]),encounter_UT_s=float(t0+entry),
                  observed_escape_bracket_UT_s=[float(k_last.UT_s),float(sun_first.UT_end_s)],
                  observed_encounter_bracket_UT_s=[float(sun_last.UT_s),float(arrival.UT_end_s)],
                  comparison_UT_s=float(arrival.UT_s),
                  final_position_error_m=float(np.linalg.norm(z[:3]-obs[:3])),
                  final_velocity_error_m_s=float(np.linalg.norm(z[3:]-obs[3:])),
                  predicted_entry_radius_m=float(np.linalg.norm(y[:3])),
                  flight_time_s=float(entry),
                  rtol=rtol)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path)
    p.add_argument('--rtol',type=float,default=1e-12)
    a=p.parse_args()
    print(json.dumps(predict(a.csv,a.rtol),indent=2))


if __name__=='__main__':
    main()
