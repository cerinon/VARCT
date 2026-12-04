"""Continuous Duna replay with measured thrust, no state resets (SI)."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from validate import vectors, mass_flow


def replay_capture(path):
    d = pd.read_csv(path)
    b = json.loads(path.with_suffix('.json').read_text())['bodies']['Duna']
    if not ((d.body == 'Duna') & (d.body_end == 'Duna')).all():
        raise ValueError('Expected Duna-only recording')
    if d.stage.nunique() != 1 or d.dry_mass_kg.max()-d.dry_mass_kg.min() > .1:
        raise ValueError('Staging not supported')
    if d.UT_span_s.iloc[0] != 0 or d.thrust_N.iloc[0] > .1:
        raise ValueError('Expected synchronous coast initial state')
    d = d.drop_duplicates('UT_s').reset_index(drop=True)
    t = d.UT_s.to_numpy()-d.UT_s.iloc[0]
    if np.any(np.diff(t) <= 0):
        raise ValueError('Time must increase')
    active = (d.thrust_N > .1).to_numpy()
    if not ((d.loc[active,'UT_span_s'].between(0,.1)) &
            (d.loc[active,'thrust_quality']=='single_nozzle_per_engine') &
            ~d.loc[active,'packed']).all():
        raise ValueError('Unusable thrust samples')
    starts = np.flatnonzero(active & ~np.r_[False,active[:-1]])
    ends = np.flatnonzero(active & ~np.r_[active[1:],False])
    if not len(starts) or starts[0]==0 or ends[-1]==len(d)-1:
        raise ValueError('Burns must have zero-thrust samples on both sides')
    r,v = vectors(d,'r_local_m'),vectors(d,'v_local_m_s')
    y = np.r_[r[0],v[0],d.mass_kg.iloc[0]]
    out = np.full((len(d),7),np.nan)
    out[0] = y
    prev = 0
    def limit(_,z):
        return np.linalg.norm(z[:3])-b['radius_m']-b['atmosphere_m']
    limit.terminal=True
    limit.direction=-1
    def segment(i,j,powered):
        nonlocal y
        if i==j:
            return
        tt=t[i:j+1]
        if powered:
            if np.max(np.diff(tt)) > 1:
                raise ValueError('Burn sampling gap exceeds 1 s')
            f=vectors(d.iloc[i:j+1],'thrust_est_local_N')
            q=np.array([mass_flow(s) for s in d.engines_json.iloc[i:j+1]])
            if not np.isfinite(f).all() or not np.isfinite(q).all():
                raise ValueError('Invalid thrust or flow')
        def rhs(s,z):
            a=-b['mu_m3_s2']*z[:3]/np.linalg.norm(z[:3])**3
            flow=0.
            if powered:
                a+=np.array([np.interp(s,tt,f[:,k]) for k in range(3)])/z[6]
                flow=np.interp(s,tt,q)
            return np.r_[z[3:6],a,-flow]
        sol=solve_ivp(rhs,(tt[0],tt[-1]),y,t_eval=tt,rtol=1e-10,atol=1e-7,
                      max_step=.05 if powered else 1000,events=limit)
        if not sol.success or sol.status!=0:
            raise RuntimeError('Vacuum replay stopped: '+sol.message)
        out[i:j+1]=sol.y.T
        y=sol.y[:,-1]
    for i,j in zip(starts,ends):
        segment(prev,i-1,False)
        segment(i-1,j+1,True)
        prev=j+1
    segment(prev,len(d)-1,False)
    # Only use near-synchronous rows for scoring, not for feedback.
    good=d.UT_span_s.between(0,.1).to_numpy()
    error=np.linalg.norm(out[:,:3]-r,axis=1)
    speed_error=np.linalg.norm(out[:,3:6]-v,axis=1)
    trace=pd.DataFrame(dict(elapsed_s=t,valid=good,position_error_m=error,
        velocity_error_m_s=speed_error,mass_error_kg=out[:,6]-d.mass_kg,
        actual_altitude_m=np.linalg.norm(r,axis=1)-b['radius_m'],
        model_altitude_m=np.linalg.norm(out[:,:3],axis=1)-b['radius_m']))
    def elements(z):
        r,v=z[:3],z[3:6]
        h=np.cross(r,v)
        e=np.linalg.norm(np.cross(v,h)/b['mu_m3_s2']-r/np.linalg.norm(r))
        p=np.dot(h,h)/b['mu_m3_s2']
        return dict(eccentricity=float(e),periapsis_alt_m=float(p/(1+e)-b['radius_m']),
            apoapsis_alt_m=float(p/(1-e)-b['radius_m']) if e<1 else None)
    result=dict(burns=len(starts),duration_s=float(t[-1]),scored_rows=int(good.sum()),
        final_position_error_m=float(error[-1]),final_velocity_error_m_s=float(speed_error[-1]),
        final_mass_error_kg=float(out[-1,6]-d.mass_kg.iloc[-1]),
        rms_position_error_m=float(np.sqrt(np.mean(error[good]**2))),
        actual_final_orbit=elements(np.r_[r[-1],v[-1]]),model_final_orbit=elements(out[-1]))
    return result,trace


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path)
    p.add_argument('--out',type=Path,default=Path('results'))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    result,trace=replay_capture(a.csv)
    (a.out/'capture.json').write_text(json.dumps(result,indent=2)+'\n')
    trace.to_csv(a.out/'capture_trace.csv',index=False)
    print(json.dumps(result,indent=2))
