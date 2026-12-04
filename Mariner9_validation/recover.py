"""Mass-constrained Duna burn replay; positions/velocities used only for scoring."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from validate import vectors, mass_flow, G0


def intervals(t, m, q, f, mode):
    """One single-nozzle engine, constant Isp; active direction interpolated."""
    for i in range(len(t)-1):
        a, b = t[i:i+2]
        q0, q1 = q[i:i+2]
        u0, u1 = f[i:i+2].copy()
        for u in (u0, u1):
            if np.linalg.norm(u):
                u /= np.linalg.norm(u)
        if q0 == 0:
            u0 = u1.copy()
        if q1 == 0:
            u1 = u0.copy()
        loss = m[i]-m[i+1]
        if mode != 'linear' and (q0 == 0 or q1 == 0):
            rate = max(q0,q1)
            if rate <= 0 or loss < 0 or loss/rate > b-a+1e-8:
                raise ValueError('Mass-derived switch outside sample interval')
            duration = min(b-a, loss/rate)
            if q0 == 0:
                yield a,b-duration,0.,0.,u0,u1
                yield b-duration,b,rate,rate,u0,u1
            else:
                yield a,a+duration,rate,rate,u0,u1
                yield a+duration,b,0.,0.,u0,u1
        elif mode == 'mass':
            if loss < 0:
                raise ValueError('Non-monotone mass')
            rate=loss/(b-a)
            yield a,b,rate,rate,u0,u1
        else:
            yield a,b,q0,q1,u0,u1


def propagate(y,a,b,mu,rate0=0.,rate1=0.,u0=None,u1=None,c=0.,min_radius=370000.):
    if b<=a:
        return y.copy()
    def rhs(t,z):
        r=z[:3]
        g=-mu*r/np.linalg.norm(r)**3
        q=0.
        acc=np.zeros(3)
        if rate0 or rate1:
            w=(t-a)/(b-a)
            q=(1-w)*rate0+w*rate1
            u=(1-w)*u0+w*u1
            acc=c*q*u/(np.linalg.norm(u)*z[6])
        return np.r_[z[3:6],g+acc,-q,c*q*(acc/np.linalg.norm(acc)) if q>0 else np.zeros(3),acc]
    def limit(t,z):
        return np.linalg.norm(z[:3])-min_radius
    limit.terminal=True
    limit.direction=-1
    sol=solve_ivp(rhs,(a,b),y,rtol=1e-10,atol=1e-7,events=limit,max_step=1000.)
    if not sol.success or sol.status:
        raise RuntimeError(sol.message)
    return sol.y[:,-1]


def replay(path,mode):
    d=pd.read_csv(path).drop_duplicates('UT_s').reset_index(drop=True)
    body=json.loads(path.with_suffix('.json').read_text())['bodies']['Duna']
    mu=body['mu_m3_s2']
    radius=body['radius_m']+body['atmosphere_m']
    if not ((d.body=='Duna') & (d.body_end=='Duna')).all() or d.stage.nunique()!=1 or d.dry_mass_kg.max()-d.dry_mass_kg.min()>.1:
        raise ValueError('Expected single-stage Duna trajectory')
    t=d.UT_s.to_numpy()-d.UT_s.iloc[0]
    m=d.mass_kg.to_numpy();r=vectors(d,'r_local_m');v=vectors(d,'v_local_m_s')
    f=vectors(d,'thrust_est_local_N');q=np.array([mass_flow(s) for s in d.engines_json])
    active=d.thrust_N.to_numpy()>.1
    if np.any(np.diff(t)<=0) or d.UT_span_s.iloc[0]!=0 or active[0] or active[-1]:
        raise ValueError('Expected increasing time, synchronous initial state and bracketed burns')
    if not ((d.loc[active,'UT_span_s'].between(0,.1)) & (d.loc[active,'thrust_quality']=='single_nozzle_per_engine') & ~d.loc[active,'packed']).all():
        raise ValueError('Bad active samples')
    isp={e['isp_s'] for s in d.engines_json for e in json.loads(s) if e['thrust_N']>0}
    if len(isp)!=1 or any(sum(e['thrust_N']>0 for e in json.loads(s))>1 for s in d.engines_json):
        raise ValueError('Expected one active engine with constant Isp')
    c=G0*isp.pop()
    starts=np.flatnonzero(active & ~np.r_[False,active[:-1]])
    ends=np.flatnonzero(active & ~np.r_[active[1:],False])
    if len(starts)<3 or not np.isfinite(r[0]).all() or not np.isfinite(v[0]).all():
        raise ValueError('Expected at least three burns and finite initial state')
    y=np.r_[r[0],v[0],m[0],np.zeros(6)]
    prev=0;burns=[];after=[]
    def errors(y,i):
        return dict(position_m=float(np.linalg.norm(y[:3]-r[i])),velocity_m_s=float(np.linalg.norm(y[3:6]-v[i])),mass_kg=float(y[6]-m[i]))
    for i,j in zip(starts,ends):
        y=propagate(y,t[prev],t[i-1],mu,min_radius=radius)
        before=y.copy();before_error=errors(y,i-1)
        sl=slice(i-1,j+2)
        if np.max(np.diff(t[sl]))>1 or not np.isfinite(f[sl]).all():
            raise ValueError('Invalid burn data')
        for a,b,q0,q1,u0,u1 in intervals(t[sl],m[sl],q[sl],f[sl],mode):
            y=propagate(y,a,b,mu,q0,q1,u0,u1,c,min_radius=radius)
        prev=j+1;after.append((prev,y.copy()))
        burns.append(dict(before=before_error,after=errors(y,prev),observed_fuel_kg=float(m[i-1]-m[prev]),modeled_fuel_kg=float(before[6]-y[6]),impulse_N_s=(y[7:10]-before[7:10]).tolist(),thrust_dv_m_s=(y[10:13]-before[10:13]).tolist()))
    y=propagate(y,t[prev],t[-1],mu,min_radius=radius)
    h=np.cross(y[:3],y[3:6]);e=np.linalg.norm(np.cross(y[3:6],h)/mu-y[:3]/np.linalg.norm(y[:3]));p=np.dot(h,h)/mu
    result=dict(mode=mode,burns=burns,final=errors(y,len(d)-1),final_orbit=dict(periapsis_alt_m=float(p/(1+e)-body['radius_m']),apoapsis_alt_m=float(p/(1-e)-body['radius_m']) if e<1 else None))
    # Velocity-only sensitivity of the long coast after burn 2; no feedback.
    i,z=after[1]; j=starts[2]-1
    a,b=t[i],t[j]
    base=propagate(z,a,b,mu,min_radius=radius)[:3]
    er=z[:3]/np.linalg.norm(z[:3]);en=np.cross(z[:3],z[3:6]);en/=np.linalg.norm(en);et=np.cross(en,er)
    basis=np.array([er,et,en]).T
    def shifted(dv):
        w=z.copy();w[3:6]+=dv
        return propagate(w,a,b,mu,min_radius=radius)[:3]
    mat=np.column_stack([(shifted(.1*u)-shifted(-.1*u))/.2 for u in basis.T])
    dv=v[i]-z[3:6]
    result['sensitivity']=dict(duration_s=float(b-a),matrix_m_per_m_s=mat.tolist(),velocity_correction_RTN_m_s=(basis.T@dv).tolist(),linear_shift_m=float(np.linalg.norm(mat@basis.T@dv)),nonlinear_shift_m=float(np.linalg.norm(shifted(dv)-base)),original_error_m=float(np.linalg.norm(base-r[j])),velocity_only_corrected_error_m=float(np.linalg.norm(shifted(dv)-r[j])))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path)
    p.add_argument('--out',type=Path,default=Path('results/recovery.json'))
    a=p.parse_args()
    results=[replay(a.csv,mode) for mode in ('linear','edges','mass')]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
