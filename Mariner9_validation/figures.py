"""Generate report figures from final telemetry and computed validation outputs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--results',type=Path,default=Path('results'))
    p.add_argument('--out',type=Path,default=Path('figures'))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    s=pd.read_csv(a.results/'arc_summary.csv')
    e=pd.read_csv(a.results/'errors.csv')
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(a.out/(name+'.png'),dpi=200)
        plt.close(fig)
    plt.rcParams.update({'font.size':11,'axes.grid':True,'grid.alpha':.25})
    coast=s[(s.body=='Sun') & ~s.powered].sort_values('duration_s').iloc[-1]
    d=pd.read_csv(a.data/coast.source)
    d=d[(d.UT_span_s==0)&(d.body=='Sun')&(d.body_end=='Sun')]
    fig,ax=plt.subplots(figsize=(8,7))
    for key,label in [('kerbin_r_sun_m','Кербин'),('duna_r_sun_m','Дюна'),('r_sun_m','Аппарат')]:
        ax.plot(d[key+'_x']/1e9,d[key+'_z']/1e9,'.-',ms=2,label=label)
    ax.scatter(0,0,s=70,label='Кербол')
    ax.set(aspect='equal',xlabel='X, млрд м',ylabel='Z, млрд м',title='Перелёт: синхронные записи KSP, проекция XZ')
    ax.legend()
    save(fig,'01_transfer')
    d=e[e.arc==coast.arc]
    fig,ax=plt.subplots(figsize=(9,4.5))
    ax.plot((d.UT_s-d.UT_s.iloc[0])/21600,d.position_error_m,'.-')
    ax.set(xlabel='Время, игровые сутки (6 ч)',ylabel='Ошибка положения, м',title='Пассивный перелёт: RK45 против KSP')
    save(fig,'02_coast_error')
    d=s[s.powered]
    x=np.arange(len(d))
    fig,ax=plt.subplots(figsize=(9,4.8))
    ax.bar(x-.18,d.measured_fuel_kg,.36,label='KSP')
    ax.bar(x+.18,d.modeled_fuel_kg,.36,label='Модель')
    ax.set(xticks=x,xticklabels=[f'{r.body}\n№{r.arc}' for r in d.itertuples()],ylabel='Расход топлива, кг',title='Активные участки: измеренный и расчётный расход')
    ax.legend()
    save(fig,'03_fuel')
    d=pd.read_csv(a.results/'capture_trace.csv')
    d=d[d.valid]
    fig,ax=plt.subplots(figsize=(9,4.8))
    ax.plot(d.elapsed_s/21600,d.actual_altitude_m/1000,label='KSP')
    ax.plot(d.elapsed_s/21600,d.model_altitude_m/1000,label='Непрерывная модель')
    ax.set(xlabel='Время от начала записи у Дюны, игровые сутки',ylabel='Высота, км',title='Три манёвра у Дюны: без сброса начального состояния')
    ax.legend()
    save(fig,'04_capture')
    fig,ax=plt.subplots(figsize=(9,4.8))
    ax.plot(d.elapsed_s/21600,d.position_error_m/1000)
    ax.set(xlabel='Время, игровые сутки',ylabel='Ошибка положения, км',title='Накопление ошибки при непрерывном моделировании захвата')
    save(fig,'05_capture_error')


if __name__=='__main__':
    main()
