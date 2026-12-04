"""One-command reproduction of the Mariner 9 KSP mission experiments."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
STEMS = ('flight_20261202_094422_104567Z', 'flight_20261202_095403_832901Z',
         'flight_20261202_095639_640891Z', 'flight_20261202_100317_478465Z')
COUNTS = (1172, 596, 1525, 2427)
NAMES = tuple(s+ext for s in STEMS for ext in ('.csv', '.json'))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare(source, destination):
    """Copy only known final-flight inputs; never extract arbitrary paths."""
    destination.mkdir()
    if source.is_file():
        with ZipFile(source) as z:
            for name in NAMES:
                member = '02_Final_telemetry/'+name
                if z.namelist().count(member) != 1:
                    raise ValueError('Missing or duplicate ZIP member: '+member)
                with z.open(member) as src, (destination/name).open('wb') as dst:
                    shutil.copyfileobj(src, dst)
    else:
        folder = source/'02_Final_telemetry' if (source/'02_Final_telemetry').is_dir() else source
        for name in NAMES:
            shutil.copyfile(folder/name, destination/name)
    return {name: digest(destination/name) for name in NAMES}


def run(script, args, log, cwd=ROOT):
    print('Run:', script, flush=True)
    with log.open('w', encoding='utf-8') as f:
        result = subprocess.run([sys.executable, str(script), *map(str, args)],
                                cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{script} failed; see {log}')


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def observed(row):
    from math import degrees
    return dict(UT_s=float(row.UT_s), body=str(row.body), mass_kg=float(row.mass_kg),
                dry_mass_kg=float(row.dry_mass_kg), periapsis_alt_m=float(row.periapsis_alt_m),
                apoapsis_alt_m=float(row.apoapsis_alt_m), inclination_deg=degrees(row.inclination_rad),
                eccentricity=float(row.eccentricity))


def final_pipeline(data, out, hashes, archive_hash):
    import numpy as np
    import pandas as pd
    import matplotlib
    import scipy
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mod = ROOT/'Mariner9_validation'
    logs = out/'logs'; logs.mkdir()
    results = out/'validation'; results.mkdir()
    figs = out/'figures'; figs.mkdir()
    frames = [pd.read_csv(data/(s+'.csv')) for s in STEMS]
    if [len(d) for d in frames] != list(COUNTS) or any(len(d.columns)!=55 for d in frames):
        raise ValueError('Unexpected final telemetry row counts or schema')
    park, arrival, final = map(observed, (frames[0].iloc[-1], frames[2].iloc[-1], frames[3].iloc[-1]))
    if park['body']!='Kerbin' or final['body']!='Duna' or final['eccentricity']>=1:
        raise ValueError('Unexpected mission endpoints')
    h1 = (park['periapsis_alt_m']+park['apoapsis_alt_m'])/2000
    h2 = (final['periapsis_alt_m']+final['apoapsis_alt_m'])/2000
    run(ROOT/'Mariner9_stage2/transfer.py', ['--kerbin-alt-km', h1, '--duna-alt-km', h2,
        '--mass-kg', park['mass_kg'], '--dry-kg', park['dry_mass_kg'], '--isp-s',345,'--thrust-n',60000], out/'analytical.json')
    analytical = json.loads((out/'analytical.json').read_text(encoding='utf-8'))
    run(mod/'validate.py', [data,'--out',results], logs/'validate.txt')
    run(mod/'patched.py', [data/(STEMS[2]+'.csv')], results/'patched.json')
    run(mod/'capture.py', [data/(STEMS[3]+'.csv'),'--out',results], logs/'capture.txt')
    run(mod/'recover.py', [data/(STEMS[3]+'.csv'),'--out',results/'recovery.json'], logs/'recover.txt')
    run(mod/'figures.py', [data,'--results',results,'--out',figs], logs/'figures.txt')
    run('-m', ['unittest','-v','test_soi','test_recover'], logs/'tests.txt', cwd=mod)
    run('-m', ['unittest','-v','test_run_mission'], logs/'input_tests.txt')
    arcs = pd.read_csv(results/'arc_summary.csv')
    active = arcs[arcs.powered]; coast = arcs[(arcs.body=='Sun') & ~arcs.powered].sort_values('duration_s').iloc[-1]
    patched = json.loads((results/'patched.json').read_text())
    capture = json.loads((results/'capture.json').read_text())
    recovery = json.loads((results/'recovery.json').read_text())
    summary = dict(source_archive_sha256=archive_hash, source_files_sha256=hashes,
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__),
        observed=dict(rows=sum(COUNTS), parking=park, before_capture=arrival, final=final,
                      mass_loss_after_parking_kg=park['mass_kg']-final['mass_kg']),
        analytical=analytical,
        arc_validation=dict(arcs=len(arcs), rows=int(arcs.rows.sum()), powered_arcs=len(active),
            max_powered_final_position_error_m=float(active.position_final_m.max()),
            max_powered_final_velocity_error_m_s=float(active.velocity_final_m_s.max()),
            max_powered_final_mass_error_kg=float(active.mass_final_error_kg.abs().max()),
            solar_coast={k:float(coast[k]) for k in ('rows','duration_s','position_rms_m','position_final_m','velocity_final_m_s')}),
        patched=patched, baseline_capture=capture, recovery=recovery,
        scope='Analytic estimate and separate replay experiments, not one end-to-end trajectory. Mass recovery uses measured masses; position/velocity not fitted.')
    write_json(out/'summary.json', summary)
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.bar(['Линейная','Границы','По массе'],[x['burns'][1]['after']['velocity_m_s'] for x in recovery])
    ax.set(yscale='log',ylabel='Ошибка скорости, м/с',title='После второго торможения у Дюны')
    ax.grid(axis='y',alpha=.3); fig.tight_layout(); fig.savefig(figs/'06_recovery.png',dpi=200); plt.close(fig)
    best=recovery[-1]
    report=f'''# Сводка вычислительных экспериментов Mariner 9

Исходные данные: {sum(COUNTS)} записей финальной миссии; SHA-256 и версии библиотек в summary.json.

## Практическая миссия (KSP)
- Опорная орбита: {park['periapsis_alt_m']/1000:.3f} × {park['apoapsis_alt_m']/1000:.3f} км.
- Конечная орбита: {final['periapsis_alt_m']/1000:.3f} × {final['apoapsis_alt_m']/1000:.3f} км.
- Убыль массы после выхода на опорную орбиту: {park['mass_kg']-final['mass_kg']:.3f} кг.

## Аналитический план (идеализация)
- Гоман, круговые компланарные орбиты, мгновенные манёвры: {analytical['target_phase_deg']:.3f}°, {analytical['transfer_days_6h']:.3f} игровых суток, Δv {analytical['total_dv_m_s']:.3f} м/с.
- Высоты взяты как средние апоцентра и перицентра наблюдаемых орбит. Бюджет топлива предполагает доступность всей массы ресурсов одному двигателю с Isp 345 с и не является расчётом доступного топлива каждой ступени.

## Проверка модели
- Участков: {len(arcs)}; пригодных записей: {int(arcs.rows.sum())}; активных участков: {len(active)}.
- Солнечный пассивный участок: {coast.duration_s/21600:.3f} игровых суток; RMS координат {coast.position_rms_m:.3f} м, конечная ошибка {coast.position_final_m:.3f} м.
- Сопряжённые конические сечения после фактического разгона: оба события в наблюдаемых интервалах; ошибка положения {patched['final_position_error_m']:.6f} м при выбранном допуске (не гарантированная точность).
- Непрерывный захват: исходная конечная ошибка {capture['final_position_error_m']/1000:.3f} км; восстановление по массе {best['final']['position_m']/1000:.3f} км. Расчётная орбита {best['final_orbit']['periapsis_alt_m']/1000:.3f} × {best['final_orbit']['apoapsis_alt_m']/1000:.3f} км.
- Скорость после второго торможения: ошибка {recovery[0]['burns'][1]['after']['velocity_m_s']:.6f} → {best['burns'][1]['after']['velocity_m_s']:.6f} м/с.

## Ограничения
Это единый сценарий запуска отдельных экспериментов, а не непрерывное предсказание всей миссии с момента старта. Не моделируются атмосферный взлёт и отделение ступеней; пассивный перелёт начинается с измеренного состояния после разгона. Захват начинается с измеренного состояния у Дюны; последующие координаты и скорости используются только для проверки. В восстановлении тяги по массе расход не является независимой проверкой. Точная конечная круговая орбита KSP пока не воспроизведена. Видео и оформление отчёта — вне расчётного сценария.
'''
    (out/'summary.md').write_text(report,encoding='utf-8')


def development(out):
    folder=out/'development'; folder.mkdir()
    run(ROOT/'Mariner9_stage1/analyze.py',['--csv',ROOT/'Mariner9_stage1/data/Mariner9_test_02.csv','--out',folder/'stage1'],folder/'stage1.txt')
    run(ROOT/'Mariner9_stage3/burn.py',[],folder/'burn_demo.json')
    for sub,test in [('Mariner9_stage2','test_transfer'),('Mariner9_stage3','test_burn'),('Mariner9_telemetry','test_record')]:
        run('-m',['unittest','-v',test],folder/(test+'.txt'),cwd=ROOT/sub)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,help='Original ZIP, unpacked mission folder, or 02_Final_telemetry directory')
    p.add_argument('--out',type=Path,default=Path('mission_results'),help='New or empty output directory')
    p.add_argument('--development',action='store_true',help='Also rerun historical stage 1/3 experiments and stage 2/3/recorder tests')
    a=p.parse_args(); source=a.source.resolve(); out=a.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error('Output directory must be new or empty')
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        data=Path(temp)/'final'; hashes=prepare(source,data)
        final_pipeline(data,out,hashes,digest(source) if source.is_file() else None)
    if a.development:
        development(out)
    print('Finished:',out/'summary.md',flush=True)


if __name__=='__main__':
    main()
