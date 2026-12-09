"""Peak electromagnetic torque versus the data-sheet maximum of 35 N m (third revision).

Simulates every tuned controller (constrained protocol) in all test scenarios, parameter
variations and Monte Carlo runs (same draws as smcbench.evaluate) and records the peak |T_e|,
the peak |i_q| and the time above 35 N m. With FO_AW=1, only FOSMC and FOSMC-BL in E5 are
re-run with the dedicated memory anti-windup. Writes results/torque_peaks.json and prints a summary.

    python -m smcbench.torque_peaks
"""
import json, os, subprocess, sys
os.environ.setdefault('PROTOCOL', 'lyap')
from multiprocessing import Pool
import numpy as np
from smcbench import evaluate as E
from smcbench.paths import RESULTS

TMAX = 35.0


def peaks(log, Ts=1e-4):
    te, iq = np.abs(log[:, 7]), np.abs(log[:, 5])
    return dict(Te=float(te.max()), iq=float(iq.max()), ms_above=float((te > TMAX).sum() * Ts * 1e3))


def job(n):
    x = E.best_params()[n]['x']; rows = []
    for k, S in E.SCEN.items():
        rows.append(dict(set='scen', case=k, **peaks(E.evaluate(n, x, S)[1])))
    for k, f in E.PVAR.items():
        rows.append(dict(set='pvar', case=k, **peaks(E.evaluate(n, x, E.SCEN['E0 nominal'], Pp=E.plant(**f))[1])))
    rng = np.random.default_rng(0)
    for i in range(200):
        l = None
        f = dict(Rs=rng.uniform(0.8, 1.5), Ld=(l := rng.uniform(0.8, 1.2)), Lq=l, psi=rng.uniform(0.9, 1.0),
                 J=rng.uniform(0.5, 3.0), B=rng.uniform(0, 0.003))
        S = E.scen(w=rng.uniform(0.1, 1.0) * E.WR, load=rng.uniform(0.0, 1.5))
        rows.append(dict(set='mc', case=i, **peaks(E.evaluate(n, x, S, Pp=E.plant(**f), noise=0.02, seed=i + 1)[1])))
    return n, rows


if __name__ == '__main__':
    if os.environ.get('FO_AW') == '1':
        b = E.best_params()
        for n in ['FOSMC', 'FOSMC-BL']:
            p = peaks(E.evaluate(n, b[n]['x'], E.SCEN['E5 saturation'])[1])
            print(f"FO_AW {n:9s} E5: peak T_e {p['Te']:.1f} N m, peak i_q {p['iq']:.1f} A, {p['ms_above']:.1f} ms above {TMAX} N m")
        sys.exit()
    with Pool(int(os.environ.get('N_WORKERS', os.cpu_count() or 1))) as pool:
        out = dict(pool.map(job, list(E.best_params())))
    json.dump(out, open(os.path.join(RESULTS, 'torque_peaks.json'), 'w'), indent=1)
    for n, rows in out.items():
        e5 = [r for r in rows if r['case'] == 'E5 saturation'][0]
        rest = max(r['Te'] for r in rows if r['case'] != 'E5 saturation')
        print(f"{n:9s} E5: peak T_e {e5['Te']:.1f} N m, peak i_q {e5['iq']:.1f} A, {e5['ms_above']:.1f} ms above {TMAX} N m;"
              f" all other cases: peak T_e {rest:.2f} N m")
    subprocess.run([sys.executable, '-m', 'smcbench.torque_peaks'], env=dict(os.environ, FO_AW='1'))
