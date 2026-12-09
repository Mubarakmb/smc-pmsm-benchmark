"""FOSMC memory length: performance and cost (third revision).

Evaluates FOSMC and FOSMC-BL with the tuned gains (L_m = 2000) for memory lengths of
300, 1000, 2000, 4000 and 6000 samples (6000 spans the whole 0.6 s run, i.e. the untruncated
operator): nominal scenario and the 200 Monte Carlo runs. The per-sample cost is 2 L_m + 6
multiplications and L_m stored values. Writes results/memory_study.json.

    python -m smcbench.memory_study
"""
import json, os
os.environ['PROTOCOL'] = 'lyap'
from multiprocessing import Pool
import numpy as np
from smcbench import tune as T, evaluate as E
from smcbench.paths import RESULTS

LMS = [300, 1000, 2000, 4000, 6000]
NAMES = ['FOSMC', 'FOSMC-BL']


def job(a):
    name, lm = a
    T.LM = lm
    x = E.best_params()[name]['x']
    nom = E.evaluate(name, x, E.SCEN['E0 nominal'])[0]
    mc = [r['J'] for r in E.monte_carlo(name, x)]
    return dict(name=name, Lm=lm, nominal=nom, mc=mc)


if __name__ == '__main__':
    with Pool(int(os.environ.get('N_WORKERS', os.cpu_count() or 1))) as pool:
        out = []
        for r in pool.imap_unordered(job, [(n, l) for n in NAMES for l in LMS]):
            n = r['nominal']
            print(f"{r['name']:9s} Lm={r['Lm']:5d}: nominal J {n['J']:.4f} IAE_load {n['IAE_load']:.4f} "
                  f"dip {n['dw_max']:.3f} ess {n['ess_end']:.4f} ripple {n['Te_p2p']:.3f}; MC median J {np.median(r['mc']):.3f}", flush=True)
            out.append(r)
    json.dump(out, open(os.path.join(RESULTS, 'memory_study.json'), 'w'), indent=1, default=float)
