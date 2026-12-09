"""Monte Carlo cost of every seed's gains for the leading variants (third revision, budget study).

The seeds of ISMC-BL and TSMC-BL reach the same training cost to within 0.02 %, but with different
gains. This script evaluates all seeds of both studies (main: 1920 evaluations; budget study) on the
same 200 Monte Carlo runs, to show how much the out-of-sample cost varies among gains that are
equivalent on the training scenario. Writes results/eval_seeds_lyap.json.

    python -m smcbench.seed_spread
"""
import os, json
os.environ['PROTOCOL'] = 'lyap'
from multiprocessing import Pool
import numpy as np
from smcbench import evaluate as E
from smcbench.paths import RESULTS

NAMES = os.environ.get('NAMES', 'ISMC-BL,TSMC-BL,FOSMC-BL').split(',')


def job(a):
    study, name, seed, x = a
    return study, name, seed, [r['J'] for r in E.monte_carlo(name, x)]


if __name__ == '__main__':
    fn = os.path.join(RESULTS, 'eval_seeds_lyap.json')
    out = json.load(open(fn)) if os.path.exists(fn) else []
    done = {(r['study'], r['name'], r['seed']) for r in out}
    jobs = []
    for study in ['final', 'budget']:
        for r in json.load(open(os.path.join(RESULTS, f'tuning_results_lyap_{study}.json'))):
            if r['name'] in NAMES and (study, r['name'], r['seed']) not in done:
                jobs.append((study, r['name'], r['seed'], r['x']))
    with Pool(int(os.environ.get('N_WORKERS', os.cpu_count() or 1))) as pool:
        for study, name, seed, J in pool.imap_unordered(job, jobs):
            out.append(dict(study=study, name=name, seed=seed, J=J))
            print(f"{study:6s} {name:9s} s{seed} median MC J {np.median(J):.3f}", flush=True)
            json.dump(out, open(fn, 'w'), indent=1, default=float)
