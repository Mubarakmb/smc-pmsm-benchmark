"""Optimization-budget study (third revision of the paper): equal tuning budget per parameter.

Re-tunes every variant with an equal budget per tuned parameter, 960 evaluations per parameter
(the per-parameter budget of the two-parameter variants in the main study), i.e. 960*d evaluations
for a variant with d parameters (1.5-3 times the main budget). CSMC and STSMC (d = 2), whose budget
is unchanged by this rule, are re-tuned with twice the main budget (3840). Same DE settings and
seeds as the main study (constrained protocol). Writes results/tuning_results_lyap_budget.json.

    python -m smcbench.budget_study          # several hours on two cores (resumable)
"""
import os, sys, json
os.environ['PROTOCOL'] = 'lyap'
from multiprocessing import Pool
from smcbench import tune as T
from smcbench.paths import RESULTS

PER_PARAM = 960
N_MAIN = T.N_EVAL   # 1920, fixed before any worker changes T.N_EVAL


def budget(name):
    d = len(T.SPECS[name][2])
    return 2 * N_MAIN if d == 2 else PER_PARAM * d


def job(a):
    name, seed = a
    T.N_EVAL = budget(name)
    r = T.tune(name, seed)
    r['budget'] = T.N_EVAL
    return r


if __name__ == '__main__':
    fn = os.path.join(RESULTS, 'tuning_results_lyap_budget.json')
    names = list(T.SPECS)
    jobs = sorted([(n, s) for n in names for s in range(T.NSEED)], key=lambda j: -budget(j[0]))
    out = json.load(open(fn)) if os.path.exists(fn) else []
    done = {(r['name'], r['seed']) for r in out}
    jobs = [j for j in jobs if j not in done]
    with Pool(int(os.environ.get('N_WORKERS', os.cpu_count() or 1))) as pool:
        for r in pool.imap_unordered(job, jobs):
            print(f"{r['name']:9s} seed={r['seed']} budget={r['budget']} J={r['J']:.4f} nfev={r['nfev']} {r['secs']:.0f}s", flush=True)
            out.append(r)
            json.dump(out, open(fn, 'w'), indent=1, default=float)
