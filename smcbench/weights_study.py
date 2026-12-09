"""Re-optimization under alternative objective weightings (third revision).

The weight-sensitivity analysis re-scores the designs tuned with Eq. (cost). This study instead
re-tunes the leading controllers for three strongly different weightings of the three performance
terms (same form as the re-scoring: J_w = 3 (w1 IAE_trk/N1 + w2 IAE_load/N2 + w3 TV/N3)
+ 10 rho_sat + 100 fail), with the main-study protocol (constrained, 1920 evaluations, 3 seeds),
and evaluates the best seed of each on the 200 Monte Carlo runs, ranked by the same J_w.

    python -m smcbench.weights_study          # tuning (resumable), then evaluation
    python -m smcbench.weights_study report
Writes results/weights_study_lyap.json.
"""
import os, sys, json
os.environ['PROTOCOL'] = 'lyap'
from multiprocessing import Pool
import numpy as np
from scipy import stats
from smcbench import tune as T
from smcbench.paths import RESULTS

NAMES = ['ISMC-BL', 'TSMC-BL', 'FOSMC-BL', 'STSMC']
WEIGHTS = {'tracking': (0.8, 0.1, 0.1), 'load': (0.1, 0.8, 0.1), 'smoothness': (0.1, 0.1, 0.8)}
FN = os.path.join(RESULTS, 'weights_study_lyap.json')
_base_cost = T.cost_of


def weighted_cost(w):
    def cost(log, S):
        J, r = _base_cost(log, S)
        if r is None:
            return J, r
        band = 0.005 * abs(S[1])
        N1, N2, N3 = band * S[5], band * (S[0] - S[5]), 2 * T.M['I_rated_pk'] / 1e-3
        t = log[:, 0]; iqr = log[:, 4]
        w1 = (t >= S[5] - T.mt.W_SS) & (t < S[5]); w2 = t >= S[0] - T.mt.W_SS
        TV = (np.abs(np.diff(iqr[w1])).sum() + np.abs(np.diff(iqr[w2])).sum()) / (2 * T.mt.W_SS)
        Jw = 3 * (w[0] * r['IAE_trk'] / N1 + w[1] * r['IAE_load'] / N2 + w[2] * TV / N3) + 10 * r['sat_%'] / 100
        if J >= 100:
            Jw += 100
        return Jw, r
    return cost


def tune_job(a):
    wname, name, seed = a
    T.cost_of = weighted_cost(WEIGHTS[wname])
    r = T.tune(name, seed)
    r['weighting'] = wname
    return r


def mc_job(a):
    wname, name, x = a
    from smcbench import evaluate as E
    T.cost_of = weighted_cost(WEIGHTS[wname])
    return wname, name, [r['J'] for r in E.monte_carlo(name, x)]


def load():
    return json.load(open(FN)) if os.path.exists(FN) else {'tune': [], 'mc': []}


def save(d):
    json.dump(d, open(FN, 'w'), indent=1, default=float)


def run():
    d = load()
    done = {(r['weighting'], r['name'], r['seed']) for r in d['tune']}
    jobs = [(w, n, s) for w in WEIGHTS for n in NAMES for s in range(T.NSEED) if (w, n, s) not in done]
    nw = int(os.environ.get('N_WORKERS', os.cpu_count() or 1))
    with Pool(nw) as pool:
        for r in pool.imap_unordered(tune_job, jobs):
            print(f"tune {r['weighting']:10s} {r['name']:9s} s{r['seed']} J={r['J']:.4f} {r['secs']:.0f}s", flush=True)
            d['tune'].append(r); save(d)
    # Monte Carlo: re-tuned (best seed) and main-study gains, both scored with the same J_w
    main = {}
    for r in json.load(open(os.path.join(RESULTS, 'tuning_results_lyap_final.json'))):
        if r['name'] not in main or r['J'] < main[r['name']]['J']:
            main[r['name']] = r
    done = {(m['weighting'], m['name']) for m in d['mc']}
    jobs = []
    for w in WEIGHTS:
        for n in NAMES:
            best = min((r for r in d['tune'] if r['weighting'] == w and r['name'] == n), key=lambda r: r['J'])
            if (w, n) not in done:
                jobs.append((w, n, best['x']))
            if (w, n + ' (main)') not in done:
                jobs.append((w, n + ' (main)', main[n]['x']))
    with Pool(nw) as pool:
        for w, n, J in pool.imap_unordered(lambda_mc, jobs):
            print(f"mc   {w:10s} {n:16s} median {np.median(J):.3f}", flush=True)
            d['mc'].append(dict(weighting=w, name=n, J=J)); save(d)


def lambda_mc(a):
    w, n, x = a
    _, _, J = mc_job((w, n.replace(' (main)', ''), x))
    return w, n, J


def report():
    d = load()
    for w in WEIGHTS:
        print(f"\n=== weighting {w} {WEIGHTS[w]} ===")
        for sel, lab in [(lambda n: '(main)' not in n, 're-tuned'), (lambda n: '(main)' in n, 'main-study gains')]:
            rows = [m for m in d['mc'] if m['weighting'] == w and sel(m['name'])]
            rows.sort(key=lambda m: NAMES.index(m['name'].replace(' (main)', '')))
            Jm = np.array([m['J'] for m in rows])
            rk = stats.rankdata(Jm, axis=0).mean(1)
            print(f"  {lab}: " + ', '.join(f"{m['name'].replace(' (main)', '')} {k:.2f} (med {np.median(m['J']):.3f})"
                                           for m, k in sorted(zip(rows, rk), key=lambda z: z[1])))
        for n in NAMES:
            a = [m for m in d['mc'] if m['weighting'] == w and m['name'] == n][0]['J']
            b = [m for m in d['mc'] if m['weighting'] == w and m['name'] == n + ' (main)'][0]['J']
            tj = sorted(r['J'] for r in d['tune'] if r['weighting'] == w and r['name'] == n)
            print(f"  {n:9s} train J seeds {['%.4f' % j for j in tj]}  MC median re-tuned {np.median(a):.3f} vs main {np.median(b):.3f}")


if __name__ == '__main__':
    report() if len(sys.argv) > 1 and sys.argv[1] == 'report' else run()
