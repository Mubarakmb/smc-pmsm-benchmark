"""Report of the optimization-budget study (third revision).

Compares the main study (1920 evaluations per run) with the equal-per-parameter budget study
(smcbench.budget_study): training cost per seed, Monte Carlo mean ranks (Friedman), and the
agreement of the two rankings (Kendall tau).

    TAG=_budget python -m smcbench.evaluate      # evaluates the re-tuned gains (about 15 min)
    python -m smcbench.budget_report
"""
import json, os
import numpy as np
from scipy import stats
from smcbench.paths import RESULTS

ORDER = ['CSMC', 'ISMC', 'TSMC', 'ASMC', 'FOSMC', 'CSMC-BL', 'ISMC-BL', 'TSMC-BL', 'ASMC-BL', 'FOSMC-BL', 'STSMC']


def load(fn):
    return json.load(open(os.path.join(RESULTS, fn)))


def ranks(ev):
    Jm = np.array([[r['J'] for r in ev[n]['mc']] for n in ORDER])
    chi2, p = stats.friedmanchisquare(*Jm)
    return np.mean(stats.rankdata(Jm, axis=0), axis=1), chi2, p, Jm


if __name__ == '__main__':
    t0, t1 = load('tuning_results_lyap_final.json'), load('tuning_results_lyap_budget.json')
    print('Training cost J per seed: main study -> budget study (budget = evaluations per run)')
    for n in ORDER:
        a = sorted((r['seed'], r['J']) for r in t0 if r['name'] == n)
        b = sorted((r['seed'], r['J'], r['budget']) for r in t1 if r['name'] == n)
        best0, best1 = min(j for _, j in a), min(j for _, j, _ in b)
        print(f"{n:9s} budget {b[0][2]:5d}  " + '  '.join(f"s{s}: {j0:.4f}->{j1:.4f}" for (s, j0), (_, j1, _) in zip(a, b))
              + f"   best {best0:.4f}->{best1:.4f} ({100 * (best1 / best0 - 1):+.1f} %)")

    e0, e1 = load('eval_results_lyap_final.json'), load('eval_results_lyap_budget.json')
    r0, c0, p0, J0 = ranks(e0)
    r1, c1, p1, J1 = ranks(e1)
    print(f"\nFriedman: main chi2={c0:.1f} p={p0:.1e};  budget chi2={c1:.1f} p={p1:.1e}")
    print('Monte Carlo mean rank (1 = best) and median J: main -> budget')
    for i in np.argsort(r0):
        n = ORDER[i]
        print(f"{n:9s} rank {r0[i]:5.2f} -> {r1[i]:5.2f}   median J {np.median(J0[i]):.3f} -> {np.median(J1[i]):.3f}")
    tau, pt = stats.kendalltau(r0, r1)
    o0 = [ORDER[i] for i in np.argsort(r0)]
    o1 = [ORDER[i] for i in np.argsort(r1)]
    print(f"\nKendall tau between the two rankings: {tau:.3f} (p={pt:.1e})")
    print('main  :', ' > '.join(o0))
    print('budget:', ' > '.join(o1))
    # joint ranking: each variant tuned with the larger budget vs. its main-study gains, per MC run
    imp = [(ORDER[i], 100 * np.mean(J1[i] < J0[i])) for i in range(len(ORDER))]
    print('\nShare of MC runs in which the re-tuned gains give a lower cost than the main-study gains:')
    print(', '.join(f"{n} {s:.0f} %" for n, s in imp))
    sc = list(e0[ORDER[0]]['scen'])
    print('\nScenario cost J: main -> budget')
    for n in ORDER:
        print(f"{n:9s} " + '  '.join(f"{s.split()[0]}{'' if not s.startswith('E3') else s.split()[-1]}: "
                                     f"{e0[n]['scen'][s]['J']:.3f}->{e1[n]['scen'][s]['J']:.3f}" for s in sc))
