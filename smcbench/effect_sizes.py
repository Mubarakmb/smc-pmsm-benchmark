"""Paired effect sizes for the leading controllers (third revision).

For each pair of ISMC-BL, TSMC-BL and FOSMC-BL over the same 200 Monte Carlo runs:
Wilcoxon signed-rank test with Holm correction over the three pairs, matched-pairs rank-biserial
correlation, share of runs won, median paired cost ratio with a 95 % bootstrap confidence interval,
and the median paired differences of the speed dip and the torque ripple with bootstrap intervals.

    python -m smcbench.effect_sizes
"""
import json, os
import numpy as np
from scipy import stats
from smcbench.paths import RESULTS

PAIRS = [('ISMC-BL', 'TSMC-BL'), ('ISMC-BL', 'FOSMC-BL'), ('TSMC-BL', 'FOSMC-BL')]
B = 10000


def boot_ci(f, n, rng):
    v = np.array([f(rng.integers(0, n, n)) for _ in range(B)])
    return np.percentile(v, [2.5, 97.5])


def rank_biserial(d):
    d = d[d != 0]
    r = stats.rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


if __name__ == '__main__':
    R = json.load(open(os.path.join(RESULTS, 'eval_results_lyap_final.json')))
    rng = np.random.default_rng(0)
    g = lambda n, k: np.array([r[k] for r in R[n]['mc']], float)
    rows, ps = [], []
    for a, b in PAIRS:
        Ja, Jb = g(a, 'J'), g(b, 'J')
        p = stats.wilcoxon(Ja, Jb).pvalue
        ratio = Ja / Jb
        dd = g(a, 'dw_max') - g(b, 'dw_max')
        dt = g(a, 'Te_p2p') - g(b, 'Te_p2p')
        n = len(Ja)
        rows.append(dict(
            pair=f'{a} vs {b}', p=p, r_rb=rank_biserial(Jb - Ja), win=np.mean(Ja < Jb),
            win_ci=boot_ci(lambda i: np.mean(Ja[i] < Jb[i]), n, rng),
            ratio=np.median(ratio), ratio_ci=boot_ci(lambda i: np.median(ratio[i]), n, rng),
            ddip=np.median(dd), ddip_ci=boot_ci(lambda i: np.median(dd[i]), n, rng),
            dTe=np.median(dt), dTe_ci=boot_ci(lambda i: np.median(dt[i]), n, rng),
            dip_a=np.median(g(a, 'dw_max')), dip_b=np.median(g(b, 'dw_max')),
            Te_a=np.median(g(a, 'Te_p2p')), Te_b=np.median(g(b, 'Te_p2p'))))
        ps.append(p)
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    for r, pa in zip(rows, adj):
        print(f"{r['pair']:22s} Holm p={pa:.1e}  rank-biserial={r['r_rb']:+.2f}  "
              f"first better in {100*r['win']:.0f} % [{100*r['win_ci'][0]:.0f}, {100*r['win_ci'][1]:.0f}]  "
              f"median J ratio {r['ratio']:.3f} [{r['ratio_ci'][0]:.3f}, {r['ratio_ci'][1]:.3f}]")
        print(f"{'':22s} speed dip {r['dip_a']:.3f} vs {r['dip_b']:.3f} rad/s, median paired diff {r['ddip']:+.3f} "
              f"[{r['ddip_ci'][0]:+.3f}, {r['ddip_ci'][1]:+.3f}];  torque ripple {r['Te_a']:.3f} vs {r['Te_b']:.3f} N m, "
              f"diff {r['dTe']:+.3f} [{r['dTe_ci'][0]:+.3f}, {r['dTe_ci'][1]:+.3f}]")
