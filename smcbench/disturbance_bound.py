"""Lumped disturbance of the Monte Carlo runs relative to the design bound D (third revision).

Evaluates Eq. (14) of the paper, d = (psi_hat/psi) (T_L + B w)/J_hat + (psi_hat J/(psi J_hat) - 1) dw/dt,
with i_q = i_q*, for every Monte Carlo draw stored in results/eval_results_lyap_final.json
(same draws for all controllers): during the reference ramp (dw/dt = 5000 rad/s^2, no load) and
after the load step (dw/dt = 0). Prints the number of runs in which |d| exceeds D and its maximum,
overall and by inertia subgroup.

    python -m smcbench.disturbance_bound
"""
import json, os
import numpy as np
from smcbench.paths import RESULTS
from smcbench.tune import M

ACC = 5000.0


def ratio(r):
    Jh = M['J']; TR = M['T_rated']
    D = TR / Jh
    kpsi, kJ, B, w, load = r['f_psi'], r['f_J'], r['f_B'], r['w_ref'], r['load']
    ramp = abs((B * w) / (kpsi * Jh) + (kJ / kpsi - 1) * ACC)
    loaded = abs((load * TR + B * w) / (kpsi * Jh))
    return max(ramp, loaded) / D


if __name__ == '__main__':
    mc = json.load(open(os.path.join(RESULTS, 'eval_results_lyap_final.json')))['CSMC']['mc']
    q = np.array([ratio(r) for r in mc]); J = np.array([r['f_J'] for r in mc])
    for lab, m in [('all', J > 0), ('J < 1x', J < 1), ('1x <= J < 2x', (J >= 1) & (J < 2)), ('J >= 2x', J >= 2)]:
        print(f"{lab:13s} runs {m.sum():3d}: |d| > D in {np.sum(q[m] > 1):3d}, max {q[m].max():.2f} D, median of max {np.median(q[m]):.2f} D")
