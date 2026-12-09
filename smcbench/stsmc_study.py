"""STSMC: gains, torque ripple and speed regulation (third revision).

Scales the tuned STSMC gains (constrained protocol, t_r = 5 ms) as k2 = s k2*, k1 = sqrt(s) k1*,
which keeps the shape of the law; s = 0.25 and 0.1 correspond to the gain condition for load-rise
times of 20 and 50 ms (C ~ 1/t_r). Each gain set is simulated in the nominal scenario for load-rise
times of 5, 20 and 50 ms and sampling periods of 50, 100 and 200 us. Reports the steady-state
torque ripple (N m p-p), the speed dip (rad/s) and the load IAE (rad). Writes results/stsmc_study.json.

    python -m smcbench.stsmc_study
"""
import json, os
os.environ['PROTOCOL'] = 'lyap'
import numpy as np
from smcbench import tune as T, config as cf, evaluate as E
from smcbench.paths import RESULTS

SCALES = [0.03, 0.1, 0.25, 0.5, 1.0, 2.0]
TRS = [5e-3, 20e-3, 50e-3]
TSS = [50e-6, 100e-6, 200e-6]

if __name__ == '__main__':
    x = E.best_params()['STSMC']['x']
    k1, k2 = T.build('STSMC', x)[2][:2]
    out = []
    for s in SCALES:
        xs = [np.sqrt(s) * k1, s * k2]
        for tr in TRS:
            S = cf.scenario_vec(T=0.6, wref=E.WR, acc=5000.0, TL1=E.TR, TLt=0.3, TLr=tr)
            for Ts in TSS:
                Dv = cf.drive_vec(dict(cf.DRIVE, Vdc=T.M['Vdc'], Imax=T.M['I_max_pk'], quant=20, Tsc=Ts), T.M)
                J, r = T.cost_of(T.run('STSMC', xs, S=S, Dv=Dv, protocol='free'), S)
                row = dict(scale=s, k1=xs[0], k2=xs[1], k2_over_C=xs[1] / T.C_DOT, tr=tr, Ts=Ts, J=J,
                           Te_p2p=r['Te_p2p'] if r else np.nan, dw_max=r['dw_max'] if r else np.nan,
                           IAE_load=r['IAE_load'] if r else np.nan)
                out.append(row)
                print(f"s={s:4.2f} k2/C={row['k2_over_C']:5.2f} tr={tr*1e3:2.0f}ms Ts={Ts*1e6:3.0f}us: "
                      f"ripple {row['Te_p2p']:6.3f}  dip {row['dw_max']:5.2f}  IAE_load {row['IAE_load']:.4f}  J {J:.3f}", flush=True)
    json.dump(out, open(os.path.join(RESULTS, 'stsmc_study.json'), 'w'), indent=1, default=float)
