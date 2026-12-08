"""Number of zeros along the path sigma = 1/kappa and at large kappa (Fig. 7(a)).
Output: scan_ideal_path.json.
"""
import numpy as np, json, time
from gkp_stellar import *
x0 = -ell/4; t0 = time.time(); res = {}
def sigma_of_a(a): return (ell/np.pi)*np.sqrt((a-0.5)/2)
W1 = np.arange(-4, 5); W2 = np.arange(-10, 11)
def count(sg, kap):
    return int(robust_count(Stellar(*exact(sg, kap, x0, K=40, NGL=2048)), W1, W2).sum())
# joint limit sigma = 1/kappa (units with ell = 2 sqrt(pi))
for kr in [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]:
    kap = kr*ell; sg = 1/kap
    n = count(sg, kap); res.setdefault("ideal_path", []).append([kr, sg/ell, n]); print("ideal", kr, round(sg/ell,4), n, round(time.time()-t0), flush=True)
json.dump(res, open("scan_ideal_path.json", "w"), indent=1)
# extension of the fixed-width scans to larger kappa
for name, sg in [("detuned+0.0005", sigma_of_a(2/3+0.0005)), ("tuned", sigma_of_a(2/3)), ("detuned+0.002", sigma_of_a(2/3+0.002)), ("generic", 0.1*ell)]:
    for kr in [12.0, 14.0, 16.0, 20.0]:
        n = count(sg, kr*ell); res.setdefault("extend", {}).setdefault(name, []).append([kr, n]); print(name, kr, n, round(time.time()-t0), flush=True)
    json.dump(res, open("scan_ideal_path.json", "w"), indent=1)
print("done")
