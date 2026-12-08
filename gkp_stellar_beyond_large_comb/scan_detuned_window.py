"""Number of zeros versus kappa for the tuned and detuned widths (Fig. 7(a)), and half-width
of the window of a around 2/3 on the slice (2,0) (Fig. 7(c)). Output: scan_detuned_window.json.
"""
import numpy as np, json, time
from gkp_stellar import *
x0 = -ell/4; t0 = time.time(); res = {}
def sigma_of_a(a): return (ell/np.pi)*np.sqrt((a-0.5)/2)
W1 = np.arange(-4, 5); W2 = np.arange(-10, 11)
kaps = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
for name, a in [("tuned", 2/3), ("detuned+0.002", 2/3+0.002), ("detuned-0.002", 2/3-0.002), ("detuned+0.0005", 2/3+0.0005)]:
    sg = sigma_of_a(a)
    for kr in kaps:
        e = robust_count(Stellar(*exact(sg, kr*ell, x0, K=40, NGL=2048)), W1, W2)
        res.setdefault("kappa_scan", {}).setdefault(name, []).append([kr, int(e.sum()), int(e[np.abs(W1)==2].sum())])
        print(name, kr, e.sum(), e[np.abs(W1)==2].sum(), round(time.time()-t0), flush=True)
    json.dump(res, open("scan_detuned_window.json", "w"), indent=1)
# generic width extended to large kappa
for kr in [8.0, 10.0]:
    e = robust_count(Stellar(*exact(0.1*ell, kr*ell, x0, K=40, NGL=2048)), W1, W2)
    res.setdefault("generic_extra", []).append([kr, int(e.sum())]); print("generic", kr, e.sum(), flush=True)
# fine-tuning window in a around 2/3 at height 2, slice m2 = 0
sT = sigma_of_a(2/3); v = np.linspace(-np.pi, np.pi, 2001)[:-1]
for kr in [2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 14.0, 20.0, 30.0, 40.0]:
    kap = kr*ell; eta, eps, st2, at, b = params(sT, kap)
    st = Stellar(*exact(sT, kap, x0, K=40, NGL=2048)); z = 2+1j*np.pi/2; hs = []
    for vv in v: z = st.zero_z1(z, 1j*vv); hs.append(z)
    hs = np.array(hs).real - 3*at
    Lb = Lambda(b, ell*x0/(kap**2+sT**2))
    res.setdefault("window", []).append([kr, eps, float(hs.min()), float(hs.max()), float(2*np.pi*eps*Lb)])
    print("window", kr, eps, hs.min(), hs.max(), 2*np.pi*eps*Lb, round(time.time()-t0), flush=True)
json.dump(res, open("scan_detuned_window.json", "w"), indent=1); print("done")
