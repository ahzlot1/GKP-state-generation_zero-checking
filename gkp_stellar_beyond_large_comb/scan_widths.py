"""Closed-form versus quadrature coefficients; number of zeros versus kappa and sigma
(Fig. 7(a,b)); criterion of Eq. (window_exact); unit-cell dependence (caption of Fig. 7);
zero curves h_n; superpositions and parity-protected zeros. Output: scan_widths.json.
"""
import numpy as np, json, time
from gkp_stellar import *
x0 = -ell/4; sigT = ell/(2*np.sqrt(3)*np.pi); res = {}; t0 = time.time()
# closed form vs quadrature
for sig, kap in [(sigT, 3*ell), (0.1*ell, 2.5*ell), (0.2*ell, 1.0*ell), (0.28*ell, 0.6*ell)]:
    ks, qs, cq = exact(sig, kap, x0, K=40, NGL=2048); _, _, ce = exact_erf2(sig, kap, x0, K=40)
    res.setdefault("erf_vs_quad", []).append([sig/ell, kap/ell, float(np.abs(cq-ce).max())])
print(res["erf_vs_quad"], flush=True)
W1 = np.arange(-4, 5); W2 = np.arange(-10, 11)
# counts versus kappa and sigma, exact and single-peak
kaps = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
for name, sg in [("generic", 0.1*ell), ("tuned", sigT)]:
    for kr in kaps:
        e = robust_count(Stellar(*exact(sg, kr*ell, x0, K=40, NGL=2048)), W1, W2).sum()
        s = robust_count(Stellar(*singlepeak(sg, kr*ell, x0)), W1, W2).sum()
        res.setdefault("kappa_scan", {}).setdefault(name, []).append([kr, int(e), int(s)])
        print(name, kr, e, s, round(time.time()-t0), flush=True)
sigs = [0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.16, 0.18, 0.20]
for sr in sigs:
    e = robust_count(Stellar(*exact(sr*ell, 3*ell, x0, K=40, NGL=2048)), W1, W2).sum()
    s = robust_count(Stellar(*singlepeak(sr*ell, 3*ell, x0)), W1, W2).sum()
    res.setdefault("sigma_scan", []).append([sr, int(e), int(s)]); print("sigma", sr, e, s, round(time.time()-t0), flush=True)
json.dump(res, open("scan_widths.json", "w"), indent=1)
# criterion check on the single-peak model
rows = []
for sr in [0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12]:
    for kr in [2.0, 2.5, 3.0, 4.0]:
        sig, kap = sr*ell, kr*ell; eta, eps, st2, at, b = params(sig, kap); sh = ell*x0/(kap**2+sig**2)
        st = Stellar(*singlepeak(sig, kap, x0)); M = robust_count(st, W1, np.arange(-8, 9), N=320)
        for i, m1 in enumerate(W1):
            n = np.round((m1/at - 1)/2); d1 = m1 - (2*n+1)*at
            La = Lambda(at, m1)
            for j, m2 in enumerate(np.arange(-8, 9)):
                n2 = np.round(((m2 + sh)/b - 1)/2); d2 = m2 + sh - (2*n2+1)*b
                Lb = Lambda(b, m2 + sh)
                rows.append([sr, kr, int(m1), int(m2), float(d1), float(d2), float(abs(d1)/(2*np.pi*eps*Lb)), float(abs(d2)/(2*np.pi*eps*La)), int(M[i, j])])
        print("crit", sr, kr, round(time.time()-t0), flush=True)
res["criterion"] = rows
json.dump(res, open("scan_widths.json", "w"), indent=1)
# unit-cell dependence, including the cell centred on the peak of |0>
m1r = np.arange(-8, 9); m2r = np.arange(-8, 9)
for name, sg, kp in [("generic", 0.1*ell, 2.5*ell), ("tuned", sigT, 3*ell)]:
    s = robust_count(Stellar(*singlepeak(sg, kp, x0)), m1r, m2r)
    res.setdefault("cells", {}).setdefault(name, []).append(["singlepeak", int(s.sum()), int(s[np.abs(m1r)<=4].sum())])
    for sh in [-0.25, -0.1, -0.05, 0.0, 0.05, 0.1]:
        M = robust_count(Stellar(*exact(sg, kp, x0, K=40, NGL=2048, cell_shift=sh*ell)), m1r, m2r, shift=sh*ell)
        res["cells"][name].append([sh, int(M.sum()), int(M[np.abs(m1r)<=4].sum())])
        print(name, sh, M.sum(), M[np.abs(m1r)<=4].sum(), round(time.time()-t0), flush=True)
# amplitude of the position families versus height, slice m2 = 0
v = np.linspace(-np.pi, np.pi, 721)[:-1]
for name, sg, kp in [("generic", 0.1*ell, 2.5*ell), ("tuned", sigT, 3*ell)]:
    eta, eps, st2, at, b = params(sg, kp)
    stE = Stellar(*exact(sg, kp, x0, K=40, NGL=2048)); stS = Stellar(*singlepeak(sg, kp, x0))
    for n in range(0, 5):
        h0 = h_first_order(sg, kp, x0, n, 1j*v)
        out = []
        for st in (stE, stS):
            z = h0[0]; hs = []
            for i in range(len(v)):
                z = st.zero_z1(z if i else h0[0], 1j*v[i]); hs.append(z)
            hs = np.array(hs); out.append([float((hs.real-(2*n+1)*at).min()), float((hs.real-(2*n+1)*at).max()), float(np.abs(hs - h0).max())])
            if st is stE: np.save(f"hcurve_{name}_n{n}.npy", np.vstack([v, hs.real, h0.real]))
        res.setdefault("amp_vs_n", {}).setdefault(name, []).append([n, (2*n+1)*at] + out)
        print(name, n, out, round(time.time()-t0), flush=True)
# superpositions
for name, sg, kp in [("tuned", sigT, 3*ell), ("generic", 0.1*ell, 2.5*ell)]:
    ks, qs, c0 = exact(sg, kp, -ell/4, K=40, NGL=2048); _, _, c1 = exact(sg, kp, +ell/4, K=40, NGL=2048)
    out = {"overlap": float(np.vdot(c0, c1).real), "overlap_lc": float(2*np.exp(-ell**2/(16*sg**2)))}
    for lab, sgn in [("plus", 1), ("minus", -1)]:
        c = c0 + sgn*c1; c /= np.sqrt((np.abs(c)**2).sum()); st = Stellar(ks, qs, c)
        if lab == "minus": out["parity_residuals"] = [float(st.residual(z1, z2)) for z1 in (0, 1j*np.pi) for z2 in (0, 1j*np.pi)]
        M = robust_count(st, np.arange(-4, 5), np.arange(-4, 5))
        out[lab] = {"total": int(M.sum()), "slice00": int(M[4, 4]), "row_m1_0": [int(x) for x in M[4]], "per_m1": [int(x) for x in M.sum(1)]}
    res.setdefault("superpositions", {})[name] = out; print(name, out, flush=True)
json.dump(res, open("scan_widths.json", "w"), indent=1)
print("done", round(time.time()-t0))
