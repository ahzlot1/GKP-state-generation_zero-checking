"""Comparison of the exact, single-peak (Eq. psi_kq_sp) and large-comb coefficients;
tuned widths: zero curve Re h - 2 on the slice m2 = 0; generic widths: counts by model;
momentum-family curves; unit-cell dependence; superpositions. Output: compare_models.json.
"""
import numpy as np, json, time
from gkp_stellar import *
x0 = -ell/4; sigT = ell/(2*np.sqrt(3)*np.pi); res = {}
t0 = time.time()
# 1. closed-form erf series versus quadrature
for sig, kap in [(sigT, 3*ell), (0.1*ell, 2.5*ell), (0.2*ell, 1.0*ell)]:
    ks, qs, cq = exact(sig, kap, x0, K=40, NGL=2048); _, _, ce = exact_erf(sig, kap, x0, K=40)
    _, _, cs = singlepeak(sig, kap, x0, K=40); _, _, cl = largecomb(sig, kap, x0, K=40)
    m = np.abs(cq) > 1e-12*np.abs(cq).max()
    res.setdefault("coef_check", []).append({"sigma/l": sig/ell, "kappa/l": kap/ell,
        "max|quad-erf|": float(np.abs(cq-ce).max()), "max|quad-singlepeak|": float(np.abs(cq-cs).max()), "max|quad-largecomb|": float(np.abs(cq-cl).max())})
print(res["coef_check"], time.time()-t0, flush=True)
# 2. tuned widths: Re h - 2 on the slice m2 = 0 for the three models
v = np.linspace(-np.pi, np.pi, 1441)[:-1]; rows = []
for kr in [3, 5, 10, 20, 40]:
    kap = kr*ell; eta, eps, st2, at, b = params(sigT, kap)
    stE = Stellar(*exact(sigT, kap, x0, K=40, NGL=2048)); stS = Stellar(*singlepeak(sigT, kap, x0))
    hE = np.array([stE.zero_z1(2+1j*np.pi/2, 1j*vv) for vv in v]); hS = np.array([stS.zero_z1(2+1j*np.pi/2, 1j*vv) for vv in v])
    hP = h_first_order(sigT, kap, x0, 1, 1j*v)
    Lb = np.max(np.abs(log_derivative(b, 1j*v + ell*x0/(kap**2+sigT**2)).imag))
    rows.append({"kappa/l": kr, "eps": eps, "3at-2": 3*at-2, "exact": [float((hE.real-2).min()), float((hE.real-2).max())],
                 "singlepeak": [float((hS.real-2).min()), float((hS.real-2).max())], "first": [float((hP.real-2).min()), float((hP.real-2).max())],
                 "2pi eps Lambda_b": float(2*np.pi*eps*Lb), "pi^2 eps/b": float(np.pi**2*eps/b), "Lambda_b": float(Lb),
                 "max|xbar/l-1/4| exact": float(np.abs(hE.imag/(2*np.pi) - 0.25).max())})
    print(rows[-1], time.time()-t0, flush=True)
res["tuned_table"] = rows
# 3. generic widths: counts by model, split low/high heights
sigG, kapG = 0.1*ell, 2.5*ell
m1r = np.arange(-8, 9); m2r = np.arange(-8, 9)
for name, fn in [("exact", lambda: exact(sigG, kapG, x0, K=40, NGL=2048)), ("singlepeak", lambda: singlepeak(sigG, kapG, x0)), ("largecomb", lambda: largecomb(sigG, kapG, x0, K=40))]:
    M = winding_count(Stellar(*fn()), m1r, m2r, N=160)
    low = M[np.abs(m1r) <= 4].sum(); res.setdefault("generic_counts", {})[name] = {"total": int(M.sum()), "low(|m1|<=4)": int(low), "slices": int((M>0).sum()),
        "per_m2_low": {int(m2): int(M[np.abs(m1r)<=4, j].sum()) for j, m2 in enumerate(m2r) if M[np.abs(m1r)<=4, j].sum()},
        "per_m1": {int(m1): int(M[i].sum()) for i, m1 in enumerate(m1r) if M[i].sum()}}
    print(name, res["generic_counts"][name], time.time()-t0, flush=True)
eta, eps, st2, at, b = params(sigG, kapG)
res["generic_heights"] = {"at": at, "b": b, "eps": eps, "shift": -ell*x0/(kapG**2+sigG**2),
    "momentum_heights": [float((2*n+1)*b - ell*x0/(kapG**2+sigG**2)) for n in range(-6, 6)],
    "position_heights": [float((2*n+1)*at) for n in range(-4, 4)], "pi2eps/at": float(np.pi**2*eps/at), "pi2eps/b": float(np.pi**2*eps/b)}
print(res["generic_heights"], flush=True)
# 4. momentum family curve g on slices m1 = 0..4 (exact, single peak, first order), family n' = -4 near m2 = -4
stE = Stellar(*exact(sigG, kapG, x0, K=40, NGL=2048)); stS = Stellar(*singlepeak(sigG, kapG, x0))
xb = np.linspace(-ell/2, ell/2, 721)[:-1]; gcurves = {}
for m1 in [0, 1, 2, 3, 4]:
    z1 = m1 + 2j*np.pi*xb/ell
    g0 = g_first_order(sigG, kapG, x0, -4, z1)
    gE = []; gS = []; zE = g0[0]; zS = g0[0]
    for i in range(len(xb)):
        zE = zero_z2(stE, z1[i], zE if i else g0[i]); zS = zero_z2(stS, z1[i], zS if i else g0[i])
        gE.append(zE); gS.append(zS)
    gE = np.array(gE); gS = np.array(gS)
    gcurves[m1] = {"exact": [float(gE.real.min()), float(gE.real.max())], "single": [float(gS.real.min()), float(gS.real.max())], "first": [float(g0.real.min()), float(g0.real.max())]}
    np.save(f"gcurve_m1_{m1}.npy", np.vstack([xb, gE.real, gS.real, g0.real, gE.imag]))
    print("g m1", m1, gcurves[m1], time.time()-t0, flush=True)
res["generic_gcurves"] = gcurves
# 5. unit-cell dependence
cells = {}
for name, sg, kp in [("generic", sigG, kapG), ("tuned", sigT, 3*ell)]:
    for sh in [-0.1, -0.05, 0.0, 0.05, 0.1]:
        st = Stellar(*exact(sg, kp, x0, K=40, NGL=2048, cell_shift=sh*ell))
        M = winding_count(st, m1r, m2r, N=120, shift=sh*ell)
        cells.setdefault(name, []).append({"shift/l": sh, "total": int(M.sum()), "low": int(M[np.abs(m1r) <= 4].sum()), "m1=+-2": int(M[np.abs(m1r) == 2].sum())})
        print(name, cells[name][-1], time.time()-t0, flush=True)
res["cells"] = cells
# 6. superpositions with exact coefficients
for name, sg, kp in [("tuned", sigT, 3*ell), ("generic", sigG, kapG)]:
    ks, qs, c0 = exact(sg, kp, -ell/4, K=40, NGL=2048); _, _, c1 = exact(sg, kp, +ell/4, K=40, NGL=2048)
    ov = complex(np.vdot(c0, c1)); out = {"overlap": [ov.real, ov.imag]}
    for lab, sgn in [("plus", 1), ("minus", -1)]:
        c = c0 + sgn*c1; c /= np.sqrt((np.abs(c)**2).sum()); st = Stellar(ks, qs, c)
        if lab == "minus":
            out["parity_residuals"] = [float(st.residual(z1, z2)) for z1 in (0, 1j*np.pi) for z2 in (0, 1j*np.pi)]
        M = winding_count(st, np.arange(-4, 5), np.arange(-4, 5), N=160)
        out[lab] = {"total(|m|<=4)": int(M.sum()), "slice00": int(M[4, 4]), "m1=0 row": int(M[4].sum())}
    res.setdefault("superpositions", {})[name] = out
    print(name, out, time.time()-t0, flush=True)
json.dump(res, open("compare_models.json", "w"), indent=1)
print("done", time.time()-t0)
