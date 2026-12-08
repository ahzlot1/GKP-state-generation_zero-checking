"""Residual of the exact stellar function at the point (2, ell/4; 0, 0) of the factorized circle
(Appendix G), zero curve z1 = h(z2) on the slice m2 = 0, isolated zeros of the slices (2, m2) for
kappa = 3 ell, and Husimi distribution on the slice (2, 0).
"""
from gkp_stellar import *

# Reproduces Table 2 (residual at the nominal zero and zero curve z1 = h(z2) on the slice m2 = 0)
sig = ell/(2*np.sqrt(3)*np.pi); x0 = -ell/4
v = np.linspace(-np.pi, np.pi, 1441)[:-1]
print("kappa/ell | residual at (2, l/4; 0, 0) | Re h - 2 range on m2=0 | max|xbar/l - 1/4|")
for kr in [3, 5, 10, 20, 40]:
    st = Stellar(*coefficients(sig, kr*ell, x0, K=40, NGL=2048))
    r = st.residual(2 + 1j*np.pi/2, 0j)
    h = np.array([st.zero_z1(2 + 1j*np.pi/2, 1j*vv) for vv in v])
    print(f"{kr:3d} | {r:.3e} | [{(h.real-2).min():+.2e}, {(h.real-2).max():+.2e}] | {np.abs(h.imag/(2*np.pi)-0.25).max():.1e}")
# zeros on the slices (2, m2) for kappa = 3 ell (winding index + Nelder-Mead refinement)
st = Stellar(*coefficients(sig, 3*ell, x0, K=40, NGL=2048))
for m2 in range(-3, 4):
    for z in slice_zeros(st, 2, m2, N=160):
        print(f"slice (2,{m2:+d}): xbar/ell={z[0]:+.5f} pbar/(pi/ell)={z[1]:+.5f} index={z[2]:+d} residual={z[3]:.1e}")

# Husimi distribution on the slice (2, 0) for kappa = 3 ell: minimum on the former circle xbar = ell/4
xb = np.linspace(-ell/2, ell/2, 241); pb = np.linspace(-np.pi/ell, np.pi/ell, 241)
Q = husimi(st, 2, xb, 0, pb)
i, j = np.unravel_index(Q.argmin(), Q.shape)
print(f"Husimi on the slice (2,0): max = {Q.max():.3e}, min = {Q.min():.3e} at xbar/ell = {xb[i]/ell:+.4f}, pbar/(pi/ell) = {pb[j]*ell/np.pi:+.4f}")
