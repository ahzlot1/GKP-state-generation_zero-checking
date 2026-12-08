"""Stellar function and Husimi distribution of finitely squeezed GKP states on the double
discrete cylinder Gamma, beyond the large-comb approximation.

Physical GKP state (Eq. physical_gkp of the manuscript):
    psi(x) = N exp(-x^2/2 kappa^2) sum_s exp(-(x - s ell - x0)^2 / 2 sigma^2)
Integer-basis coefficients (Eq. psi_kq):
    psi_kq = ell^{-1/2} int_{-ell/2}^{ell/2} dxb psi(xb - q ell) exp(-2 i pi k xb / ell)
Stellar function (Eq. stellar), with the constant A^2 dropped:
    F(z1, z2) = sum_kq psi_kq exp(-(k^2 + q^2)/2) exp(k z1 + q z2),
    z1 = m1 + 2 i pi xbar / ell,  z2 = m2 + i ell pbar
Husimi distribution (Eq. husimi):
    Q(m1, xbar; m2, pbar) = A^4 exp(-m1^2 - m2^2) |F(z1, z2)|^2,  A^{-2} = sum_j exp(-j^2)
Units: hbar = 1, square code ell = 2 sqrt(pi); x0 = -ell/4 for |0>_x and +ell/4 for |1>_x.
"""
import numpy as np
from scipy.special import wofz
from scipy.optimize import minimize
ell = 2*np.sqrt(np.pi)

def coefficients(sigma, kappa, x0, K=32, NGL=2048, Qfac=9.0, cell_shift=0.0):
    Q = int(np.ceil(Qfac*kappa/ell)) + 2
    qs = np.arange(-Q, Q+1); ks = np.arange(-K, K+1)
    t, w = np.polynomial.legendre.leggauss(NGL)
    xb = cell_shift + 0.5*ell*t; w = 0.5*ell*w            # cell [-ell/2, ell/2) + shift
    S = int(np.ceil(10*sigma/ell)) + 2
    coef = np.empty((len(ks), len(qs)), complex)
    E = np.exp(-2j*np.pi*np.outer(ks, xb)/ell)             # (k, xb)
    for j, q in enumerate(qs):
        x = xb - q*ell
        s0 = np.round((x - x0)/ell)
        comb = sum(np.exp(-(x - (s0+ds)*ell - x0)**2/(2*sigma**2)) for ds in range(-S, S+1))
        f = np.exp(-x**2/(2*kappa**2))*comb
        coef[:, j] = E @ (w*f)
    coef /= np.sqrt(ell)
    coef /= np.sqrt((np.abs(coef)**2).sum())
    return ks, qs, coef

def largecomb_coefficients(sigma, kappa, x0, K=32, Qfac=9.0):
    Q = int(np.ceil(Qfac*kappa/ell)) + 2
    qs = np.arange(-Q, Q+1); ks = np.arange(-K, K+1)
    c = np.exp(-2*np.pi**2*sigma**2*ks**2/ell**2)*np.exp(-2j*np.pi*ks*x0/ell)
    d = np.exp(-ell**2*qs**2/(2*kappa**2))
    coef = np.outer(c, d); coef /= np.sqrt((np.abs(coef)**2).sum())
    return ks, qs, coef

class Stellar:
    """Stellar function with the Gaussian factors exp(-k^2/2), exp(-q^2/2) combined with exp(k z1), exp(q z2)
    before exponentiation, which avoids overflow at large |q| and heights."""
    def __init__(self, ks, qs, coef):
        self.ks, self.qs, self.c = ks, qs, coef
    def _u(self, z1):
        return np.exp(np.outer(np.atleast_1d(z1), self.ks) - 0.5*self.ks**2)
    def _v(self, z2):
        return np.exp(np.outer(self.qs, np.atleast_1d(z2)) - 0.5*(self.qs**2)[:, None])
    def F(self, z1, z2):
        return self._u(z1) @ self.c @ self._v(z2)
    def dF1(self, z1, z2):
        return (self.ks*self._u(z1)) @ self.c @ self._v(z2)
    def residual(self, z1, z2):
        num = abs(self.F(z1, z2)[0, 0])
        den = (np.abs(self._u(np.real(z1))) @ np.abs(self.c) @ np.abs(self._v(np.real(z2))))[0, 0]
        return num/den
    def zero_z1(self, z1_guess, z2, it=60):
        z = complex(z1_guess)
        for _ in range(it):
            f = self.F(z, z2)[0, 0]; d = self.dF1(z, z2)[0, 0]
            step = f/d; z -= step
            if abs(step) < 1e-14: break
        return z


def slice_zeros(st, m1, m2, N=200):
    xb = np.linspace(-ell/2, ell/2, N+1); pb = np.linspace(-np.pi/ell, np.pi/ell, N+1)
    Z1 = m1 + 2j*np.pi*xb/ell; Z2 = m2 + 1j*ell*pb
    Fv = st.F(Z1, Z2)                          # (xb, pb)
    ph = np.angle(Fv)
    def d(a, b): return np.angle(np.exp(1j*(b-a)))
    w = (d(ph[:-1,:-1], ph[1:,:-1]) + d(ph[1:,:-1], ph[1:,1:]) + d(ph[1:,1:], ph[:-1,1:]) + d(ph[:-1,1:], ph[:-1,:-1]))/(2*np.pi)
    idx = np.argwhere(np.abs(w) > 0.5)
    out = []
    for i, j in idx:
        g = np.array([xb[i]+0.5*(xb[1]-xb[0]), pb[j]+0.5*(pb[1]-pb[0])])
        f = lambda p: st.residual(m1 + 2j*np.pi*p[0]/ell, m2 + 1j*ell*p[1])
        r = minimize(f, g, method='Nelder-Mead', options={'xatol':1e-13, 'fatol':1e-20, 'maxiter':4000})
        out.append((r.x[0]/ell, r.x[1]*ell/np.pi, int(round(w[i, j])), r.fun))
    return out

# ---------------------------------------------------------------- models and tools
exact = coefficients            # Gauss-Legendre quadrature of Eq. (psi_kq), cell [-l/2+shift, l/2+shift)
largecomb = largecomb_coefficients

def params(sig, kap):
    eta = kap**2/(kap**2+sig**2); eps = 1-eta; st2 = sig**2*kap**2/(kap**2+sig**2)
    at = 0.5 + 2*np.pi**2*st2/ell**2; b = 0.5 + ell**2/(2*(kap**2+sig**2))
    return eta, eps, st2, at, b

def singlepeak(sig, kap, x0, K=40, Qfac=9.0):
    Q = int(np.ceil(Qfac*kap/ell)) + 2; qs = np.arange(-Q, Q+1); ks = np.arange(-K, K+1)
    eta, eps, st2, at, b = params(sig, kap)
    c = (np.exp(-2*np.pi**2*st2*ks[:,None]**2/ell**2)*np.exp(-2j*np.pi*ks[:,None]*eta*x0/ell)
         *np.exp(-(qs[None,:]*ell-x0)**2/(2*(kap**2+sig**2)))*np.exp(-2j*np.pi*eps*ks[:,None]*qs[None,:]))
    return ks, qs, c/np.sqrt((np.abs(c)**2).sum())

def erf_c(z):
    """erf for complex z with Re z >= 0 via the Faddeeva function: erf(z) = 1 - exp(-z^2) w(iz)."""
    return 1 - np.exp(-z**2)*wofz(1j*z)

def exact_erf(sig, kap, x0, K=40, Qfac=9.0, S=6):
    """Closed-form exact coefficients: sum over peaks s of truncated Gaussians (erf differences)."""
    Q = int(np.ceil(Qfac*kap/ell)) + 2; qs = np.arange(-Q, Q+1); ks = np.arange(-K, K+1)
    eta, eps, st2, at, b = params(sig, kap); st = np.sqrt(st2)
    c = np.zeros((len(ks), len(qs)), complex)
    for j, q in enumerate(qs):
        for r in range(-S, S+1):
            s = -q + r
            mu = q*ell + eta*(s*ell + x0)                     # centre of the peak in the cell coordinate
            ws = np.exp(-(s*ell + x0)**2/(2*(kap**2+sig**2)))
            # int_{-l/2}^{l/2} exp(-(x-mu)^2/2st^2) exp(-2i pi k x/l) dx
            beta = np.pi*st*ks/ell*np.sqrt(2)
            zp = (ell/2 - mu)/(np.sqrt(2)*st) + 1j*beta; zm = (-ell/2 - mu)/(np.sqrt(2)*st) + 1j*beta
            pref = np.sqrt(np.pi/2)*st*np.exp(-2*np.pi**2*st2*ks**2/ell**2)*np.exp(-2j*np.pi*ks*mu/ell)
            # erf(zp) - erf(zm), with each argument evaluated in the half-plane where erf_c is accurate
            def E(z):
                return np.where(z.real >= 0, erf_c(z), -erf_c(-z))
            c[:, j] += ws*pref*(E(zp) - E(zm))
    return ks, qs, c/np.sqrt((np.abs(c)**2).sum())

def log_derivative(a, zeta, kmax=200):
    k = np.arange(-kmax, kmax+1)
    zeta = np.atleast_1d(zeta)
    E = -a*k[None,:]**2 + np.outer(zeta, k); E -= E.real.max(1, keepdims=True)
    W = np.exp(E); return (W*k).sum(1)/W.sum(1)

def h_first_order(sig, kap, x0, n, z2):
    """Position family: z1 = (2n+1)at + i pi + 2i pi eta x0/l + 2i pi eps <q>_b(w), w = z2 + l x0/(kap^2+sig^2)."""
    eta, eps, st2, at, b = params(sig, kap)
    w = z2 + ell*x0/(kap**2+sig**2)
    return (2*n+1)*at + 1j*np.pi + 2j*np.pi*eta*x0/ell + 2j*np.pi*eps*log_derivative(b, w)

def g_first_order(sig, kap, x0, n2, z1):
    """Momentum family: z2 = (2n'+1)b + i pi - l x0/(kap^2+sig^2) + 2i pi eps <k>_at(zeta), zeta = z1 - 2i pi eta x0/l."""
    eta, eps, st2, at, b = params(sig, kap)
    zeta = z1 - 2j*np.pi*eta*x0/ell
    return (2*n2+1)*b + 1j*np.pi - ell*x0/(kap**2+sig**2) + 2j*np.pi*eps*log_derivative(at, zeta)

def dF2(st, z1, z2):
    return st._u(z1) @ st.c @ (st.qs[:,None]*st._v(z2))

def zero_z2(st, z1, z2_guess, it=80):
    z = complex(z2_guess)
    for _ in range(it):
        f = st.F(z1, z)[0,0]; d = dF2(st, z1, z)[0,0]
        dz = f/d; z -= dz
        if abs(dz) < 1e-14: break
    return z

def winding_count(st, m1r, m2r, N=120, shift=0.0):
    xb = shift + np.linspace(-ell/2, ell/2, N+1); pb = np.linspace(-np.pi/ell, np.pi/ell, N+1)
    d = lambda a, b: np.angle(np.exp(1j*(b-a)))
    M = np.zeros((len(m1r), len(m2r)), int)
    for i, m1 in enumerate(m1r):
        Z1 = m1 + 2j*np.pi*xb/ell
        for j, m2 in enumerate(m2r):
            ph = np.angle(st.F(Z1, m2 + 1j*ell*pb))
            w = (d(ph[:-1,:-1], ph[1:,:-1]) + d(ph[1:,:-1], ph[1:,1:]) + d(ph[1:,1:], ph[:-1,1:]) + d(ph[:-1,1:], ph[:-1,:-1]))/(2*np.pi)
            M[i, j] = int((np.abs(w) > 0.5).sum())
    return M

def exact_erf2(sig, kap, x0, K=40, Qfac=9.0, S=6):
    """Closed-form exact coefficients, overflow-free: the Gaussian factor is combined with exp(-z^2) before exponentiation."""
    Q = int(np.ceil(Qfac*kap/ell)) + 2; qs = np.arange(-Q, Q+1); ks = np.arange(-K, K+1)
    eta, eps, st2, at, b = params(sig, kap); st = np.sqrt(st2); beta = np.sqrt(2)*np.pi*st*ks/ell
    c = np.zeros((len(ks), len(qs)), complex)
    for j, q in enumerate(qs):
        for r in range(-S, S+1):
            s = -q + r; mu = q*ell + eta*(s*ell + x0)
            ws = np.exp(-(s*ell + x0)**2/(2*(kap**2+sig**2)))
            tot = np.zeros(len(ks), complex)
            for sgn, edge in [(+1, ell/2), (-1, -ell/2)]:
                A = (edge - mu)/(np.sqrt(2)*st); z = A + 1j*beta
                # exp(-2pi^2 st^2 k^2/l^2) * erf(z), with erf(z) = s_A [1 - exp(-z^2) w(i s_A z)], s_A = sign(A)
                sA = 1.0 if A >= 0 else -1.0
                g1 = np.exp(-beta**2)                                  # Gaussian factor alone
                g2 = np.exp(-A**2 - 2j*A*beta)*wofz(1j*sA*z)           # Gaussian factor times exp(-z^2) w(.)
                tot += sgn*sA*(g1 - g2)
            c[:, j] += ws*np.sqrt(np.pi/2)*st*np.exp(-2j*np.pi*ks*mu/ell)*tot
    return ks, qs, c/np.sqrt((np.abs(c)**2).sum())

OX, OP = 0.00371, 0.00437
def robust_count(st, m1r, m2r, N=240, shift=0.0, per_slice=False):
    """Winding count on an offset grid, so that no symmetric point lies on the edges of the window."""
    xb = shift + (OX + np.linspace(-0.5, 0.5, N+1))*ell; pb = (OP + np.linspace(-1, 1, N+1))*np.pi/ell
    d = lambda a, b: np.angle(np.exp(1j*(b-a)))
    M = np.zeros((len(m1r), len(m2r)), int)
    for i, m1 in enumerate(m1r):
        Z1 = m1 + 2j*np.pi*xb/ell
        for j, m2 in enumerate(m2r):
            ph = np.angle(st.F(Z1, m2 + 1j*ell*pb))
            w = (d(ph[:-1,:-1], ph[1:,:-1]) + d(ph[1:,:-1], ph[1:,1:]) + d(ph[1:,1:], ph[:-1,1:]) + d(ph[:-1,1:], ph[:-1,:-1]))/(2*np.pi)
            M[i, j] = int((np.abs(w) > 0.5).sum())
    return M

def Lambda(a, re, nv=2001):
    v = np.linspace(-np.pi, np.pi, nv)
    return float(np.max(np.abs(log_derivative(a, re + 1j*v).imag)))


A2 = 1.0/np.exp(-np.arange(-40, 41)**2.0).sum()      # A^2 of the fiducial state (Eq. fiducial_vacuum)

def husimi(st, m1, xbar, m2, pbar):
    """Husimi distribution Q(m1, xbar; m2, pbar) = A^4 exp(-m1^2-m2^2) |F(z1, z2)|^2 on the grid xbar x pbar
    of the slice (m1, m2), for a Stellar object st built from normalized coefficients.
    The factor exp(-m^2) is combined with the stellar function before exponentiation (no overflow)."""
    xbar = np.atleast_1d(xbar); pbar = np.atleast_1d(pbar)
    z1 = m1 + 2j*np.pi*xbar/ell; z2 = m2 + 1j*ell*pbar
    u = np.exp(np.outer(z1, st.ks) - 0.5*st.ks**2 - 0.5*m1**2)
    v = np.exp(np.outer(st.qs, z2) - 0.5*(st.qs**2)[:, None] - 0.5*m2**2)
    return A2**2*np.abs(u @ st.c @ v)**2
