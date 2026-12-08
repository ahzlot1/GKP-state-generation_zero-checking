# Stellar function and Husimi distribution of finitely squeezed GKP states on the double discrete cylinder

Python code for the numerical results beyond the large-comb approximation of

A. Zlotak, N. Fabre and R. Murenzi, *Stellar Representation of Gottesman–Kitaev–Preskill States on the Double Discrete Cylinder*, Symmetry (2026), Sec. 4.4.5, Figure 7 and Appendix G.

## Requirements

Python 3 with `numpy`, `scipy` and `matplotlib`.

## Contents

| File | Content |
|---|---|
| `gkp_stellar.py` | Module. Exact integer-basis coefficients ψ_kq of the physical GKP state by Gauss–Legendre quadrature (`coefficients`, alias `exact`), closed-form version with error functions (`exact_erf2`), single-peak coefficients of Eq. (psi_kq_sp) (`singlepeak`), large-comb coefficients (`largecomb`); stellar function F(z1, z2) and its derivatives (`Stellar`); Husimi distribution Q(m1, x̄; m2, p̄) (`husimi`); winding-index location of the zeros on a slice (`slice_zeros`, `robust_count`); first-order zero curves h_n(z2) of Eq. (h_n) (`h_first_order`, `g_first_order`) and Λ of Eq. (Lambda) (`Lambda`). |
| `check_exact_zeros.py` | Residual at the point (2, ℓ/4; 0, 0) for κ/ℓ = 3, 5, 10, 20, 40 (Appendix G), zero curve on the slice m2 = 0, isolated zeros of the slices (2, m2) for κ = 3ℓ with their indices, Husimi distribution on the slice (2, 0). Runs in about 10 s. |
| `compare_models.py` | Comparison of the exact, single-peak and large-comb coefficients, counts by model for generic widths, unit-cell dependence, superpositions. |
| `scan_widths.py` | Number of zeros versus κ and σ (Figure 7(a,b)), criterion of Eq. (window_exact), unit-cell dependence (caption of Figure 7), parity-protected zeros of \|−⟩_x. |
| `scan_detuned_window.py` | Tuned and detuned widths versus κ (Figure 7(a)); half-width of the window of a around 2/3 on the slice (2, 0) (Figure 7(c)). |
| `scan_ideal_path.py` | Path σ = 1/κ and fixed widths up to κ = 20ℓ (Figure 7(a)). |
| `fig_zeros_vs_widths.py` | Figure 7 (`zeros_vs_widths.pdf`) from the JSON files below. |
| `*.json` | Results of the four analysis scripts, as used in the manuscript. |

## Usage

```
python check_exact_zeros.py      # about 10 s
python compare_models.py         # about 1 min
python scan_widths.py            # about 6 min
python scan_detuned_window.py    # about 2 min
python scan_ideal_path.py        # a few minutes
python fig_zeros_vs_widths.py    # uses the JSON files, a few seconds
```

## Conventions and numerical parameters

Units ħ = 1 and square code ℓ = 2√π; x0 = −ℓ/4 for \|0⟩_x. The stellar function is computed without the constant A², and the Gaussian factors e^{−k²/2}, e^{−q²/2} are combined with e^{k z1}, e^{q z2} before exponentiation, which avoids overflows at large heights. The coefficients use 2048 Gauss–Legendre nodes per cell, the peaks within 10σ of each node, the cell indices |q| ≤ 9κ/ℓ + 2 and the harmonics |k| ≤ 40. The zeros are counted on 240 × 240 grids of the torus shifted by (0.00371 ℓ, 0.00437 π/ℓ), so that no point of symmetry lies on the edges of the grid; two zeros of opposite indices closer than one plaquette are not resolved, so that the counts are lower bounds.
