# Figures and tables to reproduce

Source: hyperbolic_jax/paper/paper.tex. [x] = done in this repo.

## Main text

### Section 3, deterministic and stochastic
- [x] Fig 1  full vs best-response gradient, deterministic d = 1   (nn25_d1_full_vs_br)
- [x] Fig 2  stochastic d = 1, zeta = 0                            (stochastic_d_1_band_br)
- [x] Fig 3  stochastic d = 1, zeta = +/- 1.5 sigma               (stochastic_d_1_zeta_pm_br)
- [x] Fig 4  stochastic d = 0.1, zeta = 0                          (stochastic_d_01_band_br)
- [x] Fig 5  stochastic d = 0.1, zeta = +/- 1.5 sigma             (stochastic_d_01_zeta_pm_br)
- [x] Fig 6  depreciation sweep, d in {0.9,0.7,0.5,0.3}, zeta = 0 (stochastic_d_sweep_br)

### Section 5, classical families
- [x] Fig 7  cubic splines, d = 0.1, 7/17/31/49 nodes             (classical_spline_d01_br, running)
- [x] Fig 8  Sobolev-regularized splines, d = 0.1                 (sobolev_spline_d01_br, running)
- [x] Fig 9  nn width sweep, d = 0.1, widths 32/64/128 (16 skipped)

## Appendices

### Appendix A, deterministic d = 0.1
- [x] Fig 11 deterministic d = 0.1, policy and residuals          (nn25_d01_policy_and_resid)

### Appendix B, ordinary and Chebyshev polynomials
- [x] Fig    ordinary polynomial, d = 0.1, degrees 3/13/21/45     (classical_monomial_d01_br; fig env not yet in paper.tex)
- [x] Fig    Chebyshev polynomial, d = 0.1, degrees 3/13/21/45    (classical_chebyshev_d01_br; fig env not yet in paper.tex)

### Appendix C, stochastic robustness over beta
- [x] Fig 12 stochastic d = 1,   beta = 0.75                      (stochastic_d_1_beta075_br)
- [x] Fig 13 stochastic d = 1,   beta = 0.25                      (stochastic_d_1_beta025_br)
- [x] Fig 14 stochastic d = 0.1, beta = 0.75                      (stochastic_d_01_beta075_br)
- [x] Fig 15 stochastic d = 0.1, beta = 0.25                      (stochastic_d_01_beta025_br)

### Appendix D, best-response vs full gradient reliability
- [x] Tab 1  width sweep, d = 1, beta = 0.75, widths 32/64/128/256, best-response only
- [x] Tab 2  activation sweep, d = 1, tanh/sigmoid/silu (gelu dropped)

## Section 6, fish war
- [x] Fig 10 log case, full vs best-response, grid [0.1 x_bar, x_bar] (fishwar_full_vs_br)
- [x] Tab 3  grid choice sweep, upper bounds 0.3/0.5/0.7/0.9 + x_bar, full vs best-response (fishwar_grid_choice_full_vs_br, appendix)
