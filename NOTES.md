# American Options: CRR Binomial Tree vs Longstaff-Schwartz Monte Carlo: detailed notes

## What it is
A from-scratch pricing study of American options. It has a vectorized Cox-Ross-Rubinstein (CRR) tree with early-exercise boundary extraction, and a Longstaff-Schwartz least-squares Monte Carlo (LSM) pricer for the American put (polynomial basis of degree 2 and 3, antithetic variates). Both are validated against Black-Scholes, put-call parity and bump-and-reprice Greeks. Base case: S=100, K=100, T=1, r=4%, sigma=30%, q=0.

## Results
**Convergence to Black-Scholes (ATM call/put, T=1, sigma=30%)**
- The CRR error oscillates in sign with N. At N=50 the error is -0.0588 and at N=51 it is +0.0551. At N=2000 it is -0.00147.
- The log-log slope of |error| vs N (even N from 100 to 3200) is -1.00, i.e. first-order convergence.

**Early-exercise premium (American put minus European put, tree N=1000, 180-point grid over K in 80-120, r in 0-5%, sigma in 0.2-0.4, T in 0.5-2)**
- At r=0 the premium is zero to numerical precision (max 7e-14). Every r>0 case has a positive premium (min 0.00095).
- Mean premium by r: 1% gives 0.122, 3% gives 0.472, 5% gives 0.878.
- Mean premium by K: 80 gives 0.065, 120 gives 0.864. By T: 0.5 gives 0.175, 2.0 gives 0.615.
- In this grid the premium is higher at lower vol: 0.443 at sigma=0.2, 0.343 at 0.3, 0.319 at 0.4. This is in absolute dollars; the grid is dominated by deep-ITM high-strike cases.
- The largest premium is 4.173 (25.3% of the European price), at K=120, r=5%, sigma=0.2, T=2.
- Base case: American 10.2278, European tree 9.8307, Black-Scholes 9.8322.

**LSM vs tree (base American put; tree N=2000 = 10.2278; 50 exercise dates; 5 seeds per cell)**
- Degree 3 at 200k paths: mean 10.2146, mean SE 0.0134, bias vs tree -0.0132.
- Degree 2 at 200k paths: mean 10.1951, mean SE 0.0135, bias vs tree -0.0327.
- SE falls from about 0.061 (10k paths) to 0.0135 (200k paths), following 1/sqrt(n).
- Antithetic variates at 50k paths: SE 0.0269 vs 0.0506 for plain MC (about 1.9x lower).
- Runtime: LSM at 200k paths took 6.0 s. The tree at N=2000 took 0.11 s.
- Boundary: at t=0.5 the tree gives S*=72.43 and LSM gives 74.04. The mean absolute gap over t<0.9T is 3.00. The LSM boundary is noisy and biased higher than the tree (see limitations).

**Dividends (continuous yield q; T=1, tree N=1000)**
- At q=0 the American call premium is exactly 0.000 for K=80, 100 and 120, so early exercise of a call is never optimal without dividends.
- At q=6% the call premium is 0.979 (K=80), 0.304 (K=100) and 0.094 (K=120).
- Put with q=6%: LSM 12.3331 (SE 0.0199) vs tree 12.3327.

**Validation**
- Put-call parity for European options (K in 80/100/120, q in 0/3%): max violation 1.8e-11 for the tree and 1.4e-14 for Black-Scholes.
- Greeks by bump vs tree (European put, N=2000) against Black-Scholes:

| Greek | Black-Scholes | Tree bump |
|---|---|---|
| delta | -0.38846 | -0.38847 |
| vega | 38.325 | 38.320 |
| theta | -3.8016 | -3.8050 |
| rho | -48.678 | -48.678 |

- Lattice gamma is 0.01278 vs 0.01277 analytic. The bumped tree gamma (h=0.5) is 0.0343, which is noisy and wrong (see limitations).
- American put Greeks: delta -0.411 vs -0.388 European, theta -4.278, rho -36.9 vs -48.7 European.

**Live SPY example (2026-09-25 close, spot 771.35)**
- 3-month put, K=733 (about 5% OTM), assumed sigma=18%, r=4%, q=1.2%.
- American tree 10.677 vs European Black-Scholes 10.538, so the premium is 0.139.

## Tech
Python, numpy (vectorized backward induction), scipy, pandas, matplotlib, yfinance. Binomial lattice methods, Monte Carlo, regression-based dynamic programming (LSM), variance reduction, finite-difference Greeks, model validation.

## Limitations
- LSM is low-biased by construction, as the regression gives a suboptimal exercise policy. That is consistent with degree 2 sitting 0.03 below the tree, but the degree-3 bias at small path counts is noise (+0.013 at 10k), and 5 seeds is a small sample.
- LSM boundary estimate is crude: the largest S where the fitted continuation value is below intrinsic value, per date, on 50 dates. It differs from the tree by 3 on average, so it is not a precise boundary.
- Bumped tree gamma (0.0343) is wrong because the CRR price is a piecewise function of spot on a lattice. The lattice-node gamma (0.01278) is right. Bump gamma would need a larger bump or a smoothed tree.
- Tree "reference" for the American price is itself a discretization (N=2000), with error of order 1e-3.
- SPY volatility, dividend yield and rate are assumed, not implied. There is no bid/ask comparison, and SPY options are American, but only the model price is shown.
- Only a continuous dividend yield is modeled, with no discrete dividends. The premium-vs-vol result is an average over a fixed grid, not a general statement.
