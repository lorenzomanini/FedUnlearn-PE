# 05 Force and covariance diagnostic

**Question.** Theorem 1 keeps one term in the derivative of the response covariance. Are the terms dropped by (A4) and
(A0) small in comparison?

**Review.** Priority 5, strongly recommended: "How to test the approximation without claiming too much". The network
diagnostic and the convex refit were offered as alternatives; both are here.

To first order, with `x = δA A⁻¹g`, and `K` the rate of change of the curvature along `U A⁻¹g`:

```
dΣ/dt = −α [A⁻¹FΣ + ΣFA⁻¹]                       kept: static law, Eq. (43)
        −α A⁻¹[Cov(x,ζ) + Cov(ζ,x)]A⁻¹            dropped by (A4): force and curvature fluctuate together
        +α [A⁻¹KΣ + ΣKA⁻¹]                       dropped by (A0): the curvature moves with the weights
```

**Protocol, network.** Reference point (the trained original) and rank-20 basis are fixed. Projected gradients and curvature
actions of all 50,000 records come from the cached Jacobians. Retained records are redrawn at fixed size. The covariance of
the resampled mean is known in closed form and is the main estimate; 2,000 redraws with a jackknife over 20 blocks give the
Monte Carlo version and its error. Variants: residual gradient as offset, normalizer from the 2,048 pool, rank 10, half
samples without replacement, class counts held fixed. The curvature drift `K` is a central difference over half and over one
full deletion, on the 2,048-record pool. A variant that cannot be computed is recorded as failed, with its reason.

**Protocol, convex refit** (`convex_refit.py`). Logistic regression on scikit-learn's digits predicts parity; one digit is
deleted while four others keep its label. Retained records are redrawn 4,000 times and the model is refitted at `t = 1 ± h` for
`h` = 0.1 and 0.5, at 1 and 16 times the sample size. All ten digits are reported.

**Needs.** Network: seed job, no golds. Refit: nothing beyond scikit-learn.

**Run.**
```bash
python -m experiments.uai2027.campaign seeds --task 0 --only 05
python -m experiments.uai2027.05_force_diagnostic.convex_refit       # CPU, under a minute
python -m experiments.uai2027.05_force_diagnostic.analyze
```

**Writes** to `stat_tests/UAI2027/05_force_diagnostic/`: `seed_level.csv`, `summary.csv`, `table.tex`, `figure.pdf`,
`metadata.json`, `failed_cases.csv` if any, and `convex_refit.csv`, `.tex`, `.pdf`.

**Statistics.** Frobenius norms of each term in the coordinates of `Z`, their ratios, and the same after whitening by `Σ`. Means and
95% intervals over seeds, range over seeds, Monte Carlo errors within seed. No test: these are sizes. A Monte Carlo ratio is
withheld if the static norm is under ten standard errors.

**Result of the convex refit, adverse to the static law**
- Eq. (43) misses the refitted covariance derivative by 52% to 229% at `h` = 0.1, for every digit.
- The (A4) term is 0.04 to 0.77 of the static term. The (A0) drift is 0.45 to 1.05 of it, and larger than the (A4) term for
  all ten digits. Adding only the (A4) term does not repair the prediction; adding both leaves 2% to 7%, and about 1% at 16 times
  the records.
- The mean response is predicted within 0.4% to 2.3%. Covariance information from (43) is 0.9 to 4.3 times the refitted value.

**Limits.**
- A large ratio limits how far the static law carries over to a trained model. A small one does not validate Gaussian
  responses, the surrogate as a whole or finite training.
- (A0) was not in the review's request. It was added on 29 December 2026 after the convex refit showed the larger gap there,
  and before any network result. In the network, `K` covers the Gauss-Newton matrix only.
- The trained original is not a stationary point; the `offset` variant shows what its residual gradient changes.
