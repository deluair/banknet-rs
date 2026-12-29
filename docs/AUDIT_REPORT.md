# Stage 7 Adversarial Numerical, Econometric & Fairness Audit (`banknet-rs`)

**Audit Date:** 2026-12-29  
**Scope:** Complete line-by-line review of `docs/MATH_SPEC.md`, `crates/banknet-core/src/*.rs`, `crates/banknet-cli/src/main.rs`, `crates/banknet-core/tests/*.rs`, `benchmarks/generate_data.py`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, and `benchmarks/compare_parity.py`.

---

## 1. Executive Verdict

- **Overall Status:** **PASS** (all defects identified during the audit were fixed in-place and verified with regression tests, `scripts/verify.sh`, and `benchmarks/compare_parity.py`).
- **Zero-Dependency & Safety Compliance:** Confirmed. `crates/banknet-core/Cargo.toml` has an empty `[dependencies]` table; `crates/banknet-cli/Cargo.toml` depends exclusively on `banknet-core`; `#![forbid(unsafe_code)]` is active in both crates; zero `.unwrap()` or `.expect()` calls exist in library or CLI source; zero `.github/workflows/` files exist; all committed benchmark data files are $< 80\text{ KB}$.
- **Cross-Engine Parity (`1e-10` target):**
  - **Rust vs Python (NumPy/SciPy):** `51/51` deterministic checks PASS on `parity.csv` ($N = 50$, worst $|\Delta| = 1.94 \times 10^{-13}$) and `49/49` PASS on `scale.csv` ($N = 500$, worst $|\Delta| = 5.61 \times 10^{-13}$).
  - **Rust vs StataNow 19.5 SE:** `35/35` deterministic checks PASS on `parity.csv` (worst $|\Delta| = 1.93 \times 10^{-13}$, `0` missing keys) and `35/35` PASS on `scale.csv` (worst $|\Delta| = 5.61 \times 10^{-13}$, `0` missing keys).
  - **R (`benchmarks/bench_r.R`):** Code-audited line-by-line against `MATH_SPEC.md` and `bench_python.py` for exact algorithmic, tolerance, and tie-breaking parity (`Rscript` binary is not installed on this host, so `r_cross_check` is `null`; strict `r_results.json` verification was added to `compare_parity.py` for hosts where R is available).

---

## 2. Defects Found & Fixed

| # | Severity | File(s) | Defect Found | Fix Applied & Verification |
|---|---|---|---|---|
| 1 | **High** (Test Failure) | `crates/banknet-core/tests/integration_tests.rs` | `verify.sh` initially failed on `reviewer2_tail_precision_normal_welch_jb_es_constant_invariance`: the assertion compared `normal_inv_cdf(1.0 - 1e-15)` against `-normal_inv_cdf(1e-15)` (`diff = 9.916e-5`). In IEEE-754 `f64`, `1.0 - 1e-15` rounds to `1.0 - 9 * 2^{-53} = 1.0 - 9.992007221626409e-16 != 1 - 1e-15`, shifting the extreme tail quantile by $\approx 10^{-4}$ even though `normal_inv_cdf` itself was exact for its input bit-pattern. | Fixed the test to verify exact IEEE-754 complement symmetry (`normal_inv_cdf(p_hi) == -normal_inv_cdf(1.0 - p_hi)` to `1e-12`) plus exact dyadic tail symmetry at $q = 2^{-50}$ where `1.0 - q` is bit-exact. |
| 2 | **High** (Numerical Stability) | `crates/banknet-core/src/linalg.rs` (`LuFactorization::decompose`) | Scaled partial pivoting computed row scale factors `scale[i]`, but checked pivot singularity against global `1e-14 * a.inf_norm()` instead of per-row `1e-14 * scale[k]`. A completely well-conditioned diagonally disparate matrix such as $\operatorname{diag}(10^8, 10^{-8})$ was falsely rejected as `SingularMatrix`. | Replaced the global check with row-equilibrated `1e-14 * scale[k]`. Added regression test in `integration_tests.rs` verifying `lu_solve` on $\operatorname{diag}(10^8, 10^{-8})$ passes to `1e-13` while rank-deficient systems still return `Err(SingularMatrix)`. |
| 3 | **Medium** (Numerical Accuracy) | `crates/banknet-core/src/linalg.rs` (`spectral_radius_irreducible_block`) | Early-exit bracket check used `(cw_max - cw_min) <= 10.0 * tol * (1 + |lambda|)`. By Collatz–Wielandt, the midpoint error bound is $\frac{1}{2}(\text{cw\_max} - \text{cw\_min})$, so `10.0 * tol` allowed up to $5\times$ the caller's requested tolerance. | Tightened early-exit condition to `2.0 * tol * (1 + |lambda|)`, guaranteeing $|\hat{\lambda} - \rho(B)| \le \text{tol} \cdot (1 + |\hat{\lambda}|)$ mathematically. |
| 4 | **Medium** (Overflow / Precision) | `crates/banknet-core/src/linalg.rs` (`f_cdf`, `jacobi_eigen_symmetric`, `ln_gamma`, `cholesky_lower`) | (a) `f_cdf` computed `(d1 * x) / (d1 * x + d2)`, overflowing to `Inf / Inf = NaN` for extreme `x` (e.g. `1e308`); (b) `jacobi_eigen_symmetric` computed `(1.0 + tau * tau).sqrt()` instead of overflow-free `tau.hypot(1.0)`; (c) `ln_gamma(x)` evaluated Lanczos directly for $x < 0.5$ (`1.12e-13` error at $x = 10^{-4}$); (d) `cholesky_lower` used uncompensated dot products. | (a) Guarded `d1 * x` and `d1 * x + d2` finiteness in `f_cdf` (returning `1.0`); (b) switched Jacobi rotation angle to `hypot(1.0)`; (c) applied exact Gamma recurrence $\ln\Gamma(x) = \ln\Gamma(x+1) - \ln x$ for $x < 0.5$ (reducing error at $x = 10^{-4}$ from `1.12e-13` to `1.8e-15`); (d) switched `cholesky_lower` to `dot_compensated_same_len`. Added regression tests for `f_cdf(1e308)` and `ln_gamma(1e-4)`. |
| 5 | **Medium** (Benchmark Parity Gap) | `crates/banknet-cli/src/main.rs`, `benchmarks/compare_parity.py` | `banknet bench` omitted `"dynamic_proportional_av"` from its `key_estimates` JSON object (emitting 11 keys instead of the 12 emitted by Python, R, and Stata). Worse, `compare_parity.py` guarded Stata comparisons with `if k in r_est and k in s_est`, silently skipping `dynamic_proportional_av` instead of failing on missing keys, and ignored Stata's 27 granular `parity_full` / `scale_full` fields. | Added `"dynamic_proportional_av"` to `banknet bench` `key_estimates`. Hardened `compare_parity.py` to fail on any missing cross-check key, cross-check all 35 deterministic metrics in `stata_results.json` (`key_estimates` + `parity_full`/`scale_full`), and support `r_results.json` cross-checks. |
| 6 | **Low** (Spec / Doc Clarity) | `docs/MATH_SPEC.md`, `crates/banknet-core/src/firesale.rs` | (a) Section 3.2 of `MATH_SPEC.md` wrote $s_i(t) = D$ if $h_i(t) > 0$ and $s_i(t-1) \neq I$, which overlapped with $s_i(t-1) = D \to I$ (the code correctly required $s_i(t-1) = U$); (b) `FireSaleConfig::max_rounds` doc comment stated "`1` yields a single fire-sale round", whereas round `0` is the exogenous shock and `max_rounds = 2` is required for 1 endogenous fire-sale spillover round. | Corrected both `MATH_SPEC.md` (Section 3.2: $s_i(t-1) = U$) and `firesale.rs` doc comments. |

---

## 3. Pillar-by-Pillar Mathematical & Econometric Audit

1. **Matrix Orientation & Balance-Sheet Identities:**
   - Verified canonical orientation $X_{ij}$ (lender $i$'s claim on borrower $j$, $X_{ii} = 0$), $L = X^\top$, $a = X\mathbf{1}$, $l = X^\top\mathbf{1} = \bar{p}$, $\Lambda_{ij} = X_{ij}/E_i$, $(\Pi^\top)_{ij} = \Pi_{ji} = X_{ij}/\bar{p}_j$ consistently across `network.rs`, `reconstruction.rs`, `debtrank.rs`, `clearing.rs`, `firesale.rs`, and all three benchmark oracles.
2. **Maximum-Entropy RAS & Minimum-Density (Anand, Craig & von Peter 2015):**
   - Verified zero-diagonal feasibility theorem ($a_i + l_i \le Z$), exact star-boundary handling ($a_k + l_k = Z$), log-domain `log_sum_exp` stabilization, gauge centering, and generalized KL divergence $D_{\text{KL}}(X \| P) = \sum_{(i,j)\in\mathcal{E}} [X_{ij}\ln(X_{ij}/P_{ij}) - X_{ij} + P_{ij}] \ge 0$.
   - Verified the $O(|A| + |L|)$ `extreme_candidates_stack` optimization in `select_greedy_dissortative_pair` preserves exact global maximization of $Q_{ij} = \max(AD_i/LD_j, LD_j/AD_i)$ with deterministic lexicographic `(i, j)` tie-breaking, and confirmed exact marginal preservation under Lemma 2.2 augmenting 2-edge rewiring and Phase B 4-cycle SA swaps.
3. **DebtRank (Battiston et al. 2012; Bardoscia et al. 2015, 2016):**
   - Verified Battiston (2012) capped impact $W_{ij} = \min(1, X_{ij}/E_i)$ and single-pass $\{U, D, I\}$ state transitions with explicit non-convergence error if `max_iter` truncates active waves.
   - Verified Bardoscia (2015/2016) telescoping equivalence (Proposition 3.1), exact Leontief unsaturated fixed point $(I - \Lambda_{\mathcal{U}\mathcal{U}})^{-1}(h_{\mathcal{U}}(0) + \Lambda_{\mathcal{U}\mathcal{D}}\mathbf{1}_{\mathcal{D}})$ (max residual `1.83e-12` on `parity.csv`), and non-overflowing evaluation of $p_\alpha(h) = h\exp(\alpha(h-1))$ for $\alpha \ge 0$.
4. **Rogers–Veraart (2013) & Eisenberg–Noe (2001) Clearing:**
   - Verified Modified Fictitious Default Algorithm for $p^+$ with nonsingular M-matrix solves and singular $\beta = 1$ closed-cycle fallback.
   - Formally verified the hybrid upward Tarski + linear block acceleration solver for the least equilibrium $p^-$: whenever $M = I - \beta (\Pi^\top)_{\mathcal{D},\mathcal{D}}$ is nonsingular (so $\rho(\beta (\Pi^\top)_{\mathcal{D},\mathcal{D}}) < 1$ even at $\beta = 1$) and $0 \le q^* = M^{-1}\text{rhs} \le \bar{p}_{\mathcal{D}}$, the linear iterates $u^{(m+1)} = L_{\mathcal{D}}(u^{(m)})$ satisfy $u^{(m)} \le \Phi_{\mathcal{D}}(u^{(m)}, \bar{p}_{\mathcal{S}}) \le p_{\mathcal{D}}^-$, proving $q^* = \lim_m u^{(m)} \le p_{\mathcal{D}}^-$ with zero overshoot.
   - Verified Rogers & Veraart (2013, Prop. 4.1) rescue consortium surplus $G(M) - T_{\text{req}}$.
5. **Greenwood–Landier–Thesmar (2015) Fire Sales & Monte Carlo Inference:**
   - Verified exact debt-to-equity leverage $b_i = (A_i - E_i)/E_i$, additivity $\sum_i S_i = AV$ (verified to `1.39e-17` on `parity.csv`, `0.0` on `scale.csv`), analytical $\nabla_{f_1} AV$, symmetric similarity eigensolve for $\rho(\mathcal{G})$, dynamic equity conservation, `exp_m1` log-linear price impact, covariance-matched Student-$t_\nu$ scaling $\sqrt{(\nu-2)/\nu}$, Welford/Pébay DOF-corrected moments ($S-1$, $G_1$, $G_2$), Hyndman–Fan Type 7 quantiles, exact Acerbi–Tasche (2002) coherent Expected Shortfall, and bit-exact $O(S)$ quickselect bootstrap tails.

---

## 4. Benchmark Fairness Audit

- **Identical Inputs & Parameters:** All four implementations (`banknet`, `bench_python.py`, `bench_r.R`, `bench_stata.do`) read the exact same `benchmarks/data/parity.csv` ($N = 50$, real overlapping FDIC banks on `2025-12-31`) and `benchmarks/data/scale.csv` ($N = 500$, real FDIC wholesale banks on `2025-12-31`), using identical tolerances (`1e-12` for RAS/DebtRank/Clearing/Fire-Sale, `1e-14` clearing solvency tie tol), identical $(\alpha, \beta) = (0.85, 0.85)$, identical `1,000` covariance-matched Student-$t_5$ scenarios, identical `200` bootstrap resamples, and identical `3` warm timed runs after a cold run.
- **No Unfair Shortcuts in Rust:**
  - Rust's `firesale_mc` actually computes **more** work than Python/R/Stata (4 separate 200-resample bootstraps covering `AV`, total equity loss, defaults, and amplification, plus per-bank loss and default tracking and skewness/kurtosis), while Python/R/Stata bootstrap only `AV`.
  - Both 1-thread (`--threads 1`, directly comparable to single-threaded `OPENBLAS_NUM_THREADS=1` Python and StataNow SE) and 16-thread Rust timings are reported explicitly.
  - **Transparent Algorithmic Note on DebtRank $\rho(\Lambda)$:** Rust computes only the Perron–Frobenius spectral radius via Tarjan SCC + shifted power iteration ($O(K N^2)$), whereas Python/R/Stata call their standard full eigensolver (`np.linalg.eigvals` / `eigen()` / `eigenvalues()`, $O(N^3)$). On `scale.csv` ($N = 500$), this contributes $\approx 35\text{ ms}$ out of Python's $833\text{ ms}$ total runtime ($< 5\%$).
- **Measured End-to-End Performance (`benchmarks/compare_parity.py`, 2026-12-29):**
  - **`parity.csv` ($N = 50$, 1,000 MC scenarios):** Rust 16T `5.75 ms` (`10.85x` vs Python `62.40 ms`; `15.3x` vs Stata `88 ms`); Rust 1T `18.00 ms` (`3.47x` vs Python).
  - **`scale.csv` ($N = 500$, 1,000 MC scenarios):** Rust 16T `59.01 ms` (`14.11x` vs Python `832.75 ms`; `16.0x` vs Stata `945 ms`); Rust 1T `161.40 ms` (`5.16x` vs Python).
  - Note: On `scale.csv` `clearing` alone, Python's LAPACK-backed `scipy.linalg.solve` (`1.54 ms`) is faster than pure-std Rust's compensated LU (`3.55 ms`), reported candidly without hiding the stage breakdown.

---

## 5. Verification Gate Summary

- `bash scripts/verify.sh`: **PASS** (`zero .github/workflows`, `cargo fmt --check`, `cargo clippy --all-targets -D warnings`, `52/52` release tests passing: `7` CLI + `9` core rigor + `36` integration/adversarial tests).
- `benchmarks/compare_parity.py`: **PASS** (`all_parity_pass: true`; Python `51/51` + `49/49` PASS; Stata `35/35` + `35/35` PASS; all stochastic MC statistics within `1.30` combined bootstrap SEs).
