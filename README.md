# banknet-rs

**Interbank Systemic Contagion in Pure Base Rust:** Maximum-Entropy RAS/Sinkhorn–Knopp & Minimum-Density Network Reconstruction, Linear/Nonlinear DebtRank, Rogers–Veraart Clearing with Bankruptcy Default Costs, and Greenwood–Landier–Thesmar Fire-Sale Cascades.

`banknet-rs` implements the four canonical pillars of empirical systemic banking risk analysis in strict IEEE-754 `f64` precision with **zero external runtime or build dependencies**. `crates/banknet-core/Cargo.toml` carries an empty `[dependencies]` table; `crates/banknet-cli/Cargo.toml` depends solely on [`banknet-core`](crates/banknet-core/Cargo.toml) (no `clap`, `serde`, `rand`, `nalgebra`, or `rayon`).

---

## Why Pure Base Rust Matters for Quantitative Banking Research

Supervisory balance-sheet disclosures (FDIC Call Reports, FFIEC wholesale funding schedules, BIS Locational Banking Statistics) report bank-level aggregate interbank assets $a_i$ and liabilities $l_i$, while the bilateral $N \times N$ exposure matrix $X_{ij}$ remains unobserved. Rigorous systemic-risk measurement requires solving a coupled pipeline:

1. **Bilateral Matrix Reconstruction:** Inferring dense Maximum-Entropy ($D_{\text{KL}}$-minimizing) or sparse core–periphery Minimum-Density networks inside the zero-diagonal transportation polytope $\mathcal{T}_0(a, l)$ when bank sizes span $> 10^6\times$.
2. **Cyclic & Nonlinear Distress Propagation:** Computing single-pass and cyclic mark-to-market equity contagion operators, Perron–Frobenius spectral stability $\rho(\Lambda)$, and Leontief sensitivities.
3. **Discontinuous Equilibrium Clearing:** Solving the Knaster–Tarski lattice bounds $[p^-, p^+]$ under positive bankruptcy default costs $(\alpha, \beta)$ and evaluating rescue-consortium feasibility.
4. **Fire-Sale Stress Testing:** Running $S \ge 1{,}000$ correlated heavy-tailed leverage-targeting liquidation cascades with nonparametric bootstrap tail inference ($\text{VaR}_{95}$, $\text{ES}_{95}$).

In interpreted environments, sparse greedy link allocation, cyclic fixed-point loops, and thousands of dynamic balance-sheet cascades are bottlenecked by interpreter dispatch, while external BLAS/OpenMP pools introduce supply-chain fragility and thread-dependent floating-point rounding. `banknet-rs` eliminates both bottlenecks:

- **Zero external crates or FFI:** Compiles directly with `rustc` and `std` (`std::thread::scope` for multi-core scenario parallelism) in air-gapped central-bank, regulatory, and university cluster environments.
- **Safety & typed errors:** `#![forbid(unsafe_code)]` across both crates, `#![deny(missing_docs)]` on `banknet-core`, and zero `.unwrap()` or `.expect()` calls in library or CLI code (all fallible paths return `Result<T, BanknetError>`).
- **Numerical stability & bit-exact reproducibility:** Kahan–Babuška–Neumaier compensated summation (`neumaier_sum`), log-domain `log_sum_exp` Sinkhorn–Knopp scaling, row-equilibrated scaled partial-pivoted LU factorization, and deterministic scenario-indexed `SplitMix64` + `Xoshiro256PlusPlus` PRNG streams invariant to thread count and host architecture.

---

## Live Measured Benchmarks

All timings, thread-scaling metrics, and cross-engine parity comparisons below come **exclusively** from [`benchmarks/results.json`](benchmarks/results.json) (recorded `2026-12-29T17:34:15Z`, primary host `b3`; all executed engine diagnostics exited `0`: `primary_rc = 0`, `r_rc = 0`, `stata_rc = 0`, `m4_rc = 0`, `ms5_rc = 0`). No number is invented or extrapolated.

**Workload specification:**
- **`scale.csv` (`77 KB`):** $N = 500$ real FDIC wholesale banks on `2025-12-31`, $K = 3$ illiquid asset classes, $S = 1{,}000$ covariance-matched Student-$t_5$ scenarios, $200$ bootstrap resamples, $(\alpha, \beta) = (0.85, 0.85)$, seed `42`, `3` warm timed runs after `1` cold run.
- **`parity.csv` (`7.9 KB`):** $N = 50$ real overlapping FDIC banks on `2025-12-31`, identical parameters and scenario counts.
- **Missing-slot disclosure:** In [`benchmarks/results.json`](benchmarks/results.json), `rust_b3` and `rust_parity` are `null`. Accordingly, no Rust timing is imputed for host `b3` or `parity.csv` below; `rust_ms5`, `rust_m4`, `rust_m5`, `rust_mm4`, `python_m4`, `python_b3`, `r_m5`, and `stata_mm4` are all populated.

### End-to-End Runtime on `scale.csv` ($N = 500$ Banks, $1{,}000$ MC Scenarios)

| Engine | Host | Threads | Cold (ms) | Warm Median (ms) | Min–Max (ms) | Load (ms) | Same-Host vs Rust | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `banknet` (Rust `0.1.0`) | `ms5` | 18 | 6.21 | **5.09** | 4.95–5.30 | 0.56 | — (fastest host) | — |
| `banknet` (Rust `0.1.0`) | `m4` | 10 | 9.16 | **7.96** | 7.94–8.18 | 0.66 | 1.00× | — |
| `banknet` (Rust `0.1.0`) | `m5` | 10 | 14.03 | **8.24** | 7.74–9.52 | 1.79 | 1.00× | — |
| `banknet` (Rust `0.1.0`) | `mm4` | 10 | 12.98 | **10.89** | 10.71–11.16 | 1.52 | 1.00× | — |
| `banknet` (Rust `0.1.0`, 1T) | `ms5` | 1 | — | 15.83 | — | — | 3.11× vs 18T (`ms5`) | — |
| `banknet` (Rust `0.1.0`, 1T) | `m5` | 1 | — | 17.85 | — | — | 2.17× vs 10T (`m5`) | — |
| `banknet` (Rust `0.1.0`, 1T) | `m4` | 1 | — | 20.00 | — | — | 2.51× vs 10T (`m4`) | — |
| `banknet` (Rust `0.1.0`, 1T) | `mm4` | 1 | — | 20.97 | — | — | 1.93× vs 10T (`mm4`) | — |
| Python `3.12.13` / NumPy `2.6.0` | `m4` | 1 (BLAS) | 349.61 | 341.51 | 338.54–349.06 | 0.88 | 42.91× slower (vs 10T) / 17.08× (vs 1T) | 301.31 |
| R `4.6.2` (`2026-10-29`) | `m5` | — | 760.00 | 586.00 | 582.00–611.00 | — | 71.10× slower (vs 10T) / 32.83× (vs 1T) | — |
| Python `3.12.3` / NumPy `2.6.0` | `b3` | 1 (BLAS) | 812.35 | 784.06 | 777.18–784.29 | 1.70 | `rust_b3` is `null` | 239.92 |
| StataNow `19.5 SE` | `mm4` | 1 (SE) | 1012.00 | 981.00 | 979.00–1022.00 | 25.00 | 90.09× slower (vs 10T) / 46.78× (vs 1T) | — |

Cross-host ratios versus the fastest measured Rust host (`rust_ms5`, `5.09 ms`, 18 threads): `python_m4` is `67.15×` slower (`341.51 / 5.09`), `r_m5` is `115.22×` slower (`586.00 / 5.09`), `python_b3` is `154.16×` slower (`784.06 / 5.09`), and `stata_mm4` is `192.89×` slower (`981.00 / 5.09`).

### Stage-by-Stage Warm Median Breakdown on `scale.csv` ($N = 500$, ms)

| Stage | `rust_ms5` (18T) | `rust_m4` (10T) | `rust_m5` (10T) | `rust_mm4` (10T) | `python_m4` (1T) | `r_m5` | `python_b3` (1T) | `stata_mm4` (SE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ras` | 0.34 | 0.38 | 0.52 | 0.40 | 5.51 | 5.00 | 13.35 | 11.00 |
| `mindens` | 0.94 | 0.88 | 1.19 | 1.16 | 90.07 | 44.00 | 148.70 | 135.00 |
| `debtrank` | 1.43 | 1.82 | 2.06 | 2.05 | 28.02 | 85.00 | 54.86 | 189.00 |
| `clearing` | 0.45 | 0.53 | 0.68 | 0.58 | 0.68 | 2.00 | 1.43 | 7.00 |
| `firesale_glt` | 0.11 | 0.13 | 0.16 | 0.15 | 1.49 | 1.00 | 2.34 | 1.00 |
| `firesale_mc` | 1.68 | 3.96 | 3.33 | 6.36 | 216.67 | 445.00 | 559.18 | 638.00 |

Same-host stage speedups computed directly from unrounded `benchmarks/results.json` values:

| Stage | `m4`: `python_m4 / rust_m4` | `m5`: `r_m5 / rust_m5` | `mm4`: `stata_mm4 / rust_mm4` |
|---|---:|---:|---:|
| `ras` | 14.54× | 9.59× | 27.57× |
| `mindens` | 102.69× | 36.98× | 116.76× |
| `debtrank` | 15.38× | 41.26× | 92.14× |
| `clearing` | 1.30× | 2.95× | 12.07× |
| `firesale_glt` | 11.17× | 6.06× | 6.70× |
| `firesale_mc` | 54.69× | 133.74× | 100.27× |

### Reference Timings on `parity.csv` ($N = 50$ Banks, $1{,}000$ MC Scenarios)

| Engine | Host | Cold (ms) | Warm Median (ms) | Min–Max (ms) | Load (ms) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|
| Python `3.12.13` / NumPy `2.6.0` | `m4` | 31.43 | 29.06 | 28.83–29.24 | 0.99 | 100.31 |
| R `4.6.2` (`2026-10-29`) | `m5` | 182.00 | 39.00 | — | — | — |
| Python `3.12.3` / NumPy `2.6.0` | `b3` | 66.64 | 58.89 | 58.70–60.18 | 2.11 | 105.56 |
| StataNow `19.5 SE` | `mm4` | 292.00 | 92.00 | 91.00–94.00 | 193.00 | — |
| `banknet` (`rust_parity`) | — | `null` | `null` | — | — | — |

`rust_parity` is `null` in [`benchmarks/results.json`](benchmarks/results.json); standalone Rust-vs-Python and Rust-vs-StataNow validation runs on `parity.csv` are documented in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

---

## Mathematical Formulation & Implemented Estimators

Every module enforces one canonical matrix orientation (see [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md) for complete theorems, stability proofs, and edge-case analysis):

- $X \in \mathbb{R}_{\ge 0}^{N \times N}$: bilateral **claims** matrix ($X_{ij} \ge 0$ is lender $i$'s claim on borrower $j$, $X_{ii} = 0$).
- $L = X^\top$: bilateral nominal **liabilities** matrix ($L_{ij} = X_{ji}$ owed by $i$ to $j$).
- $a = X\mathbf{1}$ (interbank asset marginals), $l = X^\top\mathbf{1} = \bar{p}$ (interbank liability marginals), total interbank volume $Z = \sum_{i=1}^N a_i = \sum_{j=1}^N l_j$.
- Bank equity $E_i$, external assets $e_i^A$, total assets $A_i = a_i + e_i^A$, and debt-to-equity leverage $b_i = (A_i - E_i)/E_i$.

### 1. Interbank Matrix Reconstruction (`banknet_core::reconstruction`)

The zero-diagonal transportation polytope $\mathcal{T}_0(a, l) = \{X \in \mathbb{R}_{\ge 0}^{N \times N} : X\mathbf{1} = a,\; X^\top\mathbf{1} = l,\; X_{ii} = 0\}$ is nonempty if and only if $a_i + l_i \le Z$ for every bank $i \in \{1, \dots, N\}$ (Max-Flow/Min-Cut Theorem 2.1).

- **Maximum-Entropy RAS / Sinkhorn–Knopp** (Bacharach 1965; Sinkhorn 1967; Upper & Worms 2004): minimizes the generalized Kullback–Leibler divergence $D_{\text{KL}}(X \| P) = \sum_{(i,j)\in\mathcal{E}} [X_{ij}\ln(X_{ij}/P_{ij}) - X_{ij} + P_{ij}]$ via log-domain Sinkhorn–Knopp updates:
  $$f_i^{(k+1)} = \ln a_i - \operatorname{lse}_{j \neq i}\!\bigl(\pi_{ij} + g_j^{(k)}\bigr), \qquad g_j^{(k+1)} = \ln l_j - \operatorname{lse}_{i \neq j}\!\bigl(\pi_{ij} + f_i^{(k+1)}\bigr),$$
  with $\pi_{ij} = \ln P_{ij}$, gauge centering, analytical star-boundary resolution ($a_k + l_k = Z$), and Neumaier-compensated marginal residuals ($\le 10^{-12}$ default).
- **Minimum-Density Reconstruction** (Anand, Craig & von Peter 2015, *JBF*): minimizes fixed link-maintenance costs plus quadratic marginal deficits:
  $$V(X) = c \sum_{i=1}^N \sum_{j=1}^N \mathbb{1}(X_{ij} > 0) + \sum_{i=1}^N \Bigl[\alpha_i \bigl(AD_i(X)\bigr)^2 + \delta_i \bigl(LD_i(X)\bigr)^2\Bigr],$$
  pairing lenders and borrowers using the dissortative propensity $Q_{ij} = \max(AD_i / LD_j,\, LD_j / AD_i)$, exact zero-diagonal augmenting 2-edge rewiring (Lemma 2.2), and optional Phase B marginal-preserving 4-cycle simulated annealing. Basic feasible solutions satisfy $\max(|\mathcal{I}_+|, |\mathcal{J}_+|) \le |E(X)| \le 2N - 1$.

### 2. Linear & Nonlinear DebtRank (`banknet_core::debtrank`)

- **Original Single-Pass DebtRank** (Battiston et al. 2012, *Sci Rep*): capped impact matrix $W_{ij} = \min(1, X_{ij}/E_i)$ with discrete node states $s_i(t) \in \{U, D, I\}$ preventing cyclic revisits, terminating in at most $N + 1$ steps.
- **Cyclic Linear & Nonlinear DebtRank** (Bardoscia et al. 2015, 2016, *PLoS ONE*): uncapped interbank leverage matrix $\Lambda_{ij} = X_{ij}/E_i$ iterated via the drift-free monotone fixed-point operator (algebraically equivalent to the incremental recurrence, Proposition 3.1):
  $$h_i(t+1) = \min\!\left(1,\; h_i(0) + \sum_{j=1}^N \Lambda_{ij}\, p\bigl(h_j(t)\bigr)\right), \qquad R(\psi) = \sum_{i=1}^N \bigl(h_i^* - h_i(0)\bigr)\, v_i,$$
  supporting Linear $p(h) = h$, Exponential $h\exp(\alpha(h-1))$, Power-Law $h^\gamma$, and Threshold/Furfine $\mathbb{1}(h \ge \tau)$. Computes the Perron–Frobenius spectral radius $\rho(\Lambda)$ (asymptotic stability threshold $\rho(\Lambda) < 1$), exact unsaturated Leontief inverse $(I - \Lambda_{\mathcal{U}\mathcal{U}})^{-1}$, and full $N$-bank systemic importance profiles.

### 3. Interbank Clearing with Bankruptcy Default Costs (`banknet_core::clearing`)

Given relative liabilities $\Pi_{ij} = L_{ij}/\bar{p}_i$ and bankruptcy recovery fractions $(\alpha, \beta) \in [0, 1]^2$, a Rogers & Veraart (2013, *MS*) clearing vector solves the discontinuous order-preserving fixed point $p = \Phi(p)$ (reducing to Eisenberg & Noe 2001 when $\alpha = \beta = 1$):

$$\Phi_i(p) = \begin{cases} \bar{p}_i & \text{if } e_i + \sum_{j=1}^N \Pi_{ji} p_j \ge \bar{p}_i, \\[4pt] \alpha\, e_i + \beta \sum_{j=1}^N \Pi_{ji} p_j & \text{if } e_i + \sum_{j=1}^N \Pi_{ji} p_j < \bar{p}_i. \end{cases}$$

By the Knaster–Tarski fixed-point theorem, the set of clearing equilibria forms a nonempty complete lattice possessing unique greatest ($p^+$) and least ($p^-$) equilibria. `banknet-rs` solves $p^+$ in at most $N$ waves via the Modified Fictitious Default Algorithm using exact M-matrix block solves $(I_{|\mathcal{D}|} - \beta \Pi_{\mathcal{D},\mathcal{D}}^\top) p_{\mathcal{D}} = \alpha e_{\mathcal{D}} + \beta \Pi_{\mathcal{S},\mathcal{D}}^\top \bar{p}_{\mathcal{S}}$ (with monotone Tarski fallback for singular $\beta = 1$ closed cycles), solves $p^-$ and the equilibrium multiplicity gap $\|p^+ - p^-\|_1$, decomposes deadweight costs $C_{\text{ext}} = (1-\alpha)\sum_{i\in\mathcal{D}} e_i$ and $C_{\text{ib}} = (1-\beta)\sum_{i\in\mathcal{D}} (\Pi^\top p^+)_i$, and checks collective rescue consortium incentive compatibility $G(M) - T_{\text{req}} > 0$ (Proposition 4.1).

### 4. Leverage-Targeting Fire-Sale Cascades & Monte Carlo Stress Testing (`banknet_core::firesale`)

- **Analytical Single-Round GLT** (Greenwood, Landier & Thesmar 2015, *JFE*): for portfolio weights $M \in \mathbb{R}_{\ge 0}^{N \times K}$, leverage $B = \operatorname{diag}(b_i)$, linear price-impact slopes $L_{\text{imp}} = \operatorname{diag}(\ell_k)$, and initial return shock $f_1 \in \mathbb{R}^K$:
  $$\phi_1 = A B M f_1, \qquad f_2 = L_{\text{imp}} M^\top A B M f_1, \qquad \Delta E_2 = A M f_2,$$
  $$AV(f_1) = -\frac{\mathbf{1}^\top \Delta E_2}{E_{\text{tot}}}, \qquad IV_i(f_1) = -\frac{\Delta E_{2,i}}{E_i}, \qquad \sum_{i=1}^N S_i(f_1) = AV(f_1),$$
  with exact vulnerability gradient $\nabla_{f_1} AV$ and multi-round amplification spectral radius $\rho(\mathcal{G})$, $\mathcal{G} = L_{\text{imp}} M^\top A B M$.
- **Dynamic Multi-Round Cascades & Parallel Monte Carlo (`std::thread::scope`):** extends GLT (2015) and Duarte & Eisenbach (2021) with mark-to-market solvency tracking, `Proportional` vs. `LiquidityPeckingOrder` liquidation, `Linear` vs. `Exponential` (`exp_m1`) price impact, $S$ Multivariate Normal or covariance-matched Student-$t_\nu$ ($\sqrt{(\nu-2)/\nu}$ scaling) shocks, Welford DOF-corrected moments ($S-1$ SD, adjusted Fisher–Pearson skewness $G_1$, unbiased excess kurtosis $G_2$), Hyndman–Fan (1996) Type 7 $\text{VaR}_\alpha$, coherent Acerbi–Tasche (2002) $\text{ES}_\alpha$, and nonparametric bootstrap SEs and 95% confidence intervals.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
# Compiles target/release/banknet using only Rust std
```

### CLI Usage (`banknet`)

The binary auto-detects FDIC wholesale funding, FDIC Call Reports, BIS LBS, unified bank-marginals CSVs, and dense bilateral claims matrices:

```bash
# Self-contained synthetic core-periphery contagion benchmark
./target/release/banknet demo --banks 100 --scenarios 1000

# Full 4-pillar contagion pipeline on CSV data
./target/release/banknet estimate \
  --input benchmarks/data/scale.csv \
  --scenarios 1000 --bootstrap 200 --alpha 0.85 --beta 0.85 --seed 42 \
  --output out_estimate.json

# Machine-readable parity metrics & vectors JSON
./target/release/banknet parity \
  --input benchmarks/data/parity.csv \
  --scenarios 1000 --alpha 0.85 --beta 0.85 --seed 42 \
  --output out_parity.json

# Cold + warm end-to-end timing benchmark
./target/release/banknet bench \
  --input benchmarks/data/scale.csv \
  --runs 3 --scenarios 1000 --bootstrap 200 --seed 42 \
  --output out_bench.json
```

Single-pillar commands (`reconstruct`, `debtrank`, `clearing`, `firesale`) are also built in; run `./target/release/banknet help` for full options. To reproduce the 5-table PhD Monte Carlo power & empirical replication study, run:

```bash
cargo run --release --example phd_replication
```

### Rust Library API Example

```rust
use banknet_core::{
    compute_clearing_bounds, compute_debtrank, reconstruct_max_entropy_ras,
    reconstruct_min_density, run_firesale_linear_glt, run_firesale_scenarios, BankPortfolio,
    DebtRankConfig, FireSaleConfig, InterbankNetwork, Matrix, MinDensConfig, NetworkMarginals,
    RasConfig, Result, ScenarioShockSpec, ShockDistribution,
};

fn run_pipeline() -> Result<()> {
    // 1. Reconstruct zero-diagonal bilateral claims from balanced marginals
    let assets = vec![40.0, 25.0, 15.0, 20.0];
    let liabilities = vec![35.0, 30.0, 20.0, 15.0];
    let marginals = NetworkMarginals::new(assets, liabilities, None, 1e-12)?;
    let ras = reconstruct_max_entropy_ras(&marginals, &RasConfig::default())?;
    let mindens = reconstruct_min_density(&marginals, &MinDensConfig::default())?;

    // 2. Build network and run cyclic linear DebtRank (Bardoscia et al. 2015)
    let equity = vec![12.0, 8.0, 5.0, 7.0];
    let external_assets = vec![30.0, 20.0, 15.0, 18.0];
    let net = InterbankNetwork::new(ras.matrix, equity.clone(), external_assets, None, None)?;
    let dr = compute_debtrank(&net, &[0.5, 0.0, 0.0, 0.0], &DebtRankConfig::default())?;

    // 3. Solve Rogers–Veraart (2013) lattice bounds (alpha = beta = 0.85)
    let bounds = compute_clearing_bounds(&net, 0.85, 0.85, 1e-12)?;

    // 4. GLT (2015) analytical fire-sale vulnerability + 1,000-scenario Student-t5 stress test
    let weights = Matrix::from_vec(
        4,
        2,
        vec![0.60, 0.30, 0.55, 0.35, 0.50, 0.40, 0.65, 0.25],
    )?;
    let total_assets = vec![70.0, 45.0, 30.0, 38.0];
    let portfolio = BankPortfolio::new(
        total_assets,
        equity,
        weights,
        vec![1e-4, 2e-4],
        None,
        None,
    )?;
    let glt = run_firesale_linear_glt(&portfolio, &[-0.05, -0.03])?;
    let cov = Matrix::from_vec(2, 2, vec![4e-4, 1e-4, 1e-4, 2e-4])?;
    let spec = ScenarioShockSpec {
        num_scenarios: 1_000,
        distribution: ShockDistribution::MultivariateStudentT {
            mean: vec![-0.02, -0.015],
            covariance: cov,
            df: 5.0,
        },
        master_seed: 42,
        num_threads: None,
        bootstrap_resamples: 200,
        min_return_floor: -0.95,
    };
    let mc = run_firesale_scenarios(&portfolio, &FireSaleConfig::default(), &spec)?;

    println!(
        "ras_iter={} mindens_edges={} debtrank={:.6} rv_shortfall={:.6} mult_l1={:.3e} glt_av={:.6} mc_es95={:.6}",
        ras.iterations,
        mindens.active_edges,
        dr.debtrank,
        bounds.greatest.total_shortfall,
        bounds.multiplicity_gap_l1,
        glt.aggregate_vulnerability,
        mc.aggregate_vulnerability.es_95
    );
    Ok(())
}
```

---

## Foreign Language Wrappers (Python, R & Stata)

Zero-extra-crate wrappers marshal inputs/outputs via temporary CSV/JSON around the compiled `banknet` binary (build first with `cargo build --release`, or set `BANKNET_BIN`).

- **Python ([`wrappers/python/banknet_py.py`](wrappers/python/banknet_py.py)):** Stdlib + NumPy (`reconstruct`, `debtrank`, `clearing`, `firesale`, `estimate`, `parity`); 0-based `shock_bank`. Run doctests with `PYTHONPATH=wrappers/python python3 -m doctest -v wrappers/python/banknet_py.py`.
- **R ([`wrappers/r/banknet.R`](wrappers/r/banknet.R)):** `data.table::fwrite` + base-R/optional `jsonlite` (`banknet_estimate`, `banknet_reconstruct`, `banknet_debtrank`, `banknet_clearing`, `banknet_firesale`); 1-based `shock_bank`.
- **Stata ([`wrappers/stata/banknet.ado`](wrappers/stata/banknet.ado)):** Zero-SSC `eclass` command (Stata 16+ / StataNow 19.5) writing full-precision CSV and parsing JSON in Mata into `e()` / `r()` and `e(summary)`; 1-based `shockbank()`.

---

## Numerical Parity, Data Provenance & Verification

### Cross-Engine Parity on `scale.csv` ($N = 500$, `benchmarks/results.json`)

Every deterministic estimator agrees well inside the `1e-10` parity target across Rust, Python/NumPy/SciPy, R `4.6.2`, and StataNow `19.5 SE`:

| Comparison vs `rust_m5` | Max Abs Diff | Limiting Metric | `debtrank_linear` Diff | `clearing_rv_greatest_shortfall` Diff | `glt_av` Diff | `dynamic_proportional_av` Diff |
|---|---:|---|---:|---:|---:|---:|
| `rust_m4` (10T) | `0.000e+00` | — (bit-exact) | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `rust_mm4` (10T) | `0.000e+00` | — (bit-exact) | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `rust_ms5` (18T) | `0.000e+00` | — (bit-exact) | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `python_b3` (NumPy `2.6.0`) | `5.610e-13` | `debtrank_spectral_radius` | `2.776e-17` | `7.105e-15` | `1.388e-17` | `1.041e-17` |
| `python_m4` (NumPy `2.6.0`) | `5.614e-13` | `debtrank_spectral_radius` | `2.776e-17` | `0.000e+00` | `0.000e+00` | `1.041e-17` |
| `r_m5` (R `4.6.2`) | `5.611e-13` | `debtrank_spectral_radius` | `7.494e-16` | `2.132e-14` | `3.469e-17` | `2.776e-17` |
| `stata_mm4` (StataNow `19.5 SE`) | `5.613e-13` | `debtrank_spectral_radius` | `1.110e-16` | `2.487e-14` | `3.469e-17` | `1.041e-17` |

Exact structural and point estimates match across every engine on `scale.csv`: `ras_iterations = 12`, `mindens_active_edges = 999` ($2N - 1$), `clearing_multiplicity_l1 = 0.0`, `debtrank_linear = 0.16704992652882644` (Rust), `glt_av = 0.04486598628752721` (Rust), and `dynamic_proportional_av = 0.028569831466971982` (Rust). All four Rust hosts (`ms5` at 18T; `m5`, `m4`, `mm4` at 10T) produce bit-identical Monte Carlo outputs: `mc_mean_av = 0.01485113293474497`, `mc_var95_av = 0.02841253403434834`, and `mc_es95_av = 0.028669092263147244`.

On `parity.csv` ($N = 50$) in [`benchmarks/results.json`](benchmarks/results.json), `python_b3`, `python_m4`, `r_m5`, and `stata_mm4` agree within `1.332e-15` across all deterministic metrics (`rust_parity` is `null` in that snapshot). In the standalone Stage 7 vector-level parity audit ([`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md)), Rust passed `51/51` checks vs Python on `parity.csv` (worst `1.94e-13`), `49/49` vs Python on `scale.csv` (worst `5.61e-13`), `35/35` vs StataNow on `parity.csv` (worst `1.93e-13`), and `35/35` vs StataNow on `scale.csv` (worst `5.61e-13`).

**Stochastic Monte Carlo agreement on `scale.csv` ($S = 1{,}000$ independent Student-$t_5$ draws per engine's native PRNG):**

| Engine | `mc_mean_av` | `mc_var95_av` | `mc_es95_av` |
|---|---:|---:|---:|
| Rust (`ms5`/`m5`/`m4`/`mm4`) | `0.014851` | `0.028413` | `0.028669` |
| Python (`b3`/`m4`) | `0.015389` | `0.028391` | `0.028683` |
| R (`m5`) | `0.015289` | `0.028381` | `0.028689` |
| StataNow (`mm4`) | `0.015137` | `0.028319` | `0.028628` |

For reference, `stata_mm4.scale_full` in [`benchmarks/results.json`](benchmarks/results.json) reports bootstrap standard errors of `3.338066e-04` (`mean`), `8.697980e-05` (`VaR95`), and `5.224374e-05` (`ES95`); cross-engine tail statistics lie well within sampling variation of independent 1,000-draw simulations.

### Empirical Data Provenance

Documented in full in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) and [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md):

- **FFIEC / FDIC Bank Wholesale Funding** (`bank_wholesale_funding_real.csv`, `15,000` bank-quarter rows, `4,455` banks, `2025-06-30` to `2026-03-31`, domestic `RCON` basis).
- **FDIC Quarterly Call Reports** (`fdic_call_reports_real.csv`, `20,000` bank-quarter rows, `500` banks across `48` states, `80` quarters; `212` banks / `816` bank-quarter observations overlap directly by `(idrssd, report_date)` with wholesale funding).
- **BIS Locational Banking Statistics** (`bis_lbs_real.csv`, `15,000` rows, `193` quarterly periods from `1977-Q4` through `2025-Q4`, USD millions).
- Committed benchmark slices remain compact: [`benchmarks/data/parity.csv`](benchmarks/data/parity.csv) (`7.9 KB`) and [`benchmarks/data/scale.csv`](benchmarks/data/scale.csv) (`77 KB`), both derived from real `2025-12-31` FDIC bank data.

### Running Local Verification Gates

CI is 100% local (zero `.github/workflows/` files). Run all four gates with:

```bash
bash scripts/verify.sh
```

[`scripts/verify.sh`](scripts/verify.sh) verifies: (1) zero `.github/workflows/` files, (2) `cargo fmt --all -- --check`, (3) `cargo clippy --workspace --all-targets -- -D warnings`, and (4) `cargo test --workspace --release`. To run cross-engine parity verification against Python/StataNow/R on a host with NumPy installed, run `python3 benchmarks/compare_parity.py`.

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most:** Across every measured stage on `scale.csv`, the largest speedups come from sparse/combinatorial reconstruction (`mindens`: `36.98×–116.76×`), scenario-parallel fire-sale Monte Carlo (`firesale_mc`: `54.69×–133.74×`), and iterative DebtRank (`debtrank`: `15.38×–92.14×`), while even dense linear clearing (`clearing`: `1.30×–12.07×`) and RAS (`9.59×–27.57×`) outperform the reference implementations on the same host.
- **Single-core vs. multi-core scaling:** Only `firesale_mc` (and `reconstruct_min_density_ensemble` / `compute_individual_debtrank_profile` when invoked) uses `std::thread::scope` parallelism; single-shot `ras`, `mindens`, `debtrank`, `clearing`, and `firesale_glt` run on one thread. End-to-end multi-core speedups over single-thread Rust (`threads_scaling` in `benchmarks/results.json`) are `3.11×` on `ms5` (`15.83 ms` → `5.09 ms` at 18T), `2.51×` on `m4` (`20.00 ms` → `7.96 ms` at 10T), `2.17×` on `m5` (`17.85 ms` → `8.24 ms` at 10T), and `1.93×` on `mm4` (`20.97 ms` → `10.89 ms` at 10T), bounded by Amdahl's law on the sequential stages and thread-spawn overhead at sub-10 ms runtimes. Even restricted to **1 thread**, Rust beats `python_m4` by `17.08×`, `r_m5` by `32.83×`, and `stata_mm4` by `46.78×`.
- **Algorithmic note on DebtRank $\rho(\Lambda)$:** Rust computes only the dominant Perron–Frobenius eigenvalue via Tarjan SCC decomposition plus shifted power iteration ($O(K N^2)$), whereas Python, R, and Stata call full dense $O(N^3)$ eigensolvers.
- **Workload asymmetry in `firesale_mc`:** Rust performs more work per benchmark call than the reference scripts—4 separate 200-resample bootstraps (`AV`, total equity loss fraction, default count, amplification ratio) plus per-bank loss/default tracking and skewness/kurtosis—while Python, R, and Stata bootstrap `AV` only.
- **Dense memory & boundary edge cases:** Full dense RAS stores $O(N^2)$ `f64` matrices ($\approx 8\text{ MB}$ at $N = 1{,}000$, $\approx 800\text{ MB}$ at $N = 10{,}000$). Star-boundary marginals ($a_k + l_k = Z$) are resolved analytically, and closed strongly connected cycles at $\beta = 1$ fall back from LU to monotone Tarski fixed-point iteration.
- **Missing slots in `benchmarks/results.json`:** `rust_b3` and `rust_parity` are `null` in the current snapshot of [`benchmarks/results.json`](benchmarks/results.json) and are reported explicitly rather than imputed. (Note also that [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) records the pre-optimization Stage 7 timings prior to the `2026-12-29T17:34:15Z` benchmark run in `benchmarks/results.json`.)

---

## Repository Layout

```text
banknet-rs/
├── Cargo.toml                  # Workspace manifest (opt-level=3, fat LTO, codegen-units=1)
├── crates/
│   ├── banknet-core/           # Zero-dependency library crate (linalg, rng, io, network, 4 pillars)
│   └── banknet-cli/            # Zero-external-dep `banknet` binary (depends only on banknet-core)
├── benchmarks/
│   ├── data/                   # Real FDIC 2025-12-31 parity.csv (7.9 KB) and scale.csv (77 KB)
│   ├── generate_data.py        # Slice builder from $REAL_DATA_DIR
│   ├── bench_python.py         # Python/NumPy/SciPy reference oracle
│   ├── bench_r.R               # R 4.6.2 reference oracle
│   ├── bench_stata.do          # StataNow 19.5 SE reference oracle
│   ├── compare_parity.py       # Cross-engine parity & speedup verifier
│   └── results.json            # Live fleet benchmark output consumed in this README
├── docs/
│   ├── MATH_SPEC.md            # Complete mathematical derivations, theorems & stability proofs
│   ├── AUDIT_REPORT.md         # Stage 7 adversarial numerical, econometric & fairness audit
│   ├── DATA_PROVENANCE.md      # Agency sources, schemas, row counts & overlap stats
│   ├── EMPIRICAL_RESULTS.md    # Live pure-Rust replication across FDIC Call Reports & BIS LBS
│   └── PHD_GUIDE.md            # PhD econometrics replication guide & LaTeX table workflow
├── examples/
│   ├── phd_replication.rs      # Self-contained MC power & FDIC replication study (`cargo run --example`)
│   └── real_data_analysis.py   # Regenerates docs/EMPIRICAL_RESULTS.md from $REAL_DATA_DIR
├── wrappers/
│   ├── python/banknet_py.py    # Zero-extra-crate Python + NumPy wrapper with runnable doctests
│   ├── r/banknet.R             # R wrapper (`data.table::fwrite`, tidy list/data.frame output)
│   └── stata/banknet.ado       # Stata `.ado` wrapper (`shell` + Mata CSV/JSON -> `e()`/`r()`)
└── scripts/
    └── verify.sh               # Local 4-gate CI script (no .github/workflows)
```

---

## Academic References

1. **Acerbi, C., & Tasche, D. (2002).** On the coherence of expected shortfall. *Journal of Banking & Finance*, 26(7), 1487–1503.
2. **Anand, K., Craig, B., & von Peter, G. (2015).** Filling in the blanks: Network structure and interbank clearing. *Journal of Banking & Finance*, 51, 49–60.
3. **Bacharach, M. (1965).** Estimating nonnegative matrices from marginal data. *International Economic Review*, 6(3), 294–310.
4. **Bardoscia, M., Battiston, S., Caccioli, F., & Caldarelli, G. (2015).** DebtRank: A microscopic foundation for shock propagation. *PLoS ONE*, 10(6), e0130406.
5. **Bardoscia, M., Caccioli, F., Perotti, J. I., Vivaldo, G., & Caldarelli, G. (2016).** Distress propagation in complex networks: The case of non-linear DebtRank. *PLoS ONE*, 11(10), e0163825.
6. **Battiston, S., Puliga, M., Kaushik, R., Tasca, P., & Caldarelli, G. (2012).** DebtRank: Too central to fail? Financial networks, the FED and systemic risk. *Scientific Reports*, 2, 541.
7. **Duarte, F., & Eisenbach, T. M. (2021).** Fire-sale spillovers and systemic risk. *Journal of Finance*, 76(3), 1251–1294.
8. **Eisenberg, L., & Noe, T. H. (2001).** Systemic risk in financial systems. *Management Science*, 47(2), 236–249.
9. **Greenwood, R., Landier, A., & Thesmar, D. (2015).** Vulnerable banks. *Journal of Financial Economics*, 115(3), 471–485.
10. **Hyndman, R. J., & Fan, Y. (1996).** Sample quantiles in statistical packages. *The American Statistician*, 50(4), 361–365.
11. **Rogers, L. C. G., & Veraart, L. A. M. (2013).** Failure and rescue in an interbank network. *Management Science*, 59(4), 882–898.
12. **Sinkhorn, R. (1967).** Diagonal equivalence to matrices with prescribed row and column sums. *The American Mathematical Monthly*, 74(4), 402–405.
13. **Upper, C., & Worms, A. (2004).** Estimating bilateral exposures in the German interbank market: Is there a danger of contagion? *European Economic Review*, 48(4), 827–849.

## License

MIT — see [`LICENSE`](LICENSE).
