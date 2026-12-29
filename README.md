# banknet-rs

**Interbank Systemic Contagion in Pure Base Rust:** Maximum-Entropy RAS & Minimum-Density Network Reconstruction, Linear/Nonlinear DebtRank, Rogers–Veraart Clearing with Bankruptcy Default Costs, and Greenwood–Landier–Thesmar Fire-Sale Cascades.

`banknet-rs` implements the four canonical pillars of empirical systemic banking risk analysis in strict IEEE-754 `f64` precision with **zero external runtime or build dependencies**. `crates/banknet-core/Cargo.toml` carries an empty `[dependencies]` table; `crates/banknet-cli/Cargo.toml` depends solely on `banknet-core` (no `clap`, `serde`, `rand`, `nalgebra`, or `rayon`).

---

## Why Pure Base Rust Matters

Empirical banking research combines regulatory balance-sheet data (FDIC Call Reports, FFIEC wholesale funding schedules, BIS Locational Banking Statistics) that report only bank-level aggregate interbank assets $a_i$ and liabilities $l_i$, leaving the bilateral $N \times N$ exposure matrix $X_{ij}$ unobserved. Quantifying systemic risk therefore requires solving a coupled pipeline:

1. Reconstruct plausible bilateral matrices $X \in \mathcal{T}_0(a, l)$ from marginals spanning $> 10^6\times$ in bank size.
2. Propagate equity shocks through cyclic and nonlinear balance-sheet contagion operators.
3. Solve discontinuous fixed-point clearing systems with bankruptcy deadweight costs $(\alpha, \beta)$.
4. Run $S \ge 1{,}000$ correlated heavy-tailed fire-sale deleveraging cascades with nonparametric bootstrap tail inference.

In interpreted environments, sparse greedy link allocation, cyclic iterative updates, and thousands of dynamic balance-sheet cascades are dominated by interpreter loop overhead, while BLAS/OpenMP thread pools introduce nondeterministic floating-point ordering and heavy binary footprints. `banknet-rs` eliminates both problems:

- **Zero supply-chain or FFI dependencies:** Compiles directly with `rustc` and `std` (`std::thread::scope` for multi-core parallelism) in offline and air-gapped central-bank or university environments.
- **Memory & error discipline:** `#![forbid(unsafe_code)]` across both crates, `#![deny(missing_docs)]` on `banknet-core`, and zero `.unwrap()` or `.expect()` calls in library or CLI source (all fallible paths return typed `Result<T, BanknetError>`).
- **Numerical stability & determinism:** Kahan–Babuška–Neumaier compensated summation, log-domain `log_sum_exp` Sinkhorn–Knopp scaling, row-equilibrated scaled partial-pivoted LU factorization, and stream-indexed `SplitMix64` + `Xoshiro256PlusPlus` PRNG streams yielding bit-identical output across machines and thread counts.

---

## Live Measured Benchmarks

All timings and numerical comparisons below come exclusively from [`benchmarks/results.json`](benchmarks/results.json) (recorded `2026-12-29T05:11:25Z`, primary host `b3`). No numbers are extrapolated or synthesized.

**Workload specification:**
- **`scale.csv`:** $N = 500$ real FDIC wholesale banks on `2025-12-31`, $K = 3$ illiquid asset classes, $S = 1{,}000$ covariance-matched Student-$t_5$ scenarios, $200$ bootstrap resamples, $(\alpha, \beta) = (0.85, 0.85)$, seed `42`, `3` warm timed runs after `1` cold run.
- **`parity.csv`:** $N = 50$ real overlapping FDIC banks on `2025-12-31`, same model parameters and scenario counts.
- **Completeness note:** In `benchmarks/results.json`, `rust_b3` and `rust_parity` are `null`; `rust_ms5`, `rust_m5`, `rust_m4`, `rust_mm4`, `python_m4`, `python_b3`, `r_m5`, and `stata_mm4` are all populated with `rc = 0`. Separate direct Rust-vs-Python and Rust-vs-StataNow validation runs are documented in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).

### End-to-End Runtime on `scale.csv` ($N = 500$ Banks, $1{,}000$ MC Scenarios)

| Engine | Host | Threads | Cold (ms) | Warm Median (ms) | Min–Max (ms) | Load (ms) | Same-Host vs Rust | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `banknet` (Rust `0.1.0`) | `ms5` | 18 | 23.50 | **22.03** | 22.03–22.36 | 0.57 | — (fastest host) | — |
| `banknet` (Rust `0.1.0`) | `m5` | 10 | 32.45 | **30.54** | 29.87–33.86 | 1.04 | 1.00× | — |
| `banknet` (Rust `0.1.0`) | `m4` | 10 | 30.88 | **30.80** | 30.19–31.09 | 0.65 | 1.00× | — |
| `banknet` (Rust `0.1.0`) | `mm4` | 10 | 37.89 | **34.10** | 33.54–38.12 | 0.74 | 1.00× | — |
| Python `3.12.13` / NumPy `2.6.0` | `m4` | 1 (BLAS) | 357.33 | 340.06 | 338.77–341.36 | 0.87 | 11.04× slower | 301.28 |
| R `4.6.2` (`2026-10-29`) | `m5` | — | 856.00 | 713.00 | 713.00–737.00 | — | 23.34× slower | — |
| Python `3.12.3` / NumPy `2.6.0` | `b3` | 1 (BLAS) | 890.37 | 805.72 | 796.40–840.97 | 1.76 | `rust_b3` is `null` | 241.46 |
| StataNow `19.5 SE` | `mm4` | 1 (SE) | 986.00 | 1047.00 | 988.00–1075.00 | 28.00 | 30.70× slower | — |

Cross-host reference ratios versus the fastest measured Rust host (`rust_ms5`, `22.03 ms`, 18 threads): `python_b3` is `36.57×` slower (`805.72 / 22.03`), `r_m5` is `32.36×` slower (`713.00 / 22.03`), and `stata_mm4` is `47.52×` slower (`1047.00 / 22.03`).

### Stage-by-Stage Warm Median Timings on `scale.csv` ($N = 500$, ms)

| Stage | `rust_ms5` (18T) | `rust_m5` (10T) | `rust_m4` (10T) | `rust_mm4` (10T) | `python_m4` (1T) | `r_m5` | `python_b3` (1T) | `stata_mm4` (SE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ras` | 1.02 | 1.12 | 1.22 | 1.13 | 5.53 | 6.00 | 14.70 | 10.00 |
| `mindens` | 2.20 | 2.63 | 2.60 | 2.46 | 94.27 | 47.00 | 153.41 | 124.00 |
| `debtrank` | 8.67 | 9.38 | 9.51 | 8.89 | 27.99 | 162.00 | 56.91 | 184.00 |
| `clearing` | 1.99 | 2.14 | 2.34 | 2.17 | 0.71 | 2.00 | 1.53 | 6.00 |
| `firesale_glt` | 0.14 | 0.16 | 0.17 | 0.16 | 1.46 | 1.00 | 2.36 | 2.00 |
| `firesale_mc` | 7.62 | 14.66 | 14.79 | 18.89 | 210.39 | 497.00 | 575.31 | 722.00 |

Same-host stage speedups computed directly from unrounded `benchmarks/results.json` values:

| Stage | `m4`: `python_m4 / rust_m4` | `m5`: `r_m5 / rust_m5` | `mm4`: `stata_mm4 / rust_mm4` |
|---|---:|---:|---:|
| `ras` | 4.54× | 5.35× | 8.81× |
| `mindens` | 36.32× | 17.86× | 50.40× |
| `debtrank` | 2.94× | 17.27× | 20.69× |
| `clearing` | **0.30×** (Python LAPACK faster) | **0.93×** (R LAPACK faster) | 2.76× |
| `firesale_glt` | 8.59× | 6.42× | 12.17× |
| `firesale_mc` | 14.22× | 33.91× | 38.23× |

### Reference Timings on `parity.csv` ($N = 50$ Banks, $1{,}000$ MC Scenarios)

| Engine | Host | Cold (ms) | Warm Median (ms) | Min–Max (ms) | Load (ms) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|
| Python `3.12.13` / NumPy `2.6.0` | `m4` | 33.82 | 28.57 | 28.46–28.72 | 0.98 | 100.28 |
| R `4.6.2` (`2026-10-29`) | `m5` | 189.00 | 41.00 | — | — | — |
| Python `3.12.3` / NumPy `2.6.0` | `b3` | 76.43 | 69.72 | 68.20–78.35 | 2.28 | 105.50 |
| StataNow `19.5 SE` | `mm4` | 289.00 | 93.00 | 91.00–95.00 | 192.00 | — |
| `banknet` (`rust_parity`) | — | `null` | `null` | — | — | — |

`rust_parity` is `null` in `benchmarks/results.json`; see [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) for the standalone `benchmarks/compare_parity.py` validation run.

---

## Mathematical Formulation & Implemented Estimators

Every module enforces one canonical matrix orientation (see [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md) for complete derivations, proofs, and edge-case analysis):

- $X \in \mathbb{R}_{\ge 0}^{N \times N}$: bilateral **claims** matrix ($X_{ij} \ge 0$ is lender $i$'s claim on borrower $j$, $X_{ii} = 0$).
- $L = X^\top$: bilateral nominal **liabilities** matrix ($L_{ij} = X_{ji}$ owed by $i$ to $j$).
- $a = X\mathbf{1}$ (interbank assets), $l = X^\top\mathbf{1} = \bar{p}$ (interbank liabilities), total volume $Z = \sum_i a_i = \sum_j l_j$.
- Bank equity $E_i$, external assets $e_i^A$, total assets $A_i = a_i + e_i^A$, and debt-to-equity leverage $b_i = (A_i - E_i) / E_i$.

### 1. Interbank Matrix Reconstruction (`banknet_core::reconstruction`)

The zero-diagonal transportation polytope $\mathcal{T}_0(a, l) = \{X \ge 0 : X\mathbf{1} = a,\; X^\top\mathbf{1} = l,\; X_{ii} = 0\}$ is nonempty if and only if $a_i + l_i \le Z$ for every bank $i$.

- **Maximum-Entropy RAS / Sinkhorn–Knopp** (Bacharach 1965; Sinkhorn 1967; Upper & Worms 2004): minimizes the generalized KL divergence $D_{\text{KL}}(X \| P) = \sum_{(i,j)\in\mathcal{E}} [X_{ij}\ln(X_{ij}/P_{ij}) - X_{ij} + P_{ij}]$ via log-domain Sinkhorn–Knopp updates:
  $$f_i^{(k+1)} = \ln a_i - \operatorname{lse}_{j \neq i}\bigl(\pi_{ij} + g_j^{(k)}\bigr), \qquad g_j^{(k+1)} = \ln l_j - \operatorname{lse}_{i \neq j}\bigl(\pi_{ij} + f_i^{(k+1)}\bigr)$$
  with gauge centering, analytical star-boundary detection ($a_k + l_k = Z$), and Kahan–Neumaier residual checking ($\le 10^{-12}$ default).
- **Minimum-Density Reconstruction** (Anand, Craig & von Peter 2015, *JBF*): minimizes fixed link-maintenance costs plus quadratic marginal deficits:
  $$V(X) = c \sum_{i,j} \mathbb{1}(X_{ij} > 0) + \sum_{i=1}^N \Bigl[\alpha_i \bigl(AD_i(X)\bigr)^2 + \delta_i \bigl(LD_i(X)\bigr)^2\Bigr]$$
  using the dissortative propensity $Q_{ij} = \max(AD_i / LD_j,\, LD_j / AD_i)$, exact zero-diagonal augmenting 2-edge rewiring (Lemma 2.2), and optional Phase B 4-cycle simulated annealing refinement. Basic feasible solutions satisfy $\max(|\mathcal{I}_+|, |\mathcal{J}_+|) \le |E(X)| \le 2N - 1$.

### 2. Linear & Nonlinear DebtRank (`banknet_core::debtrank`)

- **Original Single-Pass DebtRank** (Battiston et al. 2012, *Sci Rep*): capped impact matrix $W_{ij} = \min(1, X_{ij}/E_i)$ with discrete state transitions $U \to D \to I$, terminating in at most $N + 1$ steps.
- **Cyclic Linear & Nonlinear DebtRank** (Bardoscia et al. 2015, 2016, *PLoS ONE*): uncapped leverage matrix $\Lambda_{ij} = X_{ij}/E_i$ iterated via the algebraically equivalent drift-free monotone fixed-point map:
  $$h_i(t+1) = \min\!\left(1,\; h_i(0) + \sum_{j=1}^N \Lambda_{ij}\, p\bigl(h_j(t)\bigr)\right), \qquad R(\psi) = \sum_{i=1}^N \bigl(h_i^* - h_i(0)\bigr)\, v_i$$
  supporting four valuation functions: Linear $p(h) = h$, Exponential $h\exp(\alpha(h-1))$, Power-law $h^\gamma$, and Threshold/Furfine $\mathbb{1}(h \ge \tau)$. Computes the Perron–Frobenius spectral radius $\rho(\Lambda)$ (stability threshold $\rho(\Lambda) < 1$), exact unsaturated Leontief inverse $(I - \Lambda_{\mathcal{U}\mathcal{U}})^{-1}$, and full $N$-bank systemic importance profiles.

### 3. Interbank Clearing with Bankruptcy Default Costs (`banknet_core::clearing`)

Given relative liabilities $\Pi_{ij} = L_{ij}/\bar{p}_i$ and bankruptcy recovery fractions $(\alpha, \beta) \in [0, 1]^2$, a Rogers & Veraart (2013, *MS*) clearing vector solves the discontinuous order-preserving fixed point $p = \Phi(p)$ (reducing to Eisenberg & Noe 2001 when $\alpha = \beta = 1$):

$$\Phi_i(p) = \begin{cases} \bar{p}_i & \text{if } e_i + \sum_j \Pi_{ji} p_j \ge \bar{p}_i, \\ \alpha\, e_i + \beta \sum_j \Pi_{ji} p_j & \text{if } e_i + \sum_j \Pi_{ji} p_j < \bar{p}_i. \end{cases}$$

By Knaster–Tarski, the equilibrium set forms a nonempty complete lattice with unique greatest ($p^+$) and least ($p^-$) equilibria. `banknet-rs` solves $p^+$ in at most $N$ waves via the Modified Fictitious Default Algorithm using exact M-matrix block solves $(I_{|\mathcal{D}|} - \beta \Pi_{\mathcal{D},\mathcal{D}}^\top) p_{\mathcal{D}} = \alpha e_{\mathcal{D}} + \beta \Pi_{\mathcal{S},\mathcal{D}}^\top \bar{p}_{\mathcal{S}}$ (with monotone Tarski fallback for singular $\beta = 1$ closed cycles), computes $p^-$ and the multiplicity gap $\|p^+ - p^-\|_1$, decomposes deadweight costs $C_{\text{ext}} = (1-\alpha)\sum_{i\in\mathcal{D}} e_i$ and $C_{\text{ib}} = (1-\beta)\sum_{i\in\mathcal{D}} (\Pi^\top p^+)_i$, and evaluates collective rescue consortium incentive compatibility $G(M) - T_{\text{req}} > 0$ (Proposition 4.1).

### 4. Leverage-Targeting Fire-Sale Cascades & Monte Carlo Stress Testing (`banknet_core::firesale`)

- **Analytical Single-Round GLT** (Greenwood, Landier & Thesmar 2015, *JFE*): for portfolio weights $M \in \mathbb{R}_{\ge 0}^{N \times K}$, leverage $B = \operatorname{diag}(b_i)$, linear price-impact matrix $L_{\text{imp}} = \operatorname{diag}(\ell_k)$, and return shock $f_1 \in \mathbb{R}^K$:
  $$\phi_1 = A B M f_1, \qquad f_2 = L_{\text{imp}} M^\top A B M f_1, \qquad \Delta E_2 = A M f_2$$
  $$AV(f_1) = -\frac{\mathbf{1}^\top \Delta E_2}{E_{\text{tot}}}, \qquad IV_i(f_1) = -\frac{\Delta E_{2,i}}{E_i}, \qquad \sum_{i=1}^N S_i(f_1) = AV(f_1)$$
  plus exact vulnerability gradient $\nabla_{f_1} AV$ and amplification spectral radius $\rho(\mathcal{G})$ where $\mathcal{G} = L_{\text{imp}} M^\top A B M$.
- **Multi-Round Dynamic Cascades** (extending GLT 2015; Duarte & Eisenbach 2021): tracks mark-to-market equity, insolvency liquidation, `Proportional` vs `LiquidityPeckingOrder` asset sales, and `Linear` vs `Exponential` price impact.
- **Parallel Monte Carlo Engine (`std::thread::scope`):** evaluates $S$ Multivariate Normal or covariance-matched Student-$t_\nu$ ($\sqrt{(\nu-2)/\nu}$ scaling) scenarios with deterministic per-scenario RNG streams, Welford DOF-corrected moments (Bessel $S-1$ std, adjusted Fisher–Pearson skewness $G_1$, unbiased excess kurtosis $G_2$), Hyndman–Fan (1996) Type 7 $\text{VaR}_\alpha$, coherent Acerbi–Tasche (2002) $\text{ES}_\alpha$, and nonparametric bootstrap SEs and 95% confidence intervals.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
# Produces target/release/banknet without fetching any external crates
```

### CLI Usage (`banknet`)

Production commands (auto-detect FDIC wholesale funding, FDIC Call Reports, BIS LBS, unified bank-marginals CSV, or dense bilateral claims matrix CSV):

```bash
# Self-contained synthetic core-periphery contagion benchmark
./target/release/banknet demo --banks 100 --scenarios 1000

# Full 4-pillar contagion pipeline on real or custom CSV data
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

Targeted single-pillar module commands are also available: `reconstruct`, `debtrank`, `clearing`, and `firesale` (run `./target/release/banknet help` for full flags).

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

Zero-extra-crate wrappers invoke the compiled `banknet` binary (`crates/banknet-cli`) via automatic temporary CSV/JSON marshaling. Build once with `cargo build --release` (or set `BANKNET_BIN=/path/to/banknet`). All three wrappers auto-discover `BANKNET_BIN`, `$CARGO_TARGET_DIR/{release,debug}/banknet`, `target/{release,debug}/banknet`, and `PATH`.

### Python (`wrappers/python/banknet_py.py`)

Requires only Python stdlib + NumPy (optional duck-typed `pandas.DataFrame` input). Returns native `np.ndarray` (`float64` / `bool_`) vectors and 2D `(N, N)` reconstructed matrices. Uses 0-based `shock_bank`.

```python
import sys, numpy as np
sys.path.insert(0, "wrappers/python")
import banknet_py as bn

# Reconstruct bilateral claims, then run DebtRank and Rogers-Veraart clearing
a = np.array([40.0, 25.0, 15.0, 20.0])
l = np.array([35.0, 30.0, 20.0, 15.0])
ras = bn.reconstruct(a, l, method="ras")                        # ras["matrix"]: (4, 4) np.ndarray
dr  = bn.debtrank(ras["matrix"], variant="linear", shock_bank=0) # dr["final_distress"]: (4,) np.ndarray
clr = bn.clearing(ras["matrix"], alpha=0.85, beta=0.85)          # clr["greatest"]["payments"], ["defaulted"]

# Full 4-pillar pipeline from CSV path, DataFrame, dict of arrays, or 2D matrix
res = bn.parity("benchmarks/data/parity.csv", scenarios=1000, seed=42)
```

Run the built-in doctests and example:

```bash
PYTHONPATH=wrappers/python python3 -m doctest -v wrappers/python/banknet_py.py
python3 wrappers/python/banknet_py.py
```

### R (`wrappers/r/banknet.R`)

Serializes `data.frame`/`data.table`/matrix inputs via `data.table::fwrite` and returns a tidy `banknet_result` list with `$summary` (`data.frame`), optional `$banks` (`data.frame` when `include_vectors = TRUE`), and native R matrices (`byrow = TRUE`). Uses `jsonlite` if installed and falls back to a built-in base-R JSON parser otherwise. Uses 1-based R indexing for `shock_bank`.

```r
source("wrappers/r/banknet.R")

df <- data.table::fread("benchmarks/data/parity.csv")
res <- banknet_estimate(df, scenarios = 1000L, bootstrap = 200L,
                        alpha = 0.85, beta = 0.85, shock_bank = 1L,
                        include_vectors = TRUE)
res$summary        # tidy data.frame (pillar, metric, value)
head(res$banks)    # bank-level DebtRank, clearing payments/defaults, GLT systemicness

# Single-pillar helpers: banknet_reconstruct(), banknet_debtrank(), banknet_clearing(), banknet_firesale()
ras <- banknet_reconstruct(c(40, 25, 15, 20), c(35, 30, 20, 15), method = "ras")
```

### Stata (`wrappers/stata/banknet.ado`)

Zero-SSC `eclass` command (Stata 16+ / StataNow 19.5) that writes the active sample to a full-precision temporary CSV in built-in Mata, calls `banknet` via `shell`, parses JSON results in Mata, and stores all scalars into both `e()` and `r()` (plus `e(summary)` matrix and optional bank-level variables via `parity generate(prefix)`). Uses 1-based Stata indexing for `shockbank()`.

```stata
adopath + "wrappers/stata"
import delimited "benchmarks/data/parity.csv", clear

banknet interbank_assets interbank_liabilities, ///
    id(bank_id) equity(equity) extassets(external_assets) ///
    totassets(total_assets) shockvar(shock) ///
    weights(w_loans w_securities w_wholesale) ///
    scenarios(1000) bootstrap(200) alpha(0.85) beta(0.85) seed(42) ///
    parity generate(bn) replace

ereturn list          // e(dr_linear), e(rv_hi_shortfall), e(glt_av), e(mc_es95_av), ...
return list           // mirrored r() scalars
matrix list e(summary)
```

---

## Numerical Parity, Data Provenance & Verification

### Cross-Engine Parity on `scale.csv` ($N = 500$, `benchmarks/results.json`)

Every deterministic estimator agrees strictly inside the `1e-10` target across Rust, Python/NumPy/SciPy, R `4.6.2`, and StataNow `19.5 SE`:

| Comparison vs `rust_m5` | Max Abs Diff | Limiting Metric | `debtrank_linear` Diff | `clearing_rv_greatest_shortfall` Diff | `glt_av` Diff | `dynamic_proportional_av` Diff |
|---|---:|---|---:|---:|---:|---:|
| `rust_m4` (10T) | `0.000e+00` | — (bit-exact) | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `rust_mm4` (10T) | `0.000e+00` | — (bit-exact) | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `rust_ms5` (18T) | `0.000e+00` | — (bit-exact) | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `python_b3` (NumPy `2.6.0`) | `5.611e-13` | `debtrank_spectral_radius` | `0.000e+00` | `1.528e-13` | `1.388e-17` | `1.041e-17` |
| `python_m4` (NumPy `2.6.0`) | `5.616e-13` | `debtrank_spectral_radius` | `0.000e+00` | `1.599e-13` | `0.000e+00` | `1.041e-17` |
| `r_m5` (R `4.6.2`) | `5.612e-13` | `debtrank_spectral_radius` | `7.772e-16` | `1.386e-13` | `3.469e-17` | `2.776e-17` |
| `stata_mm4` (StataNow `19.5 SE`) | `5.614e-13` | `debtrank_spectral_radius` | `1.388e-16` | `1.350e-13` | `3.469e-17` | `1.041e-17` |

Exact discrete and structural values match across every engine on `scale.csv`: `ras_iterations = 12`, `mindens_active_edges = 999` ($2N - 1$), `clearing_multiplicity_l1 = 0.0`, `debtrank_linear = 0.16704992652882641`, `glt_av = 0.04486598628752721`, and `dynamic_proportional_av = 0.028569831466971982`. All four Rust hosts (`ms5` at 18T; `m5`, `m4`, `mm4` at 10T) also produce bit-identical Monte Carlo outputs: `mc_mean_av = 0.014851132934744972`, `mc_var95_av = 0.028412534034348298`, and `mc_es95_av = 0.028669092263147247`.

On `parity.csv` ($N = 50$) in `benchmarks/results.json`, `python_b3`, `python_m4`, `r_m5`, and `stata_mm4` agree within `1.332e-15` across all deterministic metrics. In the standalone full-vector audit (`benchmarks/compare_parity.py`, recorded in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md)), Rust passed `51/51` checks vs Python on `parity.csv` (worst `1.94e-13`), `49/49` vs Python on `scale.csv` (worst `5.61e-13`), `35/35` vs StataNow on `parity.csv` (worst `1.93e-13`), and `35/35` vs StataNow on `scale.csv` (worst `5.61e-13`).

**Stochastic Monte Carlo agreement on `scale.csv` ($S = 1{,}000$ independent Student-$t_5$ draws per engine's native PRNG):**

| Engine | `mc_mean_av` | `mc_var95_av` | `mc_es95_av` |
|---|---:|---:|---:|
| Rust (`ms5`/`m5`/`m4`/`mm4`) | `0.014851` | `0.028413` | `0.028669` |
| Python (`b3`/`m4`) | `0.015389` | `0.028391` | `0.028683` |
| R (`m5`) | `0.015289` | `0.028381` | `0.028689` |
| StataNow (`mm4`) | `0.015137` | `0.028319` | `0.028628` |

For reference, `stata_mm4.scale_full` reports bootstrap standard errors of `3.338066e-04` (`mean`), `8.697980e-05` (`VaR95`), and `5.224374e-05` (`ES95`); cross-engine tail statistics lie within sampling variation of independent 1,000-draw simulations.

### Empirical Data Provenance

Documented in full in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md):

- **FFIEC / FDIC Bank Wholesale Funding** (`bank_wholesale_funding_real.csv`, `15,000` bank-quarter rows, `4,455` banks, `2025-06-30` to `2026-03-31`, domestic `RCON` basis).
- **FDIC Quarterly Call Reports** (`fdic_call_reports_real.csv`, `20,000` bank-quarter rows, `500` banks, `80` quarters; `212` banks / `816` bank-quarter rows overlap directly by `(idrssd, report_date)` with wholesale funding).
- **BIS Locational Banking Statistics** (`bis_lbs_real.csv`, `15,000` rows, `193` quarterly periods up through `2025-Q2`, USD millions).
- Committed benchmark slices remain lightweight: `benchmarks/data/parity.csv` (`7.9 KB`) and `benchmarks/data/scale.csv` (`77 KB`), both real `2025-12-31` FDIC bank slices.

### Running Local Verification Gates

CI is 100% local (zero `.github/workflows/` files). Run all four gates with:

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` verifies: (1) zero `.github/workflows/` files, (2) `cargo fmt --all -- --check`, (3) `cargo clippy --workspace --all-targets -- -D warnings`, and (4) `cargo test --workspace --release`. To rerun cross-engine numerical parity verification against Python/StataNow/R, run `python3 benchmarks/compare_parity.py`.

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs where LAPACK competes:** The largest speedups come from iterative, branch-heavy, and scenario-parallel stages: `mindens` (`17.86×–50.40×`), `firesale_mc` (`14.22×–38.23×`), and `debtrank` (`2.94×–20.69×`). On `scale.csv` `clearing` (`34` defaulting banks), NumPy/SciPy's LAPACK solve (`0.71 ms` on `m4`, `1.53 ms` on `b3`) and R's LAPACK (`2.00 ms` on `m5`) beat pure-`std` Rust's row-equilibrated compensated LU (`2.34 ms` on `m4`, `2.14 ms` on `m5`).
- **Single-core vs multi-core scaling:** `firesale_mc` parallelizes across scenarios via `std::thread::scope` (`7.62 ms` at 18T on `ms5` vs `14.66 ms` at 10T on `m5`, `14.79 ms` at 10T on `m4`, and `18.89 ms` at 10T on `mm4`). Single-shot RAS, MinDens, DebtRank, Clearing, and GLT run on a single thread. In the separate `b3` audit run ([`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md)), Rust achieved `161.40 ms` at 1T vs `59.01 ms` at 16T end-to-end on `scale.csv`.
- **Algorithmic note on DebtRank $\rho(\Lambda)$:** Rust computes only the dominant Perron–Frobenius eigenvalue via Tarjan SCC + shifted power iteration ($O(K N^2)$), whereas Python, R, and Stata call full dense $O(N^3)$ eigensolvers (adding $\approx 35\text{ ms}$ on $N = 500$ in Python; see [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md)).
- **Workload asymmetry in `firesale_mc`:** Rust executes more work per benchmark call than the reference scripts—4 separate 200-resample bootstraps (`AV`, total equity loss fraction, default count, amplification ratio) plus per-bank loss/default tracking and skewness/kurtosis—while Python, R, and Stata bootstrap `AV` only.
- **Dense memory & boundary edge cases:** Full dense RAS stores $O(N^2)$ `f64` matrices ($\approx 8\text{ MB}$ at $N = 1{,}000$, $\approx 800\text{ MB}$ at $N = 10{,}000$). Star-boundary marginals ($a_k + l_k = Z$) are resolved analytically, and closed strongly connected cycles at $\beta = 1$ fall back from LU to monotone Tarski fixed-point iteration.
- **Incomplete slots in `benchmarks/results.json`:** `rust_b3` and `rust_parity` are `null` in the current snapshot of `benchmarks/results.json` and are reported honestly rather than imputed.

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
│   ├── AUDIT_REPORT.md         # Adversarial numerical, econometric & fairness audit
│   └── DATA_PROVENANCE.md      # Agency sources, schemas, row counts & overlap stats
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
