//! Interbank bilateral exposure matrix reconstruction from bank asset/liability marginals:
//!
//! 1. **Maximum-Entropy RAS / Sinkhorn–Knopp** (Upper & Worms 2004; Sinkhorn 1967; Bacharach 1965)
//!    with log-domain stabilization (`log_sum_exp`) for extreme bank-size dispersion.
//! 2. **Anand, Craig & von Peter (2015, JBF) Minimum-Density (MinDens)** reconstruction
//!    combining dissortative core–periphery link propensities $Q_{ij} = \max(AD_i/LD_j, LD_j/AD_i)$,
//!    exact zero-diagonal augmenting 2-edge rewiring, and marginal-preserving 4-cycle
//!    Metropolis–Hastings / simulated annealing refinement.

use std::thread;

use crate::error::{BanknetError, Result};
use crate::linalg::{log_sum_exp, neumaier_step, validate_finite_slice, Matrix, WelfordStats};
use crate::network::NetworkMarginals;
use crate::rng::{SplitMix64, Xoshiro256PlusPlus};

/// Numerical scaling mode for Maximum-Entropy RAS / Sinkhorn–Knopp reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RasMode {
    /// Log-domain stabilized Sinkhorn–Knopp using `log_sum_exp` (default; immune to underflow/overflow).
    LogDomain,
    /// Direct multiplicative iterative proportional fitting $u_i P_{ij} v_j$.
    Multiplicative,
}

/// Configuration for Maximum-Entropy RAS / Sinkhorn–Knopp reconstruction.
#[derive(Debug, Clone, PartialEq)]
pub struct RasConfig {
    /// Numerical scaling engine (`LogDomain` recommended for empirical FDIC bank-size ranges).
    pub mode: RasMode,
    /// Absolute convergence tolerance on marginal residuals $\max(\|X\mathbf{1}-a\|_\infty, \|X^\top\mathbf{1}-l\|_\infty)$.
    pub abs_tol: f64,
    /// Relative convergence tolerance scaled by $\max(\|a\|_\infty, \|l\|_\infty)$.
    pub rel_tol: f64,
    /// Maximum Sinkhorn–Knopp iterations.
    pub max_iter: usize,
    /// Threshold below which reconstructed matrix entries are treated as zero when counting edges.
    pub edge_threshold: f64,
}

impl Default for RasConfig {
    fn default() -> Self {
        Self {
            mode: RasMode::LogDomain,
            abs_tol: 1e-12,
            rel_tol: 1e-12,
            max_iter: 10_000,
            edge_threshold: 1e-15,
        }
    }
}

impl RasConfig {
    /// Validates configuration parameters.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if any tolerance or iteration bound is invalid.
    pub fn validate(&self) -> Result<()> {
        if !self.abs_tol.is_finite() || self.abs_tol <= 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "abs_tol",
                value: self.abs_tol,
                reason: "abs_tol must be finite and strictly positive",
            });
        }
        if !self.rel_tol.is_finite() || self.rel_tol < 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "rel_tol",
                value: self.rel_tol,
                reason: "rel_tol must be finite and nonnegative",
            });
        }
        if self.max_iter == 0 {
            return Err(BanknetError::InvalidParameter {
                name: "max_iter",
                value: 0.0,
                reason: "max_iter must be >= 1",
            });
        }
        if !self.edge_threshold.is_finite() || self.edge_threshold < 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "edge_threshold",
                value: self.edge_threshold,
                reason: "edge_threshold must be finite and nonnegative",
            });
        }
        Ok(())
    }
}

/// Output of Maximum-Entropy RAS / Sinkhorn–Knopp bilateral matrix reconstruction.
#[derive(Debug, Clone, PartialEq)]
pub struct RasResult {
    /// Reconstructed zero-diagonal bilateral claims matrix $X^*$ ($N \times N$).
    pub matrix: Matrix,
    /// Converged log row potentials $f \in \mathbb{R}^N$ (`f64::NEG_INFINITY` for zero rows).
    pub log_row_potentials: Vec<f64>,
    /// Converged log column potentials $g \in \mathbb{R}^N$ (`f64::NEG_INFINITY` for zero columns).
    pub log_col_potentials: Vec<f64>,
    /// Number of Sinkhorn–Knopp iterations executed.
    pub iterations: usize,
    /// Final row marginal residual $\|X^* \mathbf{1} - a\|_\infty$.
    pub max_row_residual: f64,
    /// Final column marginal residual $\|X^{*\top} \mathbf{1} - l\|_\infty$.
    pub max_col_residual: f64,
    /// Kullback–Leibler divergence $D_{\text{KL}}(X^* \| P)$ relative to the supplied prior.
    pub kl_divergence: f64,
    /// Number of active off-diagonal links exceeding `edge_threshold`.
    pub active_edges: usize,
}

/// Link-selection policy for Anand, Craig & von Peter (2015) Minimum-Density reconstruction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MinDensSelectionMode {
    /// Deterministic greedy selection of $\arg\max_{(i,j)} Q_{ij}$ with lexicographic tie-breaking.
    DeterministicGreedy,
    /// Probabilistic Gibbs / Anand–Craig–von Peter sampling proportional to $Q_{ij}^{\gamma}$
    /// with uniform exploration probability $\epsilon_{\text{explore}} \in [0, 1)$.
    StochasticGibbs {
        /// Exponent $\gamma \ge 0$ sharpening the dissortative propensity $Q_{ij}^\gamma$ (1.0 = Anand et al. 2015 baseline).
        propensity_exponent: f64,
        /// Probability $\epsilon_{\text{explore}} \in [0, 1)$ of drawing uniformly among eligible pairs.
        explore_prob: f64,
    },
}

/// Configuration for Anand, Craig & von Peter (2015, JBF) Minimum-Density reconstruction.
#[derive(Debug, Clone, PartialEq)]
pub struct MinDensConfig {
    /// Constructive link-selection rule.
    pub selection: MinDensSelectionMode,
    /// Per-link maintenance cost $c > 0$ in the Anand–Craig–von Peter objective $V(X)$.
    pub link_cost: f64,
    /// Asset-deficit quadratic penalty weight $\alpha$ in $V(X)$.
    pub asset_deficit_weight: f64,
    /// Liability-deficit quadratic penalty weight $\delta$ in $V(X)$.
    pub liability_deficit_weight: f64,
    /// Inverse temperature $\theta > 0$ for Metropolis–Hastings / simulated annealing refinement.
    pub inverse_temperature: f64,
    /// Number of marginal-preserving 4-cycle link-reduction refinement iterations (`0` disables Phase B).
    pub refinement_steps: usize,
    /// Deterministic 64-bit RNG seed for stochastic draws and simulated annealing.
    pub seed: u64,
    /// Zero threshold for treating link weights as inactive.
    pub zero_tol: f64,
    /// Optional worker thread count for parallel ensemble reconstruction (`None` uses all available cores).
    pub num_threads: Option<usize>,
}

impl Default for MinDensConfig {
    fn default() -> Self {
        Self {
            selection: MinDensSelectionMode::DeterministicGreedy,
            link_cost: 1.0,
            asset_deficit_weight: 1.0,
            liability_deficit_weight: 1.0,
            inverse_temperature: 1.0,
            refinement_steps: 0,
            seed: 42,
            zero_tol: 1e-12,
            num_threads: None,
        }
    }
}

impl MinDensConfig {
    /// Validates Minimum-Density configuration parameters.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if any weight, cost, or probability is invalid.
    pub fn validate(&self) -> Result<()> {
        if !self.link_cost.is_finite() || self.link_cost <= 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "link_cost",
                value: self.link_cost,
                reason: "link_cost must be finite and > 0",
            });
        }
        if !self.asset_deficit_weight.is_finite() || self.asset_deficit_weight < 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "asset_deficit_weight",
                value: self.asset_deficit_weight,
                reason: "asset_deficit_weight must be finite and >= 0",
            });
        }
        if !self.liability_deficit_weight.is_finite() || self.liability_deficit_weight < 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "liability_deficit_weight",
                value: self.liability_deficit_weight,
                reason: "liability_deficit_weight must be finite and >= 0",
            });
        }
        if !self.inverse_temperature.is_finite() || self.inverse_temperature <= 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "inverse_temperature",
                value: self.inverse_temperature,
                reason: "inverse_temperature must be finite and > 0",
            });
        }
        if !self.zero_tol.is_finite() || self.zero_tol < 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "zero_tol",
                value: self.zero_tol,
                reason: "zero_tol must be finite and >= 0",
            });
        }
        if let Some(t) = self.num_threads {
            if t == 0 {
                return Err(BanknetError::InvalidParameter {
                    name: "num_threads",
                    value: 0.0,
                    reason: "num_threads must be >= 1 when specified",
                });
            }
        }
        if let MinDensSelectionMode::StochasticGibbs {
            propensity_exponent,
            explore_prob,
        } = self.selection
        {
            if !propensity_exponent.is_finite() || propensity_exponent < 0.0 {
                return Err(BanknetError::InvalidParameter {
                    name: "propensity_exponent",
                    value: propensity_exponent,
                    reason: "propensity_exponent must be finite and >= 0",
                });
            }
            if !explore_prob.is_finite() || !(0.0..1.0).contains(&explore_prob) {
                return Err(BanknetError::InvalidParameter {
                    name: "explore_prob",
                    value: explore_prob,
                    reason: "explore_prob must lie in [0, 1)",
                });
            }
        }
        Ok(())
    }
}

/// Output of a single Minimum-Density bilateral network reconstruction.
#[derive(Debug, Clone, PartialEq)]
pub struct MinDensResult {
    /// Reconstructed sparse zero-diagonal bilateral claims matrix $X^*$ ($N \times N$).
    pub matrix: Matrix,
    /// Number of strictly positive links $|E(X^*)|$.
    pub active_edges: usize,
    /// Directed edge density $|E(X^*)| / [N(N - 1)]$.
    pub density: f64,
    /// Anand–Craig–von Peter objective value $V(X^*)$.
    pub objective_value: f64,
    /// Final row marginal residual $\|X^* \mathbf{1} - a\|_\infty$.
    pub max_row_residual: f64,
    /// Final column marginal residual $\|X^{*\top} \mathbf{1} - l\|_\infty$.
    pub max_col_residual: f64,
    /// Number of zero-diagonal augmenting 2-edge rewirings required to resolve terminal self-loops.
    pub rewirings_applied: usize,
    /// Number of marginal-preserving 4-cycle swaps accepted during Phase B refinement.
    pub refinement_swaps_accepted: usize,
}

/// Ensemble summary across $M$ stochastic Minimum-Density draws.
#[derive(Debug, Clone, PartialEq)]
pub struct MinDensEnsembleResult {
    /// Number of stochastic draws $M$.
    pub num_draws: usize,
    /// Lowest-objective (sparsest) realization observed in the ensemble.
    pub best_draw: MinDensResult,
    /// Posterior mean bilateral claims matrix $\bar{X} = M^{-1} \sum_{m=1}^M X^{(m)}$.
    pub mean_matrix: Matrix,
    /// Posterior link existence probability matrix $P_{ij} = M^{-1} \sum_{m=1}^M \mathbb{1}(X_{ij}^{(m)} > 0)$.
    pub link_probability: Matrix,
    /// Mean active link count across the ensemble.
    pub mean_active_edges: f64,
    /// Sample standard deviation of active link count across draws ($M - 1$ DOF).
    pub std_active_edges: Option<f64>,
}

/// Reconstructs the unique Maximum-Entropy zero-diagonal interbank claims matrix
/// matching prescribed marginals $(a, l)$ via RAS / Sinkhorn–Knopp.
///
/// Uses the uniform off-diagonal prior $P_{ij} = \mathbb{1}_{i \neq j}$, which yields the
/// exact same optimum as the independence prior $P_{ij} = (a_i l_j / Z)\mathbb{1}_{i \neq j}$.
///
/// # Errors
/// Returns [`BanknetError`] on invalid config, infeasible marginals, or convergence failure.
pub fn reconstruct_max_entropy_ras(
    marginals: &NetworkMarginals,
    config: &RasConfig,
) -> Result<RasResult> {
    config.validate()?;
    let n = marginals.len();
    if config.mode == RasMode::LogDomain {
        return reconstruct_max_entropy_uniform_log_domain(marginals, config);
    }
    let mut prior = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if i != j {
                prior.set(i, j, 1.0)?;
            }
        }
    }
    reconstruct_max_entropy_with_prior(marginals, &prior, config)
}

/// Fast $O(N)$ per-iteration log-domain Sinkhorn–Knopp for the uniform off-diagonal prior
/// $P_{ij} = \mathbb{1}_{i \neq j}$, followed by exact $O(N^2)$ verification and optional polish.
fn reconstruct_max_entropy_uniform_log_domain(
    marginals: &NetworkMarginals,
    config: &RasConfig,
) -> Result<RasResult> {
    let n = marginals.len();
    let a = &marginals.assets;
    let l = &marginals.liabilities;
    let z = marginals.total_volume();

    if z == 0.0 {
        return Ok(RasResult {
            matrix: Matrix::zeros(n, n),
            log_row_potentials: vec![f64::NEG_INFINITY; n],
            log_col_potentials: vec![f64::NEG_INFINITY; n],
            iterations: 0,
            max_row_residual: 0.0,
            max_col_residual: 0.0,
            kl_divergence: 0.0,
            active_edges: 0,
        });
    }

    // Check exact star boundary: a_k + l_k == Z
    if let Some(star) = try_exact_star_solution(marginals, None, config)? {
        return Ok(star);
    }

    let active_rows: Vec<usize> = (0..n).filter(|&i| a[i] > 0.0).collect();
    let active_cols: Vec<usize> = (0..n).filter(|&j| l[j] > 0.0).collect();
    let mut is_active_row = vec![false; n];
    let mut is_active_col = vec![false; n];
    for &i in &active_rows {
        is_active_row[i] = true;
    }
    for &j in &active_cols {
        is_active_col[j] = true;
    }

    for &i in &active_rows {
        let has_col = active_cols.iter().any(|&j| j != i);
        if !has_col {
            return Err(BanknetError::InfeasibleMarginals {
                reason: format!("active lender bank {i} has no active counterparty borrower"),
            });
        }
    }
    for &j in &active_cols {
        let has_row = active_rows.iter().any(|&i| i != j);
        if !has_row {
            return Err(BanknetError::InfeasibleMarginals {
                reason: format!("active borrower bank {j} has no active counterparty lender"),
            });
        }
    }

    let mut f = vec![f64::NEG_INFINITY; n];
    let mut g = vec![f64::NEG_INFINITY; n];
    for &i in &active_rows {
        f[i] = 0.0;
    }
    for &j in &active_cols {
        g[j] = 0.0;
    }

    let ln_a: Vec<f64> = a
        .iter()
        .map(|&v| if v > 0.0 { v.ln() } else { f64::NEG_INFINITY })
        .collect();
    let ln_l: Vec<f64> = l
        .iter()
        .map(|&v| if v > 0.0 { v.ln() } else { f64::NEG_INFINITY })
        .collect();

    let max_marg = a.iter().chain(l.iter()).fold(0.0_f64, |acc, &v| acc.max(v));
    let tol = config.abs_tol + config.rel_tol * max_marg;
    let target_tol = (0.05 * tol).max(1e-14 * max_marg).min(tol);

    let mut exp_buf = vec![0.0_f64; n];
    let mut f_next = vec![f64::NEG_INFINITY; n];
    let mut lse_buf = Vec::with_capacity(n);
    let mut iterations = 0usize;
    let mut converged = false;

    for iter in 1..=config.max_iter {
        iterations = iter;

        // 1. Row update: f_i = ln(a_i) - log_sum_exp_{j in J+, j != i}(g_j)
        let max_g = active_cols
            .iter()
            .fold(f64::NEG_INFINITY, |acc, &j| acc.max(g[j]));
        let mut sum_exp_g = 0.0_f64;
        let mut comp_g = 0.0_f64;
        for &j in &active_cols {
            let e = (g[j] - max_g).exp();
            exp_buf[j] = e;
            neumaier_step(&mut sum_exp_g, &mut comp_g, e);
        }
        let total_exp_g = sum_exp_g + comp_g;

        let mut max_row_est = 0.0_f64;
        for &i in &active_rows {
            let excl = if is_active_col[i] { exp_buf[i] } else { 0.0 };
            let lse_row = if excl <= 0.25 * total_exp_g {
                max_g + (total_exp_g - excl).ln()
            } else {
                lse_excluding_into(&g, &active_cols, i, &mut lse_buf)?
            };
            if iter > 1 {
                let row_sum_est = (f[i] + lse_row).exp();
                let err = (row_sum_est - a[i]).abs();
                if err > max_row_est {
                    max_row_est = err;
                }
            }
            f_next[i] = ln_a[i] - lse_row;
        }

        if iter > 1 && max_row_est <= target_tol {
            // Check exact materialized residuals at (f, g) before applying f_next
            let (mat, r_row, r_col, kl, active_edges) = materialize_uniform_ras(
                n,
                &f,
                &g,
                a,
                l,
                &active_rows,
                &active_cols,
                config.edge_threshold,
            );
            if r_row <= target_tol && r_col <= target_tol {
                return Ok(RasResult {
                    matrix: mat,
                    log_row_potentials: f,
                    log_col_potentials: g,
                    iterations: iter - 1,
                    max_row_residual: r_row,
                    max_col_residual: r_col,
                    kl_divergence: kl,
                    active_edges,
                });
            }
        }
        std::mem::swap(&mut f, &mut f_next);

        // 2. Column update: g_j = ln(l_j) - log_sum_exp_{i in I+, i != j}(f_i)
        let max_f = active_rows
            .iter()
            .fold(f64::NEG_INFINITY, |acc, &i| acc.max(f[i]));
        let mut sum_exp_f = 0.0_f64;
        let mut comp_f = 0.0_f64;
        for &i in &active_rows {
            let e = (f[i] - max_f).exp();
            exp_buf[i] = e;
            neumaier_step(&mut sum_exp_f, &mut comp_f, e);
        }
        let total_exp_f = sum_exp_f + comp_f;

        for &j in &active_cols {
            let excl = if is_active_row[j] { exp_buf[j] } else { 0.0 };
            let lse_col = if excl <= 0.25 * total_exp_f {
                max_f + (total_exp_f - excl).ln()
            } else {
                lse_excluding_into(&f, &active_rows, j, &mut lse_buf)?
            };
            g[j] = ln_l[j] - lse_col;
        }

        // 3. Gauge centering: mean(g_J+) = 0 (zero-allocation inline Neumaier sum)
        let mut g_sum = 0.0_f64;
        let mut g_comp = 0.0_f64;
        for &j in &active_cols {
            neumaier_step(&mut g_sum, &mut g_comp, g[j]);
        }
        let g_mean = (g_sum + g_comp) / (active_cols.len() as f64);
        for &j in &active_cols {
            g[j] -= g_mean;
        }
        for &i in &active_rows {
            f[i] += g_mean;
        }

        if iter == 1 {
            // Fast O(N) pre-check before materializing O(N^2) matrix
            let max_g1 = active_cols
                .iter()
                .fold(f64::NEG_INFINITY, |acc, &j| acc.max(g[j]));
            let mut s1 = 0.0_f64;
            let mut c1 = 0.0_f64;
            for &j in &active_cols {
                let e = (g[j] - max_g1).exp();
                exp_buf[j] = e;
                neumaier_step(&mut s1, &mut c1, e);
            }
            let tot1 = s1 + c1;
            let mut est1 = 0.0_f64;
            for &i in &active_rows {
                let excl = if is_active_col[i] { exp_buf[i] } else { 0.0 };
                let lse_row = if excl <= 0.25 * tot1 {
                    max_g1 + (tot1 - excl).ln()
                } else {
                    lse_excluding_into(&g, &active_cols, i, &mut lse_buf)?
                };
                let err = ((f[i] + lse_row).exp() - a[i]).abs();
                if err > est1 {
                    est1 = err;
                }
            }
            if est1 <= tol {
                let (mat, r_row, r_col, kl, active_edges) = materialize_uniform_ras(
                    n,
                    &f,
                    &g,
                    a,
                    l,
                    &active_rows,
                    &active_cols,
                    config.edge_threshold,
                );
                if r_row <= tol && r_col <= tol {
                    return Ok(RasResult {
                        matrix: mat,
                        log_row_potentials: f,
                        log_col_potentials: g,
                        iterations: iter,
                        max_row_residual: r_row,
                        max_col_residual: r_col,
                        kl_divergence: kl,
                        active_edges,
                    });
                }
            }
        }
    }

    let (mat, r_row, r_col, kl, active_edges) = materialize_uniform_ras(
        n,
        &f,
        &g,
        a,
        l,
        &active_rows,
        &active_cols,
        config.edge_threshold,
    );
    if r_row <= tol && r_col <= tol {
        converged = true;
    }
    if !converged {
        return Err(BanknetError::ConvergenceFailure {
            algorithm: "reconstruct_max_entropy_ras (LogDomain)",
            iterations,
            residual: r_row.max(r_col),
            tolerance: tol,
        });
    }
    Ok(RasResult {
        matrix: mat,
        log_row_potentials: f,
        log_col_potentials: g,
        iterations,
        max_row_residual: r_row,
        max_col_residual: r_col,
        kl_divergence: kl,
        active_edges,
    })
}

fn lse_excluding_into(
    vals: &[f64],
    active: &[usize],
    exclude: usize,
    buf: &mut Vec<f64>,
) -> Result<f64> {
    buf.clear();
    for &idx in active {
        if idx != exclude {
            buf.push(vals[idx]);
        }
    }
    log_sum_exp(buf)
}

#[allow(clippy::too_many_arguments)]
fn materialize_uniform_ras(
    n: usize,
    f: &[f64],
    g: &[f64],
    a: &[f64],
    l: &[f64],
    active_rows: &[usize],
    active_cols: &[usize],
    edge_threshold: f64,
) -> (Matrix, f64, f64, f64, usize) {
    let mut min_f = f64::INFINITY;
    let mut max_f = f64::NEG_INFINITY;
    for &i in active_rows {
        let fi = f[i];
        if fi < min_f {
            min_f = fi;
        }
        if fi > max_f {
            max_f = fi;
        }
    }
    let mut min_g = f64::INFINITY;
    let mut max_g = f64::NEG_INFINITY;
    for &j in active_cols {
        let gj = g[j];
        if gj < min_g {
            min_g = gj;
        }
        if gj > max_g {
            max_g = gj;
        }
    }
    let safe_factor = min_f > -650.0
        && max_f < 650.0
        && min_g > -650.0
        && max_g < 650.0
        && (min_f + min_g) > -700.0
        && (max_f + max_g) < 700.0;

    let mut mat = Matrix::zeros(n, n);
    let data = mat.as_mut_slice();
    let mut rs = vec![0.0_f64; n];
    let mut cs = vec![0.0_f64; n];
    let mut cs_comp = vec![0.0_f64; n];
    let mut active_edges = 0usize;

    if safe_factor {
        // Precompute O(N) exponentials: 2N exp() calls instead of N*(N-1) exp() calls.
        let mut exp_f = vec![0.0_f64; n];
        let mut exp_g = vec![0.0_f64; n];
        for &i in active_rows {
            exp_f[i] = f[i].exp();
        }
        for &j in active_cols {
            exp_g[j] = g[j].exp();
        }
        let all_cols_active = active_cols.len() == n;
        for &i in active_rows {
            let efi = exp_f[i];
            let row_off = i * n;
            let row = &mut data[row_off..row_off + n];
            let mut r_sum = [0.0_f64; 4];
            let mut r_cmp = [0.0_f64; 4];

            if all_cols_active {
                let (d_chunks, d_rem) = row.as_chunks_mut::<4>();
                let (g_chunks, g_rem) = exp_g.as_chunks::<4>();
                let (cs_chunks, cs_rem) = cs.as_chunks_mut::<4>();
                let (cc_chunks, cc_rem) = cs_comp.as_chunks_mut::<4>();
                for (blk, (((dc, gc), csc), ccc)) in d_chunks
                    .iter_mut()
                    .zip(g_chunks.iter())
                    .zip(cs_chunks.iter_mut())
                    .zip(cc_chunks.iter_mut())
                    .enumerate()
                {
                    let base_j = blk * 4;
                    for lane in 0..4 {
                        let x = if base_j + lane == i {
                            0.0
                        } else {
                            efi * gc[lane]
                        };
                        dc[lane] = x;
                        if x > edge_threshold {
                            active_edges += 1;
                        }
                        let sl = r_sum[lane];
                        let t = sl + x;
                        let v = t - sl;
                        r_cmp[lane] += (sl - (t - v)) + (x - v);
                        r_sum[lane] = t;

                        let csl = csc[lane];
                        let ct = csl + x;
                        let cv = ct - csl;
                        ccc[lane] += (csl - (ct - cv)) + (x - cv);
                        csc[lane] = ct;
                    }
                }
                let rem_base = d_chunks.len() * 4;
                for (idx, ((dv, &gv), (csv, ccv))) in d_rem
                    .iter_mut()
                    .zip(g_rem.iter())
                    .zip(cs_rem.iter_mut().zip(cc_rem.iter_mut()))
                    .enumerate()
                {
                    let x = if rem_base + idx == i { 0.0 } else { efi * gv };
                    *dv = x;
                    if x > edge_threshold {
                        active_edges += 1;
                    }
                    neumaier_step(&mut r_sum[0], &mut r_cmp[0], x);
                    neumaier_step(csv, ccv, x);
                }
            } else {
                for &j in active_cols {
                    if i == j {
                        continue;
                    }
                    let x = efi * exp_g[j];
                    row[j] = x;
                    if x > edge_threshold {
                        active_edges += 1;
                    }
                    neumaier_step(&mut r_sum[0], &mut r_cmp[0], x);
                    neumaier_step(&mut cs[j], &mut cs_comp[j], x);
                }
            }
            let mut s = 0.0_f64;
            let mut c = 0.0_f64;
            neumaier_step(&mut s, &mut c, r_sum[0]);
            neumaier_step(&mut s, &mut c, r_sum[1]);
            neumaier_step(&mut s, &mut c, r_sum[2]);
            neumaier_step(&mut s, &mut c, r_sum[3]);
            rs[i] = (s + c) + ((r_cmp[0] + r_cmp[1]) + (r_cmp[2] + r_cmp[3]));
        }
    } else {
        for &i in active_rows {
            let fi = f[i];
            let row_off = i * n;
            let row = &mut data[row_off..row_off + n];
            let mut r_sum = 0.0_f64;
            let mut r_cmp = 0.0_f64;
            for &j in active_cols {
                if i == j {
                    continue;
                }
                let x = (fi + g[j]).exp();
                row[j] = x;
                if x > edge_threshold {
                    active_edges += 1;
                }
                neumaier_step(&mut r_sum, &mut r_cmp, x);
                neumaier_step(&mut cs[j], &mut cs_comp[j], x);
            }
            rs[i] = r_sum + r_cmp;
        }
    }
    for j in 0..n {
        cs[j] += cs_comp[j];
    }

    let r_row = rs
        .iter()
        .zip(a.iter())
        .fold(0.0_f64, |acc, (&x, &t)| acc.max((x - t).abs()));
    let r_col = cs
        .iter()
        .zip(l.iter())
        .fold(0.0_f64, |acc, (&x, &t)| acc.max((x - t).abs()));

    // Exact O(N) algebraic reduction of generalized KL divergence for uniform off-diagonal prior:
    // sum_{i!=j} (x_ij*(f_i + g_j) - x_ij + 1) = sum_i (f_i - 1)*r_i + sum_j g_j*c_j + n*(n-1).
    let mut kl_sum = 0.0_f64;
    let mut kl_comp = 0.0_f64;
    for &i in active_rows {
        neumaier_step(&mut kl_sum, &mut kl_comp, (f[i] - 1.0) * rs[i]);
    }
    for &j in active_cols {
        neumaier_step(&mut kl_sum, &mut kl_comp, g[j] * cs[j]);
    }
    let off_diag = (n.saturating_mul(n.saturating_sub(1))) as f64;
    neumaier_step(&mut kl_sum, &mut kl_comp, off_diag);
    let kl = (kl_sum + kl_comp).max(0.0);

    (mat, r_row, r_col, kl, active_edges)
}

/// Detects the exact star-boundary case $a_k + l_k = Z$ (Theorem 2.1), where the entire
/// zero-diagonal polytope collapses to a single star centered on bank $k$.
fn try_exact_star_solution(
    marginals: &NetworkMarginals,
    prior: Option<&Matrix>,
    config: &RasConfig,
) -> Result<Option<RasResult>> {
    let n = marginals.len();
    let a = &marginals.assets;
    let l = &marginals.liabilities;
    let z = marginals.total_volume();
    let star_tol = 1e-14 * z;

    let mut star_center = None;
    for k in 0..n {
        if (a[k] + l[k] - z).abs() <= star_tol && (a[k] > 0.0 || l[k] > 0.0) {
            star_center = Some(k);
            break;
        }
    }
    let Some(k) = star_center else {
        return Ok(None);
    };

    let mut mat = Matrix::zeros(n, n);
    for (j, &lj) in l.iter().enumerate().take(n) {
        if j != k && lj > 0.0 {
            if let Some(p) = prior {
                if p.get(k, j)? <= 0.0 {
                    return Err(BanknetError::InfeasibleMarginals {
                        reason: format!(
                            "star boundary requires positive prior at ({k}, {j}), but P[{k},{j}] = 0"
                        ),
                    });
                }
            }
            mat.set(k, j, lj)?;
        }
    }
    for (i, &ai) in a.iter().enumerate().take(n) {
        if i != k && ai > 0.0 {
            if let Some(p) = prior {
                if p.get(i, k)? <= 0.0 {
                    return Err(BanknetError::InfeasibleMarginals {
                        reason: format!(
                            "star boundary requires positive prior at ({i}, {k}), but P[{i},{k}] = 0"
                        ),
                    });
                }
            }
            mat.set(i, k, ai)?;
        }
    }

    let rs = mat.row_sums();
    let cs = mat.col_sums();
    let r_row = rs
        .iter()
        .zip(a.iter())
        .fold(0.0_f64, |acc, (&x, &t)| acc.max((x - t).abs()));
    let r_col = cs
        .iter()
        .zip(l.iter())
        .fold(0.0_f64, |acc, (&x, &t)| acc.max((x - t).abs()));

    let mut f = vec![f64::NEG_INFINITY; n];
    let mut g = vec![f64::NEG_INFINITY; n];
    if a[k] > 0.0 {
        f[k] = 0.0;
        for j in 0..n {
            if j != k && l[j] > 0.0 {
                let p_kj = match prior {
                    Some(p) => p.get(k, j)?,
                    None => 1.0,
                };
                g[j] = (l[j] / p_kj).ln();
            }
        }
    }
    if l[k] > 0.0 {
        g[k] = 0.0;
        for i in 0..n {
            if i != k && a[i] > 0.0 {
                let p_ik = match prior {
                    Some(p) => p.get(i, k)?,
                    None => 1.0,
                };
                f[i] = (a[i] / p_ik).ln();
            }
        }
    }

    let mut kl_sum = 0.0_f64;
    let mut kl_comp = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let p_ij = match prior {
                Some(p) => p.get(i, j)?,
                None => 1.0,
            };
            if p_ij <= 0.0 {
                continue;
            }
            let x_ij = mat.get(i, j)?;
            let term = if x_ij > 0.0 {
                x_ij * (x_ij / p_ij).ln() - x_ij + p_ij
            } else {
                p_ij
            };
            let t = kl_sum + term;
            if kl_sum.abs() >= term.abs() {
                kl_comp += (kl_sum - t) + term;
            } else {
                kl_comp += (term - t) + kl_sum;
            }
            kl_sum = t;
        }
    }

    let active_edges = mat.count_greater_than(config.edge_threshold);
    Ok(Some(RasResult {
        matrix: mat,
        log_row_potentials: f,
        log_col_potentials: g,
        iterations: 1,
        max_row_residual: r_row,
        max_col_residual: r_col,
        kl_divergence: (kl_sum + kl_comp).max(0.0),
        active_edges,
    }))
}

/// Reconstructs the minimum-KL-divergence zero-diagonal interbank claims matrix relative to
/// a custom nonnegative prior / structural-zero mask $P \in \mathbb{R}_{\ge 0}^{N \times N}$.
///
/// # Errors
/// Returns [`BanknetError`] on dimension mismatch, non-zero diagonal prior, infeasible support,
/// or convergence failure.
pub fn reconstruct_max_entropy_with_prior(
    marginals: &NetworkMarginals,
    prior: &Matrix,
    config: &RasConfig,
) -> Result<RasResult> {
    config.validate()?;
    let n = marginals.len();
    if prior.nrows() != n || prior.ncols() != n {
        return Err(BanknetError::DimensionMismatch {
            expected: format!("{n} x {n}"),
            actual: format!("{} x {}", prior.nrows(), prior.ncols()),
        });
    }
    validate_finite_slice(
        prior.as_slice(),
        "reconstruct_max_entropy_with_prior::prior",
    )?;

    for i in 0..n {
        let diag = prior.get(i, i)?;
        if diag.abs() > 1e-15 {
            return Err(BanknetError::ZeroDiagonalViolation {
                index: i,
                value: diag,
            });
        }
        for j in 0..n {
            let pij = prior.get(i, j)?;
            if pij < 0.0 {
                return Err(BanknetError::InvalidParameter {
                    name: "prior",
                    value: pij,
                    reason: "prior matrix entries must be nonnegative",
                });
            }
        }
    }

    let a = &marginals.assets;
    let l = &marginals.liabilities;
    let z = marginals.total_volume();
    if z == 0.0 {
        return Ok(RasResult {
            matrix: Matrix::zeros(n, n),
            log_row_potentials: vec![f64::NEG_INFINITY; n],
            log_col_potentials: vec![f64::NEG_INFINITY; n],
            iterations: 0,
            max_row_residual: 0.0,
            max_col_residual: 0.0,
            kl_divergence: 0.0,
            active_edges: 0,
        });
    }

    if let Some(star) = try_exact_star_solution(marginals, Some(prior), config)? {
        return Ok(star);
    }

    let active_rows: Vec<usize> = (0..n).filter(|&i| a[i] > 0.0).collect();
    let active_cols: Vec<usize> = (0..n).filter(|&j| l[j] > 0.0).collect();

    // Build flat CSR/CSC support buffers (zero Vec<Vec<...>> in inner loops)
    let pdata = prior.as_slice();
    let mut row_ptr = vec![0usize; n + 1];
    let mut row_col_idx = Vec::new();
    let mut row_p = Vec::new();
    let mut row_ln_p = Vec::new();
    let mut col_counts = vec![0usize; n];

    for i in 0..n {
        if a[i] > 0.0 {
            let row_off = i * n;
            let start = row_col_idx.len();
            for &j in &active_cols {
                if i == j {
                    continue;
                }
                let pij = pdata[row_off + j];
                if pij > 0.0 {
                    row_col_idx.push(j);
                    row_p.push(pij);
                    row_ln_p.push(pij.ln());
                    col_counts[j] += 1;
                }
            }
            if row_col_idx.len() == start {
                return Err(BanknetError::InfeasibleMarginals {
                    reason: format!(
                        "active lender bank {i} has zero prior support on active borrowers"
                    ),
                });
            }
        }
        row_ptr[i + 1] = row_col_idx.len();
    }

    let nnz = row_col_idx.len();
    let mut col_ptr = vec![0usize; n + 1];
    for j in 0..n {
        if l[j] > 0.0 && col_counts[j] == 0 {
            return Err(BanknetError::InfeasibleMarginals {
                reason: format!(
                    "active borrower bank {j} has zero prior support on active lenders"
                ),
            });
        }
        col_ptr[j + 1] = col_ptr[j] + col_counts[j];
    }
    let mut col_row_idx = vec![0usize; nnz];
    let mut col_p = vec![0.0_f64; nnz];
    let mut col_ln_p = vec![0.0_f64; nnz];
    let mut col_cursor = col_ptr[..n].to_vec();
    for &i in &active_rows {
        for idx in row_ptr[i]..row_ptr[i + 1] {
            let j = row_col_idx[idx];
            let pos = col_cursor[j];
            col_row_idx[pos] = i;
            col_p[pos] = row_p[idx];
            col_ln_p[pos] = row_ln_p[idx];
            col_cursor[j] += 1;
        }
    }

    let max_marg = a.iter().chain(l.iter()).fold(0.0_f64, |acc, &v| acc.max(v));
    let tol = config.abs_tol + config.rel_tol * max_marg;
    let target_tol = (0.05 * tol).max(1e-14 * max_marg).min(tol);

    match config.mode {
        RasMode::LogDomain => {
            let mut f = vec![f64::NEG_INFINITY; n];
            let mut f_next = vec![f64::NEG_INFINITY; n];
            let mut g = vec![f64::NEG_INFINITY; n];
            for &i in &active_rows {
                f[i] = 0.0;
            }
            for &j in &active_cols {
                g[j] = 0.0;
            }
            let ln_a: Vec<f64> = a
                .iter()
                .map(|&v| if v > 0.0 { v.ln() } else { f64::NEG_INFINITY })
                .collect();
            let ln_l: Vec<f64> = l
                .iter()
                .map(|&v| if v > 0.0 { v.ln() } else { f64::NEG_INFINITY })
                .collect();
            let mut lse_buf = Vec::with_capacity(n);
            let mut iterations = 0usize;

            for iter in 1..=config.max_iter {
                iterations = iter;

                let mut max_row_est = 0.0_f64;
                for &i in &active_rows {
                    lse_buf.clear();
                    for idx in row_ptr[i]..row_ptr[i + 1] {
                        lse_buf.push(row_ln_p[idx] + g[row_col_idx[idx]]);
                    }
                    let lse_row = log_sum_exp(&lse_buf)?;
                    if iter > 1 {
                        let row_sum_est = (f[i] + lse_row).exp();
                        let err = (row_sum_est - a[i]).abs();
                        if err > max_row_est {
                            max_row_est = err;
                        }
                    }
                    f_next[i] = ln_a[i] - lse_row;
                }

                if iter > 1 && max_row_est <= target_tol {
                    let (mat, r_row, r_col) = materialize_prior_ras(n, prior, &f, &g, a, l)?;
                    if r_row <= target_tol && r_col <= target_tol {
                        let kl = compute_kl_with_prior(&mat, prior, &f, &g)?;
                        let active_edges = mat.count_greater_than(config.edge_threshold);
                        return Ok(RasResult {
                            matrix: mat,
                            log_row_potentials: f,
                            log_col_potentials: g,
                            iterations: iter - 1,
                            max_row_residual: r_row,
                            max_col_residual: r_col,
                            kl_divergence: kl,
                            active_edges,
                        });
                    }
                }
                std::mem::swap(&mut f, &mut f_next);

                for &j in &active_cols {
                    lse_buf.clear();
                    for idx in col_ptr[j]..col_ptr[j + 1] {
                        lse_buf.push(col_ln_p[idx] + f[col_row_idx[idx]]);
                    }
                    let lse_col = log_sum_exp(&lse_buf)?;
                    g[j] = ln_l[j] - lse_col;
                }

                let mut g_sum = 0.0_f64;
                let mut g_comp = 0.0_f64;
                for &j in &active_cols {
                    neumaier_step(&mut g_sum, &mut g_comp, g[j]);
                }
                let g_mean = (g_sum + g_comp) / (active_cols.len() as f64);
                for &j in &active_cols {
                    g[j] -= g_mean;
                }
                for &i in &active_rows {
                    f[i] += g_mean;
                }

                if iter == 1 {
                    let (mat, r_row, r_col) = materialize_prior_ras(n, prior, &f, &g, a, l)?;
                    if r_row <= tol && r_col <= tol {
                        let kl = compute_kl_with_prior(&mat, prior, &f, &g)?;
                        let active_edges = mat.count_greater_than(config.edge_threshold);
                        return Ok(RasResult {
                            matrix: mat,
                            log_row_potentials: f,
                            log_col_potentials: g,
                            iterations: iter,
                            max_row_residual: r_row,
                            max_col_residual: r_col,
                            kl_divergence: kl,
                            active_edges,
                        });
                    }
                }
            }

            let (mat, r_row, r_col) = materialize_prior_ras(n, prior, &f, &g, a, l)?;
            if r_row <= tol && r_col <= tol {
                let kl = compute_kl_with_prior(&mat, prior, &f, &g)?;
                let active_edges = mat.count_greater_than(config.edge_threshold);
                return Ok(RasResult {
                    matrix: mat,
                    log_row_potentials: f,
                    log_col_potentials: g,
                    iterations,
                    max_row_residual: r_row,
                    max_col_residual: r_col,
                    kl_divergence: kl,
                    active_edges,
                });
            }
            Err(BanknetError::ConvergenceFailure {
                algorithm: "reconstruct_max_entropy_with_prior (LogDomain)",
                iterations,
                residual: r_row.max(r_col),
                tolerance: tol,
            })
        }
        RasMode::Multiplicative => {
            let mut u = vec![0.0_f64; n];
            let mut v = vec![0.0_f64; n];
            for &i in &active_rows {
                u[i] = 1.0;
            }
            for &j in &active_cols {
                v[j] = 1.0;
            }
            let mut iterations = 0usize;
            for iter in 1..=config.max_iter {
                iterations = iter;
                for &i in &active_rows {
                    let start = row_ptr[i];
                    let end = row_ptr[i + 1];
                    let denom =
                        sparse_dot_neumaier(&row_p[start..end], &row_col_idx[start..end], &v);
                    if !denom.is_finite() || denom <= 0.0 {
                        return Err(BanknetError::NonFiniteValue {
                            context: "reconstruct_max_entropy_with_prior (Multiplicative row)",
                            index: i,
                        });
                    }
                    u[i] = a[i] / denom;
                }

                for &j in &active_cols {
                    let start = col_ptr[j];
                    let end = col_ptr[j + 1];
                    let denom =
                        sparse_dot_neumaier(&col_p[start..end], &col_row_idx[start..end], &u);
                    if !denom.is_finite() || denom <= 0.0 {
                        return Err(BanknetError::NonFiniteValue {
                            context: "reconstruct_max_entropy_with_prior (Multiplicative col)",
                            index: j,
                        });
                    }
                    v[j] = l[j] / denom;
                }

                // Geometric-mean gauge normalization (zero allocation)
                let mut lnv_sum = 0.0_f64;
                let mut lnv_comp = 0.0_f64;
                for &j in &active_cols {
                    neumaier_step(&mut lnv_sum, &mut lnv_comp, v[j].ln());
                }
                let scale = ((lnv_sum + lnv_comp) / (active_cols.len() as f64)).exp();
                if scale.is_finite() && scale > 0.0 {
                    let inv_scale = 1.0 / scale;
                    for &j in &active_cols {
                        v[j] *= inv_scale;
                    }
                    for &i in &active_rows {
                        u[i] *= scale;
                    }
                }

                // Zero-allocation O(nnz) row residual check (columns are exact after col update)
                let mut est_row_res = 0.0_f64;
                for &i in &active_rows {
                    let start = row_ptr[i];
                    let end = row_ptr[i + 1];
                    let row_sum = u[i]
                        * sparse_dot_neumaier(&row_p[start..end], &row_col_idx[start..end], &v);
                    let err = (row_sum - a[i]).abs();
                    if err > est_row_res {
                        est_row_res = err;
                    }
                }

                if est_row_res <= target_tol {
                    let mut mat = Matrix::zeros(n, n);
                    let mdata = mat.as_mut_slice();
                    for &i in &active_rows {
                        let ui = u[i];
                        let row_off = i * n;
                        for idx in row_ptr[i]..row_ptr[i + 1] {
                            let j = row_col_idx[idx];
                            mdata[row_off + j] = ui * row_p[idx] * v[j];
                        }
                    }
                    let rs = mat.row_sums();
                    let cs = mat.col_sums();
                    let r_row = rs
                        .iter()
                        .zip(a.iter())
                        .fold(0.0_f64, |acc, (&x, &t)| acc.max((x - t).abs()));
                    let r_col = cs
                        .iter()
                        .zip(l.iter())
                        .fold(0.0_f64, |acc, (&x, &t)| acc.max((x - t).abs()));
                    if r_row <= target_tol && r_col <= target_tol {
                        let f: Vec<f64> = u
                            .iter()
                            .map(|&x| if x > 0.0 { x.ln() } else { f64::NEG_INFINITY })
                            .collect();
                        let g: Vec<f64> = v
                            .iter()
                            .map(|&x| if x > 0.0 { x.ln() } else { f64::NEG_INFINITY })
                            .collect();
                        let kl = compute_kl_with_prior(&mat, prior, &f, &g)?;
                        let active_edges = mat.count_greater_than(config.edge_threshold);
                        return Ok(RasResult {
                            matrix: mat,
                            log_row_potentials: f,
                            log_col_potentials: g,
                            iterations: iter,
                            max_row_residual: r_row,
                            max_col_residual: r_col,
                            kl_divergence: kl,
                            active_edges,
                        });
                    }
                }
            }

            let mut mat = Matrix::zeros(n, n);
            let mdata = mat.as_mut_slice();
            for &i in &active_rows {
                let ui = u[i];
                let row_off = i * n;
                for idx in row_ptr[i]..row_ptr[i + 1] {
                    let j = row_col_idx[idx];
                    mdata[row_off + j] = ui * row_p[idx] * v[j];
                }
            }
            let rs = mat.row_sums();
            let cs = mat.col_sums();
            let r_row = rs
                .iter()
                .zip(a.iter())
                .fold(0.0_f64, |acc, (&x, &t)| acc.max((x - t).abs()));
            let r_col = cs
                .iter()
                .zip(l.iter())
                .fold(0.0_f64, |acc, (&x, &t)| acc.max((x - t).abs()));
            if r_row <= tol && r_col <= tol {
                let f: Vec<f64> = u
                    .iter()
                    .map(|&x| if x > 0.0 { x.ln() } else { f64::NEG_INFINITY })
                    .collect();
                let g: Vec<f64> = v
                    .iter()
                    .map(|&x| if x > 0.0 { x.ln() } else { f64::NEG_INFINITY })
                    .collect();
                let kl = compute_kl_with_prior(&mat, prior, &f, &g)?;
                let active_edges = mat.count_greater_than(config.edge_threshold);
                return Ok(RasResult {
                    matrix: mat,
                    log_row_potentials: f,
                    log_col_potentials: g,
                    iterations,
                    max_row_residual: r_row,
                    max_col_residual: r_col,
                    kl_divergence: kl,
                    active_edges,
                });
            }
            Err(BanknetError::ConvergenceFailure {
                algorithm: "reconstruct_max_entropy_with_prior (Multiplicative)",
                iterations,
                residual: r_row.max(r_col),
                tolerance: tol,
            })
        }
    }
}

/// 4x unrolled Neumaier sparse gather dot product $\sum_k \text{vals}[k] \cdot x[\text{idx}[k]]$.
#[inline]
fn sparse_dot_neumaier(vals: &[f64], idxs: &[usize], x: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut c3 = 0.0_f64;
    let (v_chunks, v_rem) = vals.as_chunks::<4>();
    let (k_chunks, k_rem) = idxs.as_chunks::<4>();
    for (&[v0, v1, v2, v3], &[k0, k1, k2, k3]) in v_chunks.iter().zip(k_chunks.iter()) {
        neumaier_step(&mut s0, &mut c0, v0 * x[k0]);
        neumaier_step(&mut s1, &mut c1, v1 * x[k1]);
        neumaier_step(&mut s2, &mut c2, v2 * x[k2]);
        neumaier_step(&mut s3, &mut c3, v3 * x[k3]);
    }
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    neumaier_step(&mut sum, &mut comp, s0);
    neumaier_step(&mut sum, &mut comp, s1);
    neumaier_step(&mut sum, &mut comp, s2);
    neumaier_step(&mut sum, &mut comp, s3);
    for (&v, &k) in v_rem.iter().zip(k_rem.iter()) {
        neumaier_step(&mut sum, &mut comp, v * x[k]);
    }
    (sum + comp) + ((c0 + c1) + (c2 + c3))
}

fn materialize_prior_ras(
    n: usize,
    prior: &Matrix,
    f: &[f64],
    g: &[f64],
    a: &[f64],
    l: &[f64],
) -> Result<(Matrix, f64, f64)> {
    let mut mat = Matrix::zeros(n, n);
    let data = mat.as_mut_slice();
    let pdata = prior.as_slice();
    for (i, &fi) in f.iter().enumerate().take(n) {
        if fi == f64::NEG_INFINITY {
            continue;
        }
        let row_off = i * n;
        for (j, &gj) in g.iter().enumerate().take(n) {
            if i == j || gj == f64::NEG_INFINITY {
                continue;
            }
            let pij = pdata[row_off + j];
            if pij > 0.0 {
                data[row_off + j] = (pij.ln() + fi + gj).exp();
            }
        }
    }
    let rs = mat.row_sums();
    let cs = mat.col_sums();
    let r_row = rs
        .iter()
        .zip(a.iter())
        .fold(0.0_f64, |acc, (&x, &t)| acc.max((x - t).abs()));
    let r_col = cs
        .iter()
        .zip(l.iter())
        .fold(0.0_f64, |acc, (&x, &t)| acc.max((x - t).abs()));
    Ok((mat, r_row, r_col))
}

fn compute_kl_with_prior(mat: &Matrix, prior: &Matrix, f: &[f64], g: &[f64]) -> Result<f64> {
    let n = mat.nrows();
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (i, &fi) in f.iter().enumerate().take(n) {
        for (j, &gj) in g.iter().enumerate().take(n) {
            if i == j {
                continue;
            }
            let pij = prior.get(i, j)?;
            if pij <= 0.0 {
                continue;
            }
            let xij = mat.get(i, j)?;
            let term = if xij > 0.0 {
                xij * (fi + gj) - xij + pij
            } else {
                pij
            };
            let t = sum + term;
            if sum.abs() >= term.abs() {
                comp += (sum - t) + term;
            } else {
                comp += (term - t) + sum;
            }
            sum = t;
        }
    }
    Ok((sum + comp).max(0.0))
}

/// Selects the exact lexicographically first pair `(i, j)` (`i != j`) maximizing
/// $Q_{ij} = \max(AD_i / LD_j, LD_j / AD_i)$ over active indices in $O(|A| + |L|)$ time
/// with zero heap allocation.
fn select_greedy_dissortative_pair(
    active_a: &[usize],
    active_l: &[usize],
    ad: &[f64],
    ld: &[f64],
) -> Option<(usize, usize)> {
    // Collect top-2 max and bottom-2 min indices (first two occurrences on ties) on the stack.
    let (cand_a, len_a) = extreme_candidates_stack(active_a, ad);
    let (cand_l, len_l) = extreme_candidates_stack(active_l, ld);

    let mut best_pair: Option<(usize, usize)> = None;
    let mut best_q = -1.0_f64;

    for &i in &cand_a[..len_a] {
        let ai = ad[i];
        for &j in &cand_l[..len_l] {
            if i == j {
                continue;
            }
            let lj = ld[j];
            let q = (ai / lj).max(lj / ai);
            let better = match best_pair {
                None => true,
                Some((bi, bj)) => q > best_q || (q == best_q && (i, j) < (bi, bj)),
            };
            if better {
                best_q = q;
                best_pair = Some((i, j));
            }
        }
    }
    best_pair
}

/// Extracts a small ($\le 8$) deterministic candidate subset on the stack containing the
/// lexicographically smallest indices attaining the top-2 largest and bottom-2 smallest values
/// in a single scan over `active`.
fn extreme_candidates_stack(active: &[usize], vals: &[f64]) -> ([usize; 8], usize) {
    let mut cands = [0usize; 8];
    if active.is_empty() {
        return (cands, 0);
    }

    let mut max1_v = f64::NEG_INFINITY;
    let mut max1_i = [0usize; 2];
    let mut max1_n = 0usize;
    let mut max2_v = f64::NEG_INFINITY;
    let mut max2_i = [0usize; 2];
    let mut max2_n = 0usize;

    let mut min1_v = f64::INFINITY;
    let mut min1_i = [0usize; 2];
    let mut min1_n = 0usize;
    let mut min2_v = f64::INFINITY;
    let mut min2_i = [0usize; 2];
    let mut min2_n = 0usize;

    for &idx in active {
        let v = vals[idx];
        if v > max1_v {
            max2_v = max1_v;
            max2_i = max1_i;
            max2_n = max1_n;
            max1_v = v;
            max1_i[0] = idx;
            max1_n = 1;
        } else if v == max1_v {
            if max1_n < 2 {
                max1_i[max1_n] = idx;
                max1_n += 1;
            }
        } else if v > max2_v {
            max2_v = v;
            max2_i[0] = idx;
            max2_n = 1;
        } else if v == max2_v && max2_n < 2 {
            max2_i[max2_n] = idx;
            max2_n += 1;
        }

        if v < min1_v {
            min2_v = min1_v;
            min2_i = min1_i;
            min2_n = min1_n;
            min1_v = v;
            min1_i[0] = idx;
            min1_n = 1;
        } else if v == min1_v {
            if min1_n < 2 {
                min1_i[min1_n] = idx;
                min1_n += 1;
            }
        } else if v < min2_v {
            min2_v = v;
            min2_i[0] = idx;
            min2_n = 1;
        } else if v == min2_v && min2_n < 2 {
            min2_i[min2_n] = idx;
            min2_n += 1;
        }
    }

    let mut len = 0usize;
    for &(arr, cnt) in &[
        (max1_i, max1_n),
        (max2_i, max2_n),
        (min1_i, min1_n),
        (min2_i, min2_n),
    ] {
        for &idx in &arr[..cnt] {
            if !cands[..len].contains(&idx) && len < 8 {
                cands[len] = idx;
                len += 1;
            }
        }
    }
    cands[..len].sort_unstable();
    (cands, len)
}

/// Reconstructs a sparse zero-diagonal bilateral claims matrix using the
/// Anand, Craig & von Peter (2015, JBF) Minimum-Density algorithm with exact
/// zero-diagonal augmenting rewiring and optional 4-cycle refinement.
///
/// # Errors
/// Returns [`BanknetError`] on invalid configuration or infeasible marginals.
pub fn reconstruct_min_density(
    marginals: &NetworkMarginals,
    config: &MinDensConfig,
) -> Result<MinDensResult> {
    config.validate()?;
    let n = marginals.len();
    let a = &marginals.assets;
    let l = &marginals.liabilities;
    let z = marginals.total_volume();

    if z == 0.0 {
        return Ok(MinDensResult {
            matrix: Matrix::zeros(n, n),
            active_edges: 0,
            density: 0.0,
            objective_value: 0.0,
            max_row_residual: 0.0,
            max_col_residual: 0.0,
            rewirings_applied: 0,
            refinement_swaps_accepted: 0,
        });
    }

    let mut x = Matrix::zeros(n, n);
    let mut ad = a.clone();
    let mut ld = l.clone();
    let mut rng = Xoshiro256PlusPlus::from_seed(config.seed);

    let mut active_a: Vec<usize> = (0..n).filter(|&i| ad[i] > 0.0).collect();
    let mut active_l: Vec<usize> = (0..n).filter(|&j| ld[j] > 0.0).collect();
    let mut touched_edges: Vec<(usize, usize)> = Vec::with_capacity(2 * n);
    let mut pairs_buf: Vec<(usize, usize)> = Vec::new();
    let mut log_w_buf: Vec<f64> = Vec::new();

    // Phase A: Constructive dissortative allocation
    loop {
        if active_a.is_empty() || active_l.is_empty() {
            break;
        }
        if active_a.len() == 1 && active_l.len() == 1 && active_a[0] == active_l[0] {
            break;
        }

        let (i_star, j_star) = match config.selection {
            MinDensSelectionMode::DeterministicGreedy => {
                match select_greedy_dissortative_pair(&active_a, &active_l, &ad, &ld) {
                    Some(pair) => pair,
                    None => break,
                }
            }
            MinDensSelectionMode::StochasticGibbs {
                propensity_exponent,
                explore_prob,
            } => {
                pairs_buf.clear();
                for &i in &active_a {
                    for &j in &active_l {
                        if i != j {
                            pairs_buf.push((i, j));
                        }
                    }
                }
                if pairs_buf.is_empty() {
                    break;
                }
                if (explore_prob > 0.0 && rng.next_f64() < explore_prob)
                    || propensity_exponent == 0.0
                {
                    let pick = rng.next_usize_bounded(pairs_buf.len())?;
                    pairs_buf[pick]
                } else {
                    log_w_buf.clear();
                    for &(i, j) in &pairs_buf {
                        let q = (ad[i] / ld[j]).max(ld[j] / ad[i]);
                        log_w_buf.push(propensity_exponent * q.ln());
                    }
                    let pick = rng.categorical_from_log_weights(&log_w_buf)?;
                    pairs_buf[pick]
                }
            }
        };

        let cur_x = x.get(i_star, j_star)?;
        if cur_x == 0.0 {
            touched_edges.push((i_star, j_star));
        }
        if ad[i_star] <= ld[j_star] {
            let delta = ad[i_star];
            x.set(i_star, j_star, cur_x + delta)?;
            ld[j_star] -= delta;
            ad[i_star] = 0.0;
            if ld[j_star] <= 1e-15 * l[j_star] {
                ld[j_star] = 0.0;
            }
        } else {
            let delta = ld[j_star];
            x.set(i_star, j_star, cur_x + delta)?;
            ad[i_star] -= delta;
            ld[j_star] = 0.0;
            if ad[i_star] <= 1e-15 * a[i_star] {
                ad[i_star] = 0.0;
            }
        }

        if ad[i_star] == 0.0 {
            active_a.retain(|&idx| idx != i_star);
        }
        if ld[j_star] == 0.0 {
            active_l.retain(|&idx| idx != j_star);
        }
    }

    // Lemma 2.2: Exact zero-diagonal augmenting 2-edge rewiring for terminal self-loop impasse
    let mut rewirings_applied = 0usize;
    if active_a.len() == 1 && active_l.len() == 1 && active_a[0] == active_l[0] {
        let k = active_a[0];
        let mut rem = ad[k].min(ld[k]);
        let stop_eps = 1e-15 * z;

        if rem > stop_eps {
            // Collect off-k positive edges and sort descending by weight to minimize extra links.
            let mut off_edges: Vec<(usize, usize, f64)> = Vec::new();
            for u in 0..n {
                if u == k {
                    continue;
                }
                for v in 0..n {
                    if v == k || v == u {
                        continue;
                    }
                    let w = x.get(u, v)?;
                    if w > 0.0 {
                        off_edges.push((u, v, w));
                    }
                }
            }
            off_edges.sort_by(|a_e, b_e| {
                b_e.2
                    .partial_cmp(&a_e.2)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| (a_e.0, a_e.1).cmp(&(b_e.0, b_e.1)))
            });

            for (u, v, w_uv) in off_edges {
                if rem <= stop_eps {
                    break;
                }
                let delta = rem.min(w_uv);
                let new_uv = if w_uv - delta <= 1e-15 * w_uv {
                    0.0
                } else {
                    w_uv - delta
                };
                x.set(u, v, new_uv)?;
                let cur_uk = x.get(u, k)?;
                if cur_uk == 0.0 {
                    touched_edges.push((u, k));
                }
                let cur_kv = x.get(k, v)?;
                if cur_kv == 0.0 {
                    touched_edges.push((k, v));
                }
                x.set(u, k, cur_uk + delta)?;
                x.set(k, v, cur_kv + delta)?;
                ad[k] = (ad[k] - delta).max(0.0);
                ld[k] = (ld[k] - delta).max(0.0);
                rem = ad[k].min(ld[k]);
                rewirings_applied += 1;
            }
        }
    }

    // Phase B: Marginal-preserving 4-cycle link-reduction & simulated annealing refinement
    // Uses O(1) swap-remove active-edge index table (zero allocations / zero O(N^2) rescans).
    // When refinement_steps == 0, skips the 2 MB matrix clone and computes residuals in O(|E|) = O(N).
    let mut refinement_swaps_accepted = 0usize;
    let (final_x, rs, cs, active_edges) = if config.refinement_steps > 0 {
        let mut best_x = x.clone();
        let xdata_ro = x.as_slice();
        let mut cur_edges: Vec<(usize, usize)> = touched_edges
            .iter()
            .copied()
            .filter(|&(i, j)| xdata_ro[i * n + j] > config.zero_tol)
            .collect();
        let mut best_edge_count = cur_edges.len();

        if cur_edges.len() >= 2 {
            let mut edge_pos = vec![usize::MAX; n * n];
            for (pos, &(ei, ej)) in cur_edges.iter().enumerate() {
                edge_pos[ei * n + ej] = pos;
            }
            let steps_f = config.refinement_steps as f64;
            let xdata = x.as_mut_slice();
            for step in 0..config.refinement_steps {
                let m = cur_edges.len();
                if m < 2 {
                    break;
                }
                let e1_idx = rng.next_usize_bounded(m)?;
                let mut e2_idx = rng.next_usize_bounded(m - 1)?;
                if e2_idx >= e1_idx {
                    e2_idx += 1;
                }
                let (i1, j1) = cur_edges[e1_idx];
                let (i2, j2) = cur_edges[e2_idx];
                if i1 == i2 || j1 == j2 || i1 == j2 || i2 == j1 {
                    continue;
                }
                let idx11 = i1 * n + j1;
                let idx22 = i2 * n + j2;
                let w1 = xdata[idx11];
                let w2 = xdata[idx22];
                if w1 <= config.zero_tol || w2 <= config.zero_tol {
                    continue;
                }
                let delta = w1.min(w2);
                let idx12 = i1 * n + j2;
                let idx21 = i2 * n + j1;
                let w12 = xdata[idx12];
                let w21 = xdata[idx21];

                let mut delta_edges: isize = 0;
                if w1 - delta <= config.zero_tol {
                    delta_edges -= 1;
                }
                if w2 - delta <= config.zero_tol {
                    delta_edges -= 1;
                }
                if w12 <= config.zero_tol {
                    delta_edges += 1;
                }
                if w21 <= config.zero_tol {
                    delta_edges += 1;
                }

                let delta_v = config.link_cost * (delta_edges as f64);
                let theta_t = config.inverse_temperature * (1.0 + 4.0 * (step as f64) / steps_f);
                let accept = if delta_v <= 0.0 {
                    true
                } else {
                    rng.next_f64() < (-theta_t * delta_v).exp()
                };

                if accept {
                    let nw1 = if w1 - delta <= 1e-15 * w1 {
                        0.0
                    } else {
                        w1 - delta
                    };
                    let nw2 = if w2 - delta <= 1e-15 * w2 {
                        0.0
                    } else {
                        w2 - delta
                    };
                    let nw12 = w12 + delta;
                    let nw21 = w21 + delta;
                    xdata[idx11] = nw1;
                    xdata[idx22] = nw2;
                    xdata[idx12] = nw12;
                    xdata[idx21] = nw21;
                    refinement_swaps_accepted += 1;

                    sync_edge_set(
                        i1,
                        j1,
                        nw1 > config.zero_tol,
                        n,
                        &mut cur_edges,
                        &mut edge_pos,
                    );
                    sync_edge_set(
                        i2,
                        j2,
                        nw2 > config.zero_tol,
                        n,
                        &mut cur_edges,
                        &mut edge_pos,
                    );
                    sync_edge_set(
                        i1,
                        j2,
                        nw12 > config.zero_tol,
                        n,
                        &mut cur_edges,
                        &mut edge_pos,
                    );
                    sync_edge_set(
                        i2,
                        j1,
                        nw21 > config.zero_tol,
                        n,
                        &mut cur_edges,
                        &mut edge_pos,
                    );

                    if cur_edges.len() < best_edge_count {
                        best_edge_count = cur_edges.len();
                        best_x.as_mut_slice().copy_from_slice(xdata);
                    }
                }
            }
        }
        let rs = best_x.row_sums();
        let cs = best_x.col_sums();
        let active_edges = best_x.count_greater_than(config.zero_tol);
        (best_x, rs, cs, active_edges)
    } else {
        let mut rs = vec![0.0_f64; n];
        let mut rs_comp = vec![0.0_f64; n];
        let mut cs = vec![0.0_f64; n];
        let mut cs_comp = vec![0.0_f64; n];
        let mut active_edges = 0usize;
        let xdata = x.as_slice();
        for &(i, j) in &touched_edges {
            let v = xdata[i * n + j];
            if v > 0.0 {
                neumaier_step(&mut rs[i], &mut rs_comp[i], v);
                neumaier_step(&mut cs[j], &mut cs_comp[j], v);
                if v > config.zero_tol {
                    active_edges += 1;
                }
            }
        }
        for i in 0..n {
            rs[i] += rs_comp[i];
            cs[i] += cs_comp[i];
        }
        (x, rs, cs, active_edges)
    };

    let mut r_row = 0.0_f64;
    let mut r_col = 0.0_f64;
    let mut ad_sq_sum = 0.0_f64;
    let mut ld_sq_sum = 0.0_f64;
    for i in 0..n {
        let er = (a[i] - rs[i]).abs();
        let ec = (l[i] - cs[i]).abs();
        if er > r_row {
            r_row = er;
        }
        if ec > r_col {
            r_col = ec;
        }
        ad_sq_sum += er * er;
        ld_sq_sum += ec * ec;
    }

    let max_edges = n * (n - 1);
    let density = if max_edges > 0 {
        (active_edges as f64) / (max_edges as f64)
    } else {
        0.0
    };
    let objective_value = config.link_cost * (active_edges as f64)
        + config.asset_deficit_weight * ad_sq_sum
        + config.liability_deficit_weight * ld_sq_sum;

    Ok(MinDensResult {
        matrix: final_x,
        active_edges,
        density,
        objective_value,
        max_row_residual: r_row,
        max_col_residual: r_col,
        rewirings_applied,
        refinement_swaps_accepted,
    })
}

#[inline]
fn sync_edge_set(
    i: usize,
    j: usize,
    is_active: bool,
    n: usize,
    cur_edges: &mut Vec<(usize, usize)>,
    edge_pos: &mut [usize],
) {
    let flat = i * n + j;
    let pos = edge_pos[flat];
    if is_active {
        if pos == usize::MAX {
            edge_pos[flat] = cur_edges.len();
            cur_edges.push((i, j));
        }
    } else if pos != usize::MAX {
        let last_idx = cur_edges.len() - 1;
        cur_edges.swap_remove(pos);
        edge_pos[flat] = usize::MAX;
        if pos < last_idx {
            let (mi, mj) = cur_edges[pos];
            edge_pos[mi * n + mj] = pos;
        }
    }
}

/// Draws an ensemble of $M$ independent stochastic Minimum-Density realizations in parallel
/// via `std::thread::scope`, returning the sparsest matrix alongside posterior mean exposures
/// and bilateral link-existence probabilities.
///
/// # Errors
/// Returns [`BanknetError`] if `num_draws == 0` or configuration is invalid.
pub fn reconstruct_min_density_ensemble(
    marginals: &NetworkMarginals,
    config: &MinDensConfig,
    num_draws: usize,
) -> Result<MinDensEnsembleResult> {
    config.validate()?;
    if num_draws == 0 {
        return Err(BanknetError::InvalidParameter {
            name: "num_draws",
            value: 0.0,
            reason: "num_draws must be >= 1",
        });
    }

    let n = marginals.len();
    let n_threads = config
        .num_threads
        .unwrap_or_else(|| {
            thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
        })
        .min(num_draws)
        .max(1);
    let chunk_size = num_draws.div_ceil(n_threads);

    struct EnsembleChunk {
        best_draw: Option<MinDensResult>,
        mean_sum: Vec<f64>,
        prob_sum: Vec<f64>,
        edge_counts: Vec<(usize, usize)>,
    }

    let mut per_thread_results: Vec<Result<EnsembleChunk>> = Vec::new();
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let start = t * chunk_size;
            if start >= num_draws {
                break;
            }
            let end = (start + chunk_size).min(num_draws);
            handles.push(scope.spawn(move || -> Result<EnsembleChunk> {
                let mut best_draw: Option<MinDensResult> = None;
                let mut mean_sum = vec![0.0_f64; n * n];
                let mut prob_sum = vec![0.0_f64; n * n];
                let mut edge_counts = Vec::with_capacity(end - start);
                for m in start..end {
                    let mut draw_cfg = config.clone();
                    let mut mixer = SplitMix64::new(
                        config.seed ^ (m as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                    );
                    draw_cfg.seed = mixer.next_u64();
                    let res = reconstruct_min_density(marginals, &draw_cfg)?;
                    edge_counts.push((m, res.active_edges));
                    let src = res.matrix.as_slice();
                    for k in 0..(n * n) {
                        let v = src[k];
                        mean_sum[k] += v;
                        if v > config.zero_tol {
                            prob_sum[k] += 1.0;
                        }
                    }
                    let replace = match &best_draw {
                        None => true,
                        Some(cur) => {
                            res.objective_value < cur.objective_value
                                || (res.objective_value == cur.objective_value
                                    && res.active_edges < cur.active_edges)
                        }
                    };
                    if replace {
                        best_draw = Some(res);
                    }
                }
                Ok(EnsembleChunk {
                    best_draw,
                    mean_sum,
                    prob_sum,
                    edge_counts,
                })
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => per_thread_results.push(res),
                Err(_) => per_thread_results.push(Err(BanknetError::InvalidNetwork {
                    reason: "worker thread panicked during MinDens ensemble".to_string(),
                })),
            }
        }
    });

    let mut mean_data = vec![0.0_f64; n * n];
    let mut prob_data = vec![0.0_f64; n * n];
    let mut all_edge_counts: Vec<(usize, usize)> = Vec::with_capacity(num_draws);
    let mut global_best: Option<MinDensResult> = None;

    for chunk_res in per_thread_results {
        let chunk = chunk_res?;
        all_edge_counts.extend(chunk.edge_counts);
        for k in 0..(n * n) {
            mean_data[k] += chunk.mean_sum[k];
            prob_data[k] += chunk.prob_sum[k];
        }
        if let Some(cand) = chunk.best_draw {
            let replace = match &global_best {
                None => true,
                Some(cur) => {
                    cand.objective_value < cur.objective_value
                        || (cand.objective_value == cur.objective_value
                            && cand.active_edges < cur.active_edges)
                }
            };
            if replace {
                global_best = Some(cand);
            }
        }
    }

    all_edge_counts.sort_by_key(|(idx, _)| *idx);
    let mut edge_stats = WelfordStats::new();
    for (_, count) in all_edge_counts {
        edge_stats.push(count as f64)?;
    }

    let inv_m = 1.0 / (num_draws as f64);
    for k in 0..(n * n) {
        mean_data[k] *= inv_m;
        prob_data[k] *= inv_m;
    }

    let best_draw = global_best.ok_or(BanknetError::EmptyInput {
        context: "reconstruct_min_density_ensemble",
    })?;
    Ok(MinDensEnsembleResult {
        num_draws,
        best_draw,
        mean_matrix: Matrix::from_vec(n, n, mean_data)?,
        link_probability: Matrix::from_vec(n, n, prob_data)?,
        mean_active_edges: edge_stats.mean().unwrap_or(0.0),
        std_active_edges: edge_stats.sample_std(),
    })
}
