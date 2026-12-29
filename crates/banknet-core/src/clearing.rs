//! Interbank clearing payment vector with bankruptcy default costs
//! (Rogers & Veraart 2013, Management Science; Eisenberg & Noe 2001, Management Science).
//!
//! Computes exact **greatest clearing payment vectors** $p^+$ via the Modified Fictitious
//! Default Algorithm (solving exact $|\mathcal{D}| \times |\mathcal{D}|$ M-matrix linear blocks
//! with scaled partial pivoting), **least clearing payment vectors** $p^-$ via Tarski upward
//! lattice iteration (quantifying equilibrium multiplicity when $\alpha < 1$ or $\beta < 1$),
//! and **rescue consortium** collective incentive compatibility (Rogers & Veraart 2013, Prop. 4.1).

use crate::error::{BanknetError, Result};
use crate::linalg::{dot_compensated, lu_solve, neumaier_step, neumaier_sum, CsrMatrix, Matrix};
use crate::network::InterbankNetwork;

/// Which lattice extreme clearing equilibrium to compute under Rogers & Veraart (2013).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClearingEquilibrium {
    /// Greatest clearing payment vector $p^+$ (best-case equilibrium; Modified Fictitious Default Algorithm).
    Greatest,
    /// Least clearing payment vector $p^-$ (worst-case self-fulfilling run equilibrium; upward Tarski iteration).
    Least,
}

/// Configuration for Rogers & Veraart (2013) interbank clearing.
#[derive(Debug, Clone, PartialEq)]
pub struct ClearingConfig {
    /// Fraction $\alpha \in [0, 1]$ of external assets $e_i$ recovered upon default ($1 - \alpha$ is liquidation cost).
    pub alpha: f64,
    /// Fraction $\beta \in [0, 1]$ of interbank receivables $(\Pi^\top p)_i$ recovered upon default ($1 - \beta$ is bankruptcy cost).
    pub beta: f64,
    /// Lattice equilibrium selector (`Greatest` $p^+$ by default).
    pub equilibrium: ClearingEquilibrium,
    /// Fixed-point verification tolerance $\|p - \Phi(p)\|_\infty \le \text{tol}$.
    pub tol: f64,
    /// Relative solvency tie tolerance preventing spurious floating-point defaults at exact zero equity.
    pub solvency_tie_tol: f64,
    /// Maximum iterations for Tarski fallback or upward iteration.
    pub max_iter: usize,
}

impl Default for ClearingConfig {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            beta: 1.0,
            equilibrium: ClearingEquilibrium::Greatest,
            tol: 1e-12,
            solvency_tie_tol: 1e-14,
            max_iter: 10_000,
        }
    }
}

impl ClearingConfig {
    /// Convenience constructor for frictionless Eisenberg & Noe (2001) clearing ($\alpha = \beta = 1$).
    #[must_use]
    pub fn eisenberg_noe() -> Self {
        Self::default()
    }

    /// Convenience constructor for Rogers & Veraart (2013) clearing with default costs $(\alpha, \beta)$.
    #[must_use]
    pub fn rogers_veraart(alpha: f64, beta: f64) -> Self {
        Self {
            alpha,
            beta,
            ..Self::default()
        }
    }

    /// Validates clearing parameters $(\alpha, \beta) \in [0, 1]^2$ and tolerances.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if $\alpha, \beta \notin [0, 1]$ or tolerances are invalid.
    pub fn validate(&self) -> Result<()> {
        if !self.alpha.is_finite() || !(0.0..=1.0).contains(&self.alpha) {
            return Err(BanknetError::InvalidParameter {
                name: "alpha",
                value: self.alpha,
                reason: "external asset recovery fraction alpha must lie in [0, 1]",
            });
        }
        if !self.beta.is_finite() || !(0.0..=1.0).contains(&self.beta) {
            return Err(BanknetError::InvalidParameter {
                name: "beta",
                value: self.beta,
                reason: "interbank recovery fraction beta must lie in [0, 1]",
            });
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "tol",
                value: self.tol,
                reason: "tol must be finite and > 0",
            });
        }
        if !self.solvency_tie_tol.is_finite() || self.solvency_tie_tol < 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "solvency_tie_tol",
                value: self.solvency_tie_tol,
                reason: "solvency_tie_tol must be finite and >= 0",
            });
        }
        if self.max_iter == 0 {
            return Err(BanknetError::InvalidParameter {
                name: "max_iter",
                value: 0.0,
                reason: "max_iter must be >= 1",
            });
        }
        Ok(())
    }
}

/// Output of a Rogers & Veraart (2013) / Eisenberg & Noe (2001) clearing payment computation.
#[derive(Debug, Clone, PartialEq)]
pub struct ClearingResult {
    /// Equilibrium computed (`Greatest` $p^+$ or `Least` $p^-$).
    pub equilibrium: ClearingEquilibrium,
    /// Clearing payment vector $p \in [0, \bar{p}]$ (length $N$).
    pub payments: Vec<f64>,
    /// Total nominal interbank liabilities $\bar{p}_i = \sum_j L_{ij} = l_i$ (length $N$).
    pub nominal_liabilities: Vec<f64>,
    /// Per-bank payment shortfalls $\bar{p}_i - p_i \ge 0$ (length $N$).
    pub shortfalls: Vec<f64>,
    /// Post-clearing equity $E_i^{\text{post}} = \max(0, e_i + (\Pi^\top p)_i - \bar{p}_i)$ (length $N$).
    pub post_clearing_equity: Vec<f64>,
    /// Boolean default indicator per bank (length $N$).
    pub defaulted: Vec<bool>,
    /// Wave index ($1$-based) in which each defaulting bank failed (`0` if solvent).
    pub default_wave: Vec<usize>,
    /// Number of fundamental (wave-1) defaults $|\mathcal{D}^{(1)}|$.
    pub num_fundamental_defaults: usize,
    /// Number of contagious (wave $\ge 2$) defaults $|\mathcal{D}^{(K)} \setminus \mathcal{D}^{(1)}|$.
    pub num_contagious_defaults: usize,
    /// Total number of defaults $|\mathcal{D}|$.
    pub num_total_defaults: usize,
    /// Number of fictitious-default waves executed.
    pub waves: usize,
    /// Total interbank shortfall $\sum_i (\bar{p}_i - p_i)$.
    pub total_shortfall: f64,
    /// Deadweight liquidation cost incurred on external assets $(1 - \alpha)\sum_{i \in \mathcal{D}} e_i$.
    pub external_default_cost: f64,
    /// Deadweight bankruptcy cost incurred on interbank receivables $(1 - \beta)\sum_{i \in \mathcal{D}} (\Pi^\top p)_i$.
    pub interbank_default_cost: f64,
    /// Verified fixed-point residual $\|p - \Phi(p)\|_\infty$.
    pub fixed_point_residual: f64,
}

/// Both lattice extremes $(p^+, p^-)$ and the equilibrium multiplicity gap under Rogers & Veraart (2013).
#[derive(Debug, Clone, PartialEq)]
pub struct ClearingBoundsResult {
    /// Greatest clearing payment equilibrium $p^+$.
    pub greatest: ClearingResult,
    /// Least clearing payment equilibrium $p^-$.
    pub least: ClearingResult,
    /// $L_1$ multiplicity gap $\|p^+ - p^-\|_1$ (zero when the clearing vector is unique).
    pub multiplicity_gap_l1: f64,
    /// $L_\infty$ multiplicity gap $\|p^+ - p^-\|_\infty$.
    pub multiplicity_gap_linf: f64,
    /// Additional defaults in the worst-case equilibrium $|\mathcal{D}(p^-)| - |\mathcal{D}(p^+)|$.
    pub excess_defaults: usize,
}

/// Evaluation of Rogers & Veraart (2013, Proposition 4.1) collective rescue consortium feasibility.
#[derive(Debug, Clone, PartialEq)]
pub struct RescueEvaluation {
    /// Indices of banks forming the rescue consortium $M \subseteq \mathcal{S}(p^+)$.
    pub consortium_indices: Vec<usize>,
    /// Total capital injection required to restore full payments $\bar{p}$ across all defaulting banks.
    pub required_injection: f64,
    /// Gross interbank payment gain realized by consortium members from avoiding counterparty defaults.
    pub consortium_gross_benefit: f64,
    /// Net surplus $G(M) - T_{\text{req}}$ (strictly positive iff collectively incentive-compatible).
    pub net_surplus: f64,
    /// `true` iff `net_surplus > 0.0`.
    pub is_incentive_compatible: bool,
}

/// Builds the transposed relative liabilities matrix $\Pi^\top$ where
/// $(\Pi^\top)_{ij} = \Pi_{ji} = L_{ji} / \bar{p}_j = X_{ij} / l_j$ (for $l_j > 0$),
/// so interbank inflows to bank $i$ are directly $(\Pi^\top p)_i$.
fn build_pi_transpose(network: &InterbankNetwork, p_bar: &[f64]) -> Matrix {
    let n = network.num_banks();
    let mut pi_t = Matrix::zeros(n, n);
    let claims_data = network.claims.as_slice();
    let pi_data = pi_t.as_mut_slice();
    let inv_p_bar: Vec<f64> = p_bar
        .iter()
        .map(|&pj| if pj > 0.0 { 1.0 / pj } else { 0.0 })
        .collect();
    for i in 0..n {
        let row_off = i * n;
        for j in 0..n {
            if i == j || inv_p_bar[j] == 0.0 {
                continue;
            }
            let xij = claims_data[row_off + j];
            if xij > 0.0 {
                pi_data[row_off + j] = xij * inv_p_bar[j];
            }
        }
    }
    pi_t
}

enum PiTransposeOp<'a> {
    Dense(&'a Matrix),
    Sparse(CsrMatrix),
}

impl<'a> PiTransposeOp<'a> {
    fn from_dense(pi_t: &'a Matrix) -> Self {
        let n = pi_t.nrows();
        let nnz = pi_t.count_greater_than(0.0);
        if n >= 16 && nnz.saturating_mul(4) < n.saturating_mul(n) {
            Self::Sparse(CsrMatrix::from_dense(pi_t, 0.0))
        } else {
            Self::Dense(pi_t)
        }
    }

    #[inline]
    fn matvec_into(&self, p: &[f64], out: &mut [f64]) -> Result<()> {
        match self {
            Self::Dense(m) => m.matvec_into(p, out),
            Self::Sparse(csr) => csr.matvec_into(p, out),
        }
    }
}

/// Evaluates the Rogers–Veraart clearing operator $\Phi(p)$ and interbank inflows $\Pi^\top p$.
fn eval_clearing_operator(
    pi_op: &PiTransposeOp<'_>,
    p_bar: &[f64],
    ext_assets: &[f64],
    p: &[f64],
    alpha: f64,
    beta: f64,
    tie_tol: f64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<bool>)> {
    let n = p_bar.len();
    let mut inflows = vec![0.0_f64; n];
    pi_op.matvec_into(p, &mut inflows)?;
    let mut phi = vec![0.0_f64; n];
    let mut is_def = vec![false; n];
    for i in 0..n {
        if p_bar[i] <= 0.0 {
            phi[i] = 0.0;
            is_def[i] = false;
            continue;
        }
        let avail = ext_assets[i] + inflows[i];
        let margin = tie_tol * p_bar[i];
        if avail + margin >= p_bar[i] {
            phi[i] = p_bar[i];
            is_def[i] = false;
        } else {
            phi[i] = (alpha * ext_assets[i] + beta * inflows[i]).clamp(0.0, p_bar[i]);
            is_def[i] = true;
        }
    }
    Ok((phi, inflows, is_def))
}

/// Attempts the uncapped linear solve
/// $(I_{|\mathcal{D}|} - \beta \Pi_{\mathcal{D},\mathcal{D}}^\top) q_{\mathcal{D}} = \alpha e_{\mathcal{D}} + \beta \Pi_{\mathcal{S},\mathcal{D}}^\top \bar{p}_{\mathcal{S}}$.
/// Returns `Ok(None)` if the block matrix is singular (e.g. closed zero-leakage cycle with $\beta = 1$).
fn try_uncapped_default_block(
    pi_t: &Matrix,
    p_bar: &[f64],
    ext_assets: &[f64],
    def_indices: &[usize],
    solv_indices: &[usize],
    alpha: f64,
    beta: f64,
) -> Result<Option<Vec<f64>>> {
    let d = def_indices.len();
    if d == 0 {
        return Ok(Some(Vec::new()));
    }

    let n = pi_t.nrows();
    let pi_data = pi_t.as_slice();
    let mut m_mat = Matrix::identity(d);
    let m_data = m_mat.as_mut_slice();
    let mut rhs = vec![0.0_f64; d];
    for (r, &di) in def_indices.iter().enumerate() {
        let row = &pi_data[di * n..(di + 1) * n];
        let mut s_sum = 0.0_f64;
        let mut s_comp = 0.0_f64;
        for &sj in solv_indices {
            neumaier_step(&mut s_sum, &mut s_comp, row[sj] * p_bar[sj]);
        }
        rhs[r] = alpha * ext_assets[di] + beta * (s_sum + s_comp);

        let m_row_off = r * d;
        for (c, &dj) in def_indices.iter().enumerate() {
            let pij_t = row[dj];
            if pij_t != 0.0 {
                m_data[m_row_off + c] -= beta * pij_t;
            }
        }
    }

    match lu_solve(&m_mat, &rhs) {
        Ok(sol) => Ok(Some(sol)),
        Err(BanknetError::SingularMatrix { .. }) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Solves the exact defaulting block linear system
/// $(I_{|\mathcal{D}|} - \beta \Pi_{\mathcal{D},\mathcal{D}}^\top) p_{\mathcal{D}} = \alpha e_{\mathcal{D}} + \beta \Pi_{\mathcal{S},\mathcal{D}}^\top \bar{p}_{\mathcal{S}}$.
/// If $M$ is singular (possible only when $\beta = 1$ on a closed zero-leakage defaulting cycle),
/// falls back to monotone fixed-point iteration starting from `fallback_init`.
#[allow(clippy::too_many_arguments)]
fn solve_default_block(
    pi_t: &Matrix,
    p_bar: &[f64],
    ext_assets: &[f64],
    def_indices: &[usize],
    solv_indices: &[usize],
    alpha: f64,
    beta: f64,
    fallback_init: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>> {
    let d = def_indices.len();
    if d == 0 {
        return Ok(Vec::new());
    }

    let n = pi_t.nrows();
    let pi_data = pi_t.as_slice();
    let mut m_mat = Matrix::identity(d);
    let m_data = m_mat.as_mut_slice();
    let mut rhs = vec![0.0_f64; d];
    for (r, &di) in def_indices.iter().enumerate() {
        let row = &pi_data[di * n..(di + 1) * n];
        let mut s_sum = 0.0_f64;
        let mut s_comp = 0.0_f64;
        for &sj in solv_indices {
            neumaier_step(&mut s_sum, &mut s_comp, row[sj] * p_bar[sj]);
        }
        rhs[r] = alpha * ext_assets[di] + beta * (s_sum + s_comp);

        let m_row_off = r * d;
        for (c, &dj) in def_indices.iter().enumerate() {
            let pij_t = row[dj];
            if pij_t != 0.0 {
                m_data[m_row_off + c] -= beta * pij_t;
            }
        }
    }

    match lu_solve(&m_mat, &rhs) {
        Ok(mut sol) => {
            for (r, val) in sol.iter_mut().enumerate() {
                *val = val.clamp(0.0, p_bar[def_indices[r]]);
            }
            Ok(sol)
        }
        Err(BanknetError::SingularMatrix { .. }) => {
            // Closed defaulting cycle with beta = 1: monotone Tarski block iteration (zero alloc per iter)
            let mut p_d = fallback_init.to_vec();
            let mut next = vec![0.0_f64; d];
            let mut last_diff = 0.0_f64;
            for _iter in 0..max_iter {
                let mut max_diff = 0.0_f64;
                for (r, &di) in def_indices.iter().enumerate() {
                    let row = &pi_data[di * n..(di + 1) * n];
                    let mut sum = 0.0_f64;
                    let mut comp = 0.0_f64;
                    for (c, &dj) in def_indices.iter().enumerate() {
                        neumaier_step(&mut sum, &mut comp, row[dj] * p_d[c]);
                    }
                    let val = (rhs[r] + beta * (sum + comp)).clamp(0.0, p_bar[di]);
                    let diff = (val - p_d[r]).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    next[r] = val;
                }
                std::mem::swap(&mut p_d, &mut next);
                last_diff = max_diff;
                if max_diff <= tol {
                    return Ok(p_d);
                }
            }
            Err(BanknetError::ConvergenceFailure {
                algorithm: "solve_default_block (singular beta=1 fallback)",
                iterations: max_iter,
                residual: last_diff,
                tolerance: tol,
            })
        }
        Err(e) => Err(e),
    }
}

/// Computes the Rogers & Veraart (2013) clearing payment vector ($p^+$ or $p^-$) for `network`.
///
/// # Errors
/// Returns [`BanknetError`] if parameters are invalid or fixed-point iteration fails to converge.
pub fn compute_clearing_vector(
    network: &InterbankNetwork,
    config: &ClearingConfig,
) -> Result<ClearingResult> {
    config.validate()?;
    let p_bar = network.interbank_liabilities();
    let pi_t = build_pi_transpose(network, &p_bar);
    let pi_op = PiTransposeOp::from_dense(&pi_t);
    compute_clearing_with_precomputed(network, &p_bar, &pi_t, &pi_op, config)
}

fn compute_clearing_with_precomputed(
    network: &InterbankNetwork,
    p_bar: &[f64],
    pi_t: &Matrix,
    pi_op: &PiTransposeOp<'_>,
    config: &ClearingConfig,
) -> Result<ClearingResult> {
    let n = network.num_banks();
    let ext = &network.external_assets;
    let mut inflows_buf = vec![0.0_f64; n];
    let mut def_indices = Vec::with_capacity(n);
    let mut solv_indices = Vec::with_capacity(n);
    let mut fallback_buf = Vec::with_capacity(n);
    let mut wave_changes = Vec::with_capacity(n);

    let (p, defaulted, default_wave, waves) = match config.equilibrium {
        ClearingEquilibrium::Greatest => {
            let mut p = p_bar.to_vec();
            let mut defaulted = vec![false; n];
            let mut default_wave = vec![0usize; n];
            let mut waves = 0usize;

            for wave in 1..=n {
                pi_op.matvec_into(&p, &mut inflows_buf)?;
                wave_changes.clear();
                for i in 0..n {
                    if p_bar[i] > 0.0 && !defaulted[i] {
                        let margin = config.solvency_tie_tol * p_bar[i];
                        if ext[i] + inflows_buf[i] < p_bar[i] - margin {
                            wave_changes.push(i);
                        }
                    }
                }
                if wave_changes.is_empty() {
                    break;
                }
                waves = wave;
                for &i in &wave_changes {
                    defaulted[i] = true;
                    default_wave[i] = wave;
                }

                def_indices.clear();
                solv_indices.clear();
                fallback_buf.clear();
                for i in 0..n {
                    if defaulted[i] {
                        def_indices.push(i);
                        fallback_buf.push(p[i]);
                    } else {
                        solv_indices.push(i);
                    }
                }
                let p_d = solve_default_block(
                    pi_t,
                    p_bar,
                    ext,
                    &def_indices,
                    &solv_indices,
                    config.alpha,
                    config.beta,
                    &fallback_buf,
                    config.tol,
                    config.max_iter,
                )?;
                for (r, &di) in def_indices.iter().enumerate() {
                    p[di] = p_d[r];
                }
                for &sj in &solv_indices {
                    p[sj] = p_bar[sj];
                }
            }
            (p, defaulted, default_wave, waves)
        }
        ClearingEquilibrium::Least => {
            // Exact upward lattice solver starting from p^(0) = 0, preserving p <= p^- at every step
            // (MATH_SPEC Section 4.3). Runs cheap O(N^2) upward Tarski sweeps whenever new banks prove
            // solvent; once the solvent set S(p) stabilizes, attempts an exact M-matrix block solve
            // (accepted only when 0 <= q_lin <= p_bar_D, guaranteeing zero overshoot above p^-_D) to
            // jump the geometric beta^k tail to full machine precision.
            let mut solvent = vec![false; n];
            let mut p = vec![0.0_f64; n];
            let mut p_next = vec![0.0_f64; n];
            for i in 0..n {
                let margin = config.solvency_tie_tol * p_bar[i];
                if p_bar[i] <= 0.0 || ext[i] + margin >= p_bar[i] {
                    solvent[i] = true;
                    p[i] = p_bar[i];
                }
            }

            let mut waves = 0usize;
            let mut total_tarski_iters = 0usize;

            for wave in 1..=(n + 1) {
                // Phase 1: Cheap O(N^2) upward Tarski steps until solvent set stabilizes
                let mut tarski_converged = false;
                while total_tarski_iters < config.max_iter {
                    let any_unsolved = solvent.iter().any(|&s| !s);
                    if !any_unsolved {
                        tarski_converged = true;
                        break;
                    }
                    total_tarski_iters += 1;
                    pi_op.matvec_into(&p, &mut inflows_buf)?;
                    wave_changes.clear();
                    let mut max_diff = 0.0_f64;
                    for i in 0..n {
                        if solvent[i] {
                            p_next[i] = p_bar[i];
                            continue;
                        }
                        let margin = config.solvency_tie_tol * p_bar[i];
                        let avail = ext[i] + inflows_buf[i];
                        if avail + margin >= p_bar[i] {
                            wave_changes.push(i);
                            p_next[i] = p_bar[i];
                        } else {
                            p_next[i] = (config.alpha * ext[i] + config.beta * inflows_buf[i])
                                .clamp(0.0, p_bar[i]);
                        }
                        let diff = (p_next[i] - p[i]).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                    }
                    std::mem::swap(&mut p, &mut p_next);
                    if !wave_changes.is_empty() {
                        for &si in &wave_changes {
                            solvent[si] = true;
                            p[si] = p_bar[si];
                        }
                        continue;
                    }
                    if max_diff <= config.tol {
                        tarski_converged = true;
                    }
                    break;
                }
                if tarski_converged {
                    break;
                }

                def_indices.clear();
                solv_indices.clear();
                for (i, &is_solv) in solvent.iter().enumerate().take(n) {
                    if is_solv {
                        solv_indices.push(i);
                    } else {
                        def_indices.push(i);
                    }
                }
                if def_indices.is_empty() {
                    break;
                }
                waves = wave;

                // Phase 2: Solvent set stabilized -> try exact M-matrix linear block acceleration
                let linear_opt = try_uncapped_default_block(
                    pi_t,
                    p_bar,
                    ext,
                    &def_indices,
                    &solv_indices,
                    config.alpha,
                    config.beta,
                )?;
                let linear_safe = match &linear_opt {
                    Some(q_lin) => q_lin.iter().enumerate().all(|(r, &val)| {
                        let di = def_indices[r];
                        let slack = config.solvency_tie_tol * p_bar[di];
                        val.is_finite() && val >= -slack && val <= p_bar[di] + slack
                    }),
                    None => false,
                };

                if linear_safe {
                    if let Some(q_lin) = linear_opt {
                        for (r, &di) in def_indices.iter().enumerate() {
                            let clamped = q_lin[r].clamp(0.0, p_bar[di]);
                            if clamped > p[di] {
                                p[di] = clamped;
                            }
                        }
                        for &sj in &solv_indices {
                            p[sj] = p_bar[sj];
                        }

                        pi_op.matvec_into(&p, &mut inflows_buf)?;
                        wave_changes.clear();
                        for &di in &def_indices {
                            let margin = config.solvency_tie_tol * p_bar[di];
                            if ext[di] + inflows_buf[di] + margin >= p_bar[di] {
                                wave_changes.push(di);
                            }
                        }
                        if wave_changes.is_empty() {
                            break;
                        }
                        for &si in &wave_changes {
                            solvent[si] = true;
                            p[si] = p_bar[si];
                        }
                        continue;
                    }
                }

                // Fallback: linear solve exceeded p_bar or singular -> advance upward Tarski until
                // another bank proves solvent or ||Phi(p) - p||_inf <= tol.
                let mut expanded_solvent = false;
                let mut fallback_converged = false;
                while total_tarski_iters < config.max_iter {
                    total_tarski_iters += 1;
                    pi_op.matvec_into(&p, &mut inflows_buf)?;
                    wave_changes.clear();
                    let mut max_diff = 0.0_f64;
                    for i in 0..n {
                        if solvent[i] {
                            p_next[i] = p_bar[i];
                            continue;
                        }
                        let margin = config.solvency_tie_tol * p_bar[i];
                        let avail = ext[i] + inflows_buf[i];
                        if avail + margin >= p_bar[i] {
                            wave_changes.push(i);
                            p_next[i] = p_bar[i];
                        } else {
                            p_next[i] = (config.alpha * ext[i] + config.beta * inflows_buf[i])
                                .clamp(0.0, p_bar[i]);
                        }
                        let diff = (p_next[i] - p[i]).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                    }
                    std::mem::swap(&mut p, &mut p_next);
                    if !wave_changes.is_empty() {
                        for &si in &wave_changes {
                            solvent[si] = true;
                            p[si] = p_bar[si];
                        }
                        expanded_solvent = true;
                        break;
                    }
                    if max_diff <= config.tol {
                        fallback_converged = true;
                        break;
                    }
                }
                if fallback_converged {
                    break;
                }
                if !expanded_solvent {
                    let (phi_p, _, _) = eval_clearing_operator(
                        pi_op,
                        p_bar,
                        ext,
                        &p,
                        config.alpha,
                        config.beta,
                        config.solvency_tie_tol,
                    )?;
                    let res = p
                        .iter()
                        .zip(phi_p.iter())
                        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
                    return Err(BanknetError::ConvergenceFailure {
                        algorithm: "compute_clearing_vector (Least upward Tarski)",
                        iterations: total_tarski_iters,
                        residual: res,
                        tolerance: config.tol,
                    });
                }
            }

            // Classify fundamental (wave 1 at full payment p_bar) vs contagious defaults
            pi_op.matvec_into(p_bar, &mut inflows_buf)?;
            let mut defaulted = vec![false; n];
            let mut default_wave = vec![0usize; n];
            for i in 0..n {
                if !solvent[i] && p_bar[i] > 0.0 {
                    defaulted[i] = true;
                    let margin = config.solvency_tie_tol * p_bar[i];
                    if ext[i] + inflows_buf[i] < p_bar[i] - margin {
                        default_wave[i] = 1;
                    } else {
                        default_wave[i] = 2;
                    }
                }
            }
            (p, defaulted, default_wave, waves)
        }
    };

    let (phi_p, inflows, _) = eval_clearing_operator(
        pi_op,
        p_bar,
        ext,
        &p,
        config.alpha,
        config.beta,
        config.solvency_tie_tol,
    )?;
    let mut fixed_point_residual = 0.0_f64;
    for i in 0..n {
        let err = (p[i] - phi_p[i]).abs();
        if err > fixed_point_residual {
            fixed_point_residual = err;
        }
    }

    let mut shortfalls = Vec::with_capacity(n);
    let mut post_clearing_equity = Vec::with_capacity(n);
    let mut ext_def_sum = 0.0_f64;
    let mut ext_def_comp = 0.0_f64;
    let mut ib_def_sum = 0.0_f64;
    let mut ib_def_comp = 0.0_f64;
    let mut num_fundamental_defaults = 0usize;
    let mut num_contagious_defaults = 0usize;

    for i in 0..n {
        shortfalls.push((p_bar[i] - p[i]).max(0.0));
        post_clearing_equity.push((ext[i] + inflows[i] - p_bar[i]).max(0.0));
        if defaulted[i] {
            if default_wave[i] == 1 {
                num_fundamental_defaults += 1;
            } else {
                num_contagious_defaults += 1;
            }
            neumaier_step(&mut ext_def_sum, &mut ext_def_comp, ext[i]);
            neumaier_step(&mut ib_def_sum, &mut ib_def_comp, inflows[i]);
        }
    }

    let total_shortfall = neumaier_sum(&shortfalls);
    let external_default_cost = (1.0 - config.alpha) * (ext_def_sum + ext_def_comp);
    let interbank_default_cost = (1.0 - config.beta) * (ib_def_sum + ib_def_comp);
    let num_total_defaults = num_fundamental_defaults + num_contagious_defaults;

    Ok(ClearingResult {
        equilibrium: config.equilibrium,
        payments: p,
        nominal_liabilities: p_bar.to_vec(),
        shortfalls,
        post_clearing_equity,
        defaulted,
        default_wave,
        num_fundamental_defaults,
        num_contagious_defaults,
        num_total_defaults,
        waves,
        total_shortfall,
        external_default_cost,
        interbank_default_cost,
        fixed_point_residual,
    })
}

/// Computes both lattice extremes $(p^+, p^-)$ and reports the Rogers–Veraart equilibrium
/// multiplicity gap.
///
/// # Errors
/// Returns [`BanknetError`] if parameters are invalid or either equilibrium fails to converge.
pub fn compute_clearing_bounds(
    network: &InterbankNetwork,
    alpha: f64,
    beta: f64,
    tol: f64,
) -> Result<ClearingBoundsResult> {
    let cfg_hi = ClearingConfig {
        alpha,
        beta,
        equilibrium: ClearingEquilibrium::Greatest,
        tol,
        ..ClearingConfig::default()
    };
    cfg_hi.validate()?;
    let cfg_lo = ClearingConfig {
        equilibrium: ClearingEquilibrium::Least,
        ..cfg_hi.clone()
    };

    let p_bar = network.interbank_liabilities();
    let pi_t = build_pi_transpose(network, &p_bar);
    let pi_op = PiTransposeOp::from_dense(&pi_t);

    let greatest = compute_clearing_with_precomputed(network, &p_bar, &pi_t, &pi_op, &cfg_hi)?;
    let least = compute_clearing_with_precomputed(network, &p_bar, &pi_t, &pi_op, &cfg_lo)?;

    let mut l1_sum = 0.0_f64;
    let mut l1_comp = 0.0_f64;
    let mut multiplicity_gap_linf = 0.0_f64;
    for (&hi, &lo) in greatest.payments.iter().zip(least.payments.iter()) {
        let d = (hi - lo).abs();
        neumaier_step(&mut l1_sum, &mut l1_comp, d);
        if d > multiplicity_gap_linf {
            multiplicity_gap_linf = d;
        }
    }
    let multiplicity_gap_l1 = l1_sum + l1_comp;
    let excess_defaults = least
        .num_total_defaults
        .saturating_sub(greatest.num_total_defaults);

    Ok(ClearingBoundsResult {
        greatest,
        least,
        multiplicity_gap_l1,
        multiplicity_gap_linf,
        excess_defaults,
    })
}

/// Evaluates whether a rescue consortium $M \subseteq \mathcal{S}(p^+)$ can profitably bail out
/// all defaulting banks $\mathcal{D}(p^+)$ to avert bankruptcy default costs $(\alpha, \beta)$
/// (Rogers & Veraart 2013, Proposition 4.1).
///
/// # Errors
/// Returns [`BanknetError`] if any consortium index is out of bounds or not solvent under `clearing`.
pub fn evaluate_rescue_consortium(
    network: &InterbankNetwork,
    clearing: &ClearingResult,
    consortium_indices: &[usize],
) -> Result<RescueEvaluation> {
    let n = network.num_banks();
    if clearing.payments.len() != n {
        return Err(BanknetError::DimensionMismatch {
            expected: format!("clearing length {n}"),
            actual: format!("{}", clearing.payments.len()),
        });
    }
    let mut unique_consortium = Vec::with_capacity(consortium_indices.len());
    for &idx in consortium_indices {
        if idx >= n {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("bank index < {n}"),
                actual: format!("index {idx}"),
            });
        }
        if clearing.defaulted[idx] {
            return Err(BanknetError::InvalidNetwork {
                reason: format!(
                    "bank {idx} is defaulted under clearing and cannot join a solvent rescue consortium"
                ),
            });
        }
        if !unique_consortium.contains(&idx) {
            unique_consortium.push(idx);
        }
    }

    let p_bar = &clearing.nominal_liabilities;
    let pi_t = build_pi_transpose(network, p_bar);
    let inflows_full = pi_t.matvec(p_bar)?;

    // Required capital injection to restore full payments p_bar on all defaulting banks
    let mut tau_terms = Vec::new();
    for i in 0..n {
        if clearing.defaulted[i] {
            let deficit = (p_bar[i] - network.external_assets[i] - inflows_full[i]).max(0.0);
            tau_terms.push(deficit);
        }
    }
    let required_injection = neumaier_sum(&tau_terms);

    // Gross benefit accrued by consortium members M from eliminating counterparty shortfalls
    let shortfalls: Vec<f64> = (0..n)
        .map(|i| (p_bar[i] - clearing.payments[i]).max(0.0))
        .collect();
    let mut benefit_terms = Vec::with_capacity(unique_consortium.len());
    for &j in &unique_consortium {
        let row = pi_t.row_slice(j)?;
        benefit_terms.push(dot_compensated(row, &shortfalls)?);
    }
    let consortium_gross_benefit = neumaier_sum(&benefit_terms);
    let net_surplus = consortium_gross_benefit - required_injection;

    Ok(RescueEvaluation {
        consortium_indices: unique_consortium,
        required_injection,
        consortium_gross_benefit,
        net_surplus,
        is_incentive_compatible: net_surplus > 0.0,
    })
}
