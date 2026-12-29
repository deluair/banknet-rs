//! Interbank clearing payment vector with bankruptcy default costs
//! (Rogers & Veraart 2013, Management Science; Eisenberg & Noe 2001, Management Science).
//!
//! Computes exact **greatest clearing payment vectors** $p^+$ via the Modified Fictitious
//! Default Algorithm (solving exact $|\mathcal{D}| \times |\mathcal{D}|$ M-matrix linear blocks
//! with scaled partial pivoting), **least clearing payment vectors** $p^-$ via Tarski upward
//! lattice iteration (quantifying equilibrium multiplicity when $\alpha < 1$ or $\beta < 1$),
//! and **rescue consortium** collective incentive compatibility (Rogers & Veraart 2013, Prop. 4.1).

use crate::error::{BanknetError, Result};
use crate::linalg::{dot_compensated, neumaier_step, neumaier_sum, CsrMatrix, LuWorkspace, Matrix};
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
/// returning `(pi_t, is_sparse_quarter)` in a single pass with zero extra scans.
fn build_pi_transpose(network: &InterbankNetwork, p_bar: &[f64]) -> (Matrix, bool) {
    let n = network.num_banks();
    let mut pi_t = Matrix::zeros(n, n);
    let claims_data = network.claims.as_slice();
    let pi_data = pi_t.as_mut_slice();
    let inv_p_bar: Vec<f64> = p_bar
        .iter()
        .map(|&pj| if pj > 0.0 { 1.0 / pj } else { 0.0 })
        .collect();
    let all_pos = inv_p_bar.iter().all(|&v| v > 0.0);
    let mut nnz = 0usize;
    for i in 0..n {
        let row_off = i * n;
        let c_row = &claims_data[row_off..row_off + n];
        let p_row = &mut pi_data[row_off..row_off + n];
        let (c_chunks, c_rem) = c_row.as_chunks::<4>();
        let (inv_chunks, inv_rem) = inv_p_bar.as_chunks::<4>();
        let (p_chunks, p_rem) = p_row.as_chunks_mut::<4>();
        if all_pos {
            for ((cc, ic), pc) in c_chunks
                .iter()
                .zip(inv_chunks.iter())
                .zip(p_chunks.iter_mut())
            {
                for lane in 0..4 {
                    let v = cc[lane] * ic[lane];
                    pc[lane] = v;
                    if v > 0.0 {
                        nnz += 1;
                    }
                }
            }
            for ((&xij, &inv), pv) in c_rem.iter().zip(inv_rem.iter()).zip(p_rem.iter_mut()) {
                let v = xij * inv;
                *pv = v;
                if v > 0.0 {
                    nnz += 1;
                }
            }
            if p_row[i] > 0.0 {
                nnz = nnz.saturating_sub(1);
            }
            p_row[i] = 0.0;
        } else {
            for (blk, ((cc, ic), pc)) in c_chunks
                .iter()
                .zip(inv_chunks.iter())
                .zip(p_chunks.iter_mut())
                .enumerate()
            {
                let base_j = blk * 4;
                for lane in 0..4 {
                    let xij = cc[lane];
                    let inv = ic[lane];
                    if base_j + lane != i && xij > 0.0 && inv > 0.0 {
                        pc[lane] = xij * inv;
                        nnz += 1;
                    }
                }
            }
            let rem_base = c_chunks.len() * 4;
            for (idx, ((&xij, &inv), pv)) in c_rem
                .iter()
                .zip(inv_rem.iter())
                .zip(p_rem.iter_mut())
                .enumerate()
            {
                if rem_base + idx != i && xij > 0.0 && inv > 0.0 {
                    *pv = xij * inv;
                    nnz += 1;
                }
            }
        }
    }
    let is_sparse = n >= 16 && nnz.saturating_mul(4) < n.saturating_mul(n);
    (pi_t, is_sparse)
}

enum PiTransposeOp {
    Dense,
    Sparse(CsrMatrix),
}

impl PiTransposeOp {
    fn from_dense(pi_t: &Matrix, is_sparse: bool) -> Self {
        if is_sparse {
            Self::Sparse(CsrMatrix::from_dense(pi_t, 0.0))
        } else {
            Self::Dense
        }
    }

    #[inline]
    fn matvec_into(&self, pi_t: &Matrix, p: &[f64], out: &mut [f64]) -> Result<()> {
        match self {
            Self::Dense => pi_t.matvec_nonneg_into(p, out),
            Self::Sparse(csr) => csr.matvec_nonneg_into(p, out),
        }
    }
}

/// Reusable workspace avoiding repeated allocations across clearing solves and waves.
struct ClearingWorkspace {
    inflows_buf: Vec<f64>,
    phi_buf: Vec<f64>,
    def_indices: Vec<usize>,
    solv_indices: Vec<usize>,
    fallback_buf: Vec<f64>,
    wave_changes: Vec<usize>,
    m_mat_buf: Vec<f64>,
    rhs_buf: Vec<f64>,
    lu_ws: LuWorkspace,
}

impl ClearingWorkspace {
    fn new(n: usize) -> Self {
        Self {
            inflows_buf: vec![0.0_f64; n],
            phi_buf: vec![0.0_f64; n],
            def_indices: Vec::with_capacity(n),
            solv_indices: Vec::with_capacity(n),
            fallback_buf: Vec::with_capacity(n),
            wave_changes: Vec::with_capacity(n),
            m_mat_buf: Vec::new(),
            rhs_buf: Vec::with_capacity(n),
            lu_ws: LuWorkspace::with_capacity(n.min(64)),
        }
    }
}

/// Precomputed interbank clearing operator ($\bar{p}$, $\Pi^\top$, $\Pi^\top \bar{p}$)
/// enabling zero-recomputation Eisenberg–Noe and Rogers–Veraart bounds solves on a fixed network.
pub struct ClearingContext {
    p_bar: Vec<f64>,
    pi_t: Matrix,
    pi_op: PiTransposeOp,
    p_bar_inflows: Vec<f64>,
}

impl ClearingContext {
    /// Precomputes nominal liabilities, transposed relative liabilities $\Pi^\top$,
    /// and full-payment inflows $\Pi^\top \bar{p}$ once for repeated clearing queries.
    ///
    /// # Errors
    /// Propagates matrix-vector dimension errors.
    pub fn new(network: &InterbankNetwork) -> Result<Self> {
        let n = network.num_banks();
        let mut p_bar = vec![0.0_f64; n];
        network.claims.col_sums_nonneg_into(&mut p_bar)?;
        let (pi_t, is_sparse) = build_pi_transpose(network, &p_bar);
        let pi_op = PiTransposeOp::from_dense(&pi_t, is_sparse);
        let mut p_bar_inflows = vec![0.0_f64; n];
        pi_op.matvec_into(&pi_t, &p_bar, &mut p_bar_inflows)?;
        Ok(Self {
            p_bar,
            pi_t,
            pi_op,
            p_bar_inflows,
        })
    }

    /// Computes a single clearing payment vector ($p^+$ or $p^-$) reusing precomputed $\Pi^\top$.
    ///
    /// # Errors
    /// Returns [`BanknetError`] if parameters are invalid or fixed-point iteration fails to converge.
    pub fn solve(
        &self,
        network: &InterbankNetwork,
        config: &ClearingConfig,
    ) -> Result<ClearingResult> {
        config.validate()?;
        let mut ws = ClearingWorkspace::new(network.num_banks());
        compute_clearing_with_precomputed(
            network,
            &self.p_bar,
            &self.pi_t,
            &self.pi_op,
            &self.p_bar_inflows,
            config,
            &mut ws,
        )
    }

    /// Computes both lattice extremes $(p^+, p^-)$ and multiplicity gap reusing precomputed $\Pi^\top$
    /// and a single shared workspace.
    ///
    /// # Errors
    /// Returns [`BanknetError`] if parameters are invalid or either equilibrium fails to converge.
    pub fn solve_bounds(
        &self,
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
        let mut ws = ClearingWorkspace::new(network.num_banks());
        let greatest = compute_clearing_with_precomputed(
            network,
            &self.p_bar,
            &self.pi_t,
            &self.pi_op,
            &self.p_bar_inflows,
            &cfg_hi,
            &mut ws,
        )?;
        let least = compute_clearing_with_precomputed(
            network,
            &self.p_bar,
            &self.pi_t,
            &self.pi_op,
            &self.p_bar_inflows,
            &cfg_lo,
            &mut ws,
        )?;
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
}

/// Evaluates the Rogers–Veraart clearing operator $\Phi(p)$ into `ws.phi_buf` using `ws.inflows_buf`.
#[allow(clippy::too_many_arguments)]
fn eval_clearing_operator_into(
    pi_t: &Matrix,
    pi_op: &PiTransposeOp,
    p_bar: &[f64],
    ext_assets: &[f64],
    p: &[f64],
    alpha: f64,
    beta: f64,
    tie_tol: f64,
    ws: &mut ClearingWorkspace,
) -> Result<()> {
    let n = p_bar.len();
    pi_op.matvec_into(pi_t, p, &mut ws.inflows_buf)?;
    for i in 0..n {
        if p_bar[i] <= 0.0 {
            ws.phi_buf[i] = 0.0;
            continue;
        }
        let avail = ext_assets[i] + ws.inflows_buf[i];
        let margin = tie_tol * p_bar[i];
        if avail + margin >= p_bar[i] {
            ws.phi_buf[i] = p_bar[i];
        } else {
            ws.phi_buf[i] = (alpha * ext_assets[i] + beta * ws.inflows_buf[i]).clamp(0.0, p_bar[i]);
        }
    }
    Ok(())
}

/// Fills reusable default-block matrix `I - beta * Pi^T_{D,D}` and RHS into `ws`.
fn assemble_default_block(
    pi_t: &Matrix,
    p_bar: &[f64],
    ext_assets: &[f64],
    alpha: f64,
    beta: f64,
    ws: &mut ClearingWorkspace,
) {
    let d = ws.def_indices.len();
    let n = pi_t.nrows();
    let pi_data = pi_t.as_slice();
    ws.m_mat_buf.resize(d * d, 0.0);
    ws.m_mat_buf.fill(0.0);
    ws.rhs_buf.resize(d, 0.0);
    for (r, &di) in ws.def_indices.iter().enumerate() {
        let row = &pi_data[di * n..(di + 1) * n];
        let mut s_sum = 0.0_f64;
        let mut s_comp = 0.0_f64;
        for &sj in &ws.solv_indices {
            neumaier_step(&mut s_sum, &mut s_comp, row[sj] * p_bar[sj]);
        }
        ws.rhs_buf[r] = alpha * ext_assets[di] + beta * (s_sum + s_comp);

        let m_row_off = r * d;
        ws.m_mat_buf[m_row_off + r] = 1.0;
        for (c, &dj) in ws.def_indices.iter().enumerate() {
            let pij_t = row[dj];
            if pij_t != 0.0 {
                ws.m_mat_buf[m_row_off + c] -= beta * pij_t;
            }
        }
    }
}

/// Attempts the uncapped linear solve reusing `ws` buffers.
/// Returns `Ok(Some(sol))` only if the system is nonsingular and `sol` stays within
/// `[ -slack, p_bar_D + slack ]` (zero overshoot above `p^-_D`).
fn try_uncapped_default_block(
    pi_t: &Matrix,
    p_bar: &[f64],
    ext_assets: &[f64],
    alpha: f64,
    beta: f64,
    tie_tol: f64,
    ws: &mut ClearingWorkspace,
) -> Result<Option<Vec<f64>>> {
    let d = ws.def_indices.len();
    if d == 0 {
        return Ok(Some(Vec::new()));
    }
    assemble_default_block(pi_t, p_bar, ext_assets, alpha, beta, ws);
    match ws.lu_ws.solve_raw(d, &ws.m_mat_buf, &ws.rhs_buf) {
        Ok(sol) => {
            let ok = sol.iter().enumerate().all(|(r, &val)| {
                let di = ws.def_indices[r];
                let slack = tie_tol * p_bar[di];
                val.is_finite() && val >= -slack && val <= p_bar[di] + slack
            });
            if ok {
                Ok(Some(sol.to_vec()))
            } else {
                Ok(None)
            }
        }
        Err(BanknetError::SingularMatrix { .. }) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Solves the exact defaulting block linear system reusing `ws` buffers, falling back
/// to monotone Tarski iteration if singular.
#[allow(clippy::too_many_arguments)]
fn solve_default_block(
    pi_t: &Matrix,
    p_bar: &[f64],
    ext_assets: &[f64],
    alpha: f64,
    beta: f64,
    tol: f64,
    max_iter: usize,
    ws: &mut ClearingWorkspace,
) -> Result<Vec<f64>> {
    let d = ws.def_indices.len();
    if d == 0 {
        return Ok(Vec::new());
    }
    assemble_default_block(pi_t, p_bar, ext_assets, alpha, beta, ws);
    match ws.lu_ws.solve_raw(d, &ws.m_mat_buf, &ws.rhs_buf) {
        Ok(sol) => {
            let mut out = Vec::with_capacity(d);
            for (r, &val) in sol.iter().enumerate() {
                out.push(val.clamp(0.0, p_bar[ws.def_indices[r]]));
            }
            Ok(out)
        }
        Err(BanknetError::SingularMatrix { .. }) => {
            let n = pi_t.nrows();
            let pi_data = pi_t.as_slice();
            let mut p_d = ws.fallback_buf.clone();
            let mut next = vec![0.0_f64; d];
            let mut last_diff = 0.0_f64;
            for _iter in 0..max_iter {
                let mut max_diff = 0.0_f64;
                for (r, &di) in ws.def_indices.iter().enumerate() {
                    let row = &pi_data[di * n..(di + 1) * n];
                    let mut sum = 0.0_f64;
                    let mut comp = 0.0_f64;
                    for (c, &dj) in ws.def_indices.iter().enumerate() {
                        neumaier_step(&mut sum, &mut comp, row[dj] * p_d[c]);
                    }
                    let val = (ws.rhs_buf[r] + beta * (sum + comp)).clamp(0.0, p_bar[di]);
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
    let ctx = ClearingContext::new(network)?;
    ctx.solve(network, config)
}

fn compute_clearing_with_precomputed(
    network: &InterbankNetwork,
    p_bar: &[f64],
    pi_t: &Matrix,
    pi_op: &PiTransposeOp,
    p_bar_inflows: &[f64],
    config: &ClearingConfig,
    ws: &mut ClearingWorkspace,
) -> Result<ClearingResult> {
    let n = network.num_banks();
    let ext = &network.external_assets;

    let (p, defaulted, default_wave, waves, inflows_fresh) = match config.equilibrium {
        ClearingEquilibrium::Greatest => {
            let mut p = p_bar.to_vec();
            let mut defaulted = vec![false; n];
            let mut default_wave = vec![0usize; n];
            let mut waves = 0usize;
            let mut inflows_fresh = false;

            for wave in 1..=n {
                if wave == 1 {
                    ws.inflows_buf.copy_from_slice(p_bar_inflows);
                } else {
                    pi_op.matvec_into(pi_t, &p, &mut ws.inflows_buf)?;
                }
                ws.wave_changes.clear();
                for i in 0..n {
                    if p_bar[i] > 0.0 && !defaulted[i] {
                        let margin = config.solvency_tie_tol * p_bar[i];
                        if ext[i] + ws.inflows_buf[i] < p_bar[i] - margin {
                            ws.wave_changes.push(i);
                        }
                    }
                }
                if ws.wave_changes.is_empty() {
                    inflows_fresh = true;
                    break;
                }
                waves = wave;
                for &i in &ws.wave_changes {
                    defaulted[i] = true;
                    default_wave[i] = wave;
                }

                ws.def_indices.clear();
                ws.solv_indices.clear();
                ws.fallback_buf.clear();
                for i in 0..n {
                    if defaulted[i] {
                        ws.def_indices.push(i);
                        ws.fallback_buf.push(p[i]);
                    } else {
                        ws.solv_indices.push(i);
                    }
                }
                let p_d = solve_default_block(
                    pi_t,
                    p_bar,
                    ext,
                    config.alpha,
                    config.beta,
                    config.tol,
                    config.max_iter,
                    ws,
                )?;
                for (r, &di) in ws.def_indices.iter().enumerate() {
                    p[di] = p_d[r];
                }
                for &sj in &ws.solv_indices {
                    p[sj] = p_bar[sj];
                }
            }
            (p, defaulted, default_wave, waves, inflows_fresh)
        }
        ClearingEquilibrium::Least => {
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
            let mut inflows_fresh = false;

            for wave in 1..=(n + 1) {
                let mut tarski_converged = false;
                while total_tarski_iters < config.max_iter {
                    let any_unsolved = solvent.iter().any(|&s| !s);
                    if !any_unsolved {
                        tarski_converged = true;
                        ws.inflows_buf.copy_from_slice(p_bar_inflows);
                        inflows_fresh = true;
                        break;
                    }
                    total_tarski_iters += 1;
                    pi_op.matvec_into(pi_t, &p, &mut ws.inflows_buf)?;
                    ws.wave_changes.clear();
                    let mut max_diff = 0.0_f64;
                    for i in 0..n {
                        if solvent[i] {
                            p_next[i] = p_bar[i];
                            continue;
                        }
                        let margin = config.solvency_tie_tol * p_bar[i];
                        let avail = ext[i] + ws.inflows_buf[i];
                        if avail + margin >= p_bar[i] {
                            ws.wave_changes.push(i);
                            p_next[i] = p_bar[i];
                        } else {
                            p_next[i] = (config.alpha * ext[i] + config.beta * ws.inflows_buf[i])
                                .clamp(0.0, p_bar[i]);
                        }
                        let diff = (p_next[i] - p[i]).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                    }
                    std::mem::swap(&mut p, &mut p_next);
                    if !ws.wave_changes.is_empty() {
                        for &si in &ws.wave_changes {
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

                ws.def_indices.clear();
                ws.solv_indices.clear();
                for (i, &is_solv) in solvent.iter().enumerate().take(n) {
                    if is_solv {
                        ws.solv_indices.push(i);
                    } else {
                        ws.def_indices.push(i);
                    }
                }
                if ws.def_indices.is_empty() {
                    break;
                }
                waves = wave;

                let q_opt = try_uncapped_default_block(
                    pi_t,
                    p_bar,
                    ext,
                    config.alpha,
                    config.beta,
                    config.solvency_tie_tol,
                    ws,
                )?;

                if let Some(q_lin) = q_opt {
                    for (r, &di) in ws.def_indices.iter().enumerate() {
                        let clamped = q_lin[r].clamp(0.0, p_bar[di]);
                        if clamped > p[di] {
                            p[di] = clamped;
                        }
                    }
                    for &sj in &ws.solv_indices {
                        p[sj] = p_bar[sj];
                    }

                    pi_op.matvec_into(pi_t, &p, &mut ws.inflows_buf)?;
                    ws.wave_changes.clear();
                    for &di in &ws.def_indices {
                        let margin = config.solvency_tie_tol * p_bar[di];
                        if ext[di] + ws.inflows_buf[di] + margin >= p_bar[di] {
                            ws.wave_changes.push(di);
                        }
                    }
                    if ws.wave_changes.is_empty() {
                        inflows_fresh = true;
                        break;
                    }
                    for &si in &ws.wave_changes {
                        solvent[si] = true;
                        p[si] = p_bar[si];
                    }
                    continue;
                }

                let mut expanded_solvent = false;
                let mut fallback_converged = false;
                while total_tarski_iters < config.max_iter {
                    total_tarski_iters += 1;
                    pi_op.matvec_into(pi_t, &p, &mut ws.inflows_buf)?;
                    ws.wave_changes.clear();
                    let mut max_diff = 0.0_f64;
                    for i in 0..n {
                        if solvent[i] {
                            p_next[i] = p_bar[i];
                            continue;
                        }
                        let margin = config.solvency_tie_tol * p_bar[i];
                        let avail = ext[i] + ws.inflows_buf[i];
                        if avail + margin >= p_bar[i] {
                            ws.wave_changes.push(i);
                            p_next[i] = p_bar[i];
                        } else {
                            p_next[i] = (config.alpha * ext[i] + config.beta * ws.inflows_buf[i])
                                .clamp(0.0, p_bar[i]);
                        }
                        let diff = (p_next[i] - p[i]).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                    }
                    std::mem::swap(&mut p, &mut p_next);
                    if !ws.wave_changes.is_empty() {
                        for &si in &ws.wave_changes {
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
                    eval_clearing_operator_into(
                        pi_t,
                        pi_op,
                        p_bar,
                        ext,
                        &p,
                        config.alpha,
                        config.beta,
                        config.solvency_tie_tol,
                        ws,
                    )?;
                    let res = p
                        .iter()
                        .zip(ws.phi_buf.iter())
                        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
                    return Err(BanknetError::ConvergenceFailure {
                        algorithm: "compute_clearing_vector (Least upward Tarski)",
                        iterations: total_tarski_iters,
                        residual: res,
                        tolerance: config.tol,
                    });
                }
            }

            // Classify fundamental (wave 1 at full payment p_bar) vs contagious defaults using cached p_bar_inflows.
            let mut defaulted = vec![false; n];
            let mut default_wave = vec![0usize; n];
            for i in 0..n {
                if !solvent[i] && p_bar[i] > 0.0 {
                    defaulted[i] = true;
                    let margin = config.solvency_tie_tol * p_bar[i];
                    if ext[i] + p_bar_inflows[i] < p_bar[i] - margin {
                        default_wave[i] = 1;
                    } else {
                        default_wave[i] = 2;
                    }
                }
            }
            (p, defaulted, default_wave, waves, inflows_fresh)
        }
    };

    if inflows_fresh {
        for i in 0..n {
            if p_bar[i] <= 0.0 {
                ws.phi_buf[i] = 0.0;
                continue;
            }
            let avail = ext[i] + ws.inflows_buf[i];
            let margin = config.solvency_tie_tol * p_bar[i];
            if avail + margin >= p_bar[i] {
                ws.phi_buf[i] = p_bar[i];
            } else {
                ws.phi_buf[i] =
                    (config.alpha * ext[i] + config.beta * ws.inflows_buf[i]).clamp(0.0, p_bar[i]);
            }
        }
    } else {
        eval_clearing_operator_into(
            pi_t,
            pi_op,
            p_bar,
            ext,
            &p,
            config.alpha,
            config.beta,
            config.solvency_tie_tol,
            ws,
        )?;
    }
    let mut fixed_point_residual = 0.0_f64;
    for i in 0..n {
        let err = (p[i] - ws.phi_buf[i]).abs();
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
        post_clearing_equity.push((ext[i] + ws.inflows_buf[i] - p_bar[i]).max(0.0));
        if defaulted[i] {
            if default_wave[i] == 1 {
                num_fundamental_defaults += 1;
            } else {
                num_contagious_defaults += 1;
            }
            neumaier_step(&mut ext_def_sum, &mut ext_def_comp, ext[i]);
            neumaier_step(&mut ib_def_sum, &mut ib_def_comp, ws.inflows_buf[i]);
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
    let ctx = ClearingContext::new(network)?;
    ctx.solve_bounds(network, alpha, beta, tol)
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
    let (pi_t, _) = build_pi_transpose(network, p_bar);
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
