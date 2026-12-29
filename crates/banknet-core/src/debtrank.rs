//! Linear and nonlinear DebtRank systemic contagion algorithms:
//!
//! 1. **Battiston et al. (2012, Sci Rep)** original single-pass capped DebtRank with
//!    discrete states $\{U, D, I\}$ (excluding cycles).
//! 2. **Bardoscia et al. (2015, PLoS ONE)** microscopic linear cyclic DebtRank based on
//!    the interbank leverage matrix $\Lambda_{ij} = X_{ij} / E_i$ and exact monotone
//!    fixed-point operator $T(h) = \min(\mathbf{1}, h(0) + \Lambda h)$.
//! 3. **Bardoscia et al. (2016, PLoS ONE)** nonlinear DebtRank with valuation degradation
//!    functions $p(h) = h \exp(\alpha(h - 1))$, power-law $h^\gamma$, and threshold/Furfine limit.

use std::thread;

use crate::error::{BanknetError, Result};
use crate::linalg::{
    matrix_inverse, neumaier_step, neumaier_sum, spectral_radius_nonnegative,
    validate_finite_slice, CsrMatrix, Matrix,
};
use crate::network::InterbankNetwork;

/// Economic weighting scheme $v \in \mathbb{R}_{\ge 0}^N$ ($\sum_i v_i = 1$)
/// used to aggregate bank-level distress $h_i^*$ into system-wide DebtRank.
#[derive(Debug, Clone, PartialEq)]
pub enum EconomicWeight {
    /// Proportional to interbank assets $a_i = \sum_j X_{ij}$ (Battiston et al. 2012 baseline).
    InterbankAssets,
    /// Proportional to total bank assets $A_i$.
    TotalAssets,
    /// Proportional to positive initial equity $\max(0, E_i)$.
    Equity,
    /// Equal weight $v_i = 1 / N$.
    Uniform,
    /// User-supplied nonnegative weight vector (normalized internally to sum to 1).
    Custom(Vec<f64>),
}

/// Asset-valuation degradation function $p: [0, 1] \to [0, 1]$ for nonlinear cyclic DebtRank
/// (Bardoscia et al. 2015, 2016).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ValuationFunction {
    /// Linear valuation $p(h) = h$ (exact Bardoscia et al. 2015 linear DebtRank).
    Linear,
    /// Exponential $\alpha$-family $p_\alpha(h) = h \exp(\alpha (h - 1))$, $\alpha \ge 0$
    /// (Bardoscia et al. 2016; $\alpha = 0$ is linear, $\alpha \to \infty$ is Furfine default-only).
    Exponential {
        /// Nonlinearity steepness parameter $\alpha \ge 0$.
        alpha: f64,
    },
    /// Power-law valuation $p_\gamma(h) = h^\gamma$, $\gamma \ge 1$.
    PowerLaw {
        /// Exponent $\gamma \ge 1$.
        gamma: f64,
    },
    /// Step-threshold / Furfine default-only valuation $p_\tau(h) = \mathbb{1}(h \ge \tau)$, $\tau \in (0, 1]$.
    Threshold {
        /// Activation distress threshold $\tau \in (0, 1]$ (`1.0` = strict default-only Furfine).
        threshold: f64,
    },
}

impl ValuationFunction {
    /// Validates parameters of the valuation degradation function.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if $\alpha < 0$, $\gamma < 1$, or $\tau \notin (0, 1]$.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Linear => Ok(()),
            Self::Exponential { alpha } => {
                if !alpha.is_finite() || alpha < 0.0 {
                    return Err(BanknetError::InvalidParameter {
                        name: "alpha",
                        value: alpha,
                        reason: "exponential DebtRank alpha must be finite and >= 0",
                    });
                }
                Ok(())
            }
            Self::PowerLaw { gamma } => {
                if !gamma.is_finite() || gamma < 1.0 {
                    return Err(BanknetError::InvalidParameter {
                        name: "gamma",
                        value: gamma,
                        reason: "power-law DebtRank gamma must be finite and >= 1",
                    });
                }
                Ok(())
            }
            Self::Threshold { threshold } => {
                if !threshold.is_finite() || threshold <= 0.0 || threshold > 1.0 {
                    return Err(BanknetError::InvalidParameter {
                        name: "threshold",
                        value: threshold,
                        reason: "threshold valuation parameter must lie in (0, 1]",
                    });
                }
                Ok(())
            }
        }
    }

    /// Evaluates $p(h) \in [0, 1]$ for a bank distress value $h \in [0, 1]$.
    #[inline]
    #[must_use]
    pub fn eval(&self, h: f64) -> f64 {
        let hc = h.clamp(0.0, 1.0);
        match *self {
            Self::Linear => hc,
            Self::Exponential { alpha } => {
                if hc == 0.0 {
                    0.0
                } else if hc >= 1.0 {
                    1.0
                } else {
                    hc * (alpha * (hc - 1.0)).exp()
                }
            }
            Self::PowerLaw { gamma } => {
                if hc == 0.0 {
                    0.0
                } else if hc >= 1.0 {
                    1.0
                } else {
                    hc.powf(gamma)
                }
            }
            Self::Threshold { threshold } => {
                if hc >= threshold {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

/// DebtRank propagation variant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DebtRankVariant {
    /// Original single-pass DebtRank with $\{U, D, I\}$ state machine and capped impact $W_{ij} = \min(1, X_{ij}/E_i)$
    /// (Battiston et al. 2012, Sci Rep).
    Battiston2012,
    /// Cyclic balance-sheet DebtRank using uncapped leverage matrix $\Lambda_{ij} = X_{ij}/E_i$
    /// and monotone valuation function $p(h)$ (Bardoscia et al. 2015, 2016).
    BardosciaCyclic(ValuationFunction),
}

/// Configuration for DebtRank evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct DebtRankConfig {
    /// Algorithm variant (Battiston 2012 single-pass vs Bardoscia 2015/2016 cyclic linear/nonlinear).
    pub variant: DebtRankVariant,
    /// Economic value weights $v_i$ for aggregating node distress into DebtRank.
    pub weights: EconomicWeight,
    /// Fixed-point convergence tolerance $\|h(t) - h(t-1)\|_\infty \le \text{tol}$ (cyclic variants).
    pub tol: f64,
    /// Maximum propagation iterations.
    pub max_iter: usize,
    /// Whether to compute the Perron–Frobenius spectral radius $\rho(\Lambda)$ in the result.
    pub compute_spectral_radius: bool,
    /// Optional worker thread count for parallel individual DebtRank profiles (`None` uses all cores).
    pub num_threads: Option<usize>,
}

impl Default for DebtRankConfig {
    fn default() -> Self {
        Self {
            variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Linear),
            weights: EconomicWeight::InterbankAssets,
            tol: 1e-12,
            max_iter: 10_000,
            compute_spectral_radius: true,
            num_threads: None,
        }
    }
}

impl DebtRankConfig {
    /// Validates DebtRank configuration parameters.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if tolerance, max iterations, or valuation parameters are invalid.
    pub fn validate(&self) -> Result<()> {
        if let DebtRankVariant::BardosciaCyclic(vf) = self.variant {
            vf.validate()?;
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "tol",
                value: self.tol,
                reason: "tol must be finite and > 0",
            });
        }
        if self.max_iter == 0 {
            return Err(BanknetError::InvalidParameter {
                name: "max_iter",
                value: 0.0,
                reason: "max_iter must be >= 1",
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
        Ok(())
    }
}

/// Output of a single DebtRank shock propagation run.
#[derive(Debug, Clone, PartialEq)]
pub struct DebtRankResult {
    /// Initial distress vector $h(0) \in [0, 1]^N$ (with initially insolvent banks set to $1.0$).
    pub initial_distress: Vec<f64>,
    /// Converged final distress vector $h^* \in [0, 1]^N$.
    pub final_distress: Vec<f64>,
    /// Normalized economic value weights $v \in [0, 1]^N$ ($\sum_i v_i = 1$).
    pub weights: Vec<f64>,
    /// Aggregate DebtRank $R(\psi) = \sum_{i=1}^N (h_i^* - h_i(0)) v_i$ (contagion excluding initial shock).
    pub debtrank: f64,
    /// Total final weighted distress $H(\psi) = \sum_{i=1}^N h_i^* v_i$.
    pub total_distress: f64,
    /// Total dollar equity wiped out across the system $\sum_{i=1}^N \max(0, E_i) h_i^*$.
    pub total_equity_loss: f64,
    /// Number of banks reaching full default ($h_i^* \ge 1 - 10^{-12}$).
    pub num_defaults: usize,
    /// Number of newly defaulted banks ($h_i(0) < 1$ and $h_i^* \ge 1 - 10^{-12}$).
    pub num_contagious_defaults: usize,
    /// Number of propagation rounds executed to convergence.
    pub iterations: usize,
    /// Final iteration residual $\|h(T) - h(T-1)\|_\infty$.
    pub residual: f64,
    /// Spectral radius $\rho(\Lambda)$ of the interbank leverage matrix (if requested).
    pub spectral_radius: Option<f64>,
}

/// Full $N$-bank systemic importance profile obtained by stressing each bank $j \in \{0, \dots, N-1\}$
/// individually with initial shock $\psi_j \in (0, 1]$.
#[derive(Debug, Clone, PartialEq)]
pub struct DebtRankProfileResult {
    /// Individual shock magnitude $\psi_0 \in (0, 1]$ applied to each bank in turn.
    pub shock_magnitude: f64,
    /// DebtRank score $R(e_j \psi_0)$ induced by shocking bank $j$ alone (length $N$).
    pub bank_debtrank: Vec<f64>,
    /// Total final weighted distress $H(e_j \psi_0)$ induced by shocking bank $j$ alone (length $N$).
    pub bank_total_distress: Vec<f64>,
    /// Number of defaulting banks triggered by shocking bank $j$ alone (length $N$).
    pub bank_defaults_triggered: Vec<usize>,
    /// Perron–Frobenius spectral radius $\rho(\Lambda)$.
    pub spectral_radius: Option<f64>,
}

/// Builds the interbank leverage matrix $\Lambda_{ij} = X_{ij} / E_i$ (or capped $W_{ij} = \min(1, X_{ij}/E_i)$
/// when `cap_at_one` is `true`), setting row $i$ to zero whenever $E_i \le 0$.
///
/// # Errors
/// Propagates checked matrix access errors.
pub fn leverage_matrix(network: &InterbankNetwork, cap_at_one: bool) -> Result<Matrix> {
    let n = network.num_banks();
    let mut lam = Matrix::zeros(n, n);
    let claims_data = network.claims.as_slice();
    let lam_data = lam.as_mut_slice();
    for (i, &eq) in network.equity.iter().enumerate().take(n) {
        if eq <= 0.0 {
            continue;
        }
        let inv_eq = 1.0 / eq;
        let row_off = i * n;
        let c_row = &claims_data[row_off..row_off + n];
        let l_row = &mut lam_data[row_off..row_off + n];
        let (c_chunks, c_rem) = c_row.as_chunks::<4>();
        let (l_chunks, l_rem) = l_row.as_chunks_mut::<4>();
        if cap_at_one {
            for (cc, lc) in c_chunks.iter().zip(l_chunks.iter_mut()) {
                for lane in 0..4 {
                    lc[lane] = (cc[lane] * inv_eq).min(1.0);
                }
            }
            for (&xij, lv) in c_rem.iter().zip(l_rem.iter_mut()) {
                *lv = (xij * inv_eq).min(1.0);
            }
        } else {
            for (cc, lc) in c_chunks.iter().zip(l_chunks.iter_mut()) {
                for lane in 0..4 {
                    lc[lane] = cc[lane] * inv_eq;
                }
            }
            for (&xij, lv) in c_rem.iter().zip(l_rem.iter_mut()) {
                *lv = xij * inv_eq;
            }
        }
        l_row[i] = 0.0;
    }
    Ok(lam)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BattistonState {
    Undistressed,
    Distressed,
    Inactive,
}

enum ImpactOperator<'a> {
    Dense(&'a Matrix),
    Sparse(CsrMatrix),
}

impl<'a> ImpactOperator<'a> {
    fn from_dense(mat: &'a Matrix) -> Self {
        if mat.is_sparse_quarter(0.0) {
            Self::Sparse(CsrMatrix::from_dense(mat, 0.0))
        } else {
            Self::Dense(mat)
        }
    }

    #[inline]
    fn matvec_nonneg_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        match self {
            Self::Dense(m) => m.matvec_nonneg_into(x, out),
            Self::Sparse(csr) => csr.matvec_nonneg_into(x, out),
        }
    }
}

struct DebtRankWorkspace {
    h0: Vec<f64>,
    h: Vec<f64>,
    h_next: Vec<f64>,
    p_h: Vec<f64>,
    inc: Vec<f64>,
    state: Vec<BattistonState>,
    distressed_idx: Vec<usize>,
}

impl DebtRankWorkspace {
    fn new(n: usize) -> Self {
        Self {
            h0: vec![0.0_f64; n],
            h: vec![0.0_f64; n],
            h_next: vec![0.0_f64; n],
            p_h: vec![0.0_f64; n],
            inc: vec![0.0_f64; n],
            state: vec![BattistonState::Undistressed; n],
            distressed_idx: Vec::with_capacity(n),
        }
    }
}

fn resolve_economic_weights(
    network: &InterbankNetwork,
    scheme: &EconomicWeight,
) -> Result<Vec<f64>> {
    let n = network.num_banks();
    let raw: Vec<f64> = match scheme {
        EconomicWeight::InterbankAssets => {
            let mut rs = vec![0.0_f64; n];
            network.claims.row_sums_nonneg_into(&mut rs)?;
            rs
        }
        EconomicWeight::TotalAssets => network.total_assets.clone(),
        EconomicWeight::Equity => network.equity.iter().map(|&e| e.max(0.0)).collect(),
        EconomicWeight::Uniform => vec![1.0; n],
        EconomicWeight::Custom(v) => {
            if v.len() != n {
                return Err(BanknetError::DimensionMismatch {
                    expected: format!("custom weight length {n}"),
                    actual: format!("{}", v.len()),
                });
            }
            validate_finite_slice(v, "EconomicWeight::Custom")?;
            for &w in v {
                if w < 0.0 {
                    return Err(BanknetError::InvalidParameter {
                        name: "custom_weight",
                        value: w,
                        reason: "economic weights must be nonnegative",
                    });
                }
            }
            v.clone()
        }
    };
    let total = neumaier_sum(&raw);
    if total <= 0.0 {
        return Err(BanknetError::InvalidNetwork {
            reason: "economic value weights sum to zero; cannot normalize DebtRank weights"
                .to_string(),
        });
    }
    Ok(raw.into_iter().map(|w| w / total).collect())
}

/// Runs DebtRank propagation reusing `ws` (zero allocations inside inner loops) and
/// returns `(iterations, residual, debtrank, total_distress, total_equity_loss, num_defaults, num_contagious_defaults)`.
fn propagate_debtrank_workspace(
    network: &InterbankNetwork,
    impact_matrix: &Matrix,
    impact_op: &ImpactOperator<'_>,
    weights: &[f64],
    initial_shock: &[f64],
    config: &DebtRankConfig,
    ws: &mut DebtRankWorkspace,
) -> Result<(usize, f64, f64, f64, f64, usize, usize)> {
    let n = network.num_banks();
    for i in 0..n {
        ws.h0[i] = if network.equity[i] <= 0.0 {
            1.0
        } else {
            initial_shock[i]
        };
    }

    let (iterations, residual) = match config.variant {
        DebtRankVariant::Battiston2012 => {
            ws.h.copy_from_slice(&ws.h0);
            for i in 0..n {
                ws.state[i] = if ws.h[i] > 0.0 {
                    BattistonState::Distressed
                } else {
                    BattistonState::Undistressed
                };
            }
            let mut iterations = 0usize;
            let mut last_res = 0.0_f64;
            let impact_data = impact_matrix.as_slice();

            for t in 1..=config.max_iter {
                ws.distressed_idx.clear();
                for (j, &st) in ws.state.iter().enumerate() {
                    if st == BattistonState::Distressed {
                        ws.distressed_idx.push(j);
                    }
                }
                if ws.distressed_idx.is_empty() {
                    break;
                }
                iterations = t;
                let mut max_diff = 0.0_f64;
                if ws.distressed_idx.len().saturating_mul(4) >= n {
                    // Dense active frontier: avoid indirect gathers via contiguous SIMD matvec.
                    for i in 0..n {
                        ws.p_h[i] = if ws.state[i] == BattistonState::Distressed {
                            ws.h[i]
                        } else {
                            0.0
                        };
                    }
                    impact_op.matvec_nonneg_into(&ws.p_h, &mut ws.inc)?;
                    for i in 0..n {
                        let val = (ws.h[i] + ws.inc[i]).min(1.0);
                        let diff = (val - ws.h[i]).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                        ws.h_next[i] = val;
                    }
                } else {
                    for i in 0..n {
                        let row = &impact_data[i * n..(i + 1) * n];
                        let mut acc = [0.0_f64; 4];
                        let (j_chunks, j_rem) = ws.distressed_idx.as_chunks::<4>();
                        for jc in j_chunks {
                            for lane in 0..4 {
                                let j = jc[lane];
                                acc[lane] += row[j] * ws.h[j];
                            }
                        }
                        let mut tail = 0.0_f64;
                        for &j in j_rem {
                            tail += row[j] * ws.h[j];
                        }
                        let inc_i = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + tail;
                        let val = (ws.h[i] + inc_i).min(1.0);
                        let diff = (val - ws.h[i]).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                        ws.h_next[i] = val;
                    }
                }
                let mut any_distressed = false;
                for i in 0..n {
                    ws.state[i] = match ws.state[i] {
                        BattistonState::Distressed => BattistonState::Inactive,
                        BattistonState::Undistressed if ws.h_next[i] > 0.0 => {
                            any_distressed = true;
                            BattistonState::Distressed
                        }
                        other => other,
                    };
                }
                std::mem::swap(&mut ws.h, &mut ws.h_next);
                last_res = max_diff;
                if !any_distressed {
                    break;
                }
            }
            if ws.state.contains(&BattistonState::Distressed) {
                return Err(BanknetError::ConvergenceFailure {
                    algorithm: "compute_debtrank (Battiston2012)",
                    iterations,
                    residual: last_res,
                    tolerance: 0.0,
                });
            }
            (iterations, last_res)
        }
        DebtRankVariant::BardosciaCyclic(vf) => {
            ws.h.copy_from_slice(&ws.h0);
            let mut iterations = 0usize;
            let mut last_res = 0.0_f64;
            let mut converged = false;

            for t in 1..=config.max_iter {
                iterations = t;
                match vf {
                    ValuationFunction::Linear => {
                        // ws.h is invariant in [0, 1]; skip redundant copy into ws.p_h.
                        impact_op.matvec_nonneg_into(&ws.h, &mut ws.inc)?;
                    }
                    _ => {
                        for (dst, &hv) in ws.p_h.iter_mut().zip(ws.h.iter()) {
                            *dst = vf.eval(hv);
                        }
                        impact_op.matvec_nonneg_into(&ws.p_h, &mut ws.inc)?;
                    }
                }
                let mut max_diff = 0.0_f64;
                for i in 0..n {
                    let val = (ws.h0[i] + ws.inc[i]).clamp(0.0, 1.0);
                    let diff = (val - ws.h[i]).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    ws.h_next[i] = val;
                }
                std::mem::swap(&mut ws.h, &mut ws.h_next);
                last_res = max_diff;
                if max_diff <= config.tol {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Err(BanknetError::ConvergenceFailure {
                    algorithm: "compute_debtrank (BardosciaCyclic)",
                    iterations,
                    residual: last_res,
                    tolerance: config.tol,
                });
            }
            (iterations, last_res)
        }
    };

    let mut dr_sum = 0.0_f64;
    let mut dr_comp = 0.0_f64;
    let mut tot_sum = 0.0_f64;
    let mut tot_comp = 0.0_f64;
    let mut eq_sum = 0.0_f64;
    let mut eq_comp = 0.0_f64;
    let mut num_defaults = 0usize;
    let mut num_contagious_defaults = 0usize;
    let def_thresh = 1.0 - 1e-12;

    for i in 0..n {
        let hi = ws.h[i];
        let h0i = ws.h0[i];
        let wi = weights[i];
        neumaier_step(&mut dr_sum, &mut dr_comp, (hi - h0i) * wi);
        neumaier_step(&mut tot_sum, &mut tot_comp, hi * wi);
        neumaier_step(&mut eq_sum, &mut eq_comp, network.equity[i].max(0.0) * hi);
        if hi >= def_thresh {
            num_defaults += 1;
            if h0i < def_thresh {
                num_contagious_defaults += 1;
            }
        }
    }

    Ok((
        iterations,
        residual,
        dr_sum + dr_comp,
        tot_sum + tot_comp,
        eq_sum + eq_comp,
        num_defaults,
        num_contagious_defaults,
    ))
}

fn propagate_debtrank_inner(
    network: &InterbankNetwork,
    impact_matrix: &Matrix,
    impact_op: &ImpactOperator<'_>,
    weights: &[f64],
    initial_shock: &[f64],
    config: &DebtRankConfig,
    spectral_radius: Option<f64>,
) -> Result<DebtRankResult> {
    let n = network.num_banks();
    let mut ws = DebtRankWorkspace::new(n);
    let (
        iterations,
        residual,
        debtrank,
        total_distress,
        total_equity_loss,
        num_defaults,
        num_contagious_defaults,
    ) = propagate_debtrank_workspace(
        network,
        impact_matrix,
        impact_op,
        weights,
        initial_shock,
        config,
        &mut ws,
    )?;

    Ok(DebtRankResult {
        initial_distress: ws.h0,
        final_distress: ws.h,
        weights: weights.to_vec(),
        debtrank,
        total_distress,
        total_equity_loss,
        num_defaults,
        num_contagious_defaults,
        iterations,
        residual,
        spectral_radius,
    })
}

/// Computes DebtRank distress propagation for a given initial fractional equity shock $\psi \in [0, 1]^N$.
///
/// # Errors
/// Returns [`BanknetError`] on invalid config, shock dimension mismatch, or shock entries outside `[0, 1]`.
pub fn compute_debtrank(
    network: &InterbankNetwork,
    initial_shock: &[f64],
    config: &DebtRankConfig,
) -> Result<DebtRankResult> {
    config.validate()?;
    let n = network.num_banks();
    if initial_shock.len() != n {
        return Err(BanknetError::DimensionMismatch {
            expected: format!("initial_shock length {n}"),
            actual: format!("{}", initial_shock.len()),
        });
    }
    validate_finite_slice(initial_shock, "compute_debtrank::initial_shock")?;
    for &s in initial_shock {
        if !(0.0..=1.0).contains(&s) {
            return Err(BanknetError::InvalidParameter {
                name: "initial_shock",
                value: s,
                reason: "initial shock entries must lie in [0, 1]",
            });
        }
    }

    let weights = resolve_economic_weights(network, &config.weights)?;
    let use_parallel_rho = config.compute_spectral_radius
        && n >= 128
        && config.num_threads.unwrap_or_else(|| {
            thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
        }) > 1;

    match config.variant {
        DebtRankVariant::Battiston2012 => {
            let impact_matrix = leverage_matrix(network, true)?;
            let impact_op = ImpactOperator::from_dense(&impact_matrix);
            if use_parallel_rho {
                let lam_uncapped = leverage_matrix(network, false)?;
                let (rho_res, prop_res) = thread::scope(|scope| {
                    let h_rho =
                        scope.spawn(|| spectral_radius_nonnegative(&lam_uncapped, 1e-12, 5_000));
                    let prop = propagate_debtrank_inner(
                        network,
                        &impact_matrix,
                        &impact_op,
                        &weights,
                        initial_shock,
                        config,
                        None,
                    );
                    let rho = h_rho.join().unwrap_or_else(|_| {
                        Err(BanknetError::InvalidNetwork {
                            reason: "worker thread panicked during spectral radius".to_string(),
                        })
                    });
                    (rho, prop)
                });
                let mut res = prop_res?;
                res.spectral_radius = Some(rho_res?);
                Ok(res)
            } else {
                let rho = if config.compute_spectral_radius {
                    let lam_uncapped = leverage_matrix(network, false)?;
                    Some(spectral_radius_nonnegative(&lam_uncapped, 1e-12, 5_000)?)
                } else {
                    None
                };
                propagate_debtrank_inner(
                    network,
                    &impact_matrix,
                    &impact_op,
                    &weights,
                    initial_shock,
                    config,
                    rho,
                )
            }
        }
        DebtRankVariant::BardosciaCyclic(_) => {
            let impact_matrix = leverage_matrix(network, false)?;
            let impact_op = ImpactOperator::from_dense(&impact_matrix);
            if use_parallel_rho {
                let (rho_res, prop_res) = thread::scope(|scope| {
                    let h_rho =
                        scope.spawn(|| spectral_radius_nonnegative(&impact_matrix, 1e-12, 5_000));
                    let prop = propagate_debtrank_inner(
                        network,
                        &impact_matrix,
                        &impact_op,
                        &weights,
                        initial_shock,
                        config,
                        None,
                    );
                    let rho = h_rho.join().unwrap_or_else(|_| {
                        Err(BanknetError::InvalidNetwork {
                            reason: "worker thread panicked during spectral radius".to_string(),
                        })
                    });
                    (rho, prop)
                });
                let mut res = prop_res?;
                res.spectral_radius = Some(rho_res?);
                Ok(res)
            } else {
                let rho = if config.compute_spectral_radius {
                    Some(spectral_radius_nonnegative(&impact_matrix, 1e-12, 5_000)?)
                } else {
                    None
                };
                propagate_debtrank_inner(
                    network,
                    &impact_matrix,
                    &impact_op,
                    &weights,
                    initial_shock,
                    config,
                    rho,
                )
            }
        }
    }
}

/// Computes the exact local sensitivity Jacobian $\partial h_{\mathcal{U}}^* / \partial h_{\mathcal{U}}(0) = (I_{|\mathcal{U}|} - \Lambda_{\mathcal{U}\mathcal{U}})^{-1}$
/// on the set of unsaturated banks $\mathcal{U} = \{i : h_i^* < 1 - 10^{-12}\}$ for linear cyclic DebtRank.
///
/// Returns `(unsaturated_indices, jacobian_matrix)`.
///
/// # Errors
/// Returns [`BanknetError`] if all banks are saturated or $I - \Lambda_{\mathcal{U}\mathcal{U}}$ is singular.
pub fn debtrank_jacobian(
    network: &InterbankNetwork,
    result: &DebtRankResult,
) -> Result<(Vec<usize>, Matrix)> {
    let n = network.num_banks();
    if result.final_distress.len() != n {
        return Err(BanknetError::DimensionMismatch {
            expected: format!("final_distress length {n}"),
            actual: format!("{}", result.final_distress.len()),
        });
    }
    let unsat: Vec<usize> = (0..n)
        .filter(|&i| result.final_distress[i] < 1.0 - 1e-12)
        .collect();
    if unsat.is_empty() {
        return Err(BanknetError::EmptyInput {
            context: "debtrank_jacobian (no unsaturated banks)",
        });
    }
    let lam = leverage_matrix(network, false)?;
    let m = unsat.len();
    let mut mat = Matrix::identity(m);
    for (ri, &orig_i) in unsat.iter().enumerate() {
        for (cj, &orig_j) in unsat.iter().enumerate() {
            let cur = mat.get(ri, cj)?;
            mat.set(ri, cj, cur - lam.get(orig_i, orig_j)?)?;
        }
    }
    let jac = matrix_inverse(&mat)?;
    Ok((unsat, jac))
}

/// Computes the full $N$-bank individual systemic importance profile by shocking each bank $j$
/// independently by `shock_magnitude` $\in (0, 1]$ in parallel using `std::thread::scope`.
///
/// # Errors
/// Returns [`BanknetError`] if `shock_magnitude` is outside `(0, 1]` or config is invalid.
pub fn compute_individual_debtrank_profile(
    network: &InterbankNetwork,
    shock_magnitude: f64,
    config: &DebtRankConfig,
) -> Result<DebtRankProfileResult> {
    config.validate()?;
    if !shock_magnitude.is_finite() || shock_magnitude <= 0.0 || shock_magnitude > 1.0 {
        return Err(BanknetError::InvalidParameter {
            name: "shock_magnitude",
            value: shock_magnitude,
            reason: "shock_magnitude must lie in (0, 1]",
        });
    }

    let n = network.num_banks();
    let weights = resolve_economic_weights(network, &config.weights)?;
    let (impact_matrix, spectral_radius) = match config.variant {
        DebtRankVariant::Battiston2012 => {
            let rho = if config.compute_spectral_radius {
                let lam_uncapped = leverage_matrix(network, false)?;
                Some(spectral_radius_nonnegative(&lam_uncapped, 1e-12, 5_000)?)
            } else {
                None
            };
            (leverage_matrix(network, true)?, rho)
        }
        DebtRankVariant::BardosciaCyclic(_) => {
            let lam_uncapped = leverage_matrix(network, false)?;
            let rho = if config.compute_spectral_radius {
                Some(spectral_radius_nonnegative(&lam_uncapped, 1e-12, 5_000)?)
            } else {
                None
            };
            (lam_uncapped, rho)
        }
    };
    let impact_op = ImpactOperator::from_dense(&impact_matrix);

    let n_threads = config
        .num_threads
        .unwrap_or_else(|| {
            thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
        })
        .min(n)
        .max(1);
    let chunk_size = n.div_ceil(n_threads);

    type ProfileEntry = (usize, f64, f64, usize);
    let mut thread_chunks: Vec<Result<Vec<ProfileEntry>>> = Vec::new();
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        let impact_ref = &impact_matrix;
        let impact_op_ref = &impact_op;
        let weights_ref = &weights;
        for t in 0..n_threads {
            let start = t * chunk_size;
            if start >= n {
                break;
            }
            let end = (start + chunk_size).min(n);
            handles.push(scope.spawn(move || -> Result<Vec<ProfileEntry>> {
                let mut local = Vec::with_capacity(end - start);
                let mut shock = vec![0.0_f64; n];
                let mut ws = DebtRankWorkspace::new(n);
                for j in start..end {
                    shock[j] = shock_magnitude;
                    let (_, _, dr, tot, _, defs, _) = propagate_debtrank_workspace(
                        network,
                        impact_ref,
                        impact_op_ref,
                        weights_ref,
                        &shock,
                        config,
                        &mut ws,
                    )?;
                    shock[j] = 0.0;
                    local.push((j, dr, tot, defs));
                }
                Ok(local)
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => thread_chunks.push(res),
                Err(_) => thread_chunks.push(Err(BanknetError::InvalidNetwork {
                    reason: "worker thread panicked during DebtRank profile".to_string(),
                })),
            }
        }
    });

    let mut bank_debtrank = vec![0.0_f64; n];
    let mut bank_total_distress = vec![0.0_f64; n];
    let mut bank_defaults_triggered = vec![0usize; n];

    for chunk in thread_chunks {
        for (j, dr, tot, defs) in chunk? {
            bank_debtrank[j] = dr;
            bank_total_distress[j] = tot;
            bank_defaults_triggered[j] = defs;
        }
    }

    Ok(DebtRankProfileResult {
        shock_magnitude,
        bank_debtrank,
        bank_total_distress,
        bank_defaults_triggered,
        spectral_radius,
    })
}
