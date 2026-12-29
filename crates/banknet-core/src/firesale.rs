//! Leverage-targeting fire-sale deleveraging cascades across common asset holdings
//! (Greenwood, Landier & Thesmar 2015, JFE; Duarte & Eisenbach 2021, JF).
//!
//! Provides:
//! 1. **Exact Single-Round Analytical GLT (2015)** decomposition: Aggregate Vulnerability ($AV$),
//!    Bank Indirect Vulnerability ($IV_i$), Bank Systemicness ($S_i$, summing exactly to $AV$),
//!    Portfolio Connectedness ($\kappa_i$), and gradient/worst-case stress shock direction.
//! 2. **Multi-Round Dynamic Fire-Sale Cascade** with insolvency liquidation capping, proportional
//!    or liquidity-pecking-order liquidation, and linear or exponential price impact.
//! 3. **Multi-Core Monte Carlo Scenario Engine** ($S \ge 1{,}000$ correlated multivariate Normal
//!    or Student-$t_\nu$ shocks via `std::thread::scope` with deterministic per-scenario streams,
//!    exact Welford DOF-corrected moments, Hyndman–Fan Type 7 $\text{VaR}_\alpha$, coherent
//!    Expected Shortfall $\text{ES}_\alpha$, and nonparametric bootstrap confidence intervals).

use std::thread;

use crate::error::{BanknetError, Result};
use crate::linalg::{
    cholesky_lower, dot_compensated_same_len, expected_shortfall_sorted, jacobi_eigen_symmetric,
    neumaier_step, neumaier_sum, quantile_type7_sorted, validate_finite_slice, Matrix,
    WelfordStats,
};
use crate::rng::Xoshiro256PlusPlus;

/// Bank balance sheets and common illiquid asset-class holdings for fire-sale modeling.
#[derive(Debug, Clone, PartialEq)]
pub struct BankPortfolio {
    /// Bank identifiers (length $N$).
    pub bank_ids: Vec<String>,
    /// Asset-class labels (length $K$).
    pub asset_names: Vec<String>,
    /// Initial total bank assets $A_i > 0$ (length $N$).
    pub total_assets: Vec<f64>,
    /// Initial bank equity $E_i > 0$ (length $N$); initial debt is $D_i = A_i - E_i \ge 0$.
    pub equity: Vec<f64>,
    /// Portfolio weight matrix $M \in \mathbb{R}_{\ge 0}^{N \times K}$ where $M_{ik} = X_{ik}^{\text{port}} / A_i$
    /// and $\sum_{k=1}^K M_{ik} \le 1$ (remainder is zero-impact riskless cash).
    pub portfolio_weights: Matrix,
    /// Per-asset-class linear price-impact slopes $\ell_k \ge 0$ (return drop per unit dollar sold, length $K$).
    pub price_impact: Vec<f64>,
}

impl BankPortfolio {
    /// Validates and constructs a [`BankPortfolio`].
    ///
    /// # Errors
    /// Returns [`BanknetError`] if dimensions mismatch, equity or assets are non-positive,
    /// debt $A_i - E_i < 0$, portfolio weights are negative or row sums exceed $1 + 10^{-12}$,
    /// or price-impact coefficients are negative/non-finite.
    pub fn new(
        total_assets: Vec<f64>,
        equity: Vec<f64>,
        portfolio_weights: Matrix,
        price_impact: Vec<f64>,
        bank_ids: Option<Vec<String>>,
        asset_names: Option<Vec<String>>,
    ) -> Result<Self> {
        let n = total_assets.len();
        let k = price_impact.len();
        if n == 0 {
            return Err(BanknetError::EmptyInput {
                context: "BankPortfolio::total_assets",
            });
        }
        if k == 0 {
            return Err(BanknetError::EmptyInput {
                context: "BankPortfolio::price_impact",
            });
        }
        if equity.len() != n {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("equity length {n}"),
                actual: format!("{}", equity.len()),
            });
        }
        if portfolio_weights.nrows() != n || portfolio_weights.ncols() != k {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("portfolio_weights {n} x {k}"),
                actual: format!(
                    "{} x {}",
                    portfolio_weights.nrows(),
                    portfolio_weights.ncols()
                ),
            });
        }
        validate_finite_slice(&total_assets, "BankPortfolio::total_assets")?;
        validate_finite_slice(&equity, "BankPortfolio::equity")?;
        validate_finite_slice(
            portfolio_weights.as_slice(),
            "BankPortfolio::portfolio_weights",
        )?;
        validate_finite_slice(&price_impact, "BankPortfolio::price_impact")?;

        for i in 0..n {
            if total_assets[i] <= 0.0 {
                return Err(BanknetError::InvalidParameter {
                    name: "total_assets",
                    value: total_assets[i],
                    reason: "bank total assets must be strictly positive",
                });
            }
            if equity[i] <= 0.0 {
                return Err(BanknetError::InvalidParameter {
                    name: "equity",
                    value: equity[i],
                    reason: "initial bank equity must be strictly positive",
                });
            }
            if equity[i] > total_assets[i] + 1e-12 * total_assets[i] {
                return Err(BanknetError::InvalidNetwork {
                    reason: format!(
                        "bank {i} has equity ({}) > total_assets ({})",
                        equity[i], total_assets[i]
                    ),
                });
            }
            let row = portfolio_weights.row_slice(i)?;
            let mut row_sum = 0.0_f64;
            for &w in row {
                if w < 0.0 {
                    return Err(BanknetError::InvalidParameter {
                        name: "portfolio_weights",
                        value: w,
                        reason: "portfolio weights must be nonnegative",
                    });
                }
                row_sum += w;
            }
            if row_sum > 1.0 + 1e-10 {
                return Err(BanknetError::InvalidParameter {
                    name: "portfolio_weight_row_sum",
                    value: row_sum,
                    reason: "sum of illiquid asset portfolio weights per bank cannot exceed 1.0",
                });
            }
        }
        for &l in &price_impact {
            if l < 0.0 {
                return Err(BanknetError::InvalidParameter {
                    name: "price_impact",
                    value: l,
                    reason: "price impact coefficients must be nonnegative",
                });
            }
        }

        let b_ids = match bank_ids {
            Some(ids) => {
                if ids.len() != n {
                    return Err(BanknetError::DimensionMismatch {
                        expected: format!("bank_ids length {n}"),
                        actual: format!("{}", ids.len()),
                    });
                }
                ids
            }
            None => (0..n).map(|i| format!("BANK_{i:04}")).collect(),
        };
        let a_names = match asset_names {
            Some(names) => {
                if names.len() != k {
                    return Err(BanknetError::DimensionMismatch {
                        expected: format!("asset_names length {k}"),
                        actual: format!("{}", names.len()),
                    });
                }
                names
            }
            None => (0..k).map(|j| format!("ASSET_{j:02}")).collect(),
        };

        Ok(Self {
            bank_ids: b_ids,
            asset_names: a_names,
            total_assets,
            equity,
            portfolio_weights,
            price_impact,
        })
    }

    /// Number of banks $N$.
    #[must_use]
    pub fn num_banks(&self) -> usize {
        self.total_assets.len()
    }

    /// Number of illiquid asset classes $K$.
    #[must_use]
    pub fn num_assets(&self) -> usize {
        self.price_impact.len()
    }

    /// Debt-to-equity leverage vector $b_i = (A_i - E_i) / E_i \ge 0$ (GLT 2015 convention).
    #[must_use]
    pub fn debt_to_equity(&self) -> Vec<f64> {
        self.total_assets
            .iter()
            .zip(self.equity.iter())
            .map(|(&a, &e)| ((a - e) / e).max(0.0))
            .collect()
    }
}

/// Asset-sale allocation rule when a leveraged bank liquidates holdings to restore target leverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiquidationRule {
    /// Proportional liquidation across all illiquid asset classes (GLT 2015 Assumption 2 baseline).
    Proportional,
    /// Pecking-order liquidation selling lowest price-impact (most liquid) asset classes first (GLT 2015 Section 2.2).
    LiquidityPeckingOrder,
}

/// Functional form mapping aggregate asset-class net flows $\Phi_k$ to next-round asset returns $f_k^{(t+1)}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriceImpactModel {
    /// Linear impact floored at $-100\%$: $f_k^{(t+1)} = \max(-1, \ell_k \Phi_k^{(t)})$ (GLT 2015 baseline).
    Linear,
    /// Log-linear / exponential impact: $f_k^{(t+1)} = \exp(\ell_k \Phi_k^{(t)}) - 1 \in (-1, \infty)$.
    Exponential,
}

/// Configuration for multi-round dynamic fire-sale deleveraging cascades.
#[derive(Debug, Clone, PartialEq)]
pub struct FireSaleConfig {
    /// Liquidation ordering across asset classes.
    pub liquidation_rule: LiquidationRule,
    /// Price-impact functional form.
    pub price_impact_model: PriceImpactModel,
    /// Maximum cascade rounds $T_{\max}$ (round 0 is the exogenous shock; `1` computes direct loss only, `2` includes 1 endogenous fire-sale spillover round).
    pub max_rounds: usize,
    /// Stopping tolerance on round price-impact vector $\|f^{(t+1)}\|_\infty \le \text{tol}$.
    pub tol: f64,
    /// Fraction $\lambda_{\text{def}} \in [0, 1]$ of remaining illiquid assets liquidated upon bank insolvency.
    pub default_liquidation_fraction: f64,
    /// If `true`, banks only sell when leverage rises above target (asymmetric fire sales);
    /// if `false`, banks symmetrically purchase assets on positive shocks (exact linear GLT).
    pub deleveraging_only: bool,
}

impl Default for FireSaleConfig {
    fn default() -> Self {
        Self {
            liquidation_rule: LiquidationRule::Proportional,
            price_impact_model: PriceImpactModel::Linear,
            max_rounds: 50,
            tol: 1e-12,
            default_liquidation_fraction: 1.0,
            deleveraging_only: true,
        }
    }
}

impl FireSaleConfig {
    /// Validates fire-sale cascade configuration.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] on invalid bounds.
    pub fn validate(&self) -> Result<()> {
        if self.max_rounds == 0 {
            return Err(BanknetError::InvalidParameter {
                name: "max_rounds",
                value: 0.0,
                reason: "max_rounds must be >= 1",
            });
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "tol",
                value: self.tol,
                reason: "tol must be finite and > 0",
            });
        }
        if !self.default_liquidation_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.default_liquidation_fraction)
        {
            return Err(BanknetError::InvalidParameter {
                name: "default_liquidation_fraction",
                value: self.default_liquidation_fraction,
                reason: "default_liquidation_fraction must lie in [0, 1]",
            });
        }
        Ok(())
    }
}

/// Exact single-round analytical Greenwood–Landier–Thesmar (2015, Eqs. 5–10) output.
#[derive(Debug, Clone, PartialEq)]
pub struct GltAnalyticalResult {
    /// Exogenous round-1 shock $f_1 \in \mathbb{R}^K$.
    pub shock: Vec<f64>,
    /// Direct mark-to-market equity changes $\Delta E_1 = A M f_1$ (length $N$).
    pub direct_equity_change: Vec<f64>,
    /// Bank-level net asset purchases $\phi_1 = A B M f_1$ (negative = sales, length $N$).
    pub bank_net_purchases: Vec<f64>,
    /// Aggregate asset-class net flows $\Phi_1 = M^\top \phi_1$ (length $K$).
    pub asset_net_flows: Vec<f64>,
    /// Second-round fire-sale asset return vector $f_2 = L_{\text{imp}} \Phi_1$ (length $K$).
    pub fire_sale_returns: Vec<f64>,
    /// Second-round fire-sale equity spillover $\Delta E_2 = A M f_2$ (length $N$).
    pub spillover_equity_change: Vec<f64>,
    /// Aggregate Vulnerability $AV(f_1) = -\mathbf{1}^\top \Delta E_2 / E_{\text{tot}}$.
    pub aggregate_vulnerability: f64,
    /// Per-bank Indirect Vulnerability $IV_i(f_1) = -\Delta E_{2,i} / E_i$ (length $N$).
    pub indirect_vulnerability: Vec<f64>,
    /// Per-bank Systemicness $S_i(f_1)$ satisfying $\sum_i S_i(f_1) = AV(f_1)$ (length $N$).
    pub bank_systemicness: Vec<f64>,
    /// Per-bank portfolio connectedness $\kappa_i = (M L_{\text{imp}} M^\top A \mathbf{1})_i$ (length $N$).
    pub connectedness: Vec<f64>,
    /// Exact gradient $\nabla_{f_1} AV \in \mathbb{R}^K$ with respect to asset-class shocks.
    pub av_gradient: Vec<f64>,
    /// Spectral radius $\rho(\mathcal{G})$ of the $K \times K$ fire-sale amplification operator $\mathcal{G} = L_{\text{imp}} M^\top A B M$.
    pub amplification_spectral_radius: f64,
}

/// Summary metrics for one round $t$ of a dynamic fire-sale cascade.
#[derive(Debug, Clone, PartialEq)]
pub struct FireSaleRoundSummary {
    /// 0-based round index (`0` = initial exogenous shock, `>= 1` = endogenous fire-sale spillover rounds).
    pub round: usize,
    /// Asset return vector $f^{(t)}$ applied in this round (length $K$).
    pub returns: Vec<f64>,
    /// Total dollar assets liquidated across all banks in this round ($\ge 0$).
    pub total_sales: f64,
    /// Total dollar equity lost by banks in this round.
    pub equity_loss: f64,
    /// Cumulative number of defaulted banks through this round.
    pub cumulative_defaults: usize,
}

/// Result of a multi-round dynamic fire-sale cascade for a single shock scenario.
#[derive(Debug, Clone, PartialEq)]
pub struct FireSaleSingleResult {
    /// Initial exogenous return shock $f^{(0)} \in \mathbb{R}^K$.
    pub initial_shock: Vec<f64>,
    /// Direct round-0 dollar equity loss across all banks.
    pub direct_equity_loss: f64,
    /// Cumulative endogenous fire-sale spillover equity loss (rounds $t \ge 1$).
    pub spillover_equity_loss: f64,
    /// Total cumulative dollar equity loss (direct + spillover).
    pub total_equity_loss: f64,
    /// Dynamic Aggregate Vulnerability: `spillover_equity_loss / E_tot`.
    pub aggregate_vulnerability: f64,
    /// Total system equity fraction lost: `total_equity_loss / E_tot`.
    pub total_equity_loss_fraction: f64,
    /// Spillover amplification multiplier `spillover_equity_loss / direct_equity_loss` (`0.0` if direct loss is zero).
    pub amplification_ratio: f64,
    /// Cumulative asset sales across all rounds and asset classes.
    pub total_asset_sales: f64,
    /// Final surviving bank equity $E_i^{\text{final}} \ge 0$ (length $N$).
    pub final_equity: Vec<f64>,
    /// Per-bank cumulative fractional equity loss $(E_i^{(0)} - E_i^{\text{final}}) / E_i^{(0)}$ (length $N$).
    pub bank_loss_fraction: Vec<f64>,
    /// Per-bank default indicator ($E_i^{\text{final}} \le 0$, length $N$).
    pub defaulted: Vec<bool>,
    /// Total number of bank defaults.
    pub num_defaults: usize,
    /// Number of rounds executed until convergence or `max_rounds`.
    pub rounds_executed: usize,
    /// Per-round trajectory diagnostics.
    pub round_history: Vec<FireSaleRoundSummary>,
}

/// Shock distribution family for multi-scenario fire-sale stress testing.
#[derive(Debug, Clone, PartialEq)]
pub enum ShockDistribution {
    /// Multivariate Normal $\mathcal{N}(\mu, \Sigma)$ parameterized by mean vector and SPD covariance matrix.
    MultivariateNormal {
        /// Mean return shock vector $\mu \in \mathbb{R}^K$.
        mean: Vec<f64>,
        /// Symmetric positive definite covariance matrix $\Sigma \in \mathbb{R}^{K \times K}$.
        covariance: Matrix,
    },
    /// Covariance-matched Multivariate Student-$t_\nu(\mu, \Sigma)$ with $\nu > 2$ degrees of freedom.
    MultivariateStudentT {
        /// Mean return shock vector $\mu \in \mathbb{R}^K$.
        mean: Vec<f64>,
        /// Target covariance matrix $\Sigma \in \mathbb{R}^{K \times K}$ (SPD).
        covariance: Matrix,
        /// Tail degrees of freedom $\nu > 2$.
        df: f64,
    },
    /// Explicit user-supplied batch of $S$ shock vectors (each length $K$).
    ExplicitScenarios(Vec<Vec<f64>>),
}

/// Specification for parallel multi-scenario fire-sale Monte Carlo simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioShockSpec {
    /// Number of shock scenarios $S$ (ignored if `ExplicitScenarios` is used; default `1_000`).
    pub num_scenarios: usize,
    /// Shock distribution or explicit scenario matrix.
    pub distribution: ShockDistribution,
    /// Deterministic 64-bit master seed for per-scenario streams and bootstrap resampling.
    pub master_seed: u64,
    /// Number of worker threads (`None` uses `std::thread::available_parallelism()`).
    pub num_threads: Option<usize>,
    /// Number of nonparametric bootstrap resamples for standard errors and 95% CIs (`0` disables bootstrap).
    pub bootstrap_resamples: usize,
    /// Lower floor clipping generated shock returns to prevent prices below zero (default `-0.95`).
    pub min_return_floor: f64,
}

impl ScenarioShockSpec {
    /// Validates scenario shock specification parameters.
    ///
    /// # Errors
    /// Returns [`BanknetError`] if dimensions, degrees of freedom, or scenario counts are invalid.
    pub fn validate(&self, num_assets: usize) -> Result<()> {
        if !self.min_return_floor.is_finite()
            || self.min_return_floor < -1.0
            || self.min_return_floor >= 0.0
        {
            return Err(BanknetError::InvalidParameter {
                name: "min_return_floor",
                value: self.min_return_floor,
                reason: "min_return_floor must lie in [-1.0, 0.0)",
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
        match &self.distribution {
            ShockDistribution::MultivariateNormal { mean, covariance } => {
                if self.num_scenarios == 0 {
                    return Err(BanknetError::InvalidParameter {
                        name: "num_scenarios",
                        value: 0.0,
                        reason: "num_scenarios must be >= 1",
                    });
                }
                if mean.len() != num_assets {
                    return Err(BanknetError::DimensionMismatch {
                        expected: format!("mean length {num_assets}"),
                        actual: format!("{}", mean.len()),
                    });
                }
                if covariance.nrows() != num_assets || covariance.ncols() != num_assets {
                    return Err(BanknetError::DimensionMismatch {
                        expected: format!("covariance {num_assets} x {num_assets}"),
                        actual: format!("{} x {}", covariance.nrows(), covariance.ncols()),
                    });
                }
                validate_finite_slice(mean, "ScenarioShockSpec::mean")?;
            }
            ShockDistribution::MultivariateStudentT {
                mean,
                covariance,
                df,
            } => {
                if self.num_scenarios == 0 {
                    return Err(BanknetError::InvalidParameter {
                        name: "num_scenarios",
                        value: 0.0,
                        reason: "num_scenarios must be >= 1",
                    });
                }
                if !df.is_finite() || *df <= 2.0 {
                    return Err(BanknetError::InvalidParameter {
                        name: "df",
                        value: *df,
                        reason: "Student-t degrees of freedom must be finite and > 2 for finite variance",
                    });
                }
                if mean.len() != num_assets {
                    return Err(BanknetError::DimensionMismatch {
                        expected: format!("mean length {num_assets}"),
                        actual: format!("{}", mean.len()),
                    });
                }
                if covariance.nrows() != num_assets || covariance.ncols() != num_assets {
                    return Err(BanknetError::DimensionMismatch {
                        expected: format!("covariance {num_assets} x {num_assets}"),
                        actual: format!("{} x {}", covariance.nrows(), covariance.ncols()),
                    });
                }
                validate_finite_slice(mean, "ScenarioShockSpec::mean")?;
            }
            ShockDistribution::ExplicitScenarios(scenarios) => {
                if scenarios.is_empty() {
                    return Err(BanknetError::EmptyInput {
                        context: "ScenarioShockSpec::ExplicitScenarios",
                    });
                }
                for (idx, s) in scenarios.iter().enumerate() {
                    if s.len() != num_assets {
                        return Err(BanknetError::DimensionMismatch {
                            expected: format!("scenario {idx} length {num_assets}"),
                            actual: format!("{}", s.len()),
                        });
                    }
                    validate_finite_slice(s, "ScenarioShockSpec::ExplicitScenarios")?;
                }
            }
        }
        Ok(())
    }
}

/// Nonparametric bootstrap uncertainty summary for a scalar risk statistic.
#[derive(Debug, Clone, PartialEq)]
pub struct BootstrapInterval {
    /// Point estimate on the full scenario sample.
    pub estimate: f64,
    /// Bootstrap standard error ($B - 1$ DOF).
    pub std_error: f64,
    /// Lower 2.5% percentile confidence bound.
    pub ci95_lower: f64,
    /// Upper 97.5% percentile confidence bound.
    pub ci95_upper: f64,
}

/// Cross-scenario distributional risk summary (exact Welford DOF-corrected moments + Type 7 VaR + coherent ES).
#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioMetricStats {
    /// Number of scenarios $S$.
    pub count: usize,
    /// Sample mean across scenarios.
    pub mean: f64,
    /// Sample standard deviation with $S - 1$ Bessel DOF correction (`None` if $S < 2$).
    pub sample_std: Option<f64>,
    /// Adjusted Fisher–Pearson sample skewness $G_1$ (`None` if $S < 3$ or zero variance).
    pub skewness: Option<f64>,
    /// Unbiased sample excess kurtosis $G_2$ (`None` if $S < 4$ or zero variance).
    pub excess_kurtosis: Option<f64>,
    /// Minimum observed value.
    pub min: f64,
    /// Empirical median (50th percentile, Hyndman–Fan Type 7).
    pub median: f64,
    /// 90% Value-at-Risk (Type 7 quantile).
    pub var_90: f64,
    /// 95% Value-at-Risk (Type 7 quantile).
    pub var_95: f64,
    /// 99% Value-at-Risk (Type 7 quantile).
    pub var_99: f64,
    /// Coherent 95% Expected Shortfall (CVaR).
    pub es_95: f64,
    /// Coherent 99% Expected Shortfall (CVaR).
    pub es_99: f64,
    /// Maximum observed value.
    pub max: f64,
    /// Optional bootstrap SE and 95% CI for the mean.
    pub bootstrap_mean: Option<BootstrapInterval>,
    /// Optional bootstrap SE and 95% CI for 95% VaR.
    pub bootstrap_var_95: Option<BootstrapInterval>,
    /// Optional bootstrap SE and 95% CI for 95% Expected Shortfall.
    pub bootstrap_es_95: Option<BootstrapInterval>,
}

/// Output of multi-core Monte Carlo fire-sale stress testing across $S$ shock scenarios.
#[derive(Debug, Clone, PartialEq)]
pub struct FireSaleBatchResult {
    /// Total scenarios evaluated $S$.
    pub num_scenarios: usize,
    /// Worker threads used via `std::thread::scope`.
    pub threads_used: usize,
    /// Summary statistics of dynamic Aggregate Vulnerability $AV^{(s)}$ across scenarios.
    pub aggregate_vulnerability: ScenarioMetricStats,
    /// Summary statistics of total equity loss fraction across scenarios.
    pub total_equity_loss_fraction: ScenarioMetricStats,
    /// Summary statistics of bank default counts across scenarios.
    pub default_counts: ScenarioMetricStats,
    /// Summary statistics of spillover amplification ratios across scenarios.
    pub amplification_ratio: ScenarioMetricStats,
    /// Per-bank mean fractional equity loss across scenarios (length $N$).
    pub bank_mean_loss_fraction: Vec<f64>,
    /// Per-bank empirical default probability $\Pr(E_i^{\text{final}} \le 0)$ across scenarios (length $N$).
    pub bank_default_probability: Vec<f64>,
    /// Per-scenario Aggregate Vulnerability vector in deterministic scenario index order (length $S$).
    pub scenario_av: Vec<f64>,
}

/// Computes the exact single-round analytical Greenwood–Landier–Thesmar (2015) decomposition
/// ($AV$, $IV_i$, $S_i$, $\kappa_i$, $\nabla_{f_1} AV$, and $\rho(\mathcal{G})$).
///
/// # Errors
/// Returns [`BanknetError`] if `shock.len() != portfolio.num_assets()` or contains non-finite values.
pub fn run_firesale_linear_glt(
    portfolio: &BankPortfolio,
    shock: &[f64],
) -> Result<GltAnalyticalResult> {
    let n = portfolio.num_banks();
    let k = portfolio.num_assets();
    if shock.len() != k {
        return Err(BanknetError::DimensionMismatch {
            expected: format!("shock length {k}"),
            actual: format!("{}", shock.len()),
        });
    }
    validate_finite_slice(shock, "run_firesale_linear_glt::shock")?;

    let b = portfolio.debt_to_equity();
    let e_tot = neumaier_sum(&portfolio.equity);
    let m_data = portfolio.portfolio_weights.as_slice();

    // r_1 = M f_1, Delta E_1 = A r_1, phi_1 = A B r_1
    let mut direct_equity_change = Vec::with_capacity(n);
    let mut bank_net_purchases = Vec::with_capacity(n);
    for i in 0..n {
        let row = &m_data[i * k..(i + 1) * k];
        let r1_i = dot_compensated_same_len(row, shock);
        let ai = portfolio.total_assets[i];
        direct_equity_change.push(ai * r1_i);
        bank_net_purchases.push(ai * b[i] * r1_i);
    }

    // Phi_1 = M^T phi_1, f_2 = L_imp Phi_1
    let asset_net_flows = portfolio
        .portfolio_weights
        .matvec_transpose(&bank_net_purchases)?;
    let fire_sale_returns: Vec<f64> = portfolio
        .price_impact
        .iter()
        .zip(asset_net_flows.iter())
        .map(|(&ell, &flow)| ell * flow)
        .collect();

    // Delta E_2 = A M f_2
    let mut spillover_equity_change = Vec::with_capacity(n);
    let mut indirect_vulnerability = Vec::with_capacity(n);
    for i in 0..n {
        let row = &m_data[i * k..(i + 1) * k];
        let r2_i = dot_compensated_same_len(row, &fire_sale_returns);
        let de2_i = portfolio.total_assets[i] * r2_i;
        spillover_equity_change.push(de2_i);
        indirect_vulnerability.push(-de2_i / portfolio.equity[i]);
    }
    let aggregate_vulnerability = -neumaier_sum(&spillover_equity_change) / e_tot;

    // Connectedness kappa = M L_imp M^T A 1_N
    let mta_1 = portfolio
        .portfolio_weights
        .matvec_transpose(&portfolio.total_assets)?;
    let l_mta_1: Vec<f64> = portfolio
        .price_impact
        .iter()
        .zip(mta_1.iter())
        .map(|(&ell, &w)| ell * w)
        .collect();
    let connectedness = portfolio.portfolio_weights.matvec(&l_mta_1)?;

    // Bank systemicness S_i = -phi_{1,i} * kappa_i / E_tot, summing identically to AV
    let bank_systemicness: Vec<f64> = bank_net_purchases
        .iter()
        .zip(connectedness.iter())
        .map(|(&phi_i, &kap_i)| -(phi_i * kap_i) / e_tot)
        .collect();

    // Gradient grad_{f_1} AV = -(1 / E_tot) M^T (A * B * kappa)
    let ab_kappa: Vec<f64> = (0..n)
        .map(|i| portfolio.total_assets[i] * b[i] * connectedness[i])
        .collect();
    let raw_grad = portfolio.portfolio_weights.matvec_transpose(&ab_kappa)?;
    let av_gradient: Vec<f64> = raw_grad.into_iter().map(|g| -g / e_tot).collect();

    // Exact spectral radius of G = L_imp M^T A B M via symmetric similarity
    // S = L_imp^{1/2} M^T A B M L_imp^{1/2} (symmetric PSD, identical nonzero spectrum).
    let sqrt_l: Vec<f64> = portfolio.price_impact.iter().map(|&l| l.sqrt()).collect();
    let ab: Vec<f64> = (0..n).map(|i| portfolio.total_assets[i] * b[i]).collect();
    let mut s_sym = Matrix::zeros(k, k);
    let s_data = s_sym.as_mut_slice();
    for p in 0..k {
        for q in p..k {
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for i in 0..n {
                let row = &m_data[i * k..(i + 1) * k];
                neumaier_step(&mut sum, &mut comp, ab[i] * row[p] * row[q]);
            }
            let val = sqrt_l[p] * (sum + comp) * sqrt_l[q];
            s_data[p * k + q] = val;
            s_data[q * k + p] = val;
        }
    }
    let amplification_spectral_radius = if s_sym.max_abs() == 0.0 {
        0.0
    } else {
        let eig = jacobi_eigen_symmetric(&s_sym, 1e-13, 200)?;
        eig.eigenvalues[0].max(0.0)
    };

    Ok(GltAnalyticalResult {
        shock: shock.to_vec(),
        direct_equity_change,
        bank_net_purchases,
        asset_net_flows,
        fire_sale_returns,
        spillover_equity_change,
        aggregate_vulnerability,
        indirect_vulnerability,
        bank_systemicness,
        connectedness,
        av_gradient,
        amplification_spectral_radius,
    })
}

/// Precomputed immutable portfolio state shared across threads for zero-allocation cascades.
struct FireSaleBase {
    init_holdings: Vec<f64>,
    init_debt: Vec<f64>,
    b_target: Vec<f64>,
    inv_equity: Vec<f64>,
    e_tot: f64,
    pecking_order: Vec<usize>,
}

impl FireSaleBase {
    fn from_portfolio(portfolio: &BankPortfolio) -> Self {
        let n = portfolio.num_banks();
        let k = portfolio.num_assets();
        let e_tot = neumaier_sum(&portfolio.equity);
        let m_data = portfolio.portfolio_weights.as_slice();
        let mut init_holdings = vec![0.0_f64; n * k];
        let mut init_debt = vec![0.0_f64; n];
        let mut b_target = vec![0.0_f64; n];
        let mut inv_equity = vec![0.0_f64; n];
        for i in 0..n {
            let ai = portfolio.total_assets[i];
            let ei = portfolio.equity[i];
            let di = (ai - ei).max(0.0);
            init_debt[i] = di;
            inv_equity[i] = 1.0 / ei;
            b_target[i] = di * inv_equity[i];
            let off = i * k;
            let row = &m_data[off..off + k];
            for c in 0..k {
                init_holdings[off + c] = ai * row[c];
            }
        }
        Self {
            init_holdings,
            init_debt,
            b_target,
            inv_equity,
            e_tot,
            pecking_order: sorted_pecking_order(&portfolio.price_impact),
        }
    }
}

/// Thread-local reusable workspace eliminating all inner-loop allocations across scenarios & rounds.
struct FireSaleWorkspace {
    holdings: Vec<f64>,
    debt: Vec<f64>,
    equity: Vec<f64>,
    active: Vec<bool>,
    defaulted: Vec<bool>,
    f_curr: Vec<f64>,
    f_next: Vec<f64>,
    x_tilde: Vec<f64>,
    phi_k: Vec<f64>,
    phi_k_comp: Vec<f64>,
    z_scratch: Vec<f64>,
    shock_buf: Vec<f64>,
}

impl FireSaleWorkspace {
    fn new(n: usize, k: usize) -> Self {
        Self {
            holdings: vec![0.0_f64; n * k],
            debt: vec![0.0_f64; n],
            equity: vec![0.0_f64; n],
            active: vec![true; n],
            defaulted: vec![false; n],
            f_curr: vec![0.0_f64; k],
            f_next: vec![0.0_f64; k],
            x_tilde: vec![0.0_f64; k],
            phi_k: vec![0.0_f64; k],
            phi_k_comp: vec![0.0_f64; k],
            z_scratch: vec![0.0_f64; k],
            shock_buf: vec![0.0_f64; k],
        }
    }
}

/// Scalar summary returned by the zero-allocation cascade kernel.
struct CascadeScalars {
    direct_equity_loss: f64,
    spillover_equity_loss: f64,
    total_equity_loss: f64,
    aggregate_vulnerability: f64,
    total_equity_loss_fraction: f64,
    amplification_ratio: f64,
    total_asset_sales: f64,
    num_defaults: usize,
    rounds_executed: usize,
}

/// Specialized register-resident zero-allocation dynamic cascade kernel for `k == 3`
/// and `LiquidationRule::Proportional` (eliminating `x_tilde`, `active`, `defaulted`, and
/// `round_sales` memory traffic during Monte Carlo runs).
#[inline]
fn run_firesale_workspace_k3_prop(
    portfolio: &BankPortfolio,
    base: &FireSaleBase,
    shock: &[f64],
    config: &FireSaleConfig,
    ws: &mut FireSaleWorkspace,
) -> CascadeScalars {
    let n = portfolio.num_banks();
    let lam_def = config.default_liquidation_fraction;
    let del_only = config.deleveraging_only;
    let is_linear = matches!(config.price_impact_model, PriceImpactModel::Linear);
    let ell0 = portfolio.price_impact[0];
    let ell1 = portfolio.price_impact[1];
    let ell2 = portfolio.price_impact[2];

    ws.holdings.copy_from_slice(&base.init_holdings);
    ws.debt.copy_from_slice(&base.init_debt);
    ws.equity.copy_from_slice(&portfolio.equity);

    let mut f0 = shock[0];
    let mut f1 = shock[1];
    let mut f2 = shock[2];

    let mut direct_equity_loss = 0.0_f64;
    let mut spillover_equity_loss = 0.0_f64;
    let mut cum_defaults = 0usize;
    let mut rounds_executed = 0usize;

    let (h_rows, _) = ws.holdings.as_chunks_mut::<3>();
    let debt = &mut ws.debt[..n];
    let equity = &mut ws.equity[..n];
    let b_target = &base.b_target[..n];

    for round in 0..config.max_rounds {
        rounds_executed = round + 1;
        let op0 = 1.0 + f0;
        let op1 = 1.0 + f1;
        let op2 = 1.0 + f2;

        let mut phi0 = 0.0_f64;
        let mut phi1 = 0.0_f64;
        let mut phi2 = 0.0_f64;
        let mut c0 = 0.0_f64;
        let mut c1 = 0.0_f64;
        let mut c2 = 0.0_f64;
        let mut round_eq_loss = 0.0_f64;
        let mut round_eq_comp = 0.0_f64;

        if del_only && f0 <= 0.0 && f1 <= 0.0 && f2 <= 0.0 {
            // Same-sign fast path: all flows <= 0 and all equity losses >= 0 (zero cancellation).
            for i in 0..n {
                let ei = equity[i];
                if ei <= 0.0 {
                    continue;
                }
                let h = &mut h_rows[i];
                let h0 = h[0];
                let h1 = h[1];
                let h2 = h[2];
                let de_i = (h0 * f0 + h1 * f1) + h2 * f2;
                let xt0 = (h0 * op0).max(0.0);
                let xt1 = (h1 * op1).max(0.0);
                let xt2 = (h2 * op2).max(0.0);
                let illiquid_i = (xt0 + xt1) + xt2;
                let e_tilde = ei + de_i;

                if e_tilde <= 0.0 {
                    round_eq_loss += ei;
                    phi0 -= lam_def * xt0;
                    phi1 -= lam_def * xt1;
                    phi2 -= lam_def * xt2;
                    h[0] = 0.0;
                    h[1] = 0.0;
                    h[2] = 0.0;
                    equity[i] = 0.0;
                    debt[i] = 0.0;
                    cum_defaults += 1;
                } else {
                    round_eq_loss -= de_i;
                    let di = debt[i];
                    let raw_s = di - b_target[i] * e_tilde;
                    let s_i = if illiquid_i <= 0.0 {
                        0.0
                    } else {
                        raw_s.max(0.0).min(illiquid_i)
                    };
                    if s_i > 0.0 {
                        let scale = -s_i / illiquid_i;
                        let fl0 = scale * xt0;
                        let fl1 = scale * xt1;
                        let fl2 = scale * xt2;
                        phi0 += fl0;
                        phi1 += fl1;
                        phi2 += fl2;
                        h[0] = (xt0 + fl0).max(0.0);
                        h[1] = (xt1 + fl1).max(0.0);
                        h[2] = (xt2 + fl2).max(0.0);
                    } else {
                        h[0] = xt0;
                        h[1] = xt1;
                        h[2] = xt2;
                    }
                    debt[i] = (di - s_i).max(0.0);
                    equity[i] = e_tilde;
                }
            }
        } else if del_only {
            // Exogenous round may have mixed-sign shocks; flows are still strictly <= 0.
            for i in 0..n {
                let ei = equity[i];
                if ei <= 0.0 {
                    continue;
                }
                let h = &mut h_rows[i];
                let h0 = h[0];
                let h1 = h[1];
                let h2 = h[2];
                let de_i = (h0 * f0 + h1 * f1) + h2 * f2;
                let xt0 = (h0 * op0).max(0.0);
                let xt1 = (h1 * op1).max(0.0);
                let xt2 = (h2 * op2).max(0.0);
                let illiquid_i = (xt0 + xt1) + xt2;
                let e_tilde = ei + de_i;

                if e_tilde <= 0.0 {
                    neumaier_step(&mut round_eq_loss, &mut round_eq_comp, ei);
                    phi0 -= lam_def * xt0;
                    phi1 -= lam_def * xt1;
                    phi2 -= lam_def * xt2;
                    h[0] = 0.0;
                    h[1] = 0.0;
                    h[2] = 0.0;
                    equity[i] = 0.0;
                    debt[i] = 0.0;
                    cum_defaults += 1;
                } else {
                    neumaier_step(&mut round_eq_loss, &mut round_eq_comp, -de_i);
                    let di = debt[i];
                    let raw_s = di - b_target[i] * e_tilde;
                    let s_i = if illiquid_i <= 0.0 {
                        0.0
                    } else {
                        raw_s.max(0.0).min(illiquid_i)
                    };
                    if s_i > 0.0 {
                        let scale = -s_i / illiquid_i;
                        let fl0 = scale * xt0;
                        let fl1 = scale * xt1;
                        let fl2 = scale * xt2;
                        phi0 += fl0;
                        phi1 += fl1;
                        phi2 += fl2;
                        h[0] = (xt0 + fl0).max(0.0);
                        h[1] = (xt1 + fl1).max(0.0);
                        h[2] = (xt2 + fl2).max(0.0);
                    } else {
                        h[0] = xt0;
                        h[1] = xt1;
                        h[2] = xt2;
                    }
                    debt[i] = (di - s_i).max(0.0);
                    equity[i] = e_tilde;
                }
            }
        } else {
            for i in 0..n {
                let ei = equity[i];
                if ei <= 0.0 {
                    continue;
                }
                let h = &mut h_rows[i];
                let h0 = h[0];
                let h1 = h[1];
                let h2 = h[2];
                let de_i = (h0 * f0 + h1 * f1) + h2 * f2;
                let xt0 = (h0 * op0).max(0.0);
                let xt1 = (h1 * op1).max(0.0);
                let xt2 = (h2 * op2).max(0.0);
                let illiquid_i = (xt0 + xt1) + xt2;
                let e_tilde = ei + de_i;

                if e_tilde <= 0.0 {
                    neumaier_step(&mut round_eq_loss, &mut round_eq_comp, ei);
                    neumaier_step(&mut phi0, &mut c0, -lam_def * xt0);
                    neumaier_step(&mut phi1, &mut c1, -lam_def * xt1);
                    neumaier_step(&mut phi2, &mut c2, -lam_def * xt2);
                    h[0] = 0.0;
                    h[1] = 0.0;
                    h[2] = 0.0;
                    equity[i] = 0.0;
                    debt[i] = 0.0;
                    cum_defaults += 1;
                } else {
                    neumaier_step(&mut round_eq_loss, &mut round_eq_comp, -de_i);
                    let di = debt[i];
                    let raw_s = di - b_target[i] * e_tilde;
                    let s_i = if illiquid_i <= 0.0 {
                        0.0
                    } else {
                        raw_s.min(illiquid_i)
                    };
                    if s_i != 0.0 {
                        let scale = -s_i / illiquid_i;
                        let fl0 = scale * xt0;
                        let fl1 = scale * xt1;
                        let fl2 = scale * xt2;
                        neumaier_step(&mut phi0, &mut c0, fl0);
                        neumaier_step(&mut phi1, &mut c1, fl1);
                        neumaier_step(&mut phi2, &mut c2, fl2);
                        h[0] = (xt0 + fl0).max(0.0);
                        h[1] = (xt1 + fl1).max(0.0);
                        h[2] = (xt2 + fl2).max(0.0);
                    } else {
                        h[0] = xt0;
                        h[1] = xt1;
                        h[2] = xt2;
                    }
                    debt[i] = (di - s_i).max(0.0);
                    equity[i] = e_tilde;
                }
            }
        }

        let r_eq_loss = round_eq_loss + round_eq_comp;
        if round == 0 {
            direct_equity_loss = r_eq_loss;
        } else {
            spillover_equity_loss += r_eq_loss;
        }

        let p0 = phi0 + c0;
        let p1 = phi1 + c1;
        let p2 = phi2 + c2;
        if is_linear {
            f0 = (ell0 * p0).max(-1.0);
            f1 = (ell1 * p1).max(-1.0);
            f2 = (ell2 * p2).max(-1.0);
        } else {
            f0 = (ell0 * p0).exp_m1();
            f1 = (ell1 * p1).exp_m1();
            f2 = (ell2 * p2).exp_m1();
        }
        let max_f = f0.abs().max(f1.abs()).max(f2.abs());
        if max_f <= config.tol {
            break;
        }
    }

    let total_equity_loss = direct_equity_loss + spillover_equity_loss;
    let aggregate_vulnerability = spillover_equity_loss / base.e_tot;
    let total_equity_loss_fraction = total_equity_loss / base.e_tot;
    let amplification_ratio = if direct_equity_loss.abs() > 1e-15 {
        spillover_equity_loss / direct_equity_loss
    } else {
        0.0
    };

    CascadeScalars {
        direct_equity_loss,
        spillover_equity_loss,
        total_equity_loss,
        aggregate_vulnerability,
        total_equity_loss_fraction,
        amplification_ratio,
        total_asset_sales: 0.0,
        num_defaults: cum_defaults,
        rounds_executed,
    }
}

/// Zero-allocation dynamic fire-sale cascade kernel operating directly on `ws`.
/// After return, `ws.equity` holds final bank equities and `ws.defaulted` holds default flags.
fn run_firesale_workspace(
    portfolio: &BankPortfolio,
    base: &FireSaleBase,
    shock: &[f64],
    config: &FireSaleConfig,
    ws: &mut FireSaleWorkspace,
    mut round_history: Option<&mut Vec<FireSaleRoundSummary>>,
) -> CascadeScalars {
    let n = portfolio.num_banks();
    let k = portfolio.num_assets();

    ws.holdings.copy_from_slice(&base.init_holdings);
    ws.debt.copy_from_slice(&base.init_debt);
    ws.equity.copy_from_slice(&portfolio.equity);
    ws.active.fill(true);
    ws.defaulted.fill(false);
    ws.f_curr.copy_from_slice(shock);

    let mut direct_equity_loss = 0.0_f64;
    let mut spillover_equity_loss = 0.0_f64;
    let mut total_asset_sales = 0.0_f64;
    let mut cum_defaults = 0usize;
    let mut rounds_executed = 0usize;

    for round in 0..config.max_rounds {
        rounds_executed = round + 1;
        ws.phi_k.fill(0.0);
        ws.phi_k_comp.fill(0.0);
        let mut round_sales = 0.0_f64;
        let mut round_sales_comp = 0.0_f64;
        let mut round_eq_loss = 0.0_f64;
        let mut round_eq_comp = 0.0_f64;

        for i in 0..n {
            if !ws.active[i] {
                continue;
            }
            let off = i * k;
            let row_h = &ws.holdings[off..off + k];
            let de_i = dot_compensated_same_len(row_h, &ws.f_curr);
            let mut illiquid_sum = 0.0_f64;
            let mut illiquid_comp = 0.0_f64;
            for c in 0..k {
                let xt = (row_h[c] * (1.0 + ws.f_curr[c])).max(0.0);
                ws.x_tilde[c] = xt;
                neumaier_step(&mut illiquid_sum, &mut illiquid_comp, xt);
            }
            let illiquid_i = illiquid_sum + illiquid_comp;
            let e_tilde = ws.equity[i] + de_i;

            if e_tilde <= 0.0 {
                // Case A: Bank defaults and liquidates lambda_def of remaining illiquid assets
                neumaier_step(&mut round_eq_loss, &mut round_eq_comp, ws.equity[i]);

                let lam_def = config.default_liquidation_fraction;
                let sold_i = lam_def * illiquid_i;
                neumaier_step(&mut round_sales, &mut round_sales_comp, sold_i);

                for c in 0..k {
                    let flow = -lam_def * ws.x_tilde[c];
                    neumaier_step(&mut ws.phi_k[c], &mut ws.phi_k_comp[c], flow);
                    ws.holdings[off + c] = 0.0;
                }
                ws.equity[i] = 0.0;
                ws.debt[i] = 0.0;
                ws.active[i] = false;
                ws.defaulted[i] = true;
                cum_defaults += 1;
            } else {
                // Case B: Solvent bank restores target leverage b_target[i]
                neumaier_step(&mut round_eq_loss, &mut round_eq_comp, -de_i);

                let raw_s = ws.debt[i] - base.b_target[i] * e_tilde;
                let s_i = if illiquid_i <= 0.0 {
                    // No illiquid holdings remain to sell or rebalance against
                    0.0
                } else if config.deleveraging_only {
                    raw_s.max(0.0).min(illiquid_i)
                } else {
                    raw_s.min(illiquid_i)
                };

                if s_i.abs() > 0.0 && illiquid_i > 0.0 {
                    match config.liquidation_rule {
                        LiquidationRule::Proportional => {
                            let inv_ill = 1.0 / illiquid_i;
                            for c in 0..k {
                                let flow = -s_i * (ws.x_tilde[c] * inv_ill);
                                neumaier_step(&mut ws.phi_k[c], &mut ws.phi_k_comp[c], flow);
                                ws.holdings[off + c] = (ws.x_tilde[c] + flow).max(0.0);
                            }
                        }
                        LiquidationRule::LiquidityPeckingOrder => {
                            if s_i > 0.0 {
                                let mut rem = s_i;
                                for &c in &base.pecking_order {
                                    let sell = rem.min(ws.x_tilde[c]);
                                    rem -= sell;
                                    let flow = -sell;
                                    neumaier_step(&mut ws.phi_k[c], &mut ws.phi_k_comp[c], flow);
                                    ws.holdings[off + c] = (ws.x_tilde[c] - sell).max(0.0);
                                }
                            } else {
                                // Symmetric buying when s_i < 0: allocate proportionally
                                let inv_ill = 1.0 / illiquid_i;
                                for c in 0..k {
                                    let flow = -s_i * (ws.x_tilde[c] * inv_ill);
                                    neumaier_step(&mut ws.phi_k[c], &mut ws.phi_k_comp[c], flow);
                                    ws.holdings[off + c] = (ws.x_tilde[c] + flow).max(0.0);
                                }
                            }
                        }
                    }
                    neumaier_step(&mut round_sales, &mut round_sales_comp, s_i.max(0.0));
                } else {
                    ws.holdings[off..off + k].copy_from_slice(&ws.x_tilde);
                }

                ws.debt[i] = (ws.debt[i] - s_i).max(0.0);
                ws.equity[i] = e_tilde;
            }
        }

        let r_sales = round_sales + round_sales_comp;
        let r_eq_loss = round_eq_loss + round_eq_comp;
        if round == 0 {
            direct_equity_loss = r_eq_loss;
        } else {
            spillover_equity_loss += r_eq_loss;
        }
        total_asset_sales += r_sales;

        if let Some(ref mut hist) = round_history {
            hist.push(FireSaleRoundSummary {
                round,
                returns: ws.f_curr.clone(),
                total_sales: r_sales,
                equity_loss: r_eq_loss,
                cumulative_defaults: cum_defaults,
            });
        }

        // Next-round price impact (zero allocation: writes into ws.f_next and swaps)
        let mut max_f_next = 0.0_f64;
        for c in 0..k {
            let flow = ws.phi_k[c] + ws.phi_k_comp[c];
            let ell = portfolio.price_impact[c];
            let ret = match config.price_impact_model {
                PriceImpactModel::Linear => (ell * flow).max(-1.0),
                // exp_m1 prevents catastrophic cancellation for small |ell * flow|
                PriceImpactModel::Exponential => (ell * flow).exp_m1(),
            };
            ws.f_next[c] = ret;
            if ret.abs() > max_f_next {
                max_f_next = ret.abs();
            }
        }

        if max_f_next <= config.tol {
            break;
        }
        std::mem::swap(&mut ws.f_curr, &mut ws.f_next);
    }

    let total_equity_loss = direct_equity_loss + spillover_equity_loss;
    let aggregate_vulnerability = spillover_equity_loss / base.e_tot;
    let total_equity_loss_fraction = total_equity_loss / base.e_tot;
    let amplification_ratio = if direct_equity_loss.abs() > 1e-15 {
        spillover_equity_loss / direct_equity_loss
    } else {
        0.0
    };

    CascadeScalars {
        direct_equity_loss,
        spillover_equity_loss,
        total_equity_loss,
        aggregate_vulnerability,
        total_equity_loss_fraction,
        amplification_ratio,
        total_asset_sales,
        num_defaults: cum_defaults,
        rounds_executed,
    }
}

fn sorted_pecking_order(price_impact: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..price_impact.len()).collect();
    order.sort_by(|&a, &b| {
        price_impact[a]
            .partial_cmp(&price_impact[b])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    order
}

/// Runs a multi-round dynamic leverage-targeting fire-sale cascade for a single shock vector $f^{(0)}$.
///
/// # Errors
/// Returns [`BanknetError`] on invalid config, shock dimension mismatch, or shock entry $< -1.0$.
pub fn run_firesale_single(
    portfolio: &BankPortfolio,
    shock: &[f64],
    config: &FireSaleConfig,
) -> Result<FireSaleSingleResult> {
    config.validate()?;
    if shock.len() != portfolio.num_assets() {
        return Err(BanknetError::DimensionMismatch {
            expected: format!("shock length {}", portfolio.num_assets()),
            actual: format!("{}", shock.len()),
        });
    }
    validate_finite_slice(shock, "run_firesale_single::shock")?;
    for &r in shock {
        if r < -1.0 {
            return Err(BanknetError::InvalidParameter {
                name: "shock",
                value: r,
                reason: "asset return shock cannot be less than -1.0 (-100%)",
            });
        }
    }
    let n = portfolio.num_banks();
    let k = portfolio.num_assets();
    let base = FireSaleBase::from_portfolio(portfolio);
    let mut ws = FireSaleWorkspace::new(n, k);
    let mut round_history = Vec::with_capacity(config.max_rounds.min(64));
    let sc = run_firesale_workspace(
        portfolio,
        &base,
        shock,
        config,
        &mut ws,
        Some(&mut round_history),
    );
    let bank_loss_fraction: Vec<f64> = (0..n)
        .map(|i| (portfolio.equity[i] - ws.equity[i]) * base.inv_equity[i])
        .collect();

    Ok(FireSaleSingleResult {
        initial_shock: shock.to_vec(),
        direct_equity_loss: sc.direct_equity_loss,
        spillover_equity_loss: sc.spillover_equity_loss,
        total_equity_loss: sc.total_equity_loss,
        aggregate_vulnerability: sc.aggregate_vulnerability,
        total_equity_loss_fraction: sc.total_equity_loss_fraction,
        amplification_ratio: sc.amplification_ratio,
        total_asset_sales: sc.total_asset_sales,
        final_equity: ws.equity,
        bank_loss_fraction,
        defaulted: ws.defaulted,
        num_defaults: sc.num_defaults,
        rounds_executed: sc.rounds_executed,
        round_history,
    })
}

fn summarize_scenario_metric(
    values: &[f64],
    bootstrap_resamples: usize,
    seed: u64,
    stream_tag: u64,
) -> Result<ScenarioMetricStats> {
    let s = values.len();
    let welford = WelfordStats::from_slice(values)?;
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let mean = welford.mean().unwrap_or(0.0);
    let min = welford.min().unwrap_or(0.0);
    let max = welford.max().unwrap_or(0.0);
    let median = quantile_type7_sorted(&sorted, 0.50)?;
    let var_90 = quantile_type7_sorted(&sorted, 0.90)?;
    let var_95 = quantile_type7_sorted(&sorted, 0.95)?;
    let var_99 = quantile_type7_sorted(&sorted, 0.99)?;
    let es_95 = expected_shortfall_sorted(&sorted, 0.95)?;
    let es_99 = expected_shortfall_sorted(&sorted, 0.99)?;

    let (bootstrap_mean, bootstrap_var_95, bootstrap_es_95) = if bootstrap_resamples >= 2 && s >= 2
    {
        let mut rng = Xoshiro256PlusPlus::from_stream(seed, stream_tag);
        let mut b_means = Vec::with_capacity(bootstrap_resamples);
        let mut b_var95 = Vec::with_capacity(bootstrap_resamples);
        let mut b_es95 = Vec::with_capacity(bootstrap_resamples);
        let mut resample = vec![0.0_f64; s];
        let inv_s = 1.0 / (s as f64);
        // O(S) quickselect partition at 95% quantile lower index + sort only the 5% upper tail
        // yields bit-for-bit identical VaR_95 and ES_95 to sorting the entire slice.
        let tail_lo = ((0.95 * ((s - 1) as f64)).floor() as usize).min(s - 1);

        for _ in 0..bootstrap_resamples {
            for slot in &mut resample {
                let idx = rng.next_usize_bounded_unchecked(s);
                *slot = values[idx];
            }
            b_means.push(neumaier_sum(&resample) * inv_s);
            let (_, _, right) = resample.select_nth_unstable_by(tail_lo, f64::total_cmp);
            right.sort_by(f64::total_cmp);
            b_var95.push(quantile_type7_sorted(&resample, 0.95)?);
            b_es95.push(expected_shortfall_sorted(&resample, 0.95)?);
        }

        (
            Some(build_bootstrap_interval(mean, &mut b_means)?),
            Some(build_bootstrap_interval(var_95, &mut b_var95)?),
            Some(build_bootstrap_interval(es_95, &mut b_es95)?),
        )
    } else {
        (None, None, None)
    };

    Ok(ScenarioMetricStats {
        count: s,
        mean,
        sample_std: welford.sample_std(),
        skewness: welford.sample_skewness(),
        excess_kurtosis: welford.sample_excess_kurtosis(),
        min,
        median,
        var_90,
        var_95,
        var_99,
        es_95,
        es_99,
        max,
        bootstrap_mean,
        bootstrap_var_95,
        bootstrap_es_95,
    })
}

fn build_bootstrap_interval(estimate: f64, boot_vals: &mut [f64]) -> Result<BootstrapInterval> {
    let stats = WelfordStats::from_slice(boot_vals)?;
    boot_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let ci95_lower = quantile_type7_sorted(boot_vals, 0.025)?;
    let ci95_upper = quantile_type7_sorted(boot_vals, 0.975)?;
    Ok(BootstrapInterval {
        estimate,
        std_error: stats.sample_std().unwrap_or(0.0),
        ci95_lower,
        ci95_upper,
    })
}

struct ScenarioChunkOutput {
    records: Vec<(usize, f64, f64, f64, f64)>,
    bank_loss_sum: Vec<f64>,
    bank_default_count: Vec<usize>,
}

/// Evaluates $S$ correlated fire-sale shock scenarios in parallel using `std::thread::scope`,
/// returning exact Welford moments, Type 7 VaR, coherent Expected Shortfall, per-bank default
/// frequencies, and optional nonparametric bootstrap confidence intervals.
///
/// # Errors
/// Returns [`BanknetError`] on invalid config, non-SPD covariance, or invalid scenario spec.
pub fn run_firesale_scenarios(
    portfolio: &BankPortfolio,
    config: &FireSaleConfig,
    spec: &ScenarioShockSpec,
) -> Result<FireSaleBatchResult> {
    config.validate()?;
    spec.validate(portfolio.num_assets())?;

    let n = portfolio.num_banks();
    let k = portfolio.num_assets();
    let base = FireSaleBase::from_portfolio(portfolio);

    enum PreparedGenerator<'a> {
        Normal {
            mean: &'a [f64],
            chol: Matrix,
        },
        StudentT {
            mean: &'a [f64],
            chol: Matrix,
            df: f64,
            gamma_d: f64,
            gamma_c: f64,
            t_num: f64,
        },
        Explicit(&'a [Vec<f64>]),
    }

    let (num_scenarios, gen) = match &spec.distribution {
        ShockDistribution::MultivariateNormal { mean, covariance } => {
            validate_finite_slice(mean, "multivariate_normal::mean")?;
            let chol = cholesky_lower(covariance)?;
            (spec.num_scenarios, PreparedGenerator::Normal { mean, chol })
        }
        ShockDistribution::MultivariateStudentT {
            mean,
            covariance,
            df,
        } => {
            validate_finite_slice(mean, "multivariate_student_t::mean")?;
            let chol = cholesky_lower(covariance)?;
            let shape = 0.5 * *df;
            let gamma_d = shape - (1.0 / 3.0);
            let gamma_c = 1.0 / (9.0 * gamma_d).sqrt();
            let t_num = ((*df - 2.0) / *df).sqrt();
            (
                spec.num_scenarios,
                PreparedGenerator::StudentT {
                    mean,
                    chol,
                    df: *df,
                    gamma_d,
                    gamma_c,
                    t_num,
                },
            )
        }
        ShockDistribution::ExplicitScenarios(scenarios) => {
            (scenarios.len(), PreparedGenerator::Explicit(scenarios))
        }
    };

    let use_k3_fast = k == 3 && matches!(config.liquidation_rule, LiquidationRule::Proportional);

    let threads_used = spec
        .num_threads
        .unwrap_or_else(|| {
            thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
        })
        .min(num_scenarios)
        .max(1);
    let chunk_size = num_scenarios.div_ceil(threads_used);

    let mut chunk_results: Vec<Result<ScenarioChunkOutput>> = Vec::new();
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads_used);
        let gen_ref = &gen;
        let base_ref = &base;
        for t in 0..threads_used {
            let start = t * chunk_size;
            if start >= num_scenarios {
                break;
            }
            let end = (start + chunk_size).min(num_scenarios);
            handles.push(scope.spawn(move || -> Result<ScenarioChunkOutput> {
                let mut records = Vec::with_capacity(end - start);
                let mut bank_loss_sum = vec![0.0_f64; n];
                let mut bank_default_count = vec![0usize; n];
                let mut ws = FireSaleWorkspace::new(n, k);

                for s in start..end {
                    match gen_ref {
                        PreparedGenerator::Normal { mean, chol } => {
                            let mut rng =
                                Xoshiro256PlusPlus::from_stream(spec.master_seed, s as u64);
                            rng.multivariate_normal_fast_into(
                                mean,
                                chol.as_slice(),
                                &mut ws.z_scratch,
                                &mut ws.shock_buf,
                            );
                            for v in &mut ws.shock_buf {
                                if *v < spec.min_return_floor {
                                    *v = spec.min_return_floor;
                                }
                            }
                        }
                        PreparedGenerator::StudentT {
                            mean,
                            chol,
                            df,
                            gamma_d,
                            gamma_c,
                            t_num,
                        } => {
                            let mut rng =
                                Xoshiro256PlusPlus::from_stream(spec.master_seed, s as u64);
                            rng.multivariate_student_t_fast_into(
                                mean,
                                chol.as_slice(),
                                *df,
                                *gamma_d,
                                *gamma_c,
                                *t_num,
                                &mut ws.z_scratch,
                                &mut ws.shock_buf,
                            );
                            for v in &mut ws.shock_buf {
                                if *v < spec.min_return_floor {
                                    *v = spec.min_return_floor;
                                }
                            }
                        }
                        PreparedGenerator::Explicit(list) => {
                            ws.shock_buf.copy_from_slice(&list[s]);
                        }
                    }

                    for &r in &ws.shock_buf {
                        if r < -1.0 {
                            return Err(BanknetError::InvalidParameter {
                                name: "shock",
                                value: r,
                                reason: "scenario shock return cannot be < -1.0",
                            });
                        }
                    }

                    // Run zero-allocation dynamic cascade using ws.shock_buf as initial shock
                    let sc = if use_k3_fast {
                        let shock_buf = std::mem::take(&mut ws.shock_buf);
                        let res = run_firesale_workspace_k3_prop(
                            portfolio, base_ref, &shock_buf, config, &mut ws,
                        );
                        ws.shock_buf = shock_buf;
                        res
                    } else {
                        run_firesale_workspace_from_buf(portfolio, base_ref, config, &mut ws)
                    };
                    records.push((
                        s,
                        sc.aggregate_vulnerability,
                        sc.total_equity_loss_fraction,
                        sc.num_defaults as f64,
                        sc.amplification_ratio,
                    ));
                    for i in 0..n {
                        let eq_final = ws.equity[i];
                        bank_loss_sum[i] +=
                            (portfolio.equity[i] - eq_final) * base_ref.inv_equity[i];
                        if eq_final <= 0.0 {
                            bank_default_count[i] += 1;
                        }
                    }
                }
                Ok(ScenarioChunkOutput {
                    records,
                    bank_loss_sum,
                    bank_default_count,
                })
            }));
        }

        for h in handles {
            match h.join() {
                Ok(res) => chunk_results.push(res),
                Err(_) => chunk_results.push(Err(BanknetError::InvalidNetwork {
                    reason: "worker thread panicked during fire-sale scenario batch".to_string(),
                })),
            }
        }
    });

    let mut scenario_av = vec![0.0_f64; num_scenarios];
    let mut scenario_tot = vec![0.0_f64; num_scenarios];
    let mut scenario_defs = vec![0.0_f64; num_scenarios];
    let mut scenario_amp = vec![0.0_f64; num_scenarios];
    let mut bank_loss_sum = vec![0.0_f64; n];
    let mut bank_default_count = vec![0usize; n];

    for chunk in chunk_results {
        let out = chunk?;
        for (s, av, tot, defs, amp) in out.records {
            scenario_av[s] = av;
            scenario_tot[s] = tot;
            scenario_defs[s] = defs;
            scenario_amp[s] = amp;
        }
        for i in 0..n {
            bank_loss_sum[i] += out.bank_loss_sum[i];
            bank_default_count[i] += out.bank_default_count[i];
        }
    }

    let inv_s = 1.0 / (num_scenarios as f64);
    let bank_mean_loss_fraction: Vec<f64> = bank_loss_sum.into_iter().map(|v| v * inv_s).collect();
    let bank_default_probability: Vec<f64> = bank_default_count
        .into_iter()
        .map(|c| (c as f64) * inv_s)
        .collect();

    let (aggregate_vulnerability, total_equity_loss_fraction, default_counts, amplification_ratio) =
        if threads_used > 1 && spec.bootstrap_resamples >= 2 {
            let b_res = spec.bootstrap_resamples;
            let seed = spec.master_seed;
            let (r0, r1, r2, r3) = thread::scope(|scope| {
                let h0 = scope
                    .spawn(|| summarize_scenario_metric(&scenario_av, b_res, seed, 0xB007_0001));
                let h1 = scope
                    .spawn(|| summarize_scenario_metric(&scenario_tot, b_res, seed, 0xB007_0002));
                let h2 = scope
                    .spawn(|| summarize_scenario_metric(&scenario_defs, b_res, seed, 0xB007_0003));
                let h3 = scope
                    .spawn(|| summarize_scenario_metric(&scenario_amp, b_res, seed, 0xB007_0004));
                let join_err = || {
                    Err(BanknetError::InvalidNetwork {
                        reason: "worker thread panicked during bootstrap summary".to_string(),
                    })
                };
                (
                    h0.join().unwrap_or_else(|_| join_err()),
                    h1.join().unwrap_or_else(|_| join_err()),
                    h2.join().unwrap_or_else(|_| join_err()),
                    h3.join().unwrap_or_else(|_| join_err()),
                )
            });
            (r0?, r1?, r2?, r3?)
        } else {
            (
                summarize_scenario_metric(
                    &scenario_av,
                    spec.bootstrap_resamples,
                    spec.master_seed,
                    0xB007_0001,
                )?,
                summarize_scenario_metric(
                    &scenario_tot,
                    spec.bootstrap_resamples,
                    spec.master_seed,
                    0xB007_0002,
                )?,
                summarize_scenario_metric(
                    &scenario_defs,
                    spec.bootstrap_resamples,
                    spec.master_seed,
                    0xB007_0003,
                )?,
                summarize_scenario_metric(
                    &scenario_amp,
                    spec.bootstrap_resamples,
                    spec.master_seed,
                    0xB007_0004,
                )?,
            )
        };

    Ok(FireSaleBatchResult {
        num_scenarios,
        threads_used,
        aggregate_vulnerability,
        total_equity_loss_fraction,
        default_counts,
        amplification_ratio,
        bank_mean_loss_fraction,
        bank_default_probability,
        scenario_av,
    })
}

/// Convenience wrapper invoking `run_firesale_workspace` using `ws.shock_buf` without borrow conflicts.
#[inline]
fn run_firesale_workspace_from_buf(
    portfolio: &BankPortfolio,
    base: &FireSaleBase,
    config: &FireSaleConfig,
    ws: &mut FireSaleWorkspace,
) -> CascadeScalars {
    // Move shock_buf out temporarily (zero allocation: swaps with empty Vec)
    let shock_buf = std::mem::take(&mut ws.shock_buf);
    let sc = run_firesale_workspace(portfolio, base, &shock_buf, config, ws, None);
    ws.shock_buf = shock_buf;
    sc
}
