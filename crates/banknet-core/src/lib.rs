//! # `banknet-core`
//!
//! Pure base-Rust interbank systemic contagion and network reconstruction library
//! with **zero external dependencies**, strict IEEE-754 `f64` numerical accuracy,
//! and zero `unwrap()`/`expect()` calls.
//!
//! ## Implemented Methodological Pillars
//!
//! - [`reconstruction`]: Maximum-Entropy RAS / Sinkhorn–Knopp (Upper & Worms 2004; Sinkhorn 1967)
//!   and Minimum-Density (Anand, Craig & von Peter 2015, JBF) bilateral interbank matrix
//!   reconstruction from bank asset and liability marginals.
//! - [`debtrank`]: Single-pass DebtRank (Battiston et al. 2012, Sci Rep) and linear/nonlinear
//!   cyclic DebtRank (Bardoscia et al. 2015, 2016, PLoS ONE).
//! - [`clearing`]: Clearing payment vector with bankruptcy default costs $(\alpha, \beta)$
//!   (Rogers & Veraart 2013, Management Science; Eisenberg & Noe 2001, Management Science),
//!   computing both greatest ($p^+$) and least ($p^-$) lattice equilibria and rescue consortia.
//! - [`firesale`]: Leverage-targeting fire-sale deleveraging cascades (Greenwood, Landier &
//!   Thesmar 2015, JFE) with exact analytical systemicness decompositions and multi-core
//!   `std::thread::scope` Monte Carlo stress testing across $1{,}000+$ shock scenarios.
//! - [`network`], [`linalg`], [`rng`], [`io`], [`error`]: Core balance-sheet structures,
//!   compensated linear algebra, deterministic stream-indexed PRNG, and zero-dependency CSV/JSON I/O.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod clearing;
pub mod debtrank;
pub mod error;
pub mod firesale;
pub mod io;
pub mod linalg;
pub mod network;
pub mod reconstruction;
pub mod rng;

pub use clearing::{
    compute_clearing_bounds, compute_clearing_vector, evaluate_rescue_consortium,
    ClearingBoundsResult, ClearingConfig, ClearingContext, ClearingEquilibrium, ClearingResult,
    RescueEvaluation,
};
pub use debtrank::{
    compute_debtrank, compute_individual_debtrank_profile, debtrank_jacobian, leverage_matrix,
    DebtRankConfig, DebtRankProfileResult, DebtRankResult, DebtRankVariant, EconomicWeight,
    ValuationFunction,
};
pub use error::{BanknetError, Result};
pub use firesale::{
    run_firesale_linear_glt, run_firesale_scenarios, run_firesale_single, BankPortfolio,
    BootstrapInterval, FireSaleBatchResult, FireSaleConfig, FireSaleRoundSummary,
    FireSaleSingleResult, GltAnalyticalResult, LiquidationRule, PriceImpactModel,
    ScenarioMetricStats, ScenarioShockSpec, ShockDistribution,
};
pub use linalg::{
    chi2_cdf, f_cdf, jacobi_eigen_symmetric, jarque_bera_test, ln_gamma, matrix_inverse,
    normal_cdf, normal_inv_cdf, regularized_incomplete_beta, regularized_incomplete_gamma_p,
    student_t_cdf, welch_t_test, CsrMatrix, LuFactorization, Matrix, QrFactorization,
    SymmetricEigen, TwoSampleTestResult, WelfordStats,
};
pub use network::{BankBalanceSheet, InterbankNetwork, NetworkMarginals, NetworkTopologyMetrics};
pub use reconstruction::{
    reconstruct_max_entropy_ras, reconstruct_max_entropy_with_prior, reconstruct_min_density,
    reconstruct_min_density_ensemble, MinDensConfig, MinDensEnsembleResult, MinDensResult,
    MinDensSelectionMode, RasConfig, RasMode, RasResult,
};
pub use rng::{SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar};
