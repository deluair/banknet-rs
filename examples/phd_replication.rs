//! Worked PhD Empirical Replication & Monte Carlo Finite-Sample Power Study for `banknet-rs`.
//!
//! Run directly from the workspace root:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Structure:
//! - **Part I.A:** Monte Carlo finite-sample estimator study (Bias, RMSE, Bootstrap SE / MC SD,
//!   and 95% Bootstrap Percentile CI coverage) for Fire-Sale $\mathbb{E}[AV]$, $\text{VaR}_{95}$,
//!   and $\text{ES}_{95}$ across $S \in \{100, 250, 500, 1{,}000\}$ vs a 50,000-draw oracle DGP.
//! - **Part I.B:** Finite-sample Size ($\delta = 0\%$) and Power ($\delta > 0\%$ CCyB equity buffer)
//!   of two-sample Welch $t$-tests at nominal $\alpha = 0.05$.
//! - **Part I.C:** Network Reconstruction Bias Study (Max-Entropy RAS vs Anand–Craig–von Peter
//!   Minimum-Density vs true sparse core-periphery networks) for DebtRank and clearing shortfalls.
//! - **Part II:** Worked empirical policy & systemic-risk replication on real FDIC 2025-12-31
//!   banking data (`benchmarks/data/scale.csv`, $N = 500$; `benchmarks/data/parity.csv`, $N = 50$)
//!   across all four pillars, emitting 5 publication-ready LaTeX `booktabs` tables.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use banknet_core::io::{parse_f64_required, CsvTable};
use banknet_core::linalg::neumaier_sum;
use banknet_core::{
    compute_clearing_bounds, compute_debtrank, compute_individual_debtrank_profile,
    evaluate_rescue_consortium, jarque_bera_test, reconstruct_max_entropy_ras,
    reconstruct_min_density, reconstruct_min_density_ensemble, run_firesale_linear_glt,
    run_firesale_scenarios, welch_t_test, BankPortfolio, BanknetError, DebtRankConfig,
    DebtRankVariant, EconomicWeight, FireSaleConfig, InterbankNetwork, LiquidationRule, Matrix,
    MinDensConfig, MinDensSelectionMode, NetworkMarginals, PriceImpactModel, RasConfig, Result,
    ScenarioShockSpec, ShockDistribution, ValuationFunction, WelfordStats, Xoshiro256PlusPlus,
};

const SAMPLE_SIZES: [usize; 4] = [100, 250, 500, 1_000];
const MC_REPS: usize = 200;
const BOOTSTRAP_RESAMPLES: usize = 200;
const ORACLE_SCENARIOS: usize = 50_000;
const POWER_DELTAS: [f64; 4] = [0.0, 0.01, 0.025, 0.05];
const RECON_DRAWS: usize = 40;
const EMPIRICAL_MC_SCENARIOS: usize = 2_000;
const EMPIRICAL_BOOTSTRAP: usize = 200;

/// Unified FDIC benchmark dataset loaded from `benchmarks/data/*.csv`.
struct EmpiricalDataset {
    bank_ids: Vec<String>,
    marginals: NetworkMarginals,
    equity: Vec<f64>,
    external_assets: Vec<f64>,
    total_assets: Vec<f64>,
    shock: Vec<f64>,
    portfolio: BankPortfolio,
}

/// Summary row for a single `(S, estimator)` cell in Part I.A.
struct EstimatorMcSummary {
    bias: f64,
    rmse: f64,
    mc_sd: f64,
    mean_boot_se: f64,
    se_ratio: f64,
    ci95_coverage: f64,
}

impl EstimatorMcSummary {
    fn compute(estimates: &[f64], boot_ses: &[f64], ci_hits: usize, truth: f64) -> Result<Self> {
        let stats = WelfordStats::from_slice(estimates)?;
        let mean_est = stats.mean().unwrap_or(0.0);
        let mc_sd = stats.sample_std().unwrap_or(0.0);
        let bias = mean_est - truth;
        let sq_err_sum: f64 = estimates
            .iter()
            .map(|&est| {
                let err = est - truth;
                err * err
            })
            .sum();
        let rmse = (sq_err_sum / estimates.len() as f64).sqrt();
        let mean_boot_se = neumaier_sum(boot_ses) / boot_ses.len() as f64;
        let se_ratio = if mc_sd > 0.0 {
            mean_boot_se / mc_sd
        } else {
            0.0
        };
        let ci95_coverage = ci_hits as f64 / estimates.len() as f64;
        Ok(Self {
            bias,
            rmse,
            mc_sd,
            mean_boot_se,
            se_ratio,
            ci95_coverage,
        })
    }
}

/// Builds the stylized 30-bank core-periphery portfolio for Parts I.A and I.B.
fn build_mc_portfolio(equity_multiplier: f64) -> Result<BankPortfolio> {
    let n = 30usize;
    let k = 3usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(202_601);

    let mut total_assets = Vec::with_capacity(n);
    let mut equity = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n * k);
    let core_assets = [120.0_f64, 100.0_f64, 85.0_f64];

    for i in 0..n {
        let a_i = if let Some(&core_a) = core_assets.get(i) {
            core_a
        } else {
            8.0 + 14.0 * rng.next_f64()
        };
        let base_eq_ratio = 0.065 + 0.030 * rng.next_f64();
        let e_i = (base_eq_ratio * a_i * equity_multiplier).min(0.99 * a_i);
        total_assets.push(a_i);
        equity.push(e_i);

        let (raw0, raw1, raw2) = if i < 3 {
            (
                0.28 + 0.08 * rng.next_f64(),
                0.35 + 0.08 * rng.next_f64(),
                0.29 + 0.08 * rng.next_f64(),
            )
        } else {
            (
                0.32 + 0.14 * rng.next_f64(),
                0.42 + 0.12 * rng.next_f64(),
                0.18 + 0.10 * rng.next_f64(),
            )
        };
        let raw_sum = raw0 + raw1 + raw2;
        let scale = 0.92 / raw_sum;
        weights.push(raw0 * scale);
        weights.push(raw1 * scale);
        weights.push(raw2 * scale);
    }

    let portfolio_weights = Matrix::from_vec(n, k, weights)?;
    let sys_assets = neumaier_sum(&total_assets).max(1.0);
    let base_l = 0.08 / sys_assets;
    let price_impact = vec![0.6 * base_l, 1.4 * base_l, 2.4 * base_l];

    let bank_ids: Vec<String> = (0..n)
        .map(|i| {
            if i < 3 {
                format!("CORE_{i}")
            } else {
                format!("PERIPH_{i:02}")
            }
        })
        .collect();
    let asset_names = vec![
        "sovereign_bonds".to_string(),
        "corporate_loans".to_string(),
        "wholesale_credit".to_string(),
    ];

    BankPortfolio::new(
        total_assets,
        equity,
        portfolio_weights,
        price_impact,
        Some(bank_ids),
        Some(asset_names),
    )
}

fn mc_shock_covariance() -> Result<Matrix> {
    Matrix::from_vec(
        3,
        3,
        vec![
            4.0e-4, 2.2e-4, 2.5e-4, 2.2e-4, 9.0e-4, 5.0e-4, 2.5e-4, 5.0e-4, 1.2e-3,
        ],
    )
}

fn mc_shock_spec(num_scenarios: usize, seed: u64, bootstrap: usize) -> Result<ScenarioShockSpec> {
    Ok(ScenarioShockSpec {
        num_scenarios,
        distribution: ShockDistribution::MultivariateStudentT {
            mean: vec![-0.015, -0.025, -0.030],
            covariance: mc_shock_covariance()?,
            df: 5.0,
        },
        master_seed: seed,
        num_threads: None,
        bootstrap_resamples: bootstrap,
        min_return_floor: -0.95,
    })
}

/// Output of Part I.A: oracle `(E[AV], VaR95, ES95)` and per-`S` summary rows.
struct PartIaOutput {
    true_mean: f64,
    true_var95: f64,
    true_es95: f64,
    rows: Vec<(usize, [EstimatorMcSummary; 3])>,
}

/// Runs Part I.A: finite-sample bias, RMSE, bootstrap SE calibration, and 95% CI coverage.
fn run_part_ia_estimator_mc(
    portfolio: &BankPortfolio,
    fs_cfg: &FireSaleConfig,
) -> Result<PartIaOutput> {
    let oracle_spec = mc_shock_spec(ORACLE_SCENARIOS, 0x0000_0000_DEAD_BEEF, 0)?;
    let oracle = run_firesale_scenarios(portfolio, fs_cfg, &oracle_spec)?;
    let truth = [
        oracle.aggregate_vulnerability.mean,
        oracle.aggregate_vulnerability.var_95,
        oracle.aggregate_vulnerability.es_95,
    ];

    let mut table_rows = Vec::with_capacity(SAMPLE_SIZES.len());
    for (s_idx, &s) in SAMPLE_SIZES.iter().enumerate() {
        let mut ests = [
            Vec::with_capacity(MC_REPS),
            Vec::with_capacity(MC_REPS),
            Vec::with_capacity(MC_REPS),
        ];
        let mut ses = [
            Vec::with_capacity(MC_REPS),
            Vec::with_capacity(MC_REPS),
            Vec::with_capacity(MC_REPS),
        ];
        let mut hits = [0usize; 3];

        for rep in 0..MC_REPS {
            let seed = 100_000_u64 + (s_idx as u64) * 10_000 + (rep as u64);
            let spec = mc_shock_spec(s, seed, BOOTSTRAP_RESAMPLES)?;
            let res = run_firesale_scenarios(portfolio, fs_cfg, &spec)?;
            let av = &res.aggregate_vulnerability;

            let intervals = [
                av.bootstrap_mean.as_ref(),
                av.bootstrap_var_95.as_ref(),
                av.bootstrap_es_95.as_ref(),
            ];
            let values = [av.mean, av.var_95, av.es_95];

            for m in 0..3 {
                ests[m].push(values[m]);
                if let Some(ci) = intervals[m] {
                    ses[m].push(ci.std_error);
                    if truth[m] >= ci.ci95_lower && truth[m] <= ci.ci95_upper {
                        hits[m] += 1;
                    }
                } else {
                    ses[m].push(0.0);
                }
            }
        }

        let summary = [
            EstimatorMcSummary::compute(&ests[0], &ses[0], hits[0], truth[0])?,
            EstimatorMcSummary::compute(&ests[1], &ses[1], hits[1], truth[1])?,
            EstimatorMcSummary::compute(&ests[2], &ses[2], hits[2], truth[2])?,
        ];
        table_rows.push((s, summary));
    }

    Ok(PartIaOutput {
        true_mean: truth[0],
        true_var95: truth[1],
        true_es95: truth[2],
        rows: table_rows,
    })
}

/// Summary row for a `(S, delta)` cell in Part I.B.
struct PowerCell {
    rejection_rate: f64,
    mean_diff: f64,
}

/// Runs Part I.B: finite-sample Size (delta=0) and Power (delta>0) of Welch t-tests.
fn run_part_ib_size_power(
    base_portfolio: &BankPortfolio,
    fs_cfg: &FireSaleConfig,
) -> Result<Vec<(usize, Vec<PowerCell>)>> {
    let mut alt_portfolios = Vec::with_capacity(POWER_DELTAS.len());
    for &delta in &POWER_DELTAS {
        alt_portfolios.push(build_mc_portfolio(1.0 + delta)?);
    }

    let mut rows = Vec::with_capacity(SAMPLE_SIZES.len());
    for (s_idx, &s) in SAMPLE_SIZES.iter().enumerate() {
        let mut cells = Vec::with_capacity(POWER_DELTAS.len());
        for (d_idx, alt_port) in alt_portfolios.iter().enumerate() {
            let mut rejections = 0usize;
            let mut diffs = Vec::with_capacity(MC_REPS);
            for rep in 0..MC_REPS {
                let seed_base =
                    500_000_u64 + (s_idx as u64) * 50_000 + (d_idx as u64) * 5_000 + (rep as u64);
                let seed_alt = seed_base ^ 0x5555_AAAA_1234_5678;

                let base_res = run_firesale_scenarios(
                    base_portfolio,
                    fs_cfg,
                    &mc_shock_spec(s, seed_base, 0)?,
                )?;
                let alt_res =
                    run_firesale_scenarios(alt_port, fs_cfg, &mc_shock_spec(s, seed_alt, 0)?)?;

                let t_res = welch_t_test(&base_res.scenario_av, &alt_res.scenario_av)?;
                if t_res.p_value < 0.05 {
                    rejections += 1;
                }
                diffs.push(t_res.mean_diff);
            }
            cells.push(PowerCell {
                rejection_rate: rejections as f64 / MC_REPS as f64,
                mean_diff: neumaier_sum(&diffs) / MC_REPS as f64,
            });
        }
        rows.push((s, cells));
    }

    Ok(rows)
}

/// Summary row for a metric in Part I.C (reconstruction bias study).
struct ReconBiasRow {
    label: &'static str,
    mean_true: f64,
    ras_bias: f64,
    ras_rmse: f64,
    md_bias: f64,
    md_rmse: f64,
}

impl ReconBiasRow {
    fn from_vectors(label: &'static str, truth: &[f64], ras: &[f64], md: &[f64]) -> Self {
        let m = truth.len() as f64;
        let mean_true = neumaier_sum(truth) / m;
        let mut ras_err_sum = 0.0_f64;
        let mut ras_sq_sum = 0.0_f64;
        let mut md_err_sum = 0.0_f64;
        let mut md_sq_sum = 0.0_f64;
        for i in 0..truth.len() {
            let er = ras[i] - truth[i];
            let em = md[i] - truth[i];
            ras_err_sum += er;
            ras_sq_sum += er * er;
            md_err_sum += em;
            md_sq_sum += em * em;
        }
        Self {
            label,
            mean_true,
            ras_bias: ras_err_sum / m,
            ras_rmse: (ras_sq_sum / m).sqrt(),
            md_bias: md_err_sum / m,
            md_rmse: (md_sq_sum / m).sqrt(),
        }
    }
}

/// Generates a sparse zero-diagonal core-periphery claims matrix with 3 core and 27 peripheral banks.
fn generate_sparse_core_periphery(n: usize, seed: u64) -> Result<Matrix> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut claims = Matrix::zeros(n, n);
    let num_core = 3usize;

    // Dense inter-core bilateral backbone.
    for i in 0..num_core {
        for j in 0..num_core {
            if i != j {
                let val = 18.0 + 22.0 * rng.next_f64();
                claims.set(i, j, val)?;
            }
        }
    }

    // Sparse periphery -> core lending and core -> periphery borrowing (1-2 links each side).
    for p in num_core..n {
        let c_lend_1 = rng.next_usize_bounded(num_core)?;
        let lend_amt_1 = 3.0 + 9.0 * rng.next_f64();
        claims.set(p, c_lend_1, claims.get(p, c_lend_1)? + lend_amt_1)?;
        if rng.next_f64() < 0.35 {
            let c_lend_2 = (c_lend_1 + 1 + rng.next_usize_bounded(num_core - 1)?) % num_core;
            let lend_amt_2 = 1.5 + 4.5 * rng.next_f64();
            claims.set(p, c_lend_2, claims.get(p, c_lend_2)? + lend_amt_2)?;
        }

        let c_borr_1 = rng.next_usize_bounded(num_core)?;
        let borr_amt_1 = 3.0 + 9.0 * rng.next_f64();
        claims.set(c_borr_1, p, claims.get(c_borr_1, p)? + borr_amt_1)?;
        if rng.next_f64() < 0.35 {
            let c_borr_2 = (c_borr_1 + 1 + rng.next_usize_bounded(num_core - 1)?) % num_core;
            let borr_amt_2 = 1.5 + 4.5 * rng.next_f64();
            claims.set(c_borr_2, p, claims.get(c_borr_2, p)? + borr_amt_2)?;
        }
    }

    Ok(claims)
}

/// Runs Part I.C: RAS attenuation bias vs Minimum-Density on sparse core-periphery networks.
fn run_part_ic_reconstruction_bias() -> Result<(f64, f64, f64, Vec<ReconBiasRow>)> {
    let n = 30usize;
    let max_edges = (n * (n - 1)) as f64;
    let mut shock = vec![0.0_f64; n];
    shock[0] = 0.5;

    let cfg_lin = DebtRankConfig {
        variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Linear),
        compute_spectral_radius: false,
        ..DebtRankConfig::default()
    };
    let cfg_exp2 = DebtRankConfig {
        variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Exponential { alpha: 2.0 }),
        compute_spectral_radius: false,
        ..DebtRankConfig::default()
    };
    let ras_cfg = RasConfig::default();

    let mut dens_true = Vec::with_capacity(RECON_DRAWS);
    let mut dens_ras = Vec::with_capacity(RECON_DRAWS);
    let mut dens_md = Vec::with_capacity(RECON_DRAWS);

    let mut dr_lin_t = Vec::with_capacity(RECON_DRAWS);
    let mut dr_lin_r = Vec::with_capacity(RECON_DRAWS);
    let mut dr_lin_m = Vec::with_capacity(RECON_DRAWS);

    let mut dr_exp_t = Vec::with_capacity(RECON_DRAWS);
    let mut dr_exp_r = Vec::with_capacity(RECON_DRAWS);
    let mut dr_exp_m = Vec::with_capacity(RECON_DRAWS);

    let mut clr_t = Vec::with_capacity(RECON_DRAWS);
    let mut clr_r = Vec::with_capacity(RECON_DRAWS);
    let mut clr_m = Vec::with_capacity(RECON_DRAWS);

    for m in 0..RECON_DRAWS {
        let seed = 900_000_u64 + m as u64;
        let x_true = generate_sparse_core_periphery(n, seed)?;
        let assets = x_true.row_sums();
        let liabs = x_true.col_sums();
        let z = neumaier_sum(&assets).max(1e-12);

        let marginals = NetworkMarginals::new(assets.clone(), liabs.clone(), None, 1e-10)?;
        let ras = reconstruct_max_entropy_ras(&marginals, &ras_cfg)?;
        let md_cfg = MinDensConfig {
            selection: MinDensSelectionMode::DeterministicGreedy,
            seed,
            ..MinDensConfig::default()
        };
        let md = reconstruct_min_density(&marginals, &md_cfg)?;

        dens_true.push(x_true.count_greater_than(1e-12) as f64 / max_edges);
        dens_ras.push(ras.active_edges as f64 / max_edges);
        dens_md.push(md.active_edges as f64 / max_edges);

        let equity: Vec<f64> = (0..n)
            .map(|i| 0.55 * assets[i].max(liabs[i]).max(1e-6))
            .collect();
        let ext_assets: Vec<f64> = (0..n)
            .map(|i| {
                // Core bank 0 suffers external asset impairment; others hold 0.25 * l_i.
                if i == 0 {
                    0.0
                } else {
                    0.25 * liabs[i]
                }
            })
            .collect();

        let net_t = InterbankNetwork::new(x_true, equity.clone(), ext_assets.clone(), None, None)?;
        let net_r =
            InterbankNetwork::new(ras.matrix, equity.clone(), ext_assets.clone(), None, None)?;
        let net_m = InterbankNetwork::new(md.matrix, equity, ext_assets, None, None)?;

        dr_lin_t.push(compute_debtrank(&net_t, &shock, &cfg_lin)?.debtrank);
        dr_lin_r.push(compute_debtrank(&net_r, &shock, &cfg_lin)?.debtrank);
        dr_lin_m.push(compute_debtrank(&net_m, &shock, &cfg_lin)?.debtrank);

        dr_exp_t.push(compute_debtrank(&net_t, &shock, &cfg_exp2)?.debtrank);
        dr_exp_r.push(compute_debtrank(&net_r, &shock, &cfg_exp2)?.debtrank);
        dr_exp_m.push(compute_debtrank(&net_m, &shock, &cfg_exp2)?.debtrank);

        clr_t.push(
            compute_clearing_bounds(&net_t, 0.85, 0.85, 1e-12)?
                .greatest
                .total_shortfall
                / z,
        );
        clr_r.push(
            compute_clearing_bounds(&net_r, 0.85, 0.85, 1e-12)?
                .greatest
                .total_shortfall
                / z,
        );
        clr_m.push(
            compute_clearing_bounds(&net_m, 0.85, 0.85, 1e-12)?
                .greatest
                .total_shortfall
                / z,
        );
    }

    let mean_dt = neumaier_sum(&dens_true) / RECON_DRAWS as f64;
    let mean_dr = neumaier_sum(&dens_ras) / RECON_DRAWS as f64;
    let mean_dm = neumaier_sum(&dens_md) / RECON_DRAWS as f64;

    let rows = vec![
        ReconBiasRow::from_vectors(
            "Linear DebtRank ($R_{\\text{lin}}$)",
            &dr_lin_t,
            &dr_lin_r,
            &dr_lin_m,
        ),
        ReconBiasRow::from_vectors(
            "Exp DebtRank ($\\alpha = 2$)",
            &dr_exp_t,
            &dr_exp_r,
            &dr_exp_m,
        ),
        ReconBiasRow::from_vectors(
            "RV Clearing Shortfall ($S_{\\text{tot}}/Z$)",
            &clr_t,
            &clr_r,
            &clr_m,
        ),
    ];

    Ok((mean_dt, mean_dr, mean_dm, rows))
}

/// Resolves `benchmarks/data/<filename>` relative to `CARGO_MANIFEST_DIR` with CWD fallback.
fn resolve_benchmark_data_path(filename: &str) -> Result<PathBuf> {
    let manifest_rel = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/data")
        .join(filename);
    if manifest_rel.exists() {
        return Ok(manifest_rel);
    }
    let cwd_rel = Path::new("benchmarks/data").join(filename);
    if cwd_rel.exists() {
        return Ok(cwd_rel);
    }
    Err(BanknetError::InvalidNetwork {
        reason: format!(
            "benchmark data file `{filename}` not found at `{}` or `{}`",
            manifest_rel.display(),
            cwd_rel.display()
        ),
    })
}

/// Balances interbank marginals identically to `banknet-cli` (`scale_a = Z/sum_a`, `scale_l = Z/sum_l`).
fn balance_marginals(
    mut assets: Vec<f64>,
    mut liabilities: Vec<f64>,
    ids: Vec<String>,
) -> Result<NetworkMarginals> {
    let n = assets.len();
    let sum_a = neumaier_sum(&assets);
    let sum_l = neumaier_sum(&liabilities);
    if sum_a <= 0.0 || sum_l <= 0.0 {
        return Err(BanknetError::InvalidNetwork {
            reason: "interbank marginals must have strictly positive totals".to_string(),
        });
    }
    let z = 0.5 * (sum_a + sum_l);
    let scale_a = z / sum_a;
    let scale_l = z / sum_l;
    for a in &mut assets {
        *a *= scale_a;
    }
    for l in &mut liabilities {
        *l *= scale_l;
    }

    let cap = 0.49 * z;
    let cap_tol = 1e-12 * z;
    for vec in [&mut assets, &mut liabilities] {
        for _ in 0..n {
            let mut excess = 0.0_f64;
            let mut rem = 0.0_f64;
            for v in vec.iter_mut() {
                if *v > cap + cap_tol {
                    excess += *v - cap;
                    *v = cap;
                } else if *v < cap {
                    rem += *v;
                }
            }
            if excess <= 0.0 || rem <= 0.0 {
                break;
            }
            for v in vec.iter_mut() {
                if *v < cap {
                    *v += excess * (*v / rem);
                }
            }
        }
    }

    let final_a = neumaier_sum(&assets);
    let final_l = neumaier_sum(&liabilities);
    if final_a > 0.0 {
        let ratio = final_l / final_a;
        for a in &mut assets {
            *a *= ratio;
        }
    }
    NetworkMarginals::new(assets, liabilities, Some(ids), 1e-10)
}

/// Loads `benchmarks/data/{scale,parity}.csv` matching `banknet-cli`'s unified schema.
fn load_empirical_dataset(filename: &str) -> Result<EmpiricalDataset> {
    let path = resolve_benchmark_data_path(filename)?;
    let table = CsvTable::from_path(&path)?;

    let c_id = table.col_index("bank_id")?;
    let c_a = table.col_index("interbank_assets")?;
    let c_l = table.col_index("interbank_liabilities")?;
    let c_eq = table.col_index("equity")?;
    let c_ext = table.col_index("external_assets")?;
    let c_tot = table.col_index("total_assets")?;
    let c_shock = table.col_index("shock")?;
    let c_w0 = table.col_index("w_loans")?;
    let c_w1 = table.col_index("w_securities")?;
    let c_w2 = table.col_index("w_wholesale")?;

    let n = table.rows.len();
    let mut bank_ids = Vec::with_capacity(n);
    let mut raw_a = Vec::with_capacity(n);
    let mut raw_l = Vec::with_capacity(n);
    let mut equity = Vec::with_capacity(n);
    let mut external_assets = Vec::with_capacity(n);
    let mut total_assets = Vec::with_capacity(n);
    let mut shock = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n * 3);

    for (idx, row) in table.rows.iter().enumerate() {
        let line = idx + 2;
        bank_ids.push(row[c_id].clone());
        raw_a.push(parse_f64_required(&row[c_a], line, "interbank_assets")?);
        raw_l.push(parse_f64_required(
            &row[c_l],
            line,
            "interbank_liabilities",
        )?);
        equity.push(parse_f64_required(&row[c_eq], line, "equity")?);
        external_assets.push(parse_f64_required(&row[c_ext], line, "external_assets")?);
        total_assets.push(parse_f64_required(&row[c_tot], line, "total_assets")?);
        shock.push(parse_f64_required(&row[c_shock], line, "shock")?);
        weights.push(parse_f64_required(&row[c_w0], line, "w_loans")?);
        weights.push(parse_f64_required(&row[c_w1], line, "w_securities")?);
        weights.push(parse_f64_required(&row[c_w2], line, "w_wholesale")?);
    }

    let marginals = balance_marginals(raw_a, raw_l, bank_ids.clone())?;
    let portfolio_weights = Matrix::from_vec(n, 3, weights)?;
    let sys_assets = neumaier_sum(&total_assets).max(1.0);
    let base_l = 0.05 / sys_assets;
    let price_impact: Vec<f64> = (0..3).map(|j| base_l * (0.5 + 0.5 * (j as f64))).collect();
    let portfolio = BankPortfolio::new(
        total_assets.clone(),
        equity.clone(),
        portfolio_weights,
        price_impact,
        Some(bank_ids.clone()),
        Some(vec![
            "net_loans".to_string(),
            "securities_other".to_string(),
            "interbank_claims".to_string(),
        ]),
    )?;

    Ok(EmpiricalDataset {
        bank_ids,
        marginals,
        equity,
        external_assets,
        total_assets,
        shock,
        portfolio,
    })
}

fn scale_portfolio_equity(base: &BankPortfolio, multiplier: f64) -> Result<BankPortfolio> {
    let scaled_eq: Vec<f64> = base
        .equity
        .iter()
        .zip(base.total_assets.iter())
        .map(|(&e, &a)| (e * multiplier).min(0.99 * a))
        .collect();
    BankPortfolio::new(
        base.total_assets.clone(),
        scaled_eq,
        base.portfolio_weights.clone(),
        base.price_impact.clone(),
        Some(base.bank_ids.clone()),
        Some(base.asset_names.clone()),
    )
}

fn empirical_shock_spec(
    num_scenarios: usize,
    seed: u64,
    bootstrap: usize,
) -> Result<ScenarioShockSpec> {
    let cov = Matrix::from_vec(
        3,
        3,
        vec![
            0.0009, 0.0003, 0.0003, 0.0003, 0.0009, 0.0003, 0.0003, 0.0003, 0.0009,
        ],
    )?;
    Ok(ScenarioShockSpec {
        num_scenarios,
        distribution: ShockDistribution::MultivariateStudentT {
            mean: vec![-0.02, -0.02, -0.02],
            covariance: cov,
            df: 5.0,
        },
        master_seed: seed,
        num_threads: None,
        bootstrap_resamples: bootstrap,
        min_return_floor: -0.95,
    })
}

fn format_signed(x: f64, decimals: usize) -> String {
    format!("{x:+.decimals$}")
}

fn run() -> Result<()> {
    let t_start = Instant::now();

    println!("================================================================================");
    println!("banknet-rs — Deepening Pass 3: PhD Monte Carlo Power Study & FDIC Replication");
    println!("================================================================================");

    // -------------------------------------------------------------------------
    // PART I: MONTE CARLO FINITE-SAMPLE SIZE, POWER & RECONSTRUCTION BIAS STUDY
    // -------------------------------------------------------------------------
    let t_p1 = Instant::now();
    let mc_base_portfolio = build_mc_portfolio(1.0)?;
    let fs_cfg = FireSaleConfig::default();

    let PartIaOutput {
        true_mean,
        true_var95,
        true_es95,
        rows: mc_rows,
    } = run_part_ia_estimator_mc(&mc_base_portfolio, &fs_cfg)?;
    let power_rows = run_part_ib_size_power(&mc_base_portfolio, &fs_cfg)?;
    let (dens_true, dens_ras, dens_md, recon_rows) = run_part_ic_reconstruction_bias()?;
    let p1_elapsed_s = t_p1.elapsed().as_secs_f64();

    println!(
        "\n[Part I complete in {p1_elapsed_s:.2}s] Oracle (S={ORACLE_SCENARIOS}): E[AV]={true_mean:.6}, VaR95={true_var95:.6}, ES95={true_es95:.6}"
    );
    println!(
        "Sparse Core-Periphery Mean Density (N=30, M={RECON_DRAWS}): True={dens_true:.4}, RAS={dens_ras:.4}, MinDens={dens_md:.4}"
    );

    // Table 1: Finite-sample Bias, RMSE, SE Ratio, 95% CI Coverage
    println!("\n% === BEGIN TABLE 1: MONTE CARLO ESTIMATOR PERFORMANCE ===");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\caption{{Monte Carlo Finite-Sample Performance for Fire-Sale Systemic Risk Estimators ($R = {MC_REPS}$ Replications, $B = {BOOTSTRAP_RESAMPLES}$ Bootstrap Resamples)}}");
    println!("\\label{{tab:mc_finite_sample}}");
    println!("\\begin{{tabular}}{{lrrrrrr}}");
    println!("\\toprule");
    println!("Estimator / $S$ & Bias ($\\times 10^{{-4}}$) & RMSE ($\\times 10^{{-4}}$) & MC SD ($\\times 10^{{-4}}$) & Mean Boot SE ($\\times 10^{{-4}}$) & SE Ratio & 95\\% CI Cov. \\\\");
    println!("\\midrule");
    let est_labels = [
        format!("$\\mathbb{{E}}[AV]$ (oracle $= {true_mean:.5}$)"),
        format!("$\\mathrm{{VaR}}_{{95}}(AV)$ (oracle $= {true_var95:.5}$)"),
        format!("$\\mathrm{{ES}}_{{95}}(AV)$ (oracle $= {true_es95:.5}$)"),
    ];
    for (m, label) in est_labels.iter().enumerate() {
        println!("\\multicolumn{{7}}{{l}}{{\\textit{{{label}}}}} \\\\");
        for (s, summaries) in &mc_rows {
            let st = &summaries[m];
            println!(
                "\\quad $S = {s}$ & {} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} \\\\",
                format_signed(st.bias * 1e4, 3),
                st.rmse * 1e4,
                st.mc_sd * 1e4,
                st.mean_boot_se * 1e4,
                st.se_ratio,
                st.ci95_coverage
            );
        }
        if m < 2 {
            println!("\\addlinespace");
        }
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{minipage}}{{0.95\\linewidth}}\\footnotesize");
    println!("\\textit{{Notes:}} Stylized 30-bank core-periphery portfolio under correlated Student-$t_5$ shocks (proportional linear fire sales, asymmetric deleveraging). Oracle parameters computed from $S_{{\\text{{oracle}}}} = {ORACLE_SCENARIOS}$ draws. SE Ratio = (Mean Bootstrap SE) / (Empirical MC SD); ideal calibration equals 1.000.");
    println!("\\end{{minipage}}");
    println!("\\end{{table}}");
    println!("% === END TABLE 1 ===");

    // Table 2: Size and Power of Welch t-test
    println!("\n% === BEGIN TABLE 2: WELCH T-TEST SIZE AND POWER ===");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\caption{{Empirical Size ($\\delta = 0\\%$) and Power ($\\delta > 0\\%$) of Two-Sample Welch $t$-Tests at Nominal $\\alpha = 0.05$ ($R = {MC_REPS}$ Replications)}}");
    println!("\\label{{tab:mc_size_power}}");
    println!("\\begin{{tabular}}{{lrrrrr}}");
    println!("\\toprule");
    println!("Sample Size $S$ & Size ($\\delta = 0\\%$) & Power ($+1.0\\%$) & Power ($+2.5\\%$) & Power ($+5.0\\%$) & Mean $\\widehat{{\\Delta}}_{{AV}}$ at $+5.0\\%$ ($\\times 10^{{-4}}$) \\\\");
    println!("\\midrule");
    for (s, cells) in &power_rows {
        println!(
            "$S = {s}$ & {:.3} & {:.3} & {:.3} & {:.3} & {} \\\\",
            cells[0].rejection_rate,
            cells[1].rejection_rate,
            cells[2].rejection_rate,
            cells[3].rejection_rate,
            format_signed(cells[3].mean_diff * 1e4, 3)
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{minipage}}{{0.95\\linewidth}}\\footnotesize");
    println!("\\textit{{Notes:}} Tests $H_0: \\mathbb{{E}}[AV_{{\\text{{base}}}}] = \\mathbb{{E}}[AV_{{\\text{{CCyB}}}}]$ where policy multiplies every bank's equity by $(1 + \\delta)$ while holding total assets fixed. Baseline and policy batches use independent random streams. Under $R = {MC_REPS}$, the 95\\% binomial Monte Carlo band around nominal size 0.050 is $[0.020, 0.080]$.");
    println!("\\end{{minipage}}");
    println!("\\end{{table}}");
    println!("% === END TABLE 2 ===");

    // Table 3: Network Reconstruction Bias (RAS vs MinDens vs True Sparse)
    println!("\n% === BEGIN TABLE 3: RECONSTRUCTION BIAS STUDY ===");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\caption{{Network Reconstruction Bias on Sparse Core-Periphery Graphs ($N = 30$, $M = {RECON_DRAWS}$ Networks)}}");
    println!("\\label{{tab:recon_bias}}");
    println!("\\begin{{tabular}}{{lrrrrr}}");
    println!("\\toprule");
    println!(
        "Contagion Metric & True Mean & RAS Bias & RAS RMSE & MinDens Bias & MinDens RMSE \\\\"
    );
    println!("\\midrule");
    for r in &recon_rows {
        println!(
            "{} & {:.4} & {} & {:.4} & {} & {:.4} \\\\",
            r.label,
            r.mean_true,
            format_signed(r.ras_bias, 4),
            r.ras_rmse,
            format_signed(r.md_bias, 4),
            r.md_rmse
        );
    }
    println!("\\addlinespace");
    println!(
        "Directed Edge Density & {dens_true:.4} & {} & --- & {} & --- \\\\",
        format_signed(dens_ras - dens_true, 4),
        format_signed(dens_md - dens_true, 4)
    );
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{minipage}}{{0.95\\linewidth}}\\footnotesize");
    println!("\\textit{{Notes:}} Ground-truth graphs have 3 core and 27 peripheral banks with 1--2 sparse core connections per periphery side. Core bank 0 receives a 50\\% DebtRank shock and zero external-asset recovery baseline in clearing ($\\alpha = \\beta = 0.85$). Max-Entropy RAS disperses exposures across nearly all $N(N-1)$ links; Minimum-Density concentrates bilateral claims onto sparse core--periphery trees.");
    println!("\\end{{minipage}}");
    println!("\\end{{table}}");
    println!("% === END TABLE 3 ===");

    // -------------------------------------------------------------------------
    // PART II: WORKED EMPIRICAL REPLICATION ON REAL FDIC 2025-12-31 DATA
    // -------------------------------------------------------------------------
    let t_p2 = Instant::now();
    let scale = load_empirical_dataset("scale.csv")?;
    let parity = load_empirical_dataset("parity.csv")?;
    let n_scale = scale.marginals.len();
    let n_parity = parity.marginals.len();
    let z_scale = scale.marginals.total_volume();

    // Pillar 1: RAS vs MinDens on scale.csv (N=500) + Gibbs ensemble on parity.csv (N=50)
    let ras_scale = reconstruct_max_entropy_ras(&scale.marginals, &RasConfig::default())?;
    let md_cfg_det = MinDensConfig {
        selection: MinDensSelectionMode::DeterministicGreedy,
        seed: 42,
        ..MinDensConfig::default()
    };
    let md_scale = reconstruct_min_density(&scale.marginals, &md_cfg_det)?;

    let md_cfg_gibbs = MinDensConfig {
        selection: MinDensSelectionMode::StochasticGibbs {
            propensity_exponent: 1.0,
            explore_prob: 0.05,
        },
        seed: 42,
        ..MinDensConfig::default()
    };
    let gibbs_parity = reconstruct_min_density_ensemble(&parity.marginals, &md_cfg_gibbs, 16)?;

    let net_ras = InterbankNetwork::new(
        ras_scale.matrix.clone(),
        scale.equity.clone(),
        scale.external_assets.clone(),
        Some(scale.total_assets.clone()),
        Some(scale.bank_ids.clone()),
    )?;
    let net_md = InterbankNetwork::new(
        md_scale.matrix.clone(),
        scale.equity.clone(),
        scale.external_assets.clone(),
        Some(scale.total_assets.clone()),
        Some(scale.bank_ids.clone()),
    )?;

    // Pillar 2: DebtRank variants under RAS vs MinDens on scale.csv
    let dr_variants: [(&str, DebtRankVariant); 5] = [
        (
            "Battiston (2012) Single-Pass",
            DebtRankVariant::Battiston2012,
        ),
        (
            "Bardoscia (2015) Linear",
            DebtRankVariant::BardosciaCyclic(ValuationFunction::Linear),
        ),
        (
            "Bardoscia (2016) Exp ($\\alpha = 1$)",
            DebtRankVariant::BardosciaCyclic(ValuationFunction::Exponential { alpha: 1.0 }),
        ),
        (
            "Bardoscia (2016) Exp ($\\alpha = 2$)",
            DebtRankVariant::BardosciaCyclic(ValuationFunction::Exponential { alpha: 2.0 }),
        ),
        (
            "Furfine Threshold ($\\tau = 1$)",
            DebtRankVariant::BardosciaCyclic(ValuationFunction::Threshold { threshold: 1.0 }),
        ),
    ];

    let mut dr_ras_results = Vec::with_capacity(dr_variants.len());
    let mut dr_md_results = Vec::with_capacity(dr_variants.len());
    for &(_, variant) in &dr_variants {
        let cfg = DebtRankConfig {
            variant,
            weights: EconomicWeight::InterbankAssets,
            compute_spectral_radius: true,
            ..DebtRankConfig::default()
        };
        dr_ras_results.push(compute_debtrank(&net_ras, &scale.shock, &cfg)?);
        dr_md_results.push(compute_debtrank(&net_md, &scale.shock, &cfg)?);
    }

    // Individual DebtRank SIB profile on parity.csv (N=50)
    let ras_parity = reconstruct_max_entropy_ras(&parity.marginals, &RasConfig::default())?;
    let net_parity = InterbankNetwork::new(
        ras_parity.matrix,
        parity.equity.clone(),
        parity.external_assets.clone(),
        Some(parity.total_assets.clone()),
        Some(parity.bank_ids.clone()),
    )?;
    let prof_parity =
        compute_individual_debtrank_profile(&net_parity, 0.5, &DebtRankConfig::default())?;
    let mut prof_ranked: Vec<(usize, f64)> = prof_parity
        .bank_debtrank
        .iter()
        .copied()
        .enumerate()
        .collect();
    prof_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Pillar 3: Clearing Bounds & Rescue Consortia on scale.csv
    let clr_params: [(f64, f64); 3] = [(1.0, 1.0), (0.85, 0.85), (0.60, 0.60)];
    let mut clr_ras_rows = Vec::with_capacity(clr_params.len());
    let mut clr_md_rows = Vec::with_capacity(clr_params.len());
    let mut rescue_notes = Vec::new();
    for &(alpha, beta) in &clr_params {
        let b_ras = compute_clearing_bounds(&net_ras, alpha, beta, 1e-12)?;
        let b_md = compute_clearing_bounds(&net_md, alpha, beta, 1e-12)?;
        if alpha < 1.0 {
            let solv_ras: Vec<usize> = (0..n_scale)
                .filter(|&i| !b_ras.greatest.defaulted[i])
                .collect();
            let ev_ras = evaluate_rescue_consortium(&net_ras, &b_ras.greatest, &solv_ras)?;
            let solv_md: Vec<usize> = (0..n_scale)
                .filter(|&i| !b_md.greatest.defaulted[i])
                .collect();
            let ev_md = evaluate_rescue_consortium(&net_md, &b_md.greatest, &solv_md)?;
            rescue_notes.push((alpha, ev_ras, ev_md));
        }
        clr_ras_rows.push((alpha, beta, b_ras));
        clr_md_rows.push((alpha, beta, b_md));
    }

    // Pillar 4: GLT analytical + Student-t5 Policy Counterfactuals on scale.csv
    let det_shock = [-0.05_f64, -0.05_f64, -0.05_f64];
    let glt = run_firesale_linear_glt(&scale.portfolio, &det_shock)?;
    let sum_si = neumaier_sum(&glt.bank_systemicness);
    let additivity_err = (sum_si - glt.aggregate_vulnerability).abs();

    let mut sibs: Vec<(usize, f64, f64, f64)> = (0..n_scale)
        .map(|i| {
            (
                i,
                glt.bank_systemicness[i],
                glt.indirect_vulnerability[i],
                glt.connectedness[i],
            )
        })
        .collect();
    sibs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let port_ccyb = scale_portfolio_equity(&scale.portfolio, 1.15)?;
    let cfg_base = FireSaleConfig::default();
    let cfg_pecking = FireSaleConfig {
        liquidation_rule: LiquidationRule::LiquidityPeckingOrder,
        ..FireSaleConfig::default()
    };
    let cfg_combined = FireSaleConfig {
        liquidation_rule: LiquidationRule::LiquidityPeckingOrder,
        price_impact_model: PriceImpactModel::Exponential,
        ..FireSaleConfig::default()
    };

    let policies: [(&str, &BankPortfolio, &FireSaleConfig, u64); 4] = [
        (
            "Baseline (Prop., Linear)",
            &scale.portfolio,
            &cfg_base,
            2026_1001,
        ),
        (
            "Pecking-Order LCR (Linear)",
            &scale.portfolio,
            &cfg_pecking,
            2026_2002,
        ),
        (
            "CCyB (+15\\% Equity, Linear)",
            &port_ccyb,
            &cfg_base,
            2026_3003,
        ),
        (
            "Combined (CCyB + Peck. + Exp.)",
            &port_ccyb,
            &cfg_combined,
            2026_4004,
        ),
    ];

    let mut policy_results = Vec::with_capacity(policies.len());
    for &(_, port, cfg, seed) in &policies {
        let spec = empirical_shock_spec(EMPIRICAL_MC_SCENARIOS, seed, EMPIRICAL_BOOTSTRAP)?;
        policy_results.push(run_firesale_scenarios(port, cfg, &spec)?);
    }
    let (jb_stat, jb_pval) = jarque_bera_test(&policy_results[0].scenario_av)?;
    let p2_elapsed_s = t_p2.elapsed().as_secs_f64();

    println!(
        "\n[Part II complete in {p2_elapsed_s:.2}s] FDIC 2025-12-31 scale.csv (N={n_scale}, Z={z_scale:.4})"
    );
    println!(
        "  RAS: iter={}, edges={}, density={:.4}, max_row_res={:.3e}, max_col_res={:.3e}",
        ras_scale.iterations,
        ras_scale.active_edges,
        ras_scale.active_edges as f64 / (n_scale * (n_scale - 1)) as f64,
        ras_scale.max_row_residual,
        ras_scale.max_col_residual
    );
    println!(
        "  MinDens: edges={}, density={:.4}, rewirings={}, max_row_res={:.3e}",
        md_scale.active_edges,
        md_scale.active_edges as f64 / (n_scale * (n_scale - 1)) as f64,
        md_scale.rewirings_applied,
        md_scale.max_row_residual
    );
    println!(
        "  Gibbs MinDens Ensemble (parity.csv, N={n_parity}, M=16): mean_edges={:.2}, std_edges={:.2}, best_edges={}",
        gibbs_parity.mean_active_edges,
        gibbs_parity.std_active_edges.unwrap_or(0.0),
        gibbs_parity.best_draw.active_edges
    );
    println!(
        "  GLT (-5% uniform): AV={:.6}, sum(S_i)={sum_si:.6}, |sum(S_i)-AV|={additivity_err:.3e}, rho(G)={:.6}",
        glt.aggregate_vulnerability, glt.amplification_spectral_radius
    );
    println!(
        "  Top 5 GLT SIBs: {}",
        sibs.iter()
            .take(5)
            .map(|(i, si, iv, _)| format!("{}(S={si:.5}, IV={iv:.5})", scale.bank_ids[*i]))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "  Top 3 DebtRank SIBs (parity.csv, N={n_parity}): {}",
        prof_ranked
            .iter()
            .take(3)
            .map(|(i, dr)| format!("{}({dr:.5})", parity.bank_ids[*i]))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("  Baseline AV Jarque-Bera Normality Test: JB={jb_stat:.2}, p={jb_pval:.3e}");
    for (alpha, ev_ras, ev_md) in &rescue_notes {
        println!(
            "  Rescue Consortium (alpha=beta={alpha:.2}): RAS T_req={:.4}, G={:.4}, net={:.4} (IC={}) | MinDens T_req={:.4}, G={:.4}, net={:.4} (IC={})",
            ev_ras.required_injection,
            ev_ras.consortium_gross_benefit,
            ev_ras.net_surplus,
            ev_ras.is_incentive_compatible,
            ev_md.required_injection,
            ev_md.consortium_gross_benefit,
            ev_md.net_surplus,
            ev_md.is_incentive_compatible
        );
    }

    // Table 4: Empirical Contagion Comparison (RAS vs MinDens) — Pillars 2 & 3
    println!("\n% === BEGIN TABLE 4: FDIC CONTAGION & CLEARING (RAS VS MINDENS) ===");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\caption{{Empirical Systemic Contagion on U.S. Wholesale Banks (\\texttt{{scale.csv}}, $N = {n_scale}$, 2025-12-31): Max-Entropy RAS vs.\\ Minimum-Density Bounds}}");
    println!("\\label{{tab:fdic_contagion}}");
    println!("\\begin{{tabular}}{{lrrrr}}");
    println!("\\toprule");
    println!("Model / Specification & RAS ($|E|={}$) & MinDens ($|E|={}$) & Diff (MD $-$ RAS) & $\\rho(\\Lambda)$ (RAS / MD) \\\\", ras_scale.active_edges, md_scale.active_edges);
    println!("\\midrule");
    println!("\\multicolumn{{5}}{{l}}{{\\textit{{Panel A: DebtRank Variants (50\\% Shock to Bank 852218)}}}} \\\\");
    for (idx, &(label, _)) in dr_variants.iter().enumerate() {
        let r = &dr_ras_results[idx];
        let m = &dr_md_results[idx];
        let rho_str = if idx == 1 {
            format!(
                "{:.4} / {:.4}",
                r.spectral_radius.unwrap_or(0.0),
                m.spectral_radius.unwrap_or(0.0)
            )
        } else {
            "---".to_string()
        };
        println!(
            "\\quad {label} & {:.6} & {:.6} & {} & {rho_str} \\\\",
            r.debtrank,
            m.debtrank,
            format_signed(m.debtrank - r.debtrank, 6)
        );
    }
    println!("\\addlinespace");
    println!("\\multicolumn{{5}}{{l}}{{\\textit{{Panel B: Clearing Payments — Greatest Equilibrium Shortfall $S_{{\\text{{tot}}}}/Z$ (Defaults)}}}} \\\\");
    for idx in 0..clr_params.len() {
        let (alpha, _beta, ref br) = clr_ras_rows[idx];
        let (_, _, ref bm) = clr_md_rows[idx];
        let label = if (alpha - 1.0).abs() < 1e-12 {
            "Eisenberg--Noe ($\\alpha=\\beta=1.00$)".to_string()
        } else {
            format!("Rogers--Veraart ($\\alpha=\\beta={alpha:.2}$)")
        };
        let sr = br.greatest.total_shortfall / z_scale;
        let sm = bm.greatest.total_shortfall / z_scale;
        let mult_str = format!(
            "$\\Delta_1$: {:.2e} / {:.2e}",
            br.multiplicity_gap_l1, bm.multiplicity_gap_l1
        );
        println!(
            "\\quad {label} & {:.5} ({}) & {:.5} ({}) & {} & {mult_str} \\\\",
            sr,
            br.greatest.num_total_defaults,
            sm,
            bm.greatest.num_total_defaults,
            format_signed(sm - sr, 5)
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{minipage}}{{0.95\\linewidth}}\\footnotesize");
    println!("\\textit{{Notes:}} Source: FDIC/FFIEC Call Reports and Wholesale Funding (\\texttt{{benchmarks/data/scale.csv}}, 2025-12-31, balanced $Z = {z_scale:.2}$). Parentheses in Panel B show total defaulting banks $|\\mathcal{{D}}(p^+)|$; $\\Delta_1 = \\|p^+ - p^-\\|_1$ is the lattice multiplicity gap.");
    println!("\\end{{minipage}}");
    println!("\\end{{table}}");
    println!("% === END TABLE 4 ===");

    // Table 5: Fire-Sale Macroprudential Policy Counterfactuals (S = 2,000, Student-t5)
    println!("\n% === BEGIN TABLE 5: FIRE-SALE POLICY COUNTERFACTUALS ===");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\caption{{Macroprudential Fire-Sale Policy Counterfactuals ($N = {n_scale}$, $S = {EMPIRICAL_MC_SCENARIOS}$ Student-$t_5$ Scenarios, $B = {EMPIRICAL_BOOTSTRAP}$ Bootstrap Resamples)}}");
    println!("\\label{{tab:fdic_firesale_policy}}");
    println!("\\begin{{tabular}}{{lrrrrrr}}");
    println!("\\toprule");
    println!("Policy Regime & $\\mathbb{{E}}[AV]$ & 95\\% Boot CI & $\\mathrm{{VaR}}_{{95}}$ & $\\mathrm{{ES}}_{{95}}$ & Mean Def. & Welch $t$ ($p$) \\\\");
    println!("\\midrule");
    for (idx, &(label, _, _, _)) in policies.iter().enumerate() {
        let av = &policy_results[idx].aggregate_vulnerability;
        let defs = &policy_results[idx].default_counts;
        let ci_str = match av.bootstrap_mean.as_ref() {
            Some(ci) => format!("[{:.5}, {:.5}]", ci.ci95_lower, ci.ci95_upper),
            None => "---".to_string(),
        };
        let welch_str = if idx == 0 {
            "Ref.".to_string()
        } else {
            let wt = welch_t_test(
                &policy_results[0].scenario_av,
                &policy_results[idx].scenario_av,
            )?;
            if wt.p_value < 1e-4 {
                format!("{:.2} ($<$0.0001)", wt.t_stat)
            } else {
                format!("{:.2} ({:.4})", wt.t_stat, wt.p_value)
            }
        };
        println!(
            "{label} & {:.5} & {ci_str} & {:.5} & {:.5} & {:.2} & {welch_str} \\\\",
            av.mean, av.var_95, av.es_95, defs.mean
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{minipage}}{{0.95\\linewidth}}\\footnotesize");
    println!(
        "\\textit{{Notes:}} Correlated Student-$t_5$ asset shocks ($\\mu = -0.02$, $\\sigma^2 = 0.0009$, off-diag $0.0003$). Baseline $\\mathrm{{AV}}$ rejects normality (Jarque--Bera $= {jb_stat:.2}$, $p = {jb_pval:.2e}$). Welch $t$-statistics compare Baseline minus Policy using independent deterministic scenario streams."
    );
    println!("\\end{{minipage}}");
    println!("\\end{{table}}");
    println!("% === END TABLE 5 ===");

    let total_elapsed = t_start.elapsed().as_secs_f64();
    println!(
        "\nALL REPLICATION TABLES COMPLETE. Total elapsed: {total_elapsed:.2}s (Part I: {p1_elapsed_s:.2}s, Part II: {p2_elapsed_s:.2}s)."
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
