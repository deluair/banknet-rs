//! Comprehensive numerical rigor, mathematical identity, parity, and real empirical
//! FDIC/BIS validation suite for `banknet-core`.

use std::env;
use std::path::PathBuf;

use banknet_core::io::{
    attach_fdic_balance_sheets, build_fdic_firesale_portfolio, build_fdic_wholesale_marginals,
    clearing_bounds_to_json, debtrank_result_to_json, firesale_batch_to_json, glt_result_to_json,
    load_bis_lbs_csv, load_fdic_call_reports_csv, load_fdic_wholesale_csv, mindens_result_to_json,
    ras_result_to_json, CsvStreamReader,
};
use banknet_core::linalg::{
    cholesky_lower, expected_shortfall_sorted, lu_solve, neumaier_sum, quantile_type7_sorted,
    spectral_radius_nonnegative,
};
use banknet_core::{
    chi2_cdf, compute_clearing_bounds, compute_clearing_vector, compute_debtrank,
    compute_individual_debtrank_profile, debtrank_jacobian, evaluate_rescue_consortium, f_cdf,
    jacobi_eigen_symmetric, jarque_bera_test, leverage_matrix, ln_gamma, matrix_inverse,
    normal_cdf, normal_inv_cdf, reconstruct_max_entropy_ras, reconstruct_max_entropy_with_prior,
    reconstruct_min_density, reconstruct_min_density_ensemble, run_firesale_linear_glt,
    run_firesale_scenarios, run_firesale_single, student_t_cdf, welch_t_test, BankPortfolio,
    ClearingConfig, ClearingEquilibrium, CsrMatrix, DebtRankConfig, DebtRankVariant,
    EconomicWeight, FireSaleConfig, InterbankNetwork, LiquidationRule, LuFactorization, Matrix,
    MinDensConfig, MinDensSelectionMode, NetworkMarginals, PriceImpactModel, QrFactorization,
    RasConfig, RasMode, ScenarioShockSpec, ShockDistribution, ValuationFunction, WelfordStats,
    Xoshiro256PlusPlus, Xoshiro256StarStar,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn synthetic_marginals(n: usize, seed: u64, heavy_core: bool) -> NetworkMarginals {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut a = Vec::with_capacity(n);
    let mut l = Vec::with_capacity(n);
    for i in 0..n {
        let scale = if heavy_core && i < (n / 10).max(1) {
            25.0
        } else {
            1.0
        };
        a.push(scale * (5.0 + 95.0 * rng.next_f64()));
        l.push(scale * (5.0 + 95.0 * rng.next_f64()));
    }
    let sa = neumaier_sum(&a);
    let sl = neumaier_sum(&l);
    let ratio = sa / sl;
    for lj in &mut l {
        *lj *= ratio;
    }
    NetworkMarginals::new(a, l, None, 1e-12).expect("synthetic marginals valid")
}

// ============================================================================
// 1. Linear Algebra, Special Functions, Statistics, and PRNG
// ============================================================================

#[test]
fn test_linalg_compensated_sum_lu_qr_cholesky_jacobi_csr() {
    // Neumaier beats naive cancellation on 1e16 + 1 - 1e16
    let vals = [1.0, 1e16, 1.0, -1e16];
    assert_close(neumaier_sum(&vals), 2.0, 1e-12, "neumaier_sum");

    // LU solve, determinant, and inverse
    let a = Matrix::from_vec(3, 3, vec![4.0, 1.0, -1.0, 1.0, 5.0, 2.0, -1.0, 2.0, 6.0])
        .expect("valid matrix");
    let b = vec![5.0, 17.0, 21.0];
    let x = lu_solve(&a, &b).expect("lu solve");
    let ax = a.matvec(&x).expect("matvec");
    for i in 0..3 {
        assert_close(ax[i], b[i], 1e-13, "lu_solve residual");
    }

    let lu = LuFactorization::decompose(&a).expect("lu decomp");
    // Exact det = 4*(30 - 4) - 1*(6 + 2) - 1*(2 + 5) = 104 - 8 - 7 = 89
    assert_close(lu.determinant(), 89.0, 1e-12, "lu determinant");
    let inv = matrix_inverse(&a).expect("matrix_inverse");
    let prod = a.matmul(&inv).expect("matmul");
    for i in 0..3 {
        for j in 0..3 {
            let target = if i == j { 1.0 } else { 0.0 };
            assert_close(prod.get(i, j).unwrap(), target, 1e-13, "A * A^-1");
        }
    }

    // Cholesky factorization of SPD matrix A
    let chol = cholesky_lower(&a).expect("cholesky");
    let recon = chol.matmul(&chol.transpose()).expect("C C^T");
    for i in 0..3 {
        for j in 0..3 {
            assert_close(
                recon.get(i, j).unwrap(),
                a.get(i, j).unwrap(),
                1e-13,
                "cholesky recon",
            );
        }
    }

    // Householder QR and least squares
    let m_rect =
        Matrix::from_vec(4, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0]).expect("rect matrix");
    let qr = QrFactorization::decompose(&m_rect).expect("qr");
    let qr_prod = qr.q().matmul(qr.r()).expect("Q R");
    for i in 0..4 {
        for j in 0..2 {
            assert_close(
                qr_prod.get(i, j).unwrap(),
                m_rect.get(i, j).unwrap(),
                1e-13,
                "Q * R",
            );
        }
    }
    let y_ls = vec![3.0, 5.0, 7.0, 9.0]; // exact line y = 1 + 2x
    let beta_hat = qr.solve_least_squares(&y_ls).expect("lsq");
    assert_close(beta_hat[0], 1.0, 1e-13, "qr lsq intercept");
    assert_close(beta_hat[1], 2.0, 1e-13, "qr lsq slope");

    // Symmetric Jacobi eigensolver
    let eig = jacobi_eigen_symmetric(&a, 1e-14, 100).expect("jacobi");
    assert!(eig.eigenvalues[0] >= eig.eigenvalues[1] && eig.eigenvalues[1] >= eig.eigenvalues[2]);
    // Trace = 4 + 5 + 6 = 15, det = 89
    let trace_eig: f64 = eig.eigenvalues.iter().sum();
    let det_eig: f64 = eig.eigenvalues.iter().product();
    assert_close(trace_eig, 15.0, 1e-12, "jacobi trace");
    assert_close(det_eig, 89.0, 1e-11, "jacobi det");

    // Sparse CSR exact parity with dense Matrix
    let csr = CsrMatrix::from_dense(&a, 0.0);
    let y_csr = csr.matvec(&b).expect("csr matvec");
    let y_dense = a.matvec(&b).expect("dense matvec");
    let yt_csr = csr.matvec_transpose(&b).expect("csr matvec_t");
    let yt_dense = a.matvec_transpose(&b).expect("dense matvec_t");
    for i in 0..3 {
        assert_close(y_csr[i], y_dense[i], 1e-14, "csr matvec");
        assert_close(yt_csr[i], yt_dense[i], 1e-14, "csr matvec_t");
    }
}

#[test]
fn test_spectral_radius_edge_cases() {
    // Nilpotent / DAG matrix: exact rho = 0
    let dag = Matrix::from_vec(3, 3, vec![0.0, 2.0, 3.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0]).unwrap();
    let rho_dag = spectral_radius_nonnegative(&dag, 1e-12, 1000).unwrap();
    assert_close(rho_dag, 0.0, 1e-14, "DAG spectral radius");

    // Periodic 2-cycle: [[0, 4], [9, 0]] -> exact rho = sqrt(36) = 6
    let cyc = Matrix::from_vec(2, 2, vec![0.0, 4.0, 9.0, 0.0]).unwrap();
    let rho_cyc = spectral_radius_nonnegative(&cyc, 1e-12, 5000).unwrap();
    assert_close(rho_cyc, 6.0, 1e-11, "periodic 2-cycle spectral radius");

    // Reducible block-triangular matrix: block 1 has rho=2, block 2 has rho=5
    let red = Matrix::from_vec(
        4,
        4,
        vec![
            0.0, 2.0, 10.0, 0.0, 2.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 5.0, 0.0,
        ],
    )
    .unwrap();
    let rho_red = spectral_radius_nonnegative(&red, 1e-12, 5000).unwrap();
    assert_close(rho_red, 5.0, 1e-11, "reducible SCC spectral radius");
}

#[test]
fn test_special_functions_distributions_and_rng() {
    assert_close(
        ln_gamma(0.5).unwrap(),
        std::f64::consts::PI.sqrt().ln(),
        1e-13,
        "ln_gamma(0.5)",
    );
    assert_close(ln_gamma(6.0).unwrap(), 120.0_f64.ln(), 1e-13, "ln_gamma(6)");

    assert_close(normal_cdf(0.0), 0.5, 1e-15, "normal_cdf(0)");
    assert_close(
        normal_cdf(1.959_963_984_540_054),
        0.975,
        1e-13,
        "normal_cdf(1.96)",
    );
    for &p in &[1e-6, 0.01, 0.025, 0.25, 0.5, 0.75, 0.975, 0.99, 1.0 - 1e-6] {
        let z = normal_inv_cdf(p).unwrap();
        assert_close(normal_cdf(z), p, 1e-12, "normal_inv_cdf roundtrip");
    }

    assert_close(student_t_cdf(0.0, 5.0).unwrap(), 0.5, 1e-14, "t_cdf(0)");
    // t_{df=1} is Cauchy: F(1) = 0.75
    assert_close(
        student_t_cdf(1.0, 1.0).unwrap(),
        0.75,
        1e-12,
        "cauchy t_cdf(1)",
    );
    assert_close(
        chi2_cdf(3.841_458_820_694_124, 1.0).unwrap(),
        0.95,
        1e-12,
        "chi2_cdf(3.8415, 1)",
    );
    // F reciprocity: F_{d1, d2}(x) + F_{d2, d1}(1/x) = 1
    let f1 = f_cdf(2.5, 4.0, 10.0).unwrap();
    let f2 = f_cdf(1.0 / 2.5, 10.0, 4.0).unwrap();
    assert_close(f1 + f2, 1.0, 1e-13, "F-distribution reciprocity");

    // Welford, quantiles, ES, Welch t-test, Jarque-Bera
    let sample = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let w = WelfordStats::from_slice(&sample).unwrap();
    assert_close(w.mean().unwrap(), 5.5, 1e-14, "mean");
    assert_close(
        w.sample_variance().unwrap(),
        9.166_666_666_666_666,
        1e-13,
        "var",
    );
    assert_close(
        quantile_type7_sorted(&sample, 0.5).unwrap(),
        5.5,
        1e-14,
        "median",
    );
    assert_close(
        expected_shortfall_sorted(&sample, 0.8).unwrap(),
        9.5,
        1e-14,
        "ES_80",
    );

    let a_s = [10.0, 11.0, 12.0, 13.0, 14.0];
    let b_s = [1.0, 2.0, 3.0, 4.0, 5.0];
    let wt = welch_t_test(&a_s, &b_s).unwrap();
    assert_close(wt.mean_diff, 9.0, 1e-14, "welch diff");
    assert!(wt.p_value < 1e-4);

    let (jb, jb_p) = jarque_bera_test(&sample).unwrap();
    assert!(jb >= 0.0 && (0.0..=1.0).contains(&jb_p));

    // RNG Xoshiro256** and Beta/Dirichlet/Student-t samplers
    let mut rng_ss = Xoshiro256StarStar::from_seed(12345);
    let mut sum_beta = 0.0;
    for _ in 0..2000 {
        let b = rng_ss.beta(2.0, 5.0).unwrap();
        assert!((0.0..=1.0).contains(&b));
        sum_beta += b;
    }
    assert!(((sum_beta / 2000.0) - (2.0 / 7.0)).abs() < 0.02);
}

// ============================================================================
// 2. Maximum-Entropy RAS & Minimum-Density Reconstruction
// ============================================================================

#[test]
fn test_ras_prior_invariance_modes_and_extreme_dispersion() {
    let marg = synthetic_marginals(25, 101, true);
    let cfg_log = RasConfig::default();
    let res_log = reconstruct_max_entropy_ras(&marg, &cfg_log).expect("RAS log domain");

    let max_m = marg
        .assets
        .iter()
        .chain(marg.liabilities.iter())
        .fold(0.0_f64, |acc, &v| acc.max(v));
    assert!(
        res_log.max_row_residual <= 1e-12 * max_m + 1e-12,
        "row residual {} > rel tol",
        res_log.max_row_residual
    );
    assert!(
        res_log.max_col_residual <= 1e-12 * max_m + 1e-12,
        "col residual {} > rel tol",
        res_log.max_col_residual
    );
    assert_eq!(res_log.active_edges, 25 * 24);
    for i in 0..25 {
        assert_close(
            res_log.matrix.get(i, i).unwrap(),
            0.0,
            1e-15,
            "RAS zero diag",
        );
    }

    // Multiplicative mode must match LogDomain to < 1e-10
    let cfg_mul = RasConfig {
        mode: RasMode::Multiplicative,
        ..RasConfig::default()
    };
    let res_mul = reconstruct_max_entropy_ras(&marg, &cfg_mul).expect("RAS multiplicative");
    for i in 0..25 {
        for j in 0..25 {
            assert_close(
                res_log.matrix.get(i, j).unwrap(),
                res_mul.matrix.get(i, j).unwrap(),
                1e-10,
                "LogDomain vs Multiplicative RAS parity",
            );
        }
    }

    // Prior Invariance Lemma: independence prior P_ij = (a_i * l_j / Z) * 1_{i != j}
    let z = marg.total_volume();
    let mut indep_prior = Matrix::zeros(25, 25);
    for i in 0..25 {
        for j in 0..25 {
            if i != j {
                indep_prior
                    .set(i, j, marg.assets[i] * marg.liabilities[j] / z)
                    .unwrap();
            }
        }
    }
    let res_indep =
        reconstruct_max_entropy_with_prior(&marg, &indep_prior, &cfg_log).expect("RAS indep");
    for i in 0..25 {
        for j in 0..25 {
            assert_close(
                res_log.matrix.get(i, j).unwrap(),
                res_indep.matrix.get(i, j).unwrap(),
                1e-10,
                "Prior Invariance Lemma",
            );
        }
    }

    // Extreme bank-size dispersion (10^6x ratio): LogDomain remains accurate
    let a_ext = vec![1e6, 9e5, 8e5, 1e3, 1.0];
    let l_ext = vec![8e5, 9e5, 1e6, 1e3, 1.0];
    let sa = neumaier_sum(&a_ext);
    let marg_ext = NetworkMarginals::new(a_ext, l_ext, None, 1e-12).unwrap();
    let res_ext = reconstruct_max_entropy_ras(&marg_ext, &cfg_log).unwrap();
    assert!(res_ext.max_row_residual <= 1e-11 * sa);
    assert!(res_ext.max_col_residual <= 1e-11 * sa);

    // Exact star boundary: a_0 + l_0 = Z
    let a_star = vec![60.0, 20.0, 15.0, 5.0];
    let l_star = vec![40.0, 30.0, 20.0, 10.0]; // a_0 + l_0 = 100 = Z
    let marg_star = NetworkMarginals::new(a_star, l_star, None, 1e-12).unwrap();
    let res_star = reconstruct_max_entropy_ras(&marg_star, &cfg_log).unwrap();
    assert_close(
        res_star.matrix.get(0, 1).unwrap(),
        30.0,
        1e-13,
        "star (0,1)",
    );
    assert_close(
        res_star.matrix.get(1, 0).unwrap(),
        20.0,
        1e-13,
        "star (1,0)",
    );
    assert_close(
        res_star.matrix.get(1, 2).unwrap(),
        0.0,
        1e-15,
        "star off-center zero",
    );
    assert_close(res_star.max_row_residual, 0.0, 1e-13, "star row residual");
}

#[test]
fn test_mindens_sparsity_rewiring_refinement_and_ensemble() {
    let marg = synthetic_marginals(30, 202, true);
    let cfg = MinDensConfig {
        selection: MinDensSelectionMode::DeterministicGreedy,
        refinement_steps: 250,
        seed: 77,
        ..MinDensConfig::default()
    };
    let md = reconstruct_min_density(&marg, &cfg).expect("MinDens greedy");

    assert!(md.max_row_residual <= 1e-11);
    assert!(md.max_col_residual <= 1e-11);
    // Extreme-point sparsity bound: <= 2N - 1 (or <= 2N + small rewiring)
    assert!(md.active_edges <= 2 * 30);
    for i in 0..30 {
        assert_close(
            md.matrix.get(i, i).unwrap(),
            0.0,
            1e-15,
            "MinDens zero diag",
        );
    }

    // Construct explicit self-loop impasse case to exercise Lemma 2.2 augmenting rewiring:
    // Bank 0 has a_0 = 40, l_0 = 40; Bank 1 has a_1 = 30, l_1 = 30; Bank 2 has a_2 = 30, l_2 = 30.
    // Wait: if Bank 1 pairs with Bank 2 (30 -> 30) and Bank 2 pairs with Bank 1 (30 -> 30),
    // Bank 0 is left alone with AD_0 = 40, LD_0 = 40!
    // Force Bank 1 & 2 to have higher Q than Bank 0 by making Bank 0 medium and Bank 1,2 extreme:
    let a_imp = vec![50.0, 100.0, 10.0, 10.0];
    let l_imp = vec![50.0, 10.0, 100.0, 10.0];
    let marg_imp = NetworkMarginals::new(a_imp, l_imp, None, 1e-12).unwrap();
    let md_imp = reconstruct_min_density(&marg_imp, &MinDensConfig::default()).unwrap();
    assert!(md_imp.max_row_residual <= 1e-12);
    assert!(md_imp.max_col_residual <= 1e-12);
    for i in 0..4 {
        assert_close(
            md_imp.matrix.get(i, i).unwrap(),
            0.0,
            1e-15,
            "impasse zero diag",
        );
    }

    // Stochastic Gibbs parallel ensemble
    let cfg_stoch = MinDensConfig {
        selection: MinDensSelectionMode::StochasticGibbs {
            propensity_exponent: 1.0,
            explore_prob: 0.05,
        },
        refinement_steps: 50,
        seed: 999,
        ..MinDensConfig::default()
    };
    let ens1 = reconstruct_min_density_ensemble(&marg, &cfg_stoch, 16).unwrap();
    let ens2 = reconstruct_min_density_ensemble(&marg, &cfg_stoch, 16).unwrap();
    assert_eq!(ens1.best_draw.active_edges, ens2.best_draw.active_edges);
    assert_close(
        ens1.mean_active_edges,
        ens2.mean_active_edges,
        1e-14,
        "ensemble determinism",
    );
    let mean_rs = ens1.mean_matrix.row_sums();
    for i in 0..30 {
        assert_close(mean_rs[i], marg.assets[i], 1e-10, "ensemble mean row sum");
    }

    // JSON serialization smoke test
    assert!(mindens_result_to_json(&md).contains("minimum_density"));
    let ras = reconstruct_max_entropy_ras(&marg, &RasConfig::default()).unwrap();
    assert!(ras_result_to_json(&ras).contains("max_entropy_ras"));
    assert!(md.active_edges < ras.active_edges);
}

// ============================================================================
// 3. Linear & Nonlinear DebtRank (Battiston 2012 & Bardoscia 2015/2016)
// ============================================================================

#[test]
fn test_debtrank_battiston_leontief_nonlinear_jacobian_and_profile() {
    // 3-bank directed ring: 0 lends 4 to 1, 1 lends 4 to 2, 2 lends 4 to 0; equity = [10, 10, 10]
    // Lambda_ij = 0.4 on the ring -> spectral radius rho(Lambda) = 0.4 < 1.
    let claims = Matrix::from_vec(3, 3, vec![0.0, 4.0, 0.0, 0.0, 0.0, 4.0, 4.0, 0.0, 0.0]).unwrap();
    let net = InterbankNetwork::new(
        claims,
        vec![10.0, 10.0, 10.0],
        vec![20.0, 20.0, 20.0],
        None,
        None,
    )
    .unwrap();

    // Shock bank 1 by 0.25 -> h(0) = [0, 0.25, 0]
    let shock = [0.0, 0.25, 0.0];

    // 1. Battiston (2012) single-pass:
    // t=0: D={1}, h=[0, 0.25, 0]
    // t=1: bank 0 gets W_{0,1}*0.25 = 0.4*0.25 = 0.10; bank 1 -> I; D={0}
    // t=2: bank 2 gets W_{2,0}*0.10 = 0.4*0.10 = 0.04; bank 0 -> I; D={2}
    // t=3: bank 1 gets W_{1,2}*0.04 = 0.016 -> h_1 = 0.266; bank 2 -> I; D={} -> stop!
    let cfg_bat = DebtRankConfig {
        variant: DebtRankVariant::Battiston2012,
        weights: EconomicWeight::Uniform,
        ..DebtRankConfig::default()
    };
    let res_bat = compute_debtrank(&net, &shock, &cfg_bat).unwrap();
    assert_close(res_bat.final_distress[0], 0.10, 1e-13, "Battiston h_0");
    assert_close(res_bat.final_distress[1], 0.266, 1e-13, "Battiston h_1");
    assert_close(res_bat.final_distress[2], 0.04, 1e-13, "Battiston h_2");
    assert_close(
        res_bat.spectral_radius.unwrap(),
        0.4,
        1e-12,
        "spectral radius",
    );

    // 2. Bardoscia (2015) Linear Cyclic vs Exact Leontief (I - Lambda)^{-1} h(0)
    let cfg_lin = DebtRankConfig {
        variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Linear),
        weights: EconomicWeight::Uniform,
        tol: 1e-14,
        ..DebtRankConfig::default()
    };
    let res_lin = compute_debtrank(&net, &shock, &cfg_lin).unwrap();
    let lam = leverage_matrix(&net, false).unwrap();
    let mut i_minus_lam = Matrix::identity(3);
    for i in 0..3 {
        for j in 0..3 {
            i_minus_lam
                .set(
                    i,
                    j,
                    i_minus_lam.get(i, j).unwrap() - lam.get(i, j).unwrap(),
                )
                .unwrap();
        }
    }
    let h_leontief = lu_solve(&i_minus_lam, &shock).unwrap();
    for i in 0..3 {
        assert_close(
            res_lin.final_distress[i],
            h_leontief[i],
            1e-12,
            "Bardoscia Linear vs Leontief exact parity",
        );
    }

    // 3. Nonlinear valuation monotonicity & special cases
    let res_exp0 = compute_debtrank(
        &net,
        &shock,
        &DebtRankConfig {
            variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Exponential {
                alpha: 0.0,
            }),
            weights: EconomicWeight::Uniform,
            tol: 1e-14,
            ..DebtRankConfig::default()
        },
    )
    .unwrap();
    let res_pow1 = compute_debtrank(
        &net,
        &shock,
        &DebtRankConfig {
            variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::PowerLaw { gamma: 1.0 }),
            weights: EconomicWeight::Uniform,
            tol: 1e-14,
            ..DebtRankConfig::default()
        },
    )
    .unwrap();
    let res_exp2 = compute_debtrank(
        &net,
        &shock,
        &DebtRankConfig {
            variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Exponential {
                alpha: 2.0,
            }),
            weights: EconomicWeight::Uniform,
            tol: 1e-14,
            ..DebtRankConfig::default()
        },
    )
    .unwrap();
    let res_furf = compute_debtrank(
        &net,
        &shock,
        &DebtRankConfig {
            variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Threshold {
                threshold: 1.0,
            }),
            weights: EconomicWeight::Uniform,
            tol: 1e-14,
            ..DebtRankConfig::default()
        },
    )
    .unwrap();
    assert_close(res_exp0.debtrank, res_lin.debtrank, 1e-13, "Exp(0)==Linear");
    assert_close(res_pow1.debtrank, res_lin.debtrank, 1e-13, "Pow(1)==Linear");
    assert!(res_furf.debtrank <= res_exp2.debtrank + 1e-15);
    assert!(res_exp2.debtrank <= res_lin.debtrank + 1e-15);

    // 4. Jacobian check against finite difference
    let (unsat, jac) = debtrank_jacobian(&net, &res_lin).unwrap();
    assert_eq!(unsat, vec![0, 1, 2]);
    let eps = 1e-6;
    let shock_pert = [0.0, 0.25 + eps, 0.0];
    let res_pert = compute_debtrank(&net, &shock_pert, &cfg_lin).unwrap();
    for i in 0..3 {
        let fd = (res_pert.final_distress[i] - res_lin.final_distress[i]) / eps;
        assert_close(jac.get(i, 1).unwrap(), fd, 1e-8, "DebtRank Jacobian FD");
    }

    // 5. Parallel individual profile matches sequential runs identically
    let profile = compute_individual_debtrank_profile(&net, 0.5, &cfg_lin).unwrap();
    for j in 0..3 {
        let mut ej = vec![0.0; 3];
        ej[j] = 0.5;
        let single = compute_debtrank(&net, &ej, &cfg_lin).unwrap();
        assert_close(
            profile.bank_debtrank[j],
            single.debtrank,
            1e-13,
            "profile vs single",
        );
    }
    assert!(debtrank_result_to_json(&res_lin).contains("debtrank"));
}

// ============================================================================
// 4. Rogers & Veraart (2013) & Eisenberg & Noe (2001) Clearing
// ============================================================================

#[test]
fn test_clearing_eisenberg_noe_multiplicity_and_rescue() {
    // 1. Classic 2-bank symmetric equilibrium multiplicity (Rogers & Veraart 2013):
    // X_01 = X_10 = 10 => L_01 = L_10 = 10, p_bar = [10, 10], e = [1, 1], alpha = beta = 0.5
    // p^+ = [10, 10] (0 defaults), p^- = [1, 1] (2 defaults), L1 gap = 18.
    let claims2 = Matrix::from_vec(2, 2, vec![0.0, 10.0, 10.0, 0.0]).unwrap();
    let net2 = InterbankNetwork::new(claims2, vec![1.0, 1.0], vec![1.0, 1.0], None, None).unwrap();
    let bounds = compute_clearing_bounds(&net2, 0.5, 0.5, 1e-12).unwrap();
    assert_close(bounds.greatest.payments[0], 10.0, 1e-12, "RV p^+_0");
    assert_close(bounds.greatest.payments[1], 10.0, 1e-12, "RV p^+_1");
    assert_eq!(bounds.greatest.num_total_defaults, 0);
    assert_close(bounds.least.payments[0], 1.0, 1e-12, "RV p^-_0");
    assert_close(bounds.least.payments[1], 1.0, 1e-12, "RV p^-_1");
    assert_eq!(bounds.least.num_total_defaults, 2);
    assert_close(
        bounds.multiplicity_gap_l1,
        18.0,
        1e-12,
        "multiplicity gap L1",
    );
    assert_eq!(bounds.excess_defaults, 2);
    assert!(bounds.greatest.fixed_point_residual <= 1e-12);
    assert!(bounds.least.fixed_point_residual <= 1e-12);
    assert!(clearing_bounds_to_json(&bounds).contains("multiplicity_gap_l1"));

    // 2. Eisenberg-Noe (alpha=beta=1) contagious 3-bank chain:
    // Bank 0 owes 10 to Bank 1; Bank 1 owes 10 to Bank 2; Bank 2 owes 0.
    // Claims X: X[1,0]=10 (bank 1 has claim on 0), X[2,1]=10 (bank 2 has claim on 1).
    // External assets e = [4, 3, 20].
    // Wave 1: Bank 0 has 4 < 10 -> defaults (fundamental), pays 4.
    // Wave 2: Bank 1 has e_1 + inflow = 3 + 4 = 7 < 10 -> defaults (contagious), pays 7.
    // Bank 2 owes 0 -> solvent, post-clearing equity = 20 + 7 = 27.
    let claims3 =
        Matrix::from_vec(3, 3, vec![0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0, 0.0]).unwrap();
    let net3 = InterbankNetwork::new(
        claims3,
        vec![1.0, 1.0, 20.0],
        vec![4.0, 3.0, 20.0],
        None,
        None,
    )
    .unwrap();
    let en = compute_clearing_vector(&net3, &ClearingConfig::eisenberg_noe()).unwrap();
    assert_close(en.payments[0], 4.0, 1e-13, "EN p_0");
    assert_close(en.payments[1], 7.0, 1e-13, "EN p_1");
    assert_close(en.payments[2], 0.0, 1e-13, "EN p_2");
    assert_eq!(en.num_fundamental_defaults, 1);
    assert_eq!(en.num_contagious_defaults, 1);
    assert_eq!(en.default_wave, vec![1, 2, 0]);
    assert_close(en.external_default_cost, 0.0, 1e-14, "EN zero default cost");

    // 3. Rogers-Veraart rescue consortium profitability (Prop 4.1):
    // Bank 0 owes 10 to Bank 1; e_0 = 9.0, e_1 = 20.0; alpha = 0.5, beta = 0.5.
    // Without rescue: Bank 0 defaults, pays alpha * e_0 = 4.5 => shortfall = 5.5, deadweight cost = 4.5.
    // With rescue by Bank 1: required injection tau_0 = 10 - 9 = 1.0; Bank 1 gain = 10 - 4.5 = 5.5.
    // Net surplus = 5.5 - 1.0 = +4.5 > 0 => strictly incentive-compatible!
    let claims_r = Matrix::from_vec(2, 2, vec![0.0, 0.0, 10.0, 0.0]).unwrap();
    let net_r =
        InterbankNetwork::new(claims_r, vec![1.0, 20.0], vec![9.0, 20.0], None, None).unwrap();
    let rv = compute_clearing_vector(&net_r, &ClearingConfig::rogers_veraart(0.5, 0.5)).unwrap();
    assert_close(rv.payments[0], 4.5, 1e-13, "RV default payment");
    assert_close(rv.external_default_cost, 4.5, 1e-13, "RV external cost");
    let rescue = evaluate_rescue_consortium(&net_r, &rv, &[1]).unwrap();
    assert_close(rescue.required_injection, 1.0, 1e-13, "rescue tau");
    assert_close(rescue.consortium_gross_benefit, 5.5, 1e-13, "rescue G(M)");
    assert_close(rescue.net_surplus, 4.5, 1e-13, "rescue net surplus");
    assert!(rescue.is_incentive_compatible);

    // 4. Closed zero-equity cycle with beta = 1 (singular block fallback)
    let claims_sing = Matrix::from_vec(2, 2, vec![0.0, 10.0, 10.0, 0.0]).unwrap();
    let net_sing =
        InterbankNetwork::new(claims_sing, vec![0.0, 0.0], vec![0.0, 0.0], None, None).unwrap();
    let sing_hi = compute_clearing_vector(&net_sing, &ClearingConfig::eisenberg_noe()).unwrap();
    let sing_lo = compute_clearing_vector(
        &net_sing,
        &ClearingConfig {
            equilibrium: ClearingEquilibrium::Least,
            ..ClearingConfig::eisenberg_noe()
        },
    )
    .unwrap();
    assert_close(sing_hi.payments[0], 10.0, 1e-12, "singular beta=1 p^+");
    assert_close(sing_lo.payments[0], 0.0, 1e-12, "singular beta=1 p^-");

    // 5. Heterogeneous N=50 core-periphery network: exact lattice ordering p^- <= p^+ and
    // exact parity of Least solver against pure monotone upward Tarski iteration from p^(0) = 0.
    let marg50 = synthetic_marginals(50, 42, true);
    let ras50 = reconstruct_max_entropy_ras(&marg50, &RasConfig::default()).unwrap();
    let a50 = ras50.matrix.row_sums();
    let eq50: Vec<f64> = a50.iter().map(|&ai| (0.25 * ai).max(1.0)).collect();
    let ext50: Vec<f64> = a50.iter().map(|&ai| 0.30 * ai).collect();
    let net50 = InterbankNetwork::new(ras50.matrix, eq50, ext50.clone(), None, None).unwrap();
    let b50 = compute_clearing_bounds(&net50, 0.85, 0.85, 1e-12).unwrap();

    assert!(
        b50.greatest.fixed_point_residual <= 1e-11,
        "N=50 p^+ fp_res={:.3e}",
        b50.greatest.fixed_point_residual
    );
    assert!(
        b50.least.fixed_point_residual <= 1e-11,
        "N=50 p^- fp_res={:.3e}",
        b50.least.fixed_point_residual
    );
    assert!(
        b50.least.num_total_defaults >= b50.greatest.num_total_defaults,
        "p^- defaults ({}) must be >= p^+ defaults ({})",
        b50.least.num_total_defaults,
        b50.greatest.num_total_defaults
    );
    assert!(
        b50.least.total_shortfall >= b50.greatest.total_shortfall - 1e-11,
        "p^- shortfall ({}) must be >= p^+ shortfall ({})",
        b50.least.total_shortfall,
        b50.greatest.total_shortfall
    );
    for i in 0..50 {
        assert!(
            b50.least.payments[i] <= b50.greatest.payments[i] + 1e-11,
            "lattice violation at bank {i}: p^-={} > p^+={}",
            b50.least.payments[i],
            b50.greatest.payments[i]
        );
    }

    // Independent pure upward Tarski verification from p^(0) = 0
    let p_bar50 = net50.interbank_liabilities();
    let mut pi_t50 = Matrix::zeros(50, 50);
    for i in 0..50 {
        for (j, &p_bar_j) in p_bar50.iter().enumerate().take(50) {
            if i != j && p_bar_j > 0.0 {
                pi_t50
                    .set(i, j, net50.claims.get(i, j).unwrap() / p_bar_j)
                    .unwrap();
            }
        }
    }
    let mut q = vec![0.0_f64; 50];
    for _ in 0..5000 {
        let infl = pi_t50.matvec(&q).unwrap();
        let mut max_d = 0.0_f64;
        for i in 0..50 {
            let next_i = if ext50[i] + infl[i] >= p_bar50[i] {
                p_bar50[i]
            } else {
                (0.85 * ext50[i] + 0.85 * infl[i]).clamp(0.0, p_bar50[i])
            };
            max_d = max_d.max((next_i - q[i]).abs());
            q[i] = next_i;
        }
        if max_d <= 1e-14 {
            break;
        }
    }
    for i in 0..50 {
        assert_close(
            b50.least.payments[i],
            q[i],
            1e-11,
            "N=50 Least vs pure upward Tarski parity",
        );
    }
}

// ============================================================================
// 5. Greenwood–Landier–Thesmar (2015) Fire-Sale Cascades & 1,000-Scenario MC
// ============================================================================

#[test]
fn test_firesale_glt_identities_dynamic_pecking_and_parallel_mc() {
    // 4-bank portfolio across 3 illiquid asset classes (bank 3 is all-equity: b_3 = 0)
    let total_assets = vec![1000.0, 600.0, 400.0, 200.0];
    let equity = vec![100.0, 60.0, 50.0, 200.0];
    let m = Matrix::from_vec(
        4,
        3,
        vec![
            0.50, 0.30, 0.15, 0.40, 0.40, 0.10, 0.20, 0.30, 0.45, 0.30, 0.30, 0.30,
        ],
    )
    .unwrap();
    let price_impact = vec![1e-5, 2e-5, 5e-5];
    let port = BankPortfolio::new(total_assets, equity, m, price_impact, None, None).unwrap();
    let shock = [-0.04, -0.02, -0.05];

    // 1. Exact GLT analytical identities
    let glt = run_firesale_linear_glt(&port, &shock).unwrap();
    let sum_sys = neumaier_sum(&glt.bank_systemicness);
    assert_close(
        sum_sys,
        glt.aggregate_vulnerability,
        1e-13,
        "Exact GLT additivity sum(S_i) == AV",
    );
    // All-equity bank 3 has zero fire sales and zero systemicness
    assert_close(
        glt.bank_net_purchases[3],
        0.0,
        1e-15,
        "all-equity zero sales",
    );
    assert_close(glt.bank_systemicness[3], 0.0, 1e-15, "all-equity zero S_i");

    // Gradient finite-difference check
    let eps = 1e-7;
    for k in 0..3 {
        let mut s_plus = shock;
        s_plus[k] += eps;
        let glt_p = run_firesale_linear_glt(&port, &s_plus).unwrap();
        let fd = (glt_p.aggregate_vulnerability - glt.aggregate_vulnerability) / eps;
        assert_close(glt.av_gradient[k], fd, 1e-9, "GLT AV gradient FD");
    }

    // Spectral radius rho(G) cross-check against direct matrix G = L_imp M^T A B M
    let b = port.debt_to_equity();
    let mut g_mat = Matrix::zeros(3, 3);
    for p in 0..3 {
        for q in 0..3 {
            let mut acc = 0.0;
            for i in 0..4 {
                acc += port.price_impact[p]
                    * port.portfolio_weights.get(i, p).unwrap()
                    * port.total_assets[i]
                    * b[i]
                    * port.portfolio_weights.get(i, q).unwrap();
            }
            g_mat.set(p, q, acc).unwrap();
        }
    }
    let rho_direct = spectral_radius_nonnegative(&g_mat, 1e-13, 5000).unwrap();
    assert_close(
        glt.amplification_spectral_radius,
        rho_direct,
        1e-12,
        "GLT spectral radius Jacobi vs power",
    );
    assert!(glt_result_to_json(&glt).contains("aggregate_vulnerability"));

    // 2. Multi-round dynamic cascade: equity identity & LiquidityPeckingOrder <= Proportional
    let res_prop = run_firesale_single(&port, &shock, &FireSaleConfig::default()).unwrap();
    let e0_sum = neumaier_sum(&port.equity);
    let ef_sum = neumaier_sum(&res_prop.final_equity);
    assert_close(
        res_prop.total_equity_loss,
        e0_sum - ef_sum,
        1e-11,
        "dynamic cascade exact equity conservation",
    );
    assert_close(
        res_prop.direct_equity_loss + res_prop.spillover_equity_loss,
        res_prop.total_equity_loss,
        1e-12,
        "direct + spillover == total",
    );

    let cfg_peck = FireSaleConfig {
        liquidation_rule: LiquidationRule::LiquidityPeckingOrder,
        ..FireSaleConfig::default()
    };
    let res_peck = run_firesale_single(&port, &shock, &cfg_peck).unwrap();
    assert!(
        res_peck.spillover_equity_loss <= res_prop.spillover_equity_loss + 1e-12,
        "pecking order should induce <= spillover than proportional"
    );

    let cfg_exp = FireSaleConfig {
        price_impact_model: PriceImpactModel::Exponential,
        ..FireSaleConfig::default()
    };
    let res_exp = run_firesale_single(&port, &shock, &cfg_exp).unwrap();
    for round in &res_exp.round_history {
        for &r in &round.returns {
            assert!(
                r > -1.0,
                "exponential price impact keeps prices strictly positive"
            );
        }
    }

    // 3. Parallel 1,000-scenario Monte Carlo: thread-count invariance & tail-risk ordering
    let cov = Matrix::from_vec(
        3,
        3,
        vec![
            0.0009, 0.0004, 0.0003, 0.0004, 0.0012, 0.0005, 0.0003, 0.0005, 0.0016,
        ],
    )
    .unwrap();
    let spec_1t = ScenarioShockSpec {
        num_scenarios: 1_000,
        distribution: ShockDistribution::MultivariateStudentT {
            mean: vec![-0.02, -0.02, -0.03],
            covariance: cov.clone(),
            df: 5.0,
        },
        master_seed: 20261229,
        num_threads: Some(1),
        bootstrap_resamples: 200,
        min_return_floor: -0.95,
    };
    let spec_4t = ScenarioShockSpec {
        num_threads: Some(4),
        ..spec_1t.clone()
    };
    let mc1 = run_firesale_scenarios(&port, &FireSaleConfig::default(), &spec_1t).unwrap();
    let mc4 = run_firesale_scenarios(&port, &FireSaleConfig::default(), &spec_4t).unwrap();

    assert_eq!(mc1.num_scenarios, 1_000);
    assert_eq!(mc4.threads_used, 4);
    for s in 0..1_000 {
        assert_eq!(
            mc1.scenario_av[s].to_bits(),
            mc4.scenario_av[s].to_bits(),
            "bit-for-bit thread invariance at scenario {s}"
        );
    }
    assert_eq!(
        mc1.aggregate_vulnerability.var_95.to_bits(),
        mc4.aggregate_vulnerability.var_95.to_bits()
    );
    assert_eq!(
        mc1.aggregate_vulnerability.es_95.to_bits(),
        mc4.aggregate_vulnerability.es_95.to_bits()
    );

    // Coherent risk measure ordering
    let av = &mc4.aggregate_vulnerability;
    assert!(av.min <= av.median && av.median <= av.var_90);
    assert!(av.var_90 <= av.var_95 && av.var_95 <= av.var_99);
    assert!(av.var_95 <= av.es_95 && av.es_95 <= av.es_99 && av.es_99 <= av.max);
    let boot = av.bootstrap_es_95.as_ref().expect("bootstrap ES95 present");
    assert!(boot.ci95_lower <= boot.estimate && boot.estimate <= boot.ci95_upper);
    assert!(firesale_batch_to_json(&mc4).contains("aggregate_vulnerability"));
}

// ============================================================================
// 6. Real Empirical Fleet Data Integration Test (BIS LBS + FDIC Wholesale/Call)
// ============================================================================

#[test]
fn test_real_empirical_bis_and_fdic_pipeline() {
    let data_dir = match env::var("REAL_DATA_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => PathBuf::from("/tmp/rust-econ-fleet/real_data"),
    };
    let bis_path = data_dir.join("bis_lbs_real.csv");
    let ws_path = data_dir.join("bank_wholesale_funding_real.csv");
    let cr_path = data_dir.join("fdic_call_reports_real.csv");
    if !bis_path.exists() || !ws_path.exists() || !cr_path.exists() {
        return;
    }

    // Streaming CSV reader check on real BIS LBS file
    let bis_file = std::fs::File::open(&bis_path).unwrap();
    let mut stream = CsvStreamReader::new(std::io::BufReader::new(bis_file)).unwrap();
    let mut streamed_rows = 0usize;
    while stream.next_row().unwrap().is_some() {
        streamed_rows += 1;
    }
    assert_eq!(streamed_rows, 15_000);

    let bis = load_bis_lbs_csv(&bis_path).unwrap();
    assert_eq!(bis.len(), 15_000);

    let ws = load_fdic_wholesale_csv(&ws_path).unwrap();
    assert_eq!(ws.len(), 15_000);

    let cr = load_fdic_call_reports_csv(&cr_path).unwrap();
    assert_eq!(cr.len(), 20_000);

    // Build real FDIC N=50 wholesale marginals on 2025-12-31
    let marg50 = build_fdic_wholesale_marginals(&ws, "2025-12-31", 50, true).unwrap();
    assert_eq!(marg50.len(), 50);

    // Reconstruct via Max-Entropy RAS & Minimum-Density on real FDIC marginals
    let ras = reconstruct_max_entropy_ras(&marg50, &RasConfig::default()).unwrap();
    assert!(ras.max_row_residual <= 1e-10 * marg50.total_volume());
    assert!(ras.max_col_residual <= 1e-10 * marg50.total_volume());

    let md = reconstruct_min_density(&marg50, &MinDensConfig::default()).unwrap();
    assert!(md.max_row_residual <= 1e-10 * marg50.total_volume());
    assert!(md.max_col_residual <= 1e-10 * marg50.total_volume());
    assert!(md.active_edges < ras.active_edges);

    // Attach real FDIC Call Report balance sheets and run DebtRank + Rogers-Veraart clearing
    let net_md = attach_fdic_balance_sheets(&marg50, md.matrix.clone(), &cr, "2025-12-31").unwrap();
    let mut shock = vec![0.0; 50];
    shock[0] = 0.50; // 50% equity shock to largest wholesale borrower
    let dr = compute_debtrank(&net_md, &shock, &DebtRankConfig::default()).unwrap();
    assert!(dr.debtrank >= 0.0 && dr.total_distress >= dr.debtrank);

    let clr_bounds = compute_clearing_bounds(&net_md, 0.85, 0.85, 1e-11).unwrap();
    assert!(clr_bounds.greatest.fixed_point_residual <= 1e-10);
    assert!(clr_bounds.least.fixed_point_residual <= 1e-10);

    // Build real FDIC Call Report + Wholesale fire-sale portfolio and run 200 correlated scenarios
    let port_fdic =
        build_fdic_firesale_portfolio(&cr, &ws, "2025-12-31", 100, [1e-11, 2e-11, 3e-11]).unwrap();
    assert!(port_fdic.num_banks() >= 50);
    let glt_fdic = run_firesale_linear_glt(&port_fdic, &[-0.05, -0.03, -0.02]).unwrap();
    assert_close(
        neumaier_sum(&glt_fdic.bank_systemicness),
        glt_fdic.aggregate_vulnerability,
        1e-12,
        "Real FDIC GLT systemicness additivity",
    );
}
