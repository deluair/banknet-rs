//! Comprehensive integration, analytical parity, finite-difference, Monte Carlo
//! unbiasedness/coverage, invariance, and edge-case robustness tests for `banknet-core`.

use banknet_core::io::{
    parse_csv_line, parse_f64_optional, parse_f64_required, read_matrix_csv, CsvTable,
};
use banknet_core::linalg::{
    cholesky_lower, expected_shortfall_sorted, log_sum_exp, lu_solve, neumaier_sum,
    quantile_type7_sorted,
};
use banknet_core::{
    chi2_cdf, compute_clearing_bounds, compute_clearing_vector, compute_debtrank,
    compute_individual_debtrank_profile, debtrank_jacobian, evaluate_rescue_consortium, f_cdf,
    jacobi_eigen_symmetric, ln_gamma, matrix_inverse, normal_cdf, normal_inv_cdf,
    reconstruct_max_entropy_ras, reconstruct_max_entropy_with_prior, reconstruct_min_density,
    reconstruct_min_density_ensemble, run_firesale_linear_glt, run_firesale_scenarios,
    run_firesale_single, student_t_cdf, BankBalanceSheet, BankPortfolio, ClearingConfig,
    DebtRankConfig, DebtRankVariant, EconomicWeight, FireSaleConfig, InterbankNetwork,
    LiquidationRule, Matrix, MinDensConfig, MinDensSelectionMode, NetworkMarginals,
    PriceImpactModel, QrFactorization, RasConfig, ScenarioShockSpec, ShockDistribution,
    ValuationFunction, WelfordStats, Xoshiro256PlusPlus,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn make_balanced_marginals(n: usize, seed: u64, core_heavy: bool) -> NetworkMarginals {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut a = Vec::with_capacity(n);
    let mut l = Vec::with_capacity(n);
    let n_core = if n >= 10 { (n / 5).max(2) } else { n };
    for i in 0..n {
        let mult = if core_heavy && i < n_core { 4.0 } else { 1.0 };
        a.push(mult * (5.0 + 45.0 * rng.next_f64()));
        l.push(mult * (5.0 + 45.0 * rng.next_f64()));
    }
    let sa = neumaier_sum(&a);
    let sl = neumaier_sum(&l);
    let ratio = sa / sl;
    for lj in &mut l {
        *lj *= ratio;
    }
    let z = neumaier_sum(&a);
    let cap = 0.45 * z;
    for i in 0..n {
        a[i] = a[i].min(cap);
        l[i] = l[i].min(cap);
    }
    let sa2 = neumaier_sum(&a);
    let sl2 = neumaier_sum(&l);
    let ratio2 = sa2 / sl2;
    for lj in &mut l {
        *lj *= ratio2;
    }
    NetworkMarginals::new(a, l, None, 1e-12).expect("balanced marginals")
}

fn permute_vec<T: Clone>(v: &[T], perm: &[usize]) -> Vec<T> {
    perm.iter().map(|&idx| v[idx].clone()).collect()
}

fn permute_matrix(m: &Matrix, row_perm: &[usize], col_perm: &[usize]) -> Matrix {
    let r = row_perm.len();
    let c = col_perm.len();
    let mut out = Matrix::zeros(r, c);
    for (i, &ri) in row_perm.iter().enumerate() {
        for (j, &cj) in col_perm.iter().enumerate() {
            out.set(i, j, m.get(ri, cj).unwrap()).unwrap();
        }
    }
    out
}

// ============================================================================
// A. Exact Closed-Form Analytical Solutions (<= 1e-10)
// ============================================================================

#[test]
fn analytical_ras_uniform_symmetric_exact() {
    for &n in &[2usize, 5, 12] {
        let c = 36.0;
        let a = vec![c; n];
        let l = vec![c; n];
        let marg = NetworkMarginals::new(a, l, None, 1e-14).unwrap();
        let res = reconstruct_max_entropy_ras(&marg, &RasConfig::default()).unwrap();
        let expected = c / ((n - 1) as f64);
        for i in 0..n {
            assert_close(res.matrix.get(i, i).unwrap(), 0.0, 1e-15, "diag zero");
            for j in 0..n {
                if i != j {
                    assert_close(
                        res.matrix.get(i, j).unwrap(),
                        expected,
                        1e-12,
                        "uniform off-diag",
                    );
                }
            }
        }
        // Generalized KL: D_KL(X* || 1_{i!=j}) = sum_{i!=j} (X*_ij * ln(X*_ij) - X*_ij + 1)
        let exact_kl = (n * (n - 1)) as f64 * (expected * expected.ln() - expected + 1.0);
        assert_close(res.kl_divergence, exact_kl, 1e-11, "uniform RAS KL");
    }
}

#[test]
fn analytical_ras_star_network_exact() {
    // Bank 0 is sole intermediary: a_0 + l_0 = Z => unique solution in zero-diagonal polytope
    let a = vec![70.0, 12.0, 18.0, 0.0];
    let l = vec![30.0, 20.0, 25.0, 25.0]; // sum_a = 100, sum_l = 100, a_0 + l_0 = 100
    let marg = NetworkMarginals::new(a, l.clone(), None, 1e-14).unwrap();
    let res = reconstruct_max_entropy_ras(&marg, &RasConfig::default()).unwrap();

    for (j, &lj) in l.iter().enumerate().take(4).skip(1) {
        assert_close(res.matrix.get(0, j).unwrap(), lj, 1e-13, "star out");
    }
    assert_close(res.matrix.get(1, 0).unwrap(), 12.0, 1e-13, "star in 1");
    assert_close(res.matrix.get(2, 0).unwrap(), 18.0, 1e-13, "star in 2");
    assert_close(res.matrix.get(3, 0).unwrap(), 0.0, 1e-15, "star in 3");
    for i in 1..4 {
        for j in 1..4 {
            assert_close(res.matrix.get(i, j).unwrap(), 0.0, 1e-15, "star leaf-leaf");
        }
    }
    assert_close(res.max_row_residual, 0.0, 1e-13, "star row residual");
    assert_close(res.max_col_residual, 0.0, 1e-13, "star col residual");
}

#[test]
fn analytical_ras_zero_volume_exact() {
    let marg = NetworkMarginals::new(vec![0.0; 4], vec![0.0; 4], None, 1e-12).unwrap();
    let res = reconstruct_max_entropy_ras(&marg, &RasConfig::default()).unwrap();
    assert_eq!(res.active_edges, 0);
    assert_eq!(res.iterations, 0);
    assert_close(res.kl_divergence, 0.0, 1e-15, "zero-volume KL");
    assert_close(res.max_row_residual, 0.0, 1e-15, "zero-volume row res");
}

#[test]
fn analytical_mindens_exact_bipartite_and_sparsity_bound() {
    // 2 lenders (rows 0, 1) and 2 borrowers (cols 2, 3): exact bipartite flow needs <= 3 edges
    let a = vec![30.0, 20.0, 0.0, 0.0];
    let l = vec![0.0, 0.0, 25.0, 25.0];
    let marg = NetworkMarginals::new(a, l, None, 1e-12).unwrap();
    let md = reconstruct_min_density(&marg, &MinDensConfig::default()).unwrap();
    assert!(md.active_edges <= 3, "bipartite spanning forest <= 3 edges");
    assert_close(md.max_row_residual, 0.0, 1e-12, "bipartite row residual");
    assert_close(md.max_col_residual, 0.0, 1e-12, "bipartite col residual");
    // Total volume conserved
    let sum_x: f64 = md.matrix.as_slice().iter().sum();
    assert_close(sum_x, 50.0, 1e-12, "bipartite volume");
}

#[test]
fn analytical_debtrank_battiston_and_linear_leontief_exact() {
    // 4-bank network with 2-cycle (0<->1) + downstream tail (2->0, 3->2):
    // X[0,1]=2, X[1,0]=3, X[2,0]=5, X[3,2]=4; equity = [10, 10, 10, 10]
    // Lambda[0,1]=0.2, Lambda[1,0]=0.3, Lambda[2,0]=0.5, Lambda[3,2]=0.4
    // Spectral radius rho(Lambda) = sqrt(0.06) < 1.
    let mut claims = Matrix::zeros(4, 4);
    claims.set(0, 1, 2.0).unwrap();
    claims.set(1, 0, 3.0).unwrap();
    claims.set(2, 0, 5.0).unwrap();
    claims.set(3, 2, 4.0).unwrap();
    let net = InterbankNetwork::new(claims, vec![10.0; 4], vec![10.0; 4], None, None).unwrap();

    // Shock bank 1 by psi_1 = 0.5:
    // Exact linear fixed point:
    // h_1 = 0.5 + 0.3 * h_0
    // h_0 = 0.2 * h_1  => h_1 = 0.5 / (1 - 0.06) = 0.5 / 0.94
    // h_0 = 0.1 / 0.94
    // h_2 = 0.5 * h_0 = 0.05 / 0.94
    // h_3 = 0.4 * h_2 = 0.02 / 0.94
    let shock = [0.0, 0.5, 0.0, 0.0];
    let cfg_lin = DebtRankConfig {
        variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Linear),
        weights: EconomicWeight::Uniform,
        tol: 1e-14,
        ..DebtRankConfig::default()
    };
    let res_lin = compute_debtrank(&net, &shock, &cfg_lin).unwrap();
    let h1_exact = 0.5 / 0.94;
    let h0_exact = 0.1 / 0.94;
    let h2_exact = 0.05 / 0.94;
    let h3_exact = 0.02 / 0.94;
    assert_close(res_lin.final_distress[0], h0_exact, 1e-12, "exact h_0");
    assert_close(res_lin.final_distress[1], h1_exact, 1e-12, "exact h_1");
    assert_close(res_lin.final_distress[2], h2_exact, 1e-12, "exact h_2");
    assert_close(res_lin.final_distress[3], h3_exact, 1e-12, "exact h_3");
    assert_close(
        res_lin.spectral_radius.unwrap(),
        0.06_f64.sqrt(),
        1e-12,
        "exact rho(Lambda)",
    );
    let exact_dr = ((h0_exact + h1_exact + h2_exact + h3_exact) - 0.5) / 4.0;
    assert_close(res_lin.debtrank, exact_dr, 1e-12, "exact uniform DebtRank");

    // Battiston (2012) single-pass on the same network:
    // t=0: D={1}, h=[0, 0.5, 0, 0]
    // t=1: 0 gets 0.2*0.5 = 0.10; 1 -> I; D={0}
    // t=2: 1 gets 0.3*0.10 = 0.03 (but 1 is I, still receives spillover -> h_1 = 0.53);
    //      2 gets 0.5*0.10 = 0.05; 0 -> I; D={2}
    // t=3: 3 gets 0.4*0.05 = 0.02; 2 -> I; D={3}
    // t=4: 3 -> I; D={}
    let cfg_bat = DebtRankConfig {
        variant: DebtRankVariant::Battiston2012,
        weights: EconomicWeight::Uniform,
        ..DebtRankConfig::default()
    };
    let res_bat = compute_debtrank(&net, &shock, &cfg_bat).unwrap();
    assert_close(res_bat.final_distress[0], 0.10, 1e-14, "Battiston h_0");
    assert_close(res_bat.final_distress[1], 0.53, 1e-14, "Battiston h_1");
    assert_close(res_bat.final_distress[2], 0.05, 1e-14, "Battiston h_2");
    assert_close(res_bat.final_distress[3], 0.02, 1e-14, "Battiston h_3");
}

#[test]
fn analytical_debtrank_nonlinear_closed_form() {
    // Directed 2-bank chain: 0 lends 5 to 1; equity=[10, 10] => Lambda[0,1]=0.5.
    // Bank 1 receives shock h_1(0) = 0.4.
    // Bank 0 converges in 1 step: h_0* = Lambda[0,1] * p(0.4).
    let claims = Matrix::from_vec(2, 2, vec![0.0, 5.0, 0.0, 0.0]).unwrap();
    let net =
        InterbankNetwork::new(claims, vec![10.0, 10.0], vec![10.0, 10.0], None, None).unwrap();
    let shock = [0.0, 0.4];

    let exp_res = compute_debtrank(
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
    let expected_h0_exp = 0.5 * 0.4 * (2.0_f64 * (0.4 - 1.0)).exp();
    assert_close(exp_res.final_distress[0], expected_h0_exp, 1e-14, "Exp DAG");

    let pow_res = compute_debtrank(
        &net,
        &shock,
        &DebtRankConfig {
            variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::PowerLaw { gamma: 2.5 }),
            weights: EconomicWeight::Uniform,
            tol: 1e-14,
            ..DebtRankConfig::default()
        },
    )
    .unwrap();
    let expected_h0_pow = 0.5 * 0.4_f64.powf(2.5);
    assert_close(
        pow_res.final_distress[0],
        expected_h0_pow,
        1e-14,
        "Power DAG",
    );

    let thr_res = compute_debtrank(
        &net,
        &shock,
        &DebtRankConfig {
            variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Threshold {
                threshold: 0.35,
            }),
            weights: EconomicWeight::Uniform,
            tol: 1e-14,
            ..DebtRankConfig::default()
        },
    )
    .unwrap();
    assert_close(thr_res.final_distress[0], 0.5, 1e-14, "Threshold triggered");
}

#[test]
fn analytical_clearing_eisenberg_noe_4bank_cascade() {
    // 4-bank cascade:
    // 0 owes 10 to 1; 1 owes 12 to 2; 2 owes 15 to 3; 3 owes 0.
    // Claims X: X[1,0]=10, X[2,1]=12, X[3,2]=15.
    // External assets e = [5, 5, 10, 20].
    // Wave 1: Bank 0: 5 < 10 -> defaults, p_0 = 5.
    // Wave 2: Bank 1: 5 + 5 = 10 < 12 -> defaults, p_1 = 10.
    // Wave 3: Bank 2: 10 + 10 = 20 >= 15 -> solvent! p_2 = 15, E_2^post = 5.
    // Bank 3: p_3 = 0, E_3^post = 20 + 15 = 35.
    let mut claims = Matrix::zeros(4, 4);
    claims.set(1, 0, 10.0).unwrap();
    claims.set(2, 1, 12.0).unwrap();
    claims.set(3, 2, 15.0).unwrap();
    let net = InterbankNetwork::new(
        claims,
        vec![2.0, 2.0, 5.0, 20.0],
        vec![5.0, 5.0, 10.0, 20.0],
        None,
        None,
    )
    .unwrap();
    let res = compute_clearing_vector(&net, &ClearingConfig::eisenberg_noe()).unwrap();
    assert_close(res.payments[0], 5.0, 1e-13, "p_0");
    assert_close(res.payments[1], 10.0, 1e-13, "p_1");
    assert_close(res.payments[2], 15.0, 1e-13, "p_2");
    assert_close(res.payments[3], 0.0, 1e-15, "p_3");
    assert_eq!(res.default_wave, vec![1, 2, 0, 0]);
    assert_close(res.post_clearing_equity[2], 5.0, 1e-13, "E_2 post");
    assert_close(res.post_clearing_equity[3], 35.0, 1e-13, "E_3 post");
    assert_close(res.total_shortfall, 7.0, 1e-13, "total shortfall");
}

#[test]
fn analytical_clearing_rogers_veraart_ring_multiplicity_closed_form() {
    // Symmetric 4-bank directed cycle: X[i, (i+1)%4] = 10, p_bar = [10, 10, 10, 10].
    // External assets e = [2, 2, 2, 2], alpha = 0.7, beta = 0.6.
    // Greatest equilibrium p^+: all solvent since e_i + 10 = 12 >= 10 => p^+ = [10, 10, 10, 10].
    // Least equilibrium p^-: all default symmetrically since alpha*e < 10 and beta < 1:
    //   p^- = alpha * e + beta * p^- => p^- = alpha * e / (1 - beta) = 0.7 * 2 / 0.4 = 3.5.
    // Verify e + p^- = 2 + 3.5 = 5.5 < 10 (strictly defaulting!).
    let mut claims = Matrix::zeros(4, 4);
    for i in 0..4 {
        claims.set(i, (i + 1) % 4, 10.0).unwrap();
    }
    let net = InterbankNetwork::new(claims, vec![2.0; 4], vec![2.0; 4], None, None).unwrap();
    let bounds = compute_clearing_bounds(&net, 0.7, 0.6, 1e-13).unwrap();
    let expected_p_minus = (0.7 * 2.0) / (1.0 - 0.6);
    for i in 0..4 {
        assert_close(bounds.greatest.payments[i], 10.0, 1e-12, "ring p^+");
        assert_close(
            bounds.least.payments[i],
            expected_p_minus,
            1e-12,
            "ring p^-",
        );
    }
    assert_eq!(bounds.greatest.num_total_defaults, 0);
    assert_eq!(bounds.least.num_total_defaults, 4);
    assert_close(
        bounds.multiplicity_gap_l1,
        4.0 * (10.0 - expected_p_minus),
        1e-11,
        "ring L1 gap",
    );
    assert_close(
        bounds.least.external_default_cost,
        4.0 * (1.0 - 0.7) * 2.0,
        1e-12,
        "external default cost",
    );
    assert_close(
        bounds.least.interbank_default_cost,
        4.0 * (1.0 - 0.6) * expected_p_minus,
        1e-12,
        "interbank default cost",
    );
}

#[test]
fn analytical_clearing_rescue_consortium_threshold() {
    // Bank 0 owes 10 to Bank 1 (alpha=0.5, beta=0.5), e_0 = 6.0.
    // Default payment = 0.5 * 6 = 3.0; required injection tau = 10 - 6 = 4.0.
    // Gross benefit to Bank 1 = 10 - 3 = 7.0; net surplus = 7 - 4 = +3.0 > 0 (compatible).
    // Now set e_0 = 2.0:
    // Default payment = 0.5 * 2 = 1.0; required injection tau = 10 - 2 = 8.0.
    // Gross benefit to Bank 1 = 10 - 1 = 9.0; net surplus = 9 - 8 = +1.0 > 0.
    // With alpha = 0.9, e_0 = 2.0: default payment = 1.8, benefit = 8.2, tau = 8.0 => +0.2.
    // With alpha = 0.95, e_0 = 2.0: default payment = 1.9, benefit = 8.1, tau = 8.0 => +0.1.
    // If Bank 0 owes 5 to Bank 1 and 5 to Bank 2, consortium {1} only captures 50% of benefit:
    // tau = 10 - 6 = 4.0; default payment = 3.0 (1.5 to Bank 1); gain to Bank 1 = 5 - 1.5 = 3.5 < 4.0 => -0.5!
    let mut claims = Matrix::zeros(3, 3);
    claims.set(1, 0, 5.0).unwrap();
    claims.set(2, 0, 5.0).unwrap();
    let net = InterbankNetwork::new(
        claims,
        vec![1.0, 20.0, 20.0],
        vec![6.0, 20.0, 20.0],
        None,
        None,
    )
    .unwrap();
    let rv = compute_clearing_vector(&net, &ClearingConfig::rogers_veraart(0.5, 0.5)).unwrap();

    let single_rescue = evaluate_rescue_consortium(&net, &rv, &[1]).unwrap();
    assert_close(single_rescue.required_injection, 4.0, 1e-13, "tau");
    assert_close(
        single_rescue.consortium_gross_benefit,
        3.5,
        1e-13,
        "partial consortium benefit",
    );
    assert_close(single_rescue.net_surplus, -0.5, 1e-13, "free-rider failure");
    assert!(!single_rescue.is_incentive_compatible);

    let full_rescue = evaluate_rescue_consortium(&net, &rv, &[1, 2]).unwrap();
    assert_close(
        full_rescue.consortium_gross_benefit,
        7.0,
        1e-13,
        "grand consortium benefit",
    );
    assert_close(
        full_rescue.net_surplus,
        3.0,
        1e-13,
        "grand consortium surplus",
    );
    assert!(full_rescue.is_incentive_compatible);
}

#[test]
fn analytical_firesale_glt_2x2_exact_closed_form() {
    // Bank 0: A_0 = 100, E_0 = 10 => b_0 = 9; M_0 = [0.6, 0.3]
    // Bank 1: A_1 = 200, E_1 = 40 => b_1 = 4; M_1 = [0.2, 0.5]
    // l = [1e-4, 2e-4], f_1 = [-0.10, 0.00]
    let m = Matrix::from_vec(2, 2, vec![0.6, 0.3, 0.2, 0.5]).unwrap();
    let port = BankPortfolio::new(
        vec![100.0, 200.0],
        vec![10.0, 40.0],
        m,
        vec![1e-4, 2e-4],
        None,
        None,
    )
    .unwrap();
    let glt = run_firesale_linear_glt(&port, &[-0.10, 0.0]).unwrap();

    // Hand calculation:
    // r_1 = [-0.06, -0.02]
    // Delta E_1 = [-6.0, -4.0]
    // phi_1 = [100 * 9 * (-0.06), 200 * 4 * (-0.02)] = [-54.0, -16.0]
    // Phi_1 = M^T phi_1 = [0.6*(-54) + 0.2*(-16), 0.3*(-54) + 0.5*(-16)] = [-35.6, -24.2]
    // f_2 = [1e-4 * (-35.6), 2e-4 * (-24.2)] = [-0.00356, -0.00484]
    // Delta E_2[0] = 100 * (0.6 * (-0.00356) + 0.3 * (-0.00484)) = -0.3588
    // Delta E_2[1] = 200 * (0.2 * (-0.00356) + 0.5 * (-0.00484)) = -0.6264
    // E_tot = 50 => AV = (0.3588 + 0.6264) / 50 = 0.019704
    assert_close(glt.direct_equity_change[0], -6.0, 1e-13, "dE1_0");
    assert_close(glt.direct_equity_change[1], -4.0, 1e-13, "dE1_1");
    assert_close(glt.bank_net_purchases[0], -54.0, 1e-13, "phi1_0");
    assert_close(glt.bank_net_purchases[1], -16.0, 1e-13, "phi1_1");
    assert_close(glt.asset_net_flows[0], -35.6, 1e-13, "Phi1_0");
    assert_close(glt.asset_net_flows[1], -24.2, 1e-13, "Phi1_1");
    assert_close(glt.fire_sale_returns[0], -0.00356, 1e-14, "f2_0");
    assert_close(glt.fire_sale_returns[1], -0.00484, 1e-14, "f2_1");
    assert_close(glt.spillover_equity_change[0], -0.3588, 1e-13, "dE2_0");
    assert_close(glt.spillover_equity_change[1], -0.6264, 1e-13, "dE2_1");
    assert_close(glt.aggregate_vulnerability, 0.019704, 1e-13, "AV");
    assert_close(glt.indirect_vulnerability[0], 0.03588, 1e-13, "IV_0");
    assert_close(glt.indirect_vulnerability[1], 0.01566, 1e-13, "IV_1");
    assert_close(
        neumaier_sum(&glt.bank_systemicness),
        glt.aggregate_vulnerability,
        1e-14,
        "sum(S_i) == AV",
    );
}

#[test]
fn analytical_firesale_dynamic_single_round_matches_glt() {
    // Pure illiquid GLT portfolio (row sums = 1.0, zero cash buffer) so dynamic proportional
    // liquidation shares match portfolio weights M_{ik} identically.
    let m = Matrix::from_vec(2, 2, vec![0.5, 0.5, 0.3, 0.7]).unwrap();
    let port = BankPortfolio::new(
        vec![500.0, 300.0],
        vec![50.0, 60.0],
        m,
        vec![1e-5, 2e-5],
        None,
        None,
    )
    .unwrap();
    let shock = [-0.02, -0.01];
    let glt = run_firesale_linear_glt(&port, &shock).unwrap();
    // Small-shock first-order asymptotic equivalence at max_rounds = 2:
    // round 0 = exogenous shock, round 1 = first endogenous fire sale.
    // As eps -> 0, dynamic_AV(eps * f_1) / eps -> GLT_AV(f_1).
    let eps = 1e-6;
    let small_shock = [eps * shock[0], eps * shock[1]];
    let dyn_2 = run_firesale_single(
        &port,
        &small_shock,
        &FireSaleConfig {
            max_rounds: 2,
            deleveraging_only: false,
            price_impact_model: PriceImpactModel::Linear,
            liquidation_rule: LiquidationRule::Proportional,
            ..FireSaleConfig::default()
        },
    )
    .unwrap();
    assert_close(
        dyn_2.aggregate_vulnerability / eps,
        glt.aggregate_vulnerability,
        1e-9,
        "small-shock 2-round dynamic AV / eps == GLT AV",
    );
    assert_close(
        dyn_2.direct_equity_loss / eps,
        -neumaier_sum(&glt.direct_equity_change),
        1e-8,
        "direct loss parity",
    );
    assert_close(
        dyn_2.spillover_equity_loss / eps,
        -neumaier_sum(&glt.spillover_equity_change),
        1e-7,
        "spillover loss parity",
    );
}

#[test]
fn analytical_linalg_and_special_functions_exact() {
    // BankBalanceSheet exact methods
    let bs = BankBalanceSheet {
        id: "B0".to_string(),
        name: "Test Bank".to_string(),
        interbank_assets: 20.0,
        interbank_liabilities: 30.0,
        external_assets: 80.0,
        external_liabilities: 60.0,
    };
    assert_close(bs.total_assets(), 100.0, 1e-14, "total_assets");
    assert_close(bs.total_liabilities(), 90.0, 1e-14, "total_liabilities");
    assert_close(bs.equity(), 10.0, 1e-14, "equity");
    assert_close(bs.debt_to_equity().unwrap(), 9.0, 1e-14, "D/E");
    assert_close(bs.asset_to_equity().unwrap(), 10.0, 1e-14, "A/E");

    // log_sum_exp with large offset (1 ULP at ~1001 is ~2.27e-13)
    let lse = log_sum_exp(&[1000.0, 1000.0 + 2.0_f64.ln()]).unwrap();
    assert_close(lse, 1000.0 + 3.0_f64.ln(), 1e-12, "log_sum_exp");

    // Exact 2x2 symmetric eigendecomposition: [[3, 1], [1, 3]] -> lambda = 4, 2
    let sym = Matrix::from_vec(2, 2, vec![3.0, 1.0, 1.0, 3.0]).unwrap();
    let eig = jacobi_eigen_symmetric(&sym, 1e-14, 100).unwrap();
    assert_close(eig.eigenvalues[0], 4.0, 1e-13, "eig 0");
    assert_close(eig.eigenvalues[1], 2.0, 1e-13, "eig 1");
    // Reconstruct V * diag(lambda) * V^T
    let v = &eig.eigenvectors;
    let vt = v.transpose();
    let mut vd = Matrix::zeros(2, 2);
    for i in 0..2 {
        for (j, &eval_j) in eig.eigenvalues.iter().enumerate().take(2) {
            vd.set(i, j, v.get(i, j).unwrap() * eval_j).unwrap();
        }
    }
    let recon = vd.matmul(&vt).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert_close(
                recon.get(i, j).unwrap(),
                sym.get(i, j).unwrap(),
                1e-13,
                "V D V^T",
            );
        }
    }

    // Special functions
    assert_close(ln_gamma(1.0).unwrap(), 0.0, 1e-14, "ln_gamma(1)");
    assert_close(normal_cdf(0.0), 0.5, 1e-15, "normal_cdf(0)");
    assert_close(
        normal_inv_cdf(0.5).unwrap(),
        0.0,
        1e-14,
        "normal_inv_cdf(0.5)",
    );
    assert_close(student_t_cdf(0.0, 10.0).unwrap(), 0.5, 1e-14, "t_cdf(0)");
    // chi2(df=2) is Exp(1/2): CDF(x) = 1 - exp(-x/2)
    assert_close(
        chi2_cdf(2.0, 2.0).unwrap(),
        1.0 - (-1.0_f64).exp(),
        1e-13,
        "chi2_cdf(2, 2)",
    );
    // F(2, 2) CDF(x) = x / (1 + x)
    assert_close(f_cdf(3.0, 2.0, 2.0).unwrap(), 0.75, 1e-13, "f_cdf(3, 2, 2)");
}

// ============================================================================
// B. Finite-Difference Verification of Analytical Gradients / Jacobians
// ============================================================================

#[test]
fn fd_debtrank_jacobian_with_partial_saturation() {
    // 4-bank network where bank 0 saturates (h_0* = 1) while banks 1, 2, 3 remain unsaturated.
    // Bank 0 receives direct shock 0.90 + feedback from bank 1 => saturates at 1.0!
    let mut claims = Matrix::zeros(4, 4);
    claims.set(0, 1, 5.0).unwrap();
    claims.set(1, 0, 2.0).unwrap();
    claims.set(2, 1, 3.0).unwrap();
    claims.set(3, 2, 4.0).unwrap();
    claims.set(2, 3, 1.5).unwrap();
    let net = InterbankNetwork::new(claims, vec![10.0; 4], vec![10.0; 4], None, None).unwrap();

    let cfg = DebtRankConfig {
        variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Linear),
        weights: EconomicWeight::TotalAssets,
        tol: 1e-14,
        ..DebtRankConfig::default()
    };
    let base_shock = [0.90, 0.20, 0.05, 0.02];
    let base_res = compute_debtrank(&net, &base_shock, &cfg).unwrap();
    assert!(
        base_res.final_distress[0] >= 1.0 - 1e-12,
        "bank 0 must saturate"
    );
    assert!(base_res.final_distress[1] < 0.99, "bank 1 unsaturated");

    let (unsat, jac) = debtrank_jacobian(&net, &base_res).unwrap();
    assert_eq!(unsat, vec![1, 2, 3]);

    let eps = 1e-7;
    for (cj, &orig_j) in unsat.iter().enumerate() {
        let mut s_plus = base_shock;
        let mut s_minus = base_shock;
        s_plus[orig_j] += eps;
        s_minus[orig_j] -= eps;
        let r_plus = compute_debtrank(&net, &s_plus, &cfg).unwrap();
        let r_minus = compute_debtrank(&net, &s_minus, &cfg).unwrap();
        for (ri, &orig_i) in unsat.iter().enumerate() {
            let fd = (r_plus.final_distress[orig_i] - r_minus.final_distress[orig_i]) / (2.0 * eps);
            assert_close(
                jac.get(ri, cj).unwrap(),
                fd,
                1e-8,
                &format!("Jacobian J[{orig_i},{orig_j}]"),
            );
        }
    }
}

#[test]
fn fd_debtrank_aggregate_sensitivity_via_jacobian() {
    let marg = make_balanced_marginals(10, 505, false);
    let ras = reconstruct_max_entropy_ras(&marg, &RasConfig::default()).unwrap();
    let a = ras.matrix.row_sums();
    let eq: Vec<f64> = a.iter().map(|&ai| 4.0 * ai).collect();
    let ext: Vec<f64> = a.iter().map(|&ai| 2.0 * ai).collect();
    let net = InterbankNetwork::new(ras.matrix, eq, ext, None, None).unwrap();

    let cfg = DebtRankConfig {
        variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Linear),
        weights: EconomicWeight::InterbankAssets,
        tol: 1e-14,
        ..DebtRankConfig::default()
    };
    let mut shock = vec![0.02; 10];
    shock[0] = 0.25;
    let res = compute_debtrank(&net, &shock, &cfg).unwrap();
    let (unsat, jac) = debtrank_jacobian(&net, &res).unwrap();
    assert_eq!(unsat.len(), 10);

    // Analytical dR/d(psi_j) = sum_i v_i J_{i,j} - v_j
    let eps = 1e-7;
    for j in 0..10 {
        let mut analytical = -res.weights[j];
        for (i, &w_i) in res.weights.iter().enumerate().take(10) {
            analytical += w_i * jac.get(i, j).unwrap();
        }
        let mut sp = shock.clone();
        let mut sm = shock.clone();
        sp[j] += eps;
        sm[j] -= eps;
        let rp = compute_debtrank(&net, &sp, &cfg).unwrap();
        let rm = compute_debtrank(&net, &sm, &cfg).unwrap();
        let fd = (rp.debtrank - rm.debtrank) / (2.0 * eps);
        assert_close(analytical, fd, 1e-8, "dR/dpsi_j");
    }
}

#[test]
fn fd_firesale_glt_av_gradient_and_indirect_vulnerability_gradient() {
    let m = Matrix::from_vec(
        5,
        4,
        vec![
            0.35, 0.25, 0.20, 0.10, 0.10, 0.40, 0.25, 0.15, 0.25, 0.15, 0.30, 0.20, 0.40, 0.20,
            0.10, 0.25, 0.20, 0.20, 0.20, 0.20, // zero-leverage bank below
        ],
    )
    .unwrap();
    let port = BankPortfolio::new(
        vec![1200.0, 800.0, 600.0, 400.0, 250.0],
        vec![100.0, 80.0, 50.0, 60.0, 250.0],
        m,
        vec![1e-5, 2.5e-5, 4e-5, 8e-5],
        None,
        None,
    )
    .unwrap();
    let shock = [-0.03, -0.05, 0.01, -0.02];
    let glt = run_firesale_linear_glt(&port, &shock).unwrap();

    let eps = 1e-7;
    for k in 0..4 {
        let mut sp = shock;
        let mut sm = shock;
        sp[k] += eps;
        sm[k] -= eps;
        let gp = run_firesale_linear_glt(&port, &sp).unwrap();
        let gm = run_firesale_linear_glt(&port, &sm).unwrap();
        let fd_av = (gp.aggregate_vulnerability - gm.aggregate_vulnerability) / (2.0 * eps);
        assert_close(
            glt.av_gradient[k],
            fd_av,
            1e-9,
            &format!("av_gradient[{k}]"),
        );

        // Also verify linearity of IV_i(f_1): (IV_i(f_1 + eps*e_k) - IV_i(f_1 - eps*e_k))/(2*eps) == IV_i(e_k)
        let mut ek = [0.0; 4];
        ek[k] = 1.0;
        let gk = run_firesale_linear_glt(&port, &ek).unwrap();
        for i in 0..5 {
            let fd_iv = (gp.indirect_vulnerability[i] - gm.indirect_vulnerability[i]) / (2.0 * eps);
            assert_close(
                gk.indirect_vulnerability[i],
                fd_iv,
                1e-9,
                &format!("dIV[{i}]/df[{k}]"),
            );
        }
    }

    // Verify connectedness definition: kappa_i = (M L_imp M^T A 1)_i
    let mut tot_m = [0.0_f64; 4];
    for i in 0..5 {
        for (k, tm_k) in tot_m.iter_mut().enumerate() {
            *tm_k += port.total_assets[i] * port.portfolio_weights.get(i, k).unwrap();
        }
    }
    for (i, &conn_i) in glt.connectedness.iter().enumerate().take(5) {
        let mut expected_kappa = 0.0;
        for (k, &tm_k) in tot_m.iter().enumerate() {
            expected_kappa +=
                port.portfolio_weights.get(i, k).unwrap() * port.price_impact[k] * tm_k;
        }
        assert_close(conn_i, expected_kappa, 1e-12, "connectedness");
    }
}

#[test]
fn fd_ras_kkt_optimality_and_kl_directional_derivative() {
    let marg = make_balanced_marginals(8, 303, true);
    let ras = reconstruct_max_entropy_ras(&marg, &RasConfig::default()).unwrap();

    // 1. KKT stationarity of dual potentials: exp(f_i) * sum_{j!=i} exp(g_j) == a_i, etc.
    for i in 0..8 {
        let mut row_s = 0.0;
        let mut col_s = 0.0;
        for j in 0..8 {
            if i != j {
                row_s += (ras.log_row_potentials[i] + ras.log_col_potentials[j]).exp();
                col_s += (ras.log_row_potentials[j] + ras.log_col_potentials[i]).exp();
            }
        }
        assert_close(row_s, marg.assets[i], 1e-10, "RAS dual row KKT");
        assert_close(col_s, marg.liabilities[i], 1e-10, "RAS dual col KKT");
    }

    // 2. Finite difference of KL(X + eps * Delta || P_uniform) along any marginal-preserving
    //    4-cycle perturbation (0,1)+(2,3)-(0,3)-(2,1) must be 0 at optimality!
    let kl_of = |mat: &Matrix| -> f64 {
        let mut s = 0.0;
        for i in 0..8 {
            for j in 0..8 {
                if i != j {
                    let v = mat.get(i, j).unwrap();
                    if v > 0.0 {
                        s += v * v.ln();
                    }
                }
            }
        }
        s
    };
    let eps = 1e-7;
    let mut mp = ras.matrix.clone();
    let mut mm = ras.matrix.clone();
    for (mat, sign) in [(&mut mp, 1.0), (&mut mm, -1.0)] {
        mat.set(0, 1, mat.get(0, 1).unwrap() + sign * eps).unwrap();
        mat.set(2, 3, mat.get(2, 3).unwrap() + sign * eps).unwrap();
        mat.set(0, 3, mat.get(0, 3).unwrap() - sign * eps).unwrap();
        mat.set(2, 1, mat.get(2, 1).unwrap() - sign * eps).unwrap();
    }
    let dkl_fd = (kl_of(&mp) - kl_of(&mm)) / (2.0 * eps);
    assert_close(
        dkl_fd,
        0.0,
        1e-8,
        "KL directional derivative at RAS optimum",
    );
    // Strict convexity: macroscopic 4-cycle perturbation strictly increases KL
    let kl_opt = kl_of(&ras.matrix);
    let eps_c = 1e-2;
    let mut mp_c = ras.matrix.clone();
    let mut mm_c = ras.matrix.clone();
    for (mat, sign) in [(&mut mp_c, 1.0), (&mut mm_c, -1.0)] {
        mat.set(0, 1, mat.get(0, 1).unwrap() + sign * eps_c)
            .unwrap();
        mat.set(2, 3, mat.get(2, 3).unwrap() + sign * eps_c)
            .unwrap();
        mat.set(0, 3, mat.get(0, 3).unwrap() - sign * eps_c)
            .unwrap();
        mat.set(2, 1, mat.get(2, 1).unwrap() - sign * eps_c)
            .unwrap();
    }
    assert!(kl_of(&mp_c) > kl_opt && kl_of(&mm_c) > kl_opt);
}

// ============================================================================
// C. Monte Carlo Unbiasedness & Confidence-Interval Coverage
// ============================================================================

#[test]
fn mc_multivariate_normal_and_student_t_unbiasedness() {
    let mean = vec![-0.02, 0.01, -0.04];
    let cov = Matrix::from_vec(
        3,
        3,
        vec![0.04, 0.015, -0.01, 0.015, 0.09, 0.02, -0.01, 0.02, 0.0625],
    )
    .unwrap();
    let chol = cholesky_lower(&cov).unwrap();
    let n_draws = 12_000usize;
    let df = 6.0_f64;

    // 1. Multivariate Normal unbiasedness
    let mut rng_n = Xoshiro256PlusPlus::from_seed(11111);
    let mut stats_n = [
        WelfordStats::new(),
        WelfordStats::new(),
        WelfordStats::new(),
    ];
    let mut sum_prod_01 = 0.0_f64;
    for _ in 0..n_draws {
        let draw = rng_n.multivariate_normal(&mean, &chol).unwrap();
        for k in 0..3 {
            stats_n[k].push(draw[k]).unwrap();
        }
        sum_prod_01 += (draw[0] - mean[0]) * (draw[1] - mean[1]);
    }
    for k in 0..3 {
        let se = (cov.get(k, k).unwrap() / (n_draws as f64)).sqrt();
        assert!(
            (stats_n[k].mean().unwrap() - mean[k]).abs() < 4.0 * se,
            "MVN mean[{k}] bias exceeds 4 SE"
        );
        let var_hat = stats_n[k].sample_variance().unwrap();
        assert!(
            (var_hat - cov.get(k, k).unwrap()).abs() < 0.01,
            "MVN var[{k}] mismatch: {var_hat} vs {}",
            cov.get(k, k).unwrap()
        );
    }
    let cov01_hat = sum_prod_01 / ((n_draws - 1) as f64);
    assert!((cov01_hat - 0.015).abs() < 0.005);

    // 2. Covariance-matched Student-t unbiasedness
    let mut rng_t = Xoshiro256PlusPlus::from_seed(22222);
    let mut stats_t = [
        WelfordStats::new(),
        WelfordStats::new(),
        WelfordStats::new(),
    ];
    for _ in 0..n_draws {
        let draw = rng_t.multivariate_student_t(&mean, &chol, df).unwrap();
        for k in 0..3 {
            stats_t[k].push(draw[k]).unwrap();
        }
    }
    for k in 0..3 {
        let se = (cov.get(k, k).unwrap() / (n_draws as f64)).sqrt();
        assert!(
            (stats_t[k].mean().unwrap() - mean[k]).abs() < 4.5 * se,
            "Student-t mean[{k}] bias exceeds 4.5 SE"
        );
        let var_hat = stats_t[k].sample_variance().unwrap();
        assert!(
            (var_hat - cov.get(k, k).unwrap()).abs() < 0.015,
            "Student-t var[{k}] mismatch: {var_hat} vs {}",
            cov.get(k, k).unwrap()
        );
    }
}

#[test]
fn mc_firesale_linear_expected_av_unbiasedness_and_ci() {
    // At small shock scale (mu ~ -1.5e-4, std ~ 1e-4) with zero cash (row sums = 1.0),
    // max_rounds = 2 with deleveraging_only = false is linear in f_1 up to O(||f_1||^2) ~ 1e-8,
    // so E[AV_dyn(f_1)] = AV_GLT(mu) to high precision.
    let m = Matrix::from_vec(
        4,
        3,
        vec![
            0.45, 0.35, 0.20, 0.30, 0.45, 0.25, 0.25, 0.30, 0.45, 0.30, 0.30, 0.40,
        ],
    )
    .unwrap();
    let port = BankPortfolio::new(
        vec![500.0, 400.0, 300.0, 200.0],
        vec![50.0, 40.0, 35.0, 25.0],
        m,
        vec![1e-5, 2e-5, 3e-5],
        None,
        None,
    )
    .unwrap();
    let mu = vec![-1.5e-4, -2.0e-4, -1.0e-4];
    let cov = Matrix::from_vec(
        3,
        3,
        vec![
            1.0e-8, 0.4e-8, 0.2e-8, 0.4e-8, 1.5e-8, 0.3e-8, 0.2e-8, 0.3e-8, 1.2e-8,
        ],
    )
    .unwrap();

    let true_expected_av = run_firesale_linear_glt(&port, &mu)
        .unwrap()
        .aggregate_vulnerability;
    let cfg_lin_sym = FireSaleConfig {
        max_rounds: 2,
        deleveraging_only: false,
        price_impact_model: PriceImpactModel::Linear,
        liquidation_rule: LiquidationRule::Proportional,
        ..FireSaleConfig::default()
    };
    let spec = ScenarioShockSpec {
        num_scenarios: 2_000,
        distribution: ShockDistribution::MultivariateNormal {
            mean: mu,
            covariance: cov,
        },
        master_seed: 987654,
        num_threads: Some(4),
        bootstrap_resamples: 400,
        min_return_floor: -0.99,
    };
    let mc = run_firesale_scenarios(&port, &cfg_lin_sym, &spec).unwrap();
    let mean_av = mc.aggregate_vulnerability.mean;
    let se_av = mc.aggregate_vulnerability.sample_std.unwrap() / (2_000.0_f64).sqrt();
    assert!(
        (mean_av - true_expected_av).abs() < 3.5 * se_av,
        "MC expected AV={mean_av:.6e} differs from analytical E[AV]={true_expected_av:.6e} by > 3.5 SE ({se_av:.6e})"
    );
    let boot = mc.aggregate_vulnerability.bootstrap_mean.as_ref().unwrap();
    assert!(
        boot.ci95_lower <= true_expected_av && true_expected_av <= boot.ci95_upper,
        "95% bootstrap CI [{}, {}] failed to cover exact E[AV]={true_expected_av}",
        boot.ci95_lower,
        boot.ci95_upper
    );
}

#[test]
fn mc_bootstrap_ci_coverage_empirical_experiment() {
    // 80 independent Monte Carlo replications of size S=150 from a known small-shock Gaussian DGP
    // where exact E[AV] = AV_GLT(mu) up to O(||f||^2) ~ 1e-8. Check empirical 95% CI coverage >= 85%.
    let m = Matrix::from_vec(2, 2, vec![0.6, 0.4, 0.3, 0.7]).unwrap();
    let port = BankPortfolio::new(
        vec![300.0, 200.0],
        vec![30.0, 25.0],
        m,
        vec![2e-5, 3e-5],
        None,
        None,
    )
    .unwrap();
    let mu = vec![-2.0e-4, -1.0e-4];
    let cov = Matrix::from_vec(2, 2, vec![1.0e-8, 0.3e-8, 0.3e-8, 1.0e-8]).unwrap();
    let true_mean = run_firesale_linear_glt(&port, &mu)
        .unwrap()
        .aggregate_vulnerability;
    let cfg = FireSaleConfig {
        max_rounds: 2,
        deleveraging_only: false,
        ..FireSaleConfig::default()
    };

    let reps = 80usize;
    let mut covered = 0usize;
    for r in 0..reps {
        let spec = ScenarioShockSpec {
            num_scenarios: 150,
            distribution: ShockDistribution::MultivariateNormal {
                mean: mu.clone(),
                covariance: cov.clone(),
            },
            master_seed: 70_000 + (r as u64) * 131,
            num_threads: Some(2),
            bootstrap_resamples: 200,
            min_return_floor: -0.99,
        };
        let res = run_firesale_scenarios(&port, &cfg, &spec).unwrap();
        let ci = res.aggregate_vulnerability.bootstrap_mean.unwrap();
        if ci.ci95_lower <= true_mean && true_mean <= ci.ci95_upper {
            covered += 1;
        }
    }
    let coverage = (covered as f64) / (reps as f64);
    assert!(
        (0.85..=1.0).contains(&coverage),
        "empirical 95% bootstrap CI coverage out of range: {coverage:.3} ({covered}/{reps})"
    );
}

#[test]
fn mc_mindens_ensemble_marginal_unbiasedness() {
    let marg = make_balanced_marginals(16, 404, true);
    let cfg = MinDensConfig {
        selection: MinDensSelectionMode::StochasticGibbs {
            propensity_exponent: 1.0,
            explore_prob: 0.05,
        },
        refinement_steps: 40,
        seed: 555,
        num_threads: Some(2),
        ..MinDensConfig::default()
    };
    let ens = reconstruct_min_density_ensemble(&marg, &cfg, 24).unwrap();
    let rs = ens.mean_matrix.row_sums();
    let cs = ens.mean_matrix.col_sums();
    for i in 0..16 {
        assert_close(rs[i], marg.assets[i], 1e-10, "ensemble row marginal");
        assert_close(cs[i], marg.liabilities[i], 1e-10, "ensemble col marginal");
        assert_close(
            ens.link_probability.get(i, i).unwrap(),
            0.0,
            1e-15,
            "zero diag link prob",
        );
    }
    assert!(ens.best_draw.active_edges as f64 <= ens.mean_active_edges + 1e-12);
    assert!(ens.std_active_edges.is_some());
}

// ============================================================================
// D. Numerical Invariance Tests (Scaling, Permutation, Thread Determinism)
// ============================================================================

#[test]
fn invariance_scaling_ras_and_mindens() {
    let marg = make_balanced_marginals(15, 606, true);
    let scale = 1_000.0_f64;
    let scaled_a: Vec<f64> = marg.assets.iter().map(|&v| v * scale).collect();
    let scaled_l: Vec<f64> = marg.liabilities.iter().map(|&v| v * scale).collect();
    let marg_s = NetworkMarginals::new(scaled_a, scaled_l, None, 1e-12).unwrap();

    let ras1 = reconstruct_max_entropy_ras(&marg, &RasConfig::default()).unwrap();
    let ras2 = reconstruct_max_entropy_ras(&marg_s, &RasConfig::default()).unwrap();
    for i in 0..15 {
        for j in 0..15 {
            assert_close(
                ras2.matrix.get(i, j).unwrap() / scale,
                ras1.matrix.get(i, j).unwrap(),
                1e-10,
                "RAS homogeneous degree 1 scaling",
            );
        }
    }

    let md1 = reconstruct_min_density(&marg, &MinDensConfig::default()).unwrap();
    let md2 = reconstruct_min_density(&marg_s, &MinDensConfig::default()).unwrap();
    assert_eq!(md1.active_edges, md2.active_edges);
    for i in 0..15 {
        for j in 0..15 {
            assert_close(
                md2.matrix.get(i, j).unwrap() / scale,
                md1.matrix.get(i, j).unwrap(),
                1e-10,
                "MinDens scaling invariance",
            );
        }
    }
}

#[test]
fn invariance_scaling_debtrank_and_clearing() {
    let marg = make_balanced_marginals(12, 707, false);
    let ras = reconstruct_max_entropy_ras(&marg, &RasConfig::default()).unwrap();
    let a = ras.matrix.row_sums();
    let eq: Vec<f64> = a.iter().map(|&ai| 0.30 * ai).collect();
    let ext: Vec<f64> = a.iter().map(|&ai| 0.25 * ai).collect();
    let net1 =
        InterbankNetwork::new(ras.matrix.clone(), eq.clone(), ext.clone(), None, None).unwrap();

    let c = 250.0_f64;
    let claims_s = Matrix::from_vec(
        12,
        12,
        ras.matrix.as_slice().iter().map(|&v| v * c).collect(),
    )
    .unwrap();
    let eq_s: Vec<f64> = eq.iter().map(|&v| v * c).collect();
    let ext_s: Vec<f64> = ext.iter().map(|&v| v * c).collect();
    let net2 = InterbankNetwork::new(claims_s, eq_s, ext_s, None, None).unwrap();

    let mut shock = vec![0.0; 12];
    shock[0] = 0.6;
    shock[3] = 0.2;
    let dr1 = compute_debtrank(&net1, &shock, &DebtRankConfig::default()).unwrap();
    let dr2 = compute_debtrank(&net2, &shock, &DebtRankConfig::default()).unwrap();
    assert_close(
        dr1.debtrank,
        dr2.debtrank,
        1e-12,
        "DebtRank scale invariance",
    );
    for i in 0..12 {
        assert_close(
            dr1.final_distress[i],
            dr2.final_distress[i],
            1e-12,
            "DebtRank h* scale invariance",
        );
    }

    let b1 = compute_clearing_bounds(&net1, 0.8, 0.85, 1e-12).unwrap();
    let b2 = compute_clearing_bounds(&net2, 0.8, 0.85, 1e-12).unwrap();
    for i in 0..12 {
        assert_close(
            b2.greatest.payments[i] / c,
            b1.greatest.payments[i],
            1e-11,
            "RV p^+ scale invariance",
        );
        assert_close(
            b2.least.payments[i] / c,
            b1.least.payments[i],
            1e-11,
            "RV p^- scale invariance",
        );
    }
}

#[test]
fn invariance_scaling_firesale_glt_and_dynamic() {
    let m = Matrix::from_vec(3, 2, vec![0.5, 0.3, 0.2, 0.6, 0.4, 0.4]).unwrap();
    let assets = vec![100.0, 200.0, 150.0];
    let eq = vec![10.0, 25.0, 15.0];
    let imp = vec![1e-4, 2e-4];
    let port1 = BankPortfolio::new(
        assets.clone(),
        eq.clone(),
        m.clone(),
        imp.clone(),
        None,
        None,
    )
    .unwrap();

    let c = 1_000.0_f64;
    let port2 = BankPortfolio::new(
        assets.iter().map(|&v| v * c).collect(),
        eq.iter().map(|&v| v * c).collect(),
        m,
        imp.iter().map(|&v| v / c).collect(),
        None,
        None,
    )
    .unwrap();
    let shock = [-0.04, -0.03];

    let g1 = run_firesale_linear_glt(&port1, &shock).unwrap();
    let g2 = run_firesale_linear_glt(&port2, &shock).unwrap();
    assert_close(
        g1.aggregate_vulnerability,
        g2.aggregate_vulnerability,
        1e-13,
        "GLT AV scaling",
    );
    assert_close(
        g1.amplification_spectral_radius,
        g2.amplification_spectral_radius,
        1e-13,
        "GLT rho(G) scaling",
    );

    let d1 = run_firesale_single(&port1, &shock, &FireSaleConfig::default()).unwrap();
    let d2 = run_firesale_single(&port2, &shock, &FireSaleConfig::default()).unwrap();
    assert_close(
        d1.aggregate_vulnerability,
        d2.aggregate_vulnerability,
        1e-12,
        "Dynamic AV scaling",
    );
    assert_close(
        d1.amplification_ratio,
        d2.amplification_ratio,
        1e-12,
        "Dynamic amp scaling",
    );
}

#[test]
fn invariance_row_column_permutation_across_all_pillars() {
    let n = 10usize;
    let marg = make_balanced_marginals(n, 808, true);
    let perm = vec![5, 2, 9, 0, 7, 3, 8, 1, 6, 4];

    let marg_p = NetworkMarginals::new(
        permute_vec(&marg.assets, &perm),
        permute_vec(&marg.liabilities, &perm),
        Some(permute_vec(&marg.bank_ids, &perm)),
        1e-12,
    )
    .unwrap();

    // 1. RAS permutation invariance
    let ras = reconstruct_max_entropy_ras(&marg, &RasConfig::default()).unwrap();
    let ras_p = reconstruct_max_entropy_ras(&marg_p, &RasConfig::default()).unwrap();
    let ras_expected = permute_matrix(&ras.matrix, &perm, &perm);
    for i in 0..n {
        for j in 0..n {
            assert_close(
                ras_p.matrix.get(i, j).unwrap(),
                ras_expected.get(i, j).unwrap(),
                1e-10,
                "RAS permutation invariance",
            );
        }
    }

    // 2. DebtRank permutation invariance
    let a = ras.matrix.row_sums();
    let eq: Vec<f64> = a.iter().map(|&ai| 0.25 * ai + 1.0).collect();
    let ext: Vec<f64> = a.iter().map(|&ai| 0.30 * ai).collect();
    let net =
        InterbankNetwork::new(ras.matrix.clone(), eq.clone(), ext.clone(), None, None).unwrap();
    let net_p = InterbankNetwork::new(
        ras_expected,
        permute_vec(&eq, &perm),
        permute_vec(&ext, &perm),
        None,
        None,
    )
    .unwrap();
    let mut shock = vec![0.0; n];
    shock[0] = 0.7;
    shock[4] = 0.25;
    let shock_p = permute_vec(&shock, &perm);

    let dr = compute_debtrank(&net, &shock, &DebtRankConfig::default()).unwrap();
    let dr_p = compute_debtrank(&net_p, &shock_p, &DebtRankConfig::default()).unwrap();
    assert_close(dr.debtrank, dr_p.debtrank, 1e-12, "DebtRank perm");
    let h_expected = permute_vec(&dr.final_distress, &perm);
    for i in 0..n {
        assert_close(
            dr_p.final_distress[i],
            h_expected[i],
            1e-12,
            "DebtRank h* perm",
        );
    }

    // 3. Clearing permutation invariance
    let b = compute_clearing_bounds(&net, 0.85, 0.85, 1e-12).unwrap();
    let b_p = compute_clearing_bounds(&net_p, 0.85, 0.85, 1e-12).unwrap();
    let p_hi_exp = permute_vec(&b.greatest.payments, &perm);
    let p_lo_exp = permute_vec(&b.least.payments, &perm);
    for i in 0..n {
        assert_close(b_p.greatest.payments[i], p_hi_exp[i], 1e-11, "RV p^+ perm");
        assert_close(b_p.least.payments[i], p_lo_exp[i], 1e-11, "RV p^- perm");
    }

    // 4. Fire-sale GLT permutation invariance
    let mut w_data = Vec::with_capacity(n * 3);
    for i in 0..n {
        let base = (i as f64) * 0.02;
        w_data.push(0.40 + base * 0.5);
        w_data.push(0.30 - base * 0.2);
        w_data.push(0.20);
    }
    let m_mat = Matrix::from_vec(n, 3, w_data).unwrap();
    let m_mat_p = permute_matrix(&m_mat, &perm, &[0, 1, 2]);
    let tot_a: Vec<f64> = a.iter().map(|&ai| 4.0 * ai + 50.0).collect();
    let port = BankPortfolio::new(
        tot_a.clone(),
        eq.clone(),
        m_mat,
        vec![1e-5, 2e-5, 3e-5],
        None,
        None,
    )
    .unwrap();
    let port_p = BankPortfolio::new(
        permute_vec(&tot_a, &perm),
        permute_vec(&eq, &perm),
        m_mat_p,
        vec![1e-5, 2e-5, 3e-5],
        None,
        None,
    )
    .unwrap();
    let fs_shock = [-0.04, -0.02, -0.03];
    let glt = run_firesale_linear_glt(&port, &fs_shock).unwrap();
    let glt_p = run_firesale_linear_glt(&port_p, &fs_shock).unwrap();
    assert_close(
        glt.aggregate_vulnerability,
        glt_p.aggregate_vulnerability,
        1e-12,
        "GLT AV perm",
    );
    let sys_exp = permute_vec(&glt.bank_systemicness, &perm);
    for i in 0..n {
        assert_close(
            glt_p.bank_systemicness[i],
            sys_exp[i],
            1e-12,
            "GLT systemicness perm",
        );
    }
}

#[test]
fn invariance_multithread_determinism_1_vs_2_vs_4_vs_8() {
    // 1. Fire-sale Monte Carlo bit-for-bit determinism across 1, 2, 4, 8 threads
    let m = Matrix::from_vec(
        4,
        3,
        vec![
            0.40, 0.30, 0.20, 0.25, 0.45, 0.20, 0.30, 0.20, 0.40, 0.20, 0.35, 0.30,
        ],
    )
    .unwrap();
    let port = BankPortfolio::new(
        vec![500.0, 400.0, 300.0, 200.0],
        vec![45.0, 40.0, 30.0, 22.0],
        m,
        vec![1e-5, 2e-5, 3e-5],
        None,
        None,
    )
    .unwrap();
    let cov = Matrix::from_vec(
        3,
        3,
        vec![
            0.0009, 0.0003, 0.0002, 0.0003, 0.0012, 0.0004, 0.0002, 0.0004, 0.0015,
        ],
    )
    .unwrap();

    let mut baselines = Vec::new();
    for &t in &[1usize, 2, 4, 8] {
        let spec = ScenarioShockSpec {
            num_scenarios: 200,
            distribution: ShockDistribution::MultivariateStudentT {
                mean: vec![-0.02, -0.01, -0.03],
                covariance: cov.clone(),
                df: 5.0,
            },
            master_seed: 777_888,
            num_threads: Some(t),
            bootstrap_resamples: 100,
            min_return_floor: -0.95,
        };
        baselines.push(run_firesale_scenarios(&port, &FireSaleConfig::default(), &spec).unwrap());
    }
    for res in &baselines[1..] {
        assert_eq!(res.scenario_av.len(), baselines[0].scenario_av.len());
        for (a, b) in res.scenario_av.iter().zip(baselines[0].scenario_av.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "bit-for-bit MC thread parity");
        }
        assert_eq!(
            res.aggregate_vulnerability.es_95.to_bits(),
            baselines[0].aggregate_vulnerability.es_95.to_bits()
        );
    }

    // 2. MinDens ensemble determinism across 1 vs 4 threads
    let marg = make_balanced_marginals(12, 909, true);
    let md1 = reconstruct_min_density_ensemble(
        &marg,
        &MinDensConfig {
            selection: MinDensSelectionMode::StochasticGibbs {
                propensity_exponent: 1.0,
                explore_prob: 0.05,
            },
            num_threads: Some(1),
            seed: 4242,
            ..MinDensConfig::default()
        },
        12,
    )
    .unwrap();
    let md4 = reconstruct_min_density_ensemble(
        &marg,
        &MinDensConfig {
            selection: MinDensSelectionMode::StochasticGibbs {
                propensity_exponent: 1.0,
                explore_prob: 0.05,
            },
            num_threads: Some(4),
            seed: 4242,
            ..MinDensConfig::default()
        },
        12,
    )
    .unwrap();
    assert_eq!(md1.best_draw.active_edges, md4.best_draw.active_edges);
    assert_close(
        md1.mean_active_edges,
        md4.mean_active_edges,
        1e-14,
        "md threads",
    );

    // 3. Individual DebtRank profile determinism across 1 vs 4 threads
    let ras = reconstruct_max_entropy_ras(&marg, &RasConfig::default()).unwrap();
    let a = ras.matrix.row_sums();
    let net = InterbankNetwork::new(
        ras.matrix,
        a.iter().map(|&v| 0.5 * v).collect(),
        a.iter().map(|&v| 0.3 * v).collect(),
        None,
        None,
    )
    .unwrap();
    let p1 = compute_individual_debtrank_profile(
        &net,
        0.5,
        &DebtRankConfig {
            num_threads: Some(1),
            ..DebtRankConfig::default()
        },
    )
    .unwrap();
    let p4 = compute_individual_debtrank_profile(
        &net,
        0.5,
        &DebtRankConfig {
            num_threads: Some(4),
            ..DebtRankConfig::default()
        },
    )
    .unwrap();
    for j in 0..12 {
        assert_eq!(
            p1.bank_debtrank[j].to_bits(),
            p4.bank_debtrank[j].to_bits(),
            "DebtRank profile bit-for-bit thread determinism"
        );
    }
}

// ============================================================================
// E. Edge-Case & Robustness Tests (Zero Panics, Clean Err(...))
// ============================================================================

#[test]
fn robustness_nan_and_inf_rejection_everywhere() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Matrix::from_vec(2, 2, vec![1.0, bad, 0.0, 1.0]).is_err());
        assert!(log_sum_exp(&[0.0, bad]).is_err() || bad == f64::NEG_INFINITY);
        assert!(quantile_type7_sorted(&[0.0, 1.0], bad).is_err());
        assert!(WelfordStats::new().push(bad).is_err());

        assert!(NetworkMarginals::new(vec![1.0, bad], vec![1.0, 1.0], None, 1e-12).is_err());
        assert!(NetworkMarginals::new(vec![1.0, 1.0], vec![1.0, bad], None, 1e-12).is_err());
        assert!(NetworkMarginals::new(vec![1.0, 1.0], vec![1.0, 1.0], None, bad).is_err());

        let claims_ok = Matrix::from_vec(2, 2, vec![0.0, 1.0, 1.0, 0.0]).unwrap();
        assert!(InterbankNetwork::new(
            claims_ok.clone(),
            vec![1.0, bad],
            vec![1.0, 1.0],
            None,
            None
        )
        .is_err());
        assert!(InterbankNetwork::new(
            claims_ok.clone(),
            vec![1.0, 1.0],
            vec![1.0, bad],
            None,
            None
        )
        .is_err());

        let net_ok =
            InterbankNetwork::new(claims_ok, vec![2.0, 2.0], vec![1.0, 1.0], None, None).unwrap();
        assert!(compute_debtrank(&net_ok, &[bad, 0.0], &DebtRankConfig::default()).is_err());
        assert!(
            compute_clearing_vector(&net_ok, &ClearingConfig::rogers_veraart(bad, 0.5)).is_err()
        );
        assert!(
            compute_clearing_vector(&net_ok, &ClearingConfig::rogers_veraart(0.5, bad)).is_err()
        );

        let m_w = Matrix::from_vec(2, 1, vec![0.5, 0.5]).unwrap();
        assert!(BankPortfolio::new(
            vec![10.0, bad],
            vec![2.0, 2.0],
            m_w.clone(),
            vec![1e-4],
            None,
            None
        )
        .is_err());
        assert!(BankPortfolio::new(
            vec![10.0, 10.0],
            vec![2.0, bad],
            m_w.clone(),
            vec![1e-4],
            None,
            None
        )
        .is_err());
        assert!(BankPortfolio::new(
            vec![10.0, 10.0],
            vec![2.0, 2.0],
            m_w.clone(),
            vec![bad],
            None,
            None
        )
        .is_err());
        let port_ok = BankPortfolio::new(
            vec![10.0, 10.0],
            vec![2.0, 2.0],
            m_w,
            vec![1e-4],
            None,
            None,
        )
        .unwrap();
        assert!(run_firesale_linear_glt(&port_ok, &[bad]).is_err());
        assert!(run_firesale_single(&port_ok, &[bad], &FireSaleConfig::default()).is_err());
    }
}

#[test]
fn robustness_collinear_and_singular_matrices() {
    // 1. Exact rank-deficient 3x3 matrix
    let singular =
        Matrix::from_vec(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0]).unwrap();
    assert!(lu_solve(&singular, &[1.0, 2.0, 3.0]).is_err());
    assert!(matrix_inverse(&singular).is_err());

    // 2. Non-SPD / indefinite and collinear PSD matrices in Cholesky
    let indef = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 1.0]).unwrap();
    assert!(cholesky_lower(&indef).is_err());
    let rank1_psd = Matrix::from_vec(2, 2, vec![1.0, 1.0, 1.0, 1.0]).unwrap();
    assert!(cholesky_lower(&rank1_psd).is_err());

    // 3. Collinear covariance rejected cleanly by ScenarioShockSpec / run_firesale_scenarios
    let m = Matrix::from_vec(2, 2, vec![0.4, 0.4, 0.3, 0.5]).unwrap();
    let port = BankPortfolio::new(
        vec![100.0, 100.0],
        vec![10.0, 10.0],
        m,
        vec![1e-4, 1e-4],
        None,
        None,
    )
    .unwrap();
    let spec_collinear = ScenarioShockSpec {
        num_scenarios: 20,
        distribution: ShockDistribution::MultivariateNormal {
            mean: vec![-0.01, -0.01],
            covariance: rank1_psd,
        },
        master_seed: 1,
        num_threads: Some(1),
        bootstrap_resamples: 0,
        min_return_floor: -0.95,
    };
    assert!(run_firesale_scenarios(&port, &FireSaleConfig::default(), &spec_collinear).is_err());

    // 4. Rank-deficient QR least squares returns Err
    let col_mat = Matrix::from_vec(3, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0]).unwrap();
    let qr = QrFactorization::decompose(&col_mat).unwrap();
    assert!(qr.solve_least_squares(&[1.0, 2.0, 3.0]).is_err());
}

#[test]
fn robustness_infeasible_negative_and_imbalanced_marginals() {
    // N < 2
    assert!(NetworkMarginals::new(vec![10.0], vec![10.0], None, 1e-12).is_err());
    // Dimension mismatch
    assert!(NetworkMarginals::new(vec![10.0, 10.0], vec![10.0], None, 1e-12).is_err());
    assert!(NetworkMarginals::new(
        vec![10.0, 10.0],
        vec![10.0, 10.0],
        Some(vec!["A".to_string()]),
        1e-12
    )
    .is_err());
    // Negative marginals
    assert!(NetworkMarginals::new(vec![-1.0, 11.0], vec![5.0, 5.0], None, 1e-12).is_err());
    assert!(NetworkMarginals::new(vec![5.0, 5.0], vec![-1.0, 11.0], None, 1e-12).is_err());
    // Imbalanced sums
    assert!(NetworkMarginals::new(vec![10.0, 10.0], vec![10.0, 11.0], None, 1e-12).is_err());
    // Zero-diagonal polytope violation: a_0 + l_0 = 60 + 60 = 120 > Z = 100
    assert!(NetworkMarginals::new(vec![60.0, 40.0], vec![60.0, 40.0], None, 1e-12).is_err());
}

#[test]
fn robustness_tiny_n_and_disconnected_bank_across_all_pillars() {
    // N = 4 where bank 3 has a_3 = 0, l_3 = 0 (completely isolated bank)
    let marg = NetworkMarginals::new(
        vec![20.0, 15.0, 15.0, 0.0],
        vec![15.0, 20.0, 15.0, 0.0],
        None,
        1e-12,
    )
    .unwrap();
    let ras = reconstruct_max_entropy_ras(&marg, &RasConfig::default()).unwrap();
    for k in 0..4 {
        assert_close(ras.matrix.get(3, k).unwrap(), 0.0, 1e-15, "isolated row");
        assert_close(ras.matrix.get(k, 3).unwrap(), 0.0, 1e-15, "isolated col");
    }
    let md = reconstruct_min_density(&marg, &MinDensConfig::default()).unwrap();
    assert!(md.max_row_residual <= 1e-12 && md.max_col_residual <= 1e-12);

    let net = InterbankNetwork::new(
        ras.matrix,
        vec![5.0, 5.0, 5.0, 5.0],
        vec![10.0, 10.0, 10.0, 10.0],
        None,
        None,
    )
    .unwrap();
    let dr = compute_debtrank(&net, &[0.5, 0.0, 0.0, 0.0], &DebtRankConfig::default()).unwrap();
    assert_close(
        dr.final_distress[3],
        0.0,
        1e-15,
        "isolated bank zero distress",
    );
    let clr = compute_clearing_bounds(&net, 0.85, 0.85, 1e-12).unwrap();
    assert_close(
        clr.greatest.payments[3],
        0.0,
        1e-15,
        "isolated zero payment",
    );

    // Tiny N = 2, K = 1 asset class in FireSale
    let port = BankPortfolio::new(
        vec![100.0, 50.0],
        vec![10.0, 10.0],
        Matrix::from_vec(2, 1, vec![0.8, 0.5]).unwrap(),
        vec![1e-4],
        None,
        None,
    )
    .unwrap();
    let glt = run_firesale_linear_glt(&port, &[-0.05]).unwrap();
    assert!(glt.aggregate_vulnerability > 0.0);
    let dyn_res = run_firesale_single(&port, &[-0.05], &FireSaleConfig::default()).unwrap();
    assert!(dyn_res.total_equity_loss > 0.0);
}

#[test]
fn robustness_extreme_clearing_parameters_and_bounds() {
    let claims = Matrix::from_vec(2, 2, vec![0.0, 10.0, 10.0, 0.0]).unwrap();
    let net = InterbankNetwork::new(claims, vec![1.0, 1.0], vec![1.0, 1.0], None, None).unwrap();

    // alpha = 0, beta = 0 => in Least equilibrium, defaulting banks pay 0
    let b00 = compute_clearing_bounds(&net, 0.0, 0.0, 1e-12).unwrap();
    assert_close(b00.least.payments[0], 0.0, 1e-13, "alpha=0,beta=0 p^-");
    assert_close(b00.greatest.payments[0], 10.0, 1e-13, "alpha=0,beta=0 p^+");

    // alpha = 1, beta = 0 => least equilibrium pays e_i = 1.0
    let b10 = compute_clearing_bounds(&net, 1.0, 0.0, 1e-12).unwrap();
    assert_close(b10.least.payments[0], 1.0, 1e-13, "alpha=1,beta=0 p^-");

    // alpha = 0, beta = 1 => least equilibrium pays 0 (no external recovery to bootstrap cycle)
    let b01 = compute_clearing_bounds(&net, 0.0, 1.0, 1e-12).unwrap();
    assert_close(b01.least.payments[0], 0.0, 1e-13, "alpha=0,beta=1 p^-");

    // Zero interbank liabilities (all zero claims)
    let net_z = InterbankNetwork::new(
        Matrix::zeros(2, 2),
        vec![5.0, 5.0],
        vec![10.0, 10.0],
        None,
        None,
    )
    .unwrap();
    let bz = compute_clearing_bounds(&net_z, 0.5, 0.5, 1e-12).unwrap();
    assert_close(bz.multiplicity_gap_l1, 0.0, 1e-15, "zero claims gap");

    // Out-of-domain alpha, beta rejected
    assert!(compute_clearing_bounds(&net, -0.01, 0.5, 1e-12).is_err());
    assert!(compute_clearing_bounds(&net, 1.01, 0.5, 1e-12).is_err());
    assert!(compute_clearing_bounds(&net, 0.5, -0.01, 1e-12).is_err());
    assert!(compute_clearing_bounds(&net, 0.5, 1.01, 1e-12).is_err());
}

#[test]
fn robustness_extreme_debtrank_and_firesale_boundaries() {
    // 1. DebtRank with zero-equity initially insolvent bank & supercritical rho(Lambda) > 1
    let claims =
        Matrix::from_vec(3, 3, vec![0.0, 20.0, 0.0, 20.0, 0.0, 20.0, 0.0, 20.0, 0.0]).unwrap();
    let net = InterbankNetwork::new(
        claims,
        vec![0.0, 5.0, 5.0], // bank 0 has 0 equity => h_0(0) = 1.0
        vec![10.0, 10.0, 10.0],
        None,
        None,
    )
    .unwrap();
    let dr_sup = compute_debtrank(&net, &[0.0, 0.0, 0.0], &DebtRankConfig::default()).unwrap();
    assert_close(
        dr_sup.initial_distress[0],
        1.0,
        1e-15,
        "zero-eq initial h0=1",
    );
    for &h_i in dr_sup.final_distress.iter().take(3) {
        assert_close(h_i, 1.0, 1e-12, "supercritical saturation");
    }

    // Out-of-range shock rejected
    assert!(compute_debtrank(&net, &[-0.1, 0.0, 0.0], &DebtRankConfig::default()).is_err());
    assert!(compute_debtrank(&net, &[1.1, 0.0, 0.0], &DebtRankConfig::default()).is_err());
    assert!(compute_debtrank(&net, &[0.0, 0.0], &DebtRankConfig::default()).is_err());

    // 2. FireSale boundary constraints: zero price impact -> AV = 0, invalid portfolio rejected
    let port_zero_l = BankPortfolio::new(
        vec![100.0, 100.0],
        vec![10.0, 20.0],
        Matrix::from_vec(2, 2, vec![0.5, 0.4, 0.3, 0.5]).unwrap(),
        vec![0.0, 0.0],
        None,
        None,
    )
    .unwrap();
    let glt_z = run_firesale_linear_glt(&port_zero_l, &[-0.1, -0.1]).unwrap();
    assert_close(
        glt_z.aggregate_vulnerability,
        0.0,
        1e-15,
        "zero price impact AV",
    );

    // Invalid BankPortfolio cases
    assert!(BankPortfolio::new(
        vec![100.0],
        vec![120.0], // E > A
        Matrix::from_vec(1, 1, vec![0.5]).unwrap(),
        vec![1e-4],
        None,
        None
    )
    .is_err());
    assert!(BankPortfolio::new(
        vec![100.0],
        vec![10.0],
        Matrix::from_vec(1, 2, vec![0.7, 0.5]).unwrap(), // row sum = 1.2 > 1
        vec![1e-4, 1e-4],
        None,
        None
    )
    .is_err());
    assert!(BankPortfolio::new(
        vec![100.0],
        vec![10.0],
        Matrix::from_vec(1, 1, vec![-0.1]).unwrap(),
        vec![1e-4],
        None,
        None
    )
    .is_err());

    // Non-square claims matrix rejected
    let rect = Matrix::from_vec(2, 3, vec![0.0; 6]).unwrap();
    assert!(InterbankNetwork::new(rect, vec![1.0, 1.0], vec![1.0, 1.0], None, None).is_err());

    // Non-zero diagonal claims rejected
    let diag_nz = Matrix::from_vec(2, 2, vec![0.1, 1.0, 1.0, 0.0]).unwrap();
    assert!(InterbankNetwork::new(diag_nz, vec![1.0, 1.0], vec![1.0, 1.0], None, None).is_err());
}

#[test]
fn robustness_csv_io_and_rng_stats_edge_cases() {
    // CSV parsing edge cases
    assert!(parse_csv_line("\"unterminated,field", 1).is_err());
    let quoted = parse_csv_line("\"hello, \"\"world\"\"\",42.5,", 1).unwrap();
    assert_eq!(quoted, vec!["hello, \"world\"", "42.5", ""]);
    assert!(parse_f64_required("NaN", 2, "x").is_err());
    assert!(parse_f64_required("inf", 2, "x").is_err());
    assert!(parse_f64_required("", 2, "x").is_err());
    assert_eq!(parse_f64_optional("", 2, "x").unwrap(), None);
    assert!(CsvTable::from_reader("a,b\n1,2,3\n".as_bytes()).is_err());
    assert!(CsvTable::from_reader("".as_bytes()).is_err());
    assert!(read_matrix_csv("/nonexistent/path/that/does/not/exist.csv").is_err());

    // RNG & stats validation
    let mut rng = Xoshiro256PlusPlus::from_seed(1);
    assert!(rng.next_usize_bounded(0).is_err());
    assert!(rng.normal(0.0, -1.0).is_err());
    assert!(rng.gamma(0.0, 1.0).is_err());
    assert!(rng.chi_squared(0.0).is_err());
    assert!(rng.beta(0.0, 1.0).is_err());
    assert!(rng.dirichlet(&[]).is_err());

    let mut w = WelfordStats::new();
    assert!(w.mean().is_none());
    w.push(3.0).unwrap();
    assert!(w.sample_variance().is_none());
    w.push(5.0).unwrap();
    assert!(w.sample_variance().is_some());
    assert!(w.sample_skewness().is_none());
    w.push(7.0).unwrap();
    assert!(w.sample_excess_kurtosis().is_none());
    assert!(expected_shortfall_sorted(&[1.0, 2.0], 1.0).is_err());
    assert!(normal_inv_cdf(0.0).is_err());
    assert!(normal_inv_cdf(1.0).is_err());

    // Prior-based RAS rejects non-matching prior dimensions or negative entries
    let marg = make_balanced_marginals(3, 121, false);
    let bad_prior =
        Matrix::from_vec(3, 3, vec![0.0, -1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]).unwrap();
    assert!(reconstruct_max_entropy_with_prior(&marg, &bad_prior, &RasConfig::default()).is_err());
}

// ============================================================================
// F. Stage 7 Adversarial Reviewer-2 Regression Tests
// ============================================================================

#[test]
fn reviewer2_small_scale_invariance_lu_qr_cholesky_jacobi_clearing_marginals() {
    // 1. Scale 1e-15 well-conditioned linear systems must NOT falsely fail as singular
    let s = 1e-15_f64;
    let a = Matrix::from_vec(2, 2, vec![4.0 * s, 1.0 * s, 1.0 * s, 3.0 * s]).unwrap();
    let b = vec![5.0 * s, 4.0 * s];
    let x = lu_solve(&a, &b).expect("small-scale LU must succeed");
    assert_close(x[0], 1.0, 1e-12, "small-scale LU x[0]");
    assert_close(x[1], 1.0, 1e-12, "small-scale LU x[1]");

    // QR least squares at 1e-160 and 1e+160 scales (tests scaled Householder norm)
    for &scale in &[1e-160_f64, 1e160_f64] {
        let m_qr =
            Matrix::from_vec(2, 2, vec![3.0 * scale, 0.0, 4.0 * scale, 5.0 * scale]).unwrap();
        let qr = QrFactorization::decompose(&m_qr).expect("scaled QR must not overflow/underflow");
        let sol = qr
            .solve_least_squares(&[3.0 * scale, 9.0 * scale])
            .expect("scaled QR solve");
        assert_close(sol[0], 1.0, 1e-12, "scaled QR x[0]");
        assert_close(sol[1], 1.0, 1e-12, "scaled QR x[1]");
    }

    // 2. Small-scale Jacobi eigensolver MUST actually rotate off-diagonal entries ~ 1e-15
    let sym_small = Matrix::from_vec(2, 2, vec![3.0 * s, 1.0 * s, 1.0 * s, 3.0 * s]).unwrap();
    let eig = jacobi_eigen_symmetric(&sym_small, 1e-13, 100).unwrap();
    assert_close(
        eig.eigenvalues[0] / s,
        4.0,
        1e-11,
        "small-scale Jacobi lambda_0",
    );
    assert_close(
        eig.eigenvalues[1] / s,
        2.0,
        1e-11,
        "small-scale Jacobi lambda_1",
    );

    // 3. Asymmetric tiny matrix MUST be rejected by Cholesky & Jacobi
    let asym_small = Matrix::from_vec(2, 2, vec![1e-12, 0.0, 1e-11, 1e-12]).unwrap();
    assert!(cholesky_lower(&asym_small).is_err());
    assert!(jacobi_eigen_symmetric(&asym_small, 1e-12, 50).is_err());

    // 4. Tiny-scale clearing: bank with p_bar = 1e-14 and zero assets MUST default (not falsely solvent)
    let claims_tiny = Matrix::from_vec(2, 2, vec![0.0, 0.0, 1e-14, 0.0]).unwrap();
    let net_tiny =
        InterbankNetwork::new(claims_tiny, vec![0.0, 1e-13], vec![0.0, 1e-13], None, None).unwrap();
    let clr = compute_clearing_vector(&net_tiny, &ClearingConfig::eisenberg_noe()).unwrap();
    assert!(clr.defaulted[0], "zero-asset tiny bank must default");
    assert_close(clr.payments[0], 0.0, 1e-25, "tiny bank payment must be 0");

    // 5. Tiny-scale imbalanced marginals MUST be rejected by NetworkMarginals::new
    assert!(NetworkMarginals::new(vec![1e-12, 0.0], vec![0.0, 0.0], None, 1e-10).is_err());
}

#[test]
fn reviewer2_tail_precision_normal_welch_jb_es_constant_invariance() {
    // 1. Deep left-tail normal_cdf and normal_inv_cdf avoid 1 - (1 - q) cancellation
    let p_deep = normal_cdf(-9.0);
    // Exact Phi(-9) = 1.1285884059538324e-19
    assert!(p_deep > 1.0e-19 && p_deep < 1.3e-19, "Phi(-9)={p_deep:.6e}");
    let z_inv = normal_inv_cdf(1e-20).unwrap();
    assert_close(
        z_inv,
        -9.262_340_089_798_408,
        1e-10,
        "normal_inv_cdf(1e-20)",
    );
    // Exact IEEE-754 complement symmetry: note `1.0 - 1e-15` rounds to `1.0 - 9*2^-53 != 1 - 1e-15`,
    // so test exact representable complement `1.0 - p_hi` and an exact dyadic tail `2^-50`.
    let p_hi = 1.0 - 1e-15;
    let z_hi = normal_inv_cdf(p_hi).unwrap();
    assert_close(
        z_hi,
        -normal_inv_cdf(1.0 - p_hi).unwrap(),
        1e-12,
        "normal_inv_cdf IEEE complement symmetry",
    );
    let q_dyadic = 2.0_f64.powi(-50);
    assert_close(
        normal_inv_cdf(1.0 - q_dyadic).unwrap(),
        -normal_inv_cdf(q_dyadic).unwrap(),
        1e-12,
        "normal_inv_cdf dyadic 2^-50 symmetry",
    );

    // 1b. ln_gamma shift accuracy for tiny x < 0.5 and f_cdf overflow guard on extreme x
    let exact_lg_1e4 = 9.210_282_658_633_963; // math.lgamma(1e-4)
    assert_close(
        ln_gamma(1e-4).unwrap(),
        exact_lg_1e4,
        1e-13,
        "ln_gamma(1e-4) shifted Lanczos accuracy",
    );
    assert_close(
        f_cdf(1e308, 10.0, 20.0).unwrap(),
        1.0,
        1e-15,
        "f_cdf extreme x overflow guard",
    );

    // 1c. Row-equilibrated scaled partial pivoting must solve diagonally disparate systems (10^16x span)
    let disparate = Matrix::from_vec(2, 2, vec![1e8, 0.0, 0.0, 1e-8]).unwrap();
    let sol_disp =
        lu_solve(&disparate, &[2e8, 3e-8]).expect("disparate-row LU must not falsely fail");
    assert_close(sol_disp[0], 2.0, 1e-13, "disparate LU x[0]");
    assert_close(sol_disp[1], 3.0, 1e-13, "disparate LU x[1]");

    // 2. Welch t-test p-value stays strictly positive & accurate for large |t|
    let a = [100.0, 100.1, 99.9, 100.05, 99.95, 100.02, 99.98, 100.01];
    let b = [0.0, 0.1, -0.1, 0.05, -0.05, 0.02, -0.02, 0.01];
    let wt = banknet_core::welch_t_test(&a, &b).unwrap();
    assert!(
        wt.p_value > 0.0 && wt.p_value < 1e-30,
        "welch deep p={:.3e}",
        wt.p_value
    );

    // 3. Jarque-Bera exact chi2_2 survival function exp(-jb/2) avoids zeroing out at jb ~ 80
    let mut heavy = vec![0.0; 100];
    heavy[0] = 10.0;
    let (jb, jb_p) = banknet_core::jarque_bera_test(&heavy).unwrap();
    assert!(jb > 100.0 && jb_p == (-0.5 * jb).exp());

    // 4. Expected Shortfall exact constant invariance (0 ULP error at alpha = 0.95, n = 1000)
    let const_vec = vec![1.0_f64; 1_000];
    let es95 = expected_shortfall_sorted(&const_vec, 0.95).unwrap();
    assert_eq!(es95, 1.0, "ES_95([1.0; 1000]) must be bit-exact 1.0");
}

#[test]
fn reviewer2_ras_tight_tol_multiplicative_and_battiston_max_iter() {
    // 1. RAS must never accept a residual exceeding user's abs_tol + rel_tol * max_marg
    let marg =
        NetworkMarginals::new(vec![2e-6, 3e-6, 5e-6], vec![3e-6, 4e-6, 3e-6], None, 1e-12).unwrap();
    let tight_cfg = RasConfig {
        abs_tol: 1e-15,
        rel_tol: 1e-15,
        max_iter: 10_000,
        ..RasConfig::default()
    };
    let res = reconstruct_max_entropy_ras(&marg, &tight_cfg).unwrap();
    let max_m = 5e-6_f64;
    let allowed = tight_cfg.abs_tol + tight_cfg.rel_tol * max_m;
    assert!(
        res.max_row_residual <= allowed && res.max_col_residual <= allowed,
        "RAS residual ({:.3e}, {:.3e}) exceeded tight tol {:.3e}",
        res.max_row_residual,
        res.max_col_residual,
        allowed
    );

    // 2. Battiston2012 must return ConvergenceFailure if max_iter truncates active distress waves
    let mut chain = Matrix::zeros(4, 4);
    chain.set(1, 0, 5.0).unwrap();
    chain.set(2, 1, 5.0).unwrap();
    chain.set(3, 2, 5.0).unwrap();
    let net = InterbankNetwork::new(chain, vec![10.0; 4], vec![10.0; 4], None, None).unwrap();
    let trunc_cfg = DebtRankConfig {
        variant: DebtRankVariant::Battiston2012,
        max_iter: 1,
        ..DebtRankConfig::default()
    };
    assert!(compute_debtrank(&net, &[0.5, 0.0, 0.0, 0.0], &trunc_cfg).is_err());

    // 3. Complete regular RAS network must have None degree_assortativity (no 1-pass cancellation NaN)
    let ras_reg = reconstruct_max_entropy_ras(
        &make_balanced_marginals(20, 77, false),
        &RasConfig::default(),
    )
    .unwrap();
    let net_reg =
        InterbankNetwork::new(ras_reg.matrix, vec![10.0; 20], vec![10.0; 20], None, None).unwrap();
    let topo = net_reg.topology_metrics(1e-15).unwrap();
    assert_eq!(topo.degree_assortativity, None);
}

#[test]
fn reviewer2_firesale_exp_m1_and_zero_illiquid_symmetric_debt_conservation() {
    // 1. Exponential price impact on tiny shock must match first-order linear to < 1e-12 relative
    let m = Matrix::from_vec(2, 2, vec![0.5, 0.5, 0.4, 0.6]).unwrap();
    let port = BankPortfolio::new(
        vec![100.0, 100.0],
        vec![20.0, 20.0],
        m,
        vec![1e-15, 1e-15],
        None,
        None,
    )
    .unwrap();
    let shock = [-1e-4, -1e-4];
    let lin = run_firesale_single(&port, &shock, &FireSaleConfig::default()).unwrap();
    let exp = run_firesale_single(
        &port,
        &shock,
        &FireSaleConfig {
            price_impact_model: PriceImpactModel::Exponential,
            ..FireSaleConfig::default()
        },
    )
    .unwrap();
    let rel_err = (exp.spillover_equity_loss - lin.spillover_equity_loss).abs()
        / lin.spillover_equity_loss.abs().max(1e-30);
    assert!(
        rel_err < 1e-10,
        "Exponential exp_m1 spillover diverged from linear at tiny impact: rel_err={rel_err:.3e}"
    );

    // 2. Bank holding 100% cash (0 illiquid assets) in symmetric mode must not suffer spurious debt changes
    let m_cash = Matrix::from_vec(2, 1, vec![0.0, 0.8]).unwrap();
    let port_cash = BankPortfolio::new(
        vec![100.0, 100.0],
        vec![10.0, 10.0],
        m_cash,
        vec![1e-4],
        None,
        None,
    )
    .unwrap();
    let res = run_firesale_single(
        &port_cash,
        &[0.02],
        &FireSaleConfig {
            deleveraging_only: false,
            ..FireSaleConfig::default()
        },
    )
    .unwrap();
    assert_close(
        res.final_equity[0],
        10.0,
        1e-14,
        "100% cash bank equity unchanged",
    );
}
