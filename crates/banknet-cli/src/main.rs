//! Zero-dependency production CLI for `banknet-rs`.
//!
//! Uses only Rust `std` (`std::env::args`, `std::time::Instant`, `std::thread`) and
//! `banknet-core` — zero external argument parsing, serialization, or RNG crates.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use banknet_core::io::{
    build_fdic_firesale_portfolio, build_fdic_wholesale_marginals, clearing_bounds_to_json,
    clearing_result_to_json, debtrank_result_to_json, firesale_batch_to_json,
    firesale_single_to_json, glt_result_to_json, json_bool_array, json_escape, json_f64,
    json_f64_array, json_opt_f64, load_bis_lbs_csv, load_fdic_call_reports_csv,
    load_fdic_wholesale_csv, mindens_result_to_json, parse_f64_optional, parse_f64_required,
    ras_result_to_json, read_matrix_csv, write_matrix_csv, CsvTable,
};
use banknet_core::linalg::{lu_solve, neumaier_sum, quantile_type7_sorted};
use banknet_core::{
    compute_debtrank, leverage_matrix, reconstruct_max_entropy_ras, reconstruct_min_density,
    run_firesale_linear_glt, run_firesale_scenarios, run_firesale_single, BankPortfolio,
    ClearingConfig, ClearingContext, ClearingEquilibrium, DebtRankConfig, DebtRankVariant,
    FireSaleConfig, InterbankNetwork, LiquidationRule, Matrix, MinDensConfig, MinDensSelectionMode,
    NetworkMarginals, RasConfig, RasMode, ScenarioShockSpec, ShockDistribution, ValuationFunction,
    Xoshiro256PlusPlus,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    println!(
        "banknet {VERSION} — Interbank Systemic Contagion Engine (Pure Base Rust)\n\
         \n\
         USAGE:\n\
         \tbanknet <COMMAND> [OPTIONS]\n\
         \n\
         PRODUCTION COMMANDS:\n\
         \testimate      Full 4-pillar contagion pipeline on CSV data (RAS, MinDens, DebtRank, Clearing, Fire-Sales)\n\
         \t              --input FILE.csv [--output FILE.json] [--threads N] [--max-banks N]\n\
         \t              [--scenarios S] [--bootstrap B] [--alpha F64] [--beta F64] [--seed U64]\n\
         \t              [--shock-bank IDX] [--shock-size F64] [--date YYYY-MM-DD] [--call-reports FILE.csv]\n\
         \tparity        Exact numerical parity suite writing full machine-readable metrics/vectors JSON\n\
         \t              --input FILE.csv [--output FILE.json] [--threads N] [--scenarios S]\n\
         \t              [--alpha F64] [--beta F64] [--shock-bank IDX] [--shock-size F64] [--seed U64]\n\
         \tbench         Cold + warm end-to-end timing benchmark reporting median ms + key estimates\n\
         \t              --input FILE.csv [--runs R] [--threads N] [--output FILE.json]\n\
         \t              [--max-banks N] [--scenarios S] [--bootstrap B] [--seed U64]\n\
         \tdemo          Self-contained synthetic core-periphery contagion benchmark with formatted summary\n\
         \t              [--banks N] [--scenarios S] [--threads N] [--seed U64]\n\
         \n\
         MODULE COMMANDS:\n\
         \treconstruct   Max-Entropy RAS & Anand-Craig-von Peter Minimum-Density reconstruction\n\
         \t              [--marginals FILE.csv | --demo N] [--method ras|mindens]\n\
         \t              [--seed U64] [--refinement-steps U] [--out-matrix FILE.csv] [--output FILE.json]\n\
         \tdebtrank      Battiston (2012) & Bardoscia (2015/2016) linear/nonlinear DebtRank\n\
         \t              [--claims FILE.csv | --demo N] [--variant linear|battiston|exp|power|threshold]\n\
         \t              [--alpha F64] [--shock-bank IDX] [--shock-size F64] [--threads N] [--output FILE.json]\n\
         \tclearing      Rogers-Veraart (2013) & Eisenberg-Noe (2001) clearing payments\n\
         \t              [--claims FILE.csv | --demo N] [--alpha F64] [--beta F64] [--bounds] [--output FILE.json]\n\
         \tfiresale      Greenwood-Landier-Thesmar (2015) fire-sale deleveraging cascades\n\
         \t              [--demo N] [--mode glt|single|mc] [--scenarios S] [--shock F64]\n\
         \t              [--threads N] [--seed U64] [--output FILE.json]\n\
         \thelp          Show this usage message\n\
         \tversion       Print crate version"
    );
}

fn find_flag(args: &[String], flag: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            return args.get(i + 1).cloned();
        }
        if let Some(val) = args[i].strip_prefix(&format!("{flag}=")) {
            return Some(val.to_string());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_usize_flag(args: &[String], flag: &str, default: usize) -> Result<usize, String> {
    match find_flag(args, flag) {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid usize for `{flag}`: `{v}`")),
        None => Ok(default),
    }
}

fn parse_opt_usize_flag(args: &[String], flag: &str) -> Result<Option<usize>, String> {
    match find_flag(args, flag) {
        Some(v) => {
            let parsed = v
                .parse::<usize>()
                .map_err(|_| format!("invalid usize for `{flag}`: `{v}`"))?;
            if parsed == 0 {
                return Err(format!("`{flag}` must be >= 1, got 0"));
            }
            Ok(Some(parsed))
        }
        None => Ok(None),
    }
}

fn parse_u64_flag(args: &[String], flag: &str, default: u64) -> Result<u64, String> {
    match find_flag(args, flag) {
        Some(v) => v
            .parse::<u64>()
            .map_err(|_| format!("invalid u64 for `{flag}`: `{v}`")),
        None => Ok(default),
    }
}

fn parse_f64_flag(args: &[String], flag: &str, default: f64) -> Result<f64, String> {
    match find_flag(args, flag) {
        Some(v) => v
            .parse::<f64>()
            .map_err(|_| format!("invalid f64 for `{flag}`: `{v}`")),
        None => Ok(default),
    }
}

fn resolve_threads(opt: Option<usize>) -> usize {
    opt.unwrap_or_else(|| {
        thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    })
    .max(1)
}

/// Unified loaded banking system ready for all 4 methodological pillars.
struct LoadedBankingDataset {
    source_format: String,
    marginals: NetworkMarginals,
    equity: Vec<f64>,
    external_assets: Vec<f64>,
    total_assets: Vec<f64>,
    portfolio: BankPortfolio,
    initial_shock: Option<Vec<f64>>,
    firesale_shock: Vec<f64>,
    explicit_claims: Option<Matrix>,
}

/// Ensures exact marginal balance and strict zero-diagonal feasibility $a_i + l_i \le 0.98 Z$.
fn balance_marginals(
    mut assets: Vec<f64>,
    mut liabilities: Vec<f64>,
    ids: Vec<String>,
) -> Result<NetworkMarginals, String> {
    let n = assets.len();
    if n < 2 {
        return Err(format!("need at least 2 banks, got {n}"));
    }
    let sum_l = neumaier_sum(&liabilities);
    let sum_a = neumaier_sum(&assets);
    if sum_l <= 0.0 || sum_a <= 0.0 {
        return Err(
            "interbank asset and liability marginals must have positive total volume".to_string(),
        );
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

    // Clamp single-bank dominance iteratively so a_i + l_i <= 0.98 * Z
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
    NetworkMarginals::new(assets, liabilities, Some(ids), 1e-10).map_err(|e| e.to_string())
}

fn find_any_col(table: &CsvTable, names: &[&str]) -> Option<usize> {
    for &name in names {
        if let Ok(idx) = table.col_index(name) {
            return Some(idx);
        }
    }
    None
}

/// Auto-detects CSV schema and constructs a unified [`LoadedBankingDataset`] for all 4 pillars.
fn load_banking_dataset(
    input_path: &str,
    max_banks: usize,
    date_override: Option<&str>,
    call_reports_override: Option<&str>,
) -> Result<LoadedBankingDataset, String> {
    let table = CsvTable::from_path(input_path).map_err(|e| e.to_string())?;
    let has_col = |name: &str| table.headers.iter().any(|h| h == name);

    // 1. Real FDIC Wholesale Funding CSV
    if has_col("fed_funds_purchased_thousands") && has_col("repo_borrowings_thousands") {
        let ws = load_fdic_wholesale_csv(input_path).map_err(|e| e.to_string())?;
        let chosen_date = match date_override {
            Some(d) => d.to_string(),
            None => {
                // Pick the latest reporting date that has the richest cross-section (>= 100 banks, prefer 2025-12-31 or latest)
                let mut counts: BTreeMap<String, usize> = BTreeMap::new();
                for r in &ws {
                    if r.total_wholesale_thousands() > 0.0 {
                        *counts.entry(r.report_date.clone()).or_insert(0) += 1;
                    }
                }
                counts
                    .iter()
                    .rev()
                    .find(|(_, &c)| c >= 50)
                    .or_else(|| counts.iter().max_by_key(|(_, &c)| c))
                    .map(|(d, _)| d.clone())
                    .ok_or_else(|| "no positive wholesale funding records found".to_string())?
            }
        };

        let marginals = build_fdic_wholesale_marginals(&ws, &chosen_date, max_banks, true)
            .map_err(|e| e.to_string())?;

        // Locate companion FDIC Call Reports CSV if provided or in sibling directory
        let sibling_cr = Path::new(input_path)
            .parent()
            .map(|p| p.join("fdic_call_reports_real.csv"));
        let cr_path = call_reports_override
            .map(Path::new)
            .or_else(|| sibling_cr.as_deref().filter(|p| p.exists()));

        let cr_records = match cr_path {
            Some(p) if p.exists() => load_fdic_call_reports_csv(p).map_err(|e| e.to_string())?,
            _ => Vec::new(),
        };

        let n = marginals.len();
        let mut cr_map: HashMap<&str, &banknet_core::io::FdicCallReportRecord> = HashMap::new();
        for c in &cr_records {
            if c.report_date == chosen_date {
                cr_map.insert(c.idrssd.as_str(), c);
            }
        }
        let mut equity = Vec::with_capacity(n);
        let mut ext_assets = Vec::with_capacity(n);
        let mut tot_assets = Vec::with_capacity(n);
        for i in 0..n {
            let ai = marginals.assets[i];
            let li = marginals.liabilities[i];
            if let Some(cr) = cr_map.get(marginals.bank_ids[i].as_str()) {
                let eq = cr.tier1_capital.unwrap_or(cr.total_equity).max(1.0);
                let ta = cr.total_assets.max(ai + eq);
                let ea = (ta - ai).max(0.0);
                equity.push(eq);
                ext_assets.push(ea);
                tot_assets.push(ta);
            } else {
                let scale = ai.max(li).max(1.0);
                let ta = (scale / 0.15).max(ai + 0.10 * scale);
                let eq = 0.10 * ta;
                let ea = (ta - ai).max(0.0);
                equity.push(eq);
                ext_assets.push(ea);
                tot_assets.push(ta);
            }
        }

        // Build fire-sale portfolio: prefer real Call Reports join when available, else derive from balance sheets
        let portfolio = if !cr_records.is_empty() {
            let total_cr_assets: f64 = cr_records
                .iter()
                .filter(|c| c.report_date == chosen_date && c.total_assets > 0.0)
                .map(|c| c.total_assets)
                .sum();
            let base_l = 0.05 / total_cr_assets.max(1.0);
            match build_fdic_firesale_portfolio(
                &cr_records,
                &ws,
                &chosen_date,
                max_banks,
                [base_l, 2.0 * base_l, 3.0 * base_l],
            ) {
                Ok(p) if p.num_banks() >= 10 => p,
                _ => default_portfolio_from_balance_sheets(
                    &marginals.bank_ids,
                    &tot_assets,
                    &equity,
                    &marginals.assets,
                )?,
            }
        } else {
            default_portfolio_from_balance_sheets(
                &marginals.bank_ids,
                &tot_assets,
                &equity,
                &marginals.assets,
            )?
        };
        let k = portfolio.num_assets();
        return Ok(LoadedBankingDataset {
            source_format: format!("fdic_wholesale_funding ({chosen_date})"),
            marginals,
            equity,
            external_assets: ext_assets,
            total_assets: tot_assets,
            portfolio,
            initial_shock: None,
            firesale_shock: vec![-0.05; k],
            explicit_claims: None,
        });
    }

    // 2. Real FDIC Call Reports CSV
    if has_col("total_assets") && has_col("total_equity") && has_col("report_date") {
        let cr = load_fdic_call_reports_csv(input_path).map_err(|e| e.to_string())?;
        let chosen_date = match date_override {
            Some(d) => d.to_string(),
            None => {
                let mut counts: BTreeMap<String, usize> = BTreeMap::new();
                for r in &cr {
                    if r.total_assets > 0.0 && r.total_equity > 0.0 {
                        *counts.entry(r.report_date.clone()).or_insert(0) += 1;
                    }
                }
                counts
                    .iter()
                    .rev()
                    .find(|(_, &c)| c >= 20)
                    .or_else(|| counts.iter().max_by_key(|(_, &c)| c))
                    .map(|(d, _)| d.clone())
                    .ok_or_else(|| "no valid FDIC call report rows found".to_string())?
            }
        };

        let mut rows: Vec<&banknet_core::io::FdicCallReportRecord> = cr
            .iter()
            .filter(|r| {
                r.report_date == chosen_date
                    && r.total_assets > 0.0
                    && r.tier1_capital.unwrap_or(r.total_equity) > 0.0
                    && r.tier1_capital.unwrap_or(r.total_equity) < r.total_assets
            })
            .collect();
        rows.sort_by(|a, b| {
            b.total_assets
                .partial_cmp(&a.total_assets)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.idrssd.cmp(&b.idrssd))
        });
        if rows.len() > max_banks {
            rows.truncate(max_banks);
        }
        if rows.len() < 2 {
            return Err(format!(
                "fewer than 2 valid FDIC call report banks for `{chosen_date}`"
            ));
        }
        let n = rows.len();
        let mut ids = Vec::with_capacity(n);
        let mut ib_assets = Vec::with_capacity(n);
        let mut ib_liabs = Vec::with_capacity(n);
        let mut equity = Vec::with_capacity(n);
        let mut tot_assets = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n * 3);

        for r in &rows {
            let a = r.total_assets;
            let eq = r.tier1_capital.unwrap_or(r.total_equity);
            let dep = r.total_deposits.unwrap_or(0.80 * a);
            let non_dep_liab = (a - eq - dep).max(0.02 * a);
            let loans = r.total_loans_net.unwrap_or(0.65 * a).clamp(0.0, 0.92 * a);
            let sec_ib = (a - loans).max(0.03 * a);
            ids.push(r.idrssd.clone());
            ib_assets.push((0.35 * sec_ib).max(1.0));
            ib_liabs.push(non_dep_liab.max(1.0));
            equity.push(eq);
            tot_assets.push(a);

            let w_loans = (loans / a).min(0.90);
            let rem = (0.95 - w_loans).max(0.0);
            let w_ws = (non_dep_liab / a).min(0.5 * rem);
            let w_sec = (rem - w_ws).max(0.0);
            weights.push(w_loans);
            weights.push(w_sec);
            weights.push(w_ws);
        }
        let marginals = balance_marginals(ib_assets, ib_liabs, ids.clone())?;
        let ext_assets: Vec<f64> = (0..n)
            .map(|i| (tot_assets[i] - marginals.assets[i]).max(0.0))
            .collect();
        let sys_assets = neumaier_sum(&tot_assets).max(1.0);
        let base_l = 0.05 / sys_assets;
        let m = Matrix::from_vec(n, 3, weights).map_err(|e| e.to_string())?;
        let portfolio = BankPortfolio::new(
            tot_assets.clone(),
            equity.clone(),
            m,
            vec![base_l, 2.0 * base_l, 3.0 * base_l],
            Some(ids),
            Some(vec![
                "net_loans".to_string(),
                "securities_other".to_string(),
                "wholesale_claims".to_string(),
            ]),
        )
        .map_err(|e| e.to_string())?;
        return Ok(LoadedBankingDataset {
            source_format: format!("fdic_call_reports ({chosen_date})"),
            marginals,
            equity,
            external_assets: ext_assets,
            total_assets: tot_assets,
            portfolio,
            initial_shock: None,
            firesale_shock: vec![-0.05, -0.03, -0.02],
            explicit_claims: None,
        });
    }

    // 3. Real BIS Locational Banking Statistics CSV
    if has_col("rep_iso3") && has_col("measure_code") && has_col("value") {
        let bis = load_bis_lbs_csv(input_path).map_err(|e| e.to_string())?;
        let chosen_period = match date_override {
            Some(d) => d.to_string(),
            None => {
                let mut counts: BTreeMap<String, usize> = BTreeMap::new();
                for r in &bis {
                    if !r.cp_iso3.is_empty() && r.value_usd_millions > 0.0 {
                        *counts.entry(r.period.clone()).or_insert(0) += 1;
                    }
                }
                counts
                    .iter()
                    .rev()
                    .find(|(_, &c)| c >= 20)
                    .or_else(|| counts.iter().max_by_key(|(_, &c)| c))
                    .map(|(p, _)| p.clone())
                    .ok_or_else(|| "no positive BIS LBS rows found".to_string())?
            }
        };
        let mut by_country: BTreeMap<String, (f64, f64)> = BTreeMap::new();
        for r in &bis {
            if r.period != chosen_period || r.cp_iso3.is_empty() || r.value_usd_millions <= 0.0 {
                continue;
            }
            if r.measure_code == "C" {
                by_country.entry(r.rep_iso3.clone()).or_insert((0.0, 0.0)).0 +=
                    r.value_usd_millions;
                by_country.entry(r.cp_iso3.clone()).or_insert((0.0, 0.0)).1 += r.value_usd_millions;
            } else if r.measure_code == "L" {
                by_country.entry(r.rep_iso3.clone()).or_insert((0.0, 0.0)).1 +=
                    r.value_usd_millions;
                by_country.entry(r.cp_iso3.clone()).or_insert((0.0, 0.0)).0 += r.value_usd_millions;
            }
        }
        let mut nodes: Vec<(String, f64, f64)> = by_country
            .into_iter()
            .filter(|(_, (a, l))| *a > 0.0 || *l > 0.0)
            .map(|(iso, (a, l))| (iso, a.max(1.0), l.max(1.0)))
            .collect();
        nodes.sort_by(|a, b| {
            (b.1 + b.2)
                .partial_cmp(&(a.1 + a.2))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        if nodes.len() > max_banks {
            nodes.truncate(max_banks);
        }
        let n = nodes.len();
        let ids: Vec<String> = nodes.iter().map(|x| x.0.clone()).collect();
        let a_vec: Vec<f64> = nodes.iter().map(|x| x.1).collect();
        let l_vec: Vec<f64> = nodes.iter().map(|x| x.2).collect();
        let marginals = balance_marginals(a_vec, l_vec, ids.clone())?;
        let tot_assets: Vec<f64> = (0..n)
            .map(|i| (marginals.assets[i].max(marginals.liabilities[i]) / 0.25).max(10.0))
            .collect();
        let equity: Vec<f64> = tot_assets.iter().map(|&a| 0.10 * a).collect();
        let ext_assets: Vec<f64> = (0..n)
            .map(|i| (tot_assets[i] - marginals.assets[i]).max(0.0))
            .collect();
        let portfolio =
            default_portfolio_from_balance_sheets(&ids, &tot_assets, &equity, &marginals.assets)?;
        let k = portfolio.num_assets();
        return Ok(LoadedBankingDataset {
            source_format: format!("bis_lbs ({chosen_period})"),
            marginals,
            equity,
            external_assets: ext_assets,
            total_assets: tot_assets,
            portfolio,
            initial_shock: None,
            firesale_shock: vec![-0.05; k],
            explicit_claims: None,
        });
    }

    // 4. Unified Bank Balance-Sheet / Marginals CSV
    let c_assets = find_any_col(
        &table,
        &["interbank_assets", "assets", "ib_assets", "a", "a_i"],
    );
    let c_liabs = find_any_col(
        &table,
        &[
            "interbank_liabilities",
            "liabilities",
            "ib_liabilities",
            "l",
            "l_i",
        ],
    );
    if let (Some(ca), Some(cl)) = (c_assets, c_liabs) {
        let c_id = find_any_col(&table, &["bank_id", "id", "idrssd", "bank", "name"]);
        let c_eq = find_any_col(&table, &["equity", "tier1_capital", "total_equity", "e_i"]);
        let c_ext = find_any_col(&table, &["external_assets", "ext_assets", "e_ext"]);
        let c_tot = find_any_col(&table, &["total_assets", "tot_assets"]);
        let c_shock = find_any_col(&table, &["shock", "initial_shock", "debtrank_shock"]);

        // Detect explicit portfolio weight columns (`w_0`, `w_1`, ... or `w_loans`, `w_securities`, `w_wholesale`)
        let weight_cols: Vec<(usize, String)> = table
            .headers
            .iter()
            .enumerate()
            .filter(|(_, h)| h.starts_with("w_") || h.starts_with("weight_"))
            .map(|(idx, h)| (idx, h.clone()))
            .collect();

        let nrows = table.rows.len().min(max_banks);
        if nrows < 2 {
            return Err(format!("CSV requires at least 2 bank rows, got {nrows}"));
        }
        let mut ids = Vec::with_capacity(nrows);
        let mut assets = Vec::with_capacity(nrows);
        let mut liabs = Vec::with_capacity(nrows);
        let mut equity = Vec::with_capacity(nrows);
        let mut ext_assets = Vec::with_capacity(nrows);
        let mut tot_assets = Vec::with_capacity(nrows);
        let mut shocks = Vec::with_capacity(nrows);
        let mut weight_data = Vec::with_capacity(nrows * weight_cols.len().max(1));

        for (idx, row) in table.rows.iter().take(nrows).enumerate() {
            let line = idx + 2;
            let id = match c_id {
                Some(ci) => row[ci].clone(),
                None => format!("BANK_{idx:04}"),
            };
            let ai = parse_f64_required(&row[ca], line, "interbank_assets")
                .map_err(|e| e.to_string())?;
            let li = parse_f64_required(&row[cl], line, "interbank_liabilities")
                .map_err(|e| e.to_string())?;
            let eq_opt = match c_eq {
                Some(ci) => {
                    parse_f64_optional(&row[ci], line, "equity").map_err(|e| e.to_string())?
                }
                None => None,
            };
            let ext_opt = match c_ext {
                Some(ci) => parse_f64_optional(&row[ci], line, "external_assets")
                    .map_err(|e| e.to_string())?,
                None => None,
            };
            let tot_opt = match c_tot {
                Some(ci) => {
                    parse_f64_optional(&row[ci], line, "total_assets").map_err(|e| e.to_string())?
                }
                None => None,
            };

            let eq = eq_opt.unwrap_or_else(|| (0.25 * ai.max(li)).max(1.0));
            let ext = ext_opt.unwrap_or_else(|| match tot_opt {
                Some(ta) => (ta - ai).max(0.0),
                None => (0.30 * ai.max(li)).max(0.0),
            });
            let ta = tot_opt.unwrap_or_else(|| (ai + ext).max(eq + 1e-6));

            if let Some(cs) = c_shock {
                let sv = parse_f64_optional(&row[cs], line, "shock")
                    .map_err(|e| e.to_string())?
                    .unwrap_or(0.0);
                shocks.push(sv);
            }
            for &(wc, ref wname) in &weight_cols {
                let wv = parse_f64_required(&row[wc], line, wname).map_err(|e| e.to_string())?;
                weight_data.push(wv);
            }

            ids.push(id);
            assets.push(ai);
            liabs.push(li);
            equity.push(eq);
            ext_assets.push(ext);
            tot_assets.push(ta);
        }

        // Preserve exact marginals if already balanced within 1e-10; otherwise balance cleanly.
        let sum_a = neumaier_sum(&assets);
        let sum_l = neumaier_sum(&liabs);
        let z = 0.5 * (sum_a + sum_l);
        let marginals = if (sum_a - sum_l).abs() <= 1e-10 * z.max(1.0) {
            NetworkMarginals::new(assets, liabs, Some(ids.clone()), 1e-10)
                .map_err(|e| e.to_string())?
        } else {
            balance_marginals(assets, liabs, ids.clone())?
        };

        let portfolio = if !weight_cols.is_empty() {
            let k = weight_cols.len();
            let m = Matrix::from_vec(nrows, k, weight_data).map_err(|e| e.to_string())?;
            let sys_assets = neumaier_sum(&tot_assets).max(1.0);
            let base_l = 0.05 / sys_assets;
            let price_impact: Vec<f64> =
                (0..k).map(|j| base_l * (0.5 + 0.5 * (j as f64))).collect();
            let asset_names: Vec<String> = weight_cols.into_iter().map(|(_, n)| n).collect();
            // Ensure equity < total_assets strictly for BankPortfolio invariant
            let port_assets: Vec<f64> = (0..nrows)
                .map(|i| tot_assets[i].max(equity[i] * 1.01))
                .collect();
            let port_eq: Vec<f64> = equity.iter().map(|&e| e.max(1e-6)).collect();
            BankPortfolio::new(
                port_assets,
                port_eq,
                m,
                price_impact,
                Some(ids),
                Some(asset_names),
            )
            .map_err(|e| e.to_string())?
        } else {
            default_portfolio_from_balance_sheets(&ids, &tot_assets, &equity, &marginals.assets)?
        };
        let k = portfolio.num_assets();
        let initial_shock = if c_shock.is_some() && shocks.iter().any(|&v| v > 0.0) {
            Some(shocks)
        } else {
            None
        };
        return Ok(LoadedBankingDataset {
            source_format: "bank_marginals_csv".to_string(),
            marginals,
            equity,
            external_assets: ext_assets,
            total_assets: tot_assets,
            portfolio,
            initial_shock,
            firesale_shock: vec![-0.05; k],
            explicit_claims: None,
        });
    }

    // 5. Fallback: headerless dense bilateral claims matrix CSV
    let claims = read_matrix_csv(input_path).map_err(|e| {
        format!(
            "unrecognized CSV schema in `{input_path}` (headers={:?}) and failed matrix parse: {e}",
            table.headers
        )
    })?;
    let n = claims.nrows();
    if !claims.is_square() || n < 2 {
        return Err(format!(
            "matrix CSV must be square with N >= 2, got {} x {}",
            claims.nrows(),
            claims.ncols()
        ));
    }
    let a = claims.row_sums();
    let l = claims.col_sums();
    let ids: Vec<String> = (0..n).map(|i| format!("BANK_{i:04}")).collect();
    let marginals =
        NetworkMarginals::new(a.clone(), l, Some(ids.clone()), 1e-10).map_err(|e| e.to_string())?;
    let equity: Vec<f64> = a.iter().map(|&ai| (0.25 * ai).max(1.0)).collect();
    let ext_assets: Vec<f64> = a.iter().map(|&ai| 0.30 * ai).collect();
    let tot_assets: Vec<f64> = (0..n)
        .map(|i| (a[i] + ext_assets[i]).max(equity[i] * 1.1))
        .collect();
    let portfolio = default_portfolio_from_balance_sheets(&ids, &tot_assets, &equity, &a)?;
    let k = portfolio.num_assets();
    Ok(LoadedBankingDataset {
        source_format: "bilateral_claims_matrix_csv".to_string(),
        marginals,
        equity,
        external_assets: ext_assets,
        total_assets: tot_assets,
        portfolio,
        initial_shock: None,
        firesale_shock: vec![-0.05; k],
        explicit_claims: Some(claims),
    })
}

fn default_portfolio_from_balance_sheets(
    ids: &[String],
    total_assets: &[f64],
    equity: &[f64],
    ib_assets: &[f64],
) -> Result<BankPortfolio, String> {
    let n = ids.len();
    let k = 3usize;
    let mut port_assets = Vec::with_capacity(n);
    let mut port_eq = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n * k);

    for i in 0..n {
        let eq = equity[i].max(1e-6);
        let ta = total_assets[i].max(eq * 1.05);
        port_assets.push(ta);
        port_eq.push(eq);

        let ib_share = (ib_assets[i] / ta).clamp(0.05, 0.45);
        let rem = (0.95 - ib_share).max(0.0);
        let w_loans = 0.65 * rem;
        let w_sec = 0.35 * rem;
        weights.push(w_loans);
        weights.push(w_sec);
        weights.push(ib_share);
    }

    let m = Matrix::from_vec(n, k, weights).map_err(|e| e.to_string())?;
    let sys_assets = neumaier_sum(&port_assets).max(1.0);
    let base_l = 0.05 / sys_assets;
    BankPortfolio::new(
        port_assets,
        port_eq,
        m,
        vec![base_l, 2.0 * base_l, 3.0 * base_l],
        Some(ids.to_vec()),
        Some(vec![
            "net_loans".to_string(),
            "securities_other".to_string(),
            "interbank_claims".to_string(),
        ]),
    )
    .map_err(|e| e.to_string())
}

/// Deterministic core-periphery synthetic dataset for `demo` and smoke tests.
fn demo_dataset(n: usize, seed: u64) -> Result<LoadedBankingDataset, String> {
    let marginals = demo_marginals(n, seed)?;
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0xA5A5_5A5A);
    let mut equity = Vec::with_capacity(n);
    let mut ext_assets = Vec::with_capacity(n);
    let mut tot_assets = Vec::with_capacity(n);
    let k = 4usize;
    let mut weights = Vec::with_capacity(n * k);

    for i in 0..n {
        let ai = marginals.assets[i];
        let li = marginals.liabilities[i];
        let scale = ai.max(li).max(1.0);
        // Tight realistic leverage: equity ~ 22% of interbank volume, ext_assets ~ 35% of interbank volume
        let eq = (0.22 * scale * (0.85 + 0.30 * rng.next_f64())).max(1.0);
        let ea = 0.35 * scale * (0.75 + 0.50 * rng.next_f64());
        let ta = (ai + ea).max(eq * 4.0);
        equity.push(eq);
        ext_assets.push(ea);
        tot_assets.push(ta);

        let dir = rng
            .dirichlet(&[3.0, 2.0, 1.5, 1.0])
            .map_err(|e| e.to_string())?;
        for w in dir {
            weights.push(0.92 * w);
        }
    }
    let m = Matrix::from_vec(n, k, weights).map_err(|e| e.to_string())?;
    let sys_assets = neumaier_sum(&tot_assets).max(1.0);
    let base_l = 0.05 / sys_assets;
    let portfolio = BankPortfolio::new(
        tot_assets.clone(),
        equity.clone(),
        m,
        vec![0.5 * base_l, base_l, 1.5 * base_l, 2.5 * base_l],
        Some(marginals.bank_ids.clone()),
        Some(vec![
            "sovereign_bonds".to_string(),
            "corporate_loans".to_string(),
            "structured_credit".to_string(),
            "wholesale_claims".to_string(),
        ]),
    )
    .map_err(|e| e.to_string())?;

    Ok(LoadedBankingDataset {
        source_format: format!("synthetic_core_periphery (N={n}, seed={seed})"),
        marginals,
        equity,
        external_assets: ext_assets,
        total_assets: tot_assets,
        portfolio,
        initial_shock: None,
        firesale_shock: vec![-0.05; k],
        explicit_claims: None,
    })
}

/// Builds a deterministic core-periphery synthetic marginal vector of size `n`.
fn demo_marginals(n: usize, seed: u64) -> Result<NetworkMarginals, String> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut assets = Vec::with_capacity(n);
    let mut liabs = Vec::with_capacity(n);
    for i in 0..n {
        let tier_scale = if i < (n / 10).max(1) { 10.0 } else { 1.0 };
        assets.push(tier_scale * (10.0 + 90.0 * rng.next_f64()));
        liabs.push(tier_scale * (10.0 + 90.0 * rng.next_f64()));
    }
    let ids: Vec<String> = (0..n).map(|i| format!("BANK_{i:04}")).collect();
    balance_marginals(assets, liabs, ids)
}

fn demo_network(n: usize, seed: u64) -> Result<InterbankNetwork, String> {
    let marg = demo_marginals(n, seed)?;
    let ras =
        reconstruct_max_entropy_ras(&marg, &RasConfig::default()).map_err(|e| e.to_string())?;
    let a = ras.matrix.row_sums();
    let equity: Vec<f64> = a.iter().map(|&ai| (0.25 * ai).max(1.0)).collect();
    let ext_assets: Vec<f64> = a.iter().map(|&ai| 0.30 * ai).collect();
    InterbankNetwork::new(ras.matrix, equity, ext_assets, None, Some(marg.bank_ids))
        .map_err(|e| e.to_string())
}

fn demo_portfolio(n: usize, seed: u64) -> Result<BankPortfolio, String> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let k = 4usize;
    let mut total_assets = Vec::with_capacity(n);
    let mut equity = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n * k);
    for i in 0..n {
        let tier = if i < (n / 10).max(1) { 8.0 } else { 1.0 };
        let a = tier * (100.0 + 400.0 * rng.next_f64());
        let eq = a * (0.07 + 0.05 * rng.next_f64());
        total_assets.push(a);
        equity.push(eq);
        let dir = rng
            .dirichlet(&[3.0, 2.0, 1.5, 1.0])
            .map_err(|e| e.to_string())?;
        for w in dir {
            weights.push(0.90 * w);
        }
    }
    let m = Matrix::from_vec(n, k, weights).map_err(|e| e.to_string())?;
    let total_sys_assets = neumaier_sum(&total_assets);
    let base_l = 0.05 / total_sys_assets;
    let price_impact = vec![0.5 * base_l, base_l, 1.5 * base_l, 2.5 * base_l];
    BankPortfolio::new(total_assets, equity, m, price_impact, None, None).map_err(|e| e.to_string())
}

fn build_shock_covariance(k: usize) -> Result<Matrix, String> {
    let mut cov = Matrix::zeros(k, k);
    for i in 0..k {
        for j in 0..k {
            let v = if i == j { 0.0009 } else { 0.0003 };
            cov.set(i, j, v).map_err(|e| e.to_string())?;
        }
    }
    Ok(cov)
}

/// Parameters controlling a full 4-pillar pipeline execution.
struct PipelineParams {
    threads: Option<usize>,
    scenarios: usize,
    bootstrap_resamples: usize,
    alpha: f64,
    beta: f64,
    shock_bank: usize,
    shock_size: f64,
    seed: u64,
    compute_mindens_rho: bool,
}

struct StageTimings {
    ras_ms: f64,
    mindens_ms: f64,
    debtrank_ms: f64,
    clearing_ms: f64,
    firesale_glt_ms: f64,
    firesale_mc_ms: f64,
    total_ms: f64,
}

struct FullPipelineOutput {
    ras: banknet_core::RasResult,
    mindens: banknet_core::MinDensResult,
    debtrank_linear: banknet_core::DebtRankResult,
    debtrank_exp: banknet_core::DebtRankResult,
    debtrank_battiston: banknet_core::DebtRankResult,
    debtrank_mindens_linear: banknet_core::DebtRankResult,
    clearing_en: banknet_core::ClearingResult,
    clearing_rv_bounds: banknet_core::ClearingBoundsResult,
    glt: banknet_core::GltAnalyticalResult,
    firesale_single: banknet_core::FireSaleSingleResult,
    firesale_pecking: banknet_core::FireSaleSingleResult,
    firesale_mc: banknet_core::FireSaleBatchResult,
    timings: StageTimings,
}

fn run_full_pipeline(
    ds: &LoadedBankingDataset,
    params: &PipelineParams,
) -> Result<FullPipelineOutput, String> {
    let t_total = Instant::now();
    let n = ds.marginals.len();
    if params.shock_bank >= n {
        return Err(format!(
            "shock-bank {} out of range (num_banks={n})",
            params.shock_bank
        ));
    }

    // 1. Max-Entropy RAS reconstruction
    let t0 = Instant::now();
    let mut ras = reconstruct_max_entropy_ras(&ds.marginals, &RasConfig::default())
        .map_err(|e| e.to_string())?;
    let ras_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    // 2. Minimum-Density reconstruction (Anand, Craig & von Peter 2015)
    let t1 = Instant::now();
    let md_cfg = MinDensConfig {
        selection: MinDensSelectionMode::DeterministicGreedy,
        seed: params.seed,
        num_threads: params.threads,
        ..MinDensConfig::default()
    };
    let mut mindens = reconstruct_min_density(&ds.marginals, &md_cfg).map_err(|e| e.to_string())?;
    let mindens_ms = t1.elapsed().as_secs_f64() * 1_000.0;

    // Move reconstructed matrices into networks without 2 MB clones; restore them afterward.
    let ras_used_as_primary = ds.explicit_claims.is_none();
    let primary_claims = match &ds.explicit_claims {
        Some(m) => m.clone(),
        None => std::mem::replace(&mut ras.matrix, Matrix::zeros(0, 0)),
    };
    let net_primary = InterbankNetwork::new(
        primary_claims,
        ds.equity.clone(),
        ds.external_assets.clone(),
        Some(ds.total_assets.clone()),
        Some(ds.marginals.bank_ids.clone()),
    )
    .map_err(|e| e.to_string())?;
    let md_claims = std::mem::replace(&mut mindens.matrix, Matrix::zeros(0, 0));
    let net_mindens = InterbankNetwork::new(
        md_claims,
        ds.equity.clone(),
        ds.external_assets.clone(),
        Some(ds.total_assets.clone()),
        Some(ds.marginals.bank_ids.clone()),
    )
    .map_err(|e| e.to_string())?;

    let shock = match &ds.initial_shock {
        Some(s) => s.clone(),
        None => {
            let mut s = vec![0.0_f64; n];
            s[params.shock_bank] = params.shock_size;
            s
        }
    };

    // 3. DebtRank (Bardoscia 2015 Linear, Bardoscia 2016 Exp(alpha=1), Battiston 2012, MinDens Linear)
    // Run the 4 independent DebtRank variants concurrently when multiple threads are enabled.
    let t2 = Instant::now();
    let cfg_lin = DebtRankConfig {
        variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Linear),
        num_threads: params.threads,
        ..DebtRankConfig::default()
    };
    let cfg_exp = DebtRankConfig {
        variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Exponential { alpha: 1.0 }),
        compute_spectral_radius: false,
        num_threads: params.threads,
        ..DebtRankConfig::default()
    };
    let cfg_bat = DebtRankConfig {
        variant: DebtRankVariant::Battiston2012,
        compute_spectral_radius: false,
        num_threads: params.threads,
        ..DebtRankConfig::default()
    };
    let cfg_md_lin = DebtRankConfig {
        variant: DebtRankVariant::BardosciaCyclic(ValuationFunction::Linear),
        compute_spectral_radius: params.compute_mindens_rho,
        num_threads: params.threads,
        ..DebtRankConfig::default()
    };
    let (debtrank_linear, debtrank_exp, debtrank_battiston, debtrank_mindens_linear) =
        if resolve_threads(params.threads) > 1 && n >= 64 {
            let (r_lin, r_exp, r_bat, r_md) = thread::scope(|scope| {
                let h_lin = scope.spawn(|| compute_debtrank(&net_primary, &shock, &cfg_lin));
                let h_exp = scope.spawn(|| compute_debtrank(&net_primary, &shock, &cfg_exp));
                let h_bat = scope.spawn(|| compute_debtrank(&net_primary, &shock, &cfg_bat));
                let h_md = scope.spawn(|| compute_debtrank(&net_mindens, &shock, &cfg_md_lin));
                let join_err = || "worker thread panicked during DebtRank stage".to_string();
                (
                    h_lin.join().unwrap_or_else(|_| {
                        Err(banknet_core::BanknetError::InvalidNetwork { reason: join_err() })
                    }),
                    h_exp.join().unwrap_or_else(|_| {
                        Err(banknet_core::BanknetError::InvalidNetwork { reason: join_err() })
                    }),
                    h_bat.join().unwrap_or_else(|_| {
                        Err(banknet_core::BanknetError::InvalidNetwork { reason: join_err() })
                    }),
                    h_md.join().unwrap_or_else(|_| {
                        Err(banknet_core::BanknetError::InvalidNetwork { reason: join_err() })
                    }),
                )
            });
            (
                r_lin.map_err(|e| e.to_string())?,
                r_exp.map_err(|e| e.to_string())?,
                r_bat.map_err(|e| e.to_string())?,
                r_md.map_err(|e| e.to_string())?,
            )
        } else {
            (
                compute_debtrank(&net_primary, &shock, &cfg_lin).map_err(|e| e.to_string())?,
                compute_debtrank(&net_primary, &shock, &cfg_exp).map_err(|e| e.to_string())?,
                compute_debtrank(&net_primary, &shock, &cfg_bat).map_err(|e| e.to_string())?,
                compute_debtrank(&net_mindens, &shock, &cfg_md_lin).map_err(|e| e.to_string())?,
            )
        };
    let debtrank_ms = t2.elapsed().as_secs_f64() * 1_000.0;

    // 4. Clearing payments: Eisenberg-Noe (1,1) + Rogers-Veraart (alpha, beta) greatest/least bounds
    // Precompute Pi^T once via ClearingContext (exact parity with Python oracle).
    let t3 = Instant::now();
    let clr_ctx = ClearingContext::new(&net_primary).map_err(|e| e.to_string())?;
    let clearing_en = clr_ctx
        .solve(&net_primary, &ClearingConfig::eisenberg_noe())
        .map_err(|e| e.to_string())?;
    let clearing_rv_bounds = clr_ctx
        .solve_bounds(&net_primary, params.alpha, params.beta, 1e-12)
        .map_err(|e| e.to_string())?;
    let clearing_ms = t3.elapsed().as_secs_f64() * 1_000.0;

    // 5. Fire-sale cascades: GLT analytical + dynamic single + pecking order + multi-core MC
    let t4 = Instant::now();
    let glt =
        run_firesale_linear_glt(&ds.portfolio, &ds.firesale_shock).map_err(|e| e.to_string())?;
    let firesale_single = run_firesale_single(
        &ds.portfolio,
        &ds.firesale_shock,
        &FireSaleConfig::default(),
    )
    .map_err(|e| e.to_string())?;
    let firesale_pecking = run_firesale_single(
        &ds.portfolio,
        &ds.firesale_shock,
        &FireSaleConfig {
            liquidation_rule: LiquidationRule::LiquidityPeckingOrder,
            ..FireSaleConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let firesale_glt_ms = t4.elapsed().as_secs_f64() * 1_000.0;

    let t5 = Instant::now();
    let k = ds.portfolio.num_assets();
    let cov = build_shock_covariance(k)?;
    let spec = ScenarioShockSpec {
        num_scenarios: params.scenarios,
        distribution: ShockDistribution::MultivariateStudentT {
            mean: vec![-0.02; k],
            covariance: cov,
            df: 5.0,
        },
        master_seed: params.seed,
        num_threads: params.threads,
        bootstrap_resamples: params.bootstrap_resamples,
        min_return_floor: -0.95,
    };
    let firesale_mc = run_firesale_scenarios(&ds.portfolio, &FireSaleConfig::default(), &spec)
        .map_err(|e| e.to_string())?;
    let firesale_mc_ms = t5.elapsed().as_secs_f64() * 1_000.0;

    if ras_used_as_primary {
        ras.matrix = net_primary.claims;
    }
    mindens.matrix = net_mindens.claims;

    let total_ms = t_total.elapsed().as_secs_f64() * 1_000.0;
    Ok(FullPipelineOutput {
        ras,
        mindens,
        debtrank_linear,
        debtrank_exp,
        debtrank_battiston,
        debtrank_mindens_linear,
        clearing_en,
        clearing_rv_bounds,
        glt,
        firesale_single,
        firesale_pecking,
        firesale_mc,
        timings: StageTimings {
            ras_ms,
            mindens_ms,
            debtrank_ms,
            clearing_ms,
            firesale_glt_ms,
            firesale_mc_ms,
            total_ms,
        },
    })
}

fn emit_json_and_stdout(json: &str, out_path: Option<String>) -> Result<(), String> {
    if let Some(p) = out_path {
        if let Some(parent) = Path::new(&p).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("failed to create directory `{}`: {e}", parent.display())
                })?;
            }
        }
        fs::write(&p, json).map_err(|e| format!("failed to write `{p}`: {e}"))?;
    }
    println!("{json}");
    Ok(())
}

fn emit_output(json: &str, out_path: Option<String>) -> Result<(), String> {
    if let Some(p) = out_path {
        if let Some(parent) = Path::new(&p).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("failed to create directory `{}`: {e}", parent.display())
                })?;
            }
        }
        fs::write(&p, json).map_err(|e| format!("failed to write `{p}`: {e}"))?;
    } else {
        println!("{json}");
    }
    Ok(())
}

fn format_estimate_json(
    input_path: &str,
    ds: &LoadedBankingDataset,
    out: &FullPipelineOutput,
    elapsed_ms: f64,
    threads_used: usize,
) -> String {
    let n = ds.marginals.len();
    let max_edges = n.saturating_mul(n.saturating_sub(1));
    let ras_density = if max_edges > 0 {
        (out.ras.active_edges as f64) / (max_edges as f64)
    } else {
        0.0
    };
    let sys_sum_diff =
        (neumaier_sum(&out.glt.bank_systemicness) - out.glt.aggregate_vulnerability).abs();
    let av = &out.firesale_mc.aggregate_vulnerability;
    let boot_mean_se = av.bootstrap_mean.as_ref().map(|b| b.std_error);
    let boot_var95_se = av.bootstrap_var_95.as_ref().map(|b| b.std_error);
    let boot_es95_se = av.bootstrap_es_95.as_ref().map(|b| b.std_error);

    format!(
        "{{\n\
  \"command\": \"estimate\",\n\
  \"version\": {},\n\
  \"input\": {},\n\
  \"source_format\": {},\n\
  \"num_banks\": {n},\n\
  \"num_portfolio_banks\": {},\n\
  \"num_asset_classes\": {},\n\
  \"threads_used\": {threads_used},\n\
  \"elapsed_ms\": {},\n\
  \"stage_ms\": {{\n\
    \"ras\": {},\n\
    \"mindens\": {},\n\
    \"debtrank\": {},\n\
    \"clearing\": {},\n\
    \"firesale_glt\": {},\n\
    \"firesale_mc\": {}\n\
  }},\n\
  \"ras\": {{\n\
    \"iterations\": {},\n\
    \"active_edges\": {},\n\
    \"density\": {},\n\
    \"total_volume\": {},\n\
    \"frobenius_norm\": {},\n\
    \"max_row_residual\": {},\n\
    \"max_col_residual\": {},\n\
    \"kl_divergence\": {}\n\
  }},\n\
  \"mindens\": {{\n\
    \"active_edges\": {},\n\
    \"density\": {},\n\
    \"objective_value\": {},\n\
    \"max_row_residual\": {},\n\
    \"max_col_residual\": {},\n\
    \"rewirings_applied\": {}\n\
  }},\n\
  \"debtrank\": {{\n\
    \"linear_cyclic\": {},\n\
    \"linear_total_distress\": {},\n\
    \"linear_equity_loss\": {},\n\
    \"linear_num_defaults\": {},\n\
    \"linear_iterations\": {},\n\
    \"spectral_radius\": {},\n\
    \"exponential_alpha1\": {},\n\
    \"battiston_2012\": {},\n\
    \"mindens_linear_cyclic\": {},\n\
    \"mindens_spectral_radius\": {}\n\
  }},\n\
  \"clearing\": {{\n\
    \"eisenberg_noe_shortfall\": {},\n\
    \"eisenberg_noe_defaults\": {},\n\
    \"eisenberg_noe_residual\": {},\n\
    \"rv_greatest_shortfall\": {},\n\
    \"rv_greatest_defaults\": {},\n\
    \"rv_greatest_external_cost\": {},\n\
    \"rv_greatest_interbank_cost\": {},\n\
    \"rv_greatest_residual\": {},\n\
    \"rv_least_shortfall\": {},\n\
    \"rv_least_defaults\": {},\n\
    \"rv_least_residual\": {},\n\
    \"multiplicity_gap_l1\": {},\n\
    \"multiplicity_gap_linf\": {},\n\
    \"excess_defaults\": {}\n\
  }},\n\
  \"firesale\": {{\n\
    \"glt_aggregate_vulnerability\": {},\n\
    \"glt_amplification_spectral_radius\": {},\n\
    \"glt_systemicness_sum_error\": {},\n\
    \"dynamic_proportional_av\": {},\n\
    \"dynamic_proportional_amplification\": {},\n\
    \"dynamic_proportional_defaults\": {},\n\
    \"dynamic_pecking_order_av\": {},\n\
    \"mc_num_scenarios\": {},\n\
    \"mc_mean_av\": {},\n\
    \"mc_std_av\": {},\n\
    \"mc_median_av\": {},\n\
    \"mc_var95_av\": {},\n\
    \"mc_var99_av\": {},\n\
    \"mc_es95_av\": {},\n\
    \"mc_es99_av\": {},\n\
    \"mc_mean_defaults\": {},\n\
    \"mc_bootstrap_mean_se\": {},\n\
    \"mc_bootstrap_var95_se\": {},\n\
    \"mc_bootstrap_es95_se\": {}\n\
  }}\n\
}}",
        json_escape(VERSION),
        json_escape(input_path),
        json_escape(&ds.source_format),
        ds.portfolio.num_banks(),
        ds.portfolio.num_assets(),
        json_f64(elapsed_ms),
        json_f64(out.timings.ras_ms),
        json_f64(out.timings.mindens_ms),
        json_f64(out.timings.debtrank_ms),
        json_f64(out.timings.clearing_ms),
        json_f64(out.timings.firesale_glt_ms),
        json_f64(out.timings.firesale_mc_ms),
        out.ras.iterations,
        out.ras.active_edges,
        json_f64(ras_density),
        json_f64(ds.marginals.total_volume()),
        json_f64(out.ras.matrix.frobenius_norm()),
        json_f64(out.ras.max_row_residual),
        json_f64(out.ras.max_col_residual),
        json_f64(out.ras.kl_divergence),
        out.mindens.active_edges,
        json_f64(out.mindens.density),
        json_f64(out.mindens.objective_value),
        json_f64(out.mindens.max_row_residual),
        json_f64(out.mindens.max_col_residual),
        out.mindens.rewirings_applied,
        json_f64(out.debtrank_linear.debtrank),
        json_f64(out.debtrank_linear.total_distress),
        json_f64(out.debtrank_linear.total_equity_loss),
        out.debtrank_linear.num_defaults,
        out.debtrank_linear.iterations,
        json_opt_f64(out.debtrank_linear.spectral_radius),
        json_f64(out.debtrank_exp.debtrank),
        json_f64(out.debtrank_battiston.debtrank),
        json_f64(out.debtrank_mindens_linear.debtrank),
        json_opt_f64(out.debtrank_mindens_linear.spectral_radius),
        json_f64(out.clearing_en.total_shortfall),
        out.clearing_en.num_total_defaults,
        json_f64(out.clearing_en.fixed_point_residual),
        json_f64(out.clearing_rv_bounds.greatest.total_shortfall),
        out.clearing_rv_bounds.greatest.num_total_defaults,
        json_f64(out.clearing_rv_bounds.greatest.external_default_cost),
        json_f64(out.clearing_rv_bounds.greatest.interbank_default_cost),
        json_f64(out.clearing_rv_bounds.greatest.fixed_point_residual),
        json_f64(out.clearing_rv_bounds.least.total_shortfall),
        out.clearing_rv_bounds.least.num_total_defaults,
        json_f64(out.clearing_rv_bounds.least.fixed_point_residual),
        json_f64(out.clearing_rv_bounds.multiplicity_gap_l1),
        json_f64(out.clearing_rv_bounds.multiplicity_gap_linf),
        out.clearing_rv_bounds.excess_defaults,
        json_f64(out.glt.aggregate_vulnerability),
        json_f64(out.glt.amplification_spectral_radius),
        json_f64(sys_sum_diff),
        json_f64(out.firesale_single.aggregate_vulnerability),
        json_f64(out.firesale_single.amplification_ratio),
        out.firesale_single.num_defaults,
        json_f64(out.firesale_pecking.aggregate_vulnerability),
        out.firesale_mc.num_scenarios,
        json_f64(av.mean),
        json_opt_f64(av.sample_std),
        json_f64(av.median),
        json_f64(av.var_95),
        json_f64(av.var_99),
        json_f64(av.es_95),
        json_f64(av.es_99),
        json_f64(out.firesale_mc.default_counts.mean),
        json_opt_f64(boot_mean_se),
        json_opt_f64(boot_var95_se),
        json_opt_f64(boot_es95_se),
    )
}

fn run_estimate(args: &[String]) -> Result<(), String> {
    let input_path = find_flag(args, "--input")
        .ok_or_else(|| "estimate requires `--input <csv>`".to_string())?;
    let out_path = find_flag(args, "--output");
    let threads = parse_opt_usize_flag(args, "--threads")?;
    let max_banks = parse_usize_flag(args, "--max-banks", 500)?;
    let scenarios = parse_usize_flag(args, "--scenarios", 1_000)?;
    let bootstrap = parse_usize_flag(args, "--bootstrap", 200)?;
    let alpha = parse_f64_flag(args, "--alpha", 0.85)?;
    let beta = parse_f64_flag(args, "--beta", 0.85)?;
    let shock_bank = parse_usize_flag(args, "--shock-bank", 0)?;
    let shock_size = parse_f64_flag(args, "--shock-size", 0.50)?;
    let seed = parse_u64_flag(args, "--seed", 42)?;
    let date_flag = find_flag(args, "--date");
    let cr_flag = find_flag(args, "--call-reports");

    let t0 = Instant::now();
    let ds = load_banking_dataset(
        &input_path,
        max_banks,
        date_flag.as_deref(),
        cr_flag.as_deref(),
    )?;
    let params = PipelineParams {
        threads,
        scenarios,
        bootstrap_resamples: bootstrap,
        alpha,
        beta,
        shock_bank,
        shock_size,
        seed,
        compute_mindens_rho: true,
    };
    let out = run_full_pipeline(&ds, &params)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let json = format_estimate_json(&input_path, &ds, &out, elapsed_ms, resolve_threads(threads));
    emit_json_and_stdout(&json, out_path)
}

fn run_parity(args: &[String]) -> Result<(), String> {
    let input_path =
        find_flag(args, "--input").ok_or_else(|| "parity requires `--input <csv>`".to_string())?;
    let out_path = find_flag(args, "--output");
    let threads = parse_opt_usize_flag(args, "--threads")?;
    let max_banks = parse_usize_flag(args, "--max-banks", 500)?;
    let scenarios = parse_usize_flag(args, "--scenarios", 1_000)?;
    let bootstrap = parse_usize_flag(args, "--bootstrap", 200)?;
    let alpha = parse_f64_flag(args, "--alpha", 0.85)?;
    let beta = parse_f64_flag(args, "--beta", 0.85)?;
    let shock_bank = parse_usize_flag(args, "--shock-bank", 0)?;
    let shock_size = parse_f64_flag(args, "--shock-size", 0.50)?;
    let seed = parse_u64_flag(args, "--seed", 42)?;
    let date_flag = find_flag(args, "--date");
    let cr_flag = find_flag(args, "--call-reports");

    let t0 = Instant::now();
    let ds = load_banking_dataset(
        &input_path,
        max_banks,
        date_flag.as_deref(),
        cr_flag.as_deref(),
    )?;
    let n = ds.marginals.len();
    let params = PipelineParams {
        threads,
        scenarios,
        bootstrap_resamples: bootstrap,
        alpha,
        beta,
        shock_bank,
        shock_size,
        seed,
        compute_mindens_rho: false,
    };
    let out = run_full_pipeline(&ds, &params)?;

    // Cross-check RAS LogDomain vs Multiplicative when N <= 200
    let ras_mul_max_diff = if n <= 200 {
        let mul = reconstruct_max_entropy_ras(
            &ds.marginals,
            &RasConfig {
                mode: RasMode::Multiplicative,
                ..RasConfig::default()
            },
        )
        .map_err(|e| e.to_string())?;
        let mut max_d = 0.0_f64;
        for (&a, &b) in out
            .ras
            .matrix
            .as_slice()
            .iter()
            .zip(mul.matrix.as_slice().iter())
        {
            let d = (a - b).abs();
            if d > max_d {
                max_d = d;
            }
        }
        Some(max_d)
    } else {
        None
    };

    // Partitioned Leontief analytical identity check on unsaturated banks U = {i: h_i^* < 1 - 1e-12}:
    // (I_|U| - Lambda_UU) h_U^* = h_U(0) + Lambda_UD * 1_|D|
    let primary_claims = ds
        .explicit_claims
        .clone()
        .unwrap_or_else(|| out.ras.matrix.clone());
    let net_primary = InterbankNetwork::new(
        primary_claims,
        ds.equity.clone(),
        ds.external_assets.clone(),
        Some(ds.total_assets.clone()),
        Some(ds.marginals.bank_ids.clone()),
    )
    .map_err(|e| e.to_string())?;
    let unsat: Vec<usize> = (0..n)
        .filter(|&i| out.debtrank_linear.final_distress[i] < 1.0 - 1e-12)
        .collect();
    let sat: Vec<usize> = (0..n)
        .filter(|&i| out.debtrank_linear.final_distress[i] >= 1.0 - 1e-12)
        .collect();
    let leontief_max_diff = if !unsat.is_empty() && n <= 200 {
        let lam = leverage_matrix(&net_primary, false).map_err(|e| e.to_string())?;
        let m = unsat.len();
        let mut i_minus_lam = Matrix::identity(m);
        let mut rhs = vec![0.0_f64; m];
        for (r, &ui) in unsat.iter().enumerate() {
            let mut sat_sum = 0.0_f64;
            for &dj in &sat {
                sat_sum += lam.get(ui, dj).map_err(|e| e.to_string())?;
            }
            rhs[r] = out.debtrank_linear.initial_distress[ui] + sat_sum;
            for (c, &uj) in unsat.iter().enumerate() {
                let l_val = lam.get(ui, uj).map_err(|e| e.to_string())?;
                if l_val != 0.0 {
                    let cur = i_minus_lam.get(r, c).map_err(|e| e.to_string())?;
                    i_minus_lam
                        .set(r, c, cur - l_val)
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        match lu_solve(&i_minus_lam, &rhs) {
            Ok(h_leo) => {
                let mut md = 0.0_f64;
                for (r, &ui) in unsat.iter().enumerate() {
                    let d = (out.debtrank_linear.final_distress[ui] - h_leo[r]).abs();
                    if d > md {
                        md = d;
                    }
                }
                Some(md)
            }
            Err(_) => None,
        }
    } else {
        None
    };

    // Include full reconstructed matrices for parity-size networks (N <= 100)
    let ras_flat_json = if n <= 100 {
        json_f64_array(out.ras.matrix.as_slice())
    } else {
        "null".to_string()
    };
    let mindens_flat_json = if n <= 100 {
        json_f64_array(out.mindens.matrix.as_slice())
    } else {
        "null".to_string()
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let av = &out.firesale_mc.aggregate_vulnerability;
    let sys_sum_diff =
        (neumaier_sum(&out.glt.bank_systemicness) - out.glt.aggregate_vulnerability).abs();

    let json = format!(
        "{{\n\
  \"command\": \"parity\",\n\
  \"version\": {},\n\
  \"input\": {},\n\
  \"source_format\": {},\n\
  \"num_banks\": {n},\n\
  \"num_asset_classes\": {},\n\
  \"elapsed_ms\": {},\n\
  \"ras\": {{\n\
    \"iterations\": {},\n\
    \"active_edges\": {},\n\
    \"max_row_residual\": {},\n\
    \"max_col_residual\": {},\n\
    \"kl_divergence\": {},\n\
    \"frobenius_norm\": {},\n\
    \"log_vs_mul_max_diff\": {},\n\
    \"row_sums\": {},\n\
    \"col_sums\": {},\n\
    \"matrix_flat\": {}\n\
  }},\n\
  \"mindens\": {{\n\
    \"active_edges\": {},\n\
    \"density\": {},\n\
    \"objective_value\": {},\n\
    \"max_row_residual\": {},\n\
    \"max_col_residual\": {},\n\
    \"rewirings_applied\": {},\n\
    \"matrix_flat\": {}\n\
  }},\n\
  \"debtrank\": {{\n\
    \"linear_debtrank\": {},\n\
    \"linear_total_distress\": {},\n\
    \"linear_equity_loss\": {},\n\
    \"linear_num_defaults\": {},\n\
    \"linear_iterations\": {},\n\
    \"linear_residual\": {},\n\
    \"spectral_radius\": {},\n\
    \"leontief_max_diff\": {},\n\
    \"linear_final_distress\": {},\n\
    \"exponential_alpha1_debtrank\": {},\n\
    \"exponential_alpha1_final_distress\": {},\n\
    \"battiston_2012_debtrank\": {},\n\
    \"battiston_2012_final_distress\": {},\n\
    \"mindens_linear_debtrank\": {}\n\
  }},\n\
  \"clearing\": {{\n\
    \"alpha\": {},\n\
    \"beta\": {},\n\
    \"eisenberg_noe_payments\": {},\n\
    \"eisenberg_noe_total_shortfall\": {},\n\
    \"eisenberg_noe_defaults\": {},\n\
    \"eisenberg_noe_residual\": {},\n\
    \"rv_greatest_payments\": {},\n\
    \"rv_greatest_defaulted\": {},\n\
    \"rv_greatest_total_shortfall\": {},\n\
    \"rv_greatest_external_cost\": {},\n\
    \"rv_greatest_interbank_cost\": {},\n\
    \"rv_greatest_residual\": {},\n\
    \"rv_least_payments\": {},\n\
    \"rv_least_defaulted\": {},\n\
    \"rv_least_total_shortfall\": {},\n\
    \"rv_least_residual\": {},\n\
    \"multiplicity_gap_l1\": {},\n\
    \"multiplicity_gap_linf\": {},\n\
    \"excess_defaults\": {}\n\
  }},\n\
  \"firesale\": {{\n\
    \"glt_aggregate_vulnerability\": {},\n\
    \"glt_amplification_spectral_radius\": {},\n\
    \"glt_systemicness_sum_error\": {},\n\
    \"glt_fire_sale_returns\": {},\n\
    \"glt_av_gradient\": {},\n\
    \"glt_bank_systemicness\": {},\n\
    \"glt_indirect_vulnerability\": {},\n\
    \"dynamic_proportional_direct_loss\": {},\n\
    \"dynamic_proportional_spillover_loss\": {},\n\
    \"dynamic_proportional_total_loss\": {},\n\
    \"dynamic_proportional_av\": {},\n\
    \"dynamic_proportional_amplification\": {},\n\
    \"dynamic_proportional_defaults\": {},\n\
    \"dynamic_proportional_final_equity\": {},\n\
    \"dynamic_pecking_order_av\": {},\n\
    \"dynamic_pecking_order_spillover_loss\": {},\n\
    \"mc_num_scenarios\": {},\n\
    \"mc_mean_av\": {},\n\
    \"mc_std_av\": {},\n\
    \"mc_var95_av\": {},\n\
    \"mc_es95_av\": {},\n\
    \"mc_bootstrap_mean_se\": {},\n\
    \"mc_bootstrap_var95_se\": {},\n\
    \"mc_bootstrap_es95_se\": {}\n\
  }}\n\
}}",
        json_escape(VERSION),
        json_escape(&input_path),
        json_escape(&ds.source_format),
        ds.portfolio.num_assets(),
        json_f64(elapsed_ms),
        out.ras.iterations,
        out.ras.active_edges,
        json_f64(out.ras.max_row_residual),
        json_f64(out.ras.max_col_residual),
        json_f64(out.ras.kl_divergence),
        json_f64(out.ras.matrix.frobenius_norm()),
        json_opt_f64(ras_mul_max_diff),
        json_f64_array(&out.ras.matrix.row_sums()),
        json_f64_array(&out.ras.matrix.col_sums()),
        ras_flat_json,
        out.mindens.active_edges,
        json_f64(out.mindens.density),
        json_f64(out.mindens.objective_value),
        json_f64(out.mindens.max_row_residual),
        json_f64(out.mindens.max_col_residual),
        out.mindens.rewirings_applied,
        mindens_flat_json,
        json_f64(out.debtrank_linear.debtrank),
        json_f64(out.debtrank_linear.total_distress),
        json_f64(out.debtrank_linear.total_equity_loss),
        out.debtrank_linear.num_defaults,
        out.debtrank_linear.iterations,
        json_f64(out.debtrank_linear.residual),
        json_opt_f64(out.debtrank_linear.spectral_radius),
        json_opt_f64(leontief_max_diff),
        json_f64_array(&out.debtrank_linear.final_distress),
        json_f64(out.debtrank_exp.debtrank),
        json_f64_array(&out.debtrank_exp.final_distress),
        json_f64(out.debtrank_battiston.debtrank),
        json_f64_array(&out.debtrank_battiston.final_distress),
        json_f64(out.debtrank_mindens_linear.debtrank),
        json_f64(alpha),
        json_f64(beta),
        json_f64_array(&out.clearing_en.payments),
        json_f64(out.clearing_en.total_shortfall),
        out.clearing_en.num_total_defaults,
        json_f64(out.clearing_en.fixed_point_residual),
        json_f64_array(&out.clearing_rv_bounds.greatest.payments),
        json_bool_array(&out.clearing_rv_bounds.greatest.defaulted),
        json_f64(out.clearing_rv_bounds.greatest.total_shortfall),
        json_f64(out.clearing_rv_bounds.greatest.external_default_cost),
        json_f64(out.clearing_rv_bounds.greatest.interbank_default_cost),
        json_f64(out.clearing_rv_bounds.greatest.fixed_point_residual),
        json_f64_array(&out.clearing_rv_bounds.least.payments),
        json_bool_array(&out.clearing_rv_bounds.least.defaulted),
        json_f64(out.clearing_rv_bounds.least.total_shortfall),
        json_f64(out.clearing_rv_bounds.least.fixed_point_residual),
        json_f64(out.clearing_rv_bounds.multiplicity_gap_l1),
        json_f64(out.clearing_rv_bounds.multiplicity_gap_linf),
        out.clearing_rv_bounds.excess_defaults,
        json_f64(out.glt.aggregate_vulnerability),
        json_f64(out.glt.amplification_spectral_radius),
        json_f64(sys_sum_diff),
        json_f64_array(&out.glt.fire_sale_returns),
        json_f64_array(&out.glt.av_gradient),
        json_f64_array(&out.glt.bank_systemicness),
        json_f64_array(&out.glt.indirect_vulnerability),
        json_f64(out.firesale_single.direct_equity_loss),
        json_f64(out.firesale_single.spillover_equity_loss),
        json_f64(out.firesale_single.total_equity_loss),
        json_f64(out.firesale_single.aggregate_vulnerability),
        json_f64(out.firesale_single.amplification_ratio),
        out.firesale_single.num_defaults,
        json_f64_array(&out.firesale_single.final_equity),
        json_f64(out.firesale_pecking.aggregate_vulnerability),
        json_f64(out.firesale_pecking.spillover_equity_loss),
        out.firesale_mc.num_scenarios,
        json_f64(av.mean),
        json_opt_f64(av.sample_std),
        json_f64(av.var_95),
        json_f64(av.es_95),
        json_opt_f64(av.bootstrap_mean.as_ref().map(|b| b.std_error)),
        json_opt_f64(av.bootstrap_var_95.as_ref().map(|b| b.std_error)),
        json_opt_f64(av.bootstrap_es_95.as_ref().map(|b| b.std_error)),
    );
    emit_json_and_stdout(&json, out_path)
}

fn median_of(vals: &[f64]) -> Result<f64, String> {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    quantile_type7_sorted(&s, 0.5).map_err(|e| e.to_string())
}

fn run_bench(args: &[String]) -> Result<(), String> {
    let input_path =
        find_flag(args, "--input").ok_or_else(|| "bench requires `--input <csv>`".to_string())?;
    let out_path = find_flag(args, "--output");
    let runs = parse_usize_flag(args, "--runs", 3)?.max(1);
    let threads = parse_opt_usize_flag(args, "--threads")?;
    let max_banks = parse_usize_flag(args, "--max-banks", 500)?;
    let scenarios = parse_usize_flag(args, "--scenarios", 1_000)?;
    let bootstrap = parse_usize_flag(args, "--bootstrap", 200)?;
    let alpha = parse_f64_flag(args, "--alpha", 0.85)?;
    let beta = parse_f64_flag(args, "--beta", 0.85)?;
    let shock_bank = parse_usize_flag(args, "--shock-bank", 0)?;
    let shock_size = parse_f64_flag(args, "--shock-size", 0.50)?;
    let seed = parse_u64_flag(args, "--seed", 42)?;
    let date_flag = find_flag(args, "--date");
    let cr_flag = find_flag(args, "--call-reports");

    let params = PipelineParams {
        threads,
        scenarios,
        bootstrap_resamples: bootstrap,
        alpha,
        beta,
        shock_bank,
        shock_size,
        seed,
        compute_mindens_rho: false,
    };

    // Cold end-to-end run (includes CSV load + full pipeline)
    let t_cold = Instant::now();
    let t_load = Instant::now();
    let ds = load_banking_dataset(
        &input_path,
        max_banks,
        date_flag.as_deref(),
        cr_flag.as_deref(),
    )?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;
    let cold_out = run_full_pipeline(&ds, &params)?;
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1_000.0;

    // Warm timed runs
    let mut warm_totals = Vec::with_capacity(runs);
    let mut ras_times = Vec::with_capacity(runs);
    let mut md_times = Vec::with_capacity(runs);
    let mut dr_times = Vec::with_capacity(runs);
    let mut clr_times = Vec::with_capacity(runs);
    let mut glt_times = Vec::with_capacity(runs);
    let mut mc_times = Vec::with_capacity(runs);
    let mut last_out = cold_out;

    for _ in 0..runs {
        let out = run_full_pipeline(&ds, &params)?;
        warm_totals.push(out.timings.total_ms);
        ras_times.push(out.timings.ras_ms);
        md_times.push(out.timings.mindens_ms);
        dr_times.push(out.timings.debtrank_ms);
        clr_times.push(out.timings.clearing_ms);
        glt_times.push(out.timings.firesale_glt_ms);
        mc_times.push(out.timings.firesale_mc_ms);
        last_out = out;
    }

    let median_ms = median_of(&warm_totals)?;
    let min_ms = warm_totals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = warm_totals
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mean_ms = neumaier_sum(&warm_totals) / (warm_totals.len() as f64);

    // Measure explicit 1-vs-N thread scaling on the exact same loaded dataset.
    let active_threads = resolve_threads(threads);
    let (threads_1_ms, threads_n, threads_n_ms) = if active_threads == 1 {
        let auto_threads = resolve_threads(None);
        if auto_threads > 1 {
            let n_params = PipelineParams {
                threads: Some(auto_threads),
                ..params
            };
            let mut n_totals = Vec::with_capacity(runs);
            for _ in 0..runs {
                let out = run_full_pipeline(&ds, &n_params)?;
                n_totals.push(out.timings.total_ms);
            }
            (median_ms, auto_threads, median_of(&n_totals)?)
        } else {
            (median_ms, 1, median_ms)
        }
    } else {
        let one_params = PipelineParams {
            threads: Some(1),
            ..params
        };
        let mut one_totals = Vec::with_capacity(runs);
        for _ in 0..runs {
            let out = run_full_pipeline(&ds, &one_params)?;
            one_totals.push(out.timings.total_ms);
        }
        (median_of(&one_totals)?, active_threads, median_ms)
    };
    let thread_speedup_x = if threads_n_ms > 0.0 {
        threads_1_ms / threads_n_ms
    } else {
        1.0
    };

    let av = &last_out.firesale_mc.aggregate_vulnerability;
    let json = format!(
        "{{\n\
  \"command\": \"bench\",\n\
  \"version\": {},\n\
  \"input\": {},\n\
  \"source_format\": {},\n\
  \"num_banks\": {},\n\
  \"num_portfolio_banks\": {},\n\
  \"num_scenarios\": {},\n\
  \"runs\": {runs},\n\
  \"threads_used\": {},\n\
  \"load_ms\": {},\n\
  \"cold_ms\": {},\n\
  \"median_ms\": {},\n\
  \"scale_ms_median\": {},\n\
  \"threads_scaling\": {{\n\
    \"threads_1_ms\": {},\n\
    \"threads_n\": {threads_n},\n\
    \"threads_n_ms\": {},\n\
    \"speedup_x\": {}\n\
  }},\n\
  \"mean_ms\": {},\n\
  \"min_ms\": {},\n\
  \"max_ms\": {},\n\
  \"warm_runs_ms\": {},\n\
  \"stage_median_ms\": {{\n\
    \"ras\": {},\n\
    \"mindens\": {},\n\
    \"debtrank\": {},\n\
    \"clearing\": {},\n\
    \"firesale_glt\": {},\n\
    \"firesale_mc\": {}\n\
  }},\n\
  \"key_estimates\": {{\n\
    \"ras_iterations\": {},\n\
    \"ras_max_residual\": {},\n\
    \"mindens_active_edges\": {},\n\
    \"debtrank_linear\": {},\n\
    \"debtrank_spectral_radius\": {},\n\
    \"clearing_rv_greatest_shortfall\": {},\n\
    \"clearing_multiplicity_l1\": {},\n\
    \"glt_av\": {},\n\
    \"dynamic_proportional_av\": {},\n\
    \"mc_mean_av\": {},\n\
    \"mc_var95_av\": {},\n\
    \"mc_es95_av\": {}\n\
  }}\n\
}}",
        json_escape(VERSION),
        json_escape(&input_path),
        json_escape(&ds.source_format),
        ds.marginals.len(),
        ds.portfolio.num_banks(),
        last_out.firesale_mc.num_scenarios,
        active_threads,
        json_f64(load_ms),
        json_f64(cold_ms),
        json_f64(median_ms),
        json_f64(median_ms),
        json_f64(threads_1_ms),
        json_f64(threads_n_ms),
        json_f64(thread_speedup_x),
        json_f64(mean_ms),
        json_f64(min_ms),
        json_f64(max_ms),
        json_f64_array(&warm_totals),
        json_f64(median_of(&ras_times)?),
        json_f64(median_of(&md_times)?),
        json_f64(median_of(&dr_times)?),
        json_f64(median_of(&clr_times)?),
        json_f64(median_of(&glt_times)?),
        json_f64(median_of(&mc_times)?),
        last_out.ras.iterations,
        json_f64(
            last_out
                .ras
                .max_row_residual
                .max(last_out.ras.max_col_residual)
        ),
        last_out.mindens.active_edges,
        json_f64(last_out.debtrank_linear.debtrank),
        json_opt_f64(last_out.debtrank_linear.spectral_radius),
        json_f64(last_out.clearing_rv_bounds.greatest.total_shortfall),
        json_f64(last_out.clearing_rv_bounds.multiplicity_gap_l1),
        json_f64(last_out.glt.aggregate_vulnerability),
        json_f64(last_out.firesale_single.aggregate_vulnerability),
        json_f64(av.mean),
        json_f64(av.var_95),
        json_f64(av.es_95),
    );
    emit_json_and_stdout(&json, out_path)
}

fn run_demo(args: &[String]) -> Result<(), String> {
    let n = parse_usize_flag(args, "--banks", 50)?;
    let scenarios = parse_usize_flag(args, "--scenarios", 1_000)?;
    let threads = parse_opt_usize_flag(args, "--threads")?;
    let seed = parse_u64_flag(args, "--seed", 42)?;

    let ds = demo_dataset(n, seed)?;
    let params = PipelineParams {
        threads,
        scenarios,
        bootstrap_resamples: 200,
        alpha: 0.85,
        beta: 0.85,
        shock_bank: 0,
        shock_size: 0.50,
        seed,
        compute_mindens_rho: true,
    };
    let out = run_full_pipeline(&ds, &params)?;
    let av = &out.firesale_mc.aggregate_vulnerability;
    let sys_err =
        (neumaier_sum(&out.glt.bank_systemicness) - out.glt.aggregate_vulnerability).abs();

    println!("========================================================================");
    println!("banknet-rs v{VERSION} — Interbank Systemic Contagion Demo (Pure Base Rust)");
    println!("========================================================================");
    println!(
        "Network: {} banks | Asset classes: {} | MC scenarios: {} | Threads: {}",
        ds.marginals.len(),
        ds.portfolio.num_assets(),
        out.firesale_mc.num_scenarios,
        out.firesale_mc.threads_used
    );
    println!();
    println!("1. Bilateral Matrix Reconstruction");
    println!(
        "   Max-Entropy RAS (LogDomain) : {:>6} edges | iter={:<4} | max_res={:.3e} | {:.2} ms",
        out.ras.active_edges,
        out.ras.iterations,
        out.ras.max_row_residual.max(out.ras.max_col_residual),
        out.timings.ras_ms
    );
    println!(
        "   Minimum-Density (Anand 2015): {:>6} edges | density={:.4} | max_res={:.3e} | {:.2} ms",
        out.mindens.active_edges,
        out.mindens.density,
        out.mindens
            .max_row_residual
            .max(out.mindens.max_col_residual),
        out.timings.mindens_ms
    );
    println!();
    println!("2. Systemic Contagion — DebtRank (50% equity shock to core bank 0)");
    println!(
        "   Bardoscia Linear Cyclic (RAS)     : DR={:.6} | rho(Lambda)={:.6} | defaults={}",
        out.debtrank_linear.debtrank,
        out.debtrank_linear.spectral_radius.unwrap_or(0.0),
        out.debtrank_linear.num_defaults
    );
    println!(
        "   Bardoscia Exponential (alpha=1.0) : DR={:.6} | Battiston (2012) DR={:.6}",
        out.debtrank_exp.debtrank, out.debtrank_battiston.debtrank
    );
    println!(
        "   Bardoscia Linear Cyclic (MinDens) : DR={:.6} | rho(Lambda)={:.6} | {:.2} ms",
        out.debtrank_mindens_linear.debtrank,
        out.debtrank_mindens_linear.spectral_radius.unwrap_or(0.0),
        out.timings.debtrank_ms
    );
    println!();
    println!("3. Clearing Payment Vectors (Eisenberg-Noe & Rogers-Veraart alpha=0.85, beta=0.85)");
    println!(
        "   Eisenberg-Noe (1.0, 1.0)  : shortfall={:.4} | defaults={} | fp_res={:.3e}",
        out.clearing_en.total_shortfall,
        out.clearing_en.num_total_defaults,
        out.clearing_en.fixed_point_residual
    );
    println!(
        "   Rogers-Veraart Greatest p+: shortfall={:.4} | defaults={} | fp_res={:.3e}",
        out.clearing_rv_bounds.greatest.total_shortfall,
        out.clearing_rv_bounds.greatest.num_total_defaults,
        out.clearing_rv_bounds.greatest.fixed_point_residual
    );
    println!(
        "   Rogers-Veraart Least    p-: shortfall={:.4} | defaults={} | L1 gap={:.4} | {:.2} ms",
        out.clearing_rv_bounds.least.total_shortfall,
        out.clearing_rv_bounds.least.num_total_defaults,
        out.clearing_rv_bounds.multiplicity_gap_l1,
        out.timings.clearing_ms
    );
    println!();
    println!("4. Fire-Sale Deleveraging Cascades (Greenwood-Landier-Thesmar 2015)");
    println!(
        "   Analytical GLT (-5% shock)  : AV={:.6} | rho(G)={:.6} | |sum(S_i)-AV|={:.2e}",
        out.glt.aggregate_vulnerability, out.glt.amplification_spectral_radius, sys_err
    );
    println!(
        "   Dynamic Proportional vs Peck: AV={:.6} vs {:.6} | amp={:.4}x | {:.2} ms",
        out.firesale_single.aggregate_vulnerability,
        out.firesale_pecking.aggregate_vulnerability,
        out.firesale_single.amplification_ratio,
        out.timings.firesale_glt_ms
    );
    println!(
        "   Monte Carlo ({:>4} Student-t): mean_AV={:.6} | VaR95={:.6} | ES95={:.6} | {:.2} ms",
        out.firesale_mc.num_scenarios, av.mean, av.var_95, av.es_95, out.timings.firesale_mc_ms
    );
    println!("------------------------------------------------------------------------");
    println!("Total end-to-end elapsed: {:.2} ms", out.timings.total_ms);
    println!("========================================================================");
    Ok(())
}

fn load_marginals_csv(path: &str) -> Result<NetworkMarginals, String> {
    let table = CsvTable::from_path(path).map_err(|e| e.to_string())?;
    let c_a = table.col_index("assets").map_err(|e| e.to_string())?;
    let c_l = table.col_index("liabilities").map_err(|e| e.to_string())?;
    let c_id = table.col_index("bank_id").ok();

    let mut assets = Vec::with_capacity(table.rows.len());
    let mut liabs = Vec::with_capacity(table.rows.len());
    let mut ids = Vec::with_capacity(table.rows.len());

    for (idx, row) in table.rows.iter().enumerate() {
        let line = idx + 2;
        assets.push(parse_f64_required(&row[c_a], line, "assets").map_err(|e| e.to_string())?);
        liabs.push(parse_f64_required(&row[c_l], line, "liabilities").map_err(|e| e.to_string())?);
        if let Some(ci) = c_id {
            ids.push(row[ci].clone());
        } else {
            ids.push(format!("BANK_{idx:04}"));
        }
    }
    NetworkMarginals::new(assets, liabs, Some(ids), 1e-8).map_err(|e| e.to_string())
}

fn run_reconstruct(args: &[String]) -> Result<(), String> {
    let method = find_flag(args, "--method").unwrap_or_else(|| "ras".to_string());
    let seed = parse_u64_flag(args, "--seed", 42)?;
    let n = parse_usize_flag(args, "--demo", 20)?;
    let threads = parse_opt_usize_flag(args, "--threads")?;
    let marginals = match find_flag(args, "--marginals") {
        Some(path) => load_marginals_csv(&path)?,
        None => demo_marginals(n, seed)?,
    };
    let out_matrix = find_flag(args, "--out-matrix");
    let out_json = find_flag(args, "--output");

    match method.as_str() {
        "ras" => {
            let res = reconstruct_max_entropy_ras(&marginals, &RasConfig::default())
                .map_err(|e| e.to_string())?;
            if let Some(mp) = out_matrix {
                write_matrix_csv(&mp, &res.matrix).map_err(|e| e.to_string())?;
            }
            emit_output(&ras_result_to_json(&res), out_json)
        }
        "mindens" => {
            let ref_steps = parse_usize_flag(args, "--refinement-steps", 0)?;
            let cfg = MinDensConfig {
                selection: MinDensSelectionMode::DeterministicGreedy,
                refinement_steps: ref_steps,
                seed,
                num_threads: threads,
                ..MinDensConfig::default()
            };
            let res = reconstruct_min_density(&marginals, &cfg).map_err(|e| e.to_string())?;
            if let Some(mp) = out_matrix {
                write_matrix_csv(&mp, &res.matrix).map_err(|e| e.to_string())?;
            }
            emit_output(&mindens_result_to_json(&res), out_json)
        }
        other => Err(format!(
            "unknown reconstruction method `{other}` (expected `ras` or `mindens`)"
        )),
    }
}

fn run_debtrank(args: &[String]) -> Result<(), String> {
    let seed = parse_u64_flag(args, "--seed", 42)?;
    let n = parse_usize_flag(args, "--demo", 20)?;
    let threads = parse_opt_usize_flag(args, "--threads")?;
    let network = match find_flag(args, "--claims") {
        Some(path) => {
            let claims = read_matrix_csv(&path).map_err(|e| e.to_string())?;
            let a = claims.row_sums();
            let equity: Vec<f64> = a.iter().map(|&ai| (0.25 * ai).max(1.0)).collect();
            let ext: Vec<f64> = a.iter().map(|&ai| 0.30 * ai).collect();
            InterbankNetwork::new(claims, equity, ext, None, None).map_err(|e| e.to_string())?
        }
        None => demo_network(n, seed)?,
    };

    let variant_str = find_flag(args, "--variant").unwrap_or_else(|| "linear".to_string());
    let alpha = parse_f64_flag(args, "--alpha", 1.0)?;
    let variant = match variant_str.as_str() {
        "linear" => DebtRankVariant::BardosciaCyclic(ValuationFunction::Linear),
        "battiston" => DebtRankVariant::Battiston2012,
        "exp" => DebtRankVariant::BardosciaCyclic(ValuationFunction::Exponential { alpha }),
        "power" => DebtRankVariant::BardosciaCyclic(ValuationFunction::PowerLaw { gamma: alpha }),
        "threshold" => {
            DebtRankVariant::BardosciaCyclic(ValuationFunction::Threshold { threshold: alpha })
        }
        other => {
            return Err(format!(
                "unknown debtrank variant `{other}` (expected linear|battiston|exp|power|threshold)"
            ));
        }
    };

    let shock_bank = parse_usize_flag(args, "--shock-bank", 0)?;
    let shock_size = parse_f64_flag(args, "--shock-size", 0.5)?;
    let mut shock = vec![0.0_f64; network.num_banks()];
    if shock_bank >= shock.len() {
        return Err(format!(
            "shock-bank index {shock_bank} out of range (num_banks={})",
            shock.len()
        ));
    }
    shock[shock_bank] = shock_size;

    let cfg = DebtRankConfig {
        variant,
        num_threads: threads,
        ..DebtRankConfig::default()
    };
    let res = compute_debtrank(&network, &shock, &cfg).map_err(|e| e.to_string())?;
    emit_output(&debtrank_result_to_json(&res), find_flag(args, "--output"))
}

fn run_clearing(args: &[String]) -> Result<(), String> {
    let seed = parse_u64_flag(args, "--seed", 42)?;
    let n = parse_usize_flag(args, "--demo", 20)?;
    let network = match find_flag(args, "--claims") {
        Some(path) => {
            let claims = read_matrix_csv(&path).map_err(|e| e.to_string())?;
            let a = claims.row_sums();
            let equity: Vec<f64> = a.iter().map(|&ai| (0.25 * ai).max(1.0)).collect();
            let ext: Vec<f64> = a.iter().map(|&ai| 0.30 * ai).collect();
            InterbankNetwork::new(claims, equity, ext, None, None).map_err(|e| e.to_string())?
        }
        None => demo_network(n, seed)?,
    };

    let alpha = parse_f64_flag(args, "--alpha", 0.85)?;
    let beta = parse_f64_flag(args, "--beta", 0.85)?;
    let out_json = find_flag(args, "--output");

    if has_flag(args, "--bounds") {
        let ctx = ClearingContext::new(&network).map_err(|e| e.to_string())?;
        let bounds = ctx
            .solve_bounds(&network, alpha, beta, 1e-12)
            .map_err(|e| e.to_string())?;
        emit_output(&clearing_bounds_to_json(&bounds), out_json)
    } else {
        let cfg = ClearingConfig {
            alpha,
            beta,
            equilibrium: ClearingEquilibrium::Greatest,
            ..ClearingConfig::default()
        };
        let ctx = ClearingContext::new(&network).map_err(|e| e.to_string())?;
        let res = ctx.solve(&network, &cfg).map_err(|e| e.to_string())?;
        emit_output(&clearing_result_to_json(&res), out_json)
    }
}

fn run_firesale(args: &[String]) -> Result<(), String> {
    let seed = parse_u64_flag(args, "--seed", 42)?;
    let n = parse_usize_flag(args, "--demo", 50)?;
    let mode = find_flag(args, "--mode").unwrap_or_else(|| "single".to_string());
    let shock_val = parse_f64_flag(args, "--shock", -0.05)?;
    let threads = parse_opt_usize_flag(args, "--threads")?;
    let out_json = find_flag(args, "--output");

    let portfolio = demo_portfolio(n, seed)?;
    let k = portfolio.num_assets();
    let shock = vec![shock_val; k];

    match mode.as_str() {
        "glt" => {
            let res = run_firesale_linear_glt(&portfolio, &shock).map_err(|e| e.to_string())?;
            emit_output(&glt_result_to_json(&res), out_json)
        }
        "single" => {
            let res = run_firesale_single(&portfolio, &shock, &FireSaleConfig::default())
                .map_err(|e| e.to_string())?;
            emit_output(&firesale_single_to_json(&res), out_json)
        }
        "mc" => {
            let num_scenarios = parse_usize_flag(args, "--scenarios", 1_000)?;
            let cov = build_shock_covariance(k)?;
            let spec = ScenarioShockSpec {
                num_scenarios,
                distribution: ShockDistribution::MultivariateStudentT {
                    mean: vec![-0.02; k],
                    covariance: cov,
                    df: 5.0,
                },
                master_seed: seed,
                num_threads: threads,
                bootstrap_resamples: 200,
                min_return_floor: -0.95,
            };
            let res = run_firesale_scenarios(&portfolio, &FireSaleConfig::default(), &spec)
                .map_err(|e| e.to_string())?;
            emit_output(&firesale_batch_to_json(&res), out_json)
        }
        other => Err(format!(
            "unknown firesale mode `{other}` (expected glt|single|mc)"
        )),
    }
}

fn run_cli() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");
    let sub_args = if args.len() > 2 { &args[2..] } else { &[] };

    match cmd {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("banknet {VERSION}");
            Ok(())
        }
        "estimate" => run_estimate(sub_args),
        "parity" => run_parity(sub_args),
        "bench" => run_bench(sub_args),
        "demo" => run_demo(sub_args),
        "reconstruct" => run_reconstruct(sub_args),
        "debtrank" => run_debtrank(sub_args),
        "clearing" => run_clearing(sub_args),
        "firesale" => run_firesale(sub_args),
        other => Err(format!(
            "unknown command `{other}` (run `banknet --help` for usage)"
        )),
    }
}

fn main() -> ExitCode {
    match run_cli() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
