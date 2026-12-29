//! Zero-dependency CLI integration tests for `banknet-cli` (`banknet` binary).

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_banknet")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "banknet_cli_test_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("failed to execute banknet binary")
}

fn extract_json_number<'a>(json: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\": ");
    let start = json
        .find(&needle)
        .unwrap_or_else(|| panic!("missing JSON key `{key}` in:\n{json}"))
        + needle.len();
    let rest = &json[start..];
    let end = rest.find([',', '\n', '}', ']']).unwrap_or(rest.len());
    rest[..end].trim()
}

#[test]
fn cli_help_and_version_succeed() {
    for flag in ["--help", "help"] {
        let out = run_cli(&[flag]);
        assert!(out.status.success(), "{flag} failed");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("USAGE:"));
        assert!(stdout.contains("estimate"));
        assert!(stdout.contains("parity"));
        assert!(stdout.contains("bench"));
        assert!(stdout.contains("demo"));
    }

    for flag in ["--version", "version"] {
        let out = run_cli(&[flag]);
        assert!(out.status.success(), "{flag} failed");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.trim().starts_with("banknet "));
    }
}

#[test]
fn cli_demo_runs_all_four_pillars() {
    let out = run_cli(&[
        "demo",
        "--banks",
        "15",
        "--scenarios",
        "60",
        "--threads",
        "2",
        "--seed",
        "123",
    ]);
    assert!(
        out.status.success(),
        "demo failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("1. Bilateral Matrix Reconstruction"));
    assert!(stdout.contains("Max-Entropy RAS"));
    assert!(stdout.contains("Minimum-Density"));
    assert!(stdout.contains("2. Systemic Contagion — DebtRank"));
    assert!(stdout.contains("3. Clearing Payment Vectors"));
    assert!(stdout.contains("4. Fire-Sale Deleveraging Cascades"));
    assert!(stdout.contains("Total end-to-end elapsed:"));
}

#[test]
fn cli_estimate_on_parity_csv_produces_accurate_json() {
    let tmp = unique_temp_dir("estimate");
    let out_json = tmp.join("estimate.json");
    let input = repo_root().join("benchmarks/data/parity.csv");
    assert!(input.exists(), "missing parity fixture {}", input.display());

    let out = run_cli(&[
        "estimate",
        "--input",
        input.to_str().unwrap(),
        "--scenarios",
        "80",
        "--bootstrap",
        "40",
        "--threads",
        "2",
        "--seed",
        "42",
        "--output",
        out_json.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "estimate failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let file_text = fs::read_to_string(&out_json).expect("read estimate.json");
    let stdout_text = String::from_utf8_lossy(&out.stdout);
    assert_eq!(file_text.trim(), stdout_text.trim());
    assert!(file_text.contains("\"command\": \"estimate\""));
    assert_eq!(extract_json_number(&file_text, "num_banks"), "50");
    assert_eq!(extract_json_number(&file_text, "mc_num_scenarios"), "80");

    let ras_row_res: f64 = extract_json_number(&file_text, "max_row_residual")
        .parse()
        .expect("parse max_row_residual");
    assert!(
        ras_row_res <= 1e-10,
        "RAS row residual {ras_row_res} > 1e-10"
    );

    let sys_err: f64 = extract_json_number(&file_text, "glt_systemicness_sum_error")
        .parse()
        .expect("parse glt_systemicness_sum_error");
    assert!(sys_err <= 1e-12, "GLT systemicness error {sys_err} > 1e-12");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_parity_on_parity_csv_writes_vectors_and_identities() {
    let tmp = unique_temp_dir("parity");
    let out_json = tmp.join("parity.json");
    let input = repo_root().join("benchmarks/data/parity.csv");

    let out = run_cli(&[
        "parity",
        "--input",
        input.to_str().unwrap(),
        "--scenarios",
        "80",
        "--bootstrap",
        "40",
        "--threads",
        "2",
        "--output",
        out_json.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "parity failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let json = fs::read_to_string(&out_json).expect("read parity.json");
    assert!(json.contains("\"command\": \"parity\""));
    assert!(json.contains("\"matrix_flat\": ["));
    assert!(json.contains("\"leontief_max_diff\":"));
    assert!(json.contains("\"log_vs_mul_max_diff\":"));
    assert!(json.contains("\"eisenberg_noe_payments\": ["));
    assert!(json.contains("\"rv_greatest_payments\": ["));
    assert!(json.contains("\"rv_least_payments\": ["));
    assert!(json.contains("\"glt_av_gradient\": ["));

    let log_mul_diff: f64 = extract_json_number(&json, "log_vs_mul_max_diff")
        .parse()
        .expect("parse log_vs_mul_max_diff");
    assert!(
        log_mul_diff <= 1e-10,
        "log vs mul diff {log_mul_diff} > 1e-10"
    );

    let leo_diff_str = extract_json_number(&json, "leontief_max_diff");
    if leo_diff_str != "null" {
        let leo_diff: f64 = leo_diff_str.parse().expect("parse leontief_max_diff");
        assert!(leo_diff <= 1e-10, "leontief diff {leo_diff} > 1e-10");
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_bench_on_parity_csv_reports_cold_and_warm_timings() {
    let tmp = unique_temp_dir("bench");
    let out_json = tmp.join("bench.json");
    let input = repo_root().join("benchmarks/data/parity.csv");

    let out = run_cli(&[
        "bench",
        "--input",
        input.to_str().unwrap(),
        "--runs",
        "2",
        "--scenarios",
        "40",
        "--bootstrap",
        "20",
        "--threads",
        "2",
        "--output",
        out_json.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "bench failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let json = fs::read_to_string(&out_json).expect("read bench.json");
    assert!(json.contains("\"command\": \"bench\""));
    assert_eq!(extract_json_number(&json, "runs"), "2");
    let cold_ms: f64 = extract_json_number(&json, "cold_ms")
        .parse()
        .expect("parse cold_ms");
    let median_ms: f64 = extract_json_number(&json, "median_ms")
        .parse()
        .expect("parse median_ms");
    let scale_ms_median: f64 = extract_json_number(&json, "scale_ms_median")
        .parse()
        .expect("parse scale_ms_median");
    let threads_1_ms: f64 = extract_json_number(&json, "threads_1_ms")
        .parse()
        .expect("parse threads_1_ms");
    let threads_n_ms: f64 = extract_json_number(&json, "threads_n_ms")
        .parse()
        .expect("parse threads_n_ms");
    assert!(cold_ms > 0.0 && cold_ms.is_finite());
    assert!(median_ms > 0.0 && median_ms.is_finite());
    assert!(scale_ms_median > 0.0 && scale_ms_median.is_finite());
    assert!(threads_1_ms > 0.0 && threads_1_ms.is_finite());
    assert!(threads_n_ms > 0.0 && threads_n_ms.is_finite());
    assert!(json.contains("\"threads_scaling\":"));
    assert!(json.contains("\"warm_runs_ms\": ["));
    assert!(json.contains("\"key_estimates\":"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_module_subcommands_succeed() {
    let tmp = unique_temp_dir("modules");
    let ras_mat = tmp.join("ras.csv");
    let ras_json = tmp.join("ras.json");
    let md_json = tmp.join("md.json");
    let dr_json = tmp.join("dr.json");
    let clr_json = tmp.join("clr.json");
    let fs_json = tmp.join("fs.json");

    let o1 = run_cli(&[
        "reconstruct",
        "--demo",
        "10",
        "--method",
        "ras",
        "--out-matrix",
        ras_mat.to_str().unwrap(),
        "--output",
        ras_json.to_str().unwrap(),
    ]);
    assert!(o1.status.success(), "reconstruct ras failed");
    assert!(ras_mat.exists());
    assert!(fs::read_to_string(&ras_json)
        .unwrap()
        .contains("active_edges"));

    let o2 = run_cli(&[
        "reconstruct",
        "--demo",
        "10",
        "--method",
        "mindens",
        "--refinement-steps",
        "20",
        "--output",
        md_json.to_str().unwrap(),
    ]);
    assert!(o2.status.success(), "reconstruct mindens failed");
    assert!(fs::read_to_string(&md_json)
        .unwrap()
        .contains("minimum_density"));

    let o3 = run_cli(&[
        "debtrank",
        "--claims",
        ras_mat.to_str().unwrap(),
        "--variant",
        "exp",
        "--alpha",
        "1.5",
        "--shock-bank",
        "0",
        "--shock-size",
        "0.4",
        "--output",
        dr_json.to_str().unwrap(),
    ]);
    assert!(o3.status.success(), "debtrank failed");
    assert!(fs::read_to_string(&dr_json).unwrap().contains("debtrank"));

    let o4 = run_cli(&[
        "clearing",
        "--claims",
        ras_mat.to_str().unwrap(),
        "--alpha",
        "0.8",
        "--beta",
        "0.8",
        "--bounds",
        "--output",
        clr_json.to_str().unwrap(),
    ]);
    assert!(o4.status.success(), "clearing failed");
    assert!(fs::read_to_string(&clr_json)
        .unwrap()
        .contains("multiplicity_gap_l1"));

    let o5 = run_cli(&[
        "firesale",
        "--demo",
        "15",
        "--mode",
        "mc",
        "--scenarios",
        "50",
        "--threads",
        "2",
        "--output",
        fs_json.to_str().unwrap(),
    ]);
    assert!(o5.status.success(), "firesale mc failed");
    assert!(fs::read_to_string(&fs_json)
        .unwrap()
        .contains("aggregate_vulnerability"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_code() {
    let parity_csv = repo_root().join("benchmarks/data/parity.csv");
    let parity_str = parity_csv.to_str().unwrap();

    let bad_invocations: Vec<Vec<&str>> = vec![
        vec!["unknown_cmd"],
        vec!["estimate"],
        vec!["parity"],
        vec!["bench"],
        vec!["estimate", "--input", "/nonexistent/does_not_exist.csv"],
        vec!["estimate", "--input", parity_str, "--threads", "0"],
        vec!["estimate", "--input", parity_str, "--shock-bank", "99999"],
        vec!["estimate", "--input", parity_str, "--alpha", "1.5"],
        vec!["estimate", "--input", parity_str, "--beta", "-0.1"],
        vec![
            "estimate",
            "--input",
            parity_str,
            "--scenarios",
            "not_a_number",
        ],
        vec!["reconstruct", "--demo", "10", "--method", "bogus"],
        vec!["debtrank", "--demo", "10", "--variant", "bogus"],
        vec!["debtrank", "--demo", "10", "--shock-bank", "50"],
        vec!["clearing", "--demo", "10", "--alpha", "2.0"],
        vec!["firesale", "--demo", "10", "--mode", "bogus"],
    ];

    for args in bad_invocations {
        let out = run_cli(&args);
        assert!(
            !out.status.success(),
            "expected non-zero exit code for args {args:?}, got success"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected `error:` on stderr for args {args:?}, got `{stderr}`"
        );
    }
}
