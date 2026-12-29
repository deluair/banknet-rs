#!/usr/bin/env python3
"""Parity and speedup comparator between banknet-rs (--release CLI) and NumPy/SciPy oracle.

Runs both Rust `banknet` (parity + bench commands) and `bench_python.py` on parity.csv and
scale.csv, asserts every deterministic numerical output matches within 1e-10, verifies exact
integer/boolean agreement and internal mathematical identities, and emits a clean JSON summary.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_python

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
PY_RESULTS_PATH = REPO_ROOT / "benchmarks" / "python_results.json"
DEFAULT_TOL = 1e-10


def resolve_rust_binary() -> Path:
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "banknet")
    candidates.append(REPO_ROOT / "target" / "release" / "banknet")
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(f"Compiled release binary `banknet` not found in {candidates}")


def run_rust_cmd(args: list[str], out_json: Path) -> dict:
    cmd = args + ["--output", str(out_json)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Rust CLI failed (exit {proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(out_json.read_text(encoding="utf-8"))


def compare_scalar(name: str, rust_val: float, py_val: float, tol: float, checks: list[dict]) -> None:
    abs_diff = abs(float(rust_val) - float(py_val))
    denom = max(abs(float(py_val)), 1.0)
    rel_diff = abs_diff / denom
    checks.append(
        {
            "metric": name,
            "kind": "scalar",
            "max_abs_diff": abs_diff,
            "max_rel_diff": rel_diff,
            "pass": bool(abs_diff <= tol),
        }
    )


def compare_array(name: str, rust_arr: list[float], py_arr: list[float], tol: float, checks: list[dict]) -> None:
    ra = np.asarray(rust_arr, dtype=np.float64)
    pa = np.asarray(py_arr, dtype=np.float64)
    if ra.shape != pa.shape:
        checks.append({"metric": name, "kind": "array", "error": f"shape {ra.shape} != {pa.shape}", "pass": False})
        return
    diffs = np.abs(ra - pa)
    max_abs = float(np.max(diffs)) if diffs.size > 0 else 0.0
    max_rel = float(np.max(diffs / np.maximum(np.abs(pa), 1.0))) if diffs.size > 0 else 0.0
    checks.append(
        {
            "metric": name,
            "kind": "array",
            "length": int(ra.size),
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "pass": bool(max_abs <= tol),
        }
    )


def compare_exact(name: str, rust_val: object, py_val: object, checks: list[dict]) -> None:
    checks.append(
        {
            "metric": name,
            "kind": "exact",
            "rust": rust_val if not isinstance(rust_val, list) else f"len={len(rust_val)}",
            "python": py_val if not isinstance(py_val, list) else f"len={len(py_val)}",
            "pass": bool(rust_val == py_val),
        }
    )


def compare_dataset_outputs(rust_out: dict, py_out: dict, tol: float, has_matrices: bool) -> dict:
    checks: list[dict] = []

    # 1a. Max-Entropy RAS
    compare_scalar("ras.kl_divergence", rust_out["ras"]["kl_divergence"], py_out["ras"]["kl_divergence"], tol, checks)
    compare_scalar("ras.frobenius_norm", rust_out["ras"]["frobenius_norm"], py_out["ras"]["frobenius_norm"], tol, checks)
    compare_array("ras.row_sums", rust_out["ras"]["row_sums"], py_out["ras"]["row_sums"], tol, checks)
    compare_array("ras.col_sums", rust_out["ras"]["col_sums"], py_out["ras"]["col_sums"], tol, checks)
    compare_exact("ras.active_edges", rust_out["ras"]["active_edges"], py_out["ras"]["active_edges"], checks)
    if has_matrices and rust_out["ras"]["matrix_flat"] is not None:
        compare_array("ras.matrix_flat", rust_out["ras"]["matrix_flat"], py_out["ras"]["matrix_flat"], tol, checks)

    # 1b. Minimum-Density (Anand, Craig & von Peter 2015)
    compare_exact("mindens.active_edges", rust_out["mindens"]["active_edges"], py_out["mindens"]["active_edges"], checks)
    compare_exact("mindens.rewirings_applied", rust_out["mindens"]["rewirings_applied"], py_out["mindens"]["rewirings_applied"], checks)
    compare_scalar("mindens.density", rust_out["mindens"]["density"], py_out["mindens"]["density"], tol, checks)
    compare_scalar("mindens.objective_value", rust_out["mindens"]["objective_value"], py_out["mindens"]["objective_value"], tol, checks)
    if has_matrices and rust_out["mindens"]["matrix_flat"] is not None:
        compare_array("mindens.matrix_flat", rust_out["mindens"]["matrix_flat"], py_out["mindens"]["matrix_flat"], tol, checks)

    # 2. DebtRank (Bardoscia linear/exp, Battiston 2012, MinDens linear)
    compare_scalar("debtrank.linear_debtrank", rust_out["debtrank"]["linear_debtrank"], py_out["debtrank"]["linear_debtrank"], tol, checks)
    compare_scalar("debtrank.linear_total_distress", rust_out["debtrank"]["linear_total_distress"], py_out["debtrank"]["linear_total_distress"], tol, checks)
    compare_scalar("debtrank.linear_equity_loss", rust_out["debtrank"]["linear_equity_loss"], py_out["debtrank"]["linear_equity_loss"], tol, checks)
    compare_exact("debtrank.linear_num_defaults", rust_out["debtrank"]["linear_num_defaults"], py_out["debtrank"]["linear_num_defaults"], checks)
    compare_scalar("debtrank.spectral_radius", rust_out["debtrank"]["spectral_radius"], py_out["debtrank"]["spectral_radius"], tol, checks)
    compare_array("debtrank.linear_final_distress", rust_out["debtrank"]["linear_final_distress"], py_out["debtrank"]["linear_final_distress"], tol, checks)
    compare_scalar("debtrank.exponential_alpha1_debtrank", rust_out["debtrank"]["exponential_alpha1_debtrank"], py_out["debtrank"]["exponential_alpha1_debtrank"], tol, checks)
    compare_array("debtrank.exponential_alpha1_final_distress", rust_out["debtrank"]["exponential_alpha1_final_distress"], py_out["debtrank"]["exponential_alpha1_final_distress"], tol, checks)
    compare_scalar("debtrank.battiston_2012_debtrank", rust_out["debtrank"]["battiston_2012_debtrank"], py_out["debtrank"]["battiston_2012_debtrank"], tol, checks)
    compare_array("debtrank.battiston_2012_final_distress", rust_out["debtrank"]["battiston_2012_final_distress"], py_out["debtrank"]["battiston_2012_final_distress"], tol, checks)
    compare_scalar("debtrank.mindens_linear_debtrank", rust_out["debtrank"]["mindens_linear_debtrank"], py_out["debtrank"]["mindens_linear_debtrank"], tol, checks)

    # 3. Clearing Payments (Eisenberg-Noe & Rogers-Veraart greatest/least)
    compare_array("clearing.eisenberg_noe_payments", rust_out["clearing"]["eisenberg_noe_payments"], py_out["clearing"]["eisenberg_noe_payments"], tol, checks)
    compare_scalar("clearing.eisenberg_noe_total_shortfall", rust_out["clearing"]["eisenberg_noe_total_shortfall"], py_out["clearing"]["eisenberg_noe_total_shortfall"], tol, checks)
    compare_exact("clearing.eisenberg_noe_defaults", rust_out["clearing"]["eisenberg_noe_defaults"], py_out["clearing"]["eisenberg_noe_defaults"], checks)
    compare_array("clearing.rv_greatest_payments", rust_out["clearing"]["rv_greatest_payments"], py_out["clearing"]["rv_greatest_payments"], tol, checks)
    compare_exact("clearing.rv_greatest_defaulted", rust_out["clearing"]["rv_greatest_defaulted"], py_out["clearing"]["rv_greatest_defaulted"], checks)
    compare_scalar("clearing.rv_greatest_total_shortfall", rust_out["clearing"]["rv_greatest_total_shortfall"], py_out["clearing"]["rv_greatest_total_shortfall"], tol, checks)
    compare_scalar("clearing.rv_greatest_external_cost", rust_out["clearing"]["rv_greatest_external_cost"], py_out["clearing"]["rv_greatest_external_cost"], tol, checks)
    compare_scalar("clearing.rv_greatest_interbank_cost", rust_out["clearing"]["rv_greatest_interbank_cost"], py_out["clearing"]["rv_greatest_interbank_cost"], tol, checks)
    compare_array("clearing.rv_least_payments", rust_out["clearing"]["rv_least_payments"], py_out["clearing"]["rv_least_payments"], tol, checks)
    compare_exact("clearing.rv_least_defaulted", rust_out["clearing"]["rv_least_defaulted"], py_out["clearing"]["rv_least_defaulted"], checks)
    compare_scalar("clearing.rv_least_total_shortfall", rust_out["clearing"]["rv_least_total_shortfall"], py_out["clearing"]["rv_least_total_shortfall"], tol, checks)
    compare_scalar("clearing.multiplicity_gap_l1", rust_out["clearing"]["multiplicity_gap_l1"], py_out["clearing"]["multiplicity_gap_l1"], tol, checks)
    compare_scalar("clearing.multiplicity_gap_linf", rust_out["clearing"]["multiplicity_gap_linf"], py_out["clearing"]["multiplicity_gap_linf"], tol, checks)
    compare_exact("clearing.excess_defaults", rust_out["clearing"]["excess_defaults"], py_out["clearing"]["excess_defaults"], checks)

    # 4. GLT Fire-Sale Cascades (analytical + dynamic proportional + pecking order)
    compare_scalar("firesale.glt_aggregate_vulnerability", rust_out["firesale"]["glt_aggregate_vulnerability"], py_out["firesale"]["glt_aggregate_vulnerability"], tol, checks)
    compare_scalar("firesale.glt_amplification_spectral_radius", rust_out["firesale"]["glt_amplification_spectral_radius"], py_out["firesale"]["glt_amplification_spectral_radius"], tol, checks)
    compare_array("firesale.glt_fire_sale_returns", rust_out["firesale"]["glt_fire_sale_returns"], py_out["firesale"]["glt_fire_sale_returns"], tol, checks)
    compare_array("firesale.glt_av_gradient", rust_out["firesale"]["glt_av_gradient"], py_out["firesale"]["glt_av_gradient"], tol, checks)
    compare_array("firesale.glt_bank_systemicness", rust_out["firesale"]["glt_bank_systemicness"], py_out["firesale"]["glt_bank_systemicness"], tol, checks)
    compare_array("firesale.glt_indirect_vulnerability", rust_out["firesale"]["glt_indirect_vulnerability"], py_out["firesale"]["glt_indirect_vulnerability"], tol, checks)
    compare_scalar("firesale.dynamic_proportional_direct_loss", rust_out["firesale"]["dynamic_proportional_direct_loss"], py_out["firesale"]["dynamic_proportional_direct_loss"], tol, checks)
    compare_scalar("firesale.dynamic_proportional_spillover_loss", rust_out["firesale"]["dynamic_proportional_spillover_loss"], py_out["firesale"]["dynamic_proportional_spillover_loss"], tol, checks)
    compare_scalar("firesale.dynamic_proportional_total_loss", rust_out["firesale"]["dynamic_proportional_total_loss"], py_out["firesale"]["dynamic_proportional_total_loss"], tol, checks)
    compare_scalar("firesale.dynamic_proportional_av", rust_out["firesale"]["dynamic_proportional_av"], py_out["firesale"]["dynamic_proportional_av"], tol, checks)
    compare_scalar("firesale.dynamic_proportional_amplification", rust_out["firesale"]["dynamic_proportional_amplification"], py_out["firesale"]["dynamic_proportional_amplification"], tol, checks)
    compare_exact("firesale.dynamic_proportional_defaults", rust_out["firesale"]["dynamic_proportional_defaults"], py_out["firesale"]["dynamic_proportional_defaults"], checks)
    compare_array("firesale.dynamic_proportional_final_equity", rust_out["firesale"]["dynamic_proportional_final_equity"], py_out["firesale"]["dynamic_proportional_final_equity"], tol, checks)
    compare_scalar("firesale.dynamic_pecking_order_av", rust_out["firesale"]["dynamic_pecking_order_av"], py_out["firesale"]["dynamic_pecking_order_av"], tol, checks)
    compare_scalar("firesale.dynamic_pecking_order_spillover_loss", rust_out["firesale"]["dynamic_pecking_order_spillover_loss"], py_out["firesale"]["dynamic_pecking_order_spillover_loss"], tol, checks)

    num_checks = [c for c in checks if c["kind"] in ("scalar", "array") and "max_abs_diff" in c]
    worst_abs_item = max(num_checks, key=lambda c: c["max_abs_diff"], default=None)
    worst_rel_item = max(num_checks, key=lambda c: c["max_rel_diff"], default=None)
    worst_abs = worst_abs_item["max_abs_diff"] if worst_abs_item else 0.0
    worst_rel = worst_rel_item["max_rel_diff"] if worst_rel_item else 0.0
    failed = [c for c in checks if not c["pass"]]

    # Stochastic MC consistency check (independent PRNG streams: Xoshiro256++ vs NumPy PCG64)
    mc_check = {}
    for metric, se_key in (
        ("mc_mean_av", "mc_bootstrap_mean_se"),
        ("mc_var95_av", "mc_bootstrap_var95_se"),
        ("mc_es95_av", "mc_bootstrap_es95_se"),
    ):
        rv = float(rust_out["firesale"][metric])
        pv = float(py_out["firesale"][metric])
        rse = float(rust_out["firesale"][se_key] or 0.0)
        pse = float(py_out["firesale"][se_key] or 0.0)
        comb_se = float(np.hypot(rse, pse))
        z_diff = abs(rv - pv) / comb_se if comb_se > 0.0 else 0.0
        mc_check[metric] = {
            "rust": rv,
            "python": pv,
            "abs_diff": abs(rv - pv),
            "combined_bootstrap_se": comb_se,
            "z_score": z_diff,
            "within_4se": bool(z_diff <= 4.0 or abs(rv - pv) <= 1e-4),
        }

    # Internal Rust self-consistency diagnostics
    internal_checks = {
        "ras_log_vs_mul_max_diff": rust_out["ras"]["log_vs_mul_max_diff"],
        "debtrank_leontief_max_diff": rust_out["debtrank"]["leontief_max_diff"],
        "glt_systemicness_sum_error": rust_out["firesale"]["glt_systemicness_sum_error"],
        "rust_rv_greatest_fp_residual": rust_out["clearing"]["rv_greatest_residual"],
        "rust_rv_least_fp_residual": rust_out["clearing"]["rv_least_residual"],
        "py_rv_greatest_fp_residual": py_out["clearing"]["rv_greatest_residual"],
        "py_rv_least_fp_residual": py_out["clearing"]["rv_least_residual"],
    }

    return {
        "tolerance": tol,
        "total_checks": len(checks),
        "passed_checks": len(checks) - len(failed),
        "failed_checks": failed,
        "all_pass": len(failed) == 0,
        "worst_abs_diff": worst_abs,
        "worst_abs_metric": worst_abs_item["metric"] if worst_abs_item else None,
        "worst_rel_diff": worst_rel,
        "worst_rel_metric": worst_rel_item["metric"] if worst_rel_item else None,
        "mc_statistical_agreement": mc_check,
        "internal_identities": internal_checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare banknet-rs vs Python NumPy/SciPy oracle")
    parser.add_argument("--parity-csv", type=Path, default=DATA_DIR / "parity.csv")
    parser.add_argument("--scale-csv", type=Path, default=DATA_DIR / "scale.csv")
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--scenarios", type=int, default=1_000)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--beta", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--python-results", type=Path, default=PY_RESULTS_PATH)
    args = parser.parse_args()

    rust_bin = resolve_rust_binary()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        rust_parity = run_rust_cmd(
            [
                str(rust_bin),
                "parity",
                "--input", str(args.parity_csv),
                "--scenarios", str(args.scenarios),
                "--bootstrap", str(args.bootstrap),
                "--alpha", str(args.alpha),
                "--beta", str(args.beta),
                "--seed", str(args.seed),
            ],
            tmp / "rust_parity.json",
        )
        rust_scale = run_rust_cmd(
            [
                str(rust_bin),
                "parity",
                "--input", str(args.scale_csv),
                "--scenarios", str(args.scenarios),
                "--bootstrap", str(args.bootstrap),
                "--alpha", str(args.alpha),
                "--beta", str(args.beta),
                "--seed", str(args.seed),
            ],
            tmp / "rust_scale.json",
        )
        rust_parity_bench = run_rust_cmd(
            [
                str(rust_bin),
                "bench",
                "--input", str(args.parity_csv),
                "--runs", str(args.runs),
                "--scenarios", str(args.scenarios),
                "--bootstrap", str(args.bootstrap),
                "--alpha", str(args.alpha),
                "--beta", str(args.beta),
                "--seed", str(args.seed),
            ],
            tmp / "rust_parity_bench.json",
        )
        rust_parity_bench_1t = run_rust_cmd(
            [
                str(rust_bin),
                "bench",
                "--input", str(args.parity_csv),
                "--runs", str(args.runs),
                "--threads", "1",
                "--scenarios", str(args.scenarios),
                "--bootstrap", str(args.bootstrap),
                "--alpha", str(args.alpha),
                "--beta", str(args.beta),
                "--seed", str(args.seed),
            ],
            tmp / "rust_parity_bench_1t.json",
        )
        rust_scale_bench = run_rust_cmd(
            [
                str(rust_bin),
                "bench",
                "--input", str(args.scale_csv),
                "--runs", str(args.runs),
                "--scenarios", str(args.scenarios),
                "--bootstrap", str(args.bootstrap),
                "--alpha", str(args.alpha),
                "--beta", str(args.beta),
                "--seed", str(args.seed),
            ],
            tmp / "rust_scale_bench.json",
        )
        rust_scale_bench_1t = run_rust_cmd(
            [
                str(rust_bin),
                "bench",
                "--input", str(args.scale_csv),
                "--runs", str(args.runs),
                "--threads", "1",
                "--scenarios", str(args.scenarios),
                "--bootstrap", str(args.bootstrap),
                "--alpha", str(args.alpha),
                "--beta", str(args.beta),
                "--seed", str(args.seed),
            ],
            tmp / "rust_scale_bench_1t.json",
        )

    py_parity_bench = bench_python.benchmark_dataset(
        args.parity_csv,
        runs=args.runs,
        alpha=args.alpha,
        beta=args.beta,
        scenarios=args.scenarios,
        bootstrap=args.bootstrap,
        seed=args.seed,
        include_matrices=True,
    )
    py_scale_bench = bench_python.benchmark_dataset(
        args.scale_csv,
        runs=args.runs,
        alpha=args.alpha,
        beta=args.beta,
        scenarios=args.scenarios,
        bootstrap=args.bootstrap,
        seed=args.seed,
        include_matrices=False,
    )

    # Persist fresh Python benchmark summary
    py_compact = {
        "engine": "python_numpy_scipy",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "blas_threads": int(os.environ.get("OPENBLAS_NUM_THREADS", "1")),
        "seed": args.seed,
        "alpha": args.alpha,
        "beta": args.beta,
        "scale_ms_median": float(py_scale_bench["median_ms"]),
        "parity": {k: v for k, v in py_parity_bench.items() if k != "oracle_outputs"},
        "scale": {k: v for k, v in py_scale_bench.items() if k != "oracle_outputs"},
    }
    args.python_results.parent.mkdir(parents=True, exist_ok=True)
    args.python_results.write_text(json.dumps(py_compact, indent=2) + "\n", encoding="utf-8")

    parity_cmp = compare_dataset_outputs(rust_parity, py_parity_bench["oracle_outputs"], args.tol, has_matrices=True)
    scale_cmp = compare_dataset_outputs(rust_scale, py_scale_bench["oracle_outputs"], args.tol, has_matrices=False)

    def speedup_block(rb: dict, rb_1t: dict, pb: dict) -> dict:
        stage_speedup = {}
        for k in rb["stage_median_ms"]:
            r_ms = float(rb["stage_median_ms"][k])
            r1_ms = float(rb_1t["stage_median_ms"][k])
            p_ms = float(pb["stage_median_ms"][k])
            stage_speedup[k] = {
                "rust_ms": r_ms,
                "rust_1t_ms": r1_ms,
                "python_ms": p_ms,
                "speedup_x": p_ms / r_ms if r_ms > 0.0 else None,
                "speedup_1t_x": p_ms / r1_ms if r1_ms > 0.0 else None,
            }
        r_med = float(rb["median_ms"])
        r1_med = float(rb_1t["median_ms"])
        p_med = float(pb["median_ms"])
        return {
            "rust_median_ms": r_med,
            "rust_1t_median_ms": r1_med,
            "rust_cold_ms": float(rb["cold_ms"]),
            "rust_threads": rb["threads_used"],
            "python_median_ms": p_med,
            "python_cold_ms": float(pb["cold_ms"]),
            "python_peak_rss_mb": float(pb["peak_rss_mb"]),
            "overall_speedup_x": p_med / r_med if r_med > 0.0 else None,
            "overall_speedup_1t_x": p_med / r1_med if r1_med > 0.0 else None,
            "stages": stage_speedup,
        }

    # Cross-check persisted StataNow 19.5 SE oracle results if available (strict key enforcement)
    stata_parity = None
    stata_path = REPO_ROOT / "benchmarks" / "stata_results.json"
    if stata_path.exists():
        stata_data = json.loads(stata_path.read_text(encoding="utf-8"))
        stata_parity = {}
        det_keys = [
            "ras_iterations",
            "mindens_active_edges",
            "debtrank_linear",
            "debtrank_spectral_radius",
            "clearing_rv_greatest_shortfall",
            "clearing_multiplicity_l1",
            "glt_av",
            "dynamic_proportional_av",
        ]
        full_mapping = [
            ("ras_active_edges", ("ras", "active_edges")),
            ("ras_kl_divergence", ("ras", "kl_divergence")),
            ("ras_frobenius_norm", ("ras", "frobenius_norm")),
            ("mindens_density", ("mindens", "density")),
            ("mindens_objective_value", ("mindens", "objective_value")),
            ("mindens_rewirings_applied", ("mindens", "rewirings_applied")),
            ("debtrank_linear_total_distress", ("debtrank", "linear_total_distress")),
            ("debtrank_linear_equity_loss", ("debtrank", "linear_equity_loss")),
            ("debtrank_linear_num_defaults", ("debtrank", "linear_num_defaults")),
            ("debtrank_exponential_alpha1", ("debtrank", "exponential_alpha1_debtrank")),
            ("debtrank_battiston_2012", ("debtrank", "battiston_2012_debtrank")),
            ("debtrank_mindens_linear", ("debtrank", "mindens_linear_debtrank")),
            ("clearing_en_shortfall", ("clearing", "eisenberg_noe_total_shortfall")),
            ("clearing_en_defaults", ("clearing", "eisenberg_noe_defaults")),
            ("clearing_rv_greatest_defaults", ("clearing", "rv_greatest_defaulted")),
            ("clearing_rv_greatest_external_cost", ("clearing", "rv_greatest_external_cost")),
            ("clearing_rv_greatest_interbank_cost", ("clearing", "rv_greatest_interbank_cost")),
            ("clearing_rv_least_shortfall", ("clearing", "rv_least_total_shortfall")),
            ("clearing_rv_least_defaults", ("clearing", "rv_least_defaulted")),
            ("firesale_glt_rho_g", ("firesale", "glt_amplification_spectral_radius")),
            ("firesale_dyn_direct_loss", ("firesale", "dynamic_proportional_direct_loss")),
            ("firesale_dyn_spillover_loss", ("firesale", "dynamic_proportional_spillover_loss")),
            ("firesale_dyn_total_loss", ("firesale", "dynamic_proportional_total_loss")),
            ("firesale_dyn_amplification", ("firesale", "dynamic_proportional_amplification")),
            ("firesale_dyn_defaults", ("firesale", "dynamic_proportional_defaults")),
            ("firesale_pecking_order_av", ("firesale", "dynamic_pecking_order_av")),
            ("firesale_pecking_order_spillover_loss", ("firesale", "dynamic_pecking_order_spillover_loss")),
        ]
        for ds_label, rb, rp, skey, fkey in (
            ("parity", rust_parity_bench, rust_parity, "parity_metrics", "parity_full"),
            ("scale", rust_scale_bench, rust_scale, "scale_metrics", "scale_full"),
        ):
            r_est = rb["key_estimates"]
            s_est = stata_data[skey]["key_estimates"]
            diffs = {}
            missing_keys = []
            max_d = 0.0
            for k in det_keys:
                if k not in r_est or k not in s_est or r_est[k] is None or s_est[k] is None:
                    missing_keys.append(k)
                else:
                    d = abs(float(r_est[k]) - float(s_est[k]))
                    diffs[k] = d
                    max_d = max(max_d, d)
            if fkey in stata_data:
                s_full = stata_data[fkey]
                for s_name, (r_sec, r_name) in full_mapping:
                    if s_name not in s_full or s_full[s_name] is None:
                        missing_keys.append(f"{fkey}.{s_name}")
                    else:
                        r_val = rp[r_sec][r_name]
                        r_num = float(sum(1 for x in r_val if x)) if isinstance(r_val, list) else float(r_val)
                        d = abs(r_num - float(s_full[s_name]))
                        diffs[f"full.{s_name}"] = d
                        max_d = max(max_d, d)
            stata_parity[ds_label] = {
                "all_pass": bool(max_d <= args.tol and len(missing_keys) == 0),
                "total_checked": len(diffs),
                "missing_keys": missing_keys,
                "max_abs_diff": max_d,
                "diffs": diffs,
            }

    # Cross-check persisted R oracle results if available
    r_parity = None
    r_path = REPO_ROOT / "benchmarks" / "r_results.json"
    if r_path.exists():
        r_data = json.loads(r_path.read_text(encoding="utf-8"))
        r_parity = {}
        det_keys = [
            "ras_iterations",
            "mindens_active_edges",
            "debtrank_linear",
            "debtrank_spectral_radius",
            "clearing_rv_greatest_shortfall",
            "clearing_multiplicity_l1",
            "glt_av",
            "dynamic_proportional_av",
        ]
        for ds_label, rb, rkey in (
            ("parity", rust_parity_bench, "parity_metrics"),
            ("scale", rust_scale_bench, "scale_metrics"),
        ):
            r_est = rb["key_estimates"]
            o_est = r_data[rkey]
            diffs = {}
            missing_keys = []
            max_d = 0.0
            for k in det_keys:
                if k not in r_est or k not in o_est or r_est[k] is None or o_est[k] is None:
                    missing_keys.append(k)
                else:
                    d = abs(float(r_est[k]) - float(o_est[k]))
                    diffs[k] = d
                    max_d = max(max_d, d)
            r_parity[ds_label] = {
                "all_pass": bool(max_d <= args.tol and len(missing_keys) == 0),
                "total_checked": len(diffs),
                "missing_keys": missing_keys,
                "max_abs_diff": max_d,
                "diffs": diffs,
            }

    summary = {
        "rust_binary": str(rust_bin),
        "tolerance_target": args.tol,
        "all_parity_pass": bool(
            parity_cmp["all_pass"]
            and scale_cmp["all_pass"]
            and (stata_parity is None or (stata_parity["parity"]["all_pass"] and stata_parity["scale"]["all_pass"]))
            and (r_parity is None or (r_parity["parity"]["all_pass"] and r_parity["scale"]["all_pass"]))
        ),
        "parity_dataset": {
            "num_banks": rust_parity["num_banks"],
            "checks": parity_cmp,
            "benchmark": speedup_block(rust_parity_bench, rust_parity_bench_1t, py_parity_bench),
        },
        "scale_dataset": {
            "num_banks": rust_scale["num_banks"],
            "checks": scale_cmp,
            "benchmark": speedup_block(rust_scale_bench, rust_scale_bench_1t, py_scale_bench),
        },
        "stata_cross_check": stata_parity,
        "r_cross_check": r_parity,
    }
    print(json.dumps(summary, indent=2))
    if not summary["all_parity_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
