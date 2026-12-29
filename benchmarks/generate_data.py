#!/usr/bin/env python3
"""Deterministic empirical dataset generator for banknet-rs benchmarks and parity tests.

Generates two balanced, zero-diagonal feasible banking system CSVs into benchmarks/data/:
  - parity.csv (N=50): top 50 real overlapping FDIC banks on 2025-12-31
  - scale.csv  (N=500): top 500 real FDIC wholesale funding banks on 2025-12-31,
                        joined to real Call Reports where overlapping and paired with
                        empirically sampled Call Report balance-sheet ratios otherwise
                        (fixed seed = 42).

All monetary levels are expressed in USD billions (FDIC USD thousands * 1e-6) so that
IEEE-754 double precision rounding stays far below the 1e-10 absolute parity target.
External assets reflect a stressed senior-deposit-netted balance sheet under a 10%
asset haircut: max(0, 0.90 * total_assets - total_deposits - interbank_assets).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
REPORT_DATE = "2025-12-31"
STRESS_ASSET_HAIRCUT = 0.10
CASH_RESERVE_SHARE = 0.05
INITIAL_SHOCK_SIZE = 0.50
THOUSANDS_TO_BILLIONS = 1e-6
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "benchmarks" / "data"
CSV_COLUMNS = [
    "bank_id",
    "interbank_assets",
    "interbank_liabilities",
    "equity",
    "external_assets",
    "total_assets",
    "shock",
    "w_loans",
    "w_securities",
    "w_wholesale",
]


def resolve_real_data_dir() -> Path:
    env_dir = os.environ.get("REAL_DATA_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.exists():
            return p
    fallback = Path("/tmp/rust-econ-fleet/real_data")
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        "REAL_DATA_DIR is not set and /tmp/rust-econ-fleet/real_data does not exist"
    )


def balance_marginals(ib_a: np.ndarray, ib_l: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale interbank asset proxies to exact fsum balance and assert Theorem 2.1 feasibility."""
    a = np.asarray(ib_a, dtype=np.float64).copy()
    l = np.asarray(ib_l, dtype=np.float64).copy()
    if np.any(a <= 0.0) or np.any(l <= 0.0):
        raise ValueError("All interbank asset and liability marginals must be strictly positive")

    z_l = math.fsum(l.tolist())
    z_a = math.fsum(a.tolist())
    a *= z_l / z_a

    # Enforce strict interior zero-diagonal polytope feasibility: a_i + l_i <= 0.98 * Z
    z = 0.5 * (math.fsum(a.tolist()) + math.fsum(l.tolist()))
    cap = 0.49 * z
    for vec in (a, l):
        excess = float(np.sum(np.maximum(0.0, vec - cap)))
        if excess > 0.0:
            vec[:] = np.minimum(vec, cap)
            free = vec < cap
            rem = math.fsum(vec[free].tolist())
            if rem <= 0.0:
                raise ValueError("Unable to redistribute capped marginals while keeping feasibility")
            vec[free] += excess * (vec[free] / rem)

    # Final exact balance pass matching banknet-core NetworkMarginals tolerance
    final_a = math.fsum(a.tolist())
    final_l = math.fsum(l.tolist())
    a *= final_l / final_a

    z_final = math.fsum(l.tolist())
    max_self_share = float(np.max((a + l) / z_final))
    if max_self_share > 0.98:
        raise ValueError(f"Zero-diagonal feasibility margin violated: max (a+l)/Z = {max_self_share}")
    return a, l


def build_portfolio_weights(
    total_assets: np.ndarray,
    ib_liabs: np.ndarray,
    loans_net: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct 3-class portfolio weights summing to 0.95 (5% risk-free cash)."""
    illiquid_cap = 1.0 - CASH_RESERVE_SHARE
    w_loans = np.clip(loans_net / total_assets, 0.0, illiquid_cap)
    rem_illiquid = np.maximum(0.0, illiquid_cap - w_loans)
    w_wholesale = np.minimum(ib_liabs / total_assets, 0.5 * rem_illiquid)
    w_securities = np.maximum(0.0, rem_illiquid - w_wholesale)
    return w_loans, w_securities, w_wholesale


def load_real_fdic_cross_section(real_dir: Path, report_date: str) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Load real FDIC wholesale funding and Call Reports cross-section for report_date."""
    ws_path = real_dir / "bank_wholesale_funding_real.csv"
    cr_path = real_dir / "fdic_call_reports_real.csv"
    bis_path = real_dir / "bis_lbs_real.csv"

    ws = pd.read_csv(ws_path)
    cr = pd.read_csv(cr_path)
    if bis_path.exists():
        with open(bis_path, encoding="utf-8") as fh:
            bis_rows = sum(1 for _ in fh) - 1
    else:
        bis_rows = 0

    ws_d = ws[ws["report_date"] == report_date].copy()
    ws_d["ff"] = ws_d["fed_funds_purchased_thousands"].fillna(0.0)
    ws_d["repo"] = ws_d["repo_borrowings_thousands"].fillna(0.0)
    ws_d["fhlb"] = ws_d["fhlb_advances_thousands"].fillna(0.0)
    ws_d["tot_ws"] = ws_d["ff"] + ws_d["repo"] + ws_d["fhlb"]
    ws_d = ws_d[ws_d["tot_ws"] > 0.0].copy()
    ws_d["idrssd"] = ws_d["idrssd"].astype(str)
    ws_d = ws_d.sort_values(["tot_ws", "idrssd"], ascending=[False, True]).reset_index(drop=True)

    cr_d = cr[cr["report_date"] == report_date].copy()
    cr_d["idrssd"] = cr_d["idrssd"].astype(str)
    cr_d["eq_raw"] = cr_d["tier1_capital"].fillna(cr_d["total_equity"])
    cr_d = cr_d[
        (cr_d["total_assets"] > 0.0)
        & (cr_d["eq_raw"] > 0.0)
        & (cr_d["eq_raw"] < cr_d["total_assets"])
    ].copy()
    cr_d["dep_raw"] = cr_d["total_deposits"].fillna(0.80 * cr_d["total_assets"])
    cr_d["loans_raw"] = cr_d["total_loans_net"].fillna(0.65 * cr_d["total_assets"])
    cr_d = cr_d.drop_duplicates(subset=["idrssd"], keep="first").reset_index(drop=True)

    return ws_d, cr_d, bis_rows


def build_parity_dataset(ws_d: pd.DataFrame, cr_d: pd.DataFrame, n_banks: int = 50) -> tuple[pd.DataFrame, dict]:
    """Top N real overlapping FDIC banks on REPORT_DATE (zero synthetic imputation)."""
    merged = ws_d.merge(cr_d, on=["idrssd", "report_date"], how="inner")
    merged = merged.sort_values(["tot_ws", "idrssd"], ascending=[False, True]).head(n_banks).reset_index(drop=True)
    if len(merged) != n_banks:
        raise RuntimeError(f"Expected {n_banks} overlapping FDIC banks, found {len(merged)}")

    ib_l_raw = merged["tot_ws"].to_numpy(dtype=np.float64) * THOUSANDS_TO_BILLIONS
    ib_a_raw = (0.65 * merged["tot_ws"].to_numpy(dtype=np.float64) + 0.35 * merged["fhlb"].to_numpy(dtype=np.float64)) * THOUSANDS_TO_BILLIONS
    ib_a, ib_l = balance_marginals(ib_a_raw, ib_l_raw)

    total_assets = merged["total_assets"].to_numpy(dtype=np.float64) * THOUSANDS_TO_BILLIONS
    equity = merged["eq_raw"].to_numpy(dtype=np.float64) * THOUSANDS_TO_BILLIONS
    deposits = merged["dep_raw"].to_numpy(dtype=np.float64) * THOUSANDS_TO_BILLIONS
    loans_net = np.clip(merged["loans_raw"].to_numpy(dtype=np.float64) * THOUSANDS_TO_BILLIONS, 0.0, 0.95 * total_assets)

    # Senior-deposit-netted external assets under a 10% asset stress haircut
    external_assets = np.maximum(0.0, (1.0 - STRESS_ASSET_HAIRCUT) * total_assets - deposits - ib_a)
    shock = np.zeros(n_banks, dtype=np.float64)
    shock[0] = INITIAL_SHOCK_SIZE
    w_loans, w_securities, w_wholesale = build_portfolio_weights(total_assets, ib_l, loans_net)

    df = pd.DataFrame(
        {
            "bank_id": merged["idrssd"].astype(str),
            "interbank_assets": ib_a,
            "interbank_liabilities": ib_l,
            "equity": equity,
            "external_assets": external_assets,
            "total_assets": total_assets,
            "shock": shock,
            "w_loans": w_loans,
            "w_securities": w_securities,
            "w_wholesale": w_wholesale,
        }
    )[CSV_COLUMNS]

    z = math.fsum(ib_l.tolist())
    meta = {
        "rows": len(df),
        "real_call_report_matched": len(df),
        "empirically_calibrated_bs": 0,
        "total_volume_usd_b": z,
        "balance_abs_diff": abs(math.fsum(ib_a.tolist()) - z),
        "max_self_share": float(np.max((ib_a + ib_l) / z)),
        "liab_max_min_ratio": float(np.max(ib_l) / np.min(ib_l)),
        "fundamental_default_candidates": int(np.sum(external_assets + ib_a < ib_l)),
        "high_ib_leverage_banks": int(np.sum(ib_a > equity)),
    }
    return df, meta


def build_scale_dataset(
    ws_d: pd.DataFrame,
    cr_d: pd.DataFrame,
    rng: np.random.Generator,
    n_banks: int = 500,
) -> tuple[pd.DataFrame, dict]:
    """Top 500 real FDIC wholesale funding banks joined to Call Reports where available."""
    top_ws = ws_d.head(n_banks).copy().reset_index(drop=True)
    if len(top_ws) != n_banks:
        raise RuntimeError(f"Expected {n_banks} wholesale funding banks, found {len(top_ws)}")

    # Empirical donor pool of paired real FDIC balance-sheet ratios (filter ws/ta >= 0.02
    # so imputed total_assets = ib_l / (ws/ta) stays realistic for large wholesale banks).
    overlap = ws_d.merge(cr_d, on=["idrssd", "report_date"], how="inner").copy()
    overlap["eq_ta"] = overlap["eq_raw"] / overlap["total_assets"]
    overlap["dep_ta"] = overlap["dep_raw"] / overlap["total_assets"]
    overlap["loans_ta"] = np.clip(overlap["loans_raw"] / overlap["total_assets"], 0.0, 0.95)
    overlap["ws_ta"] = overlap["tot_ws"] / overlap["total_assets"]
    donors = overlap[overlap["ws_ta"] >= 0.02].reset_index(drop=True)
    if len(donors) < 20:
        raise RuntimeError(f"Empirical donor pool too small: {len(donors)} rows")

    cr_lookup = cr_d.set_index("idrssd")
    ib_l_raw = top_ws["tot_ws"].to_numpy(dtype=np.float64) * THOUSANDS_TO_BILLIONS
    ib_a_raw = (0.65 * top_ws["tot_ws"].to_numpy(dtype=np.float64) + 0.35 * top_ws["fhlb"].to_numpy(dtype=np.float64)) * THOUSANDS_TO_BILLIONS
    ib_a, ib_l = balance_marginals(ib_a_raw, ib_l_raw)

    total_assets = np.empty(n_banks, dtype=np.float64)
    equity = np.empty(n_banks, dtype=np.float64)
    deposits = np.empty(n_banks, dtype=np.float64)
    loans_net = np.empty(n_banks, dtype=np.float64)
    n_matched = 0

    donor_indices = rng.integers(0, len(donors), size=n_banks)
    donor_eq_ta = donors["eq_ta"].to_numpy(dtype=np.float64)
    donor_dep_ta = donors["dep_ta"].to_numpy(dtype=np.float64)
    donor_loans_ta = donors["loans_ta"].to_numpy(dtype=np.float64)
    donor_ws_ta = donors["ws_ta"].to_numpy(dtype=np.float64)

    for i, bid in enumerate(top_ws["idrssd"].astype(str)):
        if bid in cr_lookup.index:
            row = cr_lookup.loc[bid]
            ta = float(row["total_assets"]) * THOUSANDS_TO_BILLIONS
            eq = float(row["eq_raw"]) * THOUSANDS_TO_BILLIONS
            dep = float(row["dep_raw"]) * THOUSANDS_TO_BILLIONS
            ln = float(np.clip(row["loans_raw"] * THOUSANDS_TO_BILLIONS, 0.0, 0.95 * ta))
            n_matched += 1
        else:
            d = int(donor_indices[i])
            ws_ta = max(float(donor_ws_ta[d]), 0.02)
            ta = max(float(ib_l[i]) / ws_ta, float(max(ib_a[i], ib_l[i])) * 1.25)
            eq_ta = float(np.clip(donor_eq_ta[d], 0.04, 0.45))
            eq = ta * eq_ta
            dep = ta * float(np.clip(donor_dep_ta[d], 0.0, max(0.0, 1.0 - eq_ta - ws_ta * 0.5)))
            ln = ta * float(np.clip(donor_loans_ta[d], 0.0, 0.95))
        total_assets[i] = max(ta, eq * 1.05)
        equity[i] = eq
        deposits[i] = dep
        loans_net[i] = ln

    external_assets = np.maximum(0.0, (1.0 - STRESS_ASSET_HAIRCUT) * total_assets - deposits - ib_a)
    shock = np.zeros(n_banks, dtype=np.float64)
    shock[0] = INITIAL_SHOCK_SIZE
    w_loans, w_securities, w_wholesale = build_portfolio_weights(total_assets, ib_l, loans_net)

    df = pd.DataFrame(
        {
            "bank_id": top_ws["idrssd"].astype(str),
            "interbank_assets": ib_a,
            "interbank_liabilities": ib_l,
            "equity": equity,
            "external_assets": external_assets,
            "total_assets": total_assets,
            "shock": shock,
            "w_loans": w_loans,
            "w_securities": w_securities,
            "w_wholesale": w_wholesale,
        }
    )[CSV_COLUMNS]

    z = math.fsum(ib_l.tolist())
    meta = {
        "rows": len(df),
        "real_call_report_matched": n_matched,
        "empirically_calibrated_bs": n_banks - n_matched,
        "donor_pool_size": len(donors),
        "total_volume_usd_b": z,
        "balance_abs_diff": abs(math.fsum(ib_a.tolist()) - z),
        "max_self_share": float(np.max((ib_a + ib_l) / z)),
        "liab_max_min_ratio": float(np.max(ib_l) / np.min(ib_l)),
        "fundamental_default_candidates": int(np.sum(external_assets + ib_a < ib_l)),
        "high_ib_leverage_banks": int(np.sum(ib_a > equity)),
    }
    return df, meta


def write_high_precision_csv(df: pd.DataFrame, path: Path) -> None:
    """Write CSV with full IEEE-754 round-trip precision (17 significant digits)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(CSV_COLUMNS) + "\n")
        for row in df.itertuples(index=False, name=None):
            formatted = [row[0]] + [f"{float(v):.17g}" for v in row[1:]]
            fh.write(",".join(formatted) + "\n")


def main() -> None:
    real_dir = resolve_real_data_dir()
    rng = np.random.default_rng(SEED)
    ws_d, cr_d, bis_rows = load_real_fdic_cross_section(real_dir, REPORT_DATE)

    parity_df, parity_meta = build_parity_dataset(ws_d, cr_d, n_banks=50)
    scale_df, scale_meta = build_scale_dataset(ws_d, cr_d, rng=rng, n_banks=500)

    parity_path = OUT_DIR / "parity.csv"
    scale_path = OUT_DIR / "scale.csv"
    write_high_precision_csv(parity_df, parity_path)
    write_high_precision_csv(scale_df, scale_path)

    parity_meta["file_bytes"] = parity_path.stat().st_size
    scale_meta["file_bytes"] = scale_path.stat().st_size

    summary = {
        "seed": SEED,
        "report_date": REPORT_DATE,
        "units": "USD billions (FDIC USD thousands * 1e-6)",
        "stress_asset_haircut": STRESS_ASSET_HAIRCUT,
        "real_data_dir": str(real_dir),
        "sources": {
            "bank_wholesale_funding_real.csv": {"positive_banks_on_date": len(ws_d)},
            "fdic_call_reports_real.csv": {"valid_banks_on_date": len(cr_d)},
            "bis_lbs_real.csv": {"total_rows": bis_rows},
        },
        "parity": parity_meta,
        "scale": scale_meta,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
