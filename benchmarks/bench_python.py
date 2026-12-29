#!/usr/bin/env python3
"""Independent vectorized NumPy/SciPy reference oracle and benchmark for banknet-rs.

Implements all four methodological pillars directly from docs/MATH_SPEC.md using
standard NumPy/SciPy routines (fair, idiomatic, vectorized baseline):
  1. Max-Entropy RAS / Sinkhorn-Knopp (log-domain) & Anand-Craig-von Peter (2015) MinDens
  2. Battiston et al. (2012) & Bardoscia et al. (2015, 2016) linear/nonlinear DebtRank
  3. Eisenberg-Noe (2001) & Rogers-Veraart (2013) greatest/least clearing vectors
  4. Greenwood-Landier-Thesmar (2015) analytical, dynamic (proportional + pecking-order),
     and vectorized 1,000-scenario Student-t_5 fire-sale Monte Carlo with 200 bootstrap resamples.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.linalg import solve as scipy_solve
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "python_results.json"


def load_banking_csv(csv_path: Path) -> dict:
    """Load bank_marginals_csv matching crates/banknet-cli schema exactly."""
    df = pd.read_csv(csv_path)
    ib_a = df["interbank_assets"].to_numpy(dtype=np.float64)
    ib_l = df["interbank_liabilities"].to_numpy(dtype=np.float64)
    n = len(df)
    bank_ids = df["bank_id"].astype(str).tolist() if "bank_id" in df.columns else [f"BANK_{i:04d}" for i in range(n)]
    equity = df["equity"].to_numpy(dtype=np.float64) if "equity" in df.columns else np.maximum(1.0, 0.25 * np.maximum(ib_a, ib_l))
    total_assets = df["total_assets"].to_numpy(dtype=np.float64) if "total_assets" in df.columns else np.maximum(ib_a + 0.30 * np.maximum(ib_a, ib_l), equity * 1.01)
    external_assets = df["external_assets"].to_numpy(dtype=np.float64) if "external_assets" in df.columns else np.maximum(0.0, total_assets - ib_a)

    weight_cols = [c for c in df.columns if c.startswith(("w_", "weight_"))]
    if weight_cols:
        weights = df[weight_cols].to_numpy(dtype=np.float64)
        k = len(weight_cols)
        sys_assets = max(float(math.fsum(total_assets.tolist())), 1.0)
        base_l = 0.05 / sys_assets
        price_impact = np.array([base_l * (0.5 + 0.5 * j) for j in range(k)], dtype=np.float64)
        port_assets = np.maximum(total_assets, equity * 1.01)
        port_equity = np.maximum(equity, 1e-6)
    else:
        k = 3
        port_equity = np.maximum(equity, 1e-6)
        port_assets = np.maximum(total_assets, port_equity * 1.05)
        ib_share = np.clip(ib_a / port_assets, 0.05, 0.45)
        rem = np.maximum(0.0, 0.95 - ib_share)
        weights = np.column_stack([0.65 * rem, 0.35 * rem, ib_share])
        sys_assets = max(float(math.fsum(port_assets.tolist())), 1.0)
        base_l = 0.05 / sys_assets
        price_impact = np.array([base_l, 2.0 * base_l, 3.0 * base_l], dtype=np.float64)

    if "shock" in df.columns and np.any(df["shock"].to_numpy(dtype=np.float64) > 0.0):
        shock = df["shock"].to_numpy(dtype=np.float64)
    else:
        shock = np.zeros(n, dtype=np.float64)
        shock[0] = 0.50

    return {
        "n": n,
        "k": k,
        "bank_ids": bank_ids,
        "ib_a": ib_a,
        "ib_l": ib_l,
        "equity": equity,
        "external_assets": external_assets,
        "total_assets": total_assets,
        "port_assets": port_assets,
        "port_equity": port_equity,
        "weights": weights,
        "price_impact": price_impact,
        "shock": shock,
        "firesale_shock": np.full(k, -0.05, dtype=np.float64),
    }


def _lse_excluding_self(vals: np.ndarray) -> np.ndarray:
    """Exact log_sum_exp excluding diagonal index i for all i, vectorized."""
    m = float(np.max(vals))
    exps = np.exp(vals - m)
    total = float(math.fsum(exps.tolist()))
    out = np.empty_like(vals)
    fast_mask = exps <= 0.25 * total
    out[fast_mask] = m + np.log(total - exps[fast_mask])
    slow_idx = np.flatnonzero(~fast_mask)
    for idx in slow_idx:
        out[idx] = float(logsumexp(np.delete(vals, idx)))
    return out


def solve_ras_log_domain(
    a: np.ndarray,
    l: np.ndarray,
    abs_tol: float = 1e-12,
    rel_tol: float = 1e-12,
    max_iter: int = 10_000,
    edge_threshold: float = 1e-15,
) -> dict:
    """Log-domain Sinkhorn-Knopp (RAS) with uniform off-diagonal prior P_ij = 1_{i!=j}."""
    n = len(a)
    f = np.zeros(n, dtype=np.float64)
    g = np.zeros(n, dtype=np.float64)
    ln_a = np.log(a)
    ln_l = np.log(l)
    max_marg = float(max(np.max(a), np.max(l)))
    tol = abs_tol + rel_tol * max_marg
    target_tol = min(tol, max(0.05 * tol, 1e-14 * max_marg))

    def materialize(fv: np.ndarray, gv: np.ndarray) -> tuple[np.ndarray, float, float]:
        mat = np.exp(fv[:, None] + gv[None, :])
        np.fill_diagonal(mat, 0.0)
        rs = mat.sum(axis=1)
        cs = mat.sum(axis=0)
        return mat, float(np.max(np.abs(rs - a))), float(np.max(np.abs(cs - l)))

    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        lse_row = _lse_excluding_self(g)
        if it > 1:
            max_row_est = float(np.max(np.abs(np.exp(f + lse_row) - a)))
            if max_row_est <= target_tol:
                mat, r_row, r_col = materialize(f, g)
                if r_row <= target_tol and r_col <= target_tol:
                    iters = it - 1
                    break
        f = ln_a - lse_row
        lse_col = _lse_excluding_self(f)
        g = ln_l - lse_col
        g_mean = float(math.fsum(g.tolist()) / n)
        g -= g_mean
        f += g_mean
        if it == 1:
            lse_row1 = _lse_excluding_self(g)
            if float(np.max(np.abs(np.exp(f + lse_row1) - a))) <= tol:
                mat, r_row, r_col = materialize(f, g)
                if r_row <= tol and r_col <= tol:
                    break
    else:
        mat, r_row, r_col = materialize(f, g)
        if max(r_row, r_col) > tol:
            raise RuntimeError(f"RAS failed to converge: res={max(r_row, r_col):.3e}")

    rs = mat.sum(axis=1)
    cs = mat.sum(axis=0)
    mask = ~np.eye(n, dtype=bool)
    fg = f[:, None] + g[None, :]
    kl_terms = np.where(mat[mask] > 0.0, mat[mask] * fg[mask] - mat[mask] + 1.0, 1.0)
    kl = max(0.0, float(math.fsum(kl_terms.tolist())))

    return {
        "matrix": mat,
        "iterations": iters,
        "active_edges": int(np.sum(mat > edge_threshold)),
        "max_row_residual": r_row,
        "max_col_residual": r_col,
        "kl_divergence": kl,
        "frobenius_norm": float(np.linalg.norm(mat, ord="fro")),
        "row_sums": rs,
        "col_sums": cs,
    }


def _extreme_candidates(active: list[int], vals: np.ndarray) -> list[int]:
    """Top-2 largest and bottom-2 smallest indices (first two occurrences on ties)."""
    if not active:
        return []
    sub = vals[active]
    max1 = float(np.max(sub))
    min1 = float(np.min(sub))
    below_max1 = sub[sub < max1]
    above_min1 = sub[sub > min1]
    max2 = float(np.max(below_max1)) if below_max1.size > 0 else float("-inf")
    min2 = float(np.min(above_min1)) if above_min1.size > 0 else float("inf")

    cands: list[int] = []
    seen: set[int] = set()
    for target in (max1, max2, min1, min2):
        if not math.isfinite(target):
            continue
        count = 0
        for idx in active:
            if vals[idx] == target:
                if idx not in seen:
                    cands.append(idx)
                    seen.add(idx)
                count += 1
                if count >= 2:
                    break
    cands.sort()
    return cands


def solve_mindens_greedy(
    a: np.ndarray,
    l: np.ndarray,
    link_cost: float = 1.0,
    asset_deficit_weight: float = 1.0,
    liability_deficit_weight: float = 1.0,
    zero_tol: float = 1e-12,
) -> dict:
    """Anand, Craig & von Peter (2015) deterministic greedy Minimum-Density + Lemma 2.2 rewiring."""
    n = len(a)
    x = np.zeros((n, n), dtype=np.float64)
    ad = a.astype(np.float64).copy()
    ld = l.astype(np.float64).copy()
    z = float(math.fsum(a.tolist()))

    active_a = [i for i in range(n) if ad[i] > 0.0]
    active_l = [j for j in range(n) if ld[j] > 0.0]

    while active_a and active_l:
        if len(active_a) == 1 and len(active_l) == 1 and active_a[0] == active_l[0]:
            break
        cand_a = _extreme_candidates(active_a, ad)
        cand_l = _extreme_candidates(active_l, ld)
        best_pair: tuple[int, int] | None = None
        best_q = -1.0
        for i in cand_a:
            ai = ad[i]
            for j in cand_l:
                if i == j:
                    continue
                lj = ld[j]
                q = max(ai / lj, lj / ai)
                if best_pair is None or q > best_q or (q == best_q and (i, j) < best_pair):
                    best_q = q
                    best_pair = (i, j)
        if best_pair is None:
            break
        i_star, j_star = best_pair
        if ad[i_star] <= ld[j_star]:
            delta = ad[i_star]
            x[i_star, j_star] += delta
            ld[j_star] -= delta
            ad[i_star] = 0.0
            if ld[j_star] <= 1e-15 * l[j_star]:
                ld[j_star] = 0.0
        else:
            delta = ld[j_star]
            x[i_star, j_star] += delta
            ad[i_star] -= delta
            ld[j_star] = 0.0
            if ad[i_star] <= 1e-15 * a[i_star]:
                ad[i_star] = 0.0
        if ad[i_star] == 0.0:
            active_a.remove(i_star)
        if ld[j_star] == 0.0:
            active_l.remove(j_star)

    # Lemma 2.2 exact zero-diagonal augmenting 2-edge rewiring
    rewirings = 0
    if len(active_a) == 1 and len(active_l) == 1 and active_a[0] == active_l[0]:
        k = active_a[0]
        rem = min(ad[k], ld[k])
        stop_eps = 1e-15 * z
        if rem > stop_eps:
            off_edges: list[tuple[int, int, float]] = []
            for u in range(n):
                if u == k:
                    continue
                for v in range(n):
                    if v == k or v == u:
                        continue
                    w = float(x[u, v])
                    if w > 0.0:
                        off_edges.append((u, v, w))
            off_edges.sort(key=lambda e: (-e[2], e[0], e[1]))
            for u, v, w_uv in off_edges:
                if rem <= stop_eps:
                    break
                delta = min(rem, w_uv)
                x[u, v] = 0.0 if w_uv - delta <= 1e-15 * w_uv else w_uv - delta
                x[u, k] += delta
                x[k, v] += delta
                ad[k] = max(0.0, ad[k] - delta)
                ld[k] = max(0.0, ld[k] - delta)
                rem = min(ad[k], ld[k])
                rewirings += 1

    rs = x.sum(axis=1)
    cs = x.sum(axis=0)
    err_r = np.abs(a - rs)
    err_c = np.abs(l - cs)
    active_edges = int(np.sum(x > zero_tol))
    max_edges = n * (n - 1)
    density = active_edges / max_edges if max_edges > 0 else 0.0
    objective = (
        link_cost * active_edges
        + asset_deficit_weight * float(np.sum(err_r * err_r))
        + liability_deficit_weight * float(np.sum(err_c * err_c))
    )
    return {
        "matrix": x,
        "active_edges": active_edges,
        "density": float(density),
        "objective_value": float(objective),
        "max_row_residual": float(np.max(err_r)),
        "max_col_residual": float(np.max(err_c)),
        "rewirings_applied": rewirings,
    }


def compute_debtrank_oracle(
    claims: np.ndarray,
    equity: np.ndarray,
    shock: np.ndarray,
    variant: str = "linear",
    alpha: float = 1.0,
    tol: float = 1e-12,
    max_iter: int = 10_000,
    compute_rho: bool = True,
) -> dict:
    """Battiston (2012) single-pass or Bardoscia (2015/2016) cyclic DebtRank."""
    ib_a = claims.sum(axis=1)
    weights = ib_a / float(math.fsum(ib_a.tolist()))

    lam = np.zeros_like(claims, dtype=np.float64)
    pos = equity > 0.0
    lam[pos, :] = claims[pos, :] / equity[pos, None]
    np.fill_diagonal(lam, 0.0)

    spectral_radius = None
    if compute_rho:
        eigvals = np.linalg.eigvals(lam)
        spectral_radius = float(np.max(np.abs(eigvals)))

    h0 = np.where(equity <= 0.0, 1.0, shock).astype(np.float64)
    h = h0.copy()
    iters = 0
    residual = 0.0

    if variant == "battiston":
        w_cap = np.minimum(1.0, lam)
        # 0 = U, 1 = D, 2 = I
        state = np.where(h > 0.0, 1, 0)
        for t in range(1, max_iter + 1):
            d_mask = state == 1
            if not np.any(d_mask):
                break
            iters = t
            h_next = np.minimum(1.0, h + w_cap[:, d_mask] @ h[d_mask])
            residual = float(np.max(np.abs(h_next - h)))
            new_d = (state == 0) & (h_next > 0.0)
            state[d_mask] = 2
            state[new_d] = 1
            h = h_next
            if not np.any(state == 1):
                break
    else:
        for t in range(1, max_iter + 1):
            iters = t
            if variant == "linear":
                p_h = np.clip(h, 0.0, 1.0)
            elif variant == "exp":
                hc = np.clip(h, 0.0, 1.0)
                p_h = np.where(hc == 0.0, 0.0, np.where(hc >= 1.0, 1.0, hc * np.exp(alpha * (hc - 1.0))))
            else:
                raise ValueError(f"Unsupported DebtRank variant: {variant}")
            h_next = np.clip(h0 + lam @ p_h, 0.0, 1.0)
            residual = float(np.max(np.abs(h_next - h)))
            h = h_next
            if residual <= tol:
                break
        else:
            raise RuntimeError(f"DebtRank ({variant}) failed to converge: res={residual:.3e}")

    debtrank = float(math.fsum(((h - h0) * weights).tolist()))
    total_distress = float(math.fsum((h * weights).tolist()))
    total_equity_loss = float(math.fsum((np.maximum(0.0, equity) * h).tolist()))
    def_thresh = 1.0 - 1e-12
    num_defaults = int(np.sum(h >= def_thresh))

    return {
        "debtrank": debtrank,
        "total_distress": total_distress,
        "total_equity_loss": total_equity_loss,
        "num_defaults": num_defaults,
        "iterations": iters,
        "residual": residual,
        "spectral_radius": spectral_radius,
        "final_distress": h,
    }


def _eval_clearing_phi(
    pi_t: np.ndarray,
    p_bar: np.ndarray,
    ext: np.ndarray,
    p: np.ndarray,
    alpha: float,
    beta: float,
    tie_tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inflows = pi_t @ p
    margin = tie_tol * p_bar
    has_liab = p_bar > 0.0
    solvent = (~has_liab) | (ext + inflows + margin >= p_bar)
    phi = np.where(
        ~has_liab,
        0.0,
        np.where(solvent, p_bar, np.clip(alpha * ext + beta * inflows, 0.0, p_bar)),
    )
    return phi, inflows, ~solvent


def _solve_clearing_single(
    pi_t: np.ndarray,
    p_bar: np.ndarray,
    ext: np.ndarray,
    alpha: float,
    beta: float,
    equilibrium: str,
    tol: float = 1e-12,
    tie_tol: float = 1e-14,
    max_iter: int = 10_000,
) -> dict:
    n = len(p_bar)
    margin_all = tie_tol * p_bar
    if equilibrium == "greatest":
        p = p_bar.copy()
        defaulted = np.zeros(n, dtype=bool)
        for _ in range(1, n + 1):
            inflows = pi_t @ p
            new_defs = (p_bar > 0.0) & (~defaulted) & (ext + inflows < p_bar - margin_all)
            if not np.any(new_defs):
                break
            defaulted |= new_defs
            d_idx = np.flatnonzero(defaulted)
            s_idx = np.flatnonzero(~defaulted)
            mat = np.eye(len(d_idx), dtype=np.float64) - beta * pi_t[np.ix_(d_idx, d_idx)]
            rhs = alpha * ext[d_idx] + beta * (pi_t[np.ix_(d_idx, s_idx)] @ p_bar[s_idx])
            try:
                p_d = np.clip(scipy_solve(mat, rhs), 0.0, p_bar[d_idx])
            except np.linalg.LinAlgError:
                p_d = p[d_idx].copy()
                for _ in range(max_iter):
                    nxt = np.clip(rhs + beta * (pi_t[np.ix_(d_idx, d_idx)] @ p_d), 0.0, p_bar[d_idx])
                    if float(np.max(np.abs(nxt - p_d))) <= tol:
                        p_d = nxt
                        break
                    p_d = nxt
            p[d_idx] = p_d
            p[s_idx] = p_bar[s_idx]
    elif equilibrium == "least":
        solvent = (p_bar <= 0.0) | (ext + margin_all >= p_bar)
        p = np.where(solvent, p_bar, 0.0)
        tarski_iters = 0
        for _ in range(1, n + 2):
            # Phase 1: Cheap O(N^2) upward Tarski sweeps until solvent set stabilizes (MATH_SPEC 4.3)
            tarski_converged = False
            while tarski_iters < max_iter:
                if np.all(solvent):
                    tarski_converged = True
                    break
                tarski_iters += 1
                inflows = pi_t @ p
                avail = ext + inflows
                newly_solv = (~solvent) & (avail + margin_all >= p_bar)
                p_next = np.where(
                    solvent | newly_solv,
                    p_bar,
                    np.clip(alpha * ext + beta * inflows, 0.0, p_bar),
                )
                diff = float(np.max(np.abs(p_next - p)))
                p = p_next
                if np.any(newly_solv):
                    solvent |= newly_solv
                    continue
                if diff <= tol:
                    tarski_converged = True
                break
            if tarski_converged:
                break

            d_idx = np.flatnonzero(~solvent)
            s_idx = np.flatnonzero(solvent)
            if len(d_idx) == 0:
                break
            # Phase 2: Exact M-matrix block solve on stabilized defaulting set
            mat = np.eye(len(d_idx), dtype=np.float64) - beta * pi_t[np.ix_(d_idx, d_idx)]
            rhs = alpha * ext[d_idx] + beta * (pi_t[np.ix_(d_idx, s_idx)] @ p_bar[s_idx])
            linear_safe = False
            q_lin = None
            try:
                q_lin = scipy_solve(mat, rhs)
                slack = tie_tol * p_bar[d_idx]
                if np.all(np.isfinite(q_lin)) and np.all(q_lin >= -slack) and np.all(q_lin <= p_bar[d_idx] + slack):
                    linear_safe = True
            except np.linalg.LinAlgError:
                linear_safe = False

            if linear_safe and q_lin is not None:
                p[d_idx] = np.maximum(p[d_idx], np.clip(q_lin, 0.0, p_bar[d_idx]))
                p[s_idx] = p_bar[s_idx]
                inflows = pi_t @ p
                newly_solv = d_idx[ext[d_idx] + inflows[d_idx] + margin_all[d_idx] >= p_bar[d_idx]]
                if len(newly_solv) == 0:
                    break
                solvent[newly_solv] = True
                p[newly_solv] = p_bar[newly_solv]
                continue

            expanded = False
            converged = False
            while tarski_iters < max_iter:
                tarski_iters += 1
                inflows = pi_t @ p
                avail = ext + inflows
                newly_solv = (~solvent) & (avail + margin_all >= p_bar)
                p_next = np.where(
                    solvent | newly_solv,
                    p_bar,
                    np.clip(alpha * ext + beta * inflows, 0.0, p_bar),
                )
                diff = float(np.max(np.abs(p_next - p)))
                p = p_next
                if np.any(newly_solv):
                    solvent |= newly_solv
                    expanded = True
                    break
                if diff <= tol:
                    converged = True
                    break
            if converged:
                break
            if not expanded:
                raise RuntimeError("Least clearing vector upward Tarski failed to converge")
        defaulted = (~solvent) & (p_bar > 0.0)
    else:
        raise ValueError(f"Unknown equilibrium: {equilibrium}")

    phi_p, inflows, _ = _eval_clearing_phi(pi_t, p_bar, ext, p, alpha, beta, tie_tol)
    shortfalls = np.maximum(0.0, p_bar - p)
    return {
        "payments": p,
        "defaulted": defaulted,
        "num_total_defaults": int(np.sum(defaulted)),
        "total_shortfall": float(math.fsum(shortfalls.tolist())),
        "external_default_cost": float((1.0 - alpha) * math.fsum(ext[defaulted].tolist())),
        "interbank_default_cost": float((1.0 - beta) * math.fsum(inflows[defaulted].tolist())),
        "fixed_point_residual": float(np.max(np.abs(p - phi_p))),
    }


def compute_clearing_oracle(
    claims: np.ndarray,
    ext: np.ndarray,
    alpha: float = 0.85,
    beta: float = 0.85,
) -> dict:
    """Eisenberg-Noe (1,1) and Rogers-Veraart (alpha, beta) greatest/least bounds."""
    p_bar = claims.sum(axis=0)
    inv_p_bar = np.where(p_bar > 0.0, 1.0 / np.where(p_bar > 0.0, p_bar, 1.0), 0.0)
    pi_t = claims * inv_p_bar[None, :]
    np.fill_diagonal(pi_t, 0.0)

    en = _solve_clearing_single(pi_t, p_bar, ext, 1.0, 1.0, "greatest")
    rv_hi = _solve_clearing_single(pi_t, p_bar, ext, alpha, beta, "greatest")
    rv_lo = _solve_clearing_single(pi_t, p_bar, ext, alpha, beta, "least")
    diff = np.abs(rv_hi["payments"] - rv_lo["payments"])
    return {
        "alpha": alpha,
        "beta": beta,
        "en": en,
        "rv_greatest": rv_hi,
        "rv_least": rv_lo,
        "multiplicity_gap_l1": float(math.fsum(diff.tolist())),
        "multiplicity_gap_linf": float(np.max(diff)),
        "excess_defaults": max(0, rv_lo["num_total_defaults"] - rv_hi["num_total_defaults"]),
    }


def compute_glt_analytical(
    total_assets: np.ndarray,
    equity: np.ndarray,
    weights: np.ndarray,
    price_impact: np.ndarray,
    shock: np.ndarray,
) -> dict:
    """Exact single-round Greenwood-Landier-Thesmar (2015) decomposition."""
    b = np.maximum(0.0, (total_assets - equity) / equity)
    e_tot = float(math.fsum(equity.tolist()))
    r1 = weights @ shock
    phi1 = total_assets * b * r1
    big_phi1 = weights.T @ phi1
    f2 = price_impact * big_phi1
    de2 = total_assets * (weights @ f2)
    av = -float(math.fsum(de2.tolist())) / e_tot
    iv = -de2 / equity

    kappa = weights @ (price_impact * (weights.T @ total_assets))
    systemicness = -(phi1 * kappa) / e_tot
    av_gradient = -(weights.T @ (total_assets * b * kappa)) / e_tot

    sqrt_l = np.sqrt(price_impact)
    ab = total_assets * b
    s_sym = (sqrt_l[:, None] * (weights.T @ (ab[:, None] * weights))) * sqrt_l[None, :]
    rho_g = float(max(0.0, np.max(np.linalg.eigvalsh(s_sym))))

    return {
        "aggregate_vulnerability": av,
        "amplification_spectral_radius": rho_g,
        "systemicness_sum_error": abs(float(math.fsum(systemicness.tolist())) - av),
        "fire_sale_returns": f2,
        "av_gradient": av_gradient,
        "bank_systemicness": systemicness,
        "indirect_vulnerability": iv,
    }


def run_firesale_single_oracle(
    total_assets: np.ndarray,
    equity_init: np.ndarray,
    weights: np.ndarray,
    price_impact: np.ndarray,
    shock: np.ndarray,
    liquidation_rule: str = "proportional",
    max_rounds: int = 50,
    tol: float = 1e-12,
    default_liq_frac: float = 1.0,
) -> dict:
    """Multi-round dynamic fire-sale cascade matching FireSaleConfig::default()."""
    n, k = weights.shape
    holdings = total_assets[:, None] * weights
    debt = np.maximum(0.0, total_assets - equity_init)
    equity = equity_init.copy()
    b_target = debt / equity_init
    e_tot = float(math.fsum(equity_init.tolist()))
    active = np.ones(n, dtype=bool)
    f_curr = shock.astype(np.float64).copy()
    pecking_order = np.argsort(price_impact, kind="mergesort")

    direct_loss = 0.0
    spillover_loss = 0.0
    for rnd in range(max_rounds):
        phi_k = np.zeros(k, dtype=np.float64)
        round_eq_loss = 0.0
        act_idx = np.flatnonzero(active)
        if act_idx.size > 0:
            h_act = holdings[act_idx, :]
            de = h_act @ f_curr
            x_tilde = np.maximum(0.0, h_act * (1.0 + f_curr[None, :]))
            illiquid = x_tilde.sum(axis=1)
            e_tilde = equity[act_idx] + de

            def_local = e_tilde <= 0.0
            if np.any(def_local):
                def_banks = act_idx[def_local]
                round_eq_loss += float(math.fsum(equity[def_banks].tolist()))
                flows = -default_liq_frac * x_tilde[def_local, :]
                phi_k += flows.sum(axis=0)
                holdings[def_banks, :] = 0.0
                equity[def_banks] = 0.0
                debt[def_banks] = 0.0
                active[def_banks] = False

            solv_local = ~def_local
            if np.any(solv_local):
                solv_banks = act_idx[solv_local]
                round_eq_loss += float(math.fsum((-de[solv_local]).tolist()))
                xt_s = x_tilde[solv_local, :]
                ill_s = illiquid[solv_local]
                s_i = np.minimum(ill_s, np.maximum(0.0, debt[solv_banks] - b_target[solv_banks] * e_tilde[solv_local]))

                if liquidation_rule == "proportional":
                    nz = (s_i > 0.0) & (ill_s > 0.0)
                    flows = np.zeros_like(xt_s)
                    if np.any(nz):
                        flows[nz, :] = -s_i[nz, None] * (xt_s[nz, :] / ill_s[nz, None])
                    phi_k += flows.sum(axis=0)
                    holdings[solv_banks, :] = np.maximum(0.0, xt_s + flows)
                elif liquidation_rule == "pecking":
                    rem = s_i.copy()
                    new_h = xt_s.copy()
                    for c in pecking_order:
                        sell = np.minimum(rem, xt_s[:, c])
                        rem -= sell
                        phi_k[c] -= float(math.fsum(sell.tolist()))
                        new_h[:, c] = np.maximum(0.0, xt_s[:, c] - sell)
                    holdings[solv_banks, :] = new_h
                else:
                    raise ValueError(f"Unknown liquidation_rule: {liquidation_rule}")

                debt[solv_banks] = np.maximum(0.0, debt[solv_banks] - s_i)
                equity[solv_banks] = e_tilde[solv_local]

        if rnd == 0:
            direct_loss = round_eq_loss
        else:
            spillover_loss += round_eq_loss

        f_next = np.maximum(-1.0, price_impact * phi_k)
        if float(np.max(np.abs(f_next))) <= tol:
            break
        f_curr = f_next

    total_loss = direct_loss + spillover_loss
    amp = spillover_loss / direct_loss if abs(direct_loss) > 1e-15 else 0.0
    return {
        "direct_loss": direct_loss,
        "spillover_loss": spillover_loss,
        "total_loss": total_loss,
        "av": spillover_loss / e_tot,
        "amplification": amp,
        "defaults": int(np.sum(~active)),
        "final_equity": equity,
    }


def _expected_shortfall_sorted(sorted_vals: np.ndarray, alpha: float) -> float:
    n = len(sorted_vals)
    n_alpha = n * alpha
    tail_mass = n - n_alpha
    k_floor = math.floor(n_alpha)
    if k_floor >= n:
        return float(sorted_vals[-1])
    boundary_w = (k_floor + 1) - n_alpha
    total = boundary_w * float(sorted_vals[k_floor])
    if k_floor + 1 < n:
        total += float(math.fsum(sorted_vals[k_floor + 1 :].tolist()))
    return total / tail_mass


def run_firesale_mc_vectorized(
    total_assets: np.ndarray,
    equity_init: np.ndarray,
    weights: np.ndarray,
    price_impact: np.ndarray,
    num_scenarios: int = 1_000,
    bootstrap_resamples: int = 200,
    seed: int = 42,
    max_rounds: int = 50,
    tol: float = 1e-12,
    min_return_floor: float = -0.95,
) -> dict:
    """Fair vectorized NumPy implementation of 1,000-scenario covariance-matched Student-t_5 MC."""
    n, k = weights.shape
    cov = np.full((k, k), 0.0003, dtype=np.float64)
    np.fill_diagonal(cov, 0.0009)
    chol = np.linalg.cholesky(cov)
    mean = np.full(k, -0.02, dtype=np.float64)
    df = 5.0

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((num_scenarios, k))
    u = rng.chisquare(df, size=num_scenarios)
    scale = math.sqrt((df - 2.0) / df) / np.sqrt(u / df)
    shocks = mean[None, :] + (z @ chol.T) * scale[:, None]
    shocks = np.maximum(shocks, min_return_floor)

    # Lockstep vectorized cascade across all S scenarios simultaneously (S, N, K)
    e_tot = float(math.fsum(equity_init.tolist()))
    init_holdings = total_assets[:, None] * weights
    init_debt = np.maximum(0.0, total_assets - equity_init)
    b_target = init_debt / equity_init

    holdings = np.broadcast_to(init_holdings, (num_scenarios, n, k)).copy()
    debt = np.broadcast_to(init_debt, (num_scenarios, n)).copy()
    equity = np.broadcast_to(equity_init, (num_scenarios, n)).copy()
    active = np.ones((num_scenarios, n), dtype=bool)
    f_curr = shocks.copy()
    running = np.ones(num_scenarios, dtype=bool)
    spillover = np.zeros(num_scenarios, dtype=np.float64)

    for rnd in range(max_rounds):
        r_idx = np.flatnonzero(running)
        if r_idx.size == 0:
            break
        h_r = holdings[r_idx]
        d_r = debt[r_idx]
        e_r = equity[r_idx]
        act_r = active[r_idx]
        f_r = f_curr[r_idx]

        # Mark-to-market across (S_act, N, K)
        de = np.einsum("snk,sk->sn", h_r, f_r)
        x_tilde = np.maximum(0.0, h_r * (1.0 + f_r[:, None, :]))
        ill = x_tilde.sum(axis=2)
        e_tilde = e_r + de

        def_mask = act_r & (e_tilde <= 0.0)
        solv_mask = act_r & (e_tilde > 0.0)

        # Default liquidation flow
        def_flows = np.where(def_mask[:, :, None], -x_tilde, 0.0)
        # Solvent leverage-targeting sales
        raw_s = d_r - b_target[None, :] * e_tilde
        s_i = np.where(solv_mask, np.minimum(ill, np.maximum(0.0, raw_s)), 0.0)
        inv_ill = np.where(ill > 0.0, 1.0 / np.where(ill > 0.0, ill, 1.0), 0.0)
        solv_flows = np.where(
            solv_mask[:, :, None],
            -s_i[:, :, None] * (x_tilde * inv_ill[:, :, None]),
            0.0,
        )

        flows = def_flows + solv_flows
        phi_k = flows.sum(axis=1)

        if rnd >= 1:
            eq_loss_r = np.where(def_mask, e_r, np.where(solv_mask, -de, 0.0)).sum(axis=1)
            spillover[r_idx] += eq_loss_r

        # Update state tensors
        holdings[r_idx] = np.where(
            def_mask[:, :, None],
            0.0,
            np.where(solv_mask[:, :, None], np.maximum(0.0, x_tilde + solv_flows), h_r),
        )
        debt[r_idx] = np.where(def_mask, 0.0, np.where(solv_mask, np.maximum(0.0, d_r - s_i), d_r))
        equity[r_idx] = np.where(def_mask, 0.0, np.where(solv_mask, e_tilde, e_r))
        active[r_idx] = act_r & (~def_mask)

        f_next = np.maximum(-1.0, phi_k * price_impact[None, :])
        f_curr[r_idx] = f_next
        still = np.max(np.abs(f_next), axis=1) > tol
        running[r_idx] = still

    scenario_av = spillover / e_tot
    sorted_av = np.sort(scenario_av)
    mean_av = float(np.mean(scenario_av))
    std_av = float(np.std(scenario_av, ddof=1))
    var95 = float(np.quantile(sorted_av, 0.95, method="linear"))
    es95 = _expected_shortfall_sorted(sorted_av, 0.95)

    boot_mean_se = None
    boot_var95_se = None
    boot_es95_se = None
    if bootstrap_resamples >= 2 and num_scenarios >= 2:
        idx = rng.integers(0, num_scenarios, size=(bootstrap_resamples, num_scenarios))
        samples = np.sort(scenario_av[idx], axis=1)
        b_means = samples.mean(axis=1)
        b_var95 = np.quantile(samples, 0.95, axis=1, method="linear")
        n_alpha = num_scenarios * 0.95
        k_floor = math.floor(n_alpha)
        bw = (k_floor + 1) - n_alpha
        tail_mass = num_scenarios - n_alpha
        b_es95 = (bw * samples[:, k_floor] + samples[:, k_floor + 1 :].sum(axis=1)) / tail_mass
        boot_mean_se = float(np.std(b_means, ddof=1))
        boot_var95_se = float(np.std(b_var95, ddof=1))
        boot_es95_se = float(np.std(b_es95, ddof=1))

    return {
        "mc_num_scenarios": num_scenarios,
        "mc_mean_av": mean_av,
        "mc_std_av": std_av,
        "mc_var95_av": var95,
        "mc_es95_av": es95,
        "mc_bootstrap_mean_se": boot_mean_se,
        "mc_bootstrap_var95_se": boot_var95_se,
        "mc_bootstrap_es95_se": boot_es95_se,
    }


def run_pipeline_once(
    data: dict,
    alpha: float = 0.85,
    beta: float = 0.85,
    scenarios: int = 1_000,
    bootstrap: int = 200,
    seed: int = 42,
    include_matrices: bool = False,
) -> dict:
    """Execute the full 4-pillar pipeline matching `banknet parity` and collect stage timings."""
    t_all = time.perf_counter()

    t0 = time.perf_counter()
    ras = solve_ras_log_domain(data["ib_a"], data["ib_l"])
    ras_ms = (time.perf_counter() - t0) * 1_000.0

    t1 = time.perf_counter()
    mindens = solve_mindens_greedy(data["ib_a"], data["ib_l"])
    mindens_ms = (time.perf_counter() - t1) * 1_000.0

    t2 = time.perf_counter()
    dr_lin = compute_debtrank_oracle(ras["matrix"], data["equity"], data["shock"], variant="linear", compute_rho=True)
    dr_exp = compute_debtrank_oracle(ras["matrix"], data["equity"], data["shock"], variant="exp", alpha=1.0, compute_rho=False)
    dr_bat = compute_debtrank_oracle(ras["matrix"], data["equity"], data["shock"], variant="battiston", compute_rho=False)
    dr_md = compute_debtrank_oracle(mindens["matrix"], data["equity"], data["shock"], variant="linear", compute_rho=False)
    debtrank_ms = (time.perf_counter() - t2) * 1_000.0

    t3 = time.perf_counter()
    clr = compute_clearing_oracle(ras["matrix"], data["external_assets"], alpha=alpha, beta=beta)
    clearing_ms = (time.perf_counter() - t3) * 1_000.0

    t4 = time.perf_counter()
    glt = compute_glt_analytical(
        data["port_assets"], data["port_equity"], data["weights"], data["price_impact"], data["firesale_shock"]
    )
    fs_prop = run_firesale_single_oracle(
        data["port_assets"], data["port_equity"], data["weights"], data["price_impact"], data["firesale_shock"], liquidation_rule="proportional"
    )
    fs_peck = run_firesale_single_oracle(
        data["port_assets"], data["port_equity"], data["weights"], data["price_impact"], data["firesale_shock"], liquidation_rule="pecking"
    )
    firesale_glt_ms = (time.perf_counter() - t4) * 1_000.0

    t5 = time.perf_counter()
    mc = run_firesale_mc_vectorized(
        data["port_assets"],
        data["port_equity"],
        data["weights"],
        data["price_impact"],
        num_scenarios=scenarios,
        bootstrap_resamples=bootstrap,
        seed=seed,
    )
    firesale_mc_ms = (time.perf_counter() - t5) * 1_000.0
    total_ms = (time.perf_counter() - t_all) * 1_000.0

    return {
        "num_banks": data["n"],
        "num_asset_classes": data["k"],
        "elapsed_ms": total_ms,
        "stage_ms": {
            "ras": ras_ms,
            "mindens": mindens_ms,
            "debtrank": debtrank_ms,
            "clearing": clearing_ms,
            "firesale_glt": firesale_glt_ms,
            "firesale_mc": firesale_mc_ms,
        },
        "ras": {
            "iterations": ras["iterations"],
            "active_edges": ras["active_edges"],
            "max_row_residual": ras["max_row_residual"],
            "max_col_residual": ras["max_col_residual"],
            "kl_divergence": ras["kl_divergence"],
            "frobenius_norm": ras["frobenius_norm"],
            "row_sums": ras["row_sums"].tolist(),
            "col_sums": ras["col_sums"].tolist(),
            "matrix_flat": ras["matrix"].ravel().tolist() if include_matrices else None,
        },
        "mindens": {
            "active_edges": mindens["active_edges"],
            "density": mindens["density"],
            "objective_value": mindens["objective_value"],
            "max_row_residual": mindens["max_row_residual"],
            "max_col_residual": mindens["max_col_residual"],
            "rewirings_applied": mindens["rewirings_applied"],
            "matrix_flat": mindens["matrix"].ravel().tolist() if include_matrices else None,
        },
        "debtrank": {
            "linear_debtrank": dr_lin["debtrank"],
            "linear_total_distress": dr_lin["total_distress"],
            "linear_equity_loss": dr_lin["total_equity_loss"],
            "linear_num_defaults": dr_lin["num_defaults"],
            "linear_iterations": dr_lin["iterations"],
            "linear_residual": dr_lin["residual"],
            "spectral_radius": dr_lin["spectral_radius"],
            "linear_final_distress": dr_lin["final_distress"].tolist(),
            "exponential_alpha1_debtrank": dr_exp["debtrank"],
            "exponential_alpha1_final_distress": dr_exp["final_distress"].tolist(),
            "battiston_2012_debtrank": dr_bat["debtrank"],
            "battiston_2012_final_distress": dr_bat["final_distress"].tolist(),
            "mindens_linear_debtrank": dr_md["debtrank"],
        },
        "clearing": {
            "alpha": clr["alpha"],
            "beta": clr["beta"],
            "eisenberg_noe_payments": clr["en"]["payments"].tolist(),
            "eisenberg_noe_total_shortfall": clr["en"]["total_shortfall"],
            "eisenberg_noe_defaults": clr["en"]["num_total_defaults"],
            "eisenberg_noe_residual": clr["en"]["fixed_point_residual"],
            "rv_greatest_payments": clr["rv_greatest"]["payments"].tolist(),
            "rv_greatest_defaulted": clr["rv_greatest"]["defaulted"].tolist(),
            "rv_greatest_total_shortfall": clr["rv_greatest"]["total_shortfall"],
            "rv_greatest_external_cost": clr["rv_greatest"]["external_default_cost"],
            "rv_greatest_interbank_cost": clr["rv_greatest"]["interbank_default_cost"],
            "rv_greatest_residual": clr["rv_greatest"]["fixed_point_residual"],
            "rv_least_payments": clr["rv_least"]["payments"].tolist(),
            "rv_least_defaulted": clr["rv_least"]["defaulted"].tolist(),
            "rv_least_total_shortfall": clr["rv_least"]["total_shortfall"],
            "rv_least_residual": clr["rv_least"]["fixed_point_residual"],
            "multiplicity_gap_l1": clr["multiplicity_gap_l1"],
            "multiplicity_gap_linf": clr["multiplicity_gap_linf"],
            "excess_defaults": clr["excess_defaults"],
        },
        "firesale": {
            "glt_aggregate_vulnerability": glt["aggregate_vulnerability"],
            "glt_amplification_spectral_radius": glt["amplification_spectral_radius"],
            "glt_systemicness_sum_error": glt["systemicness_sum_error"],
            "glt_fire_sale_returns": glt["fire_sale_returns"].tolist(),
            "glt_av_gradient": glt["av_gradient"].tolist(),
            "glt_bank_systemicness": glt["bank_systemicness"].tolist(),
            "glt_indirect_vulnerability": glt["indirect_vulnerability"].tolist(),
            "dynamic_proportional_direct_loss": fs_prop["direct_loss"],
            "dynamic_proportional_spillover_loss": fs_prop["spillover_loss"],
            "dynamic_proportional_total_loss": fs_prop["total_loss"],
            "dynamic_proportional_av": fs_prop["av"],
            "dynamic_proportional_amplification": fs_prop["amplification"],
            "dynamic_proportional_defaults": fs_prop["defaults"],
            "dynamic_proportional_final_equity": fs_prop["final_equity"].tolist(),
            "dynamic_pecking_order_av": fs_peck["av"],
            "dynamic_pecking_order_spillover_loss": fs_peck["spillover_loss"],
            **mc,
        },
    }


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes.
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def benchmark_dataset(
    csv_path: Path,
    runs: int,
    alpha: float,
    beta: float,
    scenarios: int,
    bootstrap: int,
    seed: int,
    include_matrices: bool,
) -> dict:
    t_cold = time.perf_counter()
    t_load = time.perf_counter()
    data = load_banking_csv(csv_path)
    load_ms = (time.perf_counter() - t_load) * 1_000.0
    cold_out = run_pipeline_once(
        data,
        alpha=alpha,
        beta=beta,
        scenarios=scenarios,
        bootstrap=bootstrap,
        seed=seed,
        include_matrices=include_matrices,
    )
    cold_ms = (time.perf_counter() - t_cold) * 1_000.0

    warm_totals = []
    stage_lists: dict[str, list[float]] = {k: [] for k in cold_out["stage_ms"]}
    last_out = cold_out
    for _ in range(runs):
        out = run_pipeline_once(
            data,
            alpha=alpha,
            beta=beta,
            scenarios=scenarios,
            bootstrap=bootstrap,
            seed=seed,
            include_matrices=include_matrices,
        )
        warm_totals.append(out["elapsed_ms"])
        for k, v in out["stage_ms"].items():
            stage_lists[k].append(v)
        last_out = out

    return {
        "input": str(csv_path),
        "num_banks": data["n"],
        "num_asset_classes": data["k"],
        "num_scenarios": scenarios,
        "runs": runs,
        "load_ms": load_ms,
        "cold_ms": cold_ms,
        "median_ms": float(np.median(warm_totals)),
        "min_ms": float(np.min(warm_totals)),
        "max_ms": float(np.max(warm_totals)),
        "warm_runs_ms": warm_totals,
        "stage_median_ms": {k: float(np.median(v)) for k, v in stage_lists.items()},
        "peak_rss_mb": _peak_rss_mb(),
        "key_estimates": {
            "ras_iterations": last_out["ras"]["iterations"],
            "ras_max_residual": max(last_out["ras"]["max_row_residual"], last_out["ras"]["max_col_residual"]),
            "mindens_active_edges": last_out["mindens"]["active_edges"],
            "debtrank_linear": last_out["debtrank"]["linear_debtrank"],
            "debtrank_spectral_radius": last_out["debtrank"]["spectral_radius"],
            "clearing_rv_greatest_shortfall": last_out["clearing"]["rv_greatest_total_shortfall"],
            "clearing_multiplicity_l1": last_out["clearing"]["multiplicity_gap_l1"],
            "glt_av": last_out["firesale"]["glt_aggregate_vulnerability"],
            "dynamic_proportional_av": last_out["firesale"]["dynamic_proportional_av"],
            "mc_mean_av": last_out["firesale"]["mc_mean_av"],
            "mc_var95_av": last_out["firesale"]["mc_var95_av"],
            "mc_es95_av": last_out["firesale"]["mc_es95_av"],
        },
        "oracle_outputs": last_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python benchmark & parity oracle for banknet-rs")
    parser.add_argument("--parity-csv", type=Path, default=DATA_DIR / "parity.csv")
    parser.add_argument("--scale-csv", type=Path, default=DATA_DIR / "scale.csv")
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--scenarios", type=int, default=1_000)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--beta", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    parity_res = benchmark_dataset(
        args.parity_csv,
        runs=args.runs,
        alpha=args.alpha,
        beta=args.beta,
        scenarios=args.scenarios,
        bootstrap=args.bootstrap,
        seed=args.seed,
        include_matrices=True,
    )
    scale_res = benchmark_dataset(
        args.scale_csv,
        runs=args.runs,
        alpha=args.alpha,
        beta=args.beta,
        scenarios=args.scenarios,
        bootstrap=args.bootstrap,
        seed=args.seed,
        include_matrices=False,
    )

    # Strip huge matrices/vectors from the compact benchmark JSON saved to benchmarks/python_results.json
    def compact(res: dict) -> dict:
        c = {k: v for k, v in res.items() if k != "oracle_outputs"}
        return c

    payload = {
        "engine": "python_numpy_scipy",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "blas_threads": int(os.environ.get("OPENBLAS_NUM_THREADS", "1")),
        "seed": args.seed,
        "alpha": args.alpha,
        "beta": args.beta,
        "scale_ms_median": float(scale_res["median_ms"]),
        "parity": compact(parity_res),
        "scale": compact(scale_res),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
