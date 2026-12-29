#!/usr/bin/env Rscript
# Independent R reference oracle and benchmark for banknet-rs.
#
# Implements all four methodological pillars directly from docs/MATH_SPEC.md
# and matching benchmarks/bench_python.py (same tolerances, parameters, and seeds):
#   1. Max-Entropy RAS / Sinkhorn-Knopp (log-domain) & Anand-Craig-von Peter (2015) MinDens
#   2. Battiston et al. (2012) & Bardoscia et al. (2015, 2016) linear/nonlinear DebtRank
#   3. Eisenberg-Noe (2001) & Rogers-Veraart (2013) greatest/least clearing vectors
#   4. Greenwood-Landier-Thesmar (2015) analytical, dynamic (proportional + pecking-order),
#      and vectorized 1,000-scenario covariance-matched Student-t_5 fire-sale Monte Carlo
#      with 200 bootstrap resamples.
#
# Uses ONLY pre-installed packages: base, stats, utils, data.table, Matrix.
# Zero install.packages() calls and zero jsonlite dependency.

suppressPackageStartupMessages({
  library(data.table)
  library(Matrix)
})

# Keep BLAS threads deterministic where supported by the runtime environment.
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1")

# ---- Path & CLI helpers ----------------------------------------------------

get_script_dir <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- sub("^--file=", "", file_arg[1L])
    return(dirname(normalizePath(script_path, mustWork = TRUE)))
  }
  if (file.exists(file.path("benchmarks", "data", "parity.csv"))) {
    return(normalizePath("benchmarks", mustWork = TRUE))
  }
  normalizePath(".", mustWork = TRUE)
}

parse_cli_args <- function(repo_root) {
  cfg <- list(
    parity_csv = file.path(repo_root, "benchmarks", "data", "parity.csv"),
    scale_csv = file.path(repo_root, "benchmarks", "data", "scale.csv"),
    output = file.path(repo_root, "benchmarks", "r_results.json"),
    runs = 3L,
    scenarios = 1000L,
    bootstrap = 200L,
    alpha = 0.85,
    beta = 0.85,
    seed = 42L
  )
  args <- commandArgs(trailingOnly = TRUE)
  i <- 1L
  while (i <= length(args)) {
    flag <- args[i]
    if (i == length(args)) stop(sprintf("Missing value for flag: %s", flag))
    val <- args[i + 1L]
    if (flag == "--parity-csv") cfg$parity_csv <- val
    else if (flag == "--scale-csv") cfg$scale_csv <- val
    else if (flag == "--output") cfg$output <- val
    else if (flag == "--runs") cfg$runs <- as.integer(val)
    else if (flag == "--scenarios") cfg$scenarios <- as.integer(val)
    else if (flag == "--bootstrap") cfg$bootstrap <- as.integer(val)
    else if (flag == "--alpha") cfg$alpha <- as.numeric(val)
    else if (flag == "--beta") cfg$beta <- as.numeric(val)
    else if (flag == "--seed") cfg$seed <- as.integer(val)
    else stop(sprintf("Unknown flag: %s", flag))
    i <- i + 2L
  }
  cfg
}

# ---- Base-R JSON serializer (no jsonlite required) -------------------------

json_escape <- function(s) {
  s <- gsub("\\", "\\\\", as.character(s), fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_num <- function(x) {
  if (is.null(x) || length(x) == 0L || is.na(x) || !is.finite(x)) {
    return("null")
  }
  if (x == 0.0) {
    return("0.0")
  }
  sprintf("%.17g", as.numeric(x))
}

json_int <- function(x) {
  if (is.null(x) || length(x) == 0L || is.na(x) || !is.finite(x)) {
    return("null")
  }
  sprintf("%d", as.integer(round(x)))
}

json_num_array <- function(vec) {
  paste0("[", paste(vapply(vec, json_num, character(1L)), collapse = ", "), "]")
}

json_object_named <- function(entries, indent = "  ") {
  lines <- vapply(names(entries), function(k) {
    paste0(indent, json_escape(k), ": ", entries[[k]])
  }, character(1L))
  paste0("{\n", paste(lines, collapse = ",\n"), "\n}")
}

json_nested_object <- function(entries, indent = "    ", close_indent = "  ") {
  lines <- vapply(names(entries), function(k) {
    paste0(indent, json_escape(k), ": ", entries[[k]])
  }, character(1L))
  paste0("{\n", paste(lines, collapse = ",\n"), "\n", close_indent, "}")
}

# ---- Data loader (exact match to benchmarks/bench_python.py) ---------------

load_banking_csv <- function(csv_path) {
  if (!file.exists(csv_path)) {
    stop(sprintf("Input CSV not found: %s", csv_path))
  }
  df <- data.table::fread(csv_path, data.table = FALSE, showProgress = FALSE)
  n <- nrow(df)
  if (n < 2L) stop(sprintf("Dataset must have at least 2 banks, got %d", n))

  ib_a <- as.numeric(df[["interbank_assets"]])
  ib_l <- as.numeric(df[["interbank_liabilities"]])
  bank_ids <- if ("bank_id" %in% names(df)) {
    as.character(df[["bank_id"]])
  } else {
    sprintf("BANK_%04d", seq_len(n) - 1L)
  }
  equity <- if ("equity" %in% names(df)) {
    as.numeric(df[["equity"]])
  } else {
    pmax(1.0, 0.25 * pmax(ib_a, ib_l))
  }
  total_assets <- if ("total_assets" %in% names(df)) {
    as.numeric(df[["total_assets"]])
  } else {
    pmax(ib_a + 0.30 * pmax(ib_a, ib_l), equity * 1.01)
  }
  external_assets <- if ("external_assets" %in% names(df)) {
    as.numeric(df[["external_assets"]])
  } else {
    pmax(0.0, total_assets - ib_a)
  }

  weight_cols <- grep("^(w_|weight_)", names(df), value = TRUE)
  if (length(weight_cols) > 0L) {
    weights <- as.matrix(df[, weight_cols, drop = FALSE])
    storage.mode(weights) <- "double"
    k <- length(weight_cols)
    sys_assets <- max(sum(total_assets), 1.0)
    base_l <- 0.05 / sys_assets
    price_impact <- base_l * (0.5 + 0.5 * (seq_len(k) - 1L))
    port_assets <- pmax(total_assets, equity * 1.01)
    port_equity <- pmax(equity, 1e-6)
  } else {
    k <- 3L
    port_equity <- pmax(equity, 1e-6)
    port_assets <- pmax(total_assets, port_equity * 1.05)
    ib_share <- pmin(pmax(ib_a / port_assets, 0.05), 0.45)
    rem <- pmax(0.0, 0.95 - ib_share)
    weights <- cbind(0.65 * rem, 0.35 * rem, ib_share)
    sys_assets <- max(sum(port_assets), 1.0)
    base_l <- 0.05 / sys_assets
    price_impact <- c(base_l, 2.0 * base_l, 3.0 * base_l)
  }

  shock <- if ("shock" %in% names(df) && any(as.numeric(df[["shock"]]) > 0.0)) {
    as.numeric(df[["shock"]])
  } else {
    s <- numeric(n)
    s[1L] <- 0.50
    s
  }

  list(
    n = n,
    k = k,
    bank_ids = bank_ids,
    ib_a = ib_a,
    ib_l = ib_l,
    equity = equity,
    external_assets = external_assets,
    total_assets = total_assets,
    port_assets = port_assets,
    port_equity = port_equity,
    weights = weights,
    price_impact = price_impact,
    shock = shock,
    firesale_shock = rep(-0.05, k)
  )
}

# ---- 1a. Log-domain Sinkhorn-Knopp / Maximum-Entropy RAS -------------------

lse_vec <- function(z) {
  m <- max(z)
  m + log(sum(exp(z - m)))
}

lse_excluding_self <- function(vals) {
  m <- max(vals)
  exps <- exp(vals - m)
  total <- sum(exps)
  out <- numeric(length(vals))
  fast_mask <- exps <= 0.25 * total
  if (any(fast_mask)) {
    out[fast_mask] <- m + log(total - exps[fast_mask])
  }
  slow_idx <- which(!fast_mask)
  if (length(slow_idx) > 0L) {
    for (idx in slow_idx) {
      out[idx] <- lse_vec(vals[-idx])
    }
  }
  out
}

solve_ras_log_domain <- function(a, l, abs_tol = 1e-12, rel_tol = 1e-12,
                                 max_iter = 10000L, edge_threshold = 1e-15) {
  n <- length(a)
  if (length(l) != n) stop("RAS marginals length mismatch")
  if (any(!is.finite(a)) || any(!is.finite(l)) || any(a <= 0.0) || any(l <= 0.0)) {
    stop("RAS requires finite strictly positive marginals")
  }
  f <- numeric(n)
  g <- numeric(n)
  ln_a <- log(a)
  ln_l <- log(l)
  max_marg <- max(max(a), max(l))
  tol <- abs_tol + rel_tol * max_marg
  target_tol <- min(tol, max(0.05 * tol, 1e-14 * max_marg))

  materialize <- function(fv, gv) {
    mat <- exp(outer(fv, gv, "+"))
    diag(mat) <- 0.0
    rs <- rowSums(mat)
    cs <- colSums(mat)
    list(
      matrix = mat,
      row_sums = rs,
      col_sums = cs,
      r_row = max(abs(rs - a)),
      r_col = max(abs(cs - l))
    )
  }

  iters <- 0L
  converged <- FALSE
  mres <- NULL
  for (it in seq_len(max_iter)) {
    iters <- it
    lse_row <- lse_excluding_self(g)
    if (it > 1L) {
      max_row_est <- max(abs(exp(f + lse_row) - a))
      if (max_row_est <= target_tol) {
        mres <- materialize(f, g)
        if (mres$r_row <= target_tol && mres$r_col <= target_tol) {
          iters <- it - 1L
          converged <- TRUE
          break
        }
      }
    }
    f <- ln_a - lse_row
    lse_col <- lse_excluding_self(f)
    g <- ln_l - lse_col
    g_mean <- sum(g) / n
    g <- g - g_mean
    f <- f + g_mean
    if (it == 1L) {
      lse_row1 <- lse_excluding_self(g)
      if (max(abs(exp(f + lse_row1) - a)) <= tol) {
        mres <- materialize(f, g)
        if (mres$r_row <= tol && mres$r_col <= tol) {
          converged <- TRUE
          break
        }
      }
    }
  }

  if (!converged) {
    mres <- materialize(f, g)
    if (max(mres$r_row, mres$r_col) > tol) {
      stop(sprintf("RAS failed to converge: res=%.3e", max(mres$r_row, mres$r_col)))
    }
  }

  mat <- mres$matrix
  off_diag <- row(mat) != col(mat)
  fg <- outer(f, g, "+")
  m_off <- mat[off_diag]
  fg_off <- fg[off_diag]
  kl_terms <- rep(1.0, length(m_off))
  pos_m <- m_off > 0.0
  if (any(pos_m)) {
    kl_terms[pos_m] <- m_off[pos_m] * fg_off[pos_m] - m_off[pos_m] + 1.0
  }
  kl <- max(0.0, sum(kl_terms))

  list(
    matrix = mat,
    iterations = iters,
    active_edges = as.integer(sum(mat > edge_threshold)),
    max_row_residual = mres$r_row,
    max_col_residual = mres$r_col,
    kl_divergence = kl,
    frobenius_norm = sqrt(sum(mat * mat)),
    row_sums = mres$row_sums,
    col_sums = mres$col_sums
  )
}

# ---- 1b. Anand, Craig & von Peter (2015) Greedy Minimum-Density ------------

extreme_candidates <- function(active, vals) {
  if (length(active) == 0L) return(integer(0L))
  sub <- vals[active]
  max1 <- max(sub)
  min1 <- min(sub)
  below_max1 <- sub[sub < max1]
  above_min1 <- sub[sub > min1]
  max2 <- if (length(below_max1) > 0L) max(below_max1) else -Inf
  min2 <- if (length(above_min1) > 0L) min(above_min1) else Inf

  targets <- c(max1, max2, min1, min2)
  cands <- integer(0L)
  for (target in targets) {
    if (!is.finite(target)) next
    matches <- active[vals[active] == target]
    if (length(matches) > 0L) {
      cands <- c(cands, matches[seq_len(min(2L, length(matches)))])
    }
  }
  sort(unique(cands))
}

solve_mindens_greedy <- function(a, l, link_cost = 1.0,
                                 asset_deficit_weight = 1.0,
                                 liability_deficit_weight = 1.0,
                                 zero_tol = 1e-12) {
  n <- length(a)
  x <- matrix(0.0, nrow = n, ncol = n)
  ad <- as.numeric(a)
  ld <- as.numeric(l)
  z <- sum(a)

  active_a <- which(ad > 0.0)
  active_l <- which(ld > 0.0)

  while (length(active_a) > 0L && length(active_l) > 0L) {
    if (length(active_a) == 1L && length(active_l) == 1L && active_a[1L] == active_l[1L]) {
      break
    }
    cand_a <- extreme_candidates(active_a, ad)
    cand_l <- extreme_candidates(active_l, ld)
    best_i <- -1L
    best_j <- -1L
    best_q <- -1.0
    for (i in cand_a) {
      ai <- ad[i]
      for (j in cand_l) {
        if (i == j) next
        lj <- ld[j]
        q <- max(ai / lj, lj / ai)
        if (best_i < 0L || q > best_q) {
          best_q <- q
          best_i <- i
          best_j <- j
        }
      }
    }
    if (best_i < 0L) break

    if (ad[best_i] <= ld[best_j]) {
      delta <- ad[best_i]
      x[best_i, best_j] <- x[best_i, best_j] + delta
      ld[best_j] <- ld[best_j] - delta
      ad[best_i] <- 0.0
      if (ld[best_j] <= 1e-15 * l[best_j]) {
        ld[best_j] <- 0.0
      }
    } else {
      delta <- ld[best_j]
      x[best_i, best_j] <- x[best_i, best_j] + delta
      ad[best_i] <- ad[best_i] - delta
      ld[best_j] <- 0.0
      if (ad[best_i] <= 1e-15 * a[best_i]) {
        ad[best_i] <- 0.0
      }
    }
    if (ad[best_i] == 0.0) active_a <- active_a[active_a != best_i]
    if (ld[best_j] == 0.0) active_l <- active_l[active_l != best_j]
  }

  # Lemma 2.2 exact zero-diagonal augmenting 2-edge rewiring
  rewirings <- 0L
  if (length(active_a) == 1L && length(active_l) == 1L && active_a[1L] == active_l[1L]) {
    k <- active_a[1L]
    rem <- min(ad[k], ld[k])
    stop_eps <- 1e-15 * z
    if (rem > stop_eps) {
      idx <- which(x > 0.0, arr.ind = TRUE)
      if (nrow(idx) > 0L) {
        u <- idx[, 1L]
        v <- idx[, 2L]
        keep <- (u != k) & (v != k) & (u != v)
        if (any(keep)) {
          u <- u[keep]
          v <- v[keep]
          w <- x[cbind(u, v)]
          ord <- order(-w, u, v)
          u <- u[ord]
          v <- v[ord]
          w <- w[ord]
          for (e_idx in seq_along(u)) {
            if (rem <= stop_eps) break
            ui <- u[e_idx]
            vi <- v[e_idx]
            w_uv <- w[e_idx]
            delta <- min(rem, w_uv)
            x[ui, vi] <- if (w_uv - delta <= 1e-15 * w_uv) 0.0 else (w_uv - delta)
            x[ui, k] <- x[ui, k] + delta
            x[k, vi] <- x[k, vi] + delta
            ad[k] <- max(0.0, ad[k] - delta)
            ld[k] <- max(0.0, ld[k] - delta)
            rem <- min(ad[k], ld[k])
            rewirings <- rewirings + 1L
          }
        }
      }
    }
  }

  rs <- rowSums(x)
  cs <- colSums(x)
  err_r <- abs(a - rs)
  err_c <- abs(l - cs)
  active_edges <- as.integer(sum(x > zero_tol))
  max_edges <- n * (n - 1L)
  density <- if (max_edges > 0L) active_edges / max_edges else 0.0
  objective <- link_cost * active_edges +
    asset_deficit_weight * sum(err_r * err_r) +
    liability_deficit_weight * sum(err_c * err_c)

  list(
    matrix = x,
    active_edges = active_edges,
    density = density,
    objective_value = objective,
    max_row_residual = max(err_r),
    max_col_residual = max(err_c),
    rewirings_applied = rewirings
  )
}

# ---- 2. DebtRank (Battiston 2012 & Bardoscia 2015/2016) --------------------

compute_debtrank_oracle <- function(claims, equity, shock, variant = "linear",
                                    alpha = 1.0, tol = 1e-12, max_iter = 10000L,
                                    compute_rho = TRUE, use_sparse = FALSE) {
  n <- length(equity)
  ib_a <- rowSums(claims)
  weights <- ib_a / sum(ib_a)

  lam <- matrix(0.0, nrow = n, ncol = n)
  pos <- equity > 0.0
  if (any(pos)) {
    lam[pos, ] <- claims[pos, , drop = FALSE] / equity[pos]
  }
  diag(lam) <- 0.0

  spectral_radius <- NA_real_
  if (compute_rho) {
    eigvals <- eigen(lam, symmetric = FALSE, only.values = TRUE)$values
    spectral_radius <- max(Mod(eigvals))
  }

  h0 <- as.numeric(shock)
  h0[equity <= 0.0] <- 1.0
  h <- h0
  iters <- 0L
  residual <- 0.0

  if (variant == "battiston") {
    w_cap <- pmin(lam, 1.0)
    # 0 = Undistressed, 1 = Distressed, 2 = Inactive
    state <- integer(n)
    state[h > 0.0] <- 1L
    for (t in seq_len(max_iter)) {
      d_idx <- which(state == 1L)
      if (length(d_idx) == 0L) break
      iters <- t
      h_next <- pmin(1.0, h + as.numeric(w_cap[, d_idx, drop = FALSE] %*% h[d_idx]))
      residual <- max(abs(h_next - h))
      new_d <- (state == 0L) & (h_next > 0.0)
      state[d_idx] <- 2L
      state[new_d] <- 1L
      h <- h_next
      if (!any(state == 1L)) break
    }
  } else {
    lam_op <- if (use_sparse) Matrix::Matrix(lam, sparse = TRUE) else lam
    converged <- FALSE
    for (t in seq_len(max_iter)) {
      iters <- t
      hc <- pmin(pmax(h, 0.0), 1.0)
      if (variant == "linear") {
        p_h <- hc
      } else if (variant == "exp") {
        p_h <- hc * exp(alpha * (hc - 1.0))
        p_h[hc == 0.0] <- 0.0
        p_h[hc >= 1.0] <- 1.0
      } else {
        stop(sprintf("Unsupported DebtRank variant: %s", variant))
      }
      h_next <- pmin(pmax(h0 + as.numeric(lam_op %*% p_h), 0.0), 1.0)
      residual <- max(abs(h_next - h))
      h <- h_next
      if (residual <= tol) {
        converged <- TRUE
        break
      }
    }
    if (!converged) {
      stop(sprintf("DebtRank (%s) failed to converge: res=%.3e", variant, residual))
    }
  }

  list(
    debtrank = sum((h - h0) * weights),
    total_distress = sum(h * weights),
    total_equity_loss = sum(pmax(0.0, equity) * h),
    num_defaults = as.integer(sum(h >= (1.0 - 1e-12))),
    iterations = iters,
    residual = residual,
    spectral_radius = spectral_radius,
    final_distress = h
  )
}

# ---- 3. Eisenberg-Noe (2001) & Rogers-Veraart (2013) Clearing --------------

safe_solve <- function(mat, rhs) {
  tryCatch(
    as.numeric(solve(mat, rhs)),
    error = function(e) NULL
  )
}

eval_clearing_phi <- function(pi_t, p_bar, ext, p, alpha, beta, tie_tol) {
  inflows <- as.numeric(pi_t %*% p)
  margin <- tie_tol * p_bar
  has_liab <- p_bar > 0.0
  solvent <- (!has_liab) | (ext + inflows + margin >= p_bar)
  phi <- numeric(length(p_bar))
  solv_liab <- has_liab & solvent
  if (any(solv_liab)) phi[solv_liab] <- p_bar[solv_liab]
  def_liab <- has_liab & (!solvent)
  if (any(def_liab)) {
    phi[def_liab] <- pmin(pmax(alpha * ext[def_liab] + beta * inflows[def_liab], 0.0), p_bar[def_liab])
  }
  list(phi = phi, inflows = inflows, defaulted = !solvent)
}

solve_clearing_single <- function(pi_t, p_bar, ext, alpha, beta, equilibrium,
                                  tol = 1e-12, tie_tol = 1e-14, max_iter = 10000L) {
  n <- length(p_bar)
  margin_all <- tie_tol * p_bar
  if (equilibrium == "greatest") {
    p <- as.numeric(p_bar)
    defaulted <- logical(n)
    for (wave in seq_len(n)) {
      inflows <- as.numeric(pi_t %*% p)
      new_defs <- (p_bar > 0.0) & (!defaulted) & (ext + inflows < p_bar - margin_all)
      if (!any(new_defs)) break
      defaulted <- defaulted | new_defs
      d_idx <- which(defaulted)
      s_idx <- which(!defaulted)
      sub_pi <- pi_t[d_idx, d_idx, drop = FALSE]
      mat <- diag(nrow = length(d_idx)) - beta * sub_pi
      rhs_s <- if (length(s_idx) > 0L) {
        as.numeric(pi_t[d_idx, s_idx, drop = FALSE] %*% p_bar[s_idx])
      } else {
        numeric(length(d_idx))
      }
      rhs <- alpha * ext[d_idx] + beta * rhs_s
      q_lin <- safe_solve(mat, rhs)
      if (!is.null(q_lin) && all(is.finite(q_lin))) {
        p_d <- pmin(pmax(q_lin, 0.0), p_bar[d_idx])
      } else {
        p_d <- p[d_idx]
        for (it in seq_len(max_iter)) {
          nxt <- pmin(pmax(rhs + beta * as.numeric(sub_pi %*% p_d), 0.0), p_bar[d_idx])
          if (max(abs(nxt - p_d)) <= tol) {
            p_d <- nxt
            break
          }
          p_d <- nxt
        }
      }
      p[d_idx] <- p_d
      if (length(s_idx) > 0L) p[s_idx] <- p_bar[s_idx]
    }
  } else if (equilibrium == "least") {
    solvent <- (p_bar <= 0.0) | (ext + margin_all >= p_bar)
    p <- numeric(n)
    p[solvent] <- p_bar[solvent]
    tarski_iters <- 0L
    for (wave in seq_len(n + 1L)) {
      # Phase 1: Cheap O(N^2) upward Tarski sweeps until solvent set stabilizes (MATH_SPEC 4.3)
      tarski_converged <- FALSE
      while (tarski_iters < max_iter) {
        if (all(solvent)) {
          tarski_converged <- TRUE
          break
        }
        tarski_iters <- tarski_iters + 1L
        inflows <- as.numeric(pi_t %*% p)
        avail <- ext + inflows
        newly_solv <- (!solvent) & (avail + margin_all >= p_bar)
        solv_or_new <- solvent | newly_solv
        p_next <- pmin(pmax(alpha * ext + beta * inflows, 0.0), p_bar)
        p_next[solv_or_new] <- p_bar[solv_or_new]
        diff <- max(abs(p_next - p))
        p <- p_next
        if (any(newly_solv)) {
          solvent <- solv_or_new
          next
        }
        if (diff <= tol) {
          tarski_converged <- TRUE
        }
        break
      }
      if (tarski_converged) break

      d_idx <- which(!solvent)
      s_idx <- which(solvent)
      if (length(d_idx) == 0L) break
      # Phase 2: Exact M-matrix block solve on stabilized defaulting set
      mat <- diag(nrow = length(d_idx)) - beta * pi_t[d_idx, d_idx, drop = FALSE]
      rhs_s <- if (length(s_idx) > 0L) {
        as.numeric(pi_t[d_idx, s_idx, drop = FALSE] %*% p_bar[s_idx])
      } else {
        numeric(length(d_idx))
      }
      rhs <- alpha * ext[d_idx] + beta * rhs_s
      q_lin <- safe_solve(mat, rhs)
      slack <- tie_tol * p_bar[d_idx]
      linear_safe <- !is.null(q_lin) &&
        all(is.finite(q_lin)) &&
        all(q_lin >= -slack) &&
        all(q_lin <= p_bar[d_idx] + slack)

      if (linear_safe) {
        p[d_idx] <- pmax(p[d_idx], pmin(pmax(q_lin, 0.0), p_bar[d_idx]))
        if (length(s_idx) > 0L) p[s_idx] <- p_bar[s_idx]
        inflows <- as.numeric(pi_t %*% p)
        newly_solv <- d_idx[ext[d_idx] + inflows[d_idx] + margin_all[d_idx] >= p_bar[d_idx]]
        if (length(newly_solv) == 0L) break
        solvent[newly_solv] <- TRUE
        p[newly_solv] <- p_bar[newly_solv]
        next
      }

      expanded <- FALSE
      converged <- FALSE
      while (tarski_iters < max_iter) {
        tarski_iters <- tarski_iters + 1L
        inflows <- as.numeric(pi_t %*% p)
        avail <- ext + inflows
        newly_solv <- (!solvent) & (avail + margin_all >= p_bar)
        solv_or_new <- solvent | newly_solv
        p_next <- pmin(pmax(alpha * ext + beta * inflows, 0.0), p_bar)
        p_next[solv_or_new] <- p_bar[solv_or_new]
        diff <- max(abs(p_next - p))
        p <- p_next
        if (any(newly_solv)) {
          solvent <- solv_or_new
          expanded <- TRUE
          break
        }
        if (diff <= tol) {
          converged <- TRUE
          break
        }
      }
      if (converged) break
      if (!expanded) stop("Least clearing vector upward Tarski failed to converge")
    }
    defaulted <- (!solvent) & (p_bar > 0.0)
  } else {
    stop(sprintf("Unknown equilibrium: %s", equilibrium))
  }

  phi_res <- eval_clearing_phi(pi_t, p_bar, ext, p, alpha, beta, tie_tol)
  shortfalls <- pmax(0.0, p_bar - p)
  list(
    payments = p,
    defaulted = defaulted,
    num_total_defaults = as.integer(sum(defaulted)),
    total_shortfall = sum(shortfalls),
    external_default_cost = (1.0 - alpha) * sum(ext[defaulted]),
    interbank_default_cost = (1.0 - beta) * sum(phi_res$inflows[defaulted]),
    fixed_point_residual = max(abs(p - phi_res$phi))
  )
}

compute_clearing_oracle <- function(claims, ext, alpha = 0.85, beta = 0.85) {
  n <- nrow(claims)
  p_bar <- colSums(claims)
  inv_p_bar <- numeric(n)
  pos_p <- p_bar > 0.0
  inv_p_bar[pos_p] <- 1.0 / p_bar[pos_p]
  # Column-major: rep(inv_p_bar, each = n) scales column j by 1 / p_bar[j]
  pi_t <- claims * rep(inv_p_bar, each = n)
  diag(pi_t) <- 0.0

  en <- solve_clearing_single(pi_t, p_bar, ext, 1.0, 1.0, "greatest")
  rv_hi <- solve_clearing_single(pi_t, p_bar, ext, alpha, beta, "greatest")
  rv_lo <- solve_clearing_single(pi_t, p_bar, ext, alpha, beta, "least")
  diff_p <- abs(rv_hi$payments - rv_lo$payments)

  list(
    alpha = alpha,
    beta = beta,
    en = en,
    rv_greatest = rv_hi,
    rv_least = rv_lo,
    multiplicity_gap_l1 = sum(diff_p),
    multiplicity_gap_linf = max(diff_p),
    excess_defaults = max(0L, rv_lo$num_total_defaults - rv_hi$num_total_defaults)
  )
}

# ---- 4. Greenwood-Landier-Thesmar (2015) Fire-Sale Cascades ----------------

compute_glt_analytical <- function(total_assets, equity, weights, price_impact, shock) {
  k <- ncol(weights)
  b <- pmax(0.0, (total_assets - equity) / equity)
  e_tot <- sum(equity)
  r1 <- as.numeric(weights %*% shock)
  phi1 <- total_assets * b * r1
  big_phi1 <- as.numeric(crossprod(weights, phi1))
  f2 <- price_impact * big_phi1
  de2 <- total_assets * as.numeric(weights %*% f2)
  av <- -sum(de2) / e_tot
  iv <- -de2 / equity

  kappa <- as.numeric(weights %*% (price_impact * as.numeric(crossprod(weights, total_assets))))
  systemicness <- -(phi1 * kappa) / e_tot
  av_gradient <- -as.numeric(crossprod(weights, total_assets * b * kappa)) / e_tot

  sqrt_l <- sqrt(price_impact)
  ab <- total_assets * b
  wt_ab_w <- crossprod(weights, weights * ab)
  d_sqrt_l <- diag(sqrt_l, nrow = k)
  s_sym <- d_sqrt_l %*% wt_ab_w %*% d_sqrt_l
  rho_g <- max(0.0, max(eigen(s_sym, symmetric = TRUE, only.values = TRUE)$values))

  list(
    aggregate_vulnerability = av,
    amplification_spectral_radius = rho_g,
    systemicness_sum_error = abs(sum(systemicness) - av),
    fire_sale_returns = f2,
    av_gradient = av_gradient,
    bank_systemicness = systemicness,
    indirect_vulnerability = iv
  )
}

run_firesale_single_oracle <- function(total_assets, equity_init, weights, price_impact,
                                       shock, liquidation_rule = "proportional",
                                       max_rounds = 50L, tol = 1e-12,
                                       default_liq_frac = 1.0) {
  n <- nrow(weights)
  k <- ncol(weights)
  holdings <- weights * total_assets
  debt <- pmax(0.0, total_assets - equity_init)
  equity <- as.numeric(equity_init)
  b_target <- debt / equity_init
  e_tot <- sum(equity_init)
  active <- rep(TRUE, n)
  f_curr <- as.numeric(shock)
  pecking_order <- order(price_impact, seq_along(price_impact))

  direct_loss <- 0.0
  spillover_loss <- 0.0
  for (rnd in seq_len(max_rounds)) {
    phi_k <- numeric(k)
    round_eq_loss <- 0.0
    act_idx <- which(active)
    if (length(act_idx) > 0L) {
      h_act <- holdings[act_idx, , drop = FALSE]
      de <- as.numeric(h_act %*% f_curr)
      x_tilde <- pmax(h_act * rep(1.0 + f_curr, each = length(act_idx)), 0.0)
      illiquid <- rowSums(x_tilde)
      e_tilde <- equity[act_idx] + de

      def_local <- e_tilde <= 0.0
      if (any(def_local)) {
        def_banks <- act_idx[def_local]
        round_eq_loss <- round_eq_loss + sum(equity[def_banks])
        flows <- -default_liq_frac * x_tilde[def_local, , drop = FALSE]
        phi_k <- phi_k + colSums(flows)
        holdings[def_banks, ] <- 0.0
        equity[def_banks] <- 0.0
        debt[def_banks] <- 0.0
        active[def_banks] <- FALSE
      }

      solv_local <- !def_local
      if (any(solv_local)) {
        solv_banks <- act_idx[solv_local]
        round_eq_loss <- round_eq_loss + sum(-de[solv_local])
        xt_s <- x_tilde[solv_local, , drop = FALSE]
        ill_s <- illiquid[solv_local]
        s_i <- pmin(ill_s, pmax(0.0, debt[solv_banks] - b_target[solv_banks] * e_tilde[solv_local]))

        if (liquidation_rule == "proportional") {
          scale_s <- numeric(length(solv_banks))
          nz <- (s_i > 0.0) & (ill_s > 0.0)
          if (any(nz)) scale_s[nz] <- -s_i[nz] / ill_s[nz]
          flows <- xt_s * scale_s
          phi_k <- phi_k + colSums(flows)
          holdings[solv_banks, ] <- pmax(xt_s + flows, 0.0)
        } else if (liquidation_rule == "pecking") {
          rem <- s_i
          new_h <- xt_s
          for (c_idx in pecking_order) {
            sell <- pmin(rem, xt_s[, c_idx])
            rem <- rem - sell
            phi_k[c_idx] <- phi_k[c_idx] - sum(sell)
            new_h[, c_idx] <- pmax(0.0, xt_s[, c_idx] - sell)
          }
          holdings[solv_banks, ] <- new_h
        } else {
          stop(sprintf("Unknown liquidation_rule: %s", liquidation_rule))
        }

        debt[solv_banks] <- pmax(0.0, debt[solv_banks] - s_i)
        equity[solv_banks] <- e_tilde[solv_local]
      }
    }

    if (rnd == 1L) {
      direct_loss <- round_eq_loss
    } else {
      spillover_loss <- spillover_loss + round_eq_loss
    }

    f_next <- pmax(-1.0, price_impact * phi_k)
    if (max(abs(f_next)) <= tol) break
    f_curr <- f_next
  }

  total_loss <- direct_loss + spillover_loss
  amp <- if (abs(direct_loss) > 1e-15) spillover_loss / direct_loss else 0.0
  list(
    direct_loss = direct_loss,
    spillover_loss = spillover_loss,
    total_loss = total_loss,
    av = spillover_loss / e_tot,
    amplification = amp,
    defaults = as.integer(sum(!active)),
    final_equity = equity
  )
}

expected_shortfall_sorted <- function(sorted_vals, alpha) {
  n <- length(sorted_vals)
  n_alpha <- n * alpha
  tail_mass <- n - n_alpha
  k_floor <- floor(n_alpha)
  if (k_floor >= n) return(sorted_vals[n])
  boundary_w <- (k_floor + 1.0) - n_alpha
  total <- boundary_w * sorted_vals[k_floor + 1L]
  if (k_floor + 2L <= n) {
    total <- total + sum(sorted_vals[(k_floor + 2L):n])
  }
  total / tail_mass
}

quantile_type7_sorted <- function(sorted_vals, prob) {
  n <- length(sorted_vals)
  h <- 1.0 + (n - 1.0) * prob
  j <- floor(h)
  gam <- h - j
  (1.0 - gam) * sorted_vals[j] + gam * sorted_vals[min(j + 1L, n)]
}

run_firesale_mc_vectorized <- function(total_assets, equity_init, weights, price_impact,
                                       num_scenarios = 1000L, bootstrap_resamples = 200L,
                                       seed = 42L, max_rounds = 50L, tol = 1e-12,
                                       min_return_floor = -0.95) {
  n <- nrow(weights)
  k <- ncol(weights)
  cov_mat <- matrix(0.0003, nrow = k, ncol = k)
  diag(cov_mat) <- 0.0009
  # R's chol() returns upper-triangular U with U^T U = cov_mat, so z %*% U has Cov = cov_mat.
  chol_u <- chol(cov_mat)
  mean_vec <- rep(-0.02, k)
  df <- 5.0

  set.seed(as.integer(seed))
  z <- matrix(stats::rnorm(num_scenarios * k), nrow = num_scenarios, ncol = k)
  u <- stats::rchisq(num_scenarios, df = df)
  scale <- sqrt((df - 2.0) / df) / sqrt(u / df)
  shocks <- (z %*% chol_u) * scale + rep(mean_vec, each = num_scenarios)
  shocks <- pmax(shocks, min_return_floor)

  e_tot <- sum(equity_init)
  init_holdings <- weights * total_assets
  init_debt <- pmax(0.0, total_assets - equity_init)
  b_target <- init_debt / equity_init

  # Store holdings per asset class as S_act x N matrices so multiplying by f_curr[, j]
  # uses R's native column-major recycling with zero rep()/sweep() allocations.
  h_list <- lapply(seq_len(k), function(j) {
    matrix(init_holdings[, j], nrow = num_scenarios, ncol = n, byrow = TRUE)
  })
  debt <- matrix(init_debt, nrow = num_scenarios, ncol = n, byrow = TRUE)
  equity <- matrix(equity_init, nrow = num_scenarios, ncol = n, byrow = TRUE)
  b_mat <- matrix(b_target, nrow = num_scenarios, ncol = n, byrow = TRUE)
  active <- matrix(TRUE, nrow = num_scenarios, ncol = n)
  f_curr <- shocks
  active_scen <- seq_len(num_scenarios)
  spillover <- numeric(num_scenarios)

  for (rnd in seq_len(max_rounds)) {
    s_act <- length(active_scen)
    if (s_act == 0L) break

    de <- matrix(0.0, nrow = s_act, ncol = n)
    ill <- matrix(0.0, nrow = s_act, ncol = n)
    xt_list <- vector("list", k)

    for (j in seq_len(k)) {
      hj <- h_list[[j]]
      fj <- f_curr[, j]
      de <- de + hj * fj
      xtj <- hj * (1.0 + fj)
      if (any(fj < -1.0)) xtj[xtj < 0.0] <- 0.0
      xt_list[[j]] <- xtj
      ill <- ill + xtj
    }

    e_tilde <- equity + de
    def_mask <- active & (e_tilde <= 0.0)
    solv_mask <- active & (e_tilde > 0.0)
    has_def <- any(def_mask)

    s_i <- pmin(ill, pmax(0.0, debt - b_mat * e_tilde))
    s_factor <- matrix(0.0, nrow = s_act, ncol = n)
    nz_solv <- solv_mask & (ill > 0.0) & (s_i > 0.0)
    if (any(nz_solv)) {
      s_factor[nz_solv] <- -s_i[nz_solv] / ill[nz_solv]
    }
    if (has_def) {
      s_factor[def_mask] <- -1.0
    }

    f_next <- matrix(0.0, nrow = s_act, ncol = k)
    for (j in seq_len(k)) {
      xtj <- xt_list[[j]]
      flows_j <- xtj * s_factor
      f_next[, j] <- pmax(-1.0, rowSums(flows_j) * price_impact[j])
      new_hj <- xtj + flows_j
      if (any(new_hj < 0.0)) new_hj[new_hj < 0.0] <- 0.0
      if (has_def) new_hj[def_mask] <- 0.0
      h_list[[j]] <- new_hj
    }

    if (rnd >= 2L) {
      eq_loss_mat <- (-de) * solv_mask
      if (has_def) eq_loss_mat[def_mask] <- equity[def_mask]
      spillover[active_scen] <- spillover[active_scen] + rowSums(eq_loss_mat)
    }

    if (any(solv_mask)) {
      debt[solv_mask] <- pmax(0.0, debt[solv_mask] - s_i[solv_mask])
      equity[solv_mask] <- e_tilde[solv_mask]
    }
    if (has_def) {
      debt[def_mask] <- 0.0
      equity[def_mask] <- 0.0
      active[def_mask] <- FALSE
    }

    max_f <- abs(f_next[, 1L])
    if (k > 1L) {
      for (j in 2L:k) {
        max_f <- pmax.int(max_f, abs(f_next[, j]))
      }
    }
    keep <- max_f > tol
    if (!all(keep)) {
      keep_idx <- which(keep)
      if (length(keep_idx) == 0L) break
      active_scen <- active_scen[keep_idx]
      for (j in seq_len(k)) {
        h_list[[j]] <- h_list[[j]][keep_idx, , drop = FALSE]
      }
      debt <- debt[keep_idx, , drop = FALSE]
      equity <- equity[keep_idx, , drop = FALSE]
      b_mat <- b_mat[keep_idx, , drop = FALSE]
      active <- active[keep_idx, , drop = FALSE]
      f_curr <- f_next[keep_idx, , drop = FALSE]
    } else {
      f_curr <- f_next
    }
  }

  scenario_av <- spillover / e_tot
  sorted_av <- sort(scenario_av)
  mean_av <- mean(scenario_av)
  std_av <- stats::sd(scenario_av)
  var95 <- quantile_type7_sorted(sorted_av, 0.95)
  es95 <- expected_shortfall_sorted(sorted_av, 0.95)

  boot_mean_se <- NA_real_
  boot_var95_se <- NA_real_
  boot_es95_se <- NA_real_
  if (bootstrap_resamples >= 2L && num_scenarios >= 2L) {
    b_means <- numeric(bootstrap_resamples)
    b_var95 <- numeric(bootstrap_resamples)
    b_es95 <- numeric(bootstrap_resamples)
    for (b in seq_len(bootstrap_resamples)) {
      samp <- sort(scenario_av[sample.int(num_scenarios, size = num_scenarios, replace = TRUE)])
      b_means[b] <- mean(samp)
      b_var95[b] <- quantile_type7_sorted(samp, 0.95)
      b_es95[b] <- expected_shortfall_sorted(samp, 0.95)
    }
    boot_mean_se <- stats::sd(b_means)
    boot_var95_se <- stats::sd(b_var95)
    boot_es95_se <- stats::sd(b_es95)
  }

  list(
    mc_num_scenarios = num_scenarios,
    mc_mean_av = mean_av,
    mc_std_av = std_av,
    mc_var95_av = var95,
    mc_es95_av = es95,
    mc_bootstrap_mean_se = boot_mean_se,
    mc_bootstrap_var95_se = boot_var95_se,
    mc_bootstrap_es95_se = boot_es95_se
  )
}

# ---- Full 4-pillar pipeline ------------------------------------------------

run_pipeline_once <- function(data, alpha = 0.85, beta = 0.85,
                              scenarios = 1000L, bootstrap = 200L, seed = 42L) {
  t0 <- proc.time()[["elapsed"]]
  ras <- solve_ras_log_domain(data$ib_a, data$ib_l)
  ras_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t1 <- proc.time()[["elapsed"]]
  mindens <- solve_mindens_greedy(data$ib_a, data$ib_l)
  mindens_ms <- (proc.time()[["elapsed"]] - t1) * 1000.0

  t2 <- proc.time()[["elapsed"]]
  dr_lin <- compute_debtrank_oracle(ras$matrix, data$equity, data$shock,
                                    variant = "linear", compute_rho = TRUE)
  dr_exp <- compute_debtrank_oracle(ras$matrix, data$equity, data$shock,
                                    variant = "exp", alpha = 1.0, compute_rho = FALSE)
  dr_bat <- compute_debtrank_oracle(ras$matrix, data$equity, data$shock,
                                    variant = "battiston", compute_rho = FALSE)
  dr_md <- compute_debtrank_oracle(mindens$matrix, data$equity, data$shock,
                                   variant = "linear", compute_rho = FALSE,
                                   use_sparse = TRUE)
  debtrank_ms <- (proc.time()[["elapsed"]] - t2) * 1000.0

  t3 <- proc.time()[["elapsed"]]
  clr <- compute_clearing_oracle(ras$matrix, data$external_assets,
                                 alpha = alpha, beta = beta)
  clearing_ms <- (proc.time()[["elapsed"]] - t3) * 1000.0

  t4 <- proc.time()[["elapsed"]]
  glt <- compute_glt_analytical(data$port_assets, data$port_equity,
                                data$weights, data$price_impact, data$firesale_shock)
  fs_prop <- run_firesale_single_oracle(data$port_assets, data$port_equity,
                                        data$weights, data$price_impact,
                                        data$firesale_shock,
                                        liquidation_rule = "proportional")
  fs_peck <- run_firesale_single_oracle(data$port_assets, data$port_equity,
                                        data$weights, data$price_impact,
                                        data$firesale_shock,
                                        liquidation_rule = "pecking")
  firesale_glt_ms <- (proc.time()[["elapsed"]] - t4) * 1000.0

  t5 <- proc.time()[["elapsed"]]
  mc <- run_firesale_mc_vectorized(data$port_assets, data$port_equity,
                                   data$weights, data$price_impact,
                                   num_scenarios = scenarios,
                                   bootstrap_resamples = bootstrap,
                                   seed = seed)
  firesale_mc_ms <- (proc.time()[["elapsed"]] - t5) * 1000.0

  # EXACT same 12 keys as benchmarks/python_results.json -> key_estimates
  metrics <- list(
    ras_iterations = ras$iterations,
    ras_max_residual = max(ras$max_row_residual, ras$max_col_residual),
    mindens_active_edges = mindens$active_edges,
    debtrank_linear = dr_lin$debtrank,
    debtrank_spectral_radius = dr_lin$spectral_radius,
    clearing_rv_greatest_shortfall = clr$rv_greatest$total_shortfall,
    clearing_multiplicity_l1 = clr$multiplicity_gap_l1,
    glt_av = glt$aggregate_vulnerability,
    dynamic_proportional_av = fs_prop$av,
    mc_mean_av = mc$mc_mean_av,
    mc_var95_av = mc$mc_var95_av,
    mc_es95_av = mc$mc_es95_av
  )

  list(
    metrics = metrics,
    stage_ms = list(
      ras = ras_ms,
      mindens = mindens_ms,
      debtrank = debtrank_ms,
      clearing = clearing_ms,
      firesale_glt = firesale_glt_ms,
      firesale_mc = firesale_mc_ms
    ),
    extra = list(
      ras_kl_divergence = ras$kl_divergence,
      ras_frobenius_norm = ras$frobenius_norm,
      mindens_density = mindens$density,
      mindens_rewirings = mindens$rewirings_applied,
      debtrank_exp_alpha1 = dr_exp$debtrank,
      debtrank_battiston_2012 = dr_bat$debtrank,
      debtrank_mindens_linear = dr_md$debtrank,
      clearing_en_shortfall = clr$en$total_shortfall,
      clearing_rv_greatest_defaults = clr$rv_greatest$num_total_defaults,
      clearing_rv_least_defaults = clr$rv_least$num_total_defaults,
      glt_rho_g = glt$amplification_spectral_radius,
      glt_systemicness_sum_error = glt$systemicness_sum_error,
      dynamic_pecking_order_av = fs_peck$av,
      mc_bootstrap_mean_se = mc$mc_bootstrap_mean_se,
      mc_bootstrap_var95_se = mc$mc_bootstrap_var95_se,
      mc_bootstrap_es95_se = mc$mc_bootstrap_es95_se
    )
  )
}

format_metrics_json <- function(m, indent = "    ", close_indent = "  ") {
  json_nested_object(list(
    ras_iterations = json_int(m$ras_iterations),
    ras_max_residual = json_num(m$ras_max_residual),
    mindens_active_edges = json_int(m$mindens_active_edges),
    debtrank_linear = json_num(m$debtrank_linear),
    debtrank_spectral_radius = json_num(m$debtrank_spectral_radius),
    clearing_rv_greatest_shortfall = json_num(m$clearing_rv_greatest_shortfall),
    clearing_multiplicity_l1 = json_num(m$clearing_multiplicity_l1),
    glt_av = json_num(m$glt_av),
    dynamic_proportional_av = json_num(m$dynamic_proportional_av),
    mc_mean_av = json_num(m$mc_mean_av),
    mc_var95_av = json_num(m$mc_var95_av),
    mc_es95_av = json_num(m$mc_es95_av)
  ), indent = indent, close_indent = close_indent)
}

format_stages_json <- function(s, indent = "    ", close_indent = "  ") {
  entries <- lapply(s, json_num)
  json_nested_object(entries, indent = indent, close_indent = close_indent)
}

# ---- Main execution --------------------------------------------------------

main <- function() {
  script_dir <- get_script_dir()
  repo_root <- normalizePath(file.path(script_dir, ".."), mustWork = TRUE)
  cfg <- parse_cli_args(repo_root)

  parity_data <- load_banking_csv(cfg$parity_csv)
  scale_data <- load_banking_csv(cfg$scale_csv)

  # Cold warmup + warm runs on parity.csv (matching Rust, Python, Stata protocol)
  max_runs <- max(1L, cfg$runs)
  t_p_cold0 <- proc.time()[["elapsed"]]
  parity_out <- run_pipeline_once(
    parity_data,
    alpha = cfg$alpha,
    beta = cfg$beta,
    scenarios = cfg$scenarios,
    bootstrap = cfg$bootstrap,
    seed = cfg$seed
  )
  parity_cold_ms <- (proc.time()[["elapsed"]] - t_p_cold0) * 1000.0
  parity_runs_ms <- numeric(0L)
  parity_stage_lists <- list()
  for (r_idx in seq_len(max_runs)) {
    t_p0 <- proc.time()[["elapsed"]]
    parity_out <- run_pipeline_once(
      parity_data,
      alpha = cfg$alpha,
      beta = cfg$beta,
      scenarios = cfg$scenarios,
      bootstrap = cfg$bootstrap,
      seed = cfg$seed
    )
    parity_runs_ms <- c(parity_runs_ms, (proc.time()[["elapsed"]] - t_p0) * 1000.0)
    for (st in names(parity_out$stage_ms)) {
      parity_stage_lists[[st]] <- c(parity_stage_lists[[st]], parity_out$stage_ms[[st]])
    }
  }
  parity_ms <- stats::median(parity_runs_ms)
  parity_stage_median_ms <- lapply(parity_stage_lists, stats::median)

  # Cold warmup + up to 3 warm iterations on scale.csv (cap < 60s total)
  t_scale_start <- proc.time()[["elapsed"]]
  t_sc0 <- proc.time()[["elapsed"]]
  scale_last <- run_pipeline_once(
    scale_data,
    alpha = cfg$alpha,
    beta = cfg$beta,
    scenarios = cfg$scenarios,
    bootstrap = cfg$bootstrap,
    seed = cfg$seed
  )
  scale_cold_ms <- (proc.time()[["elapsed"]] - t_sc0) * 1000.0
  scale_runs_ms <- numeric(0L)
  scale_stage_lists <- list()

  for (r_idx in seq_len(max_runs)) {
    t_s0 <- proc.time()[["elapsed"]]
    scale_out <- run_pipeline_once(
      scale_data,
      alpha = cfg$alpha,
      beta = cfg$beta,
      scenarios = cfg$scenarios,
      bootstrap = cfg$bootstrap,
      seed = cfg$seed
    )
    run_ms <- (proc.time()[["elapsed"]] - t_s0) * 1000.0
    scale_runs_ms <- c(scale_runs_ms, run_ms)
    scale_last <- scale_out
    for (st in names(scale_out$stage_ms)) {
      scale_stage_lists[[st]] <- c(scale_stage_lists[[st]], scale_out$stage_ms[[st]])
    }
    if (r_idx == 1L && run_ms > 15000.0) {
      break
    }
    elapsed_scale_s <- proc.time()[["elapsed"]] - t_scale_start
    if (r_idx < max_runs && (elapsed_scale_s + run_ms / 1000.0) > 50.0) {
      break
    }
  }

  scale_ms_median <- stats::median(scale_runs_ms)
  scale_stage_median_ms <- lapply(scale_stage_lists, stats::median)

  json_text <- paste0(
    json_object_named(list(
      engine = json_escape("R"),
      r_version = json_escape(R.version.string),
      parity_metrics = format_metrics_json(parity_out$metrics),
      parity_cold_ms = json_num(parity_cold_ms),
      parity_ms = json_num(parity_ms),
      scale_cold_ms = json_num(scale_cold_ms),
      scale_ms_median = json_num(scale_ms_median),
      scale_runs_ms = json_num_array(scale_runs_ms),
      scale_n = json_int(scale_data$n),
      parity_n = json_int(parity_data$n),
      num_scenarios = json_int(cfg$scenarios),
      bootstrap_resamples = json_int(cfg$bootstrap),
      alpha = json_num(cfg$alpha),
      beta = json_num(cfg$beta),
      seed = json_int(cfg$seed),
      parity_stage_ms = format_stages_json(parity_stage_median_ms),
      scale_stage_median_ms = format_stages_json(scale_stage_median_ms),
      scale_metrics = format_metrics_json(scale_last$metrics)
    )),
    "\n"
  )

  out_dir <- dirname(cfg$output)
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  cat(json_text, file = cfg$output)
  cat(json_text)
}

main()
