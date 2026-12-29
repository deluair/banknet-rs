# Zero-dependency R wrapper for the pure-Rust `banknet` CLI engine (`banknet-cli`).
#
# Serializes R data.frames, data.tables, or matrices with `data.table::fwrite()`
# and invokes the compiled `banknet` binary via `system2()`, returning tidy R
# lists, data.frames, and native R matrices.
#
# Dependencies:
#   - `data.table` (`data.table::fwrite` / `data.table::fread`)
#   - Uses `jsonlite::fromJSON` when available, with a built-in pure base-R
#     RFC-8259 JSON parser fallback so zero extra CRAN packages are required.
#
# Indexing convention:
#   `shock_bank` uses standard 1-based R row indexing (`1L` = first bank) and
#   is translated to 0-based indexing when calling the Rust CLI.

# ---- Binary discovery ------------------------------------------------------

banknet_find_binary <- function(binary = NULL) {
  is_win <- identical(.Platform$OS.type, "windows")
  exe_names <- if (is_win) {
    c("banknet.exe", "banknet-cli.exe", "banknet", "banknet-cli")
  } else {
    c("banknet", "banknet-cli")
  }

  is_usable_file <- function(p) {
    nzchar(p) && file.exists(p) && !dir.exists(p)
  }

  if (!is.null(binary)) {
    if (!is.character(binary) || length(binary) != 1L || !nzchar(binary)) {
      stop("`binary` must be a non-empty character path or command name.", call. = FALSE)
    }
    if (is_usable_file(binary)) {
      return(normalizePath(binary, mustWork = TRUE))
    }
    hit <- unname(Sys.which(binary))
    if (nzchar(hit)) {
      return(normalizePath(hit, mustWork = TRUE))
    }
    stop(
      sprintf("Specified banknet binary not found: '%s'. Run `cargo build --release`.", binary),
      call. = FALSE
    )
  }

  candidates <- character(0L)

  env_bin <- Sys.getenv("BANKNET_BIN", unset = "")
  if (nzchar(env_bin)) {
    candidates <- c(candidates, env_bin)
  }

  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    for (prof in c("release", "debug")) {
      candidates <- c(candidates, file.path(cargo_target, prof, exe_names))
    }
  }

  # Infer repository root if sourced via Rscript --file=... or run from repo / wrappers/r
  roots <- unique(c(
    getwd(),
    dirname(getwd()),
    dirname(dirname(getwd()))
  ))
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE))
    roots <- unique(c(dirname(dirname(script_dir)), roots))
  }

  for (root in roots) {
    for (prof in c("release", "debug")) {
      candidates <- c(candidates, file.path(root, "target", prof, exe_names))
    }
  }

  for (cand in candidates) {
    if (is_usable_file(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }

  for (nm in exe_names) {
    hit <- unname(Sys.which(nm))
    if (nzchar(hit)) {
      return(normalizePath(hit, mustWork = TRUE))
    }
  }

  stop(
    "Could not locate the compiled `banknet` binary (`banknet-cli`). ",
    "Build with `cargo build --release` or set Sys.setenv(BANKNET_BIN = '/path/to/banknet').",
    call. = FALSE
  )
}

# ---- Zero-dependency RFC-8259 JSON parser (base-R fallback) ----------------

.banknet_unescape_json_string <- function(tok) {
  inner <- substr(tok, 2L, nchar(tok) - 1L)
  if (!grepl("\\", inner, fixed = TRUE)) {
    return(inner)
  }
  chars <- strsplit(inner, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  out <- character(n)
  k <- 0L
  i <- 1L
  while (i <= n) {
    ch <- chars[i]
    if (ch == "\\" && i < n) {
      nxt <- chars[i + 1L]
      k <- k + 1L
      if (nxt == "\"") {
        out[k] <- "\""
        i <- i + 2L
      } else if (nxt == "\\") {
        out[k] <- "\\"
        i <- i + 2L
      } else if (nxt == "/") {
        out[k] <- "/"
        i <- i + 2L
      } else if (nxt == "n") {
        out[k] <- "\n"
        i <- i + 2L
      } else if (nxt == "r") {
        out[k] <- "\r"
        i <- i + 2L
      } else if (nxt == "t") {
        out[k] <- "\t"
        i <- i + 2L
      } else if (nxt == "b") {
        out[k] <- "\b"
        i <- i + 2L
      } else if (nxt == "f") {
        out[k] <- "\f"
        i <- i + 2L
      } else if (nxt == "u" && i + 5L <= n) {
        hex <- paste(chars[(i + 2L):(i + 5L)], collapse = "")
        code <- suppressWarnings(strtoi(hex, base = 16L))
        out[k] <- if (!is.na(code)) intToUtf8(code) else ""
        i <- i + 6L
      } else {
        out[k] <- nxt
        i <- i + 2L
      }
    } else {
      k <- k + 1L
      out[k] <- ch
      i <- i + 1L
    }
  }
  paste(out[seq_len(k)], collapse = "")
}

.banknet_parse_json_base <- function(text) {
  pattern <- paste0(
    "\"(?:\\\\.|[^\"\\\\])*\"|",
    "-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|",
    "\\btrue\\b|\\bfalse\\b|\\bnull\\b|",
    "[\\{\\}\\[\\]:,]"
  )
  m <- gregexpr(pattern, text, perl = TRUE)
  tokens <- regmatches(text, m)[[1L]]
  n_tok <- length(tokens)
  if (n_tok == 0L) {
    stop("Empty JSON output from banknet binary.", call. = FALSE)
  }

  state <- new.env(parent = emptyenv())
  state$pos <- 1L

  parse_value <- function() {
    if (state$pos > n_tok) {
      stop("Unexpected end of JSON stream.", call. = FALSE)
    }
    tok <- tokens[state$pos]
    if (tok == "{") {
      return(parse_object())
    }
    if (tok == "[") {
      return(parse_array())
    }
    state$pos <- state$pos + 1L
    if (substr(tok, 1L, 1L) == "\"") {
      return(.banknet_unescape_json_string(tok))
    }
    if (tok == "true") {
      return(TRUE)
    }
    if (tok == "false") {
      return(FALSE)
    }
    if (tok == "null") {
      return(NULL)
    }
    as.numeric(tok)
  }

  parse_object <- function() {
    state$pos <- state$pos + 1L # consume '{'
    res <- list()
    if (state$pos <= n_tok && tokens[state$pos] == "}") {
      state$pos <- state$pos + 1L
      return(res)
    }
    repeat {
      key_tok <- tokens[state$pos]
      if (substr(key_tok, 1L, 1L) != "\"") {
        stop(sprintf("Expected JSON string key, got '%s'.", key_tok), call. = FALSE)
      }
      key <- .banknet_unescape_json_string(key_tok)
      state$pos <- state$pos + 1L
      if (tokens[state$pos] != ":") {
        stop(sprintf("Expected ':' after key '%s'.", key), call. = FALSE)
      }
      state$pos <- state$pos + 1L
      val <- parse_value()
      res[key] <- list(val)
      sep <- tokens[state$pos]
      if (sep == "}") {
        state$pos <- state$pos + 1L
        break
      }
      if (sep != ",") {
        stop(sprintf("Expected ',' or '}' in JSON object, got '%s'.", sep), call. = FALSE)
      }
      state$pos <- state$pos + 1L
    }
    res
  }

  parse_array <- function() {
    state$pos <- state$pos + 1L # consume '['
    if (state$pos <= n_tok && tokens[state$pos] == "]") {
      state$pos <- state$pos + 1L
      return(numeric(0L))
    }

    # Fast vectorized path for flat primitive arrays (numeric / logical / string)
    start <- state$pos
    j <- start
    is_flat <- TRUE
    while (j <= n_tok && tokens[j] != "]") {
      if (tokens[j] == "{" || tokens[j] == "[") {
        is_flat <- FALSE
        break
      }
      j <- j + 1L
    }
    if (is_flat && j <= n_tok && tokens[j] == "]") {
      elems <- tokens[seq.int(start, j - 1L, by = 2L)]
      state$pos <- j + 1L
      if (all(elems == "true" | elems == "false")) {
        return(elems == "true")
      }
      if (all(substr(elems, 1L, 1L) == "\"")) {
        return(vapply(elems, .banknet_unescape_json_string, character(1L), USE.NAMES = FALSE))
      }
      if (all(elems == "null")) {
        return(rep(NA_real_, length(elems)))
      }
      if (!any(substr(elems, 1L, 1L) == "\"") && !any(elems == "true" | elems == "false")) {
        out <- rep(NA_real_, length(elems))
        non_null <- elems != "null"
        out[non_null] <- as.numeric(elems[non_null])
        return(out)
      }
      # Fall through to general heterogeneous array path
      state$pos <- start
    }

    cap <- 16L
    items <- vector("list", cap)
    idx <- 0L
    repeat {
      idx <- idx + 1L
      if (idx > cap) {
        cap <- cap * 2L
        length(items) <- cap
      }
      items[idx] <- list(parse_value())
      sep <- tokens[state$pos]
      if (sep == "]") {
        state$pos <- state$pos + 1L
        break
      }
      if (sep != ",") {
        stop(sprintf("Expected ',' or ']' in JSON array, got '%s'.", sep), call. = FALSE)
      }
      state$pos <- state$pos + 1L
    }
    items[seq_len(idx)]
  }

  parse_value()
}

.banknet_read_json <- function(path) {
  txt <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(txt, simplifyVector = TRUE))
  }
  .banknet_parse_json_base(txt)
}

# ---- Internal CSV marshaling & CLI runner ----------------------------------

.banknet_require_datatable <- function() {
  if (!requireNamespace("data.table", quietly = TRUE)) {
    stop(
      "Package `data.table` is required for fast CSV serialization (`data.table::fwrite`).",
      call. = FALSE
    )
  }
}

.banknet_run_cli <- function(args, binary = NULL) {
  exe <- banknet_find_binary(binary)
  out <- suppressWarnings(system2(exe, args = args, stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    msg <- paste(out, collapse = "\n")
    stop(sprintf("banknet exited with status %d:\n%s", status, msg), call. = FALSE)
  }
  invisible(out)
}

.banknet_write_input <- function(data, tmp_csv) {
  if (is.character(data) && length(data) == 1L) {
    if (!file.exists(data)) {
      stop(sprintf("Input CSV file not found: '%s'.", data), call. = FALSE)
    }
    return(list(path = normalizePath(data, mustWork = TRUE), nrows = NULL, bank_ids = NULL))
  }

  .banknet_require_datatable()

  if (is.matrix(data)) {
    if (!is.numeric(data) || nrow(data) != ncol(data) || nrow(data) < 2L) {
      stop("Claims matrix must be a square numeric matrix with N >= 2.", call. = FALSE)
    }
    if (any(!is.finite(data))) {
      stop("Claims matrix contains non-finite values.", call. = FALSE)
    }
    data.table::fwrite(as.data.frame(data), file = tmp_csv, col.names = FALSE, na = "")
    return(list(path = tmp_csv, nrows = nrow(data), bank_ids = rownames(data)))
  }

  if (is.data.frame(data)) {
    if (nrow(data) < 2L) {
      stop("Input data.frame requires at least 2 bank rows.", call. = FALSE)
    }
    data.table::fwrite(data, file = tmp_csv, col.names = TRUE, na = "")
    id_col <- intersect(c("bank_id", "id", "idrssd", "bank", "name"), names(data))
    ids <- if (length(id_col) > 0L) as.character(data[[id_col[1L]]]) else NULL
    return(list(path = tmp_csv, nrows = nrow(data), bank_ids = ids))
  }

  stop("`data` must be a data.frame/data.table, square numeric matrix, or CSV file path.", call. = FALSE)
}

.banknet_flatten_summary <- function(parsed) {
  pillars <- c("ras", "mindens", "debtrank", "clearing", "firesale")
  p_col <- character(0L)
  m_col <- character(0L)
  v_col <- numeric(0L)
  for (p in pillars) {
    sec <- parsed[[p]]
    if (!is.list(sec)) next
    for (nm in names(sec)) {
      val <- sec[[nm]]
      if (is.numeric(val) && length(val) == 1L) {
        p_col <- c(p_col, p)
        m_col <- c(m_col, nm)
        v_col <- c(v_col, as.numeric(val))
      }
    }
  }
  data.frame(pillar = p_col, metric = m_col, value = v_col, stringsAsFactors = FALSE)
}

.banknet_as_rowmajor_matrix <- function(flat, n) {
  if (is.null(flat) || length(flat) != n * n) {
    return(NULL)
  }
  matrix(as.numeric(flat), nrow = n, ncol = n, byrow = TRUE)
}

.banknet_write_claims_matrix <- function(claims, tmp_csv) {
  if (is.character(claims) && length(claims) == 1L) {
    if (!file.exists(claims)) {
      stop(sprintf("Claims CSV file not found: '%s'.", claims), call. = FALSE)
    }
    return(normalizePath(claims, mustWork = TRUE))
  }
  .banknet_require_datatable()
  mat <- if (is.data.frame(claims)) as.matrix(claims) else claims
  if (!is.matrix(mat) || !is.numeric(mat) || nrow(mat) != ncol(mat) || nrow(mat) < 2L) {
    stop("`claims` must be a square numeric matrix/data.frame (N >= 2) or CSV file path.", call. = FALSE)
  }
  if (any(!is.finite(mat))) {
    stop("`claims` matrix contains non-finite values.", call. = FALSE)
  }
  data.table::fwrite(as.data.frame(mat), file = tmp_csv, col.names = FALSE, na = "")
  tmp_csv
}

.banknet_fmt_num <- function(x) {
  sprintf("%.17g", as.numeric(x))
}

.banknet_fmt_uint <- function(x) {
  val <- as.numeric(x)
  if (length(val) != 1L || !is.finite(val) || val < 0 || val != floor(val)) {
    stop(sprintf("Expected non-negative integer value, got '%s'.", as.character(x)), call. = FALSE)
  }
  sprintf("%.0f", val)
}

# ---- Public R API ----------------------------------------------------------

#' Run the full 4-pillar systemic contagion pipeline (`banknet estimate` / `parity`).
#'
#' @param data A `data.frame`/`data.table` of bank balance sheets, a square numeric
#'   claims `matrix`, or a path to a CSV file (FDIC wholesale, FDIC Call Reports,
#'   BIS LBS, unified bank marginals CSV, or headerless claims matrix CSV).
#' @param scenarios Number of Student-t5 Monte Carlo fire-sale scenarios.
#' @param bootstrap Number of nonparametric bootstrap resamples for tail SEs.
#' @param alpha,beta Rogers-Veraart bankruptcy recovery parameters in `[0, 1]`.
#' @param shock_bank 1-based R row index of the initially shocked bank (default `1L`).
#' @param shock_size Initial equity shock in `[0, 1]` (default `0.50`).
#' @param seed Deterministic PRNG seed.
#' @param threads Optional worker thread count (`NULL` = all cores).
#' @param max_banks Optional bank cap (`NULL` = all rows of `data` when tabular).
#' @param date Optional reporting date filter (`"YYYY-MM-DD"` or `"YYYY-QN"`).
#' @param call_reports Optional path to companion FDIC Call Reports CSV.
#' @param include_vectors If `TRUE`, calls `banknet parity` and returns a tidy
#'   bank-level `$banks` `data.frame` plus `$ras_matrix` and `$mindens_matrix`
#'   (for `N <= 100`).
#' @param binary Optional explicit path to the `banknet` executable.
#' @return A tidy S3 list of class `"banknet_result"` with `$summary` (`data.frame`),
#'   pillar lists (`$ras`, `$mindens`, `$debtrank`, `$clearing`, `$firesale`),
#'   and optional `$stage_timings` / `$banks` `data.frame`s.
banknet_estimate <- function(
  data,
  scenarios = 1000L,
  bootstrap = 200L,
  alpha = 0.85,
  beta = 0.85,
  shock_bank = 1L,
  shock_size = 0.5,
  seed = 42L,
  threads = NULL,
  max_banks = NULL,
  date = NULL,
  call_reports = NULL,
  include_vectors = FALSE,
  binary = NULL
) {
  if (!is.numeric(shock_bank) || length(shock_bank) != 1L || shock_bank < 1L) {
    stop("`shock_bank` must be a 1-based integer bank index >= 1.", call. = FALSE)
  }

  tmp_csv <- tempfile(pattern = "banknet_in_", fileext = ".csv")
  tmp_json <- tempfile(pattern = "banknet_out_", fileext = ".json")
  on.exit(unlink(c(tmp_csv, tmp_json), force = TRUE), add = TRUE)

  marshaled <- .banknet_write_input(data, tmp_csv)
  eff_max_banks <- if (!is.null(max_banks)) as.integer(max_banks) else marshaled$nrows
  subcmd <- if (isTRUE(include_vectors)) "parity" else "estimate"

  args <- c(
    subcmd,
    "--input", marshaled$path,
    "--output", tmp_json,
    "--scenarios", .banknet_fmt_uint(scenarios),
    "--bootstrap", .banknet_fmt_uint(bootstrap),
    "--alpha", .banknet_fmt_num(alpha),
    "--beta", .banknet_fmt_num(beta),
    "--shock-bank", .banknet_fmt_uint(as.numeric(shock_bank) - 1),
    "--shock-size", .banknet_fmt_num(shock_size),
    "--seed", .banknet_fmt_uint(seed)
  )
  if (!is.null(threads)) {
    args <- c(args, "--threads", .banknet_fmt_uint(threads))
  }
  if (!is.null(eff_max_banks)) {
    args <- c(args, "--max-banks", .banknet_fmt_uint(eff_max_banks))
  }
  if (!is.null(date)) {
    args <- c(args, "--date", as.character(date))
  }
  if (!is.null(call_reports)) {
    args <- c(args, "--call-reports", normalizePath(call_reports, mustWork = TRUE))
  }

  .banknet_run_cli(args, binary = binary)
  parsed <- .banknet_read_json(tmp_json)
  n <- as.integer(parsed$num_banks)

  res <- list(
    command = parsed$command,
    version = parsed$version,
    source_format = parsed$source_format,
    num_banks = n,
    num_asset_classes = as.integer(parsed$num_asset_classes),
    elapsed_ms = as.numeric(parsed$elapsed_ms),
    summary = .banknet_flatten_summary(parsed),
    ras = parsed$ras,
    mindens = parsed$mindens,
    debtrank = parsed$debtrank,
    clearing = parsed$clearing,
    firesale = parsed$firesale
  )

  if (!is.null(parsed$stage_ms)) {
    res$stage_timings <- data.frame(
      stage = names(parsed$stage_ms),
      ms = as.numeric(unlist(parsed$stage_ms, use.names = FALSE)),
      stringsAsFactors = FALSE
    )
  }

  if (isTRUE(include_vectors)) {
    ids <- if (!is.null(marshaled$bank_ids) && length(marshaled$bank_ids) == n) {
      marshaled$bank_ids
    } else {
      sprintf("BANK_%04d", seq_len(n) - 1L)
    }
    banks_df <- data.frame(
      bank_index = seq_len(n),
      bank_id = ids,
      ras_row_sum = as.numeric(parsed$ras$row_sums),
      ras_col_sum = as.numeric(parsed$ras$col_sums),
      debtrank_linear = as.numeric(parsed$debtrank$linear_final_distress),
      debtrank_exp_alpha1 = as.numeric(parsed$debtrank$exponential_alpha1_final_distress),
      debtrank_battiston = as.numeric(parsed$debtrank$battiston_2012_final_distress),
      clearing_en_payment = as.numeric(parsed$clearing$eisenberg_noe_payments),
      clearing_rv_greatest_payment = as.numeric(parsed$clearing$rv_greatest_payments),
      clearing_rv_greatest_defaulted = as.logical(parsed$clearing$rv_greatest_defaulted),
      clearing_rv_least_payment = as.numeric(parsed$clearing$rv_least_payments),
      clearing_rv_least_defaulted = as.logical(parsed$clearing$rv_least_defaulted),
      stringsAsFactors = FALSE
    )
    if (length(parsed$firesale$glt_bank_systemicness) == n) {
      banks_df$glt_systemicness <- as.numeric(parsed$firesale$glt_bank_systemicness)
      banks_df$glt_indirect_vulnerability <- as.numeric(parsed$firesale$glt_indirect_vulnerability)
      banks_df$firesale_final_equity <- as.numeric(parsed$firesale$dynamic_proportional_final_equity)
    }
    res$banks <- banks_df
    res$ras_matrix <- .banknet_as_rowmajor_matrix(parsed$ras$matrix_flat, n)
    res$mindens_matrix <- .banknet_as_rowmajor_matrix(parsed$mindens$matrix_flat, n)
  }

  class(res) <- c("banknet_result", "list")
  res
}

#' Alias for `banknet_estimate()`.
banknet <- banknet_estimate

#' Reconstruct a zero-diagonal bilateral claims matrix (`banknet reconstruct`).
banknet_reconstruct <- function(
  assets,
  liabilities,
  bank_ids = NULL,
  method = c("ras", "mindens"),
  seed = 42L,
  refinement_steps = 0L,
  threads = NULL,
  binary = NULL
) {
  method <- match.arg(method)
  a <- as.numeric(assets)
  l <- as.numeric(liabilities)
  if (length(a) != length(l) || length(a) < 2L) {
    stop("`assets` and `liabilities` must be numeric vectors of equal length >= 2.", call. = FALSE)
  }
  if (any(!is.finite(a)) || any(!is.finite(l))) {
    stop("`assets` and `liabilities` must contain finite values.", call. = FALSE)
  }
  n <- length(a)
  ids <- if (is.null(bank_ids)) sprintf("BANK_%04d", seq_len(n) - 1L) else as.character(bank_ids)
  if (length(ids) != n) {
    stop("`bank_ids` must have the same length as `assets`.", call. = FALSE)
  }

  .banknet_require_datatable()
  tmp_csv <- tempfile(pattern = "banknet_marg_", fileext = ".csv")
  tmp_mat <- tempfile(pattern = "banknet_mat_", fileext = ".csv")
  tmp_json <- tempfile(pattern = "banknet_rec_", fileext = ".json")
  on.exit(unlink(c(tmp_csv, tmp_mat, tmp_json), force = TRUE), add = TRUE)

  data.table::fwrite(
    data.frame(bank_id = ids, assets = a, liabilities = l, stringsAsFactors = FALSE),
    file = tmp_csv,
    col.names = TRUE,
    na = ""
  )

  args <- c(
    "reconstruct",
    "--marginals", tmp_csv,
    "--method", method,
    "--seed", .banknet_fmt_uint(seed),
    "--out-matrix", tmp_mat,
    "--output", tmp_json
  )
  if (identical(method, "mindens") && refinement_steps > 0L) {
    args <- c(args, "--refinement-steps", .banknet_fmt_uint(refinement_steps))
  }
  if (!is.null(threads)) {
    args <- c(args, "--threads", .banknet_fmt_uint(threads))
  }

  .banknet_run_cli(args, binary = binary)
  parsed <- .banknet_read_json(tmp_json)
  mat <- unname(as.matrix(data.table::fread(tmp_mat, header = FALSE)))
  dimnames(mat) <- list(ids, ids)

  scalar_names <- names(parsed)[vapply(parsed, function(x) is.numeric(x) && length(x) == 1L, logical(1L))]
  summary_df <- data.frame(
    metric = scalar_names,
    value = vapply(scalar_names, function(k) as.numeric(parsed[[k]]), numeric(1L)),
    stringsAsFactors = FALSE
  )

  list(
    method = parsed$method,
    matrix = mat,
    metrics = parsed,
    summary = summary_df
  )
}

#' Compute linear or nonlinear DebtRank on a bilateral claims matrix (`banknet debtrank`).
banknet_debtrank <- function(
  claims,
  variant = c("linear", "battiston", "exp", "power", "threshold"),
  alpha = 1.0,
  shock_bank = 1L,
  shock_size = 0.5,
  threads = NULL,
  binary = NULL
) {
  variant <- match.arg(variant)
  if (!is.numeric(shock_bank) || length(shock_bank) != 1L || shock_bank < 1L) {
    stop("`shock_bank` must be a 1-based integer bank index >= 1.", call. = FALSE)
  }

  tmp_csv <- tempfile(pattern = "banknet_claims_", fileext = ".csv")
  tmp_json <- tempfile(pattern = "banknet_dr_", fileext = ".json")
  on.exit(unlink(c(tmp_csv, tmp_json), force = TRUE), add = TRUE)

  claims_path <- .banknet_write_claims_matrix(claims, tmp_csv)
  args <- c(
    "debtrank",
    "--claims", claims_path,
    "--variant", variant,
    "--alpha", .banknet_fmt_num(alpha),
    "--shock-bank", .banknet_fmt_uint(as.numeric(shock_bank) - 1),
    "--shock-size", .banknet_fmt_num(shock_size),
    "--output", tmp_json
  )
  if (!is.null(threads)) {
    args <- c(args, "--threads", .banknet_fmt_uint(threads))
  }

  .banknet_run_cli(args, binary = binary)
  parsed <- .banknet_read_json(tmp_json)
  n <- length(parsed$final_distress)
  parsed$banks <- data.frame(
    bank_index = seq_len(n),
    final_distress = as.numeric(parsed$final_distress),
    stringsAsFactors = FALSE
  )
  parsed
}

#' Compute Eisenberg-Noe / Rogers-Veraart clearing payment vectors (`banknet clearing`).
banknet_clearing <- function(
  claims,
  alpha = 0.85,
  beta = 0.85,
  bounds = TRUE,
  binary = NULL
) {
  tmp_csv <- tempfile(pattern = "banknet_claims_", fileext = ".csv")
  tmp_json <- tempfile(pattern = "banknet_clr_", fileext = ".json")
  on.exit(unlink(c(tmp_csv, tmp_json), force = TRUE), add = TRUE)

  claims_path <- .banknet_write_claims_matrix(claims, tmp_csv)
  args <- c(
    "clearing",
    "--claims", claims_path,
    "--alpha", .banknet_fmt_num(alpha),
    "--beta", .banknet_fmt_num(beta),
    "--output", tmp_json
  )
  if (isTRUE(bounds)) {
    args <- c(args, "--bounds")
  }

  .banknet_run_cli(args, binary = binary)
  parsed <- .banknet_read_json(tmp_json)
  if (isTRUE(bounds)) {
    n <- length(parsed$greatest$payments)
    parsed$banks <- data.frame(
      bank_index = seq_len(n),
      greatest_payment = as.numeric(parsed$greatest$payments),
      greatest_defaulted = as.logical(parsed$greatest$defaulted),
      least_payment = as.numeric(parsed$least$payments),
      least_defaulted = as.logical(parsed$least$defaulted),
      stringsAsFactors = FALSE
    )
  } else {
    n <- length(parsed$payments)
    parsed$banks <- data.frame(
      bank_index = seq_len(n),
      payment = as.numeric(parsed$payments),
      defaulted = as.logical(parsed$defaulted),
      stringsAsFactors = FALSE
    )
  }
  parsed
}

#' Run Greenwood-Landier-Thesmar (2015) fire-sale cascades (`banknet firesale`).
banknet_firesale <- function(
  banks = 50L,
  mode = c("glt", "single", "mc"),
  scenarios = 1000L,
  shock = -0.05,
  threads = NULL,
  seed = 42L,
  binary = NULL
) {
  mode <- match.arg(mode)
  tmp_json <- tempfile(pattern = "banknet_fs_", fileext = ".json")
  on.exit(unlink(tmp_json, force = TRUE), add = TRUE)

  args <- c(
    "firesale",
    "--demo", .banknet_fmt_uint(banks),
    "--mode", mode,
    "--shock", .banknet_fmt_num(shock),
    "--seed", .banknet_fmt_uint(seed),
    "--output", tmp_json
  )
  if (identical(mode, "mc")) {
    args <- c(args, "--scenarios", .banknet_fmt_uint(scenarios))
  }
  if (!is.null(threads)) {
    args <- c(args, "--threads", .banknet_fmt_uint(threads))
  }

  .banknet_run_cli(args, binary = binary)
  parsed <- .banknet_read_json(tmp_json)
  if (identical(mode, "glt")) {
    n <- length(parsed$bank_systemicness)
    parsed$banks <- data.frame(
      bank_index = seq_len(n),
      bank_systemicness = as.numeric(parsed$bank_systemicness),
      indirect_vulnerability = as.numeric(parsed$indirect_vulnerability),
      stringsAsFactors = FALSE
    )
  }
  parsed
}

print.banknet_result <- function(x, ...) {
  cat(sprintf(
    "banknet v%s (%s) | N = %d banks | K = %d asset classes | %.2f ms\n",
    x$version, x$source_format, x$num_banks, x$num_asset_classes, x$elapsed_ms
  ))
  if (!is.null(x$summary) && nrow(x$summary) > 0L) {
    print(utils::head(x$summary, 12L), row.names = FALSE)
    if (nrow(x$summary) > 12L) {
      cat(sprintf("... (%d total scalar metrics in $summary)\n", nrow(x$summary)))
    }
  }
  invisible(x)
}

# ---- Self-contained CLI example when invoked via `Rscript wrappers/r/banknet.R` ----

if (sys.nframe() == 0L) {
  df <- data.frame(
    bank_id = c("B0", "B1", "B2", "B3"),
    interbank_assets = c(40, 25, 15, 20),
    interbank_liabilities = c(35, 30, 20, 15),
    equity = c(12, 8, 5, 7),
    external_assets = c(30, 20, 15, 18),
    total_assets = c(70, 45, 30, 38),
    stringsAsFactors = FALSE
  )
  res <- banknet_estimate(df, scenarios = 100L, bootstrap = 40L, include_vectors = TRUE)
  print(res)
  cat("\nBank-level contagion vector table:\n")
  print(res$banks, row.names = FALSE)
}
