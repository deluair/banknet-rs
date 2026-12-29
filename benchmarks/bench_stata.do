* Independent StataNow 19.5 SE reference oracle & benchmark for banknet-rs.
*
* Implements all four methodological pillars directly from docs/MATH_SPEC.md
* using ONLY built-in Stata commands (import delimited, regress, summarize,
* correlate, qreg, timer, file) and built-in Mata (zero SSC packages):
*   1. Maximum-Entropy RAS / Sinkhorn-Knopp (log-domain + multiplicative check)
*      & Anand-Craig-von Peter (2015) Minimum-Density with Lemma 2.2 rewiring
*   2. Battiston et al. (2012) single-pass & Bardoscia et al. (2015, 2016)
*      linear/exponential cyclic DebtRank + spectral radius + Leontief check
*   3. Eisenberg-Noe (2001) & Rogers-Veraart (2013) greatest/least clearing
*      payment vectors (Modified Fictitious Default + upward Tarski blocks)
*   4. Greenwood-Landier-Thesmar (2015) analytical, dynamic (proportional +
*      liquidity pecking-order), and 1,000-scenario Student-t_5 fire-sale MC
*      with 200 nonparametric bootstrap resamples.
*
* Usage (from repository root):
*   stata-se -b -q do benchmarks/bench_stata.do
*
* Outputs: benchmarks/stata_results.json

clear all
set more off
set seed 42
timer clear
set type double

// ---------------------------------------------------------------------------
// Mata Reference Kernels
// ---------------------------------------------------------------------------
mata:
mata clear
mata set matastrict on

// ---- JSON formatting helpers ----
string scalar bn_jnum(real scalar x)
{
    string scalar s
    if (missing(x)) {
        return("null")
    }
    if (x == 0) {
        return("0")
    }
    s = strtrim(strofreal(x, "%25.17g"))
    if (substr(s, 1, 1) == ".") {
        s = "0" + s
    }
    else if (substr(s, 1, 2) == "-.") {
        s = "-0." + substr(s, 3, .)
    }
    return(s)
}

string scalar bn_jint(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    return(strtrim(strofreal(round(x), "%24.0f")))
}

string scalar bn_jstr(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    return(`"""' + out + `"""')
}

string scalar bn_jnum_list(real colvector v)
{
    string scalar s
    real scalar i
    s = "["
    for (i = 1; i <= rows(v); i++) {
        if (i > 1) s = s + ", "
        s = s + bn_jnum(v[i])
    }
    return(s + "]")
}

// ---- Numeric / vector utilities ----
real colvector bn_max0_vec(real colvector v)
{
    return((v :> 0.0) :* v)
}

real matrix bn_max0_mat(real matrix m)
{
    return((m :> 0.0) :* m)
}

real colvector bn_clamp_vec(real colvector v, real scalar lo, real scalar hi)
{
    real colvector out, idx
    out = v
    idx = selectindex(out :> hi)
    if (length(idx) > 0) out[idx] = J(length(idx), 1, hi)
    idx = selectindex(out :< lo)
    if (length(idx) > 0) out[idx] = J(length(idx), 1, lo)
    return(out)
}

real colvector bn_clamp01_vec(real colvector v)
{
    return((v :> 0.0) :* ((v :<= 1.0) :* v :+ (v :> 1.0)))
}

real scalar bn_median_vec(real colvector v)
{
    real colvector s
    real scalar n, mid
    s = sort(v, 1)
    n = rows(s)
    mid = floor(n / 2)
    if (mod(n, 2) == 1) return(s[mid + 1])
    return(0.5 * (s[mid] + s[mid + 1]))
}

real scalar bn_quantile_type7_sorted(real colvector s, real scalar q)
{
    real scalar n, h, j, g, j1, j2
    n = rows(s)
    if (n == 1) return(s[1])
    h = q * (n - 1.0)
    j = floor(h)
    g = h - j
    j1 = j + 1
    j2 = (j1 < n ? j1 + 1 : n)
    return((1.0 - g) * s[j1] + g * s[j2])
}

real scalar bn_expected_shortfall_sorted(real colvector s, real scalar alpha)
{
    real scalar n, n_alpha, tail_mass, k_floor, boundary_w, tot
    n = rows(s)
    n_alpha = n * alpha
    tail_mass = n - n_alpha
    k_floor = floor(n_alpha)
    if (k_floor >= n) return(s[n])
    boundary_w = (k_floor + 1) - n_alpha
    tot = boundary_w * s[k_floor + 1]
    if (k_floor + 2 <= n) {
        tot = tot + quadsum(s[(k_floor + 2)::n])
    }
    return(tot / tail_mass)
}

real scalar bn_logsumexp_vec(real colvector v)
{
    real scalar m
    m = max(v)
    return(m + ln(quadsum(exp(v :- m))))
}

// ---- Dataset loader from active Stata memory ----
struct BNData {
    real scalar n
    real scalar k
    real colvector ib_a
    real colvector ib_l
    real colvector equity
    real colvector external_assets
    real colvector total_assets
    real colvector port_assets
    real colvector port_equity
    real matrix weights
    real colvector price_impact
    real colvector shock
    real colvector firesale_shock
}

struct BNData scalar bn_load_from_stata()
{
    struct BNData scalar d
    real scalar n, nvars, j, k, sys_assets, base_l, has_shock
    string scalar vname
    string rowvector w_names
    real colvector ib_share, rem

    n = st_nobs()
    d.n = n
    d.ib_a = st_data(., "interbank_assets")
    d.ib_l = st_data(., "interbank_liabilities")
    d.equity = st_data(., "equity")
    d.external_assets = st_data(., "external_assets")
    d.total_assets = st_data(., "total_assets")

    nvars = st_nvar()
    w_names = J(1, 0, "")
    for (j = 1; j <= nvars; j++) {
        vname = st_varname(j)
        if (substr(vname, 1, 2) == "w_" | substr(vname, 1, 7) == "weight_") {
            w_names = (w_names, vname)
        }
    }

    if (cols(w_names) > 0) {
        k = cols(w_names)
        d.k = k
        d.weights = st_data(., w_names)
        sys_assets = max((1.0, quadsum(d.total_assets)))
        base_l = 0.05 / sys_assets
        d.price_impact = ((0::(k - 1)) :* 0.5 :+ 0.5) :* base_l
        d.port_assets = rowmax((d.total_assets, d.equity :* 1.01))
        d.port_equity = rowmax((d.equity, J(n, 1, 1e-6)))
    }
    else {
        k = 3
        d.k = 3
        d.port_equity = rowmax((d.equity, J(n, 1, 1e-6)))
        d.port_assets = rowmax((d.total_assets, d.port_equity :* 1.05))
        ib_share = bn_clamp_vec(d.ib_a :/ d.port_assets, 0.05, 0.45)
        rem = bn_max0_vec(0.95 :- ib_share)
        d.weights = (0.65 :* rem, 0.35 :* rem, ib_share)
        sys_assets = max((1.0, quadsum(d.port_assets)))
        base_l = 0.05 / sys_assets
        d.price_impact = (base_l \ 2.0 * base_l \ 3.0 * base_l)
    }

    has_shock = 0
    for (j = 1; j <= nvars; j++) {
        if (st_varname(j) == "shock") {
            has_shock = 1
            break
        }
    }
    if (has_shock) {
        d.shock = st_data(., "shock")
        if (!any(d.shock :> 0.0)) {
            d.shock = J(n, 1, 0.0)
            d.shock[1] = 0.50
        }
    }
    else {
        d.shock = J(n, 1, 0.0)
        d.shock[1] = 0.50
    }
    d.firesale_shock = J(k, 1, -0.05)
    return(d)
}

// ---- Pillar 1a: Max-Entropy RAS / Sinkhorn-Knopp ----
struct BNRasOut {
    real matrix mat
    real scalar iterations
    real scalar active_edges
    real scalar max_row_residual
    real scalar max_col_residual
    real scalar kl_divergence
    real scalar frobenius_norm
    real colvector row_sums
    real colvector col_sums
    real colvector f
    real colvector g
}

real colvector bn_lse_excluding_self(real colvector vals)
{
    real scalar n, m, total, i
    real colvector exps, out, slow_idx, sub
    n = rows(vals)
    m = max(vals)
    exps = exp(vals :- m)
    total = quadsum(exps)
    out = J(n, 1, 0.0)
    for (i = 1; i <= n; i++) {
        if (exps[i] <= 0.25 * total) {
            out[i] = m + ln(total - exps[i])
        }
        else {
            if (i == 1) {
                sub = vals[2::n]
            }
            else if (i == n) {
                sub = vals[1::(n - 1)]
            }
            else {
                sub = vals[1::(i - 1)] \ vals[(i + 1)::n]
            }
            out[i] = bn_logsumexp_vec(sub)
        }
    }
    return(out)
}

void bn_materialize_ras(
    real colvector f,
    real colvector g,
    real colvector a,
    real colvector l,
    real matrix mat,
    real scalar r_row,
    real scalar r_col
)
{
    mat = exp(J(rows(f), 1, g') :+ f)
    _diag(mat, 0.0)
    r_row = max(abs(rowsum(mat) :- a))
    r_col = max(abs(colsum(mat)' :- l))
}

struct BNRasOut scalar bn_solve_ras_log_domain(
    real colvector a,
    real colvector l,
    real scalar abs_tol,
    real scalar rel_tol,
    real scalar max_iter,
    real scalar edge_threshold
)
{
    struct BNRasOut scalar out
    real scalar n, max_marg, tol, target_tol, it, iters, converged
    real scalar r_row, r_col, max_row_est, g_mean
    real colvector f, g, ln_a, ln_l, lse_row, lse_col, lse_row1
    real matrix mat, fg, kl_mat

    n = rows(a)
    f = J(n, 1, 0.0)
    g = J(n, 1, 0.0)
    ln_a = ln(a)
    ln_l = ln(l)
    max_marg = max((max(a), max(l)))
    tol = abs_tol + rel_tol * max_marg
    target_tol = min((tol, max((0.05 * tol, 1e-14 * max_marg))))

    mat = J(n, n, 0.0)
    r_row = .
    r_col = .
    iters = 0
    converged = 0

    for (it = 1; it <= max_iter; it++) {
        iters = it
        lse_row = bn_lse_excluding_self(g)
        if (it > 1) {
            max_row_est = max(abs(exp(f :+ lse_row) :- a))
            if (max_row_est <= target_tol) {
                bn_materialize_ras(f, g, a, l, mat, r_row, r_col)
                if (r_row <= target_tol & r_col <= target_tol) {
                    iters = it - 1
                    converged = 1
                    break
                }
            }
        }
        f = ln_a :- lse_row
        lse_col = bn_lse_excluding_self(f)
        g = ln_l :- lse_col
        g_mean = quadsum(g) / n
        g = g :- g_mean
        f = f :+ g_mean
        if (it == 1) {
            lse_row1 = bn_lse_excluding_self(g)
            if (max(abs(exp(f :+ lse_row1) :- a)) <= tol) {
                bn_materialize_ras(f, g, a, l, mat, r_row, r_col)
                if (r_row <= tol & r_col <= tol) {
                    converged = 1
                    break
                }
            }
        }
    }

    if (!converged) {
        bn_materialize_ras(f, g, a, l, mat, r_row, r_col)
        if (max((r_row, r_col)) > tol) {
            errprintf("RAS failed to converge: res=%g\n", max((r_row, r_col)))
            _error(430)
        }
    }

    fg = J(n, 1, g') :+ f
    kl_mat = ((mat :> 0.0) :* (mat :* fg :- mat :+ 1.0)) :+ (mat :<= 0.0)
    _diag(kl_mat, 0.0)

    out.mat              = mat
    out.iterations       = iters
    out.active_edges     = sum(mat :> edge_threshold)
    out.max_row_residual = r_row
    out.max_col_residual = r_col
    out.kl_divergence    = max((0.0, quadsum(kl_mat)))
    out.frobenius_norm   = sqrt(quadsum(mat :* mat))
    out.row_sums         = rowsum(mat)
    out.col_sums         = colsum(mat)'
    out.f                = f
    out.g                = g
    return(out)
}

real matrix bn_solve_ras_multiplicative(
    real colvector a,
    real colvector l,
    real scalar abs_tol,
    real scalar rel_tol,
    real scalar max_iter
)
{
    real scalar n, max_marg, tol, it, g_mean
    real colvector u, v, inv_d
    real matrix P, mat

    n = rows(a)
    P = J(n, n, 1.0)
    _diag(P, 0.0)
    u = J(n, 1, 1.0)
    v = J(n, 1, 1.0)
    max_marg = max((max(a), max(l)))
    tol = abs_tol + rel_tol * max_marg

    for (it = 1; it <= max_iter; it++) {
        u = a :/ (P * v)
        v = l :/ (P' * u)
        g_mean = exp(quadsum(ln(v)) / n)
        v = v :/ g_mean
        u = u :* g_mean
        if (max(abs((u :* (P * v)) :- a)) <= 0.1 * tol) {
            mat = (u :* P) :* v'
            if (max(abs(rowsum(mat) :- a)) <= tol & max(abs(colsum(mat)' :- l)) <= tol) {
                return(mat)
            }
        }
    }
    return((u :* P) :* v')
}

// ---- Pillar 1b: Minimum-Density (Anand, Craig & von Peter 2015) ----
struct BNMinDensOut {
    real matrix mat
    real scalar active_edges
    real scalar density
    real scalar objective_value
    real scalar max_row_residual
    real scalar max_col_residual
    real scalar rewirings_applied
}

real colvector bn_extreme_candidates(real colvector active, real colvector vals)
{
    real colvector sub, below, above, targets, cands
    real scalar max1, min1, max2, min2, t_idx, target, count, k, idx

    if (rows(active) == 0) return(J(0, 1, 0))
    sub = vals[active]
    max1 = max(sub)
    min1 = min(sub)
    below = select(sub, sub :< max1)
    above = select(sub, sub :> min1)
    max2 = (rows(below) > 0 ? max(below) : .)
    min2 = (rows(above) > 0 ? min(above) : .)

    targets = (max1 \ max2 \ min1 \ min2)
    cands = J(0, 1, 0)
    for (t_idx = 1; t_idx <= 4; t_idx++) {
        target = targets[t_idx]
        if (missing(target)) continue
        count = 0
        for (k = 1; k <= rows(active); k++) {
            idx = active[k]
            if (vals[idx] == target) {
                if (!anyof(cands, idx)) {
                    cands = cands \ idx
                }
                count = count + 1
                if (count >= 2) break
            }
        }
    }
    return(sort(cands, 1))
}

struct BNMinDensOut scalar bn_solve_mindens_greedy(
    real colvector a,
    real colvector l,
    real scalar link_cost,
    real scalar alpha_w,
    real scalar delta_w,
    real scalar zero_tol
)
{
    struct BNMinDensOut scalar out
    real scalar n, z, ka, kl, i, j, ai, lj, q, best_q, best_i, best_j, delta
    real scalar rewirings, k_rem, rem, stop_eps, e_idx, u, v, w_uv, max_edges, active_edges
    real colvector ad, ld, active_a, active_l, cand_a, cand_l, err_r, err_c
    real matrix x, off_edges

    n = rows(a)
    x = J(n, n, 0.0)
    ad = a
    ld = l
    z = quadsum(a)

    active_a = selectindex(ad :> 0.0)
    active_l = selectindex(ld :> 0.0)

    while (rows(active_a) > 0 & rows(active_l) > 0) {
        if (rows(active_a) == 1 & rows(active_l) == 1) {
            if (active_a[1] == active_l[1]) break
        }
        cand_a = bn_extreme_candidates(active_a, ad)
        cand_l = bn_extreme_candidates(active_l, ld)
        best_i = 0
        best_j = 0
        best_q = -1.0
        for (ka = 1; ka <= rows(cand_a); ka++) {
            i = cand_a[ka]
            ai = ad[i]
            for (kl = 1; kl <= rows(cand_l); kl++) {
                j = cand_l[kl]
                if (i == j) continue
                lj = ld[j]
                q = max((ai / lj, lj / ai))
                if (best_i == 0 | q > best_q | (q == best_q & (i < best_i | (i == best_i & j < best_j)))) {
                    best_q = q
                    best_i = i
                    best_j = j
                }
            }
        }
        if (best_i == 0) break

        if (ad[best_i] <= ld[best_j]) {
            delta = ad[best_i]
            x[best_i, best_j] = x[best_i, best_j] + delta
            ld[best_j] = ld[best_j] - delta
            ad[best_i] = 0.0
            if (ld[best_j] <= 1e-15 * l[best_j]) ld[best_j] = 0.0
        }
        else {
            delta = ld[best_j]
            x[best_i, best_j] = x[best_i, best_j] + delta
            ad[best_i] = ad[best_i] - delta
            ld[best_j] = 0.0
            if (ad[best_i] <= 1e-15 * a[best_i]) ad[best_i] = 0.0
        }
        if (ad[best_i] == 0.0) active_a = select(active_a, active_a :!= best_i)
        if (ld[best_j] == 0.0) active_l = select(active_l, active_l :!= best_j)
    }

    rewirings = 0
    if (rows(active_a) == 1 & rows(active_l) == 1) {
        if (active_a[1] == active_l[1]) {
            k_rem = active_a[1]
            rem = min((ad[k_rem], ld[k_rem]))
            stop_eps = 1e-15 * z
            if (rem > stop_eps) {
                off_edges = J(0, 3, 0.0)
                for (u = 1; u <= n; u++) {
                    if (u == k_rem) continue
                    for (v = 1; v <= n; v++) {
                        if (v == k_rem | v == u) continue
                        w_uv = x[u, v]
                        if (w_uv > 0.0) {
                            off_edges = off_edges \ (u, v, w_uv)
                        }
                    }
                }
                if (rows(off_edges) > 0) {
                    off_edges = sort(off_edges, (-3, 1, 2))
                    for (e_idx = 1; e_idx <= rows(off_edges); e_idx++) {
                        if (rem <= stop_eps) break
                        u = off_edges[e_idx, 1]
                        v = off_edges[e_idx, 2]
                        w_uv = off_edges[e_idx, 3]
                        delta = min((rem, w_uv))
                        x[u, v] = (w_uv - delta <= 1e-15 * w_uv ? 0.0 : w_uv - delta)
                        x[u, k_rem] = x[u, k_rem] + delta
                        x[k_rem, v] = x[k_rem, v] + delta
                        ad[k_rem] = max((0.0, ad[k_rem] - delta))
                        ld[k_rem] = max((0.0, ld[k_rem] - delta))
                        rem = min((ad[k_rem], ld[k_rem]))
                        rewirings = rewirings + 1
                    }
                }
            }
        }
    }

    err_r = abs(a :- rowsum(x))
    err_c = abs(l :- colsum(x)')
    active_edges = sum(x :> zero_tol)
    max_edges = n * (n - 1)
    out.mat               = x
    out.active_edges      = active_edges
    out.density           = (max_edges > 0 ? active_edges / max_edges : 0.0)
    out.objective_value   = link_cost * active_edges + alpha_w * quadsum(err_r :* err_r) + delta_w * quadsum(err_c :* err_c)
    out.max_row_residual  = max(err_r)
    out.max_col_residual  = max(err_c)
    out.rewirings_applied = rewirings
    return(out)
}

// ---- Pillar 2: DebtRank (Battiston 2012 & Bardoscia 2015/2016) ----
struct BNDebtRankOut {
    real scalar debtrank
    real scalar total_distress
    real scalar total_equity_loss
    real scalar num_defaults
    real scalar iterations
    real scalar residual
    real scalar spectral_radius
    real scalar leontief_diff
    real colvector final_distress
}

struct BNDebtRankOut scalar bn_compute_debtrank(
    real matrix claims,
    real colvector equity,
    real colvector shock,
    string scalar variant,
    real scalar alpha,
    real scalar tol,
    real scalar max_iter,
    real scalar compute_rho
)
{
    struct BNDebtRankOut scalar out
    real scalar n, t, iters, residual, converged, i
    real colvector ib_a, weights, h0, h, h_next, p_h, state, d_idx, new_d, inv_eq
    real matrix lam, w_cap

    n = rows(claims)
    ib_a = rowsum(claims)
    weights = ib_a :/ quadsum(ib_a)

    inv_eq = (equity :> 0.0) :/ ((equity :> 0.0) :* equity :+ (equity :<= 0.0))
    lam = claims :* inv_eq
    _diag(lam, 0.0)

    out.spectral_radius = .
    if (compute_rho) {
        out.spectral_radius = max(abs(eigenvalues(lam)))
    }

    h0 = shock
    for (i = 1; i <= n; i++) {
        if (equity[i] <= 0.0) h0[i] = 1.0
    }
    h = h0
    iters = 0
    residual = 0.0

    if (variant == "battiston") {
        w_cap = ((lam :<= 1.0) :* lam) :+ (lam :> 1.0)
        // 0 = U, 1 = D, 2 = I
        state = (h :> 0.0)
        for (t = 1; t <= max_iter; t++) {
            d_idx = selectindex(state :== 1)
            if (rows(d_idx) == 0) break
            iters = t
            h_next = bn_clamp01_vec(h :+ (w_cap[, d_idx] * h[d_idx]))
            residual = max(abs(h_next :- h))
            new_d = selectindex((state :== 0) :& (h_next :> 0.0))
            state[d_idx] = J(rows(d_idx), 1, 2)
            if (rows(new_d) > 0) state[new_d] = J(rows(new_d), 1, 1)
            h = h_next
            if (!any(state :== 1)) break
        }
    }
    else {
        converged = 0
        for (t = 1; t <= max_iter; t++) {
            iters = t
            if (variant == "linear") {
                p_h = bn_clamp01_vec(h)
            }
            else if (variant == "exp") {
                p_h = bn_clamp01_vec(h)
                p_h = (p_h :> 0.0) :* ((p_h :>= 1.0) :+ (p_h :< 1.0) :* (p_h :* exp(alpha :* (p_h :- 1.0))))
            }
            else {
                errprintf("Unsupported DebtRank variant\n")
                _error(198)
            }
            h_next = bn_clamp01_vec(h0 :+ (lam * p_h))
            residual = max(abs(h_next :- h))
            h = h_next
            if (residual <= tol) {
                converged = 1
                break
            }
        }
        if (!converged) {
            errprintf("DebtRank failed to converge: res=%g\n", residual)
            _error(430)
        }
    }

    out.leontief_diff = .
    out.debtrank          = quadsum((h :- h0) :* weights)
    out.total_distress    = quadsum(h :* weights)
    out.total_equity_loss = quadsum(bn_max0_vec(equity) :* h)
    out.num_defaults      = sum(h :>= (1.0 - 1e-12))
    out.iterations        = iters
    out.residual          = residual
    out.final_distress    = h
    return(out)
}

// ---- Pillar 3: Eisenberg-Noe (2001) & Rogers-Veraart (2013) Clearing ----
struct BNClearingSingle {
    real colvector payments
    real colvector defaulted
    real scalar num_total_defaults
    real scalar total_shortfall
    real scalar external_default_cost
    real scalar interbank_default_cost
    real scalar fixed_point_residual
}

struct BNClearingOut {
    struct BNClearingSingle scalar en
    struct BNClearingSingle scalar rv_greatest
    struct BNClearingSingle scalar rv_least
    real scalar multiplicity_gap_l1
    real scalar multiplicity_gap_linf
    real scalar excess_defaults
}

real colvector bn_clamp_upper(real colvector v, real colvector upper)
{
    real colvector pos
    pos = bn_max0_vec(v)
    return((pos :<= upper) :* pos :+ (pos :> upper) :* upper)
}

real colvector bn_eval_clearing_phi(
    real matrix pi_t,
    real colvector p_bar,
    real colvector ext,
    real colvector p,
    real scalar alpha,
    real scalar beta,
    real scalar tie_tol,
    real colvector inflows
)
{
    real colvector margin, has_liab, solvent, def_pay, phi
    inflows = pi_t * p
    margin = tie_tol :* p_bar
    has_liab = p_bar :> 0.0
    solvent = (!has_liab) :| ((ext :+ inflows :+ margin) :>= p_bar)
    def_pay = bn_clamp_upper(alpha :* ext :+ beta :* inflows, p_bar)
    phi = has_liab :* ((solvent :* p_bar) :+ ((!solvent) :* def_pay))
    return(phi)
}

struct BNClearingSingle scalar bn_solve_clearing_single(
    real matrix pi_t,
    real colvector p_bar,
    real colvector ext,
    real scalar alpha,
    real scalar beta,
    string scalar equilibrium,
    real scalar tol,
    real scalar tie_tol,
    real scalar max_iter
)
{
    struct BNClearingSingle scalar out
    real scalar n, it, m_d, tarski_iters, linear_safe, expanded, converged, diff, tarski_conv
    real colvector p, defaulted, inflows, margin, new_defs, d_idx, s_idx
    real colvector rhs, p_d, nxt, solvent, margin_all, q_lin, slack, newly_solv
    real colvector avail, p_next, phi_p, def_idx, shortfalls, inf_end
    real matrix mat

    n = rows(p_bar)
    margin_all = tie_tol :* p_bar

    if (equilibrium == "greatest") {
        p = p_bar
        defaulted = J(n, 1, 0)
        for (it = 1; it <= n; it++) {
            inflows = pi_t * p
            new_defs = (p_bar :> 0.0) :& (!defaulted) :& ((ext :+ inflows) :< (p_bar :- margin_all))
            if (sum(new_defs) == 0) break
            defaulted = defaulted :| new_defs
            d_idx = selectindex(defaulted)
            s_idx = selectindex(!defaulted)
            m_d = rows(d_idx)
            mat = I(m_d) - beta :* pi_t[d_idx, d_idx]
            rhs = alpha :* ext[d_idx]
            if (rows(s_idx) > 0) {
                rhs = rhs + beta :* (pi_t[d_idx, s_idx] * p_bar[s_idx])
            }
            p_d = lusolve(mat, rhs)
            if (hasmissing(p_d)) {
                p_d = p[d_idx]
                for (tarski_iters = 1; tarski_iters <= max_iter; tarski_iters++) {
                    nxt = bn_clamp_upper(rhs + beta :* (pi_t[d_idx, d_idx] * p_d), p_bar[d_idx])
                    if (max(abs(nxt :- p_d)) <= tol) {
                        p_d = nxt
                        break
                    }
                    p_d = nxt
                }
            }
            else {
                p_d = bn_clamp_upper(p_d, p_bar[d_idx])
            }
            p[d_idx] = p_d
            if (rows(s_idx) > 0) p[s_idx] = p_bar[s_idx]
        }
    }
    else {
        solvent = (p_bar :<= 0.0) :| ((ext :+ margin_all) :>= p_bar)
        p = solvent :* p_bar
        tarski_iters = 0
        for (it = 1; it <= n + 1; it++) {
            // Phase 1: Cheap O(N^2) upward Tarski sweeps until solvent set stabilizes (MATH_SPEC 4.3)
            tarski_conv = 0
            while (tarski_iters < max_iter) {
                if (all(solvent)) {
                    tarski_conv = 1
                    break
                }
                tarski_iters = tarski_iters + 1
                inflows = pi_t * p
                avail = ext :+ inflows
                newly_solv = (!solvent) :& ((avail :+ margin_all) :>= p_bar)
                p_next = ((solvent :| newly_solv) :* p_bar) :+ ((!(solvent :| newly_solv)) :* bn_clamp_upper(alpha :* ext :+ beta :* inflows, p_bar))
                diff = max(abs(p_next :- p))
                p = p_next
                if (any(newly_solv)) {
                    solvent = solvent :| newly_solv
                    continue
                }
                if (diff <= tol) {
                    tarski_conv = 1
                }
                break
            }
            if (tarski_conv) break

            d_idx = selectindex(!solvent)
            s_idx = selectindex(solvent)
            if (rows(d_idx) == 0) break
            // Phase 2: Exact M-matrix block solve on stabilized defaulting set
            m_d = rows(d_idx)
            mat = I(m_d) - beta :* pi_t[d_idx, d_idx]
            rhs = alpha :* ext[d_idx]
            if (rows(s_idx) > 0) {
                rhs = rhs + beta :* (pi_t[d_idx, s_idx] * p_bar[s_idx])
            }
            q_lin = lusolve(mat, rhs)
            linear_safe = 0
            if (!hasmissing(q_lin)) {
                slack = tie_tol :* p_bar[d_idx]
                if (all(q_lin :>= -slack) & all(q_lin :<= (p_bar[d_idx] :+ slack))) {
                    linear_safe = 1
                }
            }
            if (linear_safe) {
                q_lin = bn_clamp_upper(q_lin, p_bar[d_idx])
                p[d_idx] = rowmax((p[d_idx], q_lin))
                if (rows(s_idx) > 0) p[s_idx] = p_bar[s_idx]
                inflows = pi_t * p
                newly_solv = select(d_idx, (ext[d_idx] :+ inflows[d_idx] :+ margin_all[d_idx]) :>= p_bar[d_idx])
                if (rows(newly_solv) == 0) break
                solvent[newly_solv] = J(rows(newly_solv), 1, 1)
                p[newly_solv] = p_bar[newly_solv]
                continue
            }

            expanded = 0
            converged = 0
            while (tarski_iters < max_iter) {
                tarski_iters = tarski_iters + 1
                inflows = pi_t * p
                avail = ext :+ inflows
                newly_solv = (!solvent) :& ((avail :+ margin_all) :>= p_bar)
                p_next = ((solvent :| newly_solv) :* p_bar) :+ ((!(solvent :| newly_solv)) :* bn_clamp_upper(alpha :* ext :+ beta :* inflows, p_bar))
                diff = max(abs(p_next :- p))
                p = p_next
                if (any(newly_solv)) {
                    solvent = solvent :| newly_solv
                    expanded = 1
                    break
                }
                if (diff <= tol) {
                    converged = 1
                    break
                }
            }
            if (converged) break
            if (!expanded) {
                errprintf("Least clearing vector upward Tarski failed to converge\n")
                _error(430)
            }
        }
        defaulted = (!solvent) :& (p_bar :> 0.0)
    }

    inf_end = J(n, 1, 0.0)
    phi_p = bn_eval_clearing_phi(pi_t, p_bar, ext, p, alpha, beta, tie_tol, inf_end)
    shortfalls = bn_max0_vec(p_bar :- p)
    def_idx = selectindex(defaulted)

    out.payments               = p
    out.defaulted              = defaulted
    out.num_total_defaults     = sum(defaulted)
    out.total_shortfall        = quadsum(shortfalls)
    out.external_default_cost  = (rows(def_idx) > 0 ? (1.0 - alpha) * quadsum(ext[def_idx]) : 0.0)
    out.interbank_default_cost = (rows(def_idx) > 0 ? (1.0 - beta) * quadsum(inf_end[def_idx]) : 0.0)
    out.fixed_point_residual   = max(abs(p :- phi_p))
    return(out)
}

struct BNClearingOut scalar bn_compute_clearing(
    real matrix claims,
    real colvector ext,
    real scalar alpha,
    real scalar beta
)
{
    struct BNClearingOut scalar out
    real colvector p_bar, inv_p_bar, diff
    real matrix pi_t

    p_bar = colsum(claims)'
    inv_p_bar = (p_bar :> 0.0) :/ ((p_bar :> 0.0) :* p_bar :+ (p_bar :<= 0.0))
    pi_t = claims :* inv_p_bar'
    _diag(pi_t, 0.0)

    out.en          = bn_solve_clearing_single(pi_t, p_bar, ext, 1.0, 1.0, "greatest", 1e-12, 1e-14, 10000)
    out.rv_greatest = bn_solve_clearing_single(pi_t, p_bar, ext, alpha, beta, "greatest", 1e-12, 1e-14, 10000)
    out.rv_least    = bn_solve_clearing_single(pi_t, p_bar, ext, alpha, beta, "least", 1e-12, 1e-14, 10000)

    diff = abs(out.rv_greatest.payments :- out.rv_least.payments)
    out.multiplicity_gap_l1   = quadsum(diff)
    out.multiplicity_gap_linf = max(diff)
    out.excess_defaults       = max((0, out.rv_least.num_total_defaults - out.rv_greatest.num_total_defaults))
    return(out)
}

// ---- Pillar 4: Greenwood-Landier-Thesmar (2015) Fire Sales + Student-t_5 MC ----
struct BNGltOut {
    real scalar av
    real scalar rho_g
    real scalar sum_err
    real colvector f2
    real colvector av_grad
    real colvector systemicness
    real colvector iv
    real colvector b
    real colvector r1
    real colvector kappa
}

struct BNGltOut scalar bn_compute_glt(
    real colvector total_assets,
    real colvector equity,
    real matrix weights,
    real colvector price_impact,
    real colvector shock
)
{
    struct BNGltOut scalar out
    real scalar e_tot
    real colvector b, r1, phi1, big_phi1, f2, de2, kappa, sqrt_l, ab
    real matrix s_sym

    b = bn_max0_vec((total_assets :- equity) :/ equity)
    e_tot = quadsum(equity)
    r1 = weights * shock
    phi1 = total_assets :* b :* r1
    big_phi1 = weights' * phi1
    f2 = price_impact :* big_phi1
    de2 = total_assets :* (weights * f2)

    kappa = weights * (price_impact :* (weights' * total_assets))
    out.av = -quadsum(de2) / e_tot
    out.iv = -de2 :/ equity
    out.systemicness = -(phi1 :* kappa) :/ e_tot
    out.av_grad = -(weights' * (total_assets :* b :* kappa)) :/ e_tot
    out.f2 = f2
    out.sum_err = abs(quadsum(out.systemicness) - out.av)
    out.b = b
    out.r1 = r1
    out.kappa = kappa

    sqrt_l = sqrt(price_impact)
    ab = total_assets :* b
    s_sym = (sqrt_l :* (weights' * (ab :* weights))) :* sqrt_l'
    out.rho_g = max((0.0, max(symeigenvalues(s_sym))))
    return(out)
}

struct BNFiresaleSingleOut {
    real scalar direct_loss
    real scalar spillover_loss
    real scalar total_loss
    real scalar av
    real scalar amplification
    real scalar defaults
    real colvector final_equity
}

struct BNFiresaleSingleOut scalar bn_run_firesale_single(
    real colvector total_assets,
    real colvector equity_init,
    real matrix weights,
    real colvector price_impact,
    real colvector shock,
    string scalar rule,
    real scalar max_rounds,
    real scalar tol,
    real scalar default_liq_frac
)
{
    struct BNFiresaleSingleOut scalar out
    real scalar n, k, e_tot, rnd, direct_loss, spillover_loss, round_eq_loss, c_idx, c
    real colvector debt, equity, b_target, active, f_curr, f_next, act_idx, de, illiquid, e_tilde
    real colvector def_local, solv_local, def_banks, solv_banks, s_i, ill_s, rem, sell, phi_k
    real colvector peck_ord
    real matrix holdings, h_act, x_tilde, flows, xt_s, new_h, ord_mat

    n = rows(weights)
    k = cols(weights)
    holdings = total_assets :* weights
    debt = bn_max0_vec(total_assets :- equity_init)
    equity = equity_init
    b_target = debt :/ equity_init
    e_tot = quadsum(equity_init)
    active = J(n, 1, 1)
    f_curr = shock

    ord_mat = sort((price_impact, (1::k)), (1, 2))
    peck_ord = ord_mat[, 2]

    direct_loss = 0.0
    spillover_loss = 0.0
    for (rnd = 1; rnd <= max_rounds; rnd++) {
        phi_k = J(k, 1, 0.0)
        round_eq_loss = 0.0
        act_idx = selectindex(active)
        if (rows(act_idx) > 0) {
            h_act = holdings[act_idx, ]
            de = h_act * f_curr
            x_tilde = bn_max0_mat(h_act :* (1.0 :+ f_curr'))
            illiquid = rowsum(x_tilde)
            e_tilde = equity[act_idx] :+ de

            def_local = selectindex(e_tilde :<= 0.0)
            if (rows(def_local) > 0) {
                def_banks = act_idx[def_local]
                round_eq_loss = round_eq_loss + quadsum(equity[def_banks])
                flows = -default_liq_frac :* x_tilde[def_local, ]
                phi_k = phi_k :+ colsum(flows)'
                holdings[def_banks, ] = J(rows(def_banks), k, 0.0)
                equity[def_banks] = J(rows(def_banks), 1, 0.0)
                debt[def_banks] = J(rows(def_banks), 1, 0.0)
                active[def_banks] = J(rows(def_banks), 1, 0)
            }

            solv_local = selectindex(e_tilde :> 0.0)
            if (rows(solv_local) > 0) {
                solv_banks = act_idx[solv_local]
                round_eq_loss = round_eq_loss + quadsum(-de[solv_local])
                xt_s = x_tilde[solv_local, ]
                ill_s = illiquid[solv_local]
                s_i = bn_max0_vec(debt[solv_banks] :- (b_target[solv_banks] :* e_tilde[solv_local]))
                s_i = (s_i :<= ill_s) :* s_i :+ (s_i :> ill_s) :* ill_s

                if (rule == "proportional") {
                    flows = -((s_i :/ ((ill_s :> 0.0) :* ill_s :+ (ill_s :<= 0.0))) :* (ill_s :> 0.0)) :* xt_s
                    phi_k = phi_k :+ colsum(flows)'
                    holdings[solv_banks, ] = bn_max0_mat(xt_s :+ flows)
                }
                else {
                    rem = s_i
                    new_h = xt_s
                    for (c_idx = 1; c_idx <= k; c_idx++) {
                        c = peck_ord[c_idx]
                        sell = (rem :<= xt_s[, c]) :* rem :+ (rem :> xt_s[, c]) :* xt_s[, c]
                        rem = rem :- sell
                        phi_k[c] = phi_k[c] - quadsum(sell)
                        new_h[, c] = bn_max0_vec(xt_s[, c] :- sell)
                    }
                    holdings[solv_banks, ] = new_h
                }

                debt[solv_banks] = bn_max0_vec(debt[solv_banks] :- s_i)
                equity[solv_banks] = e_tilde[solv_local]
            }
        }

        if (rnd == 1) {
            direct_loss = round_eq_loss
        }
        else {
            spillover_loss = spillover_loss + round_eq_loss
        }

        f_next = price_impact :* phi_k
        f_next = (f_next :>= -1.0) :* f_next :- (f_next :< -1.0)
        if (max(abs(f_next)) <= tol) break
        f_curr = f_next
    }

    out.direct_loss    = direct_loss
    out.spillover_loss = spillover_loss
    out.total_loss     = direct_loss + spillover_loss
    out.av             = spillover_loss / e_tot
    out.amplification  = (abs(direct_loss) > 1e-15 ? spillover_loss / direct_loss : 0.0)
    out.defaults       = sum(!active)
    out.final_equity   = equity
    return(out)
}

struct BNFireSaleMCOut {
    real scalar num_scenarios
    real scalar mean_av
    real scalar std_av
    real scalar var95_av
    real scalar es95_av
    real scalar boot_mean_se
    real scalar boot_var95_se
    real scalar boot_es95_se
    real colvector scenario_av
}

struct BNFireSaleMCOut scalar bn_run_firesale_mc(
    real colvector total_assets,
    real colvector equity_init,
    real matrix weights,
    real colvector price_impact,
    real scalar num_scenarios,
    real scalar bootstrap_resamples,
    real scalar max_rounds,
    real scalar tol,
    real scalar min_return_floor
)
{
    struct BNFireSaleMCOut scalar out
    real scalar n, k, df, e_tot, rnd, c, c1, c2, b, s_act
    real colvector mean_f, u, scale, spillover, running, r_idx, still
    real colvector init_debt, b_target, scenario_av, sorted_av
    real colvector b_means, b_var95, b_es95, idx, samp
    real matrix cov, chol, z, shocks, f_curr, init_holdings, H
    real matrix debt, equity, active, de, ill, e_r, d_r, act_r, f_r, e_tilde
    real matrix def_mask, solv_mask, raw_s, raw_s_pos, s_i, inv_ill, scale_solv
    real matrix hc, fc, xt_c, def_f, solv_f, new_hc, phi_k, eq_loss_mat, f_next, xt_store

    n = rows(weights)
    k = cols(weights)
    cov = J(k, k, 0.0003)
    _diag(cov, 0.0009)
    chol = cholesky(cov)
    mean_f = J(k, 1, -0.02)
    df = 5.0

    z = rnormal(num_scenarios, k, 0.0, 1.0)
    u = rchi2(num_scenarios, 1, df)
    scale = sqrt((df - 2.0) / df) :/ sqrt(u :/ df)
    shocks = J(num_scenarios, 1, mean_f') :+ ((z * chol') :* scale)
    shocks = (shocks :>= min_return_floor) :* shocks :+ (shocks :< min_return_floor) :* min_return_floor

    e_tot = quadsum(equity_init)
    init_holdings = total_assets :* weights
    init_debt = bn_max0_vec(total_assets :- equity_init)
    b_target = init_debt :/ equity_init

    // Pack holdings across K asset classes into S x (N*K) matrix (c-block = ((c-1)*n + 1)::(c*n))
    H = J(num_scenarios, n * k, 0.0)
    for (c = 1; c <= k; c++) {
        c1 = (c - 1) * n + 1
        c2 = c * n
        H[, c1::c2] = J(num_scenarios, 1, init_holdings[, c]')
    }
    debt = J(num_scenarios, 1, init_debt')
    equity = J(num_scenarios, 1, equity_init')
    active = J(num_scenarios, n, 1)
    f_curr = shocks
    running = J(num_scenarios, 1, 1)
    spillover = J(num_scenarios, 1, 0.0)

    for (rnd = 1; rnd <= max_rounds; rnd++) {
        r_idx = selectindex(running)
        s_act = rows(r_idx)
        if (s_act == 0) break

        d_r = debt[r_idx, ]
        e_r = equity[r_idx, ]
        act_r = active[r_idx, ]
        f_r = f_curr[r_idx, ]

        de = J(s_act, n, 0.0)
        ill = J(s_act, n, 0.0)
        xt_store = J(s_act, n * k, 0.0)

        for (c = 1; c <= k; c++) {
            c1 = (c - 1) * n + 1
            c2 = c * n
            hc = H[r_idx, c1::c2]
            fc = f_r[, c]
            de = de :+ (hc :* fc)
            xt_c = bn_max0_mat(hc :* (1.0 :+ fc))
            xt_store[, c1::c2] = xt_c
            ill = ill :+ xt_c
        }

        e_tilde = e_r :+ de
        def_mask = act_r :& (e_tilde :<= 0.0)
        solv_mask = act_r :& (e_tilde :> 0.0)

        raw_s = d_r :- (e_tilde :* b_target')
        raw_s_pos = bn_max0_mat(raw_s)
        s_i = solv_mask :* ((raw_s_pos :<= ill) :* raw_s_pos :+ (raw_s_pos :> ill) :* ill)
        inv_ill = (ill :> 0.0) :/ ((ill :> 0.0) :* ill :+ (ill :<= 0.0))
        scale_solv = s_i :* inv_ill

        phi_k = J(s_act, k, 0.0)
        for (c = 1; c <= k; c++) {
            c1 = (c - 1) * n + 1
            c2 = c * n
            xt_c = xt_store[, c1::c2]
            def_f = def_mask :* (-xt_c)
            solv_f = solv_mask :* (-(xt_c :* scale_solv))
            phi_k[, c] = rowsum(def_f :+ solv_f)
            new_hc = solv_mask :* bn_max0_mat(xt_c :+ solv_f)
            H[r_idx, c1::c2] = new_hc
        }

        if (rnd >= 2) {
            eq_loss_mat = (def_mask :* e_r) :+ (solv_mask :* (-de))
            spillover[r_idx] = spillover[r_idx] :+ rowsum(eq_loss_mat)
        }

        debt[r_idx, ] = solv_mask :* bn_max0_mat(d_r :- s_i)
        equity[r_idx, ] = solv_mask :* e_tilde
        active[r_idx, ] = act_r :& (!def_mask)

        f_next = phi_k :* price_impact'
        f_next = (f_next :>= -1.0) :* f_next :- (f_next :< -1.0)
        f_curr[r_idx, ] = f_next
        still = rowmax(abs(f_next)) :> tol
        running[r_idx] = still
    }

    scenario_av = spillover :/ e_tot
    sorted_av = sort(scenario_av, 1)

    out.num_scenarios = num_scenarios
    out.mean_av       = mean(scenario_av)
    out.std_av        = sqrt(variance(scenario_av))
    out.var95_av      = bn_quantile_type7_sorted(sorted_av, 0.95)
    out.es95_av       = bn_expected_shortfall_sorted(sorted_av, 0.95)
    out.scenario_av   = scenario_av

    out.boot_mean_se  = .
    out.boot_var95_se = .
    out.boot_es95_se  = .
    if (bootstrap_resamples >= 2 & num_scenarios >= 2) {
        b_means = J(bootstrap_resamples, 1, 0.0)
        b_var95 = J(bootstrap_resamples, 1, 0.0)
        b_es95  = J(bootstrap_resamples, 1, 0.0)
        for (b = 1; b <= bootstrap_resamples; b++) {
            idx = runiformint(num_scenarios, 1, 1, num_scenarios)
            samp = sort(scenario_av[idx], 1)
            b_means[b] = mean(samp)
            b_var95[b] = bn_quantile_type7_sorted(samp, 0.95)
            b_es95[b]  = bn_expected_shortfall_sorted(samp, 0.95)
        }
        out.boot_mean_se  = sqrt(variance(b_means))
        out.boot_var95_se = sqrt(variance(b_var95))
        out.boot_es95_se  = sqrt(variance(b_es95))
    }
    return(out)
}

// ---- Full 4-pillar pipeline runner (using timers 11..16) ----
struct BNPipelineOut {
    real scalar n
    real scalar k
    real scalar total_ms
    real scalar ras_ms
    real scalar mindens_ms
    real scalar debtrank_ms
    real scalar clearing_ms
    real scalar glt_ms
    real scalar mc_ms
    struct BNRasOut scalar ras
    real scalar ras_mul_diff
    struct BNMinDensOut scalar mindens
    struct BNDebtRankOut scalar dr_lin
    struct BNDebtRankOut scalar dr_exp
    struct BNDebtRankOut scalar dr_bat
    struct BNDebtRankOut scalar dr_md
    struct BNClearingOut scalar clr
    struct BNGltOut scalar glt
    struct BNFiresaleSingleOut scalar fs_prop
    struct BNFiresaleSingleOut scalar fs_peck
    struct BNFireSaleMCOut scalar mc
}

struct BNPipelineOut scalar bn_run_pipeline(
    struct BNData scalar d,
    real scalar alpha,
    real scalar beta,
    real scalar scenarios,
    real scalar bootstrap,
    real scalar check_mul_ras
)
{
    struct BNPipelineOut scalar out
    real matrix ras_mul, lam_chk
    real colvector inv_eq_chk, h_chk, u_chk, sat_chk, rhs_chk, h_leo_chk, h0_chk

    out.n = d.n
    out.k = d.k

    timer_clear(19)
    timer_on(19)

    timer_clear(11)
    timer_on(11)
    out.ras = bn_solve_ras_log_domain(d.ib_a, d.ib_l, 1e-12, 1e-12, 10000, 1e-15)
    timer_off(11)
    out.ras_ms = timer_value(11)[1] * 1000.0

    timer_clear(12)
    timer_on(12)
    out.mindens = bn_solve_mindens_greedy(d.ib_a, d.ib_l, 1.0, 1.0, 1.0, 1e-12)
    timer_off(12)
    out.mindens_ms = timer_value(12)[1] * 1000.0

    timer_clear(13)
    timer_on(13)
    out.dr_lin = bn_compute_debtrank(out.ras.mat, d.equity, d.shock, "linear", 1.0, 1e-12, 10000, 1)
    out.dr_exp = bn_compute_debtrank(out.ras.mat, d.equity, d.shock, "exp", 1.0, 1e-12, 10000, 0)
    out.dr_bat = bn_compute_debtrank(out.ras.mat, d.equity, d.shock, "battiston", 1.0, 1e-12, 10000, 0)
    out.dr_md  = bn_compute_debtrank(out.mindens.mat, d.equity, d.shock, "linear", 1.0, 1e-12, 10000, 0)
    timer_off(13)
    out.debtrank_ms = timer_value(13)[1] * 1000.0

    timer_clear(14)
    timer_on(14)
    out.clr = bn_compute_clearing(out.ras.mat, d.external_assets, alpha, beta)
    timer_off(14)
    out.clearing_ms = timer_value(14)[1] * 1000.0

    timer_clear(15)
    timer_on(15)
    out.glt     = bn_compute_glt(d.port_assets, d.port_equity, d.weights, d.price_impact, d.firesale_shock)
    out.fs_prop = bn_run_firesale_single(d.port_assets, d.port_equity, d.weights, d.price_impact, d.firesale_shock, "proportional", 50, 1e-12, 1.0)
    out.fs_peck = bn_run_firesale_single(d.port_assets, d.port_equity, d.weights, d.price_impact, d.firesale_shock, "pecking", 50, 1e-12, 1.0)
    timer_off(15)
    out.glt_ms = timer_value(15)[1] * 1000.0

    timer_clear(16)
    timer_on(16)
    out.mc = bn_run_firesale_mc(d.port_assets, d.port_equity, d.weights, d.price_impact, scenarios, bootstrap, 50, 1e-12, -0.95)
    timer_off(16)
    out.mc_ms = timer_value(16)[1] * 1000.0

    timer_off(19)
    out.total_ms = timer_value(19)[1] * 1000.0

    out.ras_mul_diff = .
    if (check_mul_ras & d.n <= 200) {
        ras_mul = bn_solve_ras_multiplicative(d.ib_a, d.ib_l, 1e-12, 1e-12, 10000)
        out.ras_mul_diff = max(abs(out.ras.mat :- ras_mul))
        // Post-timing partitioned Leontief fixed-point identity check (outside debtrank timer)
        inv_eq_chk = (d.equity :> 0.0) :/ ((d.equity :> 0.0) :* d.equity :+ (d.equity :<= 0.0))
        lam_chk = out.ras.mat :* inv_eq_chk
        _diag(lam_chk, 0.0)
        h_chk = out.dr_lin.final_distress
        h0_chk = d.shock
        u_chk = selectindex(h_chk :< (1.0 - 1e-12))
        sat_chk = selectindex(h_chk :>= (1.0 - 1e-12))
        if (rows(u_chk) > 0) {
            rhs_chk = h0_chk[u_chk]
            if (rows(sat_chk) > 0) {
                rhs_chk = rhs_chk + rowsum(lam_chk[u_chk, sat_chk])
            }
            h_leo_chk = lusolve(I(rows(u_chk)) - lam_chk[u_chk, u_chk], rhs_chk)
            if (!hasmissing(h_leo_chk)) {
                out.dr_lin.leontief_diff = max(abs(h_leo_chk :- h_chk[u_chk]))
            }
        }
    }
    return(out)
}

void bn_export_summary_globals(
    string scalar prefix,
    string scalar input_path,
    real scalar load_ms,
    real scalar cold_ms,
    real colvector warm_tot,
    real colvector ras_v,
    real colvector md_v,
    real colvector dr_v,
    real colvector clr_v,
    real colvector glt_v,
    real colvector mc_v,
    struct BNPipelineOut scalar last
)
{
    st_global(prefix + "_input", bn_jstr(input_path))
    st_global(prefix + "_n", bn_jint(last.n))
    st_global(prefix + "_k", bn_jint(last.k))
    st_global(prefix + "_scenarios", bn_jint(last.mc.num_scenarios))
    st_global(prefix + "_runs", bn_jint(rows(warm_tot)))
    st_global(prefix + "_load_ms", bn_jnum(load_ms))
    st_global(prefix + "_cold_ms", bn_jnum(cold_ms))
    st_global(prefix + "_med_ms", bn_jnum(bn_median_vec(warm_tot)))
    st_global(prefix + "_min_ms", bn_jnum(min(warm_tot)))
    st_global(prefix + "_max_ms", bn_jnum(max(warm_tot)))
    st_global(prefix + "_warm_json", bn_jnum_list(warm_tot))

    st_global(prefix + "_st_ras", bn_jnum(bn_median_vec(ras_v)))
    st_global(prefix + "_st_md", bn_jnum(bn_median_vec(md_v)))
    st_global(prefix + "_st_dr", bn_jnum(bn_median_vec(dr_v)))
    st_global(prefix + "_st_clr", bn_jnum(bn_median_vec(clr_v)))
    st_global(prefix + "_st_glt", bn_jnum(bn_median_vec(glt_v)))
    st_global(prefix + "_st_mc", bn_jnum(bn_median_vec(mc_v)))

    // Key estimates matching python_results.json key_estimates
    st_global(prefix + "_ras_iter", bn_jint(last.ras.iterations))
    st_global(prefix + "_ras_res", bn_jnum(max((last.ras.max_row_residual, last.ras.max_col_residual))))
    st_global(prefix + "_md_edges", bn_jint(last.mindens.active_edges))
    st_global(prefix + "_dr_lin", bn_jnum(last.dr_lin.debtrank))
    st_global(prefix + "_dr_rho", bn_jnum(last.dr_lin.spectral_radius))
    st_global(prefix + "_clr_short", bn_jnum(last.clr.rv_greatest.total_shortfall))
    st_global(prefix + "_clr_l1", bn_jnum(last.clr.multiplicity_gap_l1))
    st_global(prefix + "_glt_av", bn_jnum(last.glt.av))
    st_global(prefix + "_dyn_av", bn_jnum(last.fs_prop.av))
    st_global(prefix + "_mc_mean", bn_jnum(last.mc.mean_av))
    st_global(prefix + "_mc_var95", bn_jnum(last.mc.var95_av))
    st_global(prefix + "_mc_es95", bn_jnum(last.mc.es95_av))

    // Granular full-parity fields
    st_global(prefix + "_ras_edges", bn_jint(last.ras.active_edges))
    st_global(prefix + "_ras_kl", bn_jnum(last.ras.kl_divergence))
    st_global(prefix + "_ras_frob", bn_jnum(last.ras.frobenius_norm))
    st_global(prefix + "_ras_mul_diff", bn_jnum(last.ras_mul_diff))
    st_global(prefix + "_md_dens", bn_jnum(last.mindens.density))
    st_global(prefix + "_md_obj", bn_jnum(last.mindens.objective_value))
    st_global(prefix + "_md_rewire", bn_jint(last.mindens.rewirings_applied))
    st_global(prefix + "_dr_tot", bn_jnum(last.dr_lin.total_distress))
    st_global(prefix + "_dr_eqloss", bn_jnum(last.dr_lin.total_equity_loss))
    st_global(prefix + "_dr_defs", bn_jint(last.dr_lin.num_defaults))
    st_global(prefix + "_dr_leo_diff", bn_jnum(last.dr_lin.leontief_diff))
    st_global(prefix + "_dr_exp", bn_jnum(last.dr_exp.debtrank))
    st_global(prefix + "_dr_bat", bn_jnum(last.dr_bat.debtrank))
    st_global(prefix + "_dr_md", bn_jnum(last.dr_md.debtrank))
    st_global(prefix + "_en_short", bn_jnum(last.clr.en.total_shortfall))
    st_global(prefix + "_en_defs", bn_jint(last.clr.en.num_total_defaults))
    st_global(prefix + "_en_res", bn_jnum(last.clr.en.fixed_point_residual))
    st_global(prefix + "_rv_hi_defs", bn_jint(last.clr.rv_greatest.num_total_defaults))
    st_global(prefix + "_rv_hi_extc", bn_jnum(last.clr.rv_greatest.external_default_cost))
    st_global(prefix + "_rv_hi_ibc", bn_jnum(last.clr.rv_greatest.interbank_default_cost))
    st_global(prefix + "_rv_hi_res", bn_jnum(last.clr.rv_greatest.fixed_point_residual))
    st_global(prefix + "_rv_lo_short", bn_jnum(last.clr.rv_least.total_shortfall))
    st_global(prefix + "_rv_lo_defs", bn_jint(last.clr.rv_least.num_total_defaults))
    st_global(prefix + "_rv_lo_res", bn_jnum(last.clr.rv_least.fixed_point_residual))
    st_global(prefix + "_glt_rho", bn_jnum(last.glt.rho_g))
    st_global(prefix + "_glt_sum_err", bn_jnum(last.glt.sum_err))
    st_global(prefix + "_dyn_dir_loss", bn_jnum(last.fs_prop.direct_loss))
    st_global(prefix + "_dyn_sp_loss", bn_jnum(last.fs_prop.spillover_loss))
    st_global(prefix + "_dyn_tot_loss", bn_jnum(last.fs_prop.total_loss))
    st_global(prefix + "_dyn_amp", bn_jnum(last.fs_prop.amplification))
    st_global(prefix + "_dyn_defs", bn_jint(last.fs_prop.defaults))
    st_global(prefix + "_peck_av", bn_jnum(last.fs_peck.av))
    st_global(prefix + "_peck_sp_loss", bn_jnum(last.fs_peck.spillover_loss))
    st_global(prefix + "_mc_std", bn_jnum(last.mc.std_av))
    st_global(prefix + "_mc_bmean_se", bn_jnum(last.mc.boot_mean_se))
    st_global(prefix + "_mc_bvar_se", bn_jnum(last.mc.boot_var95_se))
    st_global(prefix + "_mc_bes_se", bn_jnum(last.mc.boot_es95_se))
}

struct BNPipelineOut scalar bn_run_warm_suite(
    struct BNData scalar d,
    string scalar prefix,
    string scalar input_path,
    real scalar load_ms,
    real scalar cold_ms,
    struct BNPipelineOut scalar cold_out,
    real scalar alpha,
    real scalar beta,
    real scalar scenarios,
    real scalar bootstrap,
    real scalar runs,
    real scalar max_total_ms
)
{
    struct BNPipelineOut scalar last
    real scalar r, elapsed_ms
    real colvector warm_tot, ras_v, md_v, dr_v, clr_v, glt_v, mc_v
    string scalar note

    warm_tot = J(0, 1, 0.0)
    ras_v    = J(0, 1, 0.0)
    md_v     = J(0, 1, 0.0)
    dr_v     = J(0, 1, 0.0)
    clr_v    = J(0, 1, 0.0)
    glt_v    = J(0, 1, 0.0)
    mc_v     = J(0, 1, 0.0)
    last     = cold_out
    elapsed_ms = cold_ms
    note = ""

    for (r = 1; r <= runs; r++) {
        if (r > 1 & max_total_ms > 0 & (elapsed_ms + cold_ms > max_total_ms)) {
            note = sprintf("Capped warm runs to %g of %g (all %g banks and %g MC scenarios run) to stay within 60s timeout", r - 1, runs, d.n, scenarios)
            break
        }
        last = bn_run_pipeline(d, alpha, beta, scenarios, bootstrap, 0)
        warm_tot = warm_tot \ last.total_ms
        ras_v    = ras_v    \ last.ras_ms
        md_v     = md_v     \ last.mindens_ms
        dr_v     = dr_v     \ last.debtrank_ms
        clr_v    = clr_v    \ last.clearing_ms
        glt_v    = glt_v    \ last.glt_ms
        mc_v     = mc_v     \ last.mc_ms
        elapsed_ms = elapsed_ms + last.total_ms
    }

    last.ras_mul_diff = cold_out.ras_mul_diff
    last.dr_lin.leontief_diff = cold_out.dr_lin.leontief_diff
    bn_export_summary_globals(prefix, input_path, load_ms, cold_ms, warm_tot, ras_v, md_v, dr_v, clr_v, glt_v, mc_v, last)
    st_local("bn_scale_note", note)
    return(last)
}

void bn_push_glt_check_vars(struct BNPipelineOut scalar out, struct BNData scalar d)
{
    real scalar e_tot
    real colvector driver, dyn_iv
    e_tot = quadsum(d.port_equity)
    driver = -(d.port_assets :* out.glt.b :* out.glt.r1 :* out.glt.kappa) :/ e_tot
    dyn_iv = (d.port_equity :- out.fs_prop.final_equity) :/ d.port_equity
    (void) st_addvar("double", "_bn_glt_si")
    (void) st_addvar("double", "_bn_glt_driver")
    (void) st_addvar("double", "_bn_glt_iv")
    (void) st_addvar("double", "_bn_dyn_iv")
    st_store(., "_bn_glt_si", out.glt.systemicness)
    st_store(., "_bn_glt_driver", driver)
    st_store(., "_bn_glt_iv", out.glt.iv)
    st_store(., "_bn_dyn_iv", dyn_iv)
}

void bn_push_mc_check_var(struct BNPipelineOut scalar out)
{
    (void) st_addobs(rows(out.mc.scenario_av))
    (void) st_addvar("double", "_bn_mc_av")
    st_store(., "_bn_mc_av", out.mc.scenario_av)
}

end

// ---------------------------------------------------------------------------
// 1. Parity Run on benchmarks/data/parity.csv (Timer 1)
// ---------------------------------------------------------------------------
local alpha = 0.85
local beta  = 0.85
local scenarios = 1000
local bootstrap = 200
local runs = 3

timer clear 1
timer clear 3
timer on 1
timer on 3
import delimited using "benchmarks/data/parity.csv", clear
timer off 3

mata:
p_data = bn_load_from_stata()
p_cold = bn_run_pipeline(p_data, `alpha', `beta', `scenarios', `bootstrap', 1)
end
timer off 1

quietly timer list 1
local p_cold_ms = r(t1) * 1000.0
quietly timer list 3
local p_load_ms = r(t3) * 1000.0

mata:
p_last = bn_run_warm_suite(p_data, "BN_p", "benchmarks/data/parity.csv", `p_load_ms', `p_cold_ms', p_cold, `alpha', `beta', `scenarios', `bootstrap', `runs', 0)
end

// Independent built-in Stata cross-checks on parity.csv (outside timed pipeline)
preserve
mata: bn_push_glt_check_vars(p_last, p_data)
quietly regress _bn_glt_si _bn_glt_driver
local st_glt_slope = _b[_bn_glt_driver]
local st_glt_cons  = _b[_cons]
local st_glt_r2    = e(r2)
local st_glt_rmse  = e(rmse)
quietly summarize _bn_glt_si
local st_glt_sum   = r(sum)
quietly correlate _bn_glt_iv _bn_dyn_iv
local st_iv_corr   = r(rho)

clear
mata: bn_push_mc_check_var(p_last)
quietly summarize _bn_mc_av, detail
local st_mc_mean = r(mean)
local st_mc_sd   = r(sd)
local st_mc_p95  = r(p95)
quietly qreg _bn_mc_av, quantile(0.95)
local st_mc_qreg95 = _b[_cons]
restore

mata:
st_global("BN_chk_glt_slope", bn_jnum(`st_glt_slope'))
st_global("BN_chk_glt_cons",  bn_jnum(`st_glt_cons'))
st_global("BN_chk_glt_r2",    bn_jnum(`st_glt_r2'))
st_global("BN_chk_glt_rmse",  bn_jnum(`st_glt_rmse'))
st_global("BN_chk_glt_sum",   bn_jnum(`st_glt_sum'))
st_global("BN_chk_iv_corr",   bn_jnum(`st_iv_corr'))
st_global("BN_chk_mc_mean",   bn_jnum(`st_mc_mean'))
st_global("BN_chk_mc_sd",     bn_jnum(`st_mc_sd'))
st_global("BN_chk_mc_p95",    bn_jnum(`st_mc_p95'))
st_global("BN_chk_mc_qreg95", bn_jnum(`st_mc_qreg95'))
end

// ---------------------------------------------------------------------------
// 2. Scale Runs on benchmarks/data/scale.csv (Timer 2)
// ---------------------------------------------------------------------------
timer clear 2
timer clear 4
timer on 2
timer on 4
import delimited using "benchmarks/data/scale.csv", clear
timer off 4

mata:
s_data = bn_load_from_stata()
s_cold = bn_run_pipeline(s_data, `alpha', `beta', `scenarios', `bootstrap', 0)
end
timer off 2

quietly timer list 2
local s_cold_ms = r(t2) * 1000.0
quietly timer list 4
local s_load_ms = r(t4) * 1000.0

local bn_scale_note ""
local stata_ver = c(stata_version)
mata:
s_last = bn_run_warm_suite(s_data, "BN_s", "benchmarks/data/scale.csv", `s_load_ms', `s_cold_ms', s_cold, `alpha', `beta', `scenarios', `bootstrap', `runs', 50000.0)
st_global("BN_stata_ver", bn_jstr("`stata_ver'"))
st_global("BN_scale_note", bn_jstr(st_local("bn_scale_note")))
end
local scale_note `"`bn_scale_note'"'

// ---------------------------------------------------------------------------
// 3. Write Valid JSON to benchmarks/stata_results.json
// ---------------------------------------------------------------------------
file open fh using "benchmarks/stata_results.json", write replace
file write fh `"{"' _n
file write fh `"  "engine": "StataNow 19.5 SE","' _n
file write fh `"  "stata_version": ${BN_stata_ver},"' _n
file write fh `"  "seed": 42,"' _n
file write fh `"  "alpha": 0.85,"' _n
file write fh `"  "beta": 0.85,"' _n
file write fh `"  "parity_ms": ${BN_p_med_ms},"' _n
file write fh `"  "scale_ms_median": ${BN_s_med_ms},"' _n
file write fh `"  "parity_cold_ms": ${BN_p_cold_ms},"' _n
file write fh `"  "scale_cold_ms": ${BN_s_cold_ms},"' _n
if `"`scale_note'"' != "" {
    file write fh `"  "scale_note": ${BN_scale_note},"' _n
}
file write fh `"  "parity_metrics": {"' _n
file write fh `"    "input": ${BN_p_input},"' _n
file write fh `"    "num_banks": ${BN_p_n},"' _n
file write fh `"    "num_asset_classes": ${BN_p_k},"' _n
file write fh `"    "num_scenarios": ${BN_p_scenarios},"' _n
file write fh `"    "runs": ${BN_p_runs},"' _n
file write fh `"    "load_ms": ${BN_p_load_ms},"' _n
file write fh `"    "cold_ms": ${BN_p_cold_ms},"' _n
file write fh `"    "median_ms": ${BN_p_med_ms},"' _n
file write fh `"    "min_ms": ${BN_p_min_ms},"' _n
file write fh `"    "max_ms": ${BN_p_max_ms},"' _n
file write fh `"    "warm_runs_ms": ${BN_p_warm_json},"' _n
file write fh `"    "stage_median_ms": {"' _n
file write fh `"      "ras": ${BN_p_st_ras},"' _n
file write fh `"      "mindens": ${BN_p_st_md},"' _n
file write fh `"      "debtrank": ${BN_p_st_dr},"' _n
file write fh `"      "clearing": ${BN_p_st_clr},"' _n
file write fh `"      "firesale_glt": ${BN_p_st_glt},"' _n
file write fh `"      "firesale_mc": ${BN_p_st_mc}"' _n
file write fh `"    },"' _n
file write fh `"    "peak_rss_mb": null,"' _n
file write fh `"    "key_estimates": {"' _n
file write fh `"      "ras_iterations": ${BN_p_ras_iter},"' _n
file write fh `"      "ras_max_residual": ${BN_p_ras_res},"' _n
file write fh `"      "mindens_active_edges": ${BN_p_md_edges},"' _n
file write fh `"      "debtrank_linear": ${BN_p_dr_lin},"' _n
file write fh `"      "debtrank_spectral_radius": ${BN_p_dr_rho},"' _n
file write fh `"      "clearing_rv_greatest_shortfall": ${BN_p_clr_short},"' _n
file write fh `"      "clearing_multiplicity_l1": ${BN_p_clr_l1},"' _n
file write fh `"      "glt_av": ${BN_p_glt_av},"' _n
file write fh `"      "dynamic_proportional_av": ${BN_p_dyn_av},"' _n
file write fh `"      "mc_mean_av": ${BN_p_mc_mean},"' _n
file write fh `"      "mc_var95_av": ${BN_p_mc_var95},"' _n
file write fh `"      "mc_es95_av": ${BN_p_mc_es95}"' _n
file write fh `"    }"' _n
file write fh `"  },"' _n
file write fh `"  "scale_metrics": {"' _n
file write fh `"    "input": ${BN_s_input},"' _n
file write fh `"    "num_banks": ${BN_s_n},"' _n
file write fh `"    "num_asset_classes": ${BN_s_k},"' _n
file write fh `"    "num_scenarios": ${BN_s_scenarios},"' _n
file write fh `"    "runs": ${BN_s_runs},"' _n
file write fh `"    "load_ms": ${BN_s_load_ms},"' _n
file write fh `"    "cold_ms": ${BN_s_cold_ms},"' _n
file write fh `"    "median_ms": ${BN_s_med_ms},"' _n
file write fh `"    "min_ms": ${BN_s_min_ms},"' _n
file write fh `"    "max_ms": ${BN_s_max_ms},"' _n
file write fh `"    "warm_runs_ms": ${BN_s_warm_json},"' _n
file write fh `"    "stage_median_ms": {"' _n
file write fh `"      "ras": ${BN_s_st_ras},"' _n
file write fh `"      "mindens": ${BN_s_st_md},"' _n
file write fh `"      "debtrank": ${BN_s_st_dr},"' _n
file write fh `"      "clearing": ${BN_s_st_clr},"' _n
file write fh `"      "firesale_glt": ${BN_s_st_glt},"' _n
file write fh `"      "firesale_mc": ${BN_s_st_mc}"' _n
file write fh `"    },"' _n
file write fh `"    "peak_rss_mb": null,"' _n
file write fh `"    "key_estimates": {"' _n
file write fh `"      "ras_iterations": ${BN_s_ras_iter},"' _n
file write fh `"      "ras_max_residual": ${BN_s_ras_res},"' _n
file write fh `"      "mindens_active_edges": ${BN_s_md_edges},"' _n
file write fh `"      "debtrank_linear": ${BN_s_dr_lin},"' _n
file write fh `"      "debtrank_spectral_radius": ${BN_s_dr_rho},"' _n
file write fh `"      "clearing_rv_greatest_shortfall": ${BN_s_clr_short},"' _n
file write fh `"      "clearing_multiplicity_l1": ${BN_s_clr_l1},"' _n
file write fh `"      "glt_av": ${BN_s_glt_av},"' _n
file write fh `"      "dynamic_proportional_av": ${BN_s_dyn_av},"' _n
file write fh `"      "mc_mean_av": ${BN_s_mc_mean},"' _n
file write fh `"      "mc_var95_av": ${BN_s_mc_var95},"' _n
file write fh `"      "mc_es95_av": ${BN_s_mc_es95}"' _n
file write fh `"    }"' _n
file write fh `"  },"' _n
file write fh `"  "parity_full": {"' _n
file write fh `"    "ras_active_edges": ${BN_p_ras_edges},"' _n
file write fh `"    "ras_kl_divergence": ${BN_p_ras_kl},"' _n
file write fh `"    "ras_frobenius_norm": ${BN_p_ras_frob},"' _n
file write fh `"    "ras_log_vs_mul_max_diff": ${BN_p_ras_mul_diff},"' _n
file write fh `"    "mindens_density": ${BN_p_md_dens},"' _n
file write fh `"    "mindens_objective_value": ${BN_p_md_obj},"' _n
file write fh `"    "mindens_rewirings_applied": ${BN_p_md_rewire},"' _n
file write fh `"    "debtrank_linear_total_distress": ${BN_p_dr_tot},"' _n
file write fh `"    "debtrank_linear_equity_loss": ${BN_p_dr_eqloss},"' _n
file write fh `"    "debtrank_linear_num_defaults": ${BN_p_dr_defs},"' _n
file write fh `"    "debtrank_leontief_unsaturated_diff": ${BN_p_dr_leo_diff},"' _n
file write fh `"    "debtrank_exponential_alpha1": ${BN_p_dr_exp},"' _n
file write fh `"    "debtrank_battiston_2012": ${BN_p_dr_bat},"' _n
file write fh `"    "debtrank_mindens_linear": ${BN_p_dr_md},"' _n
file write fh `"    "clearing_en_shortfall": ${BN_p_en_short},"' _n
file write fh `"    "clearing_en_defaults": ${BN_p_en_defs},"' _n
file write fh `"    "clearing_en_residual": ${BN_p_en_res},"' _n
file write fh `"    "clearing_rv_greatest_defaults": ${BN_p_rv_hi_defs},"' _n
file write fh `"    "clearing_rv_greatest_external_cost": ${BN_p_rv_hi_extc},"' _n
file write fh `"    "clearing_rv_greatest_interbank_cost": ${BN_p_rv_hi_ibc},"' _n
file write fh `"    "clearing_rv_greatest_residual": ${BN_p_rv_hi_res},"' _n
file write fh `"    "clearing_rv_least_shortfall": ${BN_p_rv_lo_short},"' _n
file write fh `"    "clearing_rv_least_defaults": ${BN_p_rv_lo_defs},"' _n
file write fh `"    "clearing_rv_least_residual": ${BN_p_rv_lo_res},"' _n
file write fh `"    "firesale_glt_rho_g": ${BN_p_glt_rho},"' _n
file write fh `"    "firesale_glt_systemicness_sum_err": ${BN_p_glt_sum_err},"' _n
file write fh `"    "firesale_dyn_direct_loss": ${BN_p_dyn_dir_loss},"' _n
file write fh `"    "firesale_dyn_spillover_loss": ${BN_p_dyn_sp_loss},"' _n
file write fh `"    "firesale_dyn_total_loss": ${BN_p_dyn_tot_loss},"' _n
file write fh `"    "firesale_dyn_amplification": ${BN_p_dyn_amp},"' _n
file write fh `"    "firesale_dyn_defaults": ${BN_p_dyn_defs},"' _n
file write fh `"    "firesale_pecking_order_av": ${BN_p_peck_av},"' _n
file write fh `"    "firesale_pecking_order_spillover_loss": ${BN_p_peck_sp_loss},"' _n
file write fh `"    "firesale_mc_std_av": ${BN_p_mc_std},"' _n
file write fh `"    "firesale_mc_bootstrap_mean_se": ${BN_p_mc_bmean_se},"' _n
file write fh `"    "firesale_mc_bootstrap_var95_se": ${BN_p_mc_bvar_se},"' _n
file write fh `"    "firesale_mc_bootstrap_es95_se": ${BN_p_mc_bes_se}"' _n
file write fh `"  },"' _n
file write fh `"  "scale_full": {"' _n
file write fh `"    "ras_active_edges": ${BN_s_ras_edges},"' _n
file write fh `"    "ras_kl_divergence": ${BN_s_ras_kl},"' _n
file write fh `"    "ras_frobenius_norm": ${BN_s_ras_frob},"' _n
file write fh `"    "mindens_density": ${BN_s_md_dens},"' _n
file write fh `"    "mindens_objective_value": ${BN_s_md_obj},"' _n
file write fh `"    "mindens_rewirings_applied": ${BN_s_md_rewire},"' _n
file write fh `"    "debtrank_linear_total_distress": ${BN_s_dr_tot},"' _n
file write fh `"    "debtrank_linear_equity_loss": ${BN_s_dr_eqloss},"' _n
file write fh `"    "debtrank_linear_num_defaults": ${BN_s_dr_defs},"' _n
file write fh `"    "debtrank_exponential_alpha1": ${BN_s_dr_exp},"' _n
file write fh `"    "debtrank_battiston_2012": ${BN_s_dr_bat},"' _n
file write fh `"    "debtrank_mindens_linear": ${BN_s_dr_md},"' _n
file write fh `"    "clearing_en_shortfall": ${BN_s_en_short},"' _n
file write fh `"    "clearing_en_defaults": ${BN_s_en_defs},"' _n
file write fh `"    "clearing_en_residual": ${BN_s_en_res},"' _n
file write fh `"    "clearing_rv_greatest_defaults": ${BN_s_rv_hi_defs},"' _n
file write fh `"    "clearing_rv_greatest_external_cost": ${BN_s_rv_hi_extc},"' _n
file write fh `"    "clearing_rv_greatest_interbank_cost": ${BN_s_rv_hi_ibc},"' _n
file write fh `"    "clearing_rv_greatest_residual": ${BN_s_rv_hi_res},"' _n
file write fh `"    "clearing_rv_least_shortfall": ${BN_s_rv_lo_short},"' _n
file write fh `"    "clearing_rv_least_defaults": ${BN_s_rv_lo_defs},"' _n
file write fh `"    "clearing_rv_least_residual": ${BN_s_rv_lo_res},"' _n
file write fh `"    "firesale_glt_rho_g": ${BN_s_glt_rho},"' _n
file write fh `"    "firesale_glt_systemicness_sum_err": ${BN_s_glt_sum_err},"' _n
file write fh `"    "firesale_dyn_direct_loss": ${BN_s_dyn_dir_loss},"' _n
file write fh `"    "firesale_dyn_spillover_loss": ${BN_s_dyn_sp_loss},"' _n
file write fh `"    "firesale_dyn_total_loss": ${BN_s_dyn_tot_loss},"' _n
file write fh `"    "firesale_dyn_amplification": ${BN_s_dyn_amp},"' _n
file write fh `"    "firesale_dyn_defaults": ${BN_s_dyn_defs},"' _n
file write fh `"    "firesale_pecking_order_av": ${BN_s_peck_av},"' _n
file write fh `"    "firesale_pecking_order_spillover_loss": ${BN_s_peck_sp_loss},"' _n
file write fh `"    "firesale_mc_std_av": ${BN_s_mc_std},"' _n
file write fh `"    "firesale_mc_bootstrap_mean_se": ${BN_s_mc_bmean_se},"' _n
file write fh `"    "firesale_mc_bootstrap_var95_se": ${BN_s_mc_bvar_se},"' _n
file write fh `"    "firesale_mc_bootstrap_es95_se": ${BN_s_mc_bes_se}"' _n
file write fh `"  },"' _n
file write fh `"  "stata_builtin_checks": {"' _n
file write fh `"    "glt_regress_slope": ${BN_chk_glt_slope},"' _n
file write fh `"    "glt_regress_intercept": ${BN_chk_glt_cons},"' _n
file write fh `"    "glt_regress_r2": ${BN_chk_glt_r2},"' _n
file write fh `"    "glt_regress_rmse": ${BN_chk_glt_rmse},"' _n
file write fh `"    "glt_summarize_sum_si": ${BN_chk_glt_sum},"' _n
file write fh `"    "glt_vs_dynamic_iv_corr": ${BN_chk_iv_corr},"' _n
file write fh `"    "mc_summarize_mean": ${BN_chk_mc_mean},"' _n
file write fh `"    "mc_summarize_sd": ${BN_chk_mc_sd},"' _n
file write fh `"    "mc_summarize_p95": ${BN_chk_mc_p95},"' _n
file write fh `"    "mc_qreg_95": ${BN_chk_mc_qreg95}"' _n
file write fh `"  }"' _n
file write fh `"}"' _n
file close fh

display "STATA_DONE parity_ms=${BN_p_med_ms} scale_ms_median=${BN_s_med_ms} scale_runs=${BN_s_runs}"
macro drop BN_*
exit, clear
