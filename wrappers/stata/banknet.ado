*! version 0.1.0  29dec2026
*! Zero-dependency Stata wrapper for the pure-Rust `banknet` CLI engine (`banknet-cli`).
*!
*! Serializes the active Stata sample to a temporary full-precision CSV, invokes
*! the compiled `banknet` binary via `shell`, parses the resulting JSON output in
*! built-in Mata (zero SSC packages), and posts all 4-pillar systemic contagion
*! metrics into both `e()` and `r()` scalars (plus `e(summary)` matrix and
*! optional bank-level variables via `parity generate(prefix)`).
*!
*! Usage:
*!   adopath + "wrappers/stata"
*!   import delimited "benchmarks/data/parity.csv", clear
*!   banknet interbank_assets interbank_liabilities, ///
*!       id(bank_id) equity(equity) extassets(external_assets) ///
*!       totassets(total_assets) shockvar(shock) ///
*!       weights(w_loans w_securities w_wholesale) ///
*!       scenarios(1000) bootstrap(200) alpha(0.85) beta(0.85) seed(42)
*!   ereturn list
*!   return list
*!
*! Indexing convention:
*!   `shockbank(#)` uses 1-based Stata observation indexing (`1` = first bank in
*!   sample) and is converted to 0-based indexing for the Rust CLI.

program define banknet, eclass
    version 16.0

    syntax varlist(min=2 max=2 numeric) [if] [in] [, ///
        ID(varname) ///
        EQUITY(varname numeric) ///
        EXTassets(varname numeric) ///
        TOTassets(varname numeric) ///
        SHOCKvar(varname numeric) ///
        Weights(varlist numeric) ///
        SCENarios(integer 1000) ///
        BOOTstrap(integer 200) ///
        ALpha(real 0.85) ///
        BEta(real 0.85) ///
        SHOCKBank(integer 1) ///
        SHOCKSize(real 0.5) ///
        SEED(integer 42) ///
        THReads(integer 0) ///
        BIN(string) ///
        PARity ///
        GENerate(name) ///
        REPlace ///
        NOIsily ]

    // ---- 1. Mark estimation sample & validate arguments ----
    tokenize `varlist'
    local assets_var "`1'"
    local liabs_var  "`2'"

    marksample touse
    if "`equity'"    != "" markout `touse' `equity'
    if "`extassets'" != "" markout `touse' `extassets'
    if "`totassets'" != "" markout `touse' `totassets'
    if "`shockvar'"  != "" markout `touse' `shockvar'
    if "`weights'"   != "" markout `touse' `weights'
    if "`id'"        != "" markout `touse' `id', strok

    quietly count if `touse'
    local N_obs = r(N)
    if `N_obs' < 2 {
        display as error "banknet requires at least 2 valid observations in sample (found `N_obs')."
        exit 2001
    }
    if `alpha' < 0 | `alpha' > 1 | `beta' < 0 | `beta' > 1 {
        display as error "alpha() and beta() must lie in [0, 1]."
        exit 198
    }
    if `scenarios' < 1 | `bootstrap' < 0 {
        display as error "scenarios() must be >= 1 and bootstrap() must be >= 0."
        exit 198
    }
    if `shockbank' < 1 | `shockbank' > `N_obs' {
        display as error "shockbank() must be between 1 and `N_obs' (1-based sample index)."
        exit 198
    }
    if `shocksize' < 0 | `shocksize' > 1 {
        display as error "shocksize() must lie in [0, 1]."
        exit 198
    }
    if `threads' < 0 {
        display as error "threads() must be >= 0 (0 = all available CPU cores)."
        exit 198
    }

    local subcmd "estimate"
    if "`parity'" != "" | "`generate'" != "" {
        local subcmd "parity"
    }

    if "`generate'" != "" {
        if strlen("`generate'") > 20 {
            display as error "generate() prefix must be <= 20 characters."
            exit 198
        }
        local gen_suffixes "dr_lin dr_exp dr_bat clr_en_p clr_hi_p clr_hi_def clr_lo_p clr_lo_def glt_sys glt_iv fs_eq"
        foreach suf of local gen_suffixes {
            local vname "`generate'_`suf'"
            if "`replace'" != "" {
                capture drop `vname'
            }
            else {
                confirm new variable `vname'
            }
        }
    }

    // ---- 2. Locate compiled `banknet` Rust executable ----
    _banknet_resolve_bin, bin(`"`bin'"')
    local bin_exe `"`r(bin_exe)'"'

    // ---- 3. Serialize sample to full-precision temporary CSV ----
    tempfile in_csv out_json err_log

    mata: _banknet_write_csv( ///
        `"`in_csv'"', ///
        "`touse'", ///
        "`assets_var'", ///
        "`liabs_var'", ///
        "`id'", ///
        "`equity'", ///
        "`extassets'", ///
        "`totassets'", ///
        "`shockvar'", ///
        "`weights'" ///
    )

    // ---- 4. Invoke Rust binary via `shell` ----
    local shock_idx = `shockbank' - 1
    local cli_opts `"--max-banks `N_obs' --scenarios `scenarios' --bootstrap `bootstrap' --alpha `alpha' --beta `beta' --shock-bank `shock_idx' --shock-size `shocksize'"'
    if `threads' > 0 {
        local cli_opts `"`cli_opts' --threads `threads'"'
    }
    // Place `--seed <int>` last so command never ends in a quote on Windows cmd.exe
    local cmdline `""`bin_exe'" `subcmd' --input "`in_csv'" --output "`out_json'" `cli_opts' --seed `seed'"'

    capture erase `"`out_json'"'
    if "`noisily'" != "" {
        shell `cmdline'
    }
    else {
        quietly shell `cmdline' > "`err_log'" 2>&1
    }

    capture confirm file `"`out_json'"'
    if _rc != 0 {
        display as error "banknet CLI failed to produce output JSON."
        display as error `"Command: `cmdline'"'
        capture confirm file `"`err_log'"'
        if _rc == 0 {
            type `"`err_log'"'
        }
        exit 601
    }

    // ---- 5. Parse JSON results in built-in Mata & post to e() and r() ----
    tempname M_vals M_sum
    local bn_keys ""
    local bn_version ""
    local bn_format ""

    mata: _banknet_parse_json( ///
        `"`out_json'"', ///
        "`M_vals'", ///
        "`M_sum'", ///
        "`touse'", ///
        "`generate'" ///
    )

    ereturn clear
    local k_scalars : word count `bn_keys'
    forvalues i = 1/`k_scalars' {
        local key : word `i' of `bn_keys'
        local val = `M_vals'[`i', 1]
        if !missing(`val') {
            ereturn scalar `key' = `val'
        }
    }
    ereturn scalar alpha     = `alpha'
    ereturn scalar beta      = `beta'
    ereturn scalar scenarios = `scenarios'
    ereturn scalar bootstrap = `bootstrap'
    ereturn scalar seed      = `seed'

    ereturn matrix summary = `M_sum'

    ereturn local cmd           "banknet"
    ereturn local subcmd        "`subcmd'"
    ereturn local version       `"`bn_version'"'
    ereturn local source_format `"`bn_format'"'
    ereturn local assets_var    "`assets_var'"
    ereturn local liabs_var     "`liabs_var'"
    ereturn local binary        `"`bin_exe'"'
    if "`generate'" != "" {
        ereturn local generate_prefix "`generate'"
    }

    // ---- 6. Display publication-style summary table ----
    display as text ""
    display as text "{hline 72}"
    display as text "banknet-rs v`e(version)' — Interbank Systemic Contagion Engine (`subcmd')"
    display as text "{hline 72}"
    display as text "Banks (N): " as result %6.0f e(N) ///
            as text "   Asset classes (K): " as result %3.0f e(K_assets) ///
            as text "   Elapsed: " as result %8.2f e(elapsed_ms) as text " ms"
    display as text "{hline 72}"
    display as text "1. Network Reconstruction"
    display as text "   RAS max-entropy edges    : " as result %10.0f e(ras_active_edges) ///
            as text "   (iter=" as result %3.0f e(ras_iterations) ///
            as text ", max_res=" as result %9.2e max(e(ras_max_row_res), e(ras_max_col_res)) as text ")"
    display as text "   Min-Density sparse edges : " as result %10.0f e(mindens_active_edges) ///
            as text "   (density=" as result %6.4f e(mindens_density) as text ")"
    display as text "2. DebtRank Contagion"
    display as text "   Bardoscia Linear Cyclic  : " as result %10.6f e(dr_linear) ///
            as text "   (rho(Lambda)=" as result %8.6f e(dr_spectral_radius) as text ")"
    display as text "   Exp(alpha=1) / Battiston : " as result %10.6f e(dr_exp_alpha1) ///
            as text " / " as result %10.6f e(dr_battiston)
    display as text "3. Interbank Clearing (alpha=" as result %4.2f `alpha' ///
            as text ", beta=" as result %4.2f `beta' as text ")"
    display as text "   Eisenberg-Noe shortfall  : " as result %10.6f e(en_shortfall) ///
            as text "   (defaults=" as result %5.0f e(en_defaults) as text ")"
    display as text "   Rogers-Veraart p+ shortf.: " as result %10.6f e(rv_hi_shortfall) ///
            as text "   (defaults=" as result %5.0f e(rv_hi_defaults) ///
            as text ", L1 gap=" as result %8.2e e(clr_mult_l1) as text ")"
    display as text "4. Fire-Sale Cascades (GLT 2015 + Student-t5 Monte Carlo)"
    display as text "   Analytical GLT AV        : " as result %10.6f e(glt_av) ///
            as text "   (rho(G)=" as result %8.6f e(glt_rho) as text ")"
    display as text "   Dynamic Prop / Pecking AV: " as result %10.6f e(fs_prop_av) ///
            as text " / " as result %10.6f e(fs_peck_av)
    display as text "   MC Mean / VaR95 / ES95   : " as result %10.6f e(mc_mean_av) ///
            as text " / " as result %10.6f e(mc_var95_av) ///
            as text " / " as result %10.6f e(mc_es95_av)
    display as text "{hline 72}"
    display as text "Results stored in e() and r() scalars; summary vector in e(summary)."

    // ---- 7. Mirror scalars into r() without disturbing e() ----
    local all_r_keys "`bn_keys' alpha beta scenarios bootstrap seed"
    _banknet_post_r, keys(`all_r_keys')
end

program define _banknet_resolve_bin, rclass
    version 16.0
    syntax [, BIN(string)]

    local is_win = (c(os) == "Windows")
    local exe_suf = cond(`is_win', ".exe", "")

    if `"`bin'"' != "" {
        capture confirm file `"`bin'"'
        if _rc == 0 {
            return local bin_exe `"`bin'"'
            exit
        }
        // Allow bare command name on PATH if explicitly requested
        return local bin_exe `"`bin'"'
        exit
    }

    local env_bin : environment BANKNET_BIN
    if `"`env_bin'"' != "" {
        capture confirm file `"`env_bin'"'
        if _rc == 0 {
            return local bin_exe `"`env_bin'"'
            exit
        }
    }

    local cargo_target : environment CARGO_TARGET_DIR
    if `"`cargo_target'"' != "" {
        foreach prof in release debug {
            foreach nm in banknet banknet-cli {
                local cand `"`cargo_target'/`prof'/`nm'`exe_suf'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local bin_exe `"`cand'"'
                    exit
                }
            }
        }
    }

    foreach root in "." ".." "../.." {
        foreach prof in release debug {
            foreach nm in banknet banknet-cli {
                local cand `"`root'/target/`prof'/`nm'`exe_suf'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local bin_exe `"`cand'"'
                    exit
                }
            }
        }
    }

    // Fallback to PATH lookup
    return local bin_exe `"banknet`exe_suf'"'
end

program define _banknet_post_r, rclass
    version 16.0
    syntax, KEYS(namelist)
    foreach k of local keys {
        capture confirm scalar e(`k')
        if _rc == 0 {
            return scalar `k' = e(`k')
        }
    }
end

// ---------------------------------------------------------------------------
// Built-in Mata Helpers (Zero SSC / Zero External Dependencies)
// ---------------------------------------------------------------------------
capture mata: mata drop _banknet_csv_quote()
capture mata: mata drop _banknet_fmt_real()
capture mata: mata drop _banknet_write_csv()
capture mata: mata drop _banknet_map_key()
capture mata: mata drop _banknet_store_vec()
capture mata: mata drop _banknet_parse_json()

mata:
mata set matastrict on

string scalar _banknet_csv_quote(string scalar s)
{
    string scalar q
    q = char(34)
    if (strpos(s, ",") > 0 | strpos(s, q) > 0 | strpos(s, char(10)) > 0 | strpos(s, char(13)) > 0) {
        return(q + subinstr(s, q, q + q, .) + q)
    }
    return(s)
}

string scalar _banknet_fmt_real(real scalar x)
{
    if (missing(x)) return("")
    return(strtrim(strofreal(x, "%25.17g")))
}

void _banknet_write_csv(
    string scalar path,
    string scalar touse,
    string scalar assets_var,
    string scalar liabs_var,
    string scalar id_var,
    string scalar equity_var,
    string scalar ext_var,
    string scalar tot_var,
    string scalar shock_var,
    string scalar weights_vars
)
{
    real colvector a, l, eq, ext, tot, shk
    real matrix W
    string colvector ids
    string rowvector wnames
    string scalar hdr, line
    real scalar n, i, j, nw, fh, has_id, has_eq, has_ext, has_tot, has_shk

    a = st_data(., assets_var, touse)
    l = st_data(., liabs_var, touse)
    n = rows(a)

    has_id  = (strtrim(id_var) != "")
    has_eq  = (strtrim(equity_var) != "")
    has_ext = (strtrim(ext_var) != "")
    has_tot = (strtrim(tot_var) != "")
    has_shk = (strtrim(shock_var) != "")
    wnames  = tokens(strtrim(weights_vars))
    nw      = cols(wnames)

    if (has_id) {
        if (st_isstrvar(st_varindex(id_var))) {
            ids = st_sdata(., id_var, touse)
        }
        else {
            ids = strtrim(strofreal(st_data(., id_var, touse), "%20.0g"))
        }
    }
    else {
        ids = J(n, 1, "")
        for (i = 1; i <= n; i++) {
            ids[i] = sprintf("BANK_%04.0f", i - 1)
        }
    }

    if (has_eq)  eq  = st_data(., equity_var, touse)
    if (has_ext) ext = st_data(., ext_var, touse)
    if (has_tot) tot = st_data(., tot_var, touse)
    if (has_shk) shk = st_data(., shock_var, touse)
    if (nw > 0)  W   = st_data(., wnames, touse)

    hdr = "bank_id,interbank_assets,interbank_liabilities"
    if (has_eq)  hdr = hdr + ",equity"
    if (has_ext) hdr = hdr + ",external_assets"
    if (has_tot) hdr = hdr + ",total_assets"
    if (has_shk) hdr = hdr + ",shock"
    for (j = 1; j <= nw; j++) {
        if (substr(wnames[j], 1, 2) == "w_" | substr(wnames[j], 1, 7) == "weight_") {
            hdr = hdr + "," + wnames[j]
        }
        else {
            hdr = hdr + ",w_" + wnames[j]
        }
    }

    fh = fopen(path, "w")
    fput(fh, hdr)
    for (i = 1; i <= n; i++) {
        line = _banknet_csv_quote(ids[i]) + "," + _banknet_fmt_real(a[i]) + "," + _banknet_fmt_real(l[i])
        if (has_eq)  line = line + "," + _banknet_fmt_real(eq[i])
        if (has_ext) line = line + "," + _banknet_fmt_real(ext[i])
        if (has_tot) line = line + "," + _banknet_fmt_real(tot[i])
        if (has_shk) line = line + "," + _banknet_fmt_real(shk[i])
        for (j = 1; j <= nw; j++) {
            line = line + "," + _banknet_fmt_real(W[i, j])
        }
        fput(fh, line)
    }
    fclose(fh)
}

string scalar _banknet_map_key(string scalar fkey)
{
    // Top-level metadata scalars
    if (fkey == "num_banks")                              return("N")
    if (fkey == "num_portfolio_banks")                    return("N_portfolio")
    if (fkey == "num_asset_classes")                      return("K_assets")
    if (fkey == "threads_used")                           return("threads")
    if (fkey == "elapsed_ms")                             return("elapsed_ms")

    // Stage timings (estimate)
    if (fkey == "stage_ms.ras")                           return("t_ras_ms")
    if (fkey == "stage_ms.mindens")                       return("t_mindens_ms")
    if (fkey == "stage_ms.debtrank")                      return("t_debtrank_ms")
    if (fkey == "stage_ms.clearing")                      return("t_clearing_ms")
    if (fkey == "stage_ms.firesale_glt")                  return("t_firesale_glt_ms")
    if (fkey == "stage_ms.firesale_mc")                   return("t_firesale_mc_ms")

    // Pillar 1: RAS & Minimum-Density
    if (fkey == "ras.iterations")                         return("ras_iterations")
    if (fkey == "ras.active_edges")                       return("ras_active_edges")
    if (fkey == "ras.density")                            return("ras_density")
    if (fkey == "ras.total_volume")                       return("ras_total_volume")
    if (fkey == "ras.frobenius_norm")                     return("ras_frobenius_norm")
    if (fkey == "ras.max_row_residual")                   return("ras_max_row_res")
    if (fkey == "ras.max_col_residual")                   return("ras_max_col_res")
    if (fkey == "ras.kl_divergence")                      return("ras_kl_div")
    if (fkey == "ras.log_vs_mul_max_diff")                return("ras_log_mul_diff")

    if (fkey == "mindens.active_edges")                   return("mindens_active_edges")
    if (fkey == "mindens.density")                        return("mindens_density")
    if (fkey == "mindens.objective_value")                return("mindens_objective")
    if (fkey == "mindens.max_row_residual")               return("mindens_max_row_res")
    if (fkey == "mindens.max_col_residual")               return("mindens_max_col_res")
    if (fkey == "mindens.rewirings_applied")              return("mindens_rewirings")

    // Pillar 2: DebtRank (handles both `estimate` and `parity` field names)
    if (fkey == "debtrank.linear_cyclic" | fkey == "debtrank.linear_debtrank") return("dr_linear")
    if (fkey == "debtrank.linear_total_distress")         return("dr_linear_total_distress")
    if (fkey == "debtrank.linear_equity_loss")            return("dr_linear_equity_loss")
    if (fkey == "debtrank.linear_num_defaults")           return("dr_linear_defaults")
    if (fkey == "debtrank.linear_iterations")             return("dr_linear_iter")
    if (fkey == "debtrank.linear_residual")               return("dr_linear_res")
    if (fkey == "debtrank.spectral_radius")               return("dr_spectral_radius")
    if (fkey == "debtrank.leontief_max_diff")             return("dr_leontief_diff")
    if (fkey == "debtrank.exponential_alpha1" | fkey == "debtrank.exponential_alpha1_debtrank") return("dr_exp_alpha1")
    if (fkey == "debtrank.battiston_2012" | fkey == "debtrank.battiston_2012_debtrank")         return("dr_battiston")
    if (fkey == "debtrank.mindens_linear_cyclic" | fkey == "debtrank.mindens_linear_debtrank")  return("dr_mindens_linear")
    if (fkey == "debtrank.mindens_spectral_radius")       return("dr_mindens_rho")

    // Pillar 3: Clearing (handles both `estimate` and `parity` field names)
    if (fkey == "clearing.eisenberg_noe_shortfall" | fkey == "clearing.eisenberg_noe_total_shortfall") return("en_shortfall")
    if (fkey == "clearing.eisenberg_noe_defaults")        return("en_defaults")
    if (fkey == "clearing.eisenberg_noe_residual")        return("en_residual")
    if (fkey == "clearing.rv_greatest_shortfall" | fkey == "clearing.rv_greatest_total_shortfall")     return("rv_hi_shortfall")
    if (fkey == "clearing.rv_greatest_defaults")          return("rv_hi_defaults")
    if (fkey == "clearing.rv_greatest_external_cost")     return("rv_hi_ext_cost")
    if (fkey == "clearing.rv_greatest_interbank_cost")    return("rv_hi_ib_cost")
    if (fkey == "clearing.rv_greatest_residual")          return("rv_hi_residual")
    if (fkey == "clearing.rv_least_shortfall" | fkey == "clearing.rv_least_total_shortfall")           return("rv_lo_shortfall")
    if (fkey == "clearing.rv_least_defaults")             return("rv_lo_defaults")
    if (fkey == "clearing.rv_least_residual")             return("rv_lo_residual")
    if (fkey == "clearing.multiplicity_gap_l1")           return("clr_mult_l1")
    if (fkey == "clearing.multiplicity_gap_linf")         return("clr_mult_linf")
    if (fkey == "clearing.excess_defaults")               return("clr_excess_defaults")

    // Pillar 4: Fire-Sale Cascades
    if (fkey == "firesale.glt_aggregate_vulnerability")       return("glt_av")
    if (fkey == "firesale.glt_amplification_spectral_radius") return("glt_rho")
    if (fkey == "firesale.glt_systemicness_sum_error")        return("glt_sys_err")
    if (fkey == "firesale.dynamic_proportional_direct_loss")     return("fs_prop_direct_loss")
    if (fkey == "firesale.dynamic_proportional_spillover_loss")  return("fs_prop_spillover_loss")
    if (fkey == "firesale.dynamic_proportional_total_loss")      return("fs_prop_total_loss")
    if (fkey == "firesale.dynamic_proportional_av")              return("fs_prop_av")
    if (fkey == "firesale.dynamic_proportional_amplification")   return("fs_prop_amp")
    if (fkey == "firesale.dynamic_proportional_defaults")        return("fs_prop_defaults")
    if (fkey == "firesale.dynamic_pecking_order_av")             return("fs_peck_av")
    if (fkey == "firesale.dynamic_pecking_order_spillover_loss") return("fs_peck_spillover_loss")
    if (fkey == "firesale.mc_num_scenarios")                  return("mc_scenarios")
    if (fkey == "firesale.mc_mean_av")                        return("mc_mean_av")
    if (fkey == "firesale.mc_std_av")                         return("mc_std_av")
    if (fkey == "firesale.mc_median_av")                      return("mc_median_av")
    if (fkey == "firesale.mc_var95_av")                       return("mc_var95_av")
    if (fkey == "firesale.mc_var99_av")                       return("mc_var99_av")
    if (fkey == "firesale.mc_es95_av")                        return("mc_es95_av")
    if (fkey == "firesale.mc_es99_av")                        return("mc_es99_av")
    if (fkey == "firesale.mc_mean_defaults")                  return("mc_mean_defaults")
    if (fkey == "firesale.mc_bootstrap_mean_se")              return("mc_boot_mean_se")
    if (fkey == "firesale.mc_bootstrap_var95_se")             return("mc_boot_var95_se")
    if (fkey == "firesale.mc_bootstrap_es95_se")              return("mc_boot_es95_se")

    return("")
}

void _banknet_store_vec(
    string scalar varname,
    string scalar inner,
    real scalar is_bool,
    string scalar touse
)
{
    string rowvector toks
    real colvector vec
    real scalar idx, n_touse

    if (strtrim(inner) == "") return
    toks = tokens(subinstr(inner, ",", " ", .))
    if (is_bool) {
        vec = (toks' :== "true")
    }
    else {
        vec = strtoreal(toks')
    }
    n_touse = quadsum(st_data(., touse))
    if (rows(vec) != n_touse) return
    idx = st_addvar(is_bool ? "byte" : "double", varname)
    st_store(., idx, touse, vec)
}

void _banknet_parse_json(
    string scalar json_path,
    string scalar mat_vals_name,
    string scalar mat_sum_name,
    string scalar touse,
    string scalar gen_prefix
)
{
    string colvector lines, s_names, sum_rows
    real colvector s_vals, sum_vals
    string scalar section, line, raw_key, val, fkey, sname, inner, str_val, q
    real scalar i, p, num, n_keys, k, has_gen
    string scalar key_list
    string matrix rstripe, cstripe

    q = char(34)
    lines = cat(json_path)
    section = ""
    s_names = J(0, 1, "")
    s_vals  = J(0, 1, .)
    has_gen = (strtrim(gen_prefix) != "")

    for (i = 1; i <= rows(lines); i++) {
        line = strtrim(lines[i])
        if (line == "" | line == "{") continue
        if (substr(line, 1, 1) == "}") {
            section = ""
            continue
        }
        p = strpos(line, ":")
        if (p == 0) continue

        raw_key = strtrim(substr(line, 1, p - 1))
        if (strlen(raw_key) >= 2 & substr(raw_key, 1, 1) == q) {
            raw_key = substr(raw_key, 2, strlen(raw_key) - 2)
        }
        val = strtrim(substr(line, p + 1, .))
        if (strlen(val) > 0 & substr(val, strlen(val), 1) == ",") {
            val = strtrim(substr(val, 1, strlen(val) - 1))
        }

        if (val == "{") {
            section = raw_key
            continue
        }

        fkey = (section == "" ? raw_key : section + "." + raw_key)

        if (substr(val, 1, 1) == "[") {
            if (has_gen & strlen(val) >= 2) {
                inner = substr(val, 2, strlen(val) - 2)
                if (fkey == "debtrank.linear_final_distress")               _banknet_store_vec(gen_prefix + "_dr_lin", inner, 0, touse)
                else if (fkey == "debtrank.exponential_alpha1_final_distress") _banknet_store_vec(gen_prefix + "_dr_exp", inner, 0, touse)
                else if (fkey == "debtrank.battiston_2012_final_distress")  _banknet_store_vec(gen_prefix + "_dr_bat", inner, 0, touse)
                else if (fkey == "clearing.eisenberg_noe_payments")         _banknet_store_vec(gen_prefix + "_clr_en_p", inner, 0, touse)
                else if (fkey == "clearing.rv_greatest_payments")           _banknet_store_vec(gen_prefix + "_clr_hi_p", inner, 0, touse)
                else if (fkey == "clearing.rv_greatest_defaulted")          _banknet_store_vec(gen_prefix + "_clr_hi_def", inner, 1, touse)
                else if (fkey == "clearing.rv_least_payments")              _banknet_store_vec(gen_prefix + "_clr_lo_p", inner, 0, touse)
                else if (fkey == "clearing.rv_least_defaulted")             _banknet_store_vec(gen_prefix + "_clr_lo_def", inner, 1, touse)
                else if (fkey == "firesale.glt_bank_systemicness")          _banknet_store_vec(gen_prefix + "_glt_sys", inner, 0, touse)
                else if (fkey == "firesale.glt_indirect_vulnerability")     _banknet_store_vec(gen_prefix + "_glt_iv", inner, 0, touse)
                else if (fkey == "firesale.dynamic_proportional_final_equity") _banknet_store_vec(gen_prefix + "_fs_eq", inner, 0, touse)
            }
            // In parity mode, infer rv_greatest_defaults / rv_least_defaults from boolean arrays
            if (fkey == "clearing.rv_greatest_defaulted" & strlen(val) >= 2) {
                inner = substr(val, 2, strlen(val) - 2)
                if (strtrim(inner) != "") {
                    s_names = s_names \ "rv_hi_defaults"
                    s_vals  = s_vals  \ sum(tokens(subinstr(inner, ",", " ", .)) :== "true")
                }
            }
            else if (fkey == "clearing.rv_least_defaulted" & strlen(val) >= 2) {
                inner = substr(val, 2, strlen(val) - 2)
                if (strtrim(inner) != "") {
                    s_names = s_names \ "rv_lo_defaults"
                    s_vals  = s_vals  \ sum(tokens(subinstr(inner, ",", " ", .)) :== "true")
                }
            }
            continue
        }

        if (substr(val, 1, 1) == q) {
            str_val = substr(val, 2, strlen(val) - 2)
            if (fkey == "version")       st_local("bn_version", str_val)
            if (fkey == "source_format") st_local("bn_format", str_val)
            continue
        }

        if (val == "null") continue

        sname = _banknet_map_key(fkey)
        if (sname != "") {
            num = strtoreal(val)
            s_names = s_names \ sname
            s_vals  = s_vals  \ num
        }
    }

    n_keys = rows(s_names)
    if (n_keys == 0) {
        _error(3498, "banknet JSON output contained no recognized metrics")
    }
    st_matrix(mat_vals_name, s_vals)
    key_list = ""
    for (k = 1; k <= n_keys; k++) {
        key_list = (k == 1 ? s_names[k] : key_list + " " + s_names[k])
    }
    st_local("bn_keys", key_list)

    // Build compact named headline summary matrix e(summary)
    sum_rows = J(12, 1, "")
    sum_rows[1]  = "ras_iterations"
    sum_rows[2]  = "mindens_active_edges"
    sum_rows[3]  = "dr_linear"
    sum_rows[4]  = "dr_spectral_radius"
    sum_rows[5]  = "en_shortfall"
    sum_rows[6]  = "rv_hi_shortfall"
    sum_rows[7]  = "clr_mult_l1"
    sum_rows[8]  = "glt_av"
    sum_rows[9]  = "fs_prop_av"
    sum_rows[10] = "mc_mean_av"
    sum_rows[11] = "mc_var95_av"
    sum_rows[12] = "mc_es95_av"
    sum_vals = J(rows(sum_rows), 1, .)
    for (i = 1; i <= rows(sum_rows); i++) {
        for (k = 1; k <= n_keys; k++) {
            if (s_names[k] == sum_rows[i]) {
                sum_vals[i] = s_vals[k]
                break
            }
        }
    }
    st_matrix(mat_sum_name, sum_vals)
    rstripe = (J(rows(sum_rows), 1, ""), sum_rows)
    cstripe = ("", "estimate")
    st_matrixrowstripe(mat_sum_name, rstripe)
    st_matrixcolstripe(mat_sum_name, cstripe)
}
end
