# Data Provenance (`banknet-rs`)

This document records the exact agency sources, schemas, row counts, coverage windows, and transformation rules for the empirical banking datasets inspected in `$REAL_DATA_DIR` (`/tmp/rust-econ-fleet/real_data`). All empirical validation and benchmark slices in `banknet-rs` derive from these public primary statistical releases alongside deterministic synthetic parity networks ($N = 50$ and $N = 500$).

## 1. Real Empirical Datasets Available in `$REAL_DATA_DIR`

### 1.1 BIS Locational Banking Statistics (`bis_lbs_real.csv`)

- **Primary Agency Source:** Bank for International Settlements (BIS), Locational Banking Statistics (LBS), quarterly cross-border banking positions.
- **File Path in Fleet Staging:** `$REAL_DATA_DIR/bis_lbs_real.csv` (1,688,250 bytes).
- **Row Count:** 15,000 observation rows (+ 1 header row = 15,001 lines).
- **Time Coverage:** 193 unique quarterly periods (`1977-Q4` through `2025-Q4`).
- **Measures:**
  - `L` (`cross-border liabilities`): 14,486 rows
  - `C` (`cross-border claims`): 514 rows
- **Cross-Sectional Coverage:** 3 reporting jurisdictions (`CHE`: 14,486; `ESP`: 345; `SGP`: 169) across 100 non-blank counterparty area codes (`cp_iso3`, plus 1,005 aggregate/unallocated rows with blank ISO3 code = 101 distinct values).
- **Units:** `USD millions` (`unit_mult = 6`).
- **Columns:**
  `freq, period, date, year, measure_code, measure, rep_iso3, rep_area_code, rep_area_name, cp_iso3, cp_area_code, cp_area_name, value, unit, unit_mult, obs_status`
- **Role in `banknet-rs`:** Cross-border banking claims/liabilities network validation, concentration benchmarks, and sovereign-bank bilateral exposure stress scenarios.

### 1.2 FFIEC / FDIC Bank Wholesale Funding Marginals (`bank_wholesale_funding_real.csv`)

- **Primary Agency Source:** Federal Financial Institutions Examination Council (FFIEC) Call Report / Federal Deposit Insurance Corporation (FDIC) bank wholesale funding schedules (domestic office `RCON` basis).
- **File Path in Fleet Staging:** `$REAL_DATA_DIR/bank_wholesale_funding_real.csv` (702,272 bytes).
- **Row Count:** 15,000 bank-quarter rows (+ 1 header row = 15,001 lines).
- **Time Coverage:** 4 quarterly reporting dates:
  - `2025-06-30`: 1,835 banks
  - `2025-09-30`: 4,435 banks
  - `2025-12-31`: 4,394 banks
  - `2026-03-31`: 4,336 banks
- **Entity Coverage:** 4,455 unique banks identified by Federal Reserve `idrssd`.
- **Units:** USD thousands (`fed_funds_purchased_thousands`, `repo_borrowings_thousands`, `fhlb_advances_thousands`).
- **Columns:**
  `idrssd, report_date, fed_funds_purchased_thousands, repo_borrowings_thousands, fhlb_advances_thousands, fed_funds_basis, repo_basis, fhlb_basis`
- **Role in `banknet-rs`:** Primary empirical source for interbank/wholesale liability marginals ($l_i = \text{Fed Funds Purchased} + \text{Repo Borrowings}$, plus optional FHLB advances) for $N = 500$ top U.S. banks in Max-Entropy RAS and Anand-Craig-von Peter Minimum-Density reconstruction.

### 1.3 FDIC Call Reports Balance Sheet & Capital Panel (`fdic_call_reports_real.csv`)

- **Primary Agency Source:** Federal Deposit Insurance Corporation (FDIC) Quarterly Call Reports (Statistics on Depository Institutions / FFIEC CDR).
- **File Path in Fleet Staging:** `$REAL_DATA_DIR/fdic_call_reports_real.csv` (2,369,602 bytes).
- **Row Count:** 20,000 bank-quarter rows (+ 1 header row = 20,001 lines).
- **Time Coverage:** 80 quarterly reporting dates across 48 U.S. states.
- **Entity Coverage:** 500 unique banks (`idrssd`), of which **212 unique banks (816 bank-quarter observations)** overlap directly by `(idrssd, report_date)` with `bank_wholesale_funding_real.csv`.
- **Units:** Balance-sheet levels in USD thousands (`total_assets`, `total_deposits`, `total_equity`, `total_loans_net`, `nonaccrual_loans`, `loans_90plus_past_due`, `tier1_capital`, `net_income`, `interest_income`, `interest_expense`); regulatory ratios in percentage points (`total_rbc_ratio_pct`, `tier1_leverage_ratio_pct`).
- **Columns:**
  `idrssd, report_date, fdic_cert, bank_name, state, total_assets, total_deposits, total_equity, total_loans_net, nonaccrual_loans, loans_90plus_past_due, tier1_capital, total_rbc_ratio_pct, tier1_leverage_ratio_pct, net_income, interest_income, interest_expense`
- **Role in `banknet-rs`:** Provides real bank equity ($E_i = \text{tier1\_capital}$ or `total_equity`), total assets ($A_i$), non-interbank external assets, debt-to-equity leverage ($b_i = (A_i - E_i)/E_i$), and loan/securities asset-class weights for DebtRank, Rogers-Veraart clearing, and Greenwood-Landier-Thesmar fire-sale cascades.

## 2. Empirical Network Construction Rules

1. **Balanced Interbank Marginals:** When constructing an $N$-bank domestic interbank sub-system from bank-level call report and wholesale funding marginals, total interbank assets $\sum_{i=1}^N a_i$ and total interbank liabilities $\sum_{i=1}^N l_i$ must agree ($\sum_i a_i = \sum_i l_i = Z$) and satisfy the zero-diagonal feasibility condition $a_i + l_i \le Z$ for every bank $i$. Any discrepancy between observed domestic interbank claims and liabilities (arising from cross-border or non-bank counterparties) is handled explicitly either by (a) adding an explicit rest-of-world / non-bank sink-source clearing node $N+1$, or (b) proportional scaling of one side documented in the run metadata.
2. **Missing Field Handling:** Blank numeric entries in Call Reports (e.g. `nonaccrual_loans` or `loans_90plus_past_due`) are parsed as `Option<f64>::None` rather than silently imputed.
3. **Git Size Hygiene:** Full empirical CSV files remain in `$REAL_DATA_DIR` or under gitignored `benchmarks/data/`; no file exceeding 1 MB is committed to git. See [`docs/EMPIRICAL_RESULTS.md`](EMPIRICAL_RESULTS.md) for the live pure-Rust empirical replication output generated by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py).
