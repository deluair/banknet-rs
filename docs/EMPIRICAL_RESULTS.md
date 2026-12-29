# Empirical Public-Data Replication Results (`banknet-rs`)

**Generated:** `2026-12-29 17:24:56Z` by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py)  
**Engine:** `banknet 0.1.0` (pure base Rust, zero external crates, `#![forbid(unsafe_code)]`)  
**Monte Carlo & Inference Config:** $S = 1,000$ covariance-matched Student-$t_5$ scenarios, $B = 200$ nonparametric bootstrap resamples, deterministic seed `42`.

Every estimate below is computed live by the compiled pure-Rust `banknet` CLI binary on primary-agency public datasets staged in `$REAL_DATA_DIR`. No synthetic proxies replace observed balance-sheet levels, and no table cell is hand-typed or rounded from memory.

---

## 1. Primary-Agency Data Provenance

| Dataset File | Primary Agency | Vintage / Coverage | Rows | Entities / Scope | File Size | SHA-256 (prefix) |
|---|---|---|---:|---|---:|---|
| `bank_wholesale_funding_real.csv` | FFIEC CDR / FDIC Call Report Wholesale Schedules (`RCON`) | `2025-06-30` to `2026-03-31` (4 quarters) | 15,000 | 4,455 unique U.S. banks (`idrssd`) | 702,272 B | `347a7674d07851b6` |
| `fdic_call_reports_real.csv` | FDIC Quarterly Call Reports / SDI | `2006-06-30` to `2026-03-31` (80 quarters) | 20,000 | 500 unique U.S. banks across 48 states | 2,369,602 B | `e0811e1b1f81d8ec` |
| `bis_lbs_real.csv` | Bank for International Settlements (BIS) Locational Banking Statistics | `1977-Q4` to `2025-Q4` (193 quarters) | 15,000 | 3 reporting jurisdictions (`CHE`, `ESP`, `SGP`) × 100 counterparty ISO-3 areas | 1,688,250 B | `f0d291b3bd9dd94b` |

- **Exact FDIC Cross-Dataset Linkage:** Joining `fdic_call_reports_real.csv` and `bank_wholesale_funding_real.csv` on `(idrssd, report_date)` yields **816 exact bank-quarter observations across 212 unique U.S. banks** (203 matched banks on `2026-03-31`, of which **131** report strictly positive wholesale funding and **80** report positive fed funds or repo borrowings).
- **BIS Extract Scope Caveat:** In the staged `bis_lbs_real.csv` extract, `CHE` contributes 14,486 cross-border liability rows (`measure_code = L`), `ESP` contributes 345 cross-border claim rows (`measure_code = C`), and `SGP` contributes 169 rows. On `2025-Q4`, the network is therefore a Switzerland-centered bilateral hub (`CHE` liabilities to 86 counterparties plus `ESP` claims on 7 counterparties) rather than a globally complete BIS reporting matrix.

---

## 2. Analysis 1 — U.S. Wholesale Funding Network Evolution (`2025-Q2` to `2026-Q1`, Top $N = 500$)

Direct CLI execution: `banknet estimate --input bank_wholesale_funding_real.csv --call-reports fdic_call_reports_real.csv --date <YYYY-MM-DD> --max-banks 500 --scenarios 1000 --bootstrap 200 --seed 42`.

| Report Date | All-Bank Wholesale ($B) | Top-500 Volume $Z$ ($B) | RAS Iters / Max Resid | MinDens Edges (Density) | $\rho(\Lambda)$ (RAS) | Linear DR | Exp DR ($\alpha=1$) | Battiston DR | GLT $AV$ | MC $\mathbb{E}[AV]$ | MC $\mathrm{ES}_{95}$ (SE) | Runtime (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2025-06-30` | $475.76B | $467.29B | 104 / `8.58e-06` | 999 (0.400%) | 1.3971 | 0.7758 | 0.7758 | 0.5473 | 11.62% | 3.93% | 6.75% (`0.006%`) | 120.5 |
| `2025-09-30` | $988.53B | $935.04B | 15 / `8.46e-06` | 999 (0.400%) | 1.3748 | 0.8803 | 0.8803 | 0.4538 | 11.93% | 4.02% | 6.86% (`0.006%`) | 107.6 |
| `2025-12-31` | $857.42B | $804.05B | 12 / `3.58e-07` | 999 (0.400%) | 1.3721 | 0.9110 | 0.9110 | 0.3384 | 12.30% | 4.12% | 6.99% (`0.006%`) | 110.9 |
| `2026-03-31` | $1,035.73B | $986.97B | 15 / `6.65e-06` | 999 (0.400%) | 1.3765 | 0.8816 | 0.8816 | 0.4578 | 11.86% | 4.00% | 6.81% (`0.006%`) | 151.2 |

### Key Empirical Findings (Analysis 1)
1. **Extreme Wholesale Concentration:** On `2026-03-31`, the top 500 U.S. wholesale-funded banks hold **$986.97B** out of **$1,035.73B** across all 4,336 reporting banks (**95.3%** concentration).
2. **Supercritical Cyclic Amplification:** Across all four quarters, the leverage-matrix Perron–Frobenius spectral radius lies strictly in the supercritical regime ($\rho(\Lambda) = 1.3765 > 1$ on `2026-03-31`). Consequently, Bardoscia et al. (2015) cyclic Linear DebtRank (`0.8816`, `491` defaults) is **1.93×** larger than Battiston et al. (2012) single-pass DebtRank (`0.4578`).
3. **Sparse vs. Dense Network Parity at Exact Marginals:** Anand–Craig–von Peter Minimum-Density hits exact marginal balance (`max_row_residual = 0.00e+00`, `max_col_residual = 1.49e-08`) with only **999 links** (`0.400%` density) versus Max-Entropy RAS's **249,500 links** (`100%` off-diagonal density).
4. **Liquidity Pecking Order Mitigation:** Under a uniform `-5%` asset-class shock on the 203 Call-Report-matched banks (`2026-03-31`), liquidating most-liquid assets first (`LiquidityPeckingOrder`) cuts dynamic fire-sale aggregate vulnerability from **6.76%** to **5.48%** (**18.9% reduction**), with exact GLT additivity verification error `1.39e-17`.

---

## 3. Analysis 2 — Exact-Matched FDIC Call Reports × Wholesale Funding (`2026-03-31`, $N = 131$, Zero Imputed Ratios)

Restricting strictly to the **131 banks** observed simultaneously in both `fdic_call_reports_real.csv` and `bank_wholesale_funding_real.csv` on `2026-03-31` with strictly positive wholesale funding (total assets **$177.77B**, Tier 1 equity **$18.76B**, wholesale funding **$8.80B** = $0.96B fed funds + $0.25B repo + $7.59B FHLB advances), we apply a `10%` senior-deposit-netted asset haircut and run the compiled `banknet` binary across all four pillars.

### 3.1 Four-Pillar Summary & Numerical Verification Diagnostics

| Pillar / Diagnostic | Metric | Observed Rust Estimate |
|---|---|---:|
| **1. Reconstruction (RAS)** | Active edges / iterations / max marginal residual | 17,030 / 12 / `7.01e-11` |
| **1. Reconstruction (MinDens)** | Active edges (density) / max marginal residual | 261 (1.53%) / `5.00e-10` |
| **2. DebtRank (RAS vs MinDens)** | Linear Cyclic DR / $\rho(\Lambda)$ (RAS vs MinDens) | 0.1182 ($\rho=0.5223$) vs 0.0995 ($\rho=0.5167$) |
| **2. DebtRank (Nonlinear)** | Exponential ($\alpha=1$) DR / Battiston (2012) DR | 0.0436 / 0.0857 |
| **3. Clearing (Eisenberg-Noe)** | Total shortfall ($M) / defaults / fixed-point residual | $532.37M / 42 / `2.84e-14` |
| **3. Clearing (RV 0.85, 0.85)** | Greatest shortfall ($M) / defaults / deadweight cost ($M) | $1,053.18M / 45 / $440.14M |
| **4. Fire-Sale (GLT & Dynamic)** | Analytical $AV$ ($\rho(\mathcal{G})$) / Prop. $AV$ / Pecking $AV$ | 5.79% (0.1296) / 3.31% / 2.65% |
| **4. Fire-Sale (MC $S=1,000$)** | $\mathbb{E}[AV]$ (SE) / $\mathrm{VaR}_{95}$ / $\mathrm{ES}_{95}$ (SE) | 1.80% (`0.038%`) / 3.28% / 3.30% (`0.004%`) |
| **Identity & Runtime Check** | $|\sum_i S_i - AV|$ / total end-to-end Rust runtime | `1.39e-17` / `18.9 ms` |

### 3.2 Rogers–Veraart (2013) Bankruptcy-Cost Stress Sweep (10% Stressed Asset Haircut)

| Regime | $(\alpha, \beta)$ | Greatest Shortfall ($M) | Greatest Defaults | Ext. Cost $C_{\text{ext}}$ ($M) | IB Cost $C_{\text{ib}}$ ($M) | Least Shortfall ($M) | Multiplicity Gap $\|p^+-p^-\|_1$ ($M) | Excess Defaults |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Eisenberg-Noe (zero default cost) | `(1.00, 1.00)` | $532.37M | 42 | $0.00M | $0.00M | $532.37M | $0.0000M | 0 |
| Mild bankruptcy friction | `(0.95, 0.95)` | $703.79M | 43 | $63.99M | $81.51M | $703.79M | $0.0000M | 0 |
| Baseline Rogers-Veraart | `(0.85, 0.85)` | $1,053.18M | 45 | $198.71M | $241.43M | $1,084.91M | $31.7242M | 2 |
| Elevated fire-sale/legal friction | `(0.75, 0.75)` | $1,464.13M | 50 | $358.97M | $418.31M | $1,464.13M | $0.0000M | 0 |
| Severe crisis liquidation cost | `(0.60, 0.60)` | $3,181.89M | 62 | $770.66M | $1,124.08M | $3,181.89M | $0.0000M | 0 |

- **Empirical Bankruptcy Amplification & Lattice Multiplicity:** Moving from frictionless Eisenberg–Noe `(1.00, 1.00)` (`$532.37M`, `42` defaults) to severe crisis liquidation `(0.60, 0.60)` (`$3,181.89M`, `62` defaults) increases aggregate clearing shortfall by **5.98×**. At the baseline `(0.85, 0.85)` regime, the real `2026-03-31` FDIC balance-sheet network exhibits **genuine Knaster–Tarski equilibrium multiplicity**: the least clearing equilibrium $p^-$ generates **$31.72M** in additional payment shortfall and **2 excess coordination-failure defaults** relative to the greatest equilibrium $p^+$.

### 3.3 Top-10 Systemically Important Banks by GLT Fire-Sale Systemicness (`2026-03-31`)

| Rank | Bank Name (FDIC Call Reports) | State | IDRSSD | Total Assets ($M) | Tier 1 Equity ($M) | Leverage | Wholesale ($M) | GLT $IV_i$ | GLT $S_i$ (Share of $AV$) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | BANKUNITED, NATIONAL ASSOCIATION | FL | `3938186` | $35,341.7M | $3,317.8M | 9.65× | $1,755.0M | 6.41% | 1.238% (21.4%) |
| 2 | NBH BANK | CO | `4210227` | $12,564.5M | $1,186.6M | 9.59× | $17.0M | 6.78% | 0.465% (8.0%) |
| 3 | FIRST FOUNDATION BANK | CA | `3637685` | $11,343.5M | $1,058.4M | 9.72× | $1,417.5M | 5.76% | 0.357% (6.2%) |
| 4 | STELLAR BANK | TX | `3579589` | $10,888.5M | $1,156.0M | 8.42× | $135.0M | 5.80% | 0.341% (5.9%) |
| 5 | SMARTBANK | TN | `3532641` | $5,900.3M | $561.1M | 9.52× | $10.1M | 6.74% | 0.217% (3.7%) |
| 6 | THIRD COAST BANK | TX | `3630323` | $6,575.4M | $720.8M | 8.12× | $6.1M | 5.94% | 0.210% (3.6%) |
| 7 | CROSS RIVER BANK | NJ | `3783313` | $8,708.8M | $1,033.9M | 7.42× | $446.8M | 4.40% | 0.204% (3.5%) |
| 8 | INVESTAR BANK, NATIONAL ASSOCIATION | LA | `3449066` | $3,866.0M | $406.6M | 8.51× | $154.4M | 6.07% | 0.127% (2.2%) |
| 9 | ROYAL BUSINESS BANK | CA | `3835454` | $4,186.5M | $557.3M | 6.51× | $130.0M | 4.81% | 0.105% (1.8%) |
| 10 | HANOVER COMMUNITY BANK | NY | `3793714` | $2,369.4M | $210.2M | 10.27× | $59.8M | 7.42% | 0.097% (1.7%) |

---

## 4. Analysis 3 — Full FDIC Call Reports Panel (`2025-Q2` to `2026-Q1`, $N = 202\text{–}206$)

Direct CLI execution: `banknet estimate --input fdic_call_reports_real.csv --date <YYYY-MM-DD> --scenarios 1000 --bootstrap 200 --alpha 0.85 --beta 0.85 --seed 42`.

| Report Date | $N$ | Total Assets ($B) | $\rho(\Lambda)$ (RAS) | Linear DR | Exp DR ($\alpha=1$) | EN Shortfall ($M) | RV(0.85) Shortfall ($M) | Defaults (EN/RV) | GLT $AV$ | MC $\mathrm{ES}_{95}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2025-06-30` | 206 | $286.18B | 0.8135 | 0.5280 | 0.1249 | $0.00M | $0.00M | 0 / 0 | 9.68% | 6.55% |
| `2025-09-30` | 203 | $290.38B | 0.8408 | 0.5700 | 0.1273 | $0.00M | $0.00M | 0 / 0 | 9.86% | 6.64% |
| `2025-12-31` | 202 | $297.21B | 0.9548 | 0.6107 | 0.1065 | $598.43M | $742.69M | 2 / 2 | 10.10% | 6.72% |
| `2026-03-31` | 203 | $300.98B | 0.9875 | 0.6319 | 0.1224 | $693.09M | $864.18M | 1 / 1 | 9.69% | 6.52% |

- **Near-Critical DebtRank & Bankruptcy Cost Amplification (`2026-03-31`):** The 203-bank Call Reports network sits right below the stability boundary ($\rho(\Lambda) = 0.9875 < 1$), producing strong separation between linear cyclic contagion (`0.6319`) and convex exponential attenuation (`0.1224`). Under clearing, bankruptcy friction $(\alpha, \beta) = (0.85, 0.85)$ amplifies total interbank shortfall from **$693.09M** (Eisenberg–Noe) to **$864.18M** (**+24.7%**, comprising $129.17M external and $41.91M interbank deadweight loss).

---

## 5. Analysis 4 — BIS Locational Banking Statistics Cross-Border Network (`2024-Q4` to `2025-Q4`)

Direct CLI execution: `banknet estimate --input bis_lbs_real.csv --date <YYYY-Q#> --scenarios 1000 --bootstrap 200 --alpha 0.85 --beta 0.85 --seed 42`.

| Quarter | Jurisdictions $N$ | Cross-Border Volume $Z$ ($B) | RAS Edges (Max Resid) | MinDens Edges (Density) | RAS Linear DR | MinDens Linear DR | Prop. Fire-Sale $AV$ | Pecking $AV$ | MC $\mathrm{ES}_{95}$ |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `2024-Q4` | 94 | $593.25B | 8,742 (`1.38e-08`) | 187 (2.14%) | 0.6256 | 0.5330 | 6.21% | 1.45% | 6.22% |
| `2025-Q2` | 96 | $640.35B | 9,120 (`2.33e-10`) | 191 (2.09%) | 0.6304 | 0.5373 | 6.21% | 1.45% | 6.22% |
| `2025-Q3` | 95 | $633.98B | 8,930 (`1.46e-10`) | 189 (2.12%) | 0.6294 | 0.5461 | 6.21% | 1.45% | 6.22% |
| `2025-Q4` | 94 | $631.35B | 8,742 (`4.07e-10`) | 187 (2.14%) | 0.6269 | 0.5428 | 6.21% | 1.45% | 6.22% |

### Top-10 Observed Bilateral Cross-Border Positions in `bis_lbs_real.csv` (`2025-Q4`)

| Rank | Reporting Area | Counterparty Area | Measure | Position (USD Billions) |
|---:|---|---|---|---:|
| 1 | `CHE` (Switzerland) | `GBR` (United Kingdom) | cross-border liabilities (`L`) | $182.83B |
| 2 | `CHE` (Switzerland) | `FRA` (France) | cross-border liabilities (`L`) | $76.60B |
| 3 | `CHE` (Switzerland) | `DEU` (Germany) | cross-border liabilities (`L`) | $65.42B |
| 4 | `CHE` (Switzerland) | `GGY` (Guernsey) | cross-border liabilities (`L`) | $49.88B |
| 5 | `CHE` (Switzerland) | `HKG` (Hong Kong SAR) | cross-border liabilities (`L`) | $37.18B |
| 6 | `CHE` (Switzerland) | `CYP` (Cyprus) | cross-border liabilities (`L`) | $28.25B |
| 7 | `CHE` (Switzerland) | `ITA` (Italy) | cross-border liabilities (`L`) | $22.01B |
| 8 | `CHE` (Switzerland) | `JEY` (Jersey) | cross-border liabilities (`L`) | $18.89B |
| 9 | `CHE` (Switzerland) | `BHS` (The Bahamas) | cross-border liabilities (`L`) | $16.45B |
| 10 | `CHE` (Switzerland) | `CYM` (Cayman Islands) | cross-border liabilities (`L`) | $13.87B |

- **Hub-and-Spoke Reconstruction Divergence (`2025-Q4`):** Because cross-border liabilities are heavily concentrated in a single reporting hub (`CHE`), Max-Entropy RAS over-diversifies exposures across 8,742 bilateral corridors (`Linear DR = 0.6269`), whereas Anand–Craig–von Peter Minimum-Density preserves exact marginals with only **187 corridors** (`Linear DR = 0.5428`). Meanwhile, Liquidity Pecking Order reduces dynamic fire-sale losses from **6.21%** to **1.45%** (**76.6% reduction**).

---

## 6. Reproducibility

```bash
# Build the zero-dependency Rust CLI
cargo build --release --bin banknet

# Re-run all 4 empirical analyses and regenerate this document
REAL_DATA_DIR=/tmp/rust-econ-fleet/real_data python3 examples/real_data_analysis.py
```
