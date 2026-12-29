# PhD Econometrics & Empirical Banking Guide: `banknet-rs`

A step-by-step methodological, econometric, and replication guide for conducting peer-reviewed systemic banking research (AER, *JF*, *JFE*, *Management Science*, *JBF*) with `banknet-rs`.

Every numerical result quoted in Section 5 comes verbatim from running `cargo run --release --example phd_replication` (`8.95 s` wall-clock on the release build, zero external dependencies). For full formal proofs and numerical stability derivations, see [`MATH_SPEC.md`](MATH_SPEC.md). For agency data schemas and sample construction rules, see [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md).

---

## 1. Purpose & End-to-End Empirical Workflow

Empirical systemic risk papers share a four-stage coupled pipeline because supervisory balance-sheet filings (FDIC/FFIEC Call Reports, BIS Locational Banking Statistics) disclose bank-level marginals $(a_i, l_i, E_i, A_i, M_{ik})$ while hiding the bilateral exposure matrix $X_{ij}$:

```text
  Regulatory Marginals (a, l, E, e, A, M)
            │
            ▼
  [Pillar 1] Network Reconstruction ─── RAS (dense max-entropy) vs. MinDens (sparse core–periphery)
            │                           + Stochastic Gibbs ensemble (link-existence probabilities)
            ▼
  [Pillar 2] DebtRank Contagion ─────── Battiston (2012), Bardoscia (2015/2016) linear/exp/power/Furfine
            │                           + Perron–Frobenius rho(Lambda) & exact Leontief Jacobian
            ▼
  [Pillar 3] Clearing & Default Costs ─ Eisenberg–Noe (1,1) vs. Rogers–Veraart (alpha, beta)
            │                           + Lattice bounds [p^-, p^+], multiplicity gap, rescue consortia
            ▼
  [Pillar 4] Fire-Sale Cascades ─────── Analytical GLT (2015) decomposition (sum S_i = AV)
            │                           + S >= 1,000 Student-t_nu MC, bootstrap CIs, Welch t, Jarque–Bera
            ▼
  Publication-Ready LaTeX booktabs Tables + Bit-Identical Replication Package
```

To reproduce all five tables in this guide from the workspace root:

```bash
cargo run --release --example phd_replication
```

The example runs in under 10 seconds with zero external crates, `#![forbid(unsafe_code)]`, zero `.unwrap()`/`.expect()` calls, and deterministic `SplitMix64` + `Xoshiro256PlusPlus` streams producing bit-identical output across machines and thread counts.

---

## 2. Mathematical Foundations & Exact Equations

### 2.1 Canonical Matrix Orientation (Zero Transpose Ambiguity)

`banknet-rs` enforces a single global convention across every estimator:

| Object | Definition | Role Across Pillars |
|---|---|---|
| $X \in \mathbb{R}_{\ge 0}^{N \times N}$ | $X_{ij}$ = lender $i$'s claim on borrower $j$, $X_{ii} = 0$ | Direct output of RAS / MinDens; DebtRank input |
| $L = X^\top$ | $L_{ij} = X_{ji}$ = obligation owed by $i$ to $j$ | Rogers–Veraart / Eisenberg–Noe clearing input |
| $a = X\mathbf{1}$ | $a_i = \sum_j X_{ij}$ (interbank assets) | Row marginal constraint; default DebtRank weight $v_i$ |
| $l = X^\top\mathbf{1} = \bar{p}$ | $l_j = \sum_i X_{ij}$ (interbank liabilities) | Column marginal constraint; nominal obligations $\bar{p}$ |
| $Z$ | $Z = \sum_i a_i = \sum_j l_j > 0$ | Total balanced interbank market volume |
| $E_i, A_i, e_i$ | Equity, total assets $A_i = a_i + e_i^A$, external assets $e_i$ | Solvency buffers & DebtRank / clearing inputs |
| $b_i$ | $b_i = (A_i - E_i) / E_i = D_i / E_i \ge 0$ | GLT (2015) debt-to-equity leverage ratio |

### 2.2 Pillar 1 — Network Reconstruction (`banknet_core::reconstruction`)

**Feasibility (Theorem 2.1, Max-Flow/Min-Cut):** The zero-diagonal transportation polytope $\mathcal{T}_0(a, l) = \{X \ge 0 : X\mathbf{1} = a,\; X^\top\mathbf{1} = l,\; X_{ii} = 0\}$ is nonempty if and only if $\sum_i a_i = \sum_j l_j = Z$ and

$$a_i + l_i \le Z \qquad \forall i \in \{1, \dots, N\}.$$

**Maximum-Entropy RAS / Sinkhorn–Knopp** (Bacharach 1965; Sinkhorn 1967; Upper & Worms 2004) minimizes generalized KL divergence $D_{\text{KL}}(X \| P) = \sum_{(i,j)\in\mathcal{E}} [X_{ij}\ln(X_{ij}/P_{ij}) - X_{ij} + P_{ij}]$ via log-domain updates (immune to $>10^6\times$ bank-size dispersion):

$$f_i^{(k+1)} = \ln a_i - \operatorname{lse}_{j\neq i}\!\bigl(\pi_{ij} + g_j^{(k)}\bigr), \qquad g_j^{(k+1)} = \ln l_j - \operatorname{lse}_{i\neq j}\!\bigl(\pi_{ij} + f_i^{(k+1)}\bigr),$$

where $\pi_{ij} = \ln P_{ij}$ and $\operatorname{lse}(z) = m + \ln\sum_r e^{z_r - m}$. On the complete off-diagonal mask, the uniform prior $P_{ij} = \mathbb{1}_{i\neq j}$ and independence prior $P_{ij} = (a_i l_j / Z)\mathbb{1}_{i\neq j}$ produce the **exact same unique minimizer**.

**Minimum-Density Reconstruction** (Anand, Craig & von Peter 2015, *JBF*) minimizes fixed link-maintenance costs plus quadratic deficits:

$$V(X) = c\sum_{i,j} \mathbb{1}(X_{ij} > 0) + \sum_{i=1}^N \Bigl[\alpha_i \bigl(AD_i(X)\bigr)^2 + \delta_i \bigl(LD_i(X)\bigr)^2\Bigr]$$

using the dissortative propensity $Q_{ij} = \max(AD_i/LD_j, LD_j/AD_i)$, Lemma 2.2 zero-diagonal augmenting 2-edge rewiring, and optional Phase B 4-cycle simulated annealing. Every basic feasible solution satisfies $\max(|\mathcal{I}_+|, |\mathcal{J}_+|) \le |E(X)| \le 2N - 1$.

### 2.3 Pillar 2 — Linear & Nonlinear DebtRank (`banknet_core::debtrank`)

Define the uncapped interbank leverage matrix $\Lambda_{ij} = X_{ij}/E_i$ (for $E_i > 0$, else $0$), capped impact matrix $W_{ij} = \min(1, \Lambda_{ij})$, and normalized economic weights $v \in \mathbb{R}_{\ge 0}^N$ ($\sum_i v_i = 1$).

- **Battiston et al. (2012) single-pass:** discrete states $s_i(t) \in \{U, D, I\}$ preventing cyclic revisits, terminating in at most $N + 1$ steps.
- **Bardoscia et al. (2015, 2016) cyclic map** (exact telescoping equivalence to the incremental recurrence, Proposition 3.1):

$$h_i(t+1) = \min\!\left(1,\; h_i(0) + \sum_{j=1}^N \Lambda_{ij}\, p\bigl(h_j(t)\bigr)\right), \qquad R(\psi) = \sum_{i=1}^N \bigl(h_i^* - h_i(0)\bigr)\, v_i.$$

Supported valuation functions:
1. Linear: $p(h) = h$ (exact Leontief inverse $h^* = (I - \Lambda)^{-1}h(0)$ when unsaturated and $\rho(\Lambda) < 1$).
2. Exponential: $p_\alpha(h) = h\exp(\alpha(h-1))$, $\alpha \ge 0$ (interpolates continuously from linear at $\alpha=0$ to default-only as $\alpha\to\infty$).
3. Power-law: $p_\gamma(h) = h^\gamma$, $\gamma \ge 1$.
4. Threshold / Furfine: $p_\tau(h) = \mathbb{1}(h \ge \tau)$, $\tau \in (0, 1]$.

Local sensitivity over unsaturated banks $\mathcal{U} = \{i : h_i^* < 1\}$ is $\partial h_{\mathcal{U}}^* / \partial h_{\mathcal{U}}(0) = (I_{|\mathcal{U}|} - \Lambda_{\mathcal{U}\mathcal{U}})^{-1}$ (`debtrank_jacobian`).

### 2.4 Pillar 3 — Clearing with Bankruptcy Default Costs (`banknet_core::clearing`)

With relative liabilities $\Pi_{ij} = L_{ij}/\bar{p}_i$ and recovery fractions $(\alpha, \beta) \in [0, 1]^2$, a Rogers & Veraart (2013, *MS*) clearing vector solves the discontinuous monotone fixed point $p = \Phi(p)$ (reducing to Eisenberg & Noe 2001 at $\alpha = \beta = 1$):

$$\Phi_i(p) = \begin{cases} \bar{p}_i & \text{if } e_i + (\Pi^\top p)_i \ge \bar{p}_i, \\ \alpha e_i + \beta (\Pi^\top p)_i & \text{if } e_i + (\Pi^\top p)_i < \bar{p}_i. \end{cases}$$

By Knaster–Tarski, the equilibrium set forms a nonempty complete lattice $[p^-, p^+]$. The Modified Fictitious Default Algorithm solves $p^+$ in at most $N$ waves via nonsingular M-matrix blocks $(I_{|\mathcal{D}|} - \beta \Pi_{\mathcal{D},\mathcal{D}}^\top) p_{\mathcal{D}} = \alpha e_{\mathcal{D}} + \beta \Pi_{\mathcal{S},\mathcal{D}}^\top \bar{p}_{\mathcal{S}}$ (with monotone Tarski fallback for singular $\beta = 1$ closed cycles). Deadweight bankruptcy costs equal

$$C_{\text{ext}} = (1 - \alpha)\sum_{i\in\mathcal{D}} e_i, \qquad C_{\text{ib}} = (1 - \beta)\sum_{i\in\mathcal{D}} (\Pi^\top p^+)_i.$$

A solvent rescue consortium $M \subseteq \mathcal{S}(p^+)$ is collectively incentive-compatible (Prop. 4.1) iff $G(M) - T_{\text{req}} > 0$, where $T_{\text{req}} = \sum_{i\in\mathcal{D}} \max(0, \bar{p}_i - e_i - (\Pi^\top \bar{p})_i)$ and $G(M) = \sum_{j\in M}\sum_{i\in\mathcal{D}} \Pi_{ij}(\bar{p}_i - p_i^+)$.

### 2.5 Pillar 4 — Fire-Sale Cascades & Monte Carlo Inference (`banknet_core::firesale`)

**Analytical single-round GLT (2015, *JFE*):** for portfolio weights $M \in \mathbb{R}_{\ge 0}^{N \times K}$, leverage $B = \operatorname{diag}(b_i)$, price-impact slopes $L_{\text{imp}} = \operatorname{diag}(\ell_k)$, and shock $f_1 \in \mathbb{R}^K$:

$$\phi_1 = A B M f_1, \qquad f_2 = L_{\text{imp}} M^\top A B M f_1, \qquad \Delta E_2 = A M f_2,$$

$$AV(f_1) = -\frac{\mathbf{1}^\top \Delta E_2}{E_{\text{tot}}}, \qquad IV_i(f_1) = -\frac{\Delta E_{2,i}}{E_i}, \qquad \sum_{i=1}^N S_i(f_1) = AV(f_1),$$

with multi-round amplification matrix $\mathcal{G} = L_{\text{imp}} M^\top A B M$ (converging linearly iff $\rho(\mathcal{G}) < 1$).

**Dynamic Monte Carlo inference** (`run_firesale_scenarios`):
- Covariance-matched Student-$t_\nu$ shocks ($\nu > 2$): $f^{(s)} = \mu_f + \sqrt{(\nu-2)/\nu}\, C z^{(s)} / \sqrt{u^{(s)}/\nu}$, where $\Sigma_f = CC^\top$ and $u^{(s)} \sim \chi^2_\nu$.
- Welford one-pass moments: Bessel $S - 1$ sample SD, adjusted Fisher–Pearson skewness $G_1$, unbiased excess kurtosis $G_2$.
- **$\text{VaR}_\alpha$:** Hyndman–Fan (1996) Type 7 quantile matching NumPy/R defaults.
- **$\text{ES}_\alpha$:** exact coherent Acerbi–Tasche (2002) tail mean over the upper $(1 - \alpha)$ probability mass.
- **Hypothesis testing & diagnostics:** unequal-variance two-sample Welch $t$-test with Welch–Satterthwaite df (`welch_t_test`), Jarque–Bera normality test (`jarque_bera_test`), and nonparametric percentile bootstrap CIs ($B$ resamples, $B - 1$ DOF SEs).

---

## 3. Identification Assumptions & Partial-Identification Strategy

| Mechanism | Key Identification Assumption | What Breaks If Violated | Recommended Robustness Check in `banknet-rs` |
|---|---|---|---|
| **Network reconstruction** | Aggregate marginals $(a, l)$ plus behavioral prior (MaxEnt vs. MinDens dissortativity) | True network lies inside $\mathcal{T}_0(a, l)$ away from both corners; single point estimate yields misleading contagion | Report **partial-identification bounds** across RAS and MinDens plus `reconstruct_min_density_ensemble` (Gibbs draws) |
| **Balance-sheet closure** | Domestic sample is a closed clearing system ($\sum a_i = \sum l_j$) | Cross-border / non-bank counterparties absorb residual imbalances, distorting domestic leverage ratios | Document proportional balancing explicitly or add an $(N+1)$-th rest-of-world sink node |
| **DebtRank valuation $p(h)$** | Loss recognition schedule maps equity loss $h_j$ to claim write-down $p(h_j)$ before default | Linear DebtRank overstates mark-to-market spillovers; Furfine ($\tau=1$) misses pre-default runs | Sweep $p(h)$ from Linear $\to$ Exp($\alpha=1, 2$) $\to$ Threshold($\tau=1$) as in Table 4 Panel A |
| **Clearing priority & costs** | Pari-passu interbank priority with proportional deadweight costs $(1-\alpha, 1-\beta)$ | Secured repo/seniority changes recovery; $\alpha,\beta < 1$ creates multiple equilibria | Report both $p^+$ and $p^-$, multiplicity gap $\Delta_1 = \|p^+ - p^- \|_1$, and sensitivity over $\alpha,\beta \in \{1.0, 0.85, 0.60\}$ |
| **GLT fire-sale elasticity** | Constant target leverage $b_i = D_i/E_i$ and exogenous linear price impact $\ell_k$ | Asymmetric deleveraging, pecking-order sales, or nonlinear impact dampen/amplify tails | Compare `Proportional` vs `LiquidityPeckingOrder`, `Linear` vs `Exponential`, and CCyB capital counterfactuals |
| **Shock distribution** | Parametric covariance-matched $\Sigma_f$ and tail index $\nu$ | Gaussian shocks severely understate crisis co-movement and tail losses | Test normality (`jarque_bera_test`), compare Normal vs Student-$t_5$, and report bootstrap CIs |

**Manski-style topology bracketing principle:** Because bilateral exposures are unobserved in public Call Reports, treat `[min(RAS, MinDens), max(RAS, MinDens)]` as an identified set rather than picking one estimator as "true." As shown in Table 3 and Table 4 below, neither RAS nor MinDens dominates on every metric or curvature regime.

---

## 4. Common Pitfalls & Reviewer 2 Defense Checklist

1. **Matrix transpose inversion ($X$ vs $X^\top$):** Confusing claims $X_{ij}$ with liabilities $L_{ij} = X_{ji}$ reverses contagion direction across DebtRank and clearing. *Defense:* `InterbankNetwork` enforces $X_{ij}$ = lender $i$'s claim on borrower $j$ everywhere, and `liabilities_matrix()` computes $L = X^\top$ internally.
2. **Reporting only Max-Entropy RAS:** RAS spreads risk across all $N(N-1)$ links (`|E| = 249,500` on `scale.csv`), creating an illusion of diversification that understates nonlinear/default-cost tail risk (`0.05723` vs `0.34687` shortfall at $\alpha=\beta=0.60$). *Defense:* Always pair RAS with MinDens and a stochastic Gibbs ensemble.
3. **Ignoring equilibrium multiplicity when $\alpha, \beta < 1$:** Reporting only $p^+$ conceals self-fulfilling bank-run equilibria. On `scale.csv` at $\alpha=\beta=0.60$, RAS shows $\Delta_1 = \|p^+ - p^-\|_1 = 211$ (massive multiplicity). *Defense:* Always call `compute_clearing_bounds`, never just `compute_clearing_vector`.
4. **Trusting bootstrap percentile CIs for Expected Shortfall at small $S$:** In Table 1, $\mathrm{ES}_{95}$ 95% CI coverage is only **0.780** at $S=100$ (5 tail draws), **0.860** at $S=250$, and **0.880** at $S=500$ before reaching **0.950** at $S=1{,}000$ (50 tail draws). *Defense:* Use $S \ge 1{,}000$ (prefer $S \ge 2{,}000$) whenever making tail-risk CI claims.
5. **Confusing `max_rounds = 1` with one fire-sale spillover round:** Round `0` is the exogenous shock $f^{(0)}$; `max_rounds = 1` records direct mark-to-market loss only. One endogenous fire-sale spillover round requires `max_rounds = 2` (default is `50`).
6. **Using dependent scenario draws in a two-sample Welch $t$-test:** Comparing baseline and policy on the *same* RNG seed violates independence and distorts the Welch standard error. *Defense:* Use distinct independent streams (`seed_base` vs `seed_alt`) for `welch_t_test`, as in Tables 2 and 5.
7. **Evaluating DebtRank in a saturated corner:** If initial equity is too thin relative to interbank assets, every bank hits $h_i^* = 1$ under both RAS and MinDens, masking structural differences (e.g., Linear DebtRank saturates at `0.8894` in Table 3 while Exp($\alpha=2$) cleanly separates RAS vs. MinDens). *Defense:* Check `num_defaults` and report nonlinear curvature alongside linear DebtRank.
8. **Silent float overflow in extreme bank-size dispersion or small-$p$ tails:** Naive multiplicative RAS underflows when FDIC bank sizes span $>10^6\times$; naive `1 - p` cancellation corrupts $p$-values near zero. *Defense:* `banknet-rs` defaults to log-domain Sinkhorn–Knopp (`RasMode::LogDomain`), Kahan–Neumaier summation, and direct lower-tail evaluations in `welch_t_test` / `jarque_bera_test`.

---

## 5. Diagnostic Interpretation & Verified Worked Results

All numbers below were generated directly by `cargo run --release --example phd_replication` (`Total elapsed: 8.95s`, Part I `8.72s`, Part II `0.23s`).

### 5.1 How to Read Key Diagnostics

| Diagnostic | Healthy / Target Range | Interpretation When Violated |
|---|---|---|
| RAS marginal residuals (`max_row_residual`, `max_col_residual`) | $\le 10^{-12}$ (scaled by $Z$) | Star boundary ($a_k + l_k = Z$) or near-infeasible marginals; inspect `NetworkMarginals::new` |
| MinDens edge count $|E|$ | $\max(|\mathcal{I}_+|,|\mathcal{J}_+|) \le |E| \le 2N - 1$ | Above $2N - 1$ indicates non-basic feasible solution |
| Spectral radius $\rho(\Lambda)$ (DebtRank) | $< 1$ (stable interior) | $\ge 1$: arbitrarily small shocks along Perron–Frobenius vector trigger cascading defaults |
| Spectral radius $\rho(\mathcal{G})$ (GLT) | $< 1$ (convergent cascade) | $\ge 1$: unbounded linear fire-sale spiral until insolvency/price-floor truncation |
| GLT additivity `|sum(S_i) - AV|` | $< 10^{-14}$ | Bug in portfolio weights or equity aggregation (`0.000e0` on `scale.csv`) |
| Clearing residual `||p - Phi(p)||_inf` | $\le 10^{-12}$ | Increase `max_iter` on singular $\beta = 1$ closed strongly connected cycles |
| Multiplicity gap $\Delta_1 = \|p^+ - p^-\|_1$ | `0` = unique equilibrium | $> 0$: self-fulfilling run equilibrium exists strictly below $p^+$ |
| MC SE Ratio (Boot SE / MC SD) | $\approx 1.00$ (`0.90–1.10`) | $< 0.90$ warns of bootstrap undercoverage in sparse extreme tails |
| Jarque–Bera $p$-value on $AV^{(s)}$ | $p < 0.05$ expected | Rejects Gaussianity; never substitute $\mu + 1.645\sigma$ parametric VaR for empirical Type 7 VaR / ES |

### 5.2 Part I — Monte Carlo Finite-Sample Study (Verified Tables 1–3)

**Table 1 — Estimator Performance** (30-bank core-periphery DGP, Student-$t_5$, $R = 200$ replications, $B = 200$ bootstrap resamples; Oracle $S = 50{,}000$: $\mathbb{E}[AV] = 0.072371$, $\mathrm{VaR}_{95} = 0.105412$, $\mathrm{ES}_{95} = 0.106110$):

| Estimator / $S$ | Bias ($\times 10^{-4}$) | RMSE ($\times 10^{-4}$) | MC SD ($\times 10^{-4}$) | Mean Boot SE ($\times 10^{-4}$) | SE Ratio | 95% CI Cov. |
|---|---:|---:|---:|---:|---:|---:|
| $\mathbb{E}[AV]$, $S = 100$ | `+0.427` | `37.209` | `37.300` | `35.971` | `0.964` | `0.945` |
| $\mathbb{E}[AV]$, $S = 250$ | `+0.197` | `22.613` | `22.669` | `22.877` | `1.009` | `0.930` |
| $\mathbb{E}[AV]$, $S = 500$ | `+0.432` | `16.327` | `16.362` | `16.182` | `0.989` | `0.945` |
| $\mathbb{E}[AV]$, $S = 1{,}000$ | `-1.000` | `12.050` | `12.039` | `11.515` | `0.957` | `0.940` |
| $\mathrm{VaR}_{95}$, $S = 100$ | `-0.968` | `3.746` | `3.628` | `4.085` | `1.126` | `0.885` |
| $\mathrm{VaR}_{95}$, $S = 250$ | `-0.254` | `2.405` | `2.398` | `2.381` | `0.993` | `0.935` |
| $\mathrm{VaR}_{95}$, $S = 500$ | `-0.115` | `1.649` | `1.649` | `1.675` | `1.016` | `0.915` |
| $\mathrm{VaR}_{95}$, $S = 1{,}000$ | `-0.032` | `1.136` | `1.139` | `1.167` | `1.025` | `0.950` |
| $\mathrm{ES}_{95}$, $S = 100$ | `-0.882` | `4.342` | `4.262` | `3.809` | `0.894` | `0.780` |
| $\mathrm{ES}_{95}$, $S = 250$ | `-0.207` | `2.847` | `2.847` | `2.497` | `0.877` | `0.860` |
| $\mathrm{ES}_{95}$, $S = 500$ | `-0.179` | `2.039` | `2.036` | `1.811` | `0.889` | `0.880` |
| $\mathrm{ES}_{95}$, $S = 1{,}000$ | `+0.013` | `1.255` | `1.258` | `1.339` | `1.064` | `0.950` |

Key takeaway: $\mathbb{E}[AV]$ RMSE shrinks at the exact theoretical $\sqrt{S}$ rate (`37.209 / 12.050 = 3.09` vs $\sqrt{10} = 3.16$). $\mathrm{ES}_{95}$ requires $S \ge 1{,}000$ for nominal 95% bootstrap percentile coverage.

**Table 2 — Two-Sample Welch $t$-Test Size & Power** ($\alpha = 0.05$, $R = 200$ replications; 95% binomial MC band around 0.050 is `[0.020, 0.080]`):

| Sample Size $S$ | Size ($\delta = 0\%$) | Power ($+1.0\%$) | Power ($+2.5\%$) | Power ($+5.0\%$) | Mean $\widehat{\Delta}_{AV}$ at $+5.0\%$ ($\times 10^{-4}$) |
|---|---:|---:|---:|---:|---:|
| $S = 100$ | `0.040` | `0.040` | `0.080` | `0.140` | `+46.564` |
| $S = 250$ | `0.055` | `0.085` | `0.120` | `0.295` | `+46.427` |
| $S = 500$ | `0.025` | `0.070` | `0.175` | `0.660` | `+51.454` |
| $S = 1{,}000$ | `0.055` | `0.080` | `0.355` | `0.845` | `+47.658` |

Key takeaway: Every empirical size falls squarely inside `[0.020, 0.080]`. Detecting a 5% uniform equity-buffer policy change with $>80\%$ power requires $S \ge 1{,}000$ scenarios (`0.845` power at $S = 1{,}000$).

**Table 3 — Reconstruction Bias on Sparse Core-Periphery Networks** ($N = 30$, $M = 40$ draws, true density `0.0910`):

| Contagion Metric | True Mean | RAS Bias | RAS RMSE | MinDens Bias | MinDens RMSE |
|---|---:|---:|---:|---:|---:|
| Linear DebtRank ($R_{\text{lin}}$) | `0.8894` | `-0.0004` | `0.0005` | `+0.0000` | `0.0000` |
| Exp DebtRank ($\alpha = 2$) | `0.1115` | `-0.0080` | `0.0103` | `+0.0217` | `0.1238` |
| RV Clearing Shortfall ($S_{\text{tot}}/Z$) | `0.1595` | `-0.0111` | `0.0267` | `+0.0140` | `0.0380` |
| Directed Edge Density | `0.0910` | `+0.9090` | — | `-0.0232` | — |

Key takeaway: RAS exhibits systematic **downward bias** on nonlinear DebtRank (`-0.0080`) and Rogers–Veraart clearing (`-0.0111`), while deterministic greedy MinDens exhibits modest **upward bias** (`+0.0217`, `+0.0140`) with higher dispersion (`RMSE = 0.1238` on Exp DebtRank)—making RAS and MinDens natural partial-identification brackets.

### 5.3 Part II — Real FDIC 2025-12-31 Replication (Verified Tables 4–5)

On `benchmarks/data/scale.csv` ($N = 500$ wholesale banks, balanced $Z = 804.0454$):
- **RAS:** `12` iterations, `249,500` active edges (`density = 1.0000`), `max_row_res = 5.969e-13`, `max_col_res = 2.842e-14`.
- **MinDens:** `999` active edges ($2N - 1$, `density = 0.0040`), `0` rewirings, `max_row_res = 7.105e-14`.
- **Gibbs MinDens ensemble** (`parity.csv`, $N = 50, M = 16$): `mean_edges = 99.12` (`std = 0.34`, `best = 99`).
- **Analytical GLT (`-5%` uniform shock):** `AV = 0.044866`, `|sum(S_i) - AV| = 0.000e0`, $\rho(\mathcal{G}) = 0.118027$. Top 5 SIBs by $S_i$: `852218` (`0.01297`), `451965` (`0.00475`), `852320` (`0.00333`), `476810` (`0.00220`), `480228` (`0.00180`).
- **Individual DebtRank SIB profile** (`parity.csv`, $N = 50$, 50% shock): top 3 are `3938186` (`0.54833`), `3637685` (`0.40821`), `3783313` (`0.15716`).
- **Rescue consortia (all solvent banks):** at $\alpha=\beta=0.85$, $T_{\text{req}} = 8.5304$ with net surplus `+13.0870` (RAS) and `+11.6078` (MinDens) — collectively incentive-compatible; at $\alpha=\beta=0.60$, net surplus rises to `+35.6309` (RAS) and `+48.6799` (MinDens).

**Table 4 — Contagion & Clearing Bounds (`scale.csv`, $N = 500$):**

| Model / Specification | RAS (`|E|=249,500`) | MinDens (`|E|=999`) | Diff (MD $-$ RAS) | $\rho(\Lambda)$ or $\Delta_1$ (RAS / MD) |
|---|---:|---:|---:|---:|
| Battiston (2012) Single-Pass | `0.112869` | `0.100667` | `-0.012202` | — |
| Bardoscia (2015) Linear | `0.167050` | `0.152679` | `-0.014371` | $\rho(\Lambda)$: `0.5722 / 0.5812` |
| Bardoscia (2016) Exp ($\alpha = 1$) | `0.057364` | `0.063527` | `+0.006164` | — |
| Bardoscia (2016) Exp ($\alpha = 2$) | `0.029163` | `0.032988` | `+0.003825` | — |
| Furfine Threshold ($\tau = 1$) | `0.000000` | `0.000000` | `+0.000000` | — |
| Eisenberg–Noe ($\alpha=\beta=1.00$) | `0.01108` (`32` def.) | `0.01096` (`32` def.) | `-0.00012` | $\Delta_1$: `0.00e0 / 0.00e0` |
| Rogers–Veraart ($\alpha=\beta=0.85$) | `0.02792` (`34` def.) | `0.03634` (`41` def.) | `+0.00842` | $\Delta_1$: `0.00e0 / 8.88e-16` |
| Rogers–Veraart ($\alpha=\beta=0.60$) | `0.05723` (`40` def.) | `0.34687` (`140` def.) | `+0.28964` | $\Delta_1$: `2.11e2 / 0.00e0` |

Note the sharp economic divergence under severe bankruptcy costs ($\alpha = \beta = 0.60$): frictionless Eisenberg–Noe yields identical default counts (`32` vs `32`), whereas Rogers–Veraart exposes both **multiplicity under RAS** ($\Delta_1 = 2.11 \times 10^2$) and **contagious collapse under MinDens** (`140` defaults vs `40`).

**Table 5 — Macroprudential Fire-Sale Policy Counterfactuals** ($N = 500$, $S = 2{,}000$ Student-$t_5$, $B = 200$; Baseline Jarque–Bera $= 179.05$, $p = 1.31 \times 10^{-39}$):

| Policy Regime | $\mathbb{E}[AV]$ | 95% Boot CI | $\mathrm{VaR}_{95}$ | $\mathrm{ES}_{95}$ | Mean Def. | Welch $t$ ($p$) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (Prop., Linear) | `0.01554` | `[0.01515, 0.01594]` | `0.02844` | `0.02866` | `2.75` | Ref. |
| Pecking-Order LCR (Linear) | `0.01562` | `[0.01509, 0.01598]` | `0.02673` | `0.02703` | `2.87` | `-0.23` (`0.8149`) |
| CCyB (+15% Equity, Linear) | `0.01220` | `[0.01186, 0.01252]` | `0.02382` | `0.02408` | `2.09` | `11.54` (`<0.0001`) |
| Combined (CCyB + Peck. + Exp.) | `0.01226` | `[0.01190, 0.01266]` | `0.02236` | `0.02264` | `1.56` | `11.36` (`<0.0001`) |

Policy insight: Liquidity pecking-order sales leave **mean** $\mathbb{E}[AV]$ unchanged (`p = 0.8149`), yet cut **tail** $\mathrm{VaR}_{95}$ by `-6.0%` and $\mathrm{ES}_{95}$ by `-5.7%`. A +15% Countercyclical Capital Buffer cuts $\mathbb{E}[AV]$ by `-21.5%` ($t = 11.54, p < 0.0001$), $\mathrm{VaR}_{95}$ by `-16.2%`, $\mathrm{ES}_{95}$ by `-16.0%`, and mean defaults by `-24.0%`. Combining CCyB, pecking-order liquidation, and exponential price impact cuts $\mathrm{VaR}_{95}$ by `-21.4%`, $\mathrm{ES}_{95}$ by `-21.0%`, and mean defaults by `-43.3%` (`2.75` $\to$ `1.56`).

Cross-engine parity check: Table 4's `RAS iterations = 12`, `MinDens edges = 999`, `Bardoscia Linear DebtRank = 0.167050`, and `GLT AV = 0.044866` agree identically with `benchmarks/results.json` and [`AUDIT_REPORT.md`](AUDIT_REPORT.md) (within `5.61e-13` across Rust, Python/NumPy, R `4.6.2`, and StataNow `19.5 SE`).

---

## 6. Migrating Existing Replication Code (Stata, R, Python $\to$ `banknet-rs`)

### 6.1 Path A — Drop-In Wrappers (Keep Your Existing Data Cleaning Pipeline)

Compile the zero-dependency binary once:

```bash
cargo build --release   # produces target/release/banknet
```

**From Stata 16+ / StataNow 19.5 (`wrappers/stata/banknet.ado`, zero SSC packages):**

*Before:* slow Mata `for` loops implementing RAS, greedy allocation, DebtRank, and Monte Carlo cascades (`~1,047 ms` on `scale.csv`, `30.7×` slower than `rust_mm4`).

*After* (**1-based** `shockbank()` indexing):

```stata
adopath + "wrappers/stata"
import delimited "benchmarks/data/scale.csv", clear

banknet interbank_assets interbank_liabilities, ///
    id(bank_id) equity(equity) extassets(external_assets) ///
    totassets(total_assets) shockvar(shock) ///
    weights(w_loans w_securities w_wholesale) ///
    scenarios(1000) bootstrap(200) alpha(0.85) beta(0.85) seed(42) ///
    parity generate(bn) replace

display "Linear DebtRank = " e(dr_linear)
display "RV shortfall    = " e(rv_hi_shortfall)
display "GLT AV          = " e(glt_av)
display "MC ES95         = " e(mc_es95_av)
```

**From R (`wrappers/r/banknet.R`, `data.table` + optional `jsonlite`):**

*After* (**1-based** `shock_bank` indexing):

```r
source("wrappers/r/banknet.R")
df <- data.table::fread("benchmarks/data/scale.csv")

res <- banknet_estimate(df, scenarios = 1000L, bootstrap = 200L,
                        alpha = 0.85, beta = 0.85, shock_bank = 1L,
                        seed = 42L, include_vectors = TRUE)
res$summary
head(res$banks)

# Single-pillar helpers:
ras <- banknet_reconstruct(df$interbank_assets, df$interbank_liabilities, method = "ras")
```

**From Python (`wrappers/python/banknet_py.py`, stdlib + NumPy only):**

*After* (**0-based** `shock_bank` indexing):

```python
import sys
sys.path.insert(0, "wrappers/python")
import banknet_py as bn

res = bn.parity("benchmarks/data/scale.csv", scenarios=1000, alpha=0.85, beta=0.85, seed=42)
ras = bn.reconstruct(a, l, method="ras")                        # (N, N) float64 ndarray
dr  = bn.debtrank(ras["matrix"], variant="linear", shock_bank=0)
clr = bn.clearing(ras["matrix"], alpha=0.85, beta=0.85, bounds=True)
```

Verify wrapper parity against the Python oracle on any host with `PYTHONPATH=wrappers/python python3 -m doctest -v wrappers/python/banknet_py.py` and `python3 benchmarks/compare_parity.py`.

### 6.2 Path B — Native Rust API Migration Table

For full simulation studies (like the $4 \times 200 \times 200 = 160{,}000$ bootstrap draws in `examples/phd_replication.rs`), migrate directly to `banknet_core`:

| Stata / Mata | R (`Matrix` / base) | Python (`numpy` / `scipy`) | `banknet_core` (Pure Rust) |
|---|---|---|---|
| Manual IPF loop | `ipfp` / Sinkhorn loop | Custom RAS loop | `reconstruct_max_entropy_ras(&m, &RasConfig::default())` |
| Custom greedy Mata | Nested `which.max()` loop | Nested `np.argmax()` loop | `reconstruct_min_density(&m, &MinDensConfig::default())` |
| Manual MC MinDens | `parallel::mclapply` | `multiprocessing` | `reconstruct_min_density_ensemble(&m, &cfg, draws)` |
| Manual DebtRank loop | `for` loop on `Lambda` | `while` loop on `Lambda` | `compute_debtrank(&net, &shock, &DebtRankConfig::default())` |
| `lusolve()` MFDA | `solve()` MFDA | `scipy.linalg.solve` MFDA | `compute_clearing_bounds(&net, alpha, beta, 1e-12)` |
| Matrix `A*B*M*f1` | `%*%` GLT equations | `@` GLT equations | `run_firesale_linear_glt(&portfolio, &shock)` |
| `simulate` / `bootstrap` | `mclapply` + `quantile` | `default_rng` + `np.quantile` | `run_firesale_scenarios(&portfolio, &cfg, &spec)` |
| `ttest x == y, unequal` | `t.test(x, y, var.equal=F)` | `scipy.stats.ttest_ind(equal_var=False)` | `welch_t_test(&sample_a, &sample_b)` |
| `sktest` / `jb` | `tseries::jarque.bera.test` | `scipy.stats.jarque_bera` | `jarque_bera_test(&values)` |

### 6.3 Journal Data Editor Reproducibility Checklist (AEA / *JFE* / *Econometrica*)

1. Pin the exact commit/version of `banknet-rs` (`0.1.0`) and `rustc` version (`rustc --version`).
2. Record every `master_seed`, `alpha`, `beta`, `shock_bank`, `df`, `scenarios`, `bootstrap_resamples`, and marginal balancing rule (`scale_a`/`scale_l` vs. rest-of-world node).
3. Include `benchmarks/data/*.csv` provenance or FDIC/BIS pull scripts with report dates (`2025-12-31`).
4. Run `bash scripts/verify.sh` and `cargo run --release --example phd_replication` on a clean checkout to confirm bit-identical LaTeX tables and exit code `0`.

---

## 7. Key References

1. Acerbi, C., & Tasche, D. (2002). On the coherence of expected shortfall. *Journal of Banking & Finance*, 26(7), 1487–1503.
2. Anand, K., Craig, B., & von Peter, G. (2015). Filling in the blanks: Network structure and interbank clearing. *Journal of Banking & Finance*, 51, 49–60.
3. Bacharach, M. (1965). Estimating nonnegative matrices from marginal data. *International Economic Review*, 6(3), 294–310.
4. Bardoscia, M., Battiston, S., Caccioli, F., & Caldarelli, G. (2015). DebtRank: A microscopic foundation for shock propagation. *PLoS ONE*, 10(6), e0130406.
5. Bardoscia, M., Caccioli, F., Perotti, J. I., Vivaldo, G., & Caldarelli, G. (2016). Distress propagation in complex networks: The case of non-linear DebtRank. *PLoS ONE*, 11(10), e0163825.
6. Battiston, S., Puliga, M., Kaushik, R., Tasca, P., & Caldarelli, G. (2012). DebtRank: Too central to fail? Financial networks, the FED and systemic risk. *Scientific Reports*, 2, 541.
7. Duarte, F., & Eisenbach, T. M. (2021). Fire-sale spillovers and systemic risk. *Journal of Finance*, 76(3), 1251–1294.
8. Eisenberg, L., & Noe, T. H. (2001). Systemic risk in financial systems. *Management Science*, 47(2), 236–249.
9. Greenwood, R., Landier, A., & Thesmar, D. (2015). Vulnerable banks. *Journal of Financial Economics*, 115(3), 471–485.
10. Hyndman, R. J., & Fan, Y. (1996). Sample quantiles in statistical packages. *The American Statistician*, 50(4), 361–365.
11. Rogers, L. C. G., & Veraart, L. A. M. (2013). Failure and rescue in an interbank network. *Management Science*, 59(4), 882–898.
12. Sinkhorn, R. (1967). Diagonal equivalence to matrices with prescribed row and column sums. *The American Mathematical Monthly*, 74(4), 402–405.
13. Upper, C., & Worms, A. (2004). Estimating bilateral exposures in the German interbank market: Is there a danger of contagion? *European Economic Review*, 48(4), 827–849.
