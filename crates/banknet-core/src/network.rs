//! Interbank financial network data structures, marginal feasibility validation,
//! and topological summary statistics.
//!
//! Enforces the canonical matrix orientation across all models:
//! $X_{ij} \ge 0$ is the bilateral claim of lender $i$ on borrower $j$, with $X_{ii} = 0$,
//! row sums $a_i = \sum_j X_{ij}$ (interbank assets), and column sums $l_j = \sum_i X_{ij}$
//! (interbank liabilities).

use crate::error::{BanknetError, Result};
use crate::linalg::{neumaier_sum, validate_finite_slice, Matrix};

/// Balance-sheet snapshot for a single bank $i \in \{0, \dots, N - 1\}$.
#[derive(Debug, Clone, PartialEq)]
pub struct BankBalanceSheet {
    /// Institution identifier (e.g., FDIC `idrssd` or synthetic label).
    pub id: String,
    /// Optional human-readable institution name.
    pub name: String,
    /// Total interbank claims (assets) $a_i = \sum_j X_{ij} \ge 0$.
    pub interbank_assets: f64,
    /// Total interbank obligations (liabilities) $l_i = \sum_j X_{ji} \ge 0$.
    pub interbank_liabilities: f64,
    /// External (non-interbank) assets $e_i^A \ge 0$.
    pub external_assets: f64,
    /// External (non-interbank) liabilities $e_i^L \ge 0$.
    pub external_liabilities: f64,
}

impl BankBalanceSheet {
    /// Total assets $A_i = a_i + e_i^A$.
    #[must_use]
    pub fn total_assets(&self) -> f64 {
        self.interbank_assets + self.external_assets
    }

    /// Total debt / liabilities $D_i = l_i + e_i^L$.
    #[must_use]
    pub fn total_liabilities(&self) -> f64 {
        self.interbank_liabilities + self.external_liabilities
    }

    /// Book / Tier 1 equity $E_i = A_i - D_i$.
    #[must_use]
    pub fn equity(&self) -> f64 {
        self.total_assets() - self.total_liabilities()
    }

    /// Debt-to-equity leverage $b_i = D_i / E_i$ (Greenwood–Landier–Thesmar convention),
    /// returning `None` if $E_i \le 0$.
    #[must_use]
    pub fn debt_to_equity(&self) -> Option<f64> {
        let eq = self.equity();
        (eq > 0.0).then_some(self.total_liabilities() / eq)
    }

    /// Asset-to-equity leverage $A_i / E_i = 1 + b_i$, returning `None` if $E_i \le 0$.
    #[must_use]
    pub fn asset_to_equity(&self) -> Option<f64> {
        let eq = self.equity();
        (eq > 0.0).then_some(self.total_assets() / eq)
    }
}

/// Prescribed interbank asset and liability marginals $(a, l) \in \mathbb{R}_{\ge 0}^N \times \mathbb{R}_{\ge 0}^N$
/// defining the zero-diagonal transportation polytope $\mathcal{T}_0(a, l)$.
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkMarginals {
    /// Optional bank identifiers (length $N$).
    pub bank_ids: Vec<String>,
    /// Interbank asset marginals $a_i \ge 0$ (row sums of claims matrix $X$).
    pub assets: Vec<f64>,
    /// Interbank liability marginals $l_j \ge 0$ (column sums of claims matrix $X$).
    pub liabilities: Vec<f64>,
}

impl NetworkMarginals {
    /// Constructs and validates balanced zero-diagonal feasible marginals.
    ///
    /// Verifies:
    /// 1. `assets.len() == liabilities.len() >= 2`.
    /// 2. All entries are finite and nonnegative.
    /// 3. Total volume balance $|\sum_i a_i - \sum_j l_j| \le \text{balance\_tol} \cdot \max(1, Z)$.
    /// 4. Zero-diagonal transportation polytope feasibility (Theorem 2.1): $a_i + l_i \le Z + \text{tol}$ for all $i$.
    ///
    /// # Errors
    /// Returns [`BanknetError`] if any feasibility invariant is violated.
    pub fn new(
        assets: Vec<f64>,
        liabilities: Vec<f64>,
        bank_ids: Option<Vec<String>>,
        balance_tol: f64,
    ) -> Result<Self> {
        let n = assets.len();
        if n < 2 {
            return Err(BanknetError::InvalidNetwork {
                reason: format!("interbank network requires at least 2 banks, got {n}"),
            });
        }
        if liabilities.len() != n {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("liabilities length {n}"),
                actual: format!("{}", liabilities.len()),
            });
        }
        if !balance_tol.is_finite() || balance_tol < 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "balance_tol",
                value: balance_tol,
                reason: "balance tolerance must be finite and nonnegative",
            });
        }
        let ids = match bank_ids {
            Some(ids) => {
                if ids.len() != n {
                    return Err(BanknetError::DimensionMismatch {
                        expected: format!("bank_ids length {n}"),
                        actual: format!("{}", ids.len()),
                    });
                }
                ids
            }
            None => (0..n).map(|i| format!("BANK_{i:04}")).collect(),
        };

        validate_finite_slice(&assets, "NetworkMarginals::assets")?;
        validate_finite_slice(&liabilities, "NetworkMarginals::liabilities")?;

        for (i, &a) in assets.iter().enumerate() {
            if a < 0.0 {
                return Err(BanknetError::NegativeMarginal {
                    side: "assets",
                    index: i,
                    value: a,
                });
            }
        }
        for (i, &l) in liabilities.iter().enumerate() {
            if l < 0.0 {
                return Err(BanknetError::NegativeMarginal {
                    side: "liabilities",
                    index: i,
                    value: l,
                });
            }
        }

        let sum_a = neumaier_sum(&assets);
        let sum_l = neumaier_sum(&liabilities);
        let z = 0.5 * (sum_a + sum_l);
        let diff = (sum_a - sum_l).abs();
        let allowed = if z > 0.0 {
            balance_tol * z
        } else {
            balance_tol
        };
        if diff > allowed {
            return Err(BanknetError::MarginalImbalance {
                asset_sum: sum_a,
                liability_sum: sum_l,
                diff,
                tolerance: allowed,
            });
        }

        for i in 0..n {
            let self_sum = assets[i] + liabilities[i];
            if self_sum > z + allowed {
                return Err(BanknetError::InfeasibleMarginals {
                    reason: format!(
                        "bank {i} ({}) violates zero-diagonal feasibility: a_i + l_i = {self_sum:.12e} > Z = {z:.12e}",
                        ids[i]
                    ),
                });
            }
        }

        Ok(Self {
            bank_ids: ids,
            assets,
            liabilities,
        })
    }

    /// Number of banks $N$.
    #[must_use]
    pub fn len(&self) -> usize {
        self.assets.len()
    }

    /// Returns `true` if there are zero banks (always `false` after validated construction).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }

    /// Total interbank market volume $Z = \sum_{i=1}^N a_i$.
    #[must_use]
    pub fn total_volume(&self) -> f64 {
        neumaier_sum(&self.assets)
    }
}

/// Complete interbank financial network consisting of a validated zero-diagonal
/// bilateral claims matrix $X \in \mathbb{R}_{\ge 0}^{N \times N}$ plus per-bank
/// equity, external assets, and total assets.
#[derive(Debug, Clone, PartialEq)]
pub struct InterbankNetwork {
    /// Bank identifiers (length $N$).
    pub bank_ids: Vec<String>,
    /// Bilateral claims matrix $X$ ($N \times N$), where $X_{ij} \ge 0$ is lender $i$'s claim on borrower $j$ and $X_{ii} = 0$.
    pub claims: Matrix,
    /// Initial bank equity $E_i$ (Tier 1 or book capital) used by DebtRank.
    pub equity: Vec<f64>,
    /// External (non-interbank) assets $e_i \ge 0$ used by Rogers–Veraart clearing.
    pub external_assets: Vec<f64>,
    /// Total assets $A_i \ge a_i$ (used for asset-weighted DebtRank and balance-sheet reporting).
    pub total_assets: Vec<f64>,
}

impl InterbankNetwork {
    /// Constructs and validates an [`InterbankNetwork`].
    ///
    /// # Errors
    /// Returns [`BanknetError`] if matrix dimensions disagree, entries are negative or non-finite,
    /// or the diagonal is non-zero beyond `1e-15`.
    pub fn new(
        claims: Matrix,
        equity: Vec<f64>,
        external_assets: Vec<f64>,
        total_assets: Option<Vec<f64>>,
        bank_ids: Option<Vec<String>>,
    ) -> Result<Self> {
        if !claims.is_square() {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("square claims matrix ({0} x {0})", claims.nrows()),
                actual: format!("{} x {}", claims.nrows(), claims.ncols()),
            });
        }
        let n = claims.nrows();
        if n < 2 {
            return Err(BanknetError::InvalidNetwork {
                reason: format!("interbank network requires at least 2 banks, got {n}"),
            });
        }
        if equity.len() != n {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("equity length {n}"),
                actual: format!("{}", equity.len()),
            });
        }
        if external_assets.len() != n {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("external_assets length {n}"),
                actual: format!("{}", external_assets.len()),
            });
        }
        validate_finite_slice(claims.as_slice(), "InterbankNetwork::claims")?;
        validate_finite_slice(&equity, "InterbankNetwork::equity")?;
        validate_finite_slice(&external_assets, "InterbankNetwork::external_assets")?;

        let claims_data = claims.as_slice();
        for (i, &ext_a) in external_assets.iter().enumerate() {
            let row_off = i * n;
            let diag = claims_data[row_off + i];
            if diag.abs() > 1e-15 {
                return Err(BanknetError::ZeroDiagonalViolation {
                    index: i,
                    value: diag,
                });
            }
            if ext_a < 0.0 {
                return Err(BanknetError::InvalidParameter {
                    name: "external_assets",
                    value: ext_a,
                    reason: "external assets must be nonnegative",
                });
            }
            for &xij in &claims_data[row_off..row_off + n] {
                if xij < 0.0 {
                    return Err(BanknetError::InvalidParameter {
                        name: "claims",
                        value: xij,
                        reason: "bilateral claims must be nonnegative",
                    });
                }
            }
        }

        let tot_assets = match total_assets {
            Some(ta) => {
                if ta.len() != n {
                    return Err(BanknetError::DimensionMismatch {
                        expected: format!("total_assets length {n}"),
                        actual: format!("{}", ta.len()),
                    });
                }
                validate_finite_slice(&ta, "InterbankNetwork::total_assets")?;
                ta
            }
            None => {
                let ib_assets = claims.row_sums();
                (0..n).map(|i| ib_assets[i] + external_assets[i]).collect()
            }
        };

        let ids = match bank_ids {
            Some(ids) => {
                if ids.len() != n {
                    return Err(BanknetError::DimensionMismatch {
                        expected: format!("bank_ids length {n}"),
                        actual: format!("{}", ids.len()),
                    });
                }
                ids
            }
            None => (0..n).map(|i| format!("BANK_{i:04}")).collect(),
        };

        Ok(Self {
            bank_ids: ids,
            claims,
            equity,
            external_assets,
            total_assets: tot_assets,
        })
    }

    /// Number of banks $N$.
    #[must_use]
    pub fn num_banks(&self) -> usize {
        self.claims.nrows()
    }

    /// Interbank asset marginals $a_i = \sum_j X_{ij}$.
    #[must_use]
    pub fn interbank_assets(&self) -> Vec<f64> {
        self.claims.row_sums()
    }

    /// Interbank liability marginals $l_j = \sum_i X_{ij} = \bar{p}_j$.
    #[must_use]
    pub fn interbank_liabilities(&self) -> Vec<f64> {
        self.claims.col_sums()
    }

    /// Bilateral nominal liabilities matrix $L = X^\top$ (Rogers–Veraart convention).
    #[must_use]
    pub fn liabilities_matrix(&self) -> Matrix {
        self.claims.transpose()
    }

    /// Computes topological summary statistics of the bilateral claims matrix $X$.
    ///
    /// # Errors
    /// Propagates checked matrix indexing errors.
    pub fn topology_metrics(&self, edge_threshold: f64) -> Result<NetworkTopologyMetrics> {
        let n = self.num_banks();
        let max_edges = n * (n - 1);
        let mut active_edges = 0usize;
        let mut reciprocal_edges = 0usize;
        let mut out_deg = vec![0usize; n];
        let mut in_deg = vec![0usize; n];
        let mut total_weight = 0.0_f64;

        let claims_data = self.claims.as_slice();
        for (i, out_d) in out_deg.iter_mut().enumerate() {
            let row_off = i * n;
            for (j, in_d) in in_deg.iter_mut().enumerate() {
                if i == j {
                    continue;
                }
                let xij = claims_data[row_off + j];
                if xij > edge_threshold {
                    active_edges += 1;
                    *out_d += 1;
                    *in_d += 1;
                    total_weight += xij;
                    if claims_data[j * n + i] > edge_threshold {
                        reciprocal_edges += 1;
                    }
                }
            }
        }

        let density = if max_edges > 0 {
            (active_edges as f64) / (max_edges as f64)
        } else {
            0.0
        };
        let reciprocity = if active_edges > 0 {
            (reciprocal_edges as f64) / (active_edges as f64)
        } else {
            0.0
        };

        // Herfindahl-Hirschman Index (HHI) of interbank asset shares.
        let a = self.interbank_assets();
        let sum_a = neumaier_sum(&a);
        let mut hhi = 0.0_f64;
        if sum_a > 0.0 {
            for &ai in &a {
                let s = ai / sum_a;
                hhi += s * s;
            }
        }

        // Newman degree assortativity across directed links (out-degree of source vs in-degree of target)
        // using centered two-pass sums to avoid catastrophic cancellation on regular / complete RAS graphs.
        let assortativity = if active_edges >= 2 {
            let mut sum_x = 0.0_f64;
            let mut sum_y = 0.0_f64;
            let m = active_edges as f64;
            for (i, &od) in out_deg.iter().enumerate() {
                let row_off = i * n;
                for (j, &id) in in_deg.iter().enumerate() {
                    if i != j && claims_data[row_off + j] > edge_threshold {
                        sum_x += od as f64;
                        sum_y += id as f64;
                    }
                }
            }
            let mx = sum_x / m;
            let my = sum_y / m;
            let mut s_xy = 0.0_f64;
            let mut s_xx = 0.0_f64;
            let mut s_yy = 0.0_f64;
            for (i, &od) in out_deg.iter().enumerate() {
                let row_off = i * n;
                let dx = (od as f64) - mx;
                for (j, &id) in in_deg.iter().enumerate() {
                    if i != j && claims_data[row_off + j] > edge_threshold {
                        let dy = (id as f64) - my;
                        s_xy += dx * dy;
                        s_xx += dx * dx;
                        s_yy += dy * dy;
                    }
                }
            }
            let var_scale = 1e-15 * m * (mx * mx + my * my).max(1.0);
            if s_xx > var_scale && s_yy > var_scale {
                Some((s_xy / (s_xx * s_yy).sqrt()).clamp(-1.0, 1.0))
            } else {
                None
            }
        } else {
            None
        };

        Ok(NetworkTopologyMetrics {
            num_banks: n,
            active_edges,
            density,
            reciprocity,
            total_volume: total_weight,
            asset_hhi: hhi,
            degree_assortativity: assortativity,
        })
    }
}

/// Topological summary metrics for a reconstructed or empirical interbank claims network.
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkTopologyMetrics {
    /// Number of banks $N$.
    pub num_banks: usize,
    /// Count of directed edges with $X_{ij} > \text{threshold}$.
    pub active_edges: usize,
    /// Directed edge density $|E| / [N(N - 1)]$.
    pub density: f64,
    /// Fraction of directed edges $(i, j)$ for which the reverse link $(j, i)$ is also active.
    pub reciprocity: f64,
    /// Total interbank exposure volume $\sum_{i \neq j} X_{ij}$.
    pub total_volume: f64,
    /// Herfindahl–Hirschman Index $\sum_i (a_i / Z)^2 \in [1/N, 1]$.
    pub asset_hhi: f64,
    /// Directed degree assortativity coefficient (negative indicates core–periphery dissortativity).
    pub degree_assortativity: Option<f64>,
}
