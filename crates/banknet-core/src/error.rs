//! Error types and `Result` alias for `banknet-core`.
//!
//! All public functions in `banknet-core` return [`Result<T>`] and never panic via
//! `unwrap()` or `expect()` on invalid numerical, topological, or I/O inputs.

use std::fmt;
use std::io;

/// Convenience result alias returning [`BanknetError`] on failure.
pub type Result<T> = std::result::Result<T, BanknetError>;

/// Unified error type for interbank network reconstruction, contagion propagation,
/// clearing payment computation, fire-sale cascades, linear algebra, and I/O.
#[derive(Debug, Clone, PartialEq)]
pub enum BanknetError {
    /// Matrix or vector dimensions do not match the mathematical contract.
    DimensionMismatch {
        /// Human-readable description of the expected dimension or shape.
        expected: String,
        /// Human-readable description of the observed dimension or shape.
        actual: String,
    },
    /// A configuration or model parameter falls outside its valid domain.
    InvalidParameter {
        /// Name of the invalid parameter.
        name: &'static str,
        /// Provided numeric value.
        value: f64,
        /// Explanation of the domain requirement.
        reason: &'static str,
    },
    /// Encountered `NaN` or `±Inf` in input data or an intermediate state.
    NonFiniteValue {
        /// Contextual label identifying where the non-finite value occurred.
        context: &'static str,
        /// Flat element index (or row/bank index) of the offending value.
        index: usize,
    },
    /// Encountered a strictly negative interbank asset or liability marginal.
    NegativeMarginal {
        /// Whether the violation is on the `"assets"` or `"liabilities"` side.
        side: &'static str,
        /// Bank index.
        index: usize,
        /// Observed negative value.
        value: f64,
    },
    /// Total interbank assets and total interbank liabilities disagree beyond tolerance.
    MarginalImbalance {
        /// Sum of interbank asset marginals $\sum_i a_i$.
        asset_sum: f64,
        /// Sum of interbank liability marginals $\sum_j l_j$.
        liability_sum: f64,
        /// Absolute discrepancy $|\sum_i a_i - \sum_j l_j|$.
        diff: f64,
        /// Allowed tolerance.
        tolerance: f64,
    },
    /// Prescribed marginals admit no zero-diagonal nonnegative matrix (violates $a_i + l_i \le Z$).
    InfeasibleMarginals {
        /// Detailed explanation including the violating bank index and excess.
        reason: String,
    },
    /// A bilateral interbank exposure matrix contains a non-zero diagonal entry ($X_{ii} \neq 0$).
    ZeroDiagonalViolation {
        /// Bank index $i$ where $X_{ii} \neq 0$.
        index: usize,
        /// Observed diagonal value.
        value: f64,
    },
    /// Linear system or Cholesky factorization failed due to singularity or non-SPD matrix.
    SingularMatrix {
        /// Context identifying the factorization or linear solve.
        context: &'static str,
        /// Magnitude of the offending pivot or diagonal entry.
        pivot: f64,
    },
    /// Iterative algorithm failed to satisfy its residual tolerance within the iteration budget.
    ConvergenceFailure {
        /// Name of the iterative algorithm.
        algorithm: &'static str,
        /// Number of iterations executed.
        iterations: usize,
        /// Final achieved residual norm.
        residual: f64,
        /// Target convergence tolerance.
        tolerance: f64,
    },
    /// Input dataset, matrix, or scenario collection is empty.
    EmptyInput {
        /// Contextual label identifying the empty input.
        context: &'static str,
    },
    /// Network or balance-sheet invariants are violated.
    InvalidNetwork {
        /// Description of the structural violation.
        reason: String,
    },
    /// Filesystem or stream I/O failure.
    IoError {
        /// Contextual label for the I/O operation.
        context: String,
        /// Underlying [`std::io::ErrorKind`].
        kind: io::ErrorKind,
        /// Error message captured from [`std::io::Error`].
        message: String,
    },
    /// CSV or text parsing error with 1-based line number and column name.
    ParseError {
        /// 1-based line number in the input file or stream.
        line: usize,
        /// Column name or field index where parsing failed.
        column: String,
        /// Description of the parse failure.
        message: String,
    },
    /// Feature scaffolded in Stage 1 and scheduled for numerical implementation in Stage 2.
    NotImplemented {
        /// Identifier of the unimplemented algorithm or routine.
        feature: &'static str,
    },
}

impl BanknetError {
    /// Constructs an [`BanknetError::IoError`] with contextual information.
    #[must_use]
    pub fn io(context: impl Into<String>, err: io::Error) -> Self {
        Self::IoError {
            context: context.into(),
            kind: err.kind(),
            message: err.to_string(),
        }
    }
}

impl fmt::Display for BanknetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidParameter {
                name,
                value,
                reason,
            } => write!(f, "invalid parameter `{name}` = {value}: {reason}"),
            Self::NonFiniteValue { context, index } => {
                write!(f, "non-finite value in {context} at index {index}")
            }
            Self::NegativeMarginal { side, index, value } => {
                write!(f, "negative {side} marginal at bank {index}: {value}")
            }
            Self::MarginalImbalance {
                asset_sum,
                liability_sum,
                diff,
                tolerance,
            } => write!(
                f,
                "marginal imbalance: sum(assets)={asset_sum:.12e}, sum(liabilities)={liability_sum:.12e}, diff={diff:.12e} > tol={tolerance:.12e}"
            ),
            Self::InfeasibleMarginals { reason } => {
                write!(f, "infeasible zero-diagonal marginals: {reason}")
            }
            Self::ZeroDiagonalViolation { index, value } => {
                write!(f, "non-zero diagonal entry X[{index},{index}] = {value}")
            }
            Self::SingularMatrix { context, pivot } => {
                write!(f, "singular or non-SPD matrix in {context} (pivot={pivot:.6e})")
            }
            Self::ConvergenceFailure {
                algorithm,
                iterations,
                residual,
                tolerance,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iterations (residual={residual:.6e}, tol={tolerance:.6e})"
            ),
            Self::EmptyInput { context } => write!(f, "empty input in {context}"),
            Self::InvalidNetwork { reason } => write!(f, "invalid interbank network: {reason}"),
            Self::IoError {
                context,
                kind,
                message,
            } => write!(f, "I/O error during {context} ({kind:?}): {message}"),
            Self::ParseError {
                line,
                column,
                message,
            } => write!(f, "parse error at line {line}, column `{column}`: {message}"),
            Self::NotImplemented { feature } => {
                write!(f, "feature `{feature}` is scaffolded for Stage 2 implementation")
            }
        }
    }
}

impl std::error::Error for BanknetError {}
