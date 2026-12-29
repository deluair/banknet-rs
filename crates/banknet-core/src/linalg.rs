//! Numerically stable dense linear algebra, compensated summation, online moments,
//! log-domain utilities, LU decomposition with scaled partial pivoting, Cholesky
//! factorization, and Perron–Frobenius spectral radius estimation.
//!
//! Built strictly on Rust `std` with zero external dependencies and zero `unwrap()`/`expect()`.

use crate::error::{BanknetError, Result};

/// Branchless exact Knuth/Møller TwoSum accumulator update (zero branches, auto-vectorizable).
#[inline(always)]
pub(crate) fn two_sum_step(sum: &mut f64, c: &mut f64, x: f64) {
    let s = *sum;
    let t = s + x;
    let v = t - s;
    *c += (s - (t - v)) + (x - v);
    *sum = t;
}

/// Single-step Kahan–Babuška–Neumaier accumulator update (implemented via branchless TwoSum).
#[inline(always)]
pub(crate) fn neumaier_step(sum: &mut f64, c: &mut f64, x: f64) {
    two_sum_step(sum, c, x);
}

/// Kahan–Babuška–Neumaier compensated summation of a slice of `f64` values,
/// using 4x unrolled branchless TwoSum lanes for SIMD / superscalar throughput
/// on Apple Silicon NEON and x86_64 AVX2 without sacrificing $O(\varepsilon_{\text{mach}})$ accuracy.
#[must_use]
pub fn neumaier_sum(values: &[f64]) -> f64 {
    let mut s = [0.0_f64; 4];
    let mut c = [0.0_f64; 4];

    let (chunks, rem) = values.as_chunks::<4>();
    for chunk in chunks {
        for lane in 0..4 {
            let x = chunk[lane];
            let sl = s[lane];
            let t = sl + x;
            let v = t - sl;
            c[lane] += (sl - (t - v)) + (x - v);
            s[lane] = t;
        }
    }

    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    two_sum_step(&mut sum, &mut comp, s[0]);
    two_sum_step(&mut sum, &mut comp, s[1]);
    two_sum_step(&mut sum, &mut comp, s[2]);
    two_sum_step(&mut sum, &mut comp, s[3]);
    for &x in rem {
        two_sum_step(&mut sum, &mut comp, x);
    }
    (sum + comp) + ((c[0] + c[1]) + (c[2] + c[3]))
}

/// Internal unchecked-length 4x unrolled branchless TwoSum dot product (callers guarantee `a.len() == b.len()`).
#[inline]
pub(crate) fn dot_compensated_same_len(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0_f64; 4];
    let mut c = [0.0_f64; 4];

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();

    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        for lane in 0..4 {
            let p = ac[lane] * bc[lane];
            let sl = s[lane];
            let t = sl + p;
            let v = t - sl;
            c[lane] += (sl - (t - v)) + (p - v);
            s[lane] = t;
        }
    }

    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    two_sum_step(&mut sum, &mut comp, s[0]);
    two_sum_step(&mut sum, &mut comp, s[1]);
    two_sum_step(&mut sum, &mut comp, s[2]);
    two_sum_step(&mut sum, &mut comp, s[3]);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        two_sum_step(&mut sum, &mut comp, x * y);
    }
    (sum + comp) + ((c[0] + c[1]) + (c[2] + c[3]))
}

/// Internal fast 4x unrolled dot product for validated nonnegative inputs (`a[i] >= 0, b[i] >= 0`),
/// where catastrophic cancellation cannot occur.
#[inline]
pub(crate) fn dot_nonneg_same_len(a: &[f64], b: &[f64]) -> f64 {
    dot_unrolled4_same_len(a, b)
}

/// Fast 4x unrolled inner product $\sum_{i=0}^{n-1} a_i b_i$ using four independent SIMD FMA
/// accumulators (`acc0..acc3`) for direct NEON / AVX2 vectorization.
///
/// # Errors
/// Returns [`BanknetError::DimensionMismatch`] if `a.len() != b.len()`.
pub fn dot_unrolled4(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(BanknetError::DimensionMismatch {
            expected: format!("equal lengths ({})", a.len()),
            actual: format!("{}", b.len()),
        });
    }
    Ok(dot_unrolled4_same_len(a, b))
}

#[inline]
pub(crate) fn dot_unrolled4_same_len(a: &[f64], b: &[f64]) -> f64 {
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (&[a0, a1, a2, a3], &[b0, b1, b2, b3]) in a_chunks.iter().zip(b_chunks.iter()) {
        acc0 += a0 * b0;
        acc1 += a1 * b1;
        acc2 += a2 * b2;
        acc3 += a3 * b3;
    }
    let mut tail = 0.0_f64;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        tail += x * y;
    }
    ((acc0 + acc1) + (acc2 + acc3)) + tail
}

/// Compensated inner product $\sum_{i=0}^{n-1} a_i b_i$ using 4x unrolled Neumaier summation.
///
/// # Errors
/// Returns [`BanknetError::DimensionMismatch`] if `a.len() != b.len()`.
pub fn dot_compensated(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(BanknetError::DimensionMismatch {
            expected: format!("equal lengths ({})", a.len()),
            actual: format!("{}", b.len()),
        });
    }
    Ok(dot_compensated_same_len(a, b))
}

/// Numerically stable $\ln\!\left(\sum_i \exp(z_i)\right)$ via max-shift scaling.
///
/// Returns `f64::NEG_INFINITY` if all entries are `f64::NEG_INFINITY`.
///
/// # Errors
/// Returns [`BanknetError::EmptyInput`] if `values` is empty, or
/// [`BanknetError::NonFiniteValue`] if any entry is `NaN` or `+Inf`.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(BanknetError::EmptyInput {
            context: "log_sum_exp",
        });
    }
    let mut max_val = f64::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if v.is_nan() || v == f64::INFINITY {
            return Err(BanknetError::NonFiniteValue {
                context: "log_sum_exp",
                index: idx,
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    if max_val == f64::NEG_INFINITY {
        return Ok(f64::NEG_INFINITY);
    }
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut c3 = 0.0_f64;
    let (chunks, rem) = values.as_chunks::<4>();
    for &[v0, v1, v2, v3] in chunks {
        let e0 = if v0 == f64::NEG_INFINITY {
            0.0
        } else {
            (v0 - max_val).exp()
        };
        let e1 = if v1 == f64::NEG_INFINITY {
            0.0
        } else {
            (v1 - max_val).exp()
        };
        let e2 = if v2 == f64::NEG_INFINITY {
            0.0
        } else {
            (v2 - max_val).exp()
        };
        let e3 = if v3 == f64::NEG_INFINITY {
            0.0
        } else {
            (v3 - max_val).exp()
        };
        neumaier_step(&mut s0, &mut c0, e0);
        neumaier_step(&mut s1, &mut c1, e1);
        neumaier_step(&mut s2, &mut c2, e2);
        neumaier_step(&mut s3, &mut c3, e3);
    }
    let mut sum = 0.0_f64;
    let mut c = 0.0_f64;
    neumaier_step(&mut sum, &mut c, s0);
    neumaier_step(&mut sum, &mut c, s1);
    neumaier_step(&mut sum, &mut c, s2);
    neumaier_step(&mut sum, &mut c, s3);
    for &v in rem {
        if v == f64::NEG_INFINITY {
            continue;
        }
        neumaier_step(&mut sum, &mut c, (v - max_val).exp());
    }
    let total = (sum + c) + ((c0 + c1) + (c2 + c3));
    Ok(max_val + total.ln())
}

/// Validates that all elements in a slice are finite (`!is_nan() && !is_infinite()`).
///
/// # Errors
/// Returns [`BanknetError::NonFiniteValue`] on the first non-finite element.
pub fn validate_finite_slice(values: &[f64], context: &'static str) -> Result<()> {
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(BanknetError::NonFiniteValue {
                context,
                index: idx,
            });
        }
    }
    Ok(())
}

/// Exact Hyndman–Fan (1996) Type 7 continuous empirical quantile on a **pre-sorted** slice.
///
/// Matches the default `quantile` definition in NumPy and R:
/// $h = 1 + (n - 1) p$, interpolating linearly between order statistics $\lfloor h \rfloor$ and $\lceil h \rceil$.
///
/// # Errors
/// Returns an error if `sorted` is empty or `p` is outside `[0.0, 1.0]`.
pub fn quantile_type7_sorted(sorted: &[f64], p: f64) -> Result<f64> {
    if sorted.is_empty() {
        return Err(BanknetError::EmptyInput {
            context: "quantile_type7_sorted",
        });
    }
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(BanknetError::InvalidParameter {
            name: "p",
            value: p,
            reason: "quantile probability must lie in [0, 1]",
        });
    }
    let n = sorted.len();
    if n == 1 {
        return Ok(sorted[0]);
    }
    let idx_f = p * ((n - 1) as f64);
    let lo = (idx_f.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = idx_f - (lo as f64);
    Ok(sorted[lo] * (1.0 - frac) + sorted[hi] * frac)
}

/// Coherent empirical Expected Shortfall (CVaR) on a **pre-sorted** ascending loss slice
/// at upper tail level $\alpha \in (0, 1)$ (Acerbi & Tasche 2002).
///
/// Reduces exactly to the arithmetic mean of the top $S(1-\alpha)$ order statistics
/// whenever $S(1-\alpha)$ is an integer.
///
/// # Errors
/// Returns an error if `sorted` is empty or `alpha` is outside `(0.0, 1.0)`.
pub fn expected_shortfall_sorted(sorted: &[f64], alpha: f64) -> Result<f64> {
    if sorted.is_empty() {
        return Err(BanknetError::EmptyInput {
            context: "expected_shortfall_sorted",
        });
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(BanknetError::InvalidParameter {
            name: "alpha",
            value: alpha,
            reason: "Expected Shortfall confidence level must lie strictly in (0, 1)",
        });
    }
    let n = sorted.len();
    let n_f = n as f64;
    let n_alpha = n_f * alpha;
    // Use `n - n * alpha` (exact algebraic sum of numerator weights) so constant
    // vectors satisfy ES_alpha([c; n]) == c to 0 ULPs in IEEE-754 f64.
    let tail_mass = n_f - n_alpha;
    let k_floor = n_alpha.floor() as usize;
    if k_floor >= n {
        return Ok(sorted[n - 1]);
    }
    let boundary_weight = ((k_floor + 1) as f64) - n_alpha;
    let mut sum = boundary_weight * sorted[k_floor];
    if k_floor + 1 < n {
        sum += neumaier_sum(&sorted[k_floor + 1..]);
    }
    Ok(sum / tail_mass)
}

/// Online Welford / Pébay (2008) accumulator for numerically stable mean, variance,
/// sample skewness ($G_1$), and unbiased excess kurtosis ($G_2$) with exact DOF corrections.
#[derive(Debug, Clone, PartialEq)]
pub struct WelfordStats {
    count: usize,
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    min: f64,
    max: f64,
}

impl Default for WelfordStats {
    fn default() -> Self {
        Self::new()
    }
}

impl WelfordStats {
    /// Creates an empty accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            m3: 0.0,
            m4: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Incorporates a single finite observation using Pébay's one-pass recurrence.
    ///
    /// # Errors
    /// Returns [`BanknetError::NonFiniteValue`] if `x` is `NaN` or infinite.
    pub fn push(&mut self, x: f64) -> Result<()> {
        if !x.is_finite() {
            return Err(BanknetError::NonFiniteValue {
                context: "WelfordStats::push",
                index: self.count,
            });
        }
        let n1 = self.count as f64;
        self.count += 1;
        let n = self.count as f64;
        let delta = x - self.mean;
        let delta_n = delta / n;
        let delta_n2 = delta_n * delta_n;
        let term1 = delta * delta_n * n1;
        self.mean += delta_n;
        self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0) + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3;
        self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
        self.m2 += term1;
        if x < self.min {
            self.min = x;
        }
        if x > self.max {
            self.max = x;
        }
        Ok(())
    }

    /// Accumulates all values from a slice.
    ///
    /// # Errors
    /// Returns [`BanknetError::NonFiniteValue`] if any observation is non-finite.
    pub fn from_slice(values: &[f64]) -> Result<Self> {
        let mut acc = Self::new();
        for &v in values {
            acc.push(v)?;
        }
        Ok(acc)
    }

    /// Number of accumulated observations.
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Sample mean, or `None` if empty.
    #[must_use]
    pub fn mean(&self) -> Option<f64> {
        (self.count > 0).then_some(self.mean)
    }

    /// Minimum observed value, or `None` if empty.
    #[must_use]
    pub fn min(&self) -> Option<f64> {
        (self.count > 0).then_some(self.min)
    }

    /// Maximum observed value, or `None` if empty.
    #[must_use]
    pub fn max(&self) -> Option<f64> {
        (self.count > 0).then_some(self.max)
    }

    /// Unbiased sample variance using Bessel's $n - 1$ degrees-of-freedom correction.
    /// Returns `None` if `count < 2`.
    #[must_use]
    pub fn sample_variance(&self) -> Option<f64> {
        (self.count >= 2).then_some((self.m2 / ((self.count - 1) as f64)).max(0.0))
    }

    /// Sample standard deviation $\sqrt{s^2}$ using $n - 1$ DOF. Returns `None` if `count < 2`.
    #[must_use]
    pub fn sample_std(&self) -> Option<f64> {
        self.sample_variance().map(f64::sqrt)
    }

    /// Population variance $M_2 / n$. Returns `None` if empty.
    #[must_use]
    pub fn population_variance(&self) -> Option<f64> {
        (self.count >= 1).then_some((self.m2 / (self.count as f64)).max(0.0))
    }

    /// Adjusted Fisher–Pearson sample skewness $G_1$ ($n \ge 3$, positive variance).
    #[must_use]
    pub fn sample_skewness(&self) -> Option<f64> {
        if self.count < 3 || self.m2 <= 0.0 {
            return None;
        }
        let denom = self.m2.powf(1.5);
        if !denom.is_finite() || denom == 0.0 {
            return None;
        }
        let n = self.count as f64;
        let g1 = n.sqrt() * self.m3 / denom;
        let out = (n * (n - 1.0)).sqrt() / (n - 2.0) * g1;
        out.is_finite().then_some(out)
    }

    /// Unbiased sample excess kurtosis $G_2$ ($n \ge 4$, positive variance).
    #[must_use]
    pub fn sample_excess_kurtosis(&self) -> Option<f64> {
        if self.count < 4 || self.m2 <= 0.0 {
            return None;
        }
        let m2_sq = self.m2 * self.m2;
        if !m2_sq.is_finite() || m2_sq == 0.0 {
            return None;
        }
        let n = self.count as f64;
        let g2 = (n * self.m4) / m2_sq - 3.0;
        let out = ((n - 1.0) / ((n - 2.0) * (n - 3.0))) * ((n + 1.0) * g2 + 6.0);
        out.is_finite().then_some(out)
    }
}

/// Row-major dense matrix over `f64`.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates an `rows x cols` matrix filled with zeros.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows.saturating_mul(cols)],
        }
    }

    /// Creates an `n x n` identity matrix.
    #[must_use]
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Creates a matrix from a flat row-major `Vec<f64>`, checking length and finiteness.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `data.len() != rows * cols`, or
    /// [`BanknetError::NonFiniteValue`] if any entry is `NaN` or infinite.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| BanknetError::DimensionMismatch {
                expected: "non-overflowing rows * cols".to_string(),
                actual: format!("{rows} x {cols}"),
            })?;
        if data.len() != expected {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("{rows} x {cols} ({expected} elements)"),
                actual: format!("{} elements", data.len()),
            });
        }
        validate_finite_slice(&data, "Matrix::from_vec")?;
        Ok(Self { rows, cols, data })
    }

    /// Number of rows.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// Returns `true` if `nrows() == ncols()`.
    #[must_use]
    pub fn is_square(&self) -> bool {
        self.rows == self.cols
    }

    /// Immutable view of the underlying row-major buffer.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutable view of the underlying row-major buffer.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Immutable slice for row `r`.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `r >= self.nrows()`.
    pub fn row_slice(&self, r: usize) -> Result<&[f64]> {
        if r >= self.rows {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("row < {}", self.rows),
                actual: format!("row {r}"),
            });
        }
        let start = r * self.cols;
        Ok(&self.data[start..start + self.cols])
    }

    /// Checked element read at `(r, c)`.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `(r, c)` is out of bounds.
    pub fn get(&self, r: usize, c: usize) -> Result<f64> {
        if r >= self.rows || c >= self.cols {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("index within {} x {}", self.rows, self.cols),
                actual: format!("({r}, {c})"),
            });
        }
        Ok(self.data[r * self.cols + c])
    }

    /// Checked element write at `(r, c)`.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `(r, c)` is out of bounds.
    pub fn set(&mut self, r: usize, c: usize, val: f64) -> Result<()> {
        if r >= self.rows || c >= self.cols {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("index within {} x {}", self.rows, self.cols),
                actual: format!("({r}, {c})"),
            });
        }
        self.data[r * self.cols + c] = val;
        Ok(())
    }

    /// Fast unchecked-bounds internal accessor that returns `0.0` only if out of bounds;
    /// callers in `banknet-core` should prefer indexing validated dimensions.
    #[inline]
    #[must_use]
    pub fn get_unchecked_or_zero(&self, r: usize, c: usize) -> f64 {
        self.data.get(r * self.cols + c).copied().unwrap_or(0.0)
    }

    /// Returns the transpose $A^\top$ using a cache-blocked 32x32 tiled kernel.
    #[must_use]
    pub fn transpose(&self) -> Self {
        const TILE: usize = 32;
        let mut out = Self::zeros(self.cols, self.rows);
        let rows = self.rows;
        let cols = self.cols;
        let src = &self.data;
        let dst = &mut out.data;
        let mut r0 = 0usize;
        while r0 < rows {
            let r_end = (r0 + TILE).min(rows);
            let mut c0 = 0usize;
            while c0 < cols {
                let c_end = (c0 + TILE).min(cols);
                for r in r0..r_end {
                    let src_off = r * cols;
                    for c in c0..c_end {
                        dst[c * rows + r] = src[src_off + c];
                    }
                }
                c0 += TILE;
            }
            r0 += TILE;
        }
        out
    }

    /// Row sums $(A\mathbf{1})_i = \sum_j A_{ij}$ computed with 4x unrolled Neumaier summation.
    #[must_use]
    pub fn row_sums(&self) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.rows];
        let _ = self.row_sums_into(&mut out);
        out
    }

    /// Zero-allocation row sums $(A\mathbf{1})_i$ for nonnegative matrices (`A >= 0`),
    /// using 4-lane FMA-friendly accumulators with zero compensation branches.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `out.len() != self.nrows()`.
    pub fn row_sums_nonneg_into(&self, out: &mut [f64]) -> Result<()> {
        if out.len() != self.rows {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("output length {}", self.rows),
                actual: format!("{}", out.len()),
            });
        }
        let cols = self.cols;
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &self.data[r * cols..(r + 1) * cols];
            let mut acc = [0.0_f64; 4];
            let (chunks, rem) = row.as_chunks::<4>();
            for chunk in chunks {
                for lane in 0..4 {
                    acc[lane] += chunk[lane];
                }
            }
            let mut tail = 0.0_f64;
            for &x in rem {
                tail += x;
            }
            *slot = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + tail;
        }
        Ok(())
    }

    /// Writes row sums $(A\mathbf{1})_i$ into a pre-allocated buffer `out` (zero allocation).
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `out.len() != self.nrows()`.
    pub fn row_sums_into(&self, out: &mut [f64]) -> Result<()> {
        if out.len() != self.rows {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("output length {}", self.rows),
                actual: format!("{}", out.len()),
            });
        }
        for (r, slot) in out.iter_mut().enumerate() {
            let start = r * self.cols;
            *slot = neumaier_sum(&self.data[start..start + self.cols]);
        }
        Ok(())
    }

    /// Column sums $(A^\top \mathbf{1})_j = \sum_i A_{ij}$ computed with Neumaier summation.
    #[must_use]
    pub fn col_sums(&self) -> Vec<f64> {
        let mut sums = vec![0.0_f64; self.cols];
        let mut comps = vec![0.0_f64; self.cols];
        let _ = self.col_sums_into(&mut sums, &mut comps);
        sums
    }

    /// Zero-allocation column sums $(A^\top \mathbf{1})_j$ for nonnegative matrices (`A >= 0`),
    /// using 4-lane FMA-friendly accumulators with zero compensation branches.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `sums.len() != ncols`.
    pub fn col_sums_nonneg_into(&self, sums: &mut [f64]) -> Result<()> {
        if sums.len() != self.cols {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("sums length {}", self.cols),
                actual: format!("{}", sums.len()),
            });
        }
        sums.fill(0.0);
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            let (s_chunks, s_rem) = sums.as_chunks_mut::<4>();
            let (r_chunks, r_rem) = row.as_chunks::<4>();
            for (sc, rc) in s_chunks.iter_mut().zip(r_chunks.iter()) {
                for lane in 0..4 {
                    sc[lane] += rc[lane];
                }
            }
            for (s, &x) in s_rem.iter_mut().zip(r_rem.iter()) {
                *s += x;
            }
        }
        Ok(())
    }

    /// Writes column sums $(A^\top \mathbf{1})_j$ into `sums` using workspace `comps` (zero allocation).
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `sums.len() != ncols` or `comps.len() != ncols`.
    pub fn col_sums_into(&self, sums: &mut [f64], comps: &mut [f64]) -> Result<()> {
        if sums.len() != self.cols || comps.len() != self.cols {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("sums/comps length {}", self.cols),
                actual: format!("sums={}, comps={}", sums.len(), comps.len()),
            });
        }
        sums.fill(0.0);
        comps.fill(0.0);
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            let (s_chunks, s_rem) = sums.as_chunks_mut::<4>();
            let (c_chunks, c_rem) = comps.as_chunks_mut::<4>();
            let (r_chunks, r_rem) = row.as_chunks::<4>();
            for ((sc, cc), rc) in s_chunks
                .iter_mut()
                .zip(c_chunks.iter_mut())
                .zip(r_chunks.iter())
            {
                for lane in 0..4 {
                    let x = rc[lane];
                    let s = sc[lane];
                    let t = s + x;
                    let v = t - s;
                    cc[lane] += (s - (t - v)) + (x - v);
                    sc[lane] = t;
                }
            }
            for ((s, c), &x) in s_rem.iter_mut().zip(c_rem.iter_mut()).zip(r_rem.iter()) {
                two_sum_step(s, c, x);
            }
        }
        for (s, &c) in sums.iter_mut().zip(comps.iter()) {
            *s += c;
        }
        Ok(())
    }

    /// Matrix-vector product $y = A x$ with 4x unrolled compensated inner products.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `x.len() != self.ncols()`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut y = vec![0.0_f64; self.rows];
        self.matvec_into(x, &mut y)?;
        Ok(y)
    }

    /// Zero-allocation matrix-vector product $y = A x$ writing into `out`.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `x.len() != self.ncols()` or `out.len() != self.nrows()`.
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.cols {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("vector length {}", self.cols),
                actual: format!("{}", x.len()),
            });
        }
        if out.len() != self.rows {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("output length {}", self.rows),
                actual: format!("{}", out.len()),
            });
        }
        for (r, slot) in out.iter_mut().enumerate() {
            let start = r * self.cols;
            *slot = dot_compensated_same_len(&self.data[start..start + self.cols], x);
        }
        Ok(())
    }

    /// Zero-allocation matrix-vector product $y = A x$ for nonnegative matrices and vectors
    /// (`A >= 0`, `x >= 0`), processing 4 rows simultaneously to maximize L1d reuse of `x`
    /// with 4x unrolled FMA-friendly accumulators and zero compensation branches.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `x.len() != self.ncols()` or `out.len() != self.nrows()`.
    pub fn matvec_nonneg_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let cols = self.cols;
        let rows = self.rows;
        if x.len() != cols {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("vector length {cols}"),
                actual: format!("{}", x.len()),
            });
        }
        if out.len() != rows {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("output length {rows}"),
                actual: format!("{}", out.len()),
            });
        }
        let (x_chunks, x_rem) = x.as_chunks::<4>();
        let mut r = 0usize;
        while r + 4 <= rows {
            let r0 = &self.data[r * cols..(r + 1) * cols];
            let r1 = &self.data[(r + 1) * cols..(r + 2) * cols];
            let r2 = &self.data[(r + 2) * cols..(r + 3) * cols];
            let r3 = &self.data[(r + 3) * cols..(r + 4) * cols];
            let (c0, rem0) = r0.as_chunks::<4>();
            let (c1, rem1) = r1.as_chunks::<4>();
            let (c2, rem2) = r2.as_chunks::<4>();
            let (c3, rem3) = r3.as_chunks::<4>();
            let mut a0 = [0.0_f64; 4];
            let mut a1 = [0.0_f64; 4];
            let mut a2 = [0.0_f64; 4];
            let mut a3 = [0.0_f64; 4];
            for (idx, &xc) in x_chunks.iter().enumerate() {
                let v0 = c0[idx];
                let v1 = c1[idx];
                let v2 = c2[idx];
                let v3 = c3[idx];
                for lane in 0..4 {
                    let xv = xc[lane];
                    a0[lane] += v0[lane] * xv;
                    a1[lane] += v1[lane] * xv;
                    a2[lane] += v2[lane] * xv;
                    a3[lane] += v3[lane] * xv;
                }
            }
            let mut t0 = 0.0_f64;
            let mut t1 = 0.0_f64;
            let mut t2 = 0.0_f64;
            let mut t3 = 0.0_f64;
            for idx in 0..x_rem.len() {
                let xv = x_rem[idx];
                t0 += rem0[idx] * xv;
                t1 += rem1[idx] * xv;
                t2 += rem2[idx] * xv;
                t3 += rem3[idx] * xv;
            }
            out[r] = ((a0[0] + a0[1]) + (a0[2] + a0[3])) + t0;
            out[r + 1] = ((a1[0] + a1[1]) + (a1[2] + a1[3])) + t1;
            out[r + 2] = ((a2[0] + a2[1]) + (a2[2] + a2[3])) + t2;
            out[r + 3] = ((a3[0] + a3[1]) + (a3[2] + a3[3])) + t3;
            r += 4;
        }
        while r < rows {
            let start = r * cols;
            out[r] = dot_nonneg_same_len(&self.data[start..start + cols], x);
            r += 1;
        }
        Ok(())
    }

    /// Transposed matrix-vector product $y = A^\top x$ with compensated summation.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `x.len() != self.nrows()`.
    pub fn matvec_transpose(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut sums = vec![0.0_f64; self.cols];
        let mut comps = vec![0.0_f64; self.cols];
        self.matvec_transpose_into(x, &mut sums, &mut comps)?;
        Ok(sums)
    }

    /// Zero-allocation transposed matrix-vector product $y = A^\top x$ writing into `sums`
    /// with workspace buffer `comps`.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if slice dimensions do not match.
    pub fn matvec_transpose_into(
        &self,
        x: &[f64],
        sums: &mut [f64],
        comps: &mut [f64],
    ) -> Result<()> {
        if x.len() != self.rows {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("vector length {}", self.rows),
                actual: format!("{}", x.len()),
            });
        }
        if sums.len() != self.cols || comps.len() != self.cols {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("sums/comps length {}", self.cols),
                actual: format!("sums={}, comps={}", sums.len(), comps.len()),
            });
        }
        sums.fill(0.0);
        comps.fill(0.0);
        for (r, &xr) in x.iter().enumerate() {
            if xr == 0.0 {
                continue;
            }
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            let (s_chunks, s_rem) = sums.as_chunks_mut::<4>();
            let (c_chunks, c_rem) = comps.as_chunks_mut::<4>();
            let (r_chunks, r_rem) = row.as_chunks::<4>();
            for ((sc, cc), rc) in s_chunks
                .iter_mut()
                .zip(c_chunks.iter_mut())
                .zip(r_chunks.iter())
            {
                for lane in 0..4 {
                    let prod = rc[lane] * xr;
                    let s = sc[lane];
                    let t = s + prod;
                    let v = t - s;
                    cc[lane] += (s - (t - v)) + (prod - v);
                    sc[lane] = t;
                }
            }
            for ((s, c), &rv) in s_rem.iter_mut().zip(c_rem.iter_mut()).zip(r_rem.iter()) {
                two_sum_step(s, c, rv * xr);
            }
        }
        for (s, &c) in sums.iter_mut().zip(comps.iter()) {
            *s += c;
        }
        Ok(())
    }

    /// Dense matrix multiplication $C = A B$ using a cache-blocked `i-k-j` tiled kernel
    /// with branchless 4-lane Knuth TwoSum compensated accumulation (zero `rhs.transpose()` allocation).
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `self.ncols() != rhs.nrows()`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        let mut out = Self::zeros(self.rows, rhs.cols);
        let mut comps = vec![0.0_f64; self.rows.saturating_mul(rhs.cols)];
        self.matmul_into(rhs, &mut out, &mut comps)?;
        Ok(out)
    }

    /// Zero-allocation cache-blocked dense matrix multiplication $C = A B$ using caller-supplied
    /// compensation buffer `comps` (length `self.nrows() * rhs.ncols()`).
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if dimensions do not match.
    pub fn matmul_into(&self, rhs: &Self, out: &mut Self, comps: &mut [f64]) -> Result<()> {
        if self.cols != rhs.rows {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("rhs nrows == {}", self.cols),
                actual: format!("{}", rhs.rows),
            });
        }
        let m = self.rows;
        let k_dim = self.cols;
        let n = rhs.cols;
        let out_len = m.saturating_mul(n);
        if out.rows != m || out.cols != n || comps.len() != out_len {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("out {m} x {n} and comps len {out_len}"),
                actual: format!("out {} x {}, comps len {}", out.rows, out.cols, comps.len()),
            });
        }
        out.data.fill(0.0);
        comps.fill(0.0);

        const MC: usize = 64;
        const KC: usize = 64;
        const NC: usize = 64;

        let a_data = &self.data;
        let b_data = &rhs.data;
        let c_data = &mut out.data;

        let mut i0 = 0usize;
        while i0 < m {
            let i_end = (i0 + MC).min(m);
            let mut k0 = 0usize;
            while k0 < k_dim {
                let k_end = (k0 + KC).min(k_dim);
                let mut j0 = 0usize;
                while j0 < n {
                    let j_end = (j0 + NC).min(n);
                    for i in i0..i_end {
                        let a_row_off = i * k_dim;
                        let c_row_off = i * n;
                        let c_slice = &mut c_data[c_row_off + j0..c_row_off + j_end];
                        let e_slice = &mut comps[c_row_off + j0..c_row_off + j_end];
                        for k in k0..k_end {
                            let aik = a_data[a_row_off + k];
                            if aik == 0.0 {
                                continue;
                            }
                            let b_row_off = k * n;
                            let b_slice = &b_data[b_row_off + j0..b_row_off + j_end];
                            let (c_chunks, c_rem) = c_slice.as_chunks_mut::<4>();
                            let (e_chunks, e_rem) = e_slice.as_chunks_mut::<4>();
                            let (b_chunks, b_rem) = b_slice.as_chunks::<4>();
                            for ((cc, ec), bc) in c_chunks
                                .iter_mut()
                                .zip(e_chunks.iter_mut())
                                .zip(b_chunks.iter())
                            {
                                for lane in 0..4 {
                                    let prod = aik * bc[lane];
                                    let s = cc[lane];
                                    let t = s + prod;
                                    let v = t - s;
                                    ec[lane] += (s - (t - v)) + (prod - v);
                                    cc[lane] = t;
                                }
                            }
                            for ((cs, es), &bv) in
                                c_rem.iter_mut().zip(e_rem.iter_mut()).zip(b_rem.iter())
                            {
                                two_sum_step(cs, es, aik * bv);
                            }
                        }
                    }
                    j0 += NC;
                }
                k0 += KC;
            }
            i0 += MC;
        }
        for (cs, &es) in c_data.iter_mut().zip(comps.iter()) {
            *cs += es;
        }
        Ok(())
    }

    /// Frobenius norm $\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2}$ scaled to avoid overflow.
    #[must_use]
    pub fn frobenius_norm(&self) -> f64 {
        let mut scale = 0.0_f64;
        for &v in &self.data {
            let av = v.abs();
            if av > scale {
                scale = av;
            }
        }
        if scale == 0.0 {
            return 0.0;
        }
        let mut sum_sq = 0.0_f64;
        let mut c = 0.0_f64;
        for &v in &self.data {
            let r = v / scale;
            let term = r * r;
            let t = sum_sq + term;
            if sum_sq.abs() >= term.abs() {
                c += (sum_sq - t) + term;
            } else {
                c += (term - t) + sum_sq;
            }
            sum_sq = t;
        }
        scale * (sum_sq + c).sqrt()
    }

    /// Maximum absolute entry $\max_{i,j} |A_{ij}|$.
    #[must_use]
    pub fn max_abs(&self) -> f64 {
        let mut m = 0.0_f64;
        for &v in &self.data {
            let av = v.abs();
            if av > m {
                m = av;
            }
        }
        m
    }

    /// Induced infinity norm $\|A\|_\infty = \max_i \sum_j |A_{ij}|$.
    #[must_use]
    pub fn inf_norm(&self) -> f64 {
        let mut max_row = 0.0_f64;
        for r in 0..self.rows {
            let start = r * self.cols;
            let mut s = 0.0_f64;
            let mut c = 0.0_f64;
            for &v in &self.data[start..start + self.cols] {
                let av = v.abs();
                let t = s + av;
                if s >= av {
                    c += (s - t) + av;
                } else {
                    c += (av - t) + s;
                }
                s = t;
            }
            let total = s + c;
            if total > max_row {
                max_row = total;
            }
        }
        max_row
    }

    /// Zeroes out the diagonal $A_{ii} = 0$ in place (for square or rectangular matrices up to $\min(m, n)$).
    pub fn zero_diagonal(&mut self) {
        let k = self.rows.min(self.cols);
        for i in 0..k {
            self.data[i * self.cols + i] = 0.0;
        }
    }

    /// Counts entries strictly exceeding `threshold`.
    #[must_use]
    pub fn count_greater_than(&self, threshold: f64) -> usize {
        self.data.iter().filter(|&&v| v > threshold).count()
    }

    /// Returns `true` if strictly fewer than 25% of entries exceed `threshold` (and `n >= 16`),
    /// short-circuiting as soon as the 25% dense threshold is reached.
    #[must_use]
    pub(crate) fn is_sparse_quarter(&self, threshold: f64) -> bool {
        if self.rows < 16 {
            return false;
        }
        let total = self.rows.saturating_mul(self.cols);
        let limit = total.div_ceil(4);
        let mut count = 0usize;
        for &v in &self.data {
            if v > threshold {
                count += 1;
                if count >= limit {
                    return false;
                }
            }
        }
        true
    }

    /// Single-pass fused computation of `inf_norm()` and sparse-quarter flag (`nnz * 4 < m * m`).
    #[must_use]
    pub(crate) fn inf_norm_and_sparse_quarter(&self, threshold: f64) -> (f64, bool) {
        let mut max_row = 0.0_f64;
        let mut nnz = 0usize;
        for r in 0..self.rows {
            let start = r * self.cols;
            let row = &self.data[start..start + self.cols];
            let mut s = [0.0_f64; 4];
            let mut c = [0.0_f64; 4];
            let (chunks, rem) = row.as_chunks::<4>();
            for chunk in chunks {
                for lane in 0..4 {
                    let v = chunk[lane];
                    if v > threshold {
                        nnz += 1;
                    }
                    let av = v.abs();
                    let sl = s[lane];
                    let t = sl + av;
                    let d = t - sl;
                    c[lane] += (sl - (t - d)) + (av - d);
                    s[lane] = t;
                }
            }
            let mut rs = 0.0_f64;
            let mut rc = 0.0_f64;
            two_sum_step(&mut rs, &mut rc, s[0]);
            two_sum_step(&mut rs, &mut rc, s[1]);
            two_sum_step(&mut rs, &mut rc, s[2]);
            two_sum_step(&mut rs, &mut rc, s[3]);
            for &v in rem {
                if v > threshold {
                    nnz += 1;
                }
                two_sum_step(&mut rs, &mut rc, v.abs());
            }
            let total = (rs + rc) + ((c[0] + c[1]) + (c[2] + c[3]));
            if total > max_row {
                max_row = total;
            }
        }
        let is_sparse =
            self.rows >= 16 && nnz.saturating_mul(4) < self.rows.saturating_mul(self.cols);
        (max_row, is_sparse)
    }
}

/// Reusable heap workspace for zero-allocation repeated LU decompositions and linear solves.
#[derive(Debug, Clone)]
pub(crate) struct LuWorkspace {
    lu: Vec<f64>,
    piv: Vec<usize>,
    scale: Vec<f64>,
    y: Vec<f64>,
    x: Vec<f64>,
}

impl LuWorkspace {
    pub(crate) fn with_capacity(n: usize) -> Self {
        Self {
            lu: Vec::with_capacity(n.saturating_mul(n)),
            piv: Vec::with_capacity(n),
            scale: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            x: Vec::with_capacity(n),
        }
    }

    /// Solves the dense `d x d` linear system `mat * x = rhs` reusing internal allocations.
    /// Returns a slice borrowing `self.x` on success.
    pub(crate) fn solve_raw(&mut self, d: usize, mat: &[f64], rhs: &[f64]) -> Result<&[f64]> {
        if d == 0 {
            return Err(BanknetError::EmptyInput {
                context: "LuWorkspace::solve_raw",
            });
        }
        self.lu.clear();
        self.lu.extend_from_slice(&mat[..d * d]);
        self.piv.clear();
        self.piv.extend(0..d);
        self.scale.resize(d, 0.0);
        self.y.resize(d, 0.0);
        self.x.resize(d, 0.0);

        let lu = &mut self.lu;
        let piv = &mut self.piv;
        let scale = &mut self.scale;

        for (i, sc) in scale.iter_mut().enumerate().take(d) {
            let row = &lu[i * d..(i + 1) * d];
            let mut max_abs = 0.0_f64;
            for &val in row {
                if !val.is_finite() {
                    return Err(BanknetError::NonFiniteValue {
                        context: "LuWorkspace::solve_raw",
                        index: i,
                    });
                }
                let av = val.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            if max_abs == 0.0 {
                return Err(BanknetError::SingularMatrix {
                    context: "LuWorkspace::solve_raw (zero row)",
                    pivot: 0.0,
                });
            }
            *sc = max_abs;
        }

        for k in 0..d {
            let mut best_row = k;
            let mut best_ratio = -1.0_f64;
            for i in k..d {
                let ratio = lu[i * d + k].abs() / scale[i];
                if ratio > best_ratio {
                    best_ratio = ratio;
                    best_row = i;
                }
            }
            if best_row != k {
                let (top, bot) = lu.split_at_mut(best_row * d);
                top[k * d..(k + 1) * d].swap_with_slice(&mut bot[..d]);
                piv.swap(k, best_row);
                scale.swap(k, best_row);
            }
            let pivot = lu[k * d + k];
            let row_pivot_tol = 1e-14 * scale[k];
            if !pivot.is_finite() || pivot.abs() <= row_pivot_tol {
                return Err(BanknetError::SingularMatrix {
                    context: "LuWorkspace::solve_raw",
                    pivot,
                });
            }
            let inv_pivot = 1.0 / pivot;
            let mut i = k + 1;
            while i + 2 <= d {
                let (upper, rest) = lu.split_at_mut(i * d);
                let src_tail = &upper[k * d + (k + 1)..(k + 1) * d];
                let (row_a, row_b) = rest.split_at_mut(d);
                let factor_a = row_a[k] * inv_pivot;
                let factor_b = row_b[k] * inv_pivot;
                row_a[k] = factor_a;
                row_b[k] = factor_b;
                let (da_chunks, da_rem) = row_a[(k + 1)..d].as_chunks_mut::<4>();
                let (db_chunks, db_rem) = row_b[(k + 1)..d].as_chunks_mut::<4>();
                let (s_chunks, s_rem) = src_tail.as_chunks::<4>();
                for ((da, db), sc) in da_chunks
                    .iter_mut()
                    .zip(db_chunks.iter_mut())
                    .zip(s_chunks.iter())
                {
                    for lane in 0..4 {
                        let sv = sc[lane];
                        da[lane] -= factor_a * sv;
                        db[lane] -= factor_b * sv;
                    }
                }
                for ((da, db), &sv) in da_rem.iter_mut().zip(db_rem.iter_mut()).zip(s_rem.iter()) {
                    *da -= factor_a * sv;
                    *db -= factor_b * sv;
                }
                i += 2;
            }
            if i < d {
                let (upper, lower) = lu.split_at_mut(i * d);
                let src_tail = &upper[k * d + (k + 1)..(k + 1) * d];
                let row_i = &mut lower[..d];
                let factor = row_i[k] * inv_pivot;
                row_i[k] = factor;
                let (dst_chunks, dst_rem) = row_i[(k + 1)..d].as_chunks_mut::<4>();
                let (s_chunks, s_rem) = src_tail.as_chunks::<4>();
                for (dc, sc) in dst_chunks.iter_mut().zip(s_chunks.iter()) {
                    for lane in 0..4 {
                        dc[lane] -= factor * sc[lane];
                    }
                }
                for (dv, &sv) in dst_rem.iter_mut().zip(s_rem.iter()) {
                    *dv -= factor * sv;
                }
            }
        }

        validate_finite_slice(&rhs[..d], "LuWorkspace::solve_raw(rhs)")?;
        for i in 0..d {
            let row_l = &lu[i * d..i * d + i];
            let dot_ly = dot_compensated_same_len(row_l, &self.y[..i]);
            self.y[i] = rhs[piv[i]] - dot_ly;
        }
        for i in (0..d).rev() {
            let row_u = &lu[i * d + (i + 1)..(i + 1) * d];
            let dot_ux = dot_compensated_same_len(row_u, &self.x[(i + 1)..d]);
            let xi = (self.y[i] - dot_ux) / lu[i * d + i];
            if !xi.is_finite() {
                return Err(BanknetError::NonFiniteValue {
                    context: "LuWorkspace::solve_raw(x)",
                    index: i,
                });
            }
            self.x[i] = xi;
        }
        Ok(&self.x[..d])
    }
}

/// LU factorization with scaled partial pivoting for dense square matrices.
#[derive(Debug, Clone)]
pub struct LuFactorization {
    n: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
    swap_sign: f64,
}

impl LuFactorization {
    /// Computes the LU decomposition $P A = L U$ with row-equilibrated scaled partial pivoting.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `a` is not square,
    /// [`BanknetError::EmptyInput`] if `a` is $0 \times 0$, or
    /// [`BanknetError::SingularMatrix`] if a near-zero scaled pivot is encountered.
    pub fn decompose(a: &Matrix) -> Result<Self> {
        if !a.is_square() {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("square matrix ({0} x {0})", a.nrows()),
                actual: format!("{} x {}", a.nrows(), a.ncols()),
            });
        }
        let n = a.nrows();
        if n == 0 {
            return Err(BanknetError::EmptyInput {
                context: "LuFactorization::decompose",
            });
        }
        validate_finite_slice(&a.data, "LuFactorization::decompose")?;
        let mut lu = a.data.clone();
        let mut piv: Vec<usize> = (0..n).collect();
        let mut swap_sign = 1.0_f64;
        let mut scale = vec![0.0_f64; n];
        for i in 0..n {
            let mut max_abs = 0.0_f64;
            for j in 0..n {
                let av = lu[i * n + j].abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            if max_abs == 0.0 {
                return Err(BanknetError::SingularMatrix {
                    context: "LuFactorization::decompose (zero row)",
                    pivot: 0.0,
                });
            }
            scale[i] = max_abs;
        }

        for k in 0..n {
            let mut best_row = k;
            let mut best_ratio = -1.0_f64;
            for i in k..n {
                let ratio = lu[i * n + k].abs() / scale[i];
                if ratio > best_ratio {
                    best_ratio = ratio;
                    best_row = i;
                }
            }
            if best_row != k {
                let (top, bot) = lu.split_at_mut(best_row * n);
                top[k * n..(k + 1) * n].swap_with_slice(&mut bot[..n]);
                piv.swap(k, best_row);
                scale.swap(k, best_row);
                swap_sign = -swap_sign;
            }
            let pivot = lu[k * n + k];
            // Strictly row-equilibrated singularity tolerance matching scaled partial pivoting:
            // remains invariant even when rows span > 10^14x in magnitude.
            let row_pivot_tol = 1e-14 * scale[k];
            if !pivot.is_finite() || pivot.abs() <= row_pivot_tol {
                return Err(BanknetError::SingularMatrix {
                    context: "LuFactorization::decompose",
                    pivot,
                });
            }
            let inv_pivot = 1.0 / pivot;
            let mut i = k + 1;
            while i + 2 <= n {
                let (upper, rest) = lu.split_at_mut(i * n);
                let src_tail = &upper[k * n + (k + 1)..(k + 1) * n];
                let (row_a, row_b) = rest.split_at_mut(n);
                let factor_a = row_a[k] * inv_pivot;
                let factor_b = row_b[k] * inv_pivot;
                row_a[k] = factor_a;
                row_b[k] = factor_b;
                let (da_chunks, da_rem) = row_a[(k + 1)..n].as_chunks_mut::<4>();
                let (db_chunks, db_rem) = row_b[(k + 1)..n].as_chunks_mut::<4>();
                let (src_chunks, src_rem) = src_tail.as_chunks::<4>();
                for ((da, db), sc) in da_chunks
                    .iter_mut()
                    .zip(db_chunks.iter_mut())
                    .zip(src_chunks.iter())
                {
                    for lane in 0..4 {
                        let sv = sc[lane];
                        da[lane] -= factor_a * sv;
                        db[lane] -= factor_b * sv;
                    }
                }
                for ((da, db), &sv) in da_rem.iter_mut().zip(db_rem.iter_mut()).zip(src_rem.iter())
                {
                    *da -= factor_a * sv;
                    *db -= factor_b * sv;
                }
                i += 2;
            }
            if i < n {
                let (upper, lower) = lu.split_at_mut(i * n);
                let src_tail = &upper[k * n + (k + 1)..(k + 1) * n];
                let row_i_slice = &mut lower[..n];
                let factor = row_i_slice[k] * inv_pivot;
                row_i_slice[k] = factor;
                let (dst_chunks, dst_rem) = row_i_slice[(k + 1)..n].as_chunks_mut::<4>();
                let (src_chunks, src_rem) = src_tail.as_chunks::<4>();
                for (dc, &[s0, s1, s2, s3]) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
                    dc[0] -= factor * s0;
                    dc[1] -= factor * s1;
                    dc[2] -= factor * s2;
                    dc[3] -= factor * s3;
                }
                for (d_val, &s_val) in dst_rem.iter_mut().zip(src_rem.iter()) {
                    *d_val -= factor * s_val;
                }
            }
        }

        Ok(Self {
            n,
            lu,
            piv,
            swap_sign,
        })
    }

    /// Computes the determinant $\det(A) = \operatorname{sign}(P) \prod_{i=0}^{n-1} U_{ii}$.
    #[must_use]
    pub fn determinant(&self) -> f64 {
        let mut prod = self.swap_sign;
        for i in 0..self.n {
            prod *= self.lu[i * self.n + i];
        }
        prod
    }

    /// Computes the explicit matrix inverse $A^{-1}$ by solving $A X = I_n$.
    ///
    /// # Errors
    /// Propagates errors from [`LuFactorization::solve`].
    pub fn inverse(&self) -> Result<Matrix> {
        let n = self.n;
        let mut inv = Matrix::zeros(n, n);
        let mut rhs = vec![0.0_f64; n];
        let mut y_scratch = vec![0.0_f64; n];
        let mut x_buf = vec![0.0_f64; n];
        for col in 0..n {
            rhs[col] = 1.0;
            self.solve_into(&rhs, &mut y_scratch, &mut x_buf)?;
            for row in 0..n {
                inv.data[row * n + col] = x_buf[row];
            }
            rhs[col] = 0.0;
        }
        Ok(inv)
    }

    /// Solves $A x = b$ using the computed LU factorization with 4x unrolled compensated inner sums.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `b.len() != n`, or
    /// [`BanknetError::NonFiniteValue`] if `b` or the resulting solution is non-finite.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let mut y_scratch = vec![0.0_f64; self.n];
        let mut x_out = vec![0.0_f64; self.n];
        self.solve_into(b, &mut y_scratch, &mut x_out)?;
        Ok(x_out)
    }

    /// Zero-allocation linear solve $A x = b$ writing into `x_out` using workspace `y_scratch`.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] or [`BanknetError::NonFiniteValue`] on invalid inputs.
    pub fn solve_into(&self, b: &[f64], y_scratch: &mut [f64], x_out: &mut [f64]) -> Result<()> {
        let n = self.n;
        if b.len() != n || y_scratch.len() != n || x_out.len() != n {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("rhs, y_scratch, x_out length {n}"),
                actual: format!("b={}, y={}, x={}", b.len(), y_scratch.len(), x_out.len()),
            });
        }
        validate_finite_slice(b, "LuFactorization::solve_into(b)")?;

        for i in 0..n {
            let row_l = &self.lu[i * n..i * n + i];
            let dot_ly = dot_compensated_same_len(row_l, &y_scratch[..i]);
            y_scratch[i] = b[self.piv[i]] - dot_ly;
        }

        for i in (0..n).rev() {
            let row_u = &self.lu[i * n + (i + 1)..i * n + n];
            let dot_ux = dot_compensated_same_len(row_u, &x_out[(i + 1)..n]);
            let diag = self.lu[i * n + i];
            let xi = (y_scratch[i] - dot_ux) / diag;
            if !xi.is_finite() {
                return Err(BanknetError::NonFiniteValue {
                    context: "LuFactorization::solve_into(x)",
                    index: i,
                });
            }
            x_out[i] = xi;
        }
        Ok(())
    }
}

/// Computes the dense matrix inverse $A^{-1}$ via LU factorization with scaled partial pivoting.
///
/// # Errors
/// Propagates dimension, non-finiteness, and singularity errors from [`LuFactorization`].
pub fn matrix_inverse(a: &Matrix) -> Result<Matrix> {
    let lu = LuFactorization::decompose(a)?;
    lu.inverse()
}

/// Solves a dense square linear system $A x = b$ via LU factorization with scaled partial pivoting.
///
/// # Errors
/// Propagates dimension, non-finiteness, and singularity errors from [`LuFactorization`].
pub fn lu_solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let lu = LuFactorization::decompose(a)?;
    lu.solve(b)
}

/// Computes the lower-triangular Cholesky factor $C$ such that $A = C C^\top$ for a
/// symmetric positive definite matrix $A$.
///
/// # Errors
/// Returns [`BanknetError::DimensionMismatch`] if `a` is not square,
/// [`BanknetError::EmptyInput`] if $0 \times 0$,
/// [`BanknetError::InvalidParameter`] if `a` is significantly asymmetric, or
/// [`BanknetError::SingularMatrix`] if `a` is not strictly positive definite.
pub fn cholesky_lower(a: &Matrix) -> Result<Matrix> {
    if !a.is_square() {
        return Err(BanknetError::DimensionMismatch {
            expected: format!("square matrix ({0} x {0})", a.nrows()),
            actual: format!("{} x {}", a.nrows(), a.ncols()),
        });
    }
    let n = a.nrows();
    if n == 0 {
        return Err(BanknetError::EmptyInput {
            context: "cholesky_lower",
        });
    }
    validate_finite_slice(&a.data, "cholesky_lower")?;
    let sym_tol = 1e-10 * a.max_abs();
    for i in 0..n {
        for j in (i + 1)..n {
            let diff = (a.data[i * n + j] - a.data[j * n + i]).abs();
            if diff > sym_tol {
                return Err(BanknetError::InvalidParameter {
                    name: "covariance",
                    value: diff,
                    reason: "matrix must be symmetric for Cholesky factorization",
                });
            }
        }
    }

    let mut c = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let sum = if i == j {
                let row_i = &c.data[i * n..i * n + j];
                dot_compensated_same_len(row_i, row_i)
            } else {
                let row_i = &c.data[i * n..i * n + j];
                let row_j = &c.data[j * n..j * n + j];
                dot_compensated_same_len(row_i, row_j)
            };
            if i == j {
                let diag = a.data[i * n + i] - sum;
                if !diag.is_finite() || diag <= 0.0 {
                    return Err(BanknetError::SingularMatrix {
                        context: "cholesky_lower (not positive definite)",
                        pivot: diag,
                    });
                }
                c.data[i * n + i] = diag.sqrt();
            } else {
                let a_sym = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
                c.data[i * n + j] = (a_sym - sum) / c.data[j * n + j];
            }
        }
    }
    Ok(c)
}

/// Estimates the Perron–Frobenius spectral radius $\rho(A)$ of a nonnegative square matrix $A \ge 0$
/// via shifted power iteration on $A + \eta I$ (breaking periodic cycles cleanly).
///
/// # Errors
/// Returns an error if `a` is not square, empty, contains negative entries, or has invalid parameters.
pub fn spectral_radius_nonnegative(a: &Matrix, tol: f64, max_iter: usize) -> Result<f64> {
    if !a.is_square() {
        return Err(BanknetError::DimensionMismatch {
            expected: format!("square matrix ({0} x {0})", a.nrows()),
            actual: format!("{} x {}", a.nrows(), a.ncols()),
        });
    }
    let n = a.nrows();
    if n == 0 {
        return Err(BanknetError::EmptyInput {
            context: "spectral_radius_nonnegative",
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "tol",
            value: tol,
            reason: "tolerance must be finite and positive",
        });
    }
    if max_iter == 0 {
        return Err(BanknetError::InvalidParameter {
            name: "max_iter",
            value: 0.0,
            reason: "max_iter must be >= 1",
        });
    }
    let mut max_entry = 0.0_f64;
    let mut max_row_sum = 0.0_f64;
    for r in 0..n {
        let row = &a.data[r * n..(r + 1) * n];
        let mut acc = [0.0_f64; 4];
        let (chunks, rem) = row.as_chunks::<4>();
        for (blk, chunk) in chunks.iter().enumerate() {
            for lane in 0..4 {
                let v = chunk[lane];
                if !v.is_finite() {
                    return Err(BanknetError::NonFiniteValue {
                        context: "spectral_radius_nonnegative",
                        index: r * n + blk * 4 + lane,
                    });
                }
                if v < -1e-15 {
                    return Err(BanknetError::InvalidParameter {
                        name: "matrix_entry",
                        value: v,
                        reason: "spectral_radius_nonnegative requires nonnegative matrix entries",
                    });
                }
                if v > max_entry {
                    max_entry = v;
                }
                acc[lane] += v.max(0.0);
            }
        }
        let mut tail = 0.0_f64;
        for (off, &v) in rem.iter().enumerate() {
            if !v.is_finite() {
                return Err(BanknetError::NonFiniteValue {
                    context: "spectral_radius_nonnegative",
                    index: r * n + chunks.len() * 4 + off,
                });
            }
            if v < -1e-15 {
                return Err(BanknetError::InvalidParameter {
                    name: "matrix_entry",
                    value: v,
                    reason: "spectral_radius_nonnegative requires nonnegative matrix entries",
                });
            }
            if v > max_entry {
                max_entry = v;
            }
            tail += v.max(0.0);
        }
        let rs = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + tail;
        if rs > max_row_sum {
            max_row_sum = rs;
        }
    }
    if max_entry == 0.0 {
        return Ok(0.0);
    }

    // O(N) strong-connectivity fast path: if node 0 has positive edges to and from every
    // other node, the entire matrix is guaranteed to be a single SCC (zero Tarjan scan, zero copy).
    let star_strongly_connected = (1..n).all(|j| a.data[j] > 0.0 && a.data[j * n] > 0.0);
    if star_strongly_connected {
        return spectral_radius_irreducible_block_with_inf(a, max_row_sum, false, tol, max_iter);
    }

    // Decompose into Strongly Connected Components (Tarjan's algorithm) using flat CSR-style buffers.
    let (scc_nodes, scc_ptr) = tarjan_scc_matrix_flat(a);
    let mut best_rho = 0.0_f64;

    if scc_ptr.len() == 2 && scc_nodes.len() == n {
        let is_sparse = a.is_sparse_quarter(0.0);
        return spectral_radius_irreducible_block_with_inf(
            a,
            max_row_sum,
            is_sparse,
            tol,
            max_iter,
        );
    }

    let mut sub_buf: Vec<f64> = Vec::new();
    for comp_idx in 0..(scc_ptr.len() - 1) {
        let comp = &scc_nodes[scc_ptr[comp_idx]..scc_ptr[comp_idx + 1]];
        if comp.len() == 1 {
            let idx = comp[0];
            let diag = a.data[idx * n + idx].max(0.0);
            if diag > best_rho {
                best_rho = diag;
            }
            continue;
        }
        let m = comp.len();
        sub_buf.resize(m * m, 0.0);
        for (ri, &orig_i) in comp.iter().enumerate() {
            let src_off = orig_i * n;
            let dst_off = ri * m;
            for (cj, &orig_j) in comp.iter().enumerate() {
                sub_buf[dst_off + cj] = a.data[src_off + orig_j].max(0.0);
            }
        }
        let sub = Matrix {
            rows: m,
            cols: m,
            data: std::mem::take(&mut sub_buf),
        };
        let rho_block = spectral_radius_irreducible_block(&sub, tol, max_iter)?;
        sub_buf = sub.data;
        if rho_block > best_rho {
            best_rho = rho_block;
        }
    }

    Ok(best_rho)
}

/// Iterative Tarjan's strongly connected components algorithm returning flat `(nodes, offsets)` buffers
/// without nested `Vec<Vec<usize>>` allocations.
fn tarjan_scc_matrix_flat(a: &Matrix) -> (Vec<usize>, Vec<usize>) {
    let n = a.nrows();
    let mut index_counter = 0usize;
    let mut indices = vec![usize::MAX; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::with_capacity(n);
    let mut scc_nodes = Vec::with_capacity(n);
    let mut scc_ptr = Vec::with_capacity(n + 1);
    scc_ptr.push(0);
    let mut call_stack: Vec<(usize, usize)> = Vec::with_capacity(n);

    for start in 0..n {
        if indices[start] != usize::MAX {
            continue;
        }
        indices[start] = index_counter;
        lowlink[start] = index_counter;
        index_counter += 1;
        stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((v, next_c)) = call_stack.last_mut() {
            let v_node = *v;
            let row_off = v_node * n;
            let mut descended = false;
            while *next_c < n {
                let w = *next_c;
                *next_c += 1;
                if a.data[row_off + w] <= 0.0 {
                    continue;
                }
                if indices[w] == usize::MAX {
                    indices[w] = index_counter;
                    lowlink[w] = index_counter;
                    index_counter += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                    descended = true;
                    break;
                } else if on_stack[w] && indices[w] < lowlink[v_node] {
                    lowlink[v_node] = indices[w];
                }
            }
            if !descended {
                let _ = call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    if lowlink[v_node] < lowlink[parent] {
                        lowlink[parent] = lowlink[v_node];
                    }
                }
                if lowlink[v_node] == indices[v_node] {
                    while let Some(w) = stack.pop() {
                        on_stack[w] = false;
                        scc_nodes.push(w);
                        if w == v_node {
                            break;
                        }
                    }
                    scc_ptr.push(scc_nodes.len());
                }
            }
        }
    }
    (scc_nodes, scc_ptr)
}

/// Perron-Frobenius spectral radius of an irreducible nonnegative block via shifted power
/// iteration with Collatz-Wielandt upper/lower bracket verification, automatic CSR dispatch
/// for sparse blocks, and zero per-iteration allocations.
fn spectral_radius_irreducible_block(b: &Matrix, tol: f64, max_iter: usize) -> Result<f64> {
    let (inf_n, is_sparse) = b.inf_norm_and_sparse_quarter(0.0);
    spectral_radius_irreducible_block_with_inf(b, inf_n, is_sparse, tol, max_iter)
}

fn spectral_radius_irreducible_block_with_inf(
    b: &Matrix,
    inf_n: f64,
    is_sparse: bool,
    tol: f64,
    max_iter: usize,
) -> Result<f64> {
    let m = b.nrows();
    if inf_n == 0.0 {
        return Ok(0.0);
    }
    let sparse_b = if is_sparse {
        Some(CsrMatrix::from_dense(b, 0.0))
    } else {
        None
    };

    let eta = 0.05 * inf_n;
    let mut v = vec![1.0 / (m as f64).sqrt(); m];
    let mut bv = vec![0.0_f64; m];
    let mut w = vec![0.0_f64; m];
    let mut prev_lambda = 0.0_f64;

    for _iter in 0..max_iter {
        match &sparse_b {
            Some(csr) => csr.matvec_nonneg_into(&v, &mut bv)?,
            None => b.matvec_nonneg_into(&v, &mut bv)?,
        }
        let mut cw_min = f64::INFINITY;
        let mut cw_max = 0.0_f64;
        for i in 0..m {
            if v[i] > 0.0 {
                let r = bv[i] / v[i];
                if r < cw_min {
                    cw_min = r;
                }
                if r > cw_max {
                    cw_max = r;
                }
            }
        }
        let lambda = 0.5 * (cw_min + cw_max);
        if cw_max - cw_min <= tol * (1.0 + lambda.abs()) {
            return Ok(lambda.max(0.0));
        }

        let mut w_max = 0.0_f64;
        for i in 0..m {
            let val = bv[i] + eta * v[i];
            w[i] = val;
            let av = val.abs();
            if av > w_max {
                w_max = av;
            }
        }
        if w_max == 0.0 || !cw_min.is_finite() {
            return Ok(0.0);
        }
        let inv_wmax = 1.0 / w_max;
        for wi in &mut w {
            *wi *= inv_wmax;
        }
        let norm = dot_nonneg_same_len(&w, &w).sqrt();
        if norm == 0.0 {
            return Ok(0.0);
        }
        let inv_norm = 1.0 / norm;
        for wi in &mut w {
            *wi *= inv_norm;
        }
        if (lambda - prev_lambda).abs() <= 0.1 * tol * (1.0 + lambda.abs())
            && (cw_max - cw_min) <= 2.0 * tol * (1.0 + lambda.abs())
        {
            return Ok(lambda.max(0.0));
        }
        prev_lambda = lambda;
        std::mem::swap(&mut v, &mut w);
    }

    Ok(prev_lambda.max(0.0))
}

/// Householder QR factorization $A = Q R$ for dense $m \times n$ matrices ($m \ge n$).
#[derive(Debug, Clone)]
pub struct QrFactorization {
    m: usize,
    n: usize,
    q: Matrix,
    r: Matrix,
}

impl QrFactorization {
    /// Computes the full Householder QR factorization $A = Q R$ where $Q$ is $m \times m$ orthogonal
    /// and $R$ is $m \times n$ upper trapezoidal.
    ///
    /// # Errors
    /// Returns [`BanknetError::EmptyInput`] if empty, or [`BanknetError::DimensionMismatch`] if $m < n$.
    pub fn decompose(a: &Matrix) -> Result<Self> {
        let m = a.nrows();
        let n = a.ncols();
        if m == 0 || n == 0 {
            return Err(BanknetError::EmptyInput {
                context: "QrFactorization::decompose",
            });
        }
        if m < n {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("nrows >= ncols ({n})"),
                actual: format!("{m} x {n}"),
            });
        }
        validate_finite_slice(&a.data, "QrFactorization::decompose")?;

        let mut r = a.clone();
        let mut q = Matrix::identity(m);
        let mut v = vec![0.0_f64; m];
        let mut w_buf = vec![0.0_f64; n];

        for k in 0..n {
            // Scale column slice by max_abs before squaring to eliminate overflow/underflow
            let mut col_scale = 0.0_f64;
            for i in k..m {
                let ax = r.data[i * n + k].abs();
                if ax > col_scale {
                    col_scale = ax;
                }
            }
            if col_scale == 0.0 {
                continue;
            }
            let inv_scale = 1.0 / col_scale;
            let mut norm_sq = 0.0_f64;
            for i in k..m {
                let xs = r.data[i * n + k] * inv_scale;
                norm_sq += xs * xs;
            }
            let norm_x_scaled = norm_sq.sqrt();
            let x0_scaled = r.data[k * n + k] * inv_scale;
            let alpha_scaled = if x0_scaled >= 0.0 {
                -norm_x_scaled
            } else {
                norm_x_scaled
            };
            v[k] = x0_scaled - alpha_scaled;
            for i in (k + 1)..m {
                v[i] = r.data[i * n + k] * inv_scale;
            }
            let mut v_norm_sq = 0.0_f64;
            for &vi in &v[k..m] {
                v_norm_sq += vi * vi;
            }
            if v_norm_sq == 0.0 {
                continue;
            }
            let beta = 2.0 / v_norm_sq;

            // Row-major cache-friendly Householder update on R[k:, k:]:
            // 1) w = R[k:, k:]^T * v, 2) R[k:, k:] -= (beta * v) * w^T
            let w_tail = &mut w_buf[k..n];
            w_tail.fill(0.0);
            for i in k..m {
                let vi = v[i];
                let r_tail = &r.data[i * n + k..i * n + n];
                let (w_chunks, w_rem) = w_tail.as_chunks_mut::<4>();
                let (r_chunks, r_rem) = r_tail.as_chunks::<4>();
                for (wc, rc) in w_chunks.iter_mut().zip(r_chunks.iter()) {
                    for lane in 0..4 {
                        wc[lane] += vi * rc[lane];
                    }
                }
                for (wv, &rv) in w_rem.iter_mut().zip(r_rem.iter()) {
                    *wv += vi * rv;
                }
            }
            for i in k..m {
                let scale = beta * v[i];
                let r_tail = &mut r.data[i * n + k..i * n + n];
                let (r_chunks, r_rem) = r_tail.as_chunks_mut::<4>();
                let (w_chunks, w_rem) = w_tail.as_chunks::<4>();
                for (rc, wc) in r_chunks.iter_mut().zip(w_chunks.iter()) {
                    for lane in 0..4 {
                        rc[lane] -= scale * wc[lane];
                    }
                }
                for (rv, &wv) in r_rem.iter_mut().zip(w_rem.iter()) {
                    *rv -= scale * wv;
                }
            }
            // Enforce exact zeros below diagonal in column k
            for i in (k + 1)..m {
                r.data[i * n + k] = 0.0;
            }

            // Accumulate Q from the right: Q[:, k:] -= beta * (Q[:, k:] * v) * v^T
            let v_tail = &v[k..m];
            let (v_chunks, v_rem) = v_tail.as_chunks::<4>();
            for i in 0..m {
                let row_off = i * m;
                let q_tail = &mut q.data[row_off + k..row_off + m];
                let dot = dot_unrolled4_same_len(q_tail, v_tail);
                let scale = beta * dot;
                let (q_chunks, q_rem) = q_tail.as_chunks_mut::<4>();
                for (qc, &[v0, v1, v2, v3]) in q_chunks.iter_mut().zip(v_chunks.iter()) {
                    qc[0] -= scale * v0;
                    qc[1] -= scale * v1;
                    qc[2] -= scale * v2;
                    qc[3] -= scale * v3;
                }
                for (qv, &vv) in q_rem.iter_mut().zip(v_rem.iter()) {
                    *qv -= scale * vv;
                }
            }
        }

        Ok(Self { m, n, q, r })
    }

    /// Returns the orthogonal factor $Q$ ($m \times m$).
    #[must_use]
    pub fn q(&self) -> &Matrix {
        &self.q
    }

    /// Returns the upper-trapezoidal factor $R$ ($m \times n$).
    #[must_use]
    pub fn r(&self) -> &Matrix {
        &self.r
    }

    /// Solves the linear least-squares problem $\min_x \|A x - b\|_2$.
    ///
    /// # Errors
    /// Returns [`BanknetError`] if dimensions mismatch, `b` is non-finite, or $R$ is rank-deficient.
    pub fn solve_least_squares(&self, b: &[f64]) -> Result<Vec<f64>> {
        if b.len() != self.m {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("rhs length {}", self.m),
                actual: format!("{}", b.len()),
            });
        }
        validate_finite_slice(b, "QrFactorization::solve_least_squares")?;
        let qtb = self.q.matvec_transpose(b)?;
        let tol = 1e-14 * self.r.inf_norm();
        let mut x = vec![0.0_f64; self.n];
        for i in (0..self.n).rev() {
            let mut sum = qtb[i];
            for j in (i + 1)..self.n {
                sum -= self.r.data[i * self.n + j] * x[j];
            }
            let diag = self.r.data[i * self.n + i];
            if diag.abs() <= tol {
                return Err(BanknetError::SingularMatrix {
                    context: "QrFactorization::solve_least_squares",
                    pivot: diag,
                });
            }
            x[i] = sum / diag;
        }
        Ok(x)
    }
}

/// Eigendecomposition $A = V \operatorname{diag}(\lambda) V^\top$ of a real symmetric matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetricEigen {
    /// Eigenvalues sorted in descending algebraic order.
    pub eigenvalues: Vec<f64>,
    /// Columns are the corresponding unit-norm orthogonal eigenvectors ($n \times n$).
    pub eigenvectors: Matrix,
}

/// Computes all eigenvalues and eigenvectors of a real symmetric matrix via cyclic Jacobi rotations
/// to full double precision ($\sim 10^{-14}$).
///
/// # Errors
/// Returns [`BanknetError`] if `a` is non-square, empty, significantly asymmetric, or fails to converge.
pub fn jacobi_eigen_symmetric(a: &Matrix, tol: f64, max_sweeps: usize) -> Result<SymmetricEigen> {
    if !a.is_square() {
        return Err(BanknetError::DimensionMismatch {
            expected: format!("square matrix ({0} x {0})", a.nrows()),
            actual: format!("{} x {}", a.nrows(), a.ncols()),
        });
    }
    let n = a.nrows();
    if n == 0 {
        return Err(BanknetError::EmptyInput {
            context: "jacobi_eigen_symmetric",
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "tol",
            value: tol,
            reason: "tol must be finite and > 0",
        });
    }
    if max_sweeps == 0 {
        return Err(BanknetError::InvalidParameter {
            name: "max_sweeps",
            value: 0.0,
            reason: "max_sweeps must be >= 1",
        });
    }
    validate_finite_slice(&a.data, "jacobi_eigen_symmetric")?;
    let a_max = a.max_abs();
    let sym_tol = 1e-10 * a_max;
    let mut d = Matrix::zeros(n, n);
    for i in 0..n {
        d.data[i * n + i] = a.data[i * n + i];
        for j in (i + 1)..n {
            let diff = (a.data[i * n + j] - a.data[j * n + i]).abs();
            if diff > sym_tol {
                return Err(BanknetError::InvalidParameter {
                    name: "symmetry_error",
                    value: diff,
                    reason: "jacobi_eigen_symmetric requires a symmetric matrix",
                });
            }
            let avg = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
            d.data[i * n + j] = avg;
            d.data[j * n + i] = avg;
        }
    }

    let mut v = Matrix::identity(n);
    if n == 1 {
        return Ok(SymmetricEigen {
            eigenvalues: vec![d.data[0]],
            eigenvectors: v,
        });
    }

    let scale = d.max_abs();
    if scale == 0.0 {
        return Ok(SymmetricEigen {
            eigenvalues: vec![0.0; n],
            eigenvectors: v,
        });
    }
    let threshold = tol * scale;
    let mut converged = false;
    let mut last_off = 0.0_f64;

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d.data[p * n + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        last_off = max_off;
        if max_off <= threshold {
            converged = true;
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d.data[p * n + q];
                if apq.abs() <= 1e-16 * scale {
                    continue;
                }
                let app = d.data[p * n + p];
                let aqq = d.data[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                let rho = s / (1.0 + c);

                d.data[p * n + p] = app - t * apq;
                d.data[q * n + q] = aqq + t * apq;
                d.data[p * n + q] = 0.0;
                d.data[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = d.data[r * n + p];
                        let arq = d.data[r * n + q];
                        let new_rp = arp - s * (arq + rho * arp);
                        let new_rq = arq + s * (arp - rho * arq);
                        d.data[r * n + p] = new_rp;
                        d.data[p * n + r] = new_rp;
                        d.data[r * n + q] = new_rq;
                        d.data[q * n + r] = new_rq;
                    }
                    let vrp = v.data[r * n + p];
                    let vrq = v.data[r * n + q];
                    v.data[r * n + p] = vrp - s * (vrq + rho * vrp);
                    v.data[r * n + q] = vrq + s * (vrp - rho * vrq);
                }
            }
        }
    }

    if !converged {
        return Err(BanknetError::ConvergenceFailure {
            algorithm: "jacobi_eigen_symmetric",
            iterations: max_sweeps,
            residual: last_off,
            tolerance: threshold,
        });
    }

    // Sort eigenvalues descending and reorder eigenvector columns accordingly.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        d.data[j * n + j]
            .partial_cmp(&d.data[i * n + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut eigenvalues = Vec::with_capacity(n);
    let mut eigenvectors = Matrix::zeros(n, n);
    for (new_col, &old_col) in order.iter().enumerate() {
        eigenvalues.push(d.data[old_col * n + old_col]);
        for row in 0..n {
            eigenvectors.data[row * n + new_col] = v.data[row * n + old_col];
        }
    }

    Ok(SymmetricEigen {
        eigenvalues,
        eigenvectors,
    })
}

/// Compressed Sparse Row (CSR) matrix for fast sparse interbank network algebra.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    rows: usize,
    cols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Converts a dense [`Matrix`] into CSR format, retaining entries with `|val| > tol`.
    #[must_use]
    pub fn from_dense(a: &Matrix, tol: f64) -> Self {
        let rows = a.nrows();
        let cols = a.ncols();
        let mut row_ptr = Vec::with_capacity(rows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for r in 0..rows {
            let off = r * cols;
            for c in 0..cols {
                let v = a.data[off + c];
                if v.abs() > tol {
                    col_idx.push(c);
                    values.push(v);
                }
            }
            row_ptr.push(values.len());
        }
        Self {
            rows,
            cols,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Number of rows.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// Number of stored nonzeros.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Sparse matrix-vector product $y = A x$ with 4x unrolled Neumaier compensated row summation.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `x.len() != self.ncols()`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut y = vec![0.0_f64; self.rows];
        self.matvec_into(x, &mut y)?;
        Ok(y)
    }

    /// Zero-allocation sparse matrix-vector product $y = A x$ writing into `out`
    /// with 4x unrolled branchless TwoSum compensated row summation.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `x.len() != self.ncols()` or `out.len() != self.nrows()`.
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.cols {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("vector length {}", self.cols),
                actual: format!("{}", x.len()),
            });
        }
        if out.len() != self.rows {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("output length {}", self.rows),
                actual: format!("{}", out.len()),
            });
        }
        for (r, yr) in out.iter_mut().enumerate() {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            let vals = &self.values[start..end];
            let cols = &self.col_idx[start..end];
            let mut s = [0.0_f64; 4];
            let mut c = [0.0_f64; 4];

            let (v_chunks, v_rem) = vals.as_chunks::<4>();
            let (k_chunks, k_rem) = cols.as_chunks::<4>();
            for (vc, kc) in v_chunks.iter().zip(k_chunks.iter()) {
                for lane in 0..4 {
                    let p = vc[lane] * x[kc[lane]];
                    let sl = s[lane];
                    let t = sl + p;
                    let v = t - sl;
                    c[lane] += (sl - (t - v)) + (p - v);
                    s[lane] = t;
                }
            }
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            two_sum_step(&mut sum, &mut comp, s[0]);
            two_sum_step(&mut sum, &mut comp, s[1]);
            two_sum_step(&mut sum, &mut comp, s[2]);
            two_sum_step(&mut sum, &mut comp, s[3]);
            for (&v, &c_idx) in v_rem.iter().zip(k_rem.iter()) {
                two_sum_step(&mut sum, &mut comp, v * x[c_idx]);
            }
            *yr = (sum + comp) + ((c[0] + c[1]) + (c[2] + c[3]));
        }
        Ok(())
    }

    /// Zero-allocation sparse matrix-vector product $y = A x$ for nonnegative entries and vectors.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `x.len() != self.ncols()` or `out.len() != self.nrows()`.
    pub fn matvec_nonneg_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.cols {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("vector length {}", self.cols),
                actual: format!("{}", x.len()),
            });
        }
        if out.len() != self.rows {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("output length {}", self.rows),
                actual: format!("{}", out.len()),
            });
        }
        for (r, yr) in out.iter_mut().enumerate() {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            let vals = &self.values[start..end];
            let cols = &self.col_idx[start..end];
            let mut acc = [0.0_f64; 4];
            let (v_chunks, v_rem) = vals.as_chunks::<4>();
            let (k_chunks, k_rem) = cols.as_chunks::<4>();
            for (vc, kc) in v_chunks.iter().zip(k_chunks.iter()) {
                for lane in 0..4 {
                    acc[lane] += vc[lane] * x[kc[lane]];
                }
            }
            let mut tail = 0.0_f64;
            for (&v, &c_idx) in v_rem.iter().zip(k_rem.iter()) {
                tail += v * x[c_idx];
            }
            *yr = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + tail;
        }
        Ok(())
    }

    /// Sparse transposed matrix-vector product $y = A^\top x$ with compensated summation.
    ///
    /// # Errors
    /// Returns [`BanknetError::DimensionMismatch`] if `x.len() != self.nrows()`.
    pub fn matvec_transpose(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.rows {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("vector length {}", self.rows),
                actual: format!("{}", x.len()),
            });
        }
        let mut sums = vec![0.0_f64; self.cols];
        let mut comps = vec![0.0_f64; self.cols];
        for (r, &xr) in x.iter().enumerate() {
            if xr == 0.0 {
                continue;
            }
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            for idx in start..end {
                let c = self.col_idx[idx];
                let term = self.values[idx] * xr;
                let s = sums[c];
                let t = s + term;
                if s.abs() >= term.abs() {
                    comps[c] += (s - t) + term;
                } else {
                    comps[c] += (term - t) + s;
                }
                sums[c] = t;
            }
        }
        for c in 0..self.cols {
            sums[c] += comps[c];
        }
        Ok(sums)
    }
}

/// Natural logarithm of the Gamma function $\ln \Gamma(x)$ for $x > 0$ using the
/// Lanczos approximation ($g = 7$, $n = 9$), accurate to $\approx 10^{-14}$.
///
/// # Errors
/// Returns [`BanknetError::InvalidParameter`] if $x \le 0$ or non-finite.
pub fn ln_gamma(x: f64) -> Result<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "x",
            value: x,
            reason: "ln_gamma requires finite x > 0",
        });
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return Ok(ln_gamma(x + 1.0)? - x.ln());
    }
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + (i as f64));
    }
    let t = z + 7.5;
    Ok(0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + sum.ln())
}

/// Internal pair `(P(a, x), Q(a, x))` evaluating the smaller tail directly without
/// `1.0 - (1.0 - q)` catastrophic cancellation.
fn regularized_incomplete_gamma_pq(a: f64, x: f64) -> Result<(f64, f64)> {
    if !a.is_finite() || a <= 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "a",
            value: a,
            reason: "shape a must be finite and > 0",
        });
    }
    if !x.is_finite() || x < 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "x",
            value: x,
            reason: "x must be finite and >= 0",
        });
    }
    if x == 0.0 {
        return Ok((0.0, 1.0));
    }
    let gln = ln_gamma(a)?;
    if x < a + 1.0 {
        // Power series representation for lower tail P(a, x)
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..10_000 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        let p = (sum * (-x + a * x.ln() - gln).exp()).clamp(0.0, 1.0);
        Ok((p, (1.0 - p).clamp(0.0, 1.0)))
    } else {
        // Modified Lentz continued fraction directly for upper tail Q(a, x) = 1 - P(a, x)
        let fpmin = 1e-300_f64;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / fpmin;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=10_000 {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < fpmin {
                d = fpmin;
            }
            c = b + an / c;
            if c.abs() < fpmin {
                c = fpmin;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        let q = ((-x + a * x.ln() - gln).exp() * h).clamp(0.0, 1.0);
        Ok(((1.0 - q).clamp(0.0, 1.0), q))
    }
}

/// Lower regularized incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)} \int_0^x t^{a-1} e^{-t}\,dt$.
///
/// # Errors
/// Returns [`BanknetError::InvalidParameter`] if $a \le 0$, $x < 0$, or inputs are non-finite.
pub fn regularized_incomplete_gamma_p(a: f64, x: f64) -> Result<f64> {
    regularized_incomplete_gamma_pq(a, x).map(|(p, _)| p)
}

/// Regularized incomplete beta function $I_x(a, b) = B(x; a, b) / B(a, b)$ via Lentz continued fraction.
///
/// # Errors
/// Returns [`BanknetError::InvalidParameter`] if $a \le 0$, $b \le 0$, or $x \notin [0, 1]$.
pub fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "a",
            value: a,
            reason: "a must be finite and > 0",
        });
    }
    if !b.is_finite() || b <= 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "b",
            value: b,
            reason: "b must be finite and > 0",
        });
    }
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(BanknetError::InvalidParameter {
            name: "x",
            value: x,
            reason: "x must lie in [0, 1]",
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    let ln_bt = ln_gamma(a + b)? - ln_gamma(a)? - ln_gamma(b)? + a * x.ln() + b * (-x).ln_1p();
    let bt = ln_bt.exp();
    let threshold = (a + 1.0) / (a + b + 2.0);
    if x < threshold {
        Ok((bt * betacf(a, b, x) / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0))
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let fpmin = 1e-300_f64;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < fpmin {
        d = fpmin;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=2_000 {
        let fm = m as f64;
        let m2 = 2.0 * fm;
        let aa = fm * (b - fm) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + fm) * (qab + fm) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    h
}

/// Standard normal CDF $\Phi(x) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^x e^{-t^2/2}\,dt$
/// accurate to $\approx 10^{-15}$.
#[must_use]
pub fn normal_cdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    if x == 0.0 {
        return 0.5;
    }
    let z = 0.5 * x * x;
    let (p_half, q_half) = regularized_incomplete_gamma_pq(0.5, z).unwrap_or((1.0, 0.0));
    if x > 0.0 {
        0.5 * (1.0 + p_half)
    } else {
        // Direct upper incomplete gamma avoids `1 - (1 - q)` catastrophic cancellation in deep left tail.
        0.5 * q_half
    }
}

/// Standard normal inverse CDF (quantile) $\Phi^{-1}(p)$ for $p \in (0, 1)$,
/// computed via Acklam's rational approximation refined with two Halley steps to full IEEE-754 precision.
///
/// # Errors
/// Returns [`BanknetError::InvalidParameter`] if $p \notin (0, 1)$ or non-finite.
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(BanknetError::InvalidParameter {
            name: "p",
            value: p,
            reason: "probability p must lie strictly in (0, 1)",
        });
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    let mut x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps for full 53-bit precision using tail-symmetric CDF error
    // so extreme right-tail probabilities (1 - p < 1e-15) avoid 1 - Phi(x) cancellation.
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    for _ in 0..2 {
        let err = if p <= 0.5 {
            normal_cdf(x) - p
        } else {
            (1.0 - p) - normal_cdf(-x)
        };
        let pdf = inv_sqrt_2pi * (-0.5 * x * x).exp();
        if pdf == 0.0 || !pdf.is_finite() {
            break;
        }
        let u = err / pdf;
        let denom = 1.0 + 0.5 * x * u;
        if denom == 0.0 || !denom.is_finite() {
            break;
        }
        x -= u / denom;
    }
    Ok(x)
}

/// Student-$t$ cumulative distribution function $F_\nu(t)$ with $\nu > 0$ degrees of freedom.
///
/// # Errors
/// Returns [`BanknetError::InvalidParameter`] if `df <= 0` or inputs are non-finite.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    if !t.is_finite() {
        return Err(BanknetError::InvalidParameter {
            name: "t",
            value: t,
            reason: "t statistic must be finite",
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "df",
            value: df,
            reason: "degrees of freedom must be finite and > 0",
        });
    }
    let ratio = t / df.sqrt();
    let x = if ratio.is_finite() {
        let r2 = ratio * ratio;
        if r2.is_finite() {
            1.0 / (1.0 + r2)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let ib = regularized_incomplete_beta(0.5 * df, 0.5, x)?;
    if t >= 0.0 {
        Ok(1.0 - 0.5 * ib)
    } else {
        Ok(0.5 * ib)
    }
}

/// Chi-squared cumulative distribution function $F_{\chi^2_\nu}(x)$ for $x \ge 0$, $\nu > 0$.
///
/// # Errors
/// Returns [`BanknetError::InvalidParameter`] if `x < 0` or `df <= 0`.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !x.is_finite() || x < 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "x",
            value: x,
            reason: "chi2 argument must be finite and >= 0",
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "df",
            value: df,
            reason: "chi2 degrees of freedom must be finite and > 0",
        });
    }
    regularized_incomplete_gamma_p(0.5 * df, 0.5 * x)
}

/// Snedecor $F$-distribution cumulative distribution function $F_{d_1, d_2}(x)$ for $x \ge 0$.
///
/// # Errors
/// Returns [`BanknetError::InvalidParameter`] if $x < 0$, $d_1 \le 0$, or $d_2 \le 0$.
pub fn f_cdf(x: f64, d1: f64, d2: f64) -> Result<f64> {
    if !x.is_finite() || x < 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "x",
            value: x,
            reason: "F argument must be finite and >= 0",
        });
    }
    if !d1.is_finite() || d1 <= 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "d1",
            value: d1,
            reason: "numerator df must be finite and > 0",
        });
    }
    if !d2.is_finite() || d2 <= 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "d2",
            value: d2,
            reason: "denominator df must be finite and > 0",
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    let num = d1 * x;
    let denom = num + d2;
    if !num.is_finite() || !denom.is_finite() {
        return Ok(1.0);
    }
    let z = num / denom;
    regularized_incomplete_beta(0.5 * d1, 0.5 * d2, z)
}

/// Result of a two-sample Welch $t$-test with exact Welch–Satterthwaite degrees of freedom.
#[derive(Debug, Clone, PartialEq)]
pub struct TwoSampleTestResult {
    /// Mean difference $\bar{x}_a - \bar{x}_b$.
    pub mean_diff: f64,
    /// Welch standard error $\sqrt{s_a^2 / n_a + s_b^2 / n_b}$.
    pub std_error: f64,
    /// Welch $t$-statistic.
    pub t_stat: f64,
    /// Welch–Satterthwaite effective degrees of freedom.
    pub df: f64,
    /// Exact two-sided $p$-value.
    pub p_value: f64,
}

/// Performs an unequal-variance two-sample Welch $t$-test comparing `sample_a` and `sample_b`.
///
/// # Errors
/// Returns [`BanknetError`] if either sample has fewer than 2 observations, contains non-finite
/// values, or both samples have zero variance.
pub fn welch_t_test(sample_a: &[f64], sample_b: &[f64]) -> Result<TwoSampleTestResult> {
    if sample_a.len() < 2 || sample_b.len() < 2 {
        return Err(BanknetError::InvalidParameter {
            name: "sample_len",
            value: sample_a.len().min(sample_b.len()) as f64,
            reason: "Welch t-test requires at least 2 observations per sample",
        });
    }
    let stats_a = WelfordStats::from_slice(sample_a)?;
    let stats_b = WelfordStats::from_slice(sample_b)?;
    let mean_a = stats_a.mean().unwrap_or(0.0);
    let mean_b = stats_b.mean().unwrap_or(0.0);
    let var_a = stats_a.sample_variance().unwrap_or(0.0);
    let var_b = stats_b.sample_variance().unwrap_or(0.0);
    let na = sample_a.len() as f64;
    let nb = sample_b.len() as f64;
    let va_n = var_a / na;
    let vb_n = var_b / nb;
    let se_sq = va_n + vb_n;
    if se_sq <= 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "pooled_variance",
            value: 0.0,
            reason: "at least one sample must have strictly positive variance",
        });
    }
    let se = se_sq.sqrt();
    let diff = mean_a - mean_b;
    let t_stat = diff / se;
    let denom = (va_n * va_n) / (na - 1.0) + (vb_n * vb_n) / (nb - 1.0);
    let df = (se_sq * se_sq) / denom;
    // Evaluate lower tail at -|t| directly to avoid 1.0 - (1.0 - 0.5 * ib) cancellation for small p-values.
    let lower_tail = student_t_cdf(-t_stat.abs(), df)?;
    let p_value = (2.0 * lower_tail).clamp(0.0, 1.0);
    Ok(TwoSampleTestResult {
        mean_diff: diff,
        std_error: se,
        t_stat,
        df,
        p_value,
    })
}

/// Computes the Jarque–Bera normality test statistic and asymptotic $\chi^2_2$ $p$-value.
///
/// # Errors
/// Returns [`BanknetError`] if fewer than 4 observations are provided or variance is zero.
pub fn jarque_bera_test(values: &[f64]) -> Result<(f64, f64)> {
    if values.len() < 4 {
        return Err(BanknetError::InvalidParameter {
            name: "sample_len",
            value: values.len() as f64,
            reason: "Jarque-Bera test requires at least 4 observations",
        });
    }
    let stats = WelfordStats::from_slice(values)?;
    let n = values.len() as f64;
    let mean = stats.mean().unwrap_or(0.0);
    let pop_var = stats.population_variance().unwrap_or(0.0);
    if pop_var <= 0.0 {
        return Err(BanknetError::InvalidParameter {
            name: "variance",
            value: 0.0,
            reason: "Jarque-Bera test requires positive variance",
        });
    }
    let mut m3 = 0.0_f64;
    let mut m4 = 0.0_f64;
    for &x in values {
        let d = x - mean;
        let d2 = d * d;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m3 /= n;
    m4 /= n;
    let skew = m3 / pop_var.powf(1.5);
    let kurt_excess = m4 / (pop_var * pop_var) - 3.0;
    let jb = (n / 6.0) * (skew * skew + 0.25 * kurt_excess * kurt_excess);
    // Exact chi^2_2 survival function exp(-jb / 2) avoids 1 - chi2_cdf cancellation in deep upper tail.
    let p_val = (-0.5 * jb).exp().clamp(0.0, 1.0);
    Ok((jb, p_val))
}
