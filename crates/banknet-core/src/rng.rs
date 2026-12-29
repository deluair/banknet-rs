//! Zero-dependency deterministic pseudo-random number generation and probability
//! sampling for Monte Carlo shock scenarios, nonparametric bootstrapping, and
//! stochastic Anand–Craig–von Peter Minimum-Density reconstruction.
//!
//! Uses `SplitMix64` for seed expansion and stream-indexed initialization of
//! `Xoshiro256PlusPlus`, ensuring bit-for-bit reproducibility across single-threaded
//! and `std::thread::scope` multi-core runs.

use crate::error::{BanknetError, Result};
use crate::linalg::{dot_unrolled4_same_len, log_sum_exp, validate_finite_slice, Matrix};

/// SplitMix64 mixer used to expand a 64-bit seed into high-entropy state words
/// and derive independent deterministic substream seeds `(master_seed, stream_id)`.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes SplitMix64 with the given 64-bit seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next mixed 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Deterministic `Xoshiro256++` pseudo-random number generator (Blackman & Vigna 2018).
#[derive(Debug, Clone)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Creates a new generator seeded via [`SplitMix64`].
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Derives an independent deterministic substream generator from `(master_seed, stream_id)`.
    ///
    /// Guarantees identical output for a given `stream_id` regardless of thread scheduling.
    #[must_use]
    pub fn from_stream(master_seed: u64, stream_id: u64) -> Self {
        let mut mixer =
            SplitMix64::new(master_seed ^ stream_id.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let derived = mixer.next_u64() ^ mixer.next_u64().rotate_left(17);
        Self::from_seed(derived)
    }

    /// Returns the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Returns a uniform `f64` in $[0, 1)$ with full 53-bit significand precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Returns a strictly open uniform `f64` in $(0, 1)$ suitable for logarithms.
    #[inline]
    pub fn next_f64_open(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Returns a uniform integer in `0..upper` using Lemire's fast divisionless multiply-shift rejection method.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if `upper == 0`.
    #[inline]
    pub fn next_usize_bounded(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(BanknetError::InvalidParameter {
                name: "upper",
                value: 0.0,
                reason: "upper bound must be >= 1",
            });
        }
        let n = upper as u64;
        let mut x = self.next_u64();
        let mut m = u128::from(x) * u128::from(n);
        let mut l = m as u64;
        if l < n {
            let t = n.wrapping_neg() % n;
            while l < t {
                x = self.next_u64();
                m = u128::from(x) * u128::from(n);
                l = m as u64;
            }
        }
        Ok((m >> 64) as usize)
    }

    /// Internal fast Lemire bounded draw when caller guarantees `upper >= 1`.
    #[inline]
    pub(crate) fn next_usize_bounded_unchecked(&mut self, upper: usize) -> usize {
        let n = upper as u64;
        let mut x = self.next_u64();
        let mut m = u128::from(x) * u128::from(n);
        let mut l = m as u64;
        if l < n {
            let t = n.wrapping_neg() % n;
            while l < t {
                x = self.next_u64();
                m = u128::from(x) * u128::from(n);
                l = m as u64;
            }
        }
        (m >> 64) as usize
    }

    /// Draws a standard normal variate $Z \sim \mathcal{N}(0, 1)$ via the Marsaglia polar method.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(v * factor);
                return u * factor;
            }
        }
    }

    /// Draws a normal variate $X \sim \mathcal{N}(\mu, \sigma^2)$.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if `std_dev < 0.0` or non-finite.
    pub fn normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
        if !mean.is_finite() {
            return Err(BanknetError::InvalidParameter {
                name: "mean",
                value: mean,
                reason: "mean must be finite",
            });
        }
        if !std_dev.is_finite() || std_dev < 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "std_dev",
                value: std_dev,
                reason: "standard deviation must be finite and nonnegative",
            });
        }
        Ok(mean + std_dev * self.standard_normal())
    }

    /// Draws a Gamma variate $\operatorname{Gamma}(\alpha, \beta)$ (shape $\alpha > 0$, scale $\beta > 0$)
    /// using the Marsaglia–Tsang (2000) rejection method.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if `shape <= 0.0` or `scale <= 0.0`.
    pub fn gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "shape",
                value: shape,
                reason: "gamma shape parameter must be finite and > 0",
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "scale",
                value: scale,
                reason: "gamma scale parameter must be finite and > 0",
            });
        }
        if shape < 1.0 {
            let g = self.gamma(shape + 1.0, 1.0)?;
            let u = self.next_f64_open();
            return Ok(g * u.powf(1.0 / shape) * scale);
        }
        let d = shape - (1.0 / 3.0);
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.standard_normal();
            let v_base = 1.0 + c * x;
            if v_base <= 0.0 {
                continue;
            }
            let v = v_base * v_base * v_base;
            let u = self.next_f64_open();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(d * v * scale);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(d * v * scale);
            }
        }
    }

    /// Draws a chi-squared variate $\chi^2_\nu = \operatorname{Gamma}(\nu / 2, 2)$.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if `df <= 0.0`.
    pub fn chi_squared(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "df",
                value: df,
                reason: "degrees of freedom must be finite and > 0",
            });
        }
        self.gamma(0.5 * df, 2.0)
    }

    /// Draws a Beta variate $\operatorname{Beta}(\alpha, \beta)$ via independent Gamma draws.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if `alpha <= 0.0` or `beta <= 0.0`.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.gamma(alpha, 1.0)?;
        let y = self.gamma(beta, 1.0)?;
        let sum = x + y;
        if sum == 0.0 {
            return Ok(0.5);
        }
        Ok((x / sum).clamp(0.0, 1.0))
    }

    /// Draws a Dirichlet variate $\operatorname{Dirichlet}(\alpha_1, \dots, \alpha_K)$ on the simplex.
    ///
    /// # Errors
    /// Returns [`BanknetError`] if `alphas` is empty or contains non-positive / non-finite values.
    pub fn dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(BanknetError::EmptyInput {
                context: "Xoshiro256PlusPlus::dirichlet",
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0_f64;
        for &a in alphas {
            let g = self.gamma(a, 1.0)?;
            draws.push(g);
            sum += g;
        }
        if sum <= 0.0 {
            let inv = 1.0 / (alphas.len() as f64);
            draws.fill(inv);
            return Ok(draws);
        }
        for d in &mut draws {
            *d /= sum;
        }
        Ok(draws)
    }

    /// Draws a univariate Student-$t_\nu$ variate with $\nu > 0$ degrees of freedom.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if `df <= 0.0`.
    pub fn student_t(&mut self, df: f64) -> Result<f64> {
        let u = self.chi_squared(df)?;
        let z = self.standard_normal();
        Ok(z / (u / df).sqrt())
    }

    /// Draws a multivariate Normal vector $\mathcal{N}(\mu, C C^\top)$ given the lower-triangular
    /// Cholesky factor $C$.
    ///
    /// # Errors
    /// Returns [`BanknetError`] on dimension mismatch or non-finite mean.
    pub fn multivariate_normal(&mut self, mean: &[f64], chol_lower: &Matrix) -> Result<Vec<f64>> {
        let k = mean.len();
        let mut z = vec![0.0_f64; k];
        let mut out = vec![0.0_f64; k];
        self.multivariate_normal_into(mean, chol_lower, &mut z, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation multivariate Normal draw writing into `out` using workspace `z_scratch`.
    ///
    /// # Errors
    /// Returns [`BanknetError`] on dimension mismatch or non-finite mean.
    pub fn multivariate_normal_into(
        &mut self,
        mean: &[f64],
        chol_lower: &Matrix,
        z_scratch: &mut [f64],
        out: &mut [f64],
    ) -> Result<()> {
        let k = mean.len();
        if !chol_lower.is_square() || chol_lower.nrows() != k {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("{k} x {k} Cholesky factor"),
                actual: format!("{} x {}", chol_lower.nrows(), chol_lower.ncols()),
            });
        }
        if z_scratch.len() != k || out.len() != k {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("z_scratch and out length {k}"),
                actual: format!("z={}, out={}", z_scratch.len(), out.len()),
            });
        }
        validate_finite_slice(mean, "multivariate_normal::mean")?;
        for slot in z_scratch.iter_mut() {
            *slot = self.standard_normal();
        }
        let c_slice = chol_lower.as_slice();
        for i in 0..k {
            let row = &c_slice[i * k..i * k + (i + 1)];
            out[i] = mean[i] + dot_unrolled4_same_len(row, &z_scratch[..=i]);
        }
        Ok(())
    }

    /// Draws a covariance-matched multivariate Student-$t_\nu(\mu, \Sigma)$ vector ($\nu > 2$)
    /// given the lower-triangular Cholesky factor $C$ of $\Sigma = C C^\top$, so that
    /// $\operatorname{Cov}(X) = \Sigma$ identically.
    ///
    /// # Errors
    /// Returns [`BanknetError`] if `df <= 2.0` or dimensions mismatch.
    pub fn multivariate_student_t(
        &mut self,
        mean: &[f64],
        chol_lower: &Matrix,
        df: f64,
    ) -> Result<Vec<f64>> {
        let k = mean.len();
        let mut z = vec![0.0_f64; k];
        let mut out = vec![0.0_f64; k];
        self.multivariate_student_t_into(mean, chol_lower, df, &mut z, &mut out)?;
        Ok(out)
    }

    /// Internal zero-validation multivariate Normal draw with pre-validated `mean` and `chol_lower`.
    #[inline]
    pub(crate) fn multivariate_normal_fast_into(
        &mut self,
        mean: &[f64],
        chol_slice: &[f64],
        z_scratch: &mut [f64],
        out: &mut [f64],
    ) {
        let k = mean.len();
        for slot in z_scratch.iter_mut() {
            *slot = self.standard_normal();
        }
        if k == 3 {
            let z0 = z_scratch[0];
            let z1 = z_scratch[1];
            let z2 = z_scratch[2];
            out[0] = mean[0] + chol_slice[0] * z0;
            out[1] = mean[1] + (chol_slice[3] * z0 + chol_slice[4] * z1);
            out[2] = mean[2] + (chol_slice[6] * z0 + chol_slice[7] * z1 + chol_slice[8] * z2);
            return;
        }
        for i in 0..k {
            let row = &chol_slice[i * k..i * k + (i + 1)];
            out[i] = mean[i] + dot_unrolled4_same_len(row, &z_scratch[..=i]);
        }
    }

    /// Draws a Marsaglia–Tsang Gamma(shape, 2.0) variate using precomputed `(d, c)` for `shape >= 1.0`.
    #[inline]
    pub(crate) fn gamma_ge1_scale2_precomp(&mut self, d: f64, c: f64) -> f64 {
        loop {
            let x = self.standard_normal();
            let v_base = 1.0 + c * x;
            if v_base <= 0.0 {
                continue;
            }
            let v = v_base * v_base * v_base;
            let u = self.next_f64_open();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return d * v * 2.0;
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return d * v * 2.0;
            }
        }
    }

    /// Internal zero-validation covariance-matched multivariate Student-$t_\nu$ draw
    /// using precomputed Cholesky slice and scale factors (`df >= 2.0` -> `shape >= 1.0`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn multivariate_student_t_fast_into(
        &mut self,
        mean: &[f64],
        chol_slice: &[f64],
        df: f64,
        gamma_d: f64,
        gamma_c: f64,
        t_num: f64,
        z_scratch: &mut [f64],
        out: &mut [f64],
    ) {
        let k = mean.len();
        for slot in z_scratch.iter_mut() {
            *slot = self.standard_normal();
        }
        let u = self.gamma_ge1_scale2_precomp(gamma_d, gamma_c);
        let scale = t_num / (u / df).sqrt();
        if k == 3 {
            let z0 = z_scratch[0];
            let z1 = z_scratch[1];
            let z2 = z_scratch[2];
            out[0] = mean[0] + scale * (chol_slice[0] * z0);
            out[1] = mean[1] + scale * (chol_slice[3] * z0 + chol_slice[4] * z1);
            out[2] =
                mean[2] + scale * (chol_slice[6] * z0 + chol_slice[7] * z1 + chol_slice[8] * z2);
            return;
        }
        for i in 0..k {
            let row = &chol_slice[i * k..i * k + (i + 1)];
            out[i] = mean[i] + scale * dot_unrolled4_same_len(row, &z_scratch[..=i]);
        }
    }

    /// Zero-allocation covariance-matched multivariate Student-$t_\nu$ draw writing into `out`
    /// using workspace `z_scratch`.
    ///
    /// # Errors
    /// Returns [`BanknetError`] if `df <= 2.0` or dimensions mismatch.
    pub fn multivariate_student_t_into(
        &mut self,
        mean: &[f64],
        chol_lower: &Matrix,
        df: f64,
        z_scratch: &mut [f64],
        out: &mut [f64],
    ) -> Result<()> {
        if !df.is_finite() || df <= 2.0 {
            return Err(BanknetError::InvalidParameter {
                name: "df",
                value: df,
                reason: "covariance-matched multivariate Student-t requires df > 2",
            });
        }
        let k = mean.len();
        if !chol_lower.is_square() || chol_lower.nrows() != k {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("{k} x {k} Cholesky factor"),
                actual: format!("{} x {}", chol_lower.nrows(), chol_lower.ncols()),
            });
        }
        if z_scratch.len() != k || out.len() != k {
            return Err(BanknetError::DimensionMismatch {
                expected: format!("z_scratch and out length {k}"),
                actual: format!("z={}, out={}", z_scratch.len(), out.len()),
            });
        }
        validate_finite_slice(mean, "multivariate_student_t::mean")?;
        for slot in z_scratch.iter_mut() {
            *slot = self.standard_normal();
        }
        let u = self.chi_squared(df)?;
        let scale = ((df - 2.0) / df).sqrt() / (u / df).sqrt();
        let c_slice = chol_lower.as_slice();
        for i in 0..k {
            let row = &c_slice[i * k..i * k + (i + 1)];
            out[i] = mean[i] + scale * dot_unrolled4_same_len(row, &z_scratch[..=i]);
        }
        Ok(())
    }

    /// In-place Fisher–Yates shuffle of `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        for i in (1..n).rev() {
            if let Ok(j) = self.next_usize_bounded(i + 1) {
                slice.swap(i, j);
            }
        }
    }

    /// Draws an index $i \in \{0, \dots, m-1\}$ from log-unnormalized weights using `log_sum_exp`
    /// stabilization (entries equal to `f64::NEG_INFINITY` have zero probability).
    ///
    /// # Errors
    /// Returns an error if `log_weights` is empty, contains `NaN`/`+Inf`, or has zero total mass.
    pub fn categorical_from_log_weights(&mut self, log_weights: &[f64]) -> Result<usize> {
        let lse = log_sum_exp(log_weights)?;
        if lse == f64::NEG_INFINITY {
            return Err(BanknetError::InvalidParameter {
                name: "log_weights",
                value: f64::NEG_INFINITY,
                reason: "at least one category must have finite positive weight",
            });
        }
        let u = self.next_f64();
        let mut cdf = 0.0_f64;
        let mut last_valid = 0usize;
        for (i, &lw) in log_weights.iter().enumerate() {
            if lw == f64::NEG_INFINITY {
                continue;
            }
            last_valid = i;
            cdf += (lw - lse).exp();
            if u < cdf {
                return Ok(i);
            }
        }
        Ok(last_valid)
    }
}

/// Deterministic `Xoshiro256**` pseudo-random number generator (Blackman & Vigna 2018).
#[derive(Debug, Clone)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256StarStar {
    /// Creates a new `Xoshiro256**` generator seeded via [`SplitMix64`].
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Derives an independent deterministic substream from `(master_seed, stream_id)`.
    #[must_use]
    pub fn from_stream(master_seed: u64, stream_id: u64) -> Self {
        let mut mixer =
            SplitMix64::new(master_seed ^ stream_id.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let derived = mixer.next_u64() ^ mixer.next_u64().rotate_left(17);
        Self::from_seed(derived)
    }

    /// Returns the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Returns a uniform `f64` in $[0, 1)$ with full 53-bit significand precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Returns a strictly open uniform `f64` in $(0, 1)$.
    #[inline]
    pub fn next_f64_open(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Draws a standard normal variate $Z \sim \mathcal{N}(0, 1)$ via the Marsaglia polar method.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(v * factor);
                return u * factor;
            }
        }
    }

    /// Draws a Gamma variate $\operatorname{Gamma}(\alpha, \beta)$ via Marsaglia–Tsang (2000).
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if `shape <= 0.0` or `scale <= 0.0`.
    pub fn gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "shape",
                value: shape,
                reason: "gamma shape parameter must be finite and > 0",
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "scale",
                value: scale,
                reason: "gamma scale parameter must be finite and > 0",
            });
        }
        if shape < 1.0 {
            let g = self.gamma(shape + 1.0, 1.0)?;
            let u = self.next_f64_open();
            return Ok(g * u.powf(1.0 / shape) * scale);
        }
        let d = shape - (1.0 / 3.0);
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.standard_normal();
            let v_base = 1.0 + c * x;
            if v_base <= 0.0 {
                continue;
            }
            let v = v_base * v_base * v_base;
            let u = self.next_f64_open();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(d * v * scale);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(d * v * scale);
            }
        }
    }

    /// Draws a Beta variate $\operatorname{Beta}(\alpha, \beta)$.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if parameters are invalid.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.gamma(alpha, 1.0)?;
        let y = self.gamma(beta, 1.0)?;
        let sum = x + y;
        if sum == 0.0 {
            return Ok(0.5);
        }
        Ok((x / sum).clamp(0.0, 1.0))
    }

    /// Draws a Student-$t_\nu$ variate with $\nu > 0$ degrees of freedom.
    ///
    /// # Errors
    /// Returns [`BanknetError::InvalidParameter`] if `df <= 0.0`.
    pub fn student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(BanknetError::InvalidParameter {
                name: "df",
                value: df,
                reason: "degrees of freedom must be finite and > 0",
            });
        }
        let u = self.gamma(0.5 * df, 2.0)?;
        let z = self.standard_normal();
        Ok(z / (u / df).sqrt())
    }
}
