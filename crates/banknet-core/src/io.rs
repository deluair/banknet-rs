//! Zero-dependency RFC-4180 CSV parser/writer, JSON serializer, and typed loaders
//! for real BIS Locational Banking Statistics (`bis_lbs_real.csv`), FDIC Wholesale
//! Funding (`bank_wholesale_funding_real.csv`), FDIC Call Reports (`fdic_call_reports_real.csv`),
//! and generic bilateral exposure matrices.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::clearing::{
    ClearingBoundsResult, ClearingEquilibrium, ClearingResult, RescueEvaluation,
};
use crate::debtrank::{DebtRankProfileResult, DebtRankResult};
use crate::error::{BanknetError, Result};
use crate::firesale::{
    BankPortfolio, BootstrapInterval, FireSaleBatchResult, FireSaleSingleResult,
    GltAnalyticalResult, ScenarioMetricStats,
};
use crate::linalg::{neumaier_sum, Matrix};
use crate::network::{InterbankNetwork, NetworkMarginals};
use crate::reconstruction::{MinDensEnsembleResult, MinDensResult, RasResult};

/// Parsed tabular CSV document with header names and string rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column header names from row 1.
    pub headers: Vec<String>,
    /// Data rows (each row has one string per column).
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Loads a CSV file from disk using RFC-4180 quoting rules.
    ///
    /// # Errors
    /// Returns [`BanknetError::IoError`], [`BanknetError::EmptyInput`], or [`BanknetError::ParseError`].
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .map_err(|e| BanknetError::io(format!("opening CSV `{}`", path_ref.display()), e))?;
        let reader = BufReader::new(file);
        Self::from_reader(reader)
    }

    /// Parses a CSV document from any [`BufRead`] stream.
    ///
    /// # Errors
    /// Returns [`BanknetError::EmptyInput`], [`BanknetError::IoError`], or [`BanknetError::ParseError`].
    pub fn from_reader<R: BufRead>(reader: R) -> Result<Self> {
        let mut lines = reader.lines();
        let header_line = match lines.next() {
            Some(Ok(line)) => line,
            Some(Err(e)) => return Err(BanknetError::io("reading CSV header", e)),
            None => {
                return Err(BanknetError::EmptyInput {
                    context: "CsvTable::from_reader",
                });
            }
        };
        let header_clean = header_line.trim_start_matches('\u{feff}');
        let headers = parse_csv_line(header_clean, 1)?;
        if headers.is_empty() {
            return Err(BanknetError::EmptyInput {
                context: "CsvTable headers",
            });
        }
        let expected_cols = headers.len();
        let mut rows = Vec::new();
        for (idx, line_res) in lines.enumerate() {
            let line_no = idx + 2;
            let line =
                line_res.map_err(|e| BanknetError::io(format!("reading CSV line {line_no}"), e))?;
            if line.trim().is_empty() {
                continue;
            }
            let fields = parse_csv_line(&line, line_no)?;
            if fields.len() != expected_cols {
                return Err(BanknetError::ParseError {
                    line: line_no,
                    column: format!("col_count={}", fields.len()),
                    message: format!("expected {expected_cols} columns, found {}", fields.len()),
                });
            }
            rows.push(fields);
        }
        Ok(Self { headers, rows })
    }

    /// Returns the 0-based index of a required column header.
    ///
    /// # Errors
    /// Returns [`BanknetError::ParseError`] if `name` is missing from the header.
    pub fn col_index(&self, name: &str) -> Result<usize> {
        self.headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| BanknetError::ParseError {
                line: 1,
                column: name.to_string(),
                message: format!("required column `{name}` not found in CSV header"),
            })
    }

    /// Writes the CSV table to disk with RFC-4180 quoting where required.
    ///
    /// # Errors
    /// Returns [`BanknetError::IoError`] on write failure.
    pub fn write_to_path(&self, path: impl AsRef<Path>) -> Result<()> {
        let path_ref = path.as_ref();
        let file = File::create(path_ref)
            .map_err(|e| BanknetError::io(format!("creating CSV `{}`", path_ref.display()), e))?;
        let mut w = BufWriter::new(file);
        write_csv_row(&mut w, &self.headers)
            .map_err(|e| BanknetError::io("writing CSV header", e))?;
        for row in &self.rows {
            write_csv_row(&mut w, row).map_err(|e| BanknetError::io("writing CSV row", e))?;
        }
        w.flush()
            .map_err(|e| BanknetError::io("flushing CSV writer", e))?;
        Ok(())
    }
}

/// Parses a single RFC-4180 CSV line (supporting quoted commas and `""` escapes).
///
/// # Errors
/// Returns [`BanknetError::ParseError`] on an unterminated quoted string.
pub fn parse_csv_line(line: &str, line_no: usize) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    let mut col_idx = 0usize;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' && cur.is_empty() {
            in_quotes = true;
        } else if ch == ',' {
            fields.push(cur);
            cur = String::new();
            col_idx += 1;
        } else if ch == '\r' {
            // Ignore trailing CR in CRLF inputs.
        } else {
            cur.push(ch);
        }
    }
    if in_quotes {
        return Err(BanknetError::ParseError {
            line: line_no,
            column: format!("col_{col_idx}"),
            message: "unterminated quoted CSV field".to_string(),
        });
    }
    fields.push(cur);
    Ok(fields)
}

fn write_csv_row<W: Write>(w: &mut W, fields: &[String]) -> std::io::Result<()> {
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        let needs_quotes = field.contains(',')
            || field.contains('"')
            || field.contains('\n')
            || field.contains('\r');
        if needs_quotes {
            w.write_all(b"\"")?;
            for ch in field.chars() {
                if ch == '"' {
                    w.write_all(b"\"\"")?;
                } else {
                    let mut buf = [0u8; 4];
                    w.write_all(ch.encode_utf8(&mut buf).as_bytes())?;
                }
            }
            w.write_all(b"\"")?;
        } else {
            w.write_all(field.as_bytes())?;
        }
    }
    w.write_all(b"\n")
}

/// Parses a required finite `f64` from a CSV cell.
///
/// # Errors
/// Returns [`BanknetError::ParseError`] if empty, unparseable, or non-finite.
pub fn parse_f64_required(raw: &str, line: usize, column: &str) -> Result<f64> {
    let trimmed = raw.trim();
    let v: f64 = trimmed.parse().map_err(|_| BanknetError::ParseError {
        line,
        column: column.to_string(),
        message: format!("invalid f64 value `{trimmed}`"),
    })?;
    if !v.is_finite() {
        return Err(BanknetError::ParseError {
            line,
            column: column.to_string(),
            message: format!("non-finite f64 value `{trimmed}`"),
        });
    }
    Ok(v)
}

/// Parses an optional finite `f64` from a CSV cell (empty string maps to `Ok(None)`).
///
/// # Errors
/// Returns [`BanknetError::ParseError`] if non-empty and unparseable or non-finite.
pub fn parse_f64_optional(raw: &str, line: usize, column: &str) -> Result<Option<f64>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    parse_f64_required(trimmed, line, column).map(Some)
}

/// Parses a required `i64` from a CSV cell.
///
/// # Errors
/// Returns [`BanknetError::ParseError`] if empty or unparseable.
pub fn parse_i64_required(raw: &str, line: usize, column: &str) -> Result<i64> {
    let trimmed = raw.trim();
    trimmed.parse().map_err(|_| BanknetError::ParseError {
        line,
        column: column.to_string(),
        message: format!("invalid i64 value `{trimmed}`"),
    })
}

/// Parses an optional `i64` from a CSV cell (empty string maps to `Ok(None)`).
///
/// # Errors
/// Returns [`BanknetError::ParseError`] if non-empty and unparseable.
pub fn parse_i64_optional(raw: &str, line: usize, column: &str) -> Result<Option<i64>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    parse_i64_required(trimmed, line, column).map(Some)
}

/// Streaming RFC-4180 CSV row reader operating line-by-line over any [`BufRead`] source
/// without buffering the entire table in memory.
pub struct CsvStreamReader<R: BufRead> {
    reader: R,
    headers: Vec<String>,
    line_no: usize,
    line_buf: String,
}

impl<R: BufRead> CsvStreamReader<R> {
    /// Initializes a streaming CSV reader by parsing the header line.
    ///
    /// # Errors
    /// Returns [`BanknetError::EmptyInput`], [`BanknetError::IoError`], or [`BanknetError::ParseError`].
    pub fn new(mut reader: R) -> Result<Self> {
        let mut header_line = String::new();
        let n_read = reader
            .read_line(&mut header_line)
            .map_err(|e| BanknetError::io("reading streaming CSV header", e))?;
        if n_read == 0 {
            return Err(BanknetError::EmptyInput {
                context: "CsvStreamReader::new",
            });
        }
        let trimmed = header_line
            .trim_end_matches(&['\r', '\n'][..])
            .trim_start_matches('\u{feff}');
        let headers = parse_csv_line(trimmed, 1)?;
        if headers.is_empty() {
            return Err(BanknetError::EmptyInput {
                context: "CsvStreamReader headers",
            });
        }
        Ok(Self {
            reader,
            headers,
            line_no: 1,
            line_buf: String::new(),
        })
    }

    /// Column header names parsed from line 1.
    #[must_use]
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Returns the 0-based index of a required column header.
    ///
    /// # Errors
    /// Returns [`BanknetError::ParseError`] if `name` is missing.
    pub fn col_index(&self, name: &str) -> Result<usize> {
        self.headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| BanknetError::ParseError {
                line: 1,
                column: name.to_string(),
                message: format!("required column `{name}` not found in CSV header"),
            })
    }

    /// Reads and parses the next non-empty CSV data row, returning `Ok(None)` at EOF.
    ///
    /// # Errors
    /// Returns [`BanknetError::IoError`] or [`BanknetError::ParseError`] on malformed rows.
    pub fn next_row(&mut self) -> Result<Option<(usize, Vec<String>)>> {
        let expected_cols = self.headers.len();
        loop {
            self.line_buf.clear();
            let n_read = self.reader.read_line(&mut self.line_buf).map_err(|e| {
                BanknetError::io(format!("reading CSV line {}", self.line_no + 1), e)
            })?;
            if n_read == 0 {
                return Ok(None);
            }
            self.line_no += 1;
            let trimmed = self.line_buf.trim_end_matches(&['\r', '\n'][..]);
            if trimmed.trim().is_empty() {
                continue;
            }
            let fields = parse_csv_line(trimmed, self.line_no)?;
            if fields.len() != expected_cols {
                return Err(BanknetError::ParseError {
                    line: self.line_no,
                    column: format!("col_count={}", fields.len()),
                    message: format!("expected {expected_cols} columns, found {}", fields.len()),
                });
            }
            return Ok(Some((self.line_no, fields)));
        }
    }
}

/// Reads a dense numeric [`Matrix`] from a headerless CSV file.
///
/// # Errors
/// Returns [`BanknetError`] on I/O, inconsistent row widths, or invalid numeric entries.
pub fn read_matrix_csv(path: impl AsRef<Path>) -> Result<Matrix> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)
        .map_err(|e| BanknetError::io(format!("opening matrix CSV `{}`", path_ref.display()), e))?;
    let reader = BufReader::new(file);
    let mut rows = 0usize;
    let mut cols: Option<usize> = None;
    let mut data = Vec::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line_res
            .map_err(|e| BanknetError::io(format!("reading matrix CSV line {line_no}"), e))?;
        if line.trim().is_empty() {
            continue;
        }
        let fields = parse_csv_line(&line, line_no)?;
        match cols {
            None => cols = Some(fields.len()),
            Some(c) if fields.len() != c => {
                return Err(BanknetError::DimensionMismatch {
                    expected: format!("{c} columns at line {line_no}"),
                    actual: format!("{} columns", fields.len()),
                });
            }
            Some(_) => {}
        }
        for (c_idx, f) in fields.iter().enumerate() {
            data.push(parse_f64_required(f, line_no, &format!("col_{c_idx}"))?);
        }
        rows += 1;
    }

    let ncols = cols.ok_or(BanknetError::EmptyInput {
        context: "read_matrix_csv",
    })?;
    Matrix::from_vec(rows, ncols, data)
}

/// Single observation row from real BIS Locational Banking Statistics (`bis_lbs_real.csv`).
#[derive(Debug, Clone, PartialEq)]
pub struct BisLbsRecord {
    /// Quarterly period label (e.g., `"2025-Q2"`).
    pub period: String,
    /// Reporting date (`YYYY-MM-DD`).
    pub date: String,
    /// Measure code (`"C"` for cross-border claims, `"L"` for cross-border liabilities).
    pub measure_code: String,
    /// Reporting country ISO-3 code (e.g., `"CHE"`, `"ESP"`, `"SGP"`).
    pub rep_iso3: String,
    /// Counterparty area ISO-3 code (empty for unallocated/aggregate rows).
    pub cp_iso3: String,
    /// Position value in USD millions.
    pub value_usd_millions: f64,
}

/// Single bank-quarter row from real FDIC / FFIEC Wholesale Funding (`bank_wholesale_funding_real.csv`).
#[derive(Debug, Clone, PartialEq)]
pub struct FdicWholesaleRecord {
    /// Federal Reserve institution identifier (`idrssd`).
    pub idrssd: String,
    /// Quarterly report date (`YYYY-MM-DD`).
    pub report_date: String,
    /// Federal funds purchased in USD thousands.
    pub fed_funds_purchased_thousands: f64,
    /// Securities sold under agreements to repurchase (repo borrowings) in USD thousands.
    pub repo_borrowings_thousands: f64,
    /// Federal Home Loan Bank (FHLB) advances in USD thousands.
    pub fhlb_advances_thousands: f64,
}

impl FdicWholesaleRecord {
    /// Total interbank short-term wholesale funding (`fed_funds + repo`) in USD thousands.
    #[must_use]
    pub fn interbank_funding_thousands(&self) -> f64 {
        self.fed_funds_purchased_thousands + self.repo_borrowings_thousands
    }

    /// Total wholesale funding including FHLB advances in USD thousands.
    #[must_use]
    pub fn total_wholesale_thousands(&self) -> f64 {
        self.fed_funds_purchased_thousands
            + self.repo_borrowings_thousands
            + self.fhlb_advances_thousands
    }
}

/// Single bank-quarter row from real FDIC Call Reports (`fdic_call_reports_real.csv`).
#[derive(Debug, Clone, PartialEq)]
pub struct FdicCallReportRecord {
    /// Federal Reserve institution identifier (`idrssd`).
    pub idrssd: String,
    /// Quarterly report date (`YYYY-MM-DD`).
    pub report_date: String,
    /// FDIC certificate number.
    pub fdic_cert: String,
    /// Institution legal name.
    pub bank_name: String,
    /// Two-letter U.S. state abbreviation.
    pub state: String,
    /// Total assets in USD thousands.
    pub total_assets: f64,
    /// Total deposits in USD thousands.
    pub total_deposits: Option<f64>,
    /// Total bank equity capital in USD thousands.
    pub total_equity: f64,
    /// Total loans and leases net of unearned income in USD thousands.
    pub total_loans_net: Option<f64>,
    /// Tier 1 regulatory capital in USD thousands.
    pub tier1_capital: Option<f64>,
    /// Tier 1 leverage ratio in percentage points.
    pub tier1_leverage_ratio_pct: Option<f64>,
}

/// Loads real BIS Locational Banking Statistics rows from CSV.
///
/// # Errors
/// Propagates CSV I/O and numeric parse errors.
pub fn load_bis_lbs_csv(path: impl AsRef<Path>) -> Result<Vec<BisLbsRecord>> {
    let table = CsvTable::from_path(path)?;
    let c_period = table.col_index("period")?;
    let c_date = table.col_index("date")?;
    let c_mcode = table.col_index("measure_code")?;
    let c_rep = table.col_index("rep_iso3")?;
    let c_cp = table.col_index("cp_iso3")?;
    let c_val = table.col_index("value")?;

    let mut out = Vec::with_capacity(table.rows.len());
    for (idx, row) in table.rows.iter().enumerate() {
        let line = idx + 2;
        out.push(BisLbsRecord {
            period: row[c_period].clone(),
            date: row[c_date].clone(),
            measure_code: row[c_mcode].clone(),
            rep_iso3: row[c_rep].clone(),
            cp_iso3: row[c_cp].clone(),
            value_usd_millions: parse_f64_required(&row[c_val], line, "value")?,
        });
    }
    Ok(out)
}

/// Loads real FDIC / FFIEC Wholesale Funding rows from CSV.
///
/// # Errors
/// Propagates CSV I/O and numeric parse errors.
pub fn load_fdic_wholesale_csv(path: impl AsRef<Path>) -> Result<Vec<FdicWholesaleRecord>> {
    let table = CsvTable::from_path(path)?;
    let c_id = table.col_index("idrssd")?;
    let c_date = table.col_index("report_date")?;
    let c_ff = table.col_index("fed_funds_purchased_thousands")?;
    let c_repo = table.col_index("repo_borrowings_thousands")?;
    let c_fhlb = table.col_index("fhlb_advances_thousands")?;

    let mut out = Vec::with_capacity(table.rows.len());
    for (idx, row) in table.rows.iter().enumerate() {
        let line = idx + 2;
        out.push(FdicWholesaleRecord {
            idrssd: row[c_id].clone(),
            report_date: row[c_date].clone(),
            fed_funds_purchased_thousands: parse_f64_optional(
                &row[c_ff],
                line,
                "fed_funds_purchased_thousands",
            )?
            .unwrap_or(0.0),
            repo_borrowings_thousands: parse_f64_optional(
                &row[c_repo],
                line,
                "repo_borrowings_thousands",
            )?
            .unwrap_or(0.0),
            fhlb_advances_thousands: parse_f64_optional(
                &row[c_fhlb],
                line,
                "fhlb_advances_thousands",
            )?
            .unwrap_or(0.0),
        });
    }
    Ok(out)
}

/// Loads real FDIC Call Report rows from CSV.
///
/// # Errors
/// Propagates CSV I/O and numeric parse errors.
pub fn load_fdic_call_reports_csv(path: impl AsRef<Path>) -> Result<Vec<FdicCallReportRecord>> {
    let table = CsvTable::from_path(path)?;
    let c_id = table.col_index("idrssd")?;
    let c_date = table.col_index("report_date")?;
    let c_cert = table.col_index("fdic_cert")?;
    let c_name = table.col_index("bank_name")?;
    let c_state = table.col_index("state")?;
    let c_assets = table.col_index("total_assets")?;
    let c_dep = table.col_index("total_deposits")?;
    let c_eq = table.col_index("total_equity")?;
    let c_loans = table.col_index("total_loans_net")?;
    let c_t1 = table.col_index("tier1_capital")?;
    let c_t1lev = table.col_index("tier1_leverage_ratio_pct")?;

    let mut out = Vec::with_capacity(table.rows.len());
    for (idx, row) in table.rows.iter().enumerate() {
        let line = idx + 2;
        out.push(FdicCallReportRecord {
            idrssd: row[c_id].clone(),
            report_date: row[c_date].clone(),
            fdic_cert: row[c_cert].clone(),
            bank_name: row[c_name].clone(),
            state: row[c_state].clone(),
            total_assets: parse_f64_required(&row[c_assets], line, "total_assets")?,
            total_deposits: parse_f64_optional(&row[c_dep], line, "total_deposits")?,
            total_equity: parse_f64_required(&row[c_eq], line, "total_equity")?,
            total_loans_net: parse_f64_optional(&row[c_loans], line, "total_loans_net")?,
            tier1_capital: parse_f64_optional(&row[c_t1], line, "tier1_capital")?,
            tier1_leverage_ratio_pct: parse_f64_optional(
                &row[c_t1lev],
                line,
                "tier1_leverage_ratio_pct",
            )?,
        });
    }
    Ok(out)
}

/// Writes a dense [`Matrix`] to a headerless CSV file with full IEEE-754 precision.
///
/// # Errors
/// Returns [`BanknetError::IoError`] on write failure.
pub fn write_matrix_csv(path: impl AsRef<Path>, matrix: &Matrix) -> Result<()> {
    let path_ref = path.as_ref();
    let file = File::create(path_ref).map_err(|e| {
        BanknetError::io(format!("creating matrix CSV `{}`", path_ref.display()), e)
    })?;
    let mut w = BufWriter::new(file);
    for r in 0..matrix.nrows() {
        let row = matrix.row_slice(r)?;
        for (c, &val) in row.iter().enumerate() {
            if c > 0 {
                w.write_all(b",")
                    .map_err(|e| BanknetError::io("writing matrix delimiter", e))?;
            }
            write!(w, "{val:.17e}").map_err(|e| BanknetError::io("writing matrix cell", e))?;
        }
        w.write_all(b"\n")
            .map_err(|e| BanknetError::io("writing matrix newline", e))?;
    }
    w.flush()
        .map_err(|e| BanknetError::io("flushing matrix CSV", e))
}

/// Escapes a string for valid RFC-8259 JSON output without external crates.
#[must_use]
pub fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Formats an `f64` as valid JSON (`null` if non-finite, otherwise full 17-significant-digit IEEE-754 round-trip literal).
#[must_use]
pub fn json_f64(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.16e}")
    } else {
        "null".to_string()
    }
}

/// Formats a slice of `f64` as a JSON array.
#[must_use]
pub fn json_f64_array(values: &[f64]) -> String {
    let mut out = String::from("[");
    for (i, &v) in values.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&json_f64(v));
    }
    out.push(']');
    out
}

/// Formats an `Option<f64>` as valid JSON (`null` if `None` or non-finite).
#[must_use]
pub fn json_opt_f64(value: Option<f64>) -> String {
    match value {
        Some(v) => json_f64(v),
        None => "null".to_string(),
    }
}

/// Formats a slice of `usize` as a JSON array.
#[must_use]
pub fn json_usize_array(values: &[usize]) -> String {
    let mut out = String::from("[");
    for (i, &v) in values.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&v.to_string());
    }
    out.push(']');
    out
}

/// Formats a slice of `bool` as a JSON array.
#[must_use]
pub fn json_bool_array(values: &[bool]) -> String {
    let mut out = String::from("[");
    for (i, &v) in values.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(if v { "true" } else { "false" });
    }
    out.push(']');
    out
}

/// Formats a slice of strings as a JSON array.
#[must_use]
pub fn json_string_array(values: &[String]) -> String {
    let mut out = String::from("[");
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&json_escape(v));
    }
    out.push(']');
    out
}

/// Serializes a [`RasResult`] summary to clean RFC-8259 JSON without external crates.
#[must_use]
pub fn ras_result_to_json(res: &RasResult) -> String {
    let n = res.matrix.nrows();
    let max_edges = n.saturating_mul(n.saturating_sub(1));
    let density = if max_edges > 0 {
        (res.active_edges as f64) / (max_edges as f64)
    } else {
        0.0
    };
    format!(
        "{{\n  \"method\": \"max_entropy_ras\",\n  \"num_banks\": {n},\n  \"iterations\": {},\n  \"max_row_residual\": {},\n  \"max_col_residual\": {},\n  \"kl_divergence\": {},\n  \"active_edges\": {},\n  \"density\": {}\n}}",
        res.iterations,
        json_f64(res.max_row_residual),
        json_f64(res.max_col_residual),
        json_f64(res.kl_divergence),
        res.active_edges,
        json_f64(density),
    )
}

/// Serializes a [`MinDensResult`] summary to RFC-8259 JSON.
#[must_use]
pub fn mindens_result_to_json(res: &MinDensResult) -> String {
    format!(
        "{{\n  \"method\": \"minimum_density\",\n  \"num_banks\": {},\n  \"active_edges\": {},\n  \"density\": {},\n  \"objective_value\": {},\n  \"max_row_residual\": {},\n  \"max_col_residual\": {},\n  \"rewirings_applied\": {},\n  \"refinement_swaps_accepted\": {}\n}}",
        res.matrix.nrows(),
        res.active_edges,
        json_f64(res.density),
        json_f64(res.objective_value),
        json_f64(res.max_row_residual),
        json_f64(res.max_col_residual),
        res.rewirings_applied,
        res.refinement_swaps_accepted,
    )
}

/// Serializes a [`MinDensEnsembleResult`] summary to RFC-8259 JSON.
#[must_use]
pub fn mindens_ensemble_to_json(res: &MinDensEnsembleResult) -> String {
    format!(
        "{{\n  \"method\": \"minimum_density_ensemble\",\n  \"num_draws\": {},\n  \"mean_active_edges\": {},\n  \"std_active_edges\": {},\n  \"best_draw\": {}\n}}",
        res.num_draws,
        json_f64(res.mean_active_edges),
        json_opt_f64(res.std_active_edges),
        mindens_result_to_json(&res.best_draw),
    )
}

/// Serializes a [`DebtRankResult`] to RFC-8259 JSON.
#[must_use]
pub fn debtrank_result_to_json(res: &DebtRankResult) -> String {
    format!(
        "{{\n  \"num_banks\": {},\n  \"debtrank\": {},\n  \"total_distress\": {},\n  \"total_equity_loss\": {},\n  \"num_defaults\": {},\n  \"num_contagious_defaults\": {},\n  \"iterations\": {},\n  \"residual\": {},\n  \"spectral_radius\": {},\n  \"final_distress\": {}\n}}",
        res.final_distress.len(),
        json_f64(res.debtrank),
        json_f64(res.total_distress),
        json_f64(res.total_equity_loss),
        res.num_defaults,
        res.num_contagious_defaults,
        res.iterations,
        json_f64(res.residual),
        json_opt_f64(res.spectral_radius),
        json_f64_array(&res.final_distress),
    )
}

/// Serializes a [`DebtRankProfileResult`] to RFC-8259 JSON.
#[must_use]
pub fn debtrank_profile_to_json(res: &DebtRankProfileResult) -> String {
    format!(
        "{{\n  \"num_banks\": {},\n  \"shock_magnitude\": {},\n  \"spectral_radius\": {},\n  \"bank_debtrank\": {},\n  \"bank_total_distress\": {},\n  \"bank_defaults_triggered\": {}\n}}",
        res.bank_debtrank.len(),
        json_f64(res.shock_magnitude),
        json_opt_f64(res.spectral_radius),
        json_f64_array(&res.bank_debtrank),
        json_f64_array(&res.bank_total_distress),
        json_usize_array(&res.bank_defaults_triggered),
    )
}

/// Serializes a [`ClearingResult`] to RFC-8259 JSON.
#[must_use]
pub fn clearing_result_to_json(res: &ClearingResult) -> String {
    let eq_label = match res.equilibrium {
        ClearingEquilibrium::Greatest => "greatest",
        ClearingEquilibrium::Least => "least",
    };
    format!(
        "{{\n  \"equilibrium\": {},\n  \"num_banks\": {},\n  \"num_fundamental_defaults\": {},\n  \"num_contagious_defaults\": {},\n  \"num_total_defaults\": {},\n  \"waves\": {},\n  \"total_shortfall\": {},\n  \"external_default_cost\": {},\n  \"interbank_default_cost\": {},\n  \"fixed_point_residual\": {},\n  \"payments\": {},\n  \"defaulted\": {}\n}}",
        json_escape(eq_label),
        res.payments.len(),
        res.num_fundamental_defaults,
        res.num_contagious_defaults,
        res.num_total_defaults,
        res.waves,
        json_f64(res.total_shortfall),
        json_f64(res.external_default_cost),
        json_f64(res.interbank_default_cost),
        json_f64(res.fixed_point_residual),
        json_f64_array(&res.payments),
        json_bool_array(&res.defaulted),
    )
}

/// Serializes a [`ClearingBoundsResult`] to RFC-8259 JSON.
#[must_use]
pub fn clearing_bounds_to_json(res: &ClearingBoundsResult) -> String {
    format!(
        "{{\n  \"multiplicity_gap_l1\": {},\n  \"multiplicity_gap_linf\": {},\n  \"excess_defaults\": {},\n  \"greatest\": {},\n  \"least\": {}\n}}",
        json_f64(res.multiplicity_gap_l1),
        json_f64(res.multiplicity_gap_linf),
        res.excess_defaults,
        clearing_result_to_json(&res.greatest),
        clearing_result_to_json(&res.least),
    )
}

/// Serializes a [`RescueEvaluation`] to RFC-8259 JSON.
#[must_use]
pub fn rescue_evaluation_to_json(res: &RescueEvaluation) -> String {
    format!(
        "{{\n  \"consortium_indices\": {},\n  \"required_injection\": {},\n  \"consortium_gross_benefit\": {},\n  \"net_surplus\": {},\n  \"is_incentive_compatible\": {}\n}}",
        json_usize_array(&res.consortium_indices),
        json_f64(res.required_injection),
        json_f64(res.consortium_gross_benefit),
        json_f64(res.net_surplus),
        res.is_incentive_compatible,
    )
}

/// Serializes a [`GltAnalyticalResult`] to RFC-8259 JSON.
#[must_use]
pub fn glt_result_to_json(res: &GltAnalyticalResult) -> String {
    format!(
        "{{\n  \"num_banks\": {},\n  \"num_assets\": {},\n  \"aggregate_vulnerability\": {},\n  \"amplification_spectral_radius\": {},\n  \"fire_sale_returns\": {},\n  \"av_gradient\": {},\n  \"bank_systemicness\": {},\n  \"indirect_vulnerability\": {}\n}}",
        res.bank_systemicness.len(),
        res.shock.len(),
        json_f64(res.aggregate_vulnerability),
        json_f64(res.amplification_spectral_radius),
        json_f64_array(&res.fire_sale_returns),
        json_f64_array(&res.av_gradient),
        json_f64_array(&res.bank_systemicness),
        json_f64_array(&res.indirect_vulnerability),
    )
}

/// Serializes a [`FireSaleSingleResult`] to RFC-8259 JSON.
#[must_use]
pub fn firesale_single_to_json(res: &FireSaleSingleResult) -> String {
    format!(
        "{{\n  \"num_banks\": {},\n  \"rounds_executed\": {},\n  \"direct_equity_loss\": {},\n  \"spillover_equity_loss\": {},\n  \"total_equity_loss\": {},\n  \"aggregate_vulnerability\": {},\n  \"total_equity_loss_fraction\": {},\n  \"amplification_ratio\": {},\n  \"total_asset_sales\": {},\n  \"num_defaults\": {}\n}}",
        res.final_equity.len(),
        res.rounds_executed,
        json_f64(res.direct_equity_loss),
        json_f64(res.spillover_equity_loss),
        json_f64(res.total_equity_loss),
        json_f64(res.aggregate_vulnerability),
        json_f64(res.total_equity_loss_fraction),
        json_f64(res.amplification_ratio),
        json_f64(res.total_asset_sales),
        res.num_defaults,
    )
}

fn bootstrap_interval_to_json(bi: &Option<BootstrapInterval>) -> String {
    match bi {
        None => "null".to_string(),
        Some(b) => format!(
            "{{\"estimate\": {}, \"std_error\": {}, \"ci95_lower\": {}, \"ci95_upper\": {}}}",
            json_f64(b.estimate),
            json_f64(b.std_error),
            json_f64(b.ci95_lower),
            json_f64(b.ci95_upper),
        ),
    }
}

fn scenario_metric_stats_to_json(s: &ScenarioMetricStats) -> String {
    format!(
        "{{\n    \"count\": {},\n    \"mean\": {},\n    \"sample_std\": {},\n    \"skewness\": {},\n    \"excess_kurtosis\": {},\n    \"min\": {},\n    \"median\": {},\n    \"var_90\": {},\n    \"var_95\": {},\n    \"var_99\": {},\n    \"es_95\": {},\n    \"es_99\": {},\n    \"max\": {},\n    \"bootstrap_mean\": {},\n    \"bootstrap_var_95\": {},\n    \"bootstrap_es_95\": {}\n  }}",
        s.count,
        json_f64(s.mean),
        json_opt_f64(s.sample_std),
        json_opt_f64(s.skewness),
        json_opt_f64(s.excess_kurtosis),
        json_f64(s.min),
        json_f64(s.median),
        json_f64(s.var_90),
        json_f64(s.var_95),
        json_f64(s.var_99),
        json_f64(s.es_95),
        json_f64(s.es_99),
        json_f64(s.max),
        bootstrap_interval_to_json(&s.bootstrap_mean),
        bootstrap_interval_to_json(&s.bootstrap_var_95),
        bootstrap_interval_to_json(&s.bootstrap_es_95),
    )
}

/// Serializes a [`FireSaleBatchResult`] to RFC-8259 JSON.
#[must_use]
pub fn firesale_batch_to_json(res: &FireSaleBatchResult) -> String {
    format!(
        "{{\n  \"num_scenarios\": {},\n  \"threads_used\": {},\n  \"num_banks\": {},\n  \"aggregate_vulnerability\": {},\n  \"total_equity_loss_fraction\": {},\n  \"default_counts\": {},\n  \"amplification_ratio\": {}\n}}",
        res.num_scenarios,
        res.threads_used,
        res.bank_mean_loss_fraction.len(),
        scenario_metric_stats_to_json(&res.aggregate_vulnerability),
        scenario_metric_stats_to_json(&res.total_equity_loss_fraction),
        scenario_metric_stats_to_json(&res.default_counts),
        scenario_metric_stats_to_json(&res.amplification_ratio),
    )
}

/// Builds balanced zero-diagonal feasible [`NetworkMarginals`] for the top `max_banks` banks
/// by wholesale funding from real FDIC / FFIEC wholesale funding rows on a given `report_date`.
///
/// Interbank liability marginals are set to positive wholesale funding (`fed_funds + repo`,
/// falling back to `total_wholesale` if `include_fhlb` is `true`). Because domestic Call Report
/// schedules report funding liabilities without bilateral counterparty splits, domestic lending
/// marginals are balanced proportionally (with strict zero-diagonal feasibility clamping if any
/// single bank exceeds 49% of total volume).
///
/// # Errors
/// Returns [`BanknetError`] if fewer than 2 qualifying banks exist for `report_date`.
pub fn build_fdic_wholesale_marginals(
    records: &[FdicWholesaleRecord],
    report_date: &str,
    max_banks: usize,
    include_fhlb: bool,
) -> Result<NetworkMarginals> {
    let mut filtered: Vec<(&str, f64, f64)> = records
        .iter()
        .filter(|r| r.report_date == report_date)
        .filter_map(|r| {
            let liab = if include_fhlb {
                r.total_wholesale_thousands()
            } else {
                r.interbank_funding_thousands()
            };
            if liab > 0.0 {
                // Use FHLB + repo mix as a real cross-sectional lending proxy weight,
                // then scale to exact balance Z = sum(l_i).
                let asset_proxy = (0.65 * liab + 0.35 * r.fhlb_advances_thousands).max(1.0);
                Some((r.idrssd.as_str(), asset_proxy, liab))
            } else {
                None
            }
        })
        .collect();

    filtered.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(b.0))
    });
    if filtered.len() > max_banks {
        filtered.truncate(max_banks);
    }
    if filtered.len() < 2 {
        return Err(BanknetError::InvalidNetwork {
            reason: format!(
                "fewer than 2 positive wholesale-funding banks found for report_date `{report_date}`"
            ),
        });
    }

    let ids: Vec<String> = filtered.iter().map(|r| r.0.to_string()).collect();
    let mut liabilities: Vec<f64> = filtered.iter().map(|r| r.2).collect();
    let mut assets: Vec<f64> = filtered.iter().map(|r| r.1).collect();

    // Scale asset proxies so sum(assets) == sum(liabilities) == Z exactly.
    let z = neumaier_sum(&liabilities);
    let sum_a_raw = neumaier_sum(&assets);
    let scale = z / sum_a_raw;
    for a in &mut assets {
        *a *= scale;
    }

    // Ensure strict zero-diagonal feasibility a_i + l_i <= 0.98 * Z (Theorem 2.1)
    let cap = 0.49 * z;
    let cap_tol = 1e-12 * z;
    for vec in [&mut assets, &mut liabilities] {
        for _ in 0..vec.len() {
            let mut excess = 0.0_f64;
            let mut rem_sum = 0.0_f64;
            for v in vec.iter_mut() {
                if *v > cap + cap_tol {
                    excess += *v - cap;
                    *v = cap;
                } else if *v < cap {
                    rem_sum += *v;
                }
            }
            if excess <= 0.0 || rem_sum <= 0.0 {
                break;
            }
            for v in vec.iter_mut() {
                if *v < cap {
                    *v += excess * (*v / rem_sum);
                }
            }
        }
    }
    // Final exact balance adjustment
    let final_sum_a = neumaier_sum(&assets);
    let final_sum_l = neumaier_sum(&liabilities);
    if final_sum_a > 0.0 && (final_sum_a - final_sum_l).abs() > 0.0 {
        let ratio = final_sum_l / final_sum_a;
        for a in &mut assets {
            *a *= ratio;
        }
    }

    NetworkMarginals::new(assets, liabilities, Some(ids), 1e-10)
}

/// Joins real FDIC Call Reports and FDIC Wholesale Funding records on `(idrssd, report_date)`
/// to build a 3-asset-class empirical [`BankPortfolio`] (Net Loans, Securities/Other Illiquid Assets,
/// and Wholesale/Interbank Claims) with calibrated price-impact slopes for Greenwood–Landier–Thesmar
/// fire-sale stress testing.
///
/// # Errors
/// Returns [`BanknetError`] if no valid positive-equity banks match the requested date.
pub fn build_fdic_firesale_portfolio(
    call_reports: &[FdicCallReportRecord],
    wholesale: &[FdicWholesaleRecord],
    report_date: &str,
    max_banks: usize,
    price_impact: [f64; 3],
) -> Result<BankPortfolio> {
    let mut ws_map: HashMap<&str, &FdicWholesaleRecord> = HashMap::new();
    for w in wholesale {
        if w.report_date == report_date {
            ws_map.insert(w.idrssd.as_str(), w);
        }
    }

    let mut matched: Vec<(&FdicCallReportRecord, f64)> = call_reports
        .iter()
        .filter(|c| c.report_date == report_date && c.total_assets > 0.0)
        .filter_map(|c| {
            let eq = c.tier1_capital.unwrap_or(c.total_equity);
            if eq > 0.0 && eq < c.total_assets {
                let ws_val = ws_map
                    .get(c.idrssd.as_str())
                    .map(|w| w.total_wholesale_thousands())
                    .unwrap_or(0.0);
                Some((c, ws_val))
            } else {
                None
            }
        })
        .collect();

    matched.sort_by(|a, b| {
        b.0.total_assets
            .partial_cmp(&a.0.total_assets)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.idrssd.cmp(&b.0.idrssd))
    });
    if matched.len() > max_banks {
        matched.truncate(max_banks);
    }
    if matched.is_empty() {
        return Err(BanknetError::EmptyInput {
            context: "build_fdic_firesale_portfolio (no matching banks)",
        });
    }

    let n = matched.len();
    let mut bank_ids = Vec::with_capacity(n);
    let mut total_assets = Vec::with_capacity(n);
    let mut equity = Vec::with_capacity(n);
    let mut weights_data = Vec::with_capacity(n * 3);

    for (rec, ws_val) in matched {
        let a = rec.total_assets;
        let eq = rec.tier1_capital.unwrap_or(rec.total_equity);
        let loans = rec.total_loans_net.unwrap_or(0.65 * a).clamp(0.0, 0.95 * a);
        let w_loans = loans / a;
        // Reserve 5% risk-free cash; split remaining illiquid share between securities and wholesale claims.
        let rem_illiquid = (0.95 - w_loans).max(0.0);
        let w_wholesale = (ws_val / a).min(rem_illiquid * 0.5);
        let w_securities = (rem_illiquid - w_wholesale).max(0.0);

        bank_ids.push(rec.idrssd.clone());
        total_assets.push(a);
        equity.push(eq);
        weights_data.push(w_loans);
        weights_data.push(w_securities);
        weights_data.push(w_wholesale);
    }

    let m = Matrix::from_vec(n, 3, weights_data)?;
    let asset_names = vec![
        "net_loans".to_string(),
        "securities_other".to_string(),
        "wholesale_claims".to_string(),
    ];
    BankPortfolio::new(
        total_assets,
        equity,
        m,
        price_impact.to_vec(),
        Some(bank_ids),
        Some(asset_names),
    )
}

/// Builds a complete [`InterbankNetwork`] by pairing a reconstructed claims matrix `claims`
/// with real FDIC Call Report equity and total assets (with deterministic fallback scaling
/// if call-report records are missing for an ID).
///
/// # Errors
/// Returns [`BanknetError`] on invalid network dimensions or negative balances.
pub fn attach_fdic_balance_sheets(
    marginals: &NetworkMarginals,
    claims: Matrix,
    call_reports: &[FdicCallReportRecord],
    report_date: &str,
) -> Result<InterbankNetwork> {
    let mut cr_map: HashMap<&str, &FdicCallReportRecord> = HashMap::new();
    for c in call_reports {
        if c.report_date == report_date {
            cr_map.insert(c.idrssd.as_str(), c);
        }
    }
    let n = marginals.len();
    let ib_a = claims.row_sums();
    let ib_l = claims.col_sums();
    let mut equity = Vec::with_capacity(n);
    let mut ext_assets = Vec::with_capacity(n);
    let mut tot_assets = Vec::with_capacity(n);

    for i in 0..n {
        if let Some(cr) = cr_map.get(marginals.bank_ids[i].as_str()) {
            let eq = cr.tier1_capital.unwrap_or(cr.total_equity).max(1.0);
            let ta = cr.total_assets.max(ib_a[i] + eq);
            let ea = (ta - ib_a[i]).max(0.0);
            equity.push(eq);
            ext_assets.push(ea);
            tot_assets.push(ta);
        } else {
            // Calibrated FDIC median capitalization (~10% Tier 1 / Total Assets, interbank ~15% of assets)
            let scale = ib_a[i].max(ib_l[i]).max(1.0);
            let ta = (scale / 0.15).max(ib_a[i] + 0.10 * scale);
            let eq = 0.10 * ta;
            let ea = (ta - ib_a[i]).max(0.0);
            equity.push(eq);
            ext_assets.push(ea);
            tot_assets.push(ta);
        }
    }

    InterbankNetwork::new(
        claims,
        equity,
        ext_assets,
        Some(tot_assets),
        Some(marginals.bank_ids.clone()),
    )
}
