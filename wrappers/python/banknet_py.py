"""Zero-dependency Python wrapper for the pure-Rust ``banknet`` CLI engine.

Wraps the compiled ``banknet`` binary (from the ``banknet-cli`` crate) with
automatic CSV/JSON marshaling and native NumPy ``ndarray`` return types.
Requires only the Python standard library and NumPy (optional duck-typed
support for ``pandas.DataFrame`` inputs without importing pandas).

Binary Discovery
----------------
The ``banknet`` executable is resolved in order:
1. Explicit ``binary=...`` argument.
2. ``BANKNET_BIN`` environment variable.
3. ``$CARGO_TARGET_DIR/{release,debug}/banknet`` (or ``banknet-cli``).
4. Repository-local ``target/{release,debug}/banknet``.
5. Current working directory ``target/{release,debug}/banknet``.
6. System ``PATH`` lookup via ``shutil.which``.

Runnable Doctests
-----------------
>>> import numpy as np
>>> import banknet_py as bn
>>> a = np.array([40.0, 25.0, 15.0, 20.0])
>>> l = np.array([35.0, 30.0, 20.0, 15.0])
>>> ras = bn.reconstruct(a, l, method="ras")
>>> isinstance(ras["matrix"], np.ndarray) and ras["matrix"].shape == (4, 4)
True
>>> bool(np.allclose(ras["matrix"].sum(axis=1), a, atol=1e-10))
True
>>> bool(np.allclose(ras["matrix"].sum(axis=0), l, atol=1e-10))
True
>>> bool(np.allclose(np.diag(ras["matrix"]), 0.0))
True
>>> md = bn.reconstruct(a, l, method="mindens", seed=42)
>>> md["active_edges"] <= 2 * len(a) - 1
True
>>> dr = bn.debtrank(ras["matrix"], variant="linear", shock_bank=0, shock_size=0.5)
>>> isinstance(dr["final_distress"], np.ndarray) and dr["final_distress"].shape == (4,)
True
>>> 0.0 <= dr["debtrank"] <= 1.0
True
>>> clr = bn.clearing(ras["matrix"], alpha=0.85, beta=0.85, bounds=True)
>>> isinstance(clr["greatest"]["payments"], np.ndarray)
True
>>> clr["greatest"]["defaulted"].dtype == np.bool_
True
>>> clr["multiplicity_gap_l1"] >= 0.0
True
>>> est = bn.estimate(
...     {
...         "bank_id": ["B0", "B1", "B2", "B3"],
...         "interbank_assets": a,
...         "interbank_liabilities": l,
...         "equity": [12.0, 8.0, 5.0, 7.0],
...         "external_assets": [30.0, 20.0, 15.0, 18.0],
...         "total_assets": [70.0, 45.0, 30.0, 38.0],
...     },
...     scenarios=60,
...     bootstrap=20,
...     seed=42,
... )
>>> est["num_banks"] == 4 and est["ras"]["max_row_residual"] < 1e-10
True
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "BanknetClient",
    "BanknetError",
    "bench",
    "clearing",
    "debtrank",
    "estimate",
    "find_banknet_binary",
    "firesale",
    "parity",
    "reconstruct",
    "version",
]

_FLOAT_ARRAY_KEYS = frozenset(
    {
        "av_gradient",
        "bank_systemicness",
        "battiston_2012_final_distress",
        "col_sums",
        "dynamic_proportional_final_equity",
        "eisenberg_noe_payments",
        "exponential_alpha1_final_distress",
        "final_distress",
        "fire_sale_returns",
        "glt_av_gradient",
        "glt_bank_systemicness",
        "glt_fire_sale_returns",
        "glt_indirect_vulnerability",
        "indirect_vulnerability",
        "linear_final_distress",
        "matrix_flat",
        "payments",
        "row_sums",
        "rv_greatest_payments",
        "rv_least_payments",
        "warm_runs_ms",
    }
)

_BOOL_ARRAY_KEYS = frozenset(
    {
        "defaulted",
        "rv_greatest_defaulted",
        "rv_least_defaulted",
    }
)


class BanknetError(RuntimeError):
    """Raised when the underlying ``banknet`` Rust binary returns an error."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        cmd: Sequence[str] | None = None,
        stderr: str = "",
        stdout: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.cmd = list(cmd) if cmd is not None else []
        self.stderr = stderr
        self.stdout = stdout


def _candidate_names() -> tuple[str, ...]:
    if os.name == "nt":
        return ("banknet.exe", "banknet-cli.exe", "banknet", "banknet-cli")
    return ("banknet", "banknet-cli")


def find_banknet_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``banknet`` executable without external dependencies.

    Parameters
    ----------
    binary:
        Optional explicit path or command name. When omitted, searches
        ``BANKNET_BIN``, ``CARGO_TARGET_DIR``, repository/cwd ``target/``,
        and ``PATH``.

    Returns
    -------
    pathlib.Path
        Absolute path to an executable ``banknet`` binary.
    """
    if binary is not None:
        explicit = Path(binary).expanduser()
        if explicit.is_file():
            return explicit.resolve()
        found = shutil.which(str(binary))
        if found:
            return Path(found).resolve()
        raise FileNotFoundError(
            f"Specified banknet binary not found: {binary!r}. "
            "Build it with `cargo build --release`."
        )

    names = _candidate_names()
    search_paths: list[Path] = []

    env_bin = os.environ.get("BANKNET_BIN")
    if env_bin:
        search_paths.append(Path(env_bin).expanduser())

    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        target_root = Path(cargo_target).expanduser()
        for profile in ("release", "debug"):
            for name in names:
                search_paths.append(target_root / profile / name)

    here = Path(__file__).resolve()
    repo_root = here.parents[2] if len(here.parents) >= 3 else here.parent
    for base in (repo_root, Path.cwd()):
        for profile in ("release", "debug"):
            for name in names:
                search_paths.append(base / "target" / profile / name)

    for candidate in search_paths:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()

    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "Could not locate the compiled `banknet` binary (`banknet-cli` crate). "
        "Run `cargo build --release` in the banknet-rs repository or set BANKNET_BIN."
    )


def _run_cli(
    args: Sequence[str],
    *,
    binary: str | os.PathLike[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    exe = find_banknet_binary(binary)
    cmd = [str(exe), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or "unknown CLI error"
        raise BanknetError(
            f"banknet exited with code {proc.returncode}: {err}",
            returncode=proc.returncode,
            cmd=cmd,
            stderr=proc.stderr,
            stdout=proc.stdout,
        )
    return proc


def _format_csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if bool(value) else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval):
            return ""
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite numeric value in input data: {fval!r}")
        return f"{fval:.17g}"
    return str(value)


def _write_matrix_csv(path: Path, matrix: Any) -> int:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
        raise ValueError(
            f"Claims matrix must be a square 2D array with N >= 2, got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Claims matrix contains non-finite values")
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        for row in arr:
            writer.writerow([f"{float(v):.17e}" for v in row])
    return int(arr.shape[0])


def _marshal_tabular_or_matrix(data: Any, tmpdir: Path) -> tuple[Path, int | None]:
    """Convert CSV path, DataFrame, column mapping, or 2D array to a CSV path."""
    if isinstance(data, (str, os.PathLike)):
        p = Path(data)
        if not p.is_file():
            raise FileNotFoundError(f"Input CSV file not found: {p}")
        return p, None

    # Optional duck-typed pandas.DataFrame support (no hard pandas dependency)
    if hasattr(data, "to_csv") and hasattr(data, "columns"):
        csv_path = tmpdir / "input.csv"
        data.to_csv(csv_path, index=False)
        return csv_path, len(data)

    if isinstance(data, Mapping):
        if not data:
            raise ValueError("Input column mapping must not be empty")
        headers = [str(k) for k in data]
        cols = [list(v) for v in data.values()]
        nrows = len(cols[0])
        if nrows < 2:
            raise ValueError(f"Input table requires at least 2 banks, got {nrows}")
        for name, col in zip(headers, cols):
            if len(col) != nrows:
                raise ValueError(
                    f"Column {name!r} has length {len(col)}, expected {nrows}"
                )
        csv_path = tmpdir / "input.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for i in range(nrows):
                writer.writerow([_format_csv_cell(col[i]) for col in cols])
        return csv_path, nrows

    csv_path = tmpdir / "claims.csv"
    nrows = _write_matrix_csv(csv_path, data)
    return csv_path, nrows


def _convert_arrays(obj: Any, *, num_banks: int | None = None) -> Any:
    """Recursively convert JSON vector/matrix fields to typed NumPy arrays."""
    if isinstance(obj, dict):
        n_here = obj.get("num_banks", num_banks)
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _BOOL_ARRAY_KEYS and isinstance(v, list):
                out[k] = np.asarray(v, dtype=np.bool_)
            elif k in _FLOAT_ARRAY_KEYS and isinstance(v, list):
                arr = np.asarray(v, dtype=np.float64)
                out[k] = arr
                if (
                    k == "matrix_flat"
                    and isinstance(n_here, int)
                    and arr.size == n_here * n_here
                ):
                    out["matrix"] = arr.reshape((n_here, n_here))
            elif isinstance(v, dict):
                out[k] = _convert_arrays(v, num_banks=n_here)
            else:
                out[k] = v
        return out
    return obj


def _load_json_output(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise BanknetError(f"Expected JSON object from banknet, got {type(raw).__name__}")
    return _convert_arrays(raw)


def version(*, binary: str | os.PathLike[str] | None = None) -> str:
    """Return the version string reported by the ``banknet`` CLI binary."""
    proc = _run_cli(["--version"], binary=binary)
    return proc.stdout.strip()


def reconstruct(
    assets: Sequence[float] | np.ndarray,
    liabilities: Sequence[float] | np.ndarray,
    *,
    bank_ids: Sequence[str] | None = None,
    method: str = "ras",
    seed: int = 42,
    refinement_steps: int = 0,
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Reconstruct a zero-diagonal bilateral claims matrix from marginals.

    Wraps ``banknet reconstruct`` (Max-Entropy RAS / Sinkhorn-Knopp or
    Anand-Craig-von Peter Minimum-Density) and returns the reconstructed
    ``(N, N)`` matrix as ``result["matrix"]`` (``np.ndarray``, ``float64``).
    """
    if method not in ("ras", "mindens"):
        raise ValueError(f"method must be 'ras' or 'mindens', got {method!r}")

    a = np.asarray(assets, dtype=np.float64)
    l_vec = np.asarray(liabilities, dtype=np.float64)
    if a.ndim != 1 or l_vec.ndim != 1 or a.shape != l_vec.shape:
        raise ValueError(
            f"assets and liabilities must be 1D arrays of equal length, "
            f"got {a.shape} and {l_vec.shape}"
        )
    n = int(a.shape[0])
    if n < 2:
        raise ValueError(f"Need at least 2 banks, got {n}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(l_vec))):
        raise ValueError("assets and liabilities must contain finite values")

    ids = (
        [str(x) for x in bank_ids]
        if bank_ids is not None
        else [f"BANK_{i:04d}" for i in range(n)]
    )
    if len(ids) != n:
        raise ValueError(f"bank_ids has length {len(ids)}, expected {n}")

    with tempfile.TemporaryDirectory(prefix="banknet_py_") as tmp:
        tmpdir = Path(tmp)
        marg_csv = tmpdir / "marginals.csv"
        out_mat = tmpdir / "reconstructed.csv"
        out_json = tmpdir / "reconstruct.json"

        with marg_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["bank_id", "assets", "liabilities"])
            for bid, ai, li in zip(ids, a, l_vec):
                writer.writerow([bid, f"{float(ai):.17g}", f"{float(li):.17g}"])

        args = [
            "reconstruct",
            "--marginals",
            str(marg_csv),
            "--method",
            method,
            "--seed",
            str(int(seed)),
            "--out-matrix",
            str(out_mat),
            "--output",
            str(out_json),
        ]
        if method == "mindens" and refinement_steps > 0:
            args.extend(["--refinement-steps", str(int(refinement_steps))])
        if threads is not None:
            args.extend(["--threads", str(int(threads))])

        _run_cli(args, binary=binary)
        res = _load_json_output(out_json)
        res["matrix"] = np.loadtxt(out_mat, delimiter=",", dtype=np.float64, ndmin=2)
        return res


def debtrank(
    claims: str | os.PathLike[str] | np.ndarray | Sequence[Sequence[float]],
    *,
    variant: str = "linear",
    alpha: float = 1.0,
    shock_bank: int = 0,
    shock_size: float = 0.5,
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Compute Battiston (2012) or Bardoscia (2015/2016) DebtRank on a claims matrix.

    Parameters
    ----------
    claims:
        Path to a headerless square matrix CSV or a 2D ``(N, N)`` array-like.
    variant:
        One of ``"linear"``, ``"battiston"``, ``"exp"``, ``"power"``, ``"threshold"``.
    alpha:
        Nonlinearity parameter for ``exp``, ``power`` (gamma), or ``threshold`` (tau).
    shock_bank:
        0-based index of the initially shocked bank.
    shock_size:
        Initial equity distress shock in ``[0, 1]``.

    Returns
    -------
    dict
        Metrics dictionary with ``final_distress`` as a 1D ``np.float64`` array.
    """
    valid_variants = ("linear", "battiston", "exp", "power", "threshold")
    if variant not in valid_variants:
        raise ValueError(f"variant must be one of {valid_variants}, got {variant!r}")

    with tempfile.TemporaryDirectory(prefix="banknet_py_") as tmp:
        tmpdir = Path(tmp)
        if isinstance(claims, (str, os.PathLike)):
            claims_path = Path(claims)
            if not claims_path.is_file():
                raise FileNotFoundError(f"Claims CSV file not found: {claims_path}")
        else:
            claims_path = tmpdir / "claims.csv"
            _write_matrix_csv(claims_path, claims)

        out_json = tmpdir / "debtrank.json"
        args = [
            "debtrank",
            "--claims",
            str(claims_path),
            "--variant",
            variant,
            "--alpha",
            f"{float(alpha):.17g}",
            "--shock-bank",
            str(int(shock_bank)),
            "--shock-size",
            f"{float(shock_size):.17g}",
            "--output",
            str(out_json),
        ]
        if threads is not None:
            args.extend(["--threads", str(int(threads))])

        _run_cli(args, binary=binary)
        return _load_json_output(out_json)


def clearing(
    claims: str | os.PathLike[str] | np.ndarray | Sequence[Sequence[float]],
    *,
    alpha: float = 0.85,
    beta: float = 0.85,
    bounds: bool = True,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Compute Eisenberg-Noe (2001) / Rogers-Veraart (2013) clearing payment vectors.

    Parameters
    ----------
    claims:
        Path to a headerless square matrix CSV or a 2D ``(N, N)`` array-like.
    alpha, beta:
        External and interbank bankruptcy recovery fractions in ``[0, 1]``.
    bounds:
        If ``True`` (default), returns both greatest (``p+``) and least (``p-``)
        lattice equilibria along with multiplicity gaps.

    Returns
    -------
    dict
        Clearing results with ``payments`` (``np.float64``) and ``defaulted``
        (``np.bool_``) NumPy arrays.
    """
    with tempfile.TemporaryDirectory(prefix="banknet_py_") as tmp:
        tmpdir = Path(tmp)
        if isinstance(claims, (str, os.PathLike)):
            claims_path = Path(claims)
            if not claims_path.is_file():
                raise FileNotFoundError(f"Claims CSV file not found: {claims_path}")
        else:
            claims_path = tmpdir / "claims.csv"
            _write_matrix_csv(claims_path, claims)

        out_json = tmpdir / "clearing.json"
        args = [
            "clearing",
            "--claims",
            str(claims_path),
            "--alpha",
            f"{float(alpha):.17g}",
            "--beta",
            f"{float(beta):.17g}",
            "--output",
            str(out_json),
        ]
        if bounds:
            args.append("--bounds")

        _run_cli(args, binary=binary)
        return _load_json_output(out_json)


def firesale(
    *,
    banks: int = 50,
    mode: str = "glt",
    scenarios: int = 1000,
    shock: float = -0.05,
    threads: int | None = None,
    seed: int = 42,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run Greenwood-Landier-Thesmar (2015) fire-sale cascades on a synthetic portfolio.

    For custom empirical balance-sheet portfolios, pass your table (including
    ``w_*`` asset-class weight columns) to :func:`estimate` or :func:`parity`.
    """
    if mode not in ("glt", "single", "mc"):
        raise ValueError(f"mode must be 'glt', 'single', or 'mc', got {mode!r}")

    with tempfile.TemporaryDirectory(prefix="banknet_py_") as tmp:
        out_json = Path(tmp) / "firesale.json"
        args = [
            "firesale",
            "--demo",
            str(int(banks)),
            "--mode",
            mode,
            "--shock",
            f"{float(shock):.17g}",
            "--seed",
            str(int(seed)),
            "--output",
            str(out_json),
        ]
        if mode == "mc":
            args.extend(["--scenarios", str(int(scenarios))])
        if threads is not None:
            args.extend(["--threads", str(int(threads))])

        _run_cli(args, binary=binary)
        return _load_json_output(out_json)


def _run_pipeline_command(
    subcmd: str,
    data: Any,
    *,
    scenarios: int = 1000,
    bootstrap: int = 200,
    alpha: float = 0.85,
    beta: float = 0.85,
    shock_bank: int = 0,
    shock_size: float = 0.5,
    seed: int = 42,
    threads: int | None = None,
    max_banks: int | None = None,
    date: str | None = None,
    call_reports: str | os.PathLike[str] | None = None,
    runs: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="banknet_py_") as tmp:
        tmpdir = Path(tmp)
        input_path, inferred_rows = _marshal_tabular_or_matrix(data, tmpdir)
        out_json = tmpdir / f"{subcmd}.json"

        effective_max_banks = max_banks if max_banks is not None else inferred_rows

        args = [
            subcmd,
            "--input",
            str(input_path),
            "--output",
            str(out_json),
            "--scenarios",
            str(int(scenarios)),
            "--bootstrap",
            str(int(bootstrap)),
            "--alpha",
            f"{float(alpha):.17g}",
            "--beta",
            f"{float(beta):.17g}",
            "--shock-bank",
            str(int(shock_bank)),
            "--shock-size",
            f"{float(shock_size):.17g}",
            "--seed",
            str(int(seed)),
        ]
        if runs is not None:
            args.extend(["--runs", str(int(runs))])
        if threads is not None:
            args.extend(["--threads", str(int(threads))])
        if effective_max_banks is not None:
            args.extend(["--max-banks", str(int(effective_max_banks))])
        if date is not None:
            args.extend(["--date", str(date)])
        if call_reports is not None:
            args.extend(["--call-reports", str(Path(call_reports))])

        _run_cli(args, binary=binary)
        return _load_json_output(out_json)


def estimate(
    data: Any,
    *,
    scenarios: int = 1000,
    bootstrap: int = 200,
    alpha: float = 0.85,
    beta: float = 0.85,
    shock_bank: int = 0,
    shock_size: float = 0.5,
    seed: int = 42,
    threads: int | None = None,
    max_banks: int | None = None,
    date: str | None = None,
    call_reports: str | os.PathLike[str] | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run the full 4-pillar systemic contagion pipeline (``banknet estimate``).

    Accepts a CSV path (FDIC wholesale, FDIC Call Reports, BIS LBS, unified
    bank marginals CSV, or headerless matrix CSV), a ``pandas.DataFrame``, a
    dict of column arrays, or a 2D square NumPy claims matrix.
    """
    return _run_pipeline_command(
        "estimate",
        data,
        scenarios=scenarios,
        bootstrap=bootstrap,
        alpha=alpha,
        beta=beta,
        shock_bank=shock_bank,
        shock_size=shock_size,
        seed=seed,
        threads=threads,
        max_banks=max_banks,
        date=date,
        call_reports=call_reports,
        binary=binary,
    )


def parity(
    data: Any,
    *,
    scenarios: int = 1000,
    bootstrap: int = 200,
    alpha: float = 0.85,
    beta: float = 0.85,
    shock_bank: int = 0,
    shock_size: float = 0.5,
    seed: int = 42,
    threads: int | None = None,
    max_banks: int | None = None,
    date: str | None = None,
    call_reports: str | os.PathLike[str] | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run the full 4-pillar pipeline returning all bank-level NumPy vectors.

    Wraps ``banknet parity`` and converts every bank-level distress, clearing
    payment, default indicator, and GLT vulnerability vector into typed
    ``np.ndarray`` objects (plus 2D ``(N, N)`` reconstructed matrices under
    ``ras["matrix"]`` and ``mindens["matrix"]`` when ``N <= 100``).
    """
    return _run_pipeline_command(
        "parity",
        data,
        scenarios=scenarios,
        bootstrap=bootstrap,
        alpha=alpha,
        beta=beta,
        shock_bank=shock_bank,
        shock_size=shock_size,
        seed=seed,
        threads=threads,
        max_banks=max_banks,
        date=date,
        call_reports=call_reports,
        binary=binary,
    )


def bench(
    data: Any,
    *,
    runs: int = 3,
    scenarios: int = 1000,
    bootstrap: int = 200,
    alpha: float = 0.85,
    beta: float = 0.85,
    shock_bank: int = 0,
    shock_size: float = 0.5,
    seed: int = 42,
    threads: int | None = None,
    max_banks: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run cold + warm timing benchmark (``banknet bench``) with NumPy arrays."""
    return _run_pipeline_command(
        "bench",
        data,
        runs=runs,
        scenarios=scenarios,
        bootstrap=bootstrap,
        alpha=alpha,
        beta=beta,
        shock_bank=shock_bank,
        shock_size=shock_size,
        seed=seed,
        threads=threads,
        max_banks=max_banks,
        binary=binary,
    )


class BanknetClient:
    """Stateful handle binding a resolved ``banknet`` binary and default thread count."""

    def __init__(
        self,
        binary: str | os.PathLike[str] | None = None,
        *,
        threads: int | None = None,
    ) -> None:
        self.binary = find_banknet_binary(binary)
        self.threads = threads

    def _resolve_threads(self, threads: int | None) -> int | None:
        return self.threads if threads is None else threads

    def version(self) -> str:
        return version(binary=self.binary)

    def reconstruct(
        self,
        assets: Sequence[float] | np.ndarray,
        liabilities: Sequence[float] | np.ndarray,
        **kwargs: Any,
    ) -> dict[str, Any]:
        kwargs["threads"] = self._resolve_threads(kwargs.get("threads"))
        return reconstruct(assets, liabilities, binary=self.binary, **kwargs)

    def debtrank(self, claims: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["threads"] = self._resolve_threads(kwargs.get("threads"))
        return debtrank(claims, binary=self.binary, **kwargs)

    def clearing(self, claims: Any, **kwargs: Any) -> dict[str, Any]:
        return clearing(claims, binary=self.binary, **kwargs)

    def firesale(self, **kwargs: Any) -> dict[str, Any]:
        kwargs["threads"] = self._resolve_threads(kwargs.get("threads"))
        return firesale(binary=self.binary, **kwargs)

    def estimate(self, data: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["threads"] = self._resolve_threads(kwargs.get("threads"))
        return estimate(data, binary=self.binary, **kwargs)

    def parity(self, data: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["threads"] = self._resolve_threads(kwargs.get("threads"))
        return parity(data, binary=self.binary, **kwargs)

    def bench(self, data: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["threads"] = self._resolve_threads(kwargs.get("threads"))
        return bench(data, binary=self.binary, **kwargs)


def _run_example() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parity_csv = repo_root / "benchmarks" / "data" / "parity.csv"
    client = BanknetClient()
    print(f"Using binary: {client.binary} ({client.version()})")

    if parity_csv.is_file():
        res = client.parity(parity_csv, scenarios=200, bootstrap=50, seed=42)
        print(
            f"Loaded {res['num_banks']} real FDIC banks from {parity_csv.name} "
            f"in {res['elapsed_ms']:.2f} ms"
        )
        print(
            f"  RAS matrix shape={res['ras']['matrix'].shape}, "
            f"max_row_res={res['ras']['max_row_residual']:.3e}"
        )
        print(
            f"  DebtRank linear={res['debtrank']['linear_debtrank']:.6f}, "
            f"rho={res['debtrank']['spectral_radius']:.6f}, "
            f"distress_vec={res['debtrank']['linear_final_distress'].shape}"
        )
        print(
            f"  Rogers-Veraart shortfall={res['clearing']['rv_greatest_total_shortfall']:.6f}, "
            f"defaults={int(res['clearing']['rv_greatest_defaulted'].sum())}"
        )
        print(
            f"  GLT AV={res['firesale']['glt_aggregate_vulnerability']:.6f}, "
            f"MC ES95={res['firesale']['mc_es95_av']:.6f}"
        )
    else:
        a = np.array([40.0, 25.0, 15.0, 20.0])
        l_vec = np.array([35.0, 30.0, 20.0, 15.0])
        ras = client.reconstruct(a, l_vec, method="ras")
        dr = client.debtrank(ras["matrix"], variant="linear", shock_bank=0, shock_size=0.5)
        clr = client.clearing(ras["matrix"], alpha=0.85, beta=0.85, bounds=True)
        print(f"4-bank demo: RAS iter={ras['iterations']}, DR={dr['debtrank']:.6f}")
        print(
            f"  RV greatest shortfall={clr['greatest']['total_shortfall']:.6f}, "
            f"multiplicity L1={clr['multiplicity_gap_l1']:.3e}"
        )


if __name__ == "__main__":
    if "--doctest" in sys.argv:
        import doctest

        failures, attempted = doctest.testmod(verbose=True)
        sys.exit(1 if failures else 0)
    _run_example()
