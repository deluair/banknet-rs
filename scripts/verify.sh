#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/4] Verifying zero .github/workflows files..."
if [ -d ".github/workflows" ]; then
  wf_files="$(find .github/workflows -type f 2>/dev/null || true)"
  if [ -n "$wf_files" ]; then
    echo "ERROR: Prohibited .github/workflows files detected:" >&2
    echo "$wf_files" >&2
    exit 1
  fi
fi

echo "[2/4] Running cargo fmt --all -- --check..."
cargo fmt --all -- --check

echo "[3/4] Running cargo clippy --workspace --all-targets -- -D warnings..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[4/4] Running cargo test --workspace --release..."
cargo test --workspace --release

echo "ALL LOCAL VERIFICATION GATES PASSED."
