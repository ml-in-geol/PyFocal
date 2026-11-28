#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
prefix="${PYFOCAL_ENV_PREFIX:-${PYFOCAL_ENV:-${VIRTUAL_ENV:-${CONDA_PREFIX:-}}}}"
if [[ -z "$prefix" ]]; then
  for candidate in "$root/.venv" "$root/.condaenv"; do
    if [[ -x "$candidate/bin/python" ]]; then
      prefix="$candidate"
      break
    fi
  done
fi
if [[ -z "$prefix" || ! -x "$prefix/bin/python" ]]; then
  echo 'Activate a Python environment or set PYFOCAL_ENV_PREFIX to its directory.' >&2
  exit 1
fi
"$prefix/bin/python" -m pip install "$root/vendor/pyfk"
"$prefix/bin/python" -c 'import pyfk; print(f"Installed PyFK {pyfk.__version__} from {pyfk.__file__}")'
