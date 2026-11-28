#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
prefix="${PYFOCAL_ENV:-${VIRTUAL_ENV:-${CONDA_PREFIX:-}}}"
if [[ -z "$prefix" ]] && command -v pyfocal >/dev/null; then
  exec pyfocal "$@"
fi
if [[ -z "$prefix" ]]; then
  for candidate in "$root/.venv" "$root/.condaenv"; do
    if [[ -x "$candidate/bin/pyfocal" ]]; then
      prefix="$candidate"
      break
    fi
  done
fi
if [[ ! -x "$prefix/bin/pyfocal" || -z "$prefix" ]]; then
  echo 'Activate your PyFocal environment or set PYFOCAL_ENV to its directory.' >&2
  exit 1
fi
if [[ -z "${PROJ_DATA:-}" && -d "$prefix/share/proj" ]]; then
  export PROJ_DATA="$prefix/share/proj"
fi
exec "$prefix/bin/pyfocal" "$@"
