#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV="${PYFOCAL_ENV:-$ROOT/.condaenv}"

export MPLCONFIGDIR="$ROOT/.cache/matplotlib"
if [[ -d "$ENV/share/proj" ]]; then
  export PROJ_DATA="$ENV/share/proj"
fi

if [[ ! -x "$ENV/bin/pyfocal" ]]; then
  echo "PyFocal is not installed in $ENV. Run: $ENV/bin/python -m pip install -e '$ROOT[seismic,maps]'" >&2
  exit 1
fi

exec "$ENV/bin/pyfocal" "$@"
