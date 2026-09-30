#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${PYFOCAL_ENV_PREFIX:-${ROOT}/.condaenv}"
MAMBA="${MAMBA_EXE:-/Users/rossrm/anaconda3/bin/mamba}"

if [[ ! -x "${MAMBA}" ]]; then
  echo "Set MAMBA_EXE to a working mamba executable." >&2
  exit 1
fi
if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
  echo "PyFocal environment not found at ${ENV_PREFIX}." >&2
  exit 1
fi

"${MAMBA}" install -y -p "${ENV_PREFIX}" -c conda-forge cython cysignals
"${ENV_PREFIX}/bin/python" -m pip install \
  --no-build-isolation \
  --editable "${ROOT}/vendor/pyfk"
"${ENV_PREFIX}/bin/python" -c \
  "import pyfk; print(f'Installed PyFK {pyfk.__version__} from {pyfk.__file__}')"
