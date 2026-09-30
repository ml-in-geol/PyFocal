# PyFK PyFocal Compatibility Build

This directory contains a local compatibility build of
[ziyixi/pyfk](https://github.com/ziyixi/pyfk) for PyFocal.

- Upstream commit: `810e77dee6e7fe12ebac41832dfc17e6b7bab29f`
- Upstream version: `0.3.1`
- License: Apache-2.0; see `LICENSE`
- Local version: `0.3.1+pyfocal`

## Local Changes

PyFocal replaces the upstream Poetry build metadata with setuptools metadata
that permits Python 3.10 and newer and current NumPy/SciPy/Cython releases.
`pyfk.__version__` is marked with the local version suffix. In
`pyfk/taup/taup.pyx`, ambiguous `double ** 0.5` expressions are written as
explicit C `sqrt(double)` calls because Cython 3 otherwise infers an unordered
complex result. This preserves the original real-valued calculation.
Extension source paths in `setup_cython.py` are made relative because current
setuptools rejects absolute paths in editable wheels.

Install into PyFocal's conda environment with:

```bash
mamba install -p .condaenv -c conda-forge cython cysignals
.condaenv/bin/python -m pip install --no-build-isolation -e vendor/pyfk
```

Run PyFK's CPU tests after changes:

```bash
PYTHONDONTWRITEBYTECODE=1 .condaenv/bin/python -m pytest \
  vendor/pyfk/pyfk/tests --ignore=vendor/pyfk/pyfk/tests/gf/test_gf_mpi.py -q
```

MPI is intentionally disabled in this local build.
