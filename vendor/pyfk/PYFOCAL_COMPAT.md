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

Install from the PyFocal repository root into an active Python environment
with a C compiler available.

```bash
python -m pip install ./vendor/pyfk
```

Pip compiles the CPU extensions in an isolated build environment. The source
distribution includes the Cython inputs needed to rebuild them.

To run the CPU regression tests against the checkout, use an editable install
so the test suite can import the compiled extensions beside the source.

```bash
python -m pip install pytest -e ./vendor/pyfk
python -m pytest --import-mode=importlib vendor/pyfk/pyfk/tests --ignore=vendor/pyfk/pyfk/tests/gf/test_gf_mpi.py -q
```

## Critical-Slowness Safety (2026-10-20)

The EUS-DGR shallow-layer tests exposed NaN first-arrival times when squaring
a critical ray slowness rounded a few ulps above `1/v**2`. `travel()` now clips
only negative radicands within relative `1e-14` of zero, and skips zero-length
segments. The ray-distance derivative skips zero-length segments and returns
its negative-infinite critical limit instead of dividing by zero. Nontrivial
negative radicands remain invalid. This does not alter the Earth model,
observations, polarity signs, or the analytic ray equations.

Rebuild the editable extension after updating the Cython source. New EUS
experiments use fresh numerical GF caches; the initial diagnostic run is not
a completed inversion result. Analytic homogeneous/head-wave tests and a
formerly failing EUS-like layered model cover the fix.
