"""Build the upstream PyFK Cython extensions with modern setuptools."""

import runpy
from pathlib import Path

from setuptools import setup


setup_kwargs: dict[str, object] = {}
build = runpy.run_path(str(Path(__file__).with_name("setup_cython.py")))["build"]
build(setup_kwargs)
setup(**setup_kwargs)
