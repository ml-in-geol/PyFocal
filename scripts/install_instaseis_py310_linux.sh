#!/usr/bin/env bash
# Install the source-only Instaseis release used on Ubuntu with Python 3.10.
set -euo pipefail

if ! command -v gfortran >/dev/null; then
    echo "Install GNU Fortran (sudo apt install gfortran) and run this script again." >&2
    exit 1
fi

build_dir="$(mktemp -d)"
trap 'rm -rf -- "$build_dir"' EXIT
cd "$build_dir"

echo 'instaseis==1.4.2 --hash=sha256:7b89b338bfb81b24f29d92ff1bbebc7cc04d65be2624c93c84bbd81ef4b13047' > source.txt
python -m pip download --no-deps --no-binary=instaseis --require-hashes -r source.txt

# Setuptools sorts the sources and compiles finite_elem_mapping before its dependency.
# Supply the module interface in an include directory outside pip's build tree.
archive=instaseis-1.4.2.tar.gz
tar -xOf "$archive" instaseis-1.4.2/instaseis/src/global_parameters.f90 > global_parameters.f90
gfortran -fsyntax-only global_parameters.f90
CPPFLAGS="${CPPFLAGS:-} -I\"$build_dir\"" python -m pip install "./$archive"
python -c "from instaseis.helpers import load_lib; load_lib()"
