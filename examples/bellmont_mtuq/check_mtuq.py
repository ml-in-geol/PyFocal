#!/usr/bin/env python3
"""Check MTUQ's lag-dependent synthetic energy; optionally repair a known bug."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import inspect
import os
from pathlib import Path
import re
import stat
import tempfile

import numpy as np


def support_test(function=None):
    if function is None:
        function = importlib.import_module("mtuq.misfit.waveform.level2")._autocorr_2
    rng = np.random.default_rng(20261022)
    maximum = 0.0
    for padding in ([20, 20], [3, 7], [0, 8], [0, 0]):
        basis = rng.normal(size=(2, 3, 6, 71 + sum(padding)))
        actual = function(basis, padding)
        expected = np.stack([
            np.einsum("scit,scjt->scij", basis[..., i:i + 71], basis[..., i:i + 71])
            for i in range(sum(padding) + 1)
        ], axis=2)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
    return maximum


def corrected_source(source):
    functions = [node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name == "_autocorr_2"]
    if len(functions) != 1:
        raise RuntimeError("Unknown MTUQ source layout; refusing to edit it.")
    node = functions[0]
    lines = source.splitlines(keepends=True)
    body = "".join(lines[node.lineno - 1:node.end_lineno])
    pattern = (r"(?m)^    ones = np\.pad\(np\.ones\(Npts\),\s*"
               r"\(padding\[0\], padding\[1\]\), ['\"]constant['\"]\)")
    replacement = (
        "    # Use exactly the data-length support at every correlation lag.\n"
        "    total_padding = padding[0] + padding[1]\n"
        "    ones = np.pad(np.ones(Npts - total_padding),\n"
        "        (total_padding, total_padding), 'constant')"
    )
    body, count = re.subn(pattern, replacement, body)
    if count != 1:
        raise RuntimeError("Not the known support bug; refusing a speculative source edit.")
    return "".join(lines[:node.lineno - 1]) + body + "\n" + "".join(lines[node.end_lineno:])


def apply_fix():
    module = importlib.import_module("mtuq.misfit.waveform.level2")
    try:
        support_test(module._autocorr_2)
    except AssertionError:
        pass
    else:
        print("PASS: this MTUQ already has correct support; nothing was changed.")
        return
    path = Path(inspect.getsourcefile(module)).resolve()
    original = path.read_text(encoding="utf-8")
    corrected = corrected_source(original)
    tree = ast.parse(corrected)
    function = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "_autocorr_2")
    namespace = dict(vars(module))
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    support_test(namespace["_autocorr_2"])
    if path.read_text(encoding="utf-8") != original:
        raise RuntimeError("MTUQ source changed during the check; refusing to overwrite it.")
    backup = path.with_name(path.name + ".bellmont-support-backup")
    with backup.open("x", encoding="utf-8") as handle:
        handle.write(original)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(corrected)
    try:
        temporary.chmod(stat.S_IMODE(path.stat().st_mode))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Corrected installed MTUQ source: {path}\nBackup: {backup}")
    print("Start a NEW Python process, then rerun run_bellmont.py --check-only.")


def source_details():
    module = importlib.import_module("mtuq.misfit.waveform.level2")
    path = Path(inspect.getsourcefile(module)).resolve()
    return {"module": str(path), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply-support-fix", action="store_true",
                        help="Explicitly edit installed level2.py, with a backup, ONLY for the known bug")
    args = parser.parse_args()
    if args.apply_support_fix:
        apply_fix()
    else:
        support_test()
        print(f"PASS: symmetric and asymmetric lag support. {source_details()['module']}")


if __name__ == "__main__":
    main()
