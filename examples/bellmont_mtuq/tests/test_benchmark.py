"""Standalone regression tests: no PyFocal imports or downloads."""
import ast
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_mtuq
import run_bellmont as run


@unittest.skipUnless((run.ROOT / "stations.json").is_file(),
                     "These standalone tests run inside the exported data bundle.")
class BenchmarkTests(unittest.TestCase):
    def test_lag_support_symmetric_and_asymmetric(self):
        check_mtuq.support_test()

    def test_patch_recognizes_only_known_source(self):
        source = ("def _autocorr_2(greens, padding):\n"
                  "    Npts = greens.shape[3]\n"
                  "    ones = np.pad(np.ones(Npts), \n"
                  "        (padding[0], padding[1]), 'constant')\n"
                  "    return ones\n\n"
                  "def untouched():\n    return 17\n")
        updated = check_mtuq.corrected_source(source)
        ast.parse(updated)
        self.assertIn("np.ones(Npts - total_padding)", updated)
        self.assertIn("def untouched():\n    return 17\n", updated)
        with self.assertRaises(RuntimeError):
            check_mtuq.corrected_source(updated)
        with self.assertRaises(RuntimeError):
            check_mtuq.corrected_source("def unrelated():\n    return 0\n")

    def test_known_bug_detected_and_corrected_numerically(self):
        module = importlib.import_module("mtuq.misfit.waveform.level2")
        import inspect
        source = inspect.getsource(module)
        tree = ast.parse(source)
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_autocorr_2")
        # Manufacture the historical bug without editing installed MTUQ.
        function.body = [n for n in function.body
                         if not (isinstance(n, ast.Assign)
                                 and any(isinstance(t, ast.Name) and t.id == "total_padding" for t in n.targets))]
        for node in function.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ones" for t in node.targets):
                node.value = ast.parse("np.pad(np.ones(Npts), (padding[0], padding[1]), 'constant')", mode="eval").body
        historical = ast.unparse(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))) + "\n"
        namespace = dict(vars(module))
        exec(compile(historical, "<historical-support-bug>", "exec"), namespace)
        with self.assertRaises(AssertionError):
            check_mtuq.support_test(namespace["_autocorr_2"])
        corrected = check_mtuq.corrected_source(historical)
        exec(compile(corrected, "<corrected-support>", "exec"), namespace)
        check_mtuq.support_test(namespace["_autocorr_2"])

    def test_opt_in_repair_backs_up_and_is_idempotent(self):
        installed = importlib.import_module("mtuq.misfit.waveform.level2")
        import inspect
        source = inspect.getsource(installed)
        tree = ast.parse(source)
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_autocorr_2")
        function.body = [n for n in function.body
                         if not (isinstance(n, ast.Assign)
                                 and any(isinstance(t, ast.Name) and t.id == "total_padding" for t in n.targets))]
        for node in function.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ones" for t in node.targets):
                node.value = ast.parse("np.pad(np.ones(Npts), (padding[0], padding[1]), 'constant')", mode="eval").body
        historical = ast.unparse(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))) + "\n"
        fake = types.ModuleType("temporary_test_mtuq")
        vars(fake).update(vars(installed))
        exec(compile(historical, "<historical>", "exec"), vars(fake))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "level2.py"
            path.write_text(historical, encoding="utf-8")
            with patch.object(check_mtuq.importlib, "import_module", return_value=fake), \
                    patch.object(check_mtuq.inspect, "getsourcefile", return_value=str(path)):
                check_mtuq.apply_fix()
                self.assertEqual(path.with_name(path.name + ".bellmont-support-backup").read_text(), historical)
                corrected = path.read_text()
                exec(compile(corrected, str(path), "exec"), vars(fake))
                check_mtuq.support_test(fake._autocorr_2)
                check_mtuq.apply_fix()
                self.assertEqual(path.read_text(), corrected)

    def test_already_fixed_source_not_edited(self):
        with patch.object(Path, "write_text", side_effect=AssertionError("Must not edit fixed source")):
            check_mtuq.apply_fix()

    def test_frozen_files_samples_weights_and_times(self):
        self.assertGreater(run.verify_files(), 120)
        _, stations = run.load_observations()
        self.assertEqual(sum(len(s["channels"]) for s in stations), 120)
        energy = sum(s["amplitude_weight"]**2 * sum(d @ d for d in s["observations"]) for s in stations)
        self.assertAlmostEqual(energy, 40., places=10)

    def test_positive_shift_delays_only_synthetic_without_wrap(self):
        original = np.asarray([1., 2., 3., 4., 5.])
        np.testing.assert_array_equal(run.shift_synthetic(original, 2), [0, 0, 1, 2, 3])
        np.testing.assert_array_equal(run.shift_synthetic(original, -2), [3, 4, 5, 0, 0])
        np.testing.assert_array_equal(original, [1, 2, 3, 4, 5])
        np.testing.assert_array_equal(run.shift_synthetic(original, 0), original)

    def test_fixed_grid(self):
        points = run.grid_points()
        self.assertEqual(points.shape, (98496, 3))
        self.assertEqual(np.count_nonzero(np.all(points == [140, 60, -15], axis=1)), 1)

    def test_profile_positive_moment_and_scalar_objective(self):
        coefficients = np.eye(6)[:2]
        projections = np.zeros((1, 1, 6, 1))
        projections[0, 0, :2, 0] = [2., -2.]
        normals = np.eye(6)[None, None, None, :, :]
        moments, errors = run.profile_moments(coefficients, projections, normals, np.array([[4.]]))
        np.testing.assert_allclose(moments, [2e14, 0])
        np.testing.assert_allclose(errors, [0, 4])

    def test_wrong_database_rejected(self):
        identity = run.read_json(run.ROOT / "database_identity.json")
        run.validate_database(identity)
        for key, wrong in (("external_model_name", "prem"), ("period", 20.)):
            with self.assertRaises((AssertionError, ValueError)):
                run.validate_database(identity | {key: wrong})

    def test_nonportable_paths_rejected(self):
        for path in ("../outside.sac", "/etc/passwd"):
            with self.assertRaises(ValueError):
                run.bundle_path(path)


if __name__ == "__main__":
    unittest.main()
