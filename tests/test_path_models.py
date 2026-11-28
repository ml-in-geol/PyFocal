from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pyfocal.services.path_models import Crust1PathModelProvider


class _FakeCrust1Dataset:
    directory = Path("/synthetic/crust1")
    fingerprint = "synthetic-crust1"

    @staticmethod
    def cell_index(latitude: float, longitude: float) -> tuple[int, int]:
        del latitude
        return 0, int(longitude)

    @staticmethod
    def cell_center(latitude_index: int, longitude_index: int) -> tuple[float, float]:
        del latitude_index
        return 0.0, float(longitude_index) + 0.5

    @staticmethod
    def profile(latitude_index: int, longitude_index: int) -> dict[str, np.ndarray]:
        del latitude_index
        if longitude_index == 0:
            boundaries = np.asarray([0, 0, 0, -1, -3, -4, -14, -24, -34])
            vp = np.asarray([1.5, 3.8, 2.0, 3.0, 4.0, 6.0, 6.5, 7.0, 8.0])
        else:
            boundaries = np.asarray([0, 0, 0, -3, -3, -5, -17, -27, -37])
            vp = np.asarray([1.5, 3.8, 4.0, 0.0, 5.0, 6.2, 6.6, 7.2, 8.2])
        vs = vp / 1.8
        rho = 2.0 + vp / 10.0
        return {
            "boundaries": boundaries,
            "vp": vp,
            "vs": vs,
            "rho": rho,
        }


class PathModelTests(unittest.TestCase):
    def test_crust1_path_average_is_layer_and_path_weighted_and_cached(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            continuation = root / "continuation.nd"
            continuation.write_text(
                "\n".join(
                    (
                        "0 6.0 3.5 2.7 1456 600",
                        "60 8.1 4.5 3.4 1447 600",
                        "80 8.0 4.4 3.4 195 80",
                        "200 8.2 4.6 3.5 200 90",
                    )
                )
                + "\n",
                encoding="ascii",
            )
            with patch("pyfocal.services.path_models.Crust1Dataset", return_value=_FakeCrust1Dataset()):
                provider = Crust1PathModelProvider(
                    root,
                    continuation,
                    root / "cache",
                    sample_step_km=120.0,
                    mantle_splice_depth_km=60.0,
                )

            first = provider.model_for_path(
                source_latitude=0.0,
                source_longitude=0.0,
                receiver_latitude=0.0,
                receiver_longitude=2.0,
                receiver_id="XX.TEST.00",
            )
            second = provider.model_for_path(
                source_latitude=0.0,
                source_longitude=0.0,
                receiver_latitude=0.0,
                receiver_longitude=2.0,
                receiver_id="XX.TEST.00",
            )

            metadata = json.loads(first.metadata_path.read_text(encoding="utf-8"))
            upper_sediment = metadata["layers"][0]
            self.assertEqual(first.path, second.path)
            self.assertEqual(metadata["sample_count"], 2)
            self.assertEqual(len(metadata["sampled_cells"]), 2)
            self.assertAlmostEqual(upper_sediment["thickness_km"], 2.0)
            self.assertAlmostEqual(upper_sediment["vp_km_s"], 3.5)
            self.assertAlmostEqual(metadata["mean_moho_depth_km"], 35.5)

            model = np.loadtxt(first.path, comments="#")
            self.assertAlmostEqual(model[0, 0], 0.0)
            self.assertTrue(np.any(np.isclose(model[:, 0], 35.5)))
            self.assertTrue(np.any(np.isclose(model[:, 0], 60.0)))
            self.assertTrue(np.any(np.isclose(model[:, 0], 80.0)))


def test_path_cache_publishes_only_complete_files(tmp_path, monkeypatch):
    from pyfocal.services.path_models import _atomic_write_text
    destination = tmp_path/'model.nd'
    destination.write_text('old complete file')
    original = Path.replace

    def replace(source, target):
        assert target.read_text() == 'old complete file'
        assert source.read_text() == 'new complete file'
        return original(source, target)

    monkeypatch.setattr(Path, 'replace', replace)
    _atomic_write_text(destination, 'new complete file', encoding='ascii')
    assert destination.read_text() == 'new complete file'
    assert list(tmp_path.iterdir()) == [destination]


if __name__ == "__main__":
    unittest.main()
