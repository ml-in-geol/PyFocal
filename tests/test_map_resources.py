from unittest.mock import Mock

import pytest

from pyfocal.gui.defaults import discover_gui_path_defaults
from pyfocal.gui.map_common import GeoMapPanel
from pyfocal.services.path_models import CRUST1_FILENAMES, PathModelError, discover_crust1_directory


def test_offline_layer_is_omitted_before_canvas_draw():
    panel = Mock()
    feature = Mock()
    feature.with_scale.return_value.geometries.side_effect = OSError("offline")
    assert GeoMapPanel._add_map_feature(panel, feature, "110m") is None
    panel.ax.add_feature.assert_not_called()
    assert "offline" in panel.info_var.set.call_args.args[0]


def test_unusable_plate_cache_does_not_abort_startup(tmp_path):
    blocked = tmp_path / "regular-file"
    blocked.touch()
    panel = Mock()
    panel._plate_boundary_cache_dir.return_value = blocked / "tectonicplates"
    assert GeoMapPanel._ensure_plate_boundary_shapefile(panel) is None
    assert "cache unavailable" in panel.info_var.set.call_args.args[0]


def test_models_are_discovered_under_cache_override(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFOCAL_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("PYFOCAL_CRUST1_DATA", raising=False)
    monkeypatch.delenv("PYFOCAL_INSTASEIS_DB", raising=False)
    (tmp_path / "instaseis").mkdir()
    crust = tmp_path / "crust1.0"
    crust.mkdir()
    for filename in CRUST1_FILENAMES:
        (crust / filename).touch()
    defaults = discover_gui_path_defaults()
    assert defaults.crust1_directory == crust
    assert defaults.instaseis_database == tmp_path / "instaseis"
    assert defaults.path_model_cache == tmp_path / "path_models"


def test_missing_explicit_crust_model_cannot_fall_back_to_another_grid(tmp_path, monkeypatch):
    for name in CRUST1_FILENAMES:
        (tmp_path / name).touch()
    monkeypatch.setenv("PYFOCAL_CRUST1_DATA", str(tmp_path))
    with pytest.raises(PathModelError, match="Incomplete CRUST1.0 directory"):
        discover_crust1_directory(tmp_path / "missing")
