from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime

from pyfocal.gui.inversion_tab import InversionResultsSubtab, InversionSetupSubtab, WaveformSelectionSubtab
from pyfocal.models import DownloadRequest, InversionRequest, InversionResult, SeismicEvent
from pyfocal.services.appraisal import WaveformAppraiser
from pyfocal.services.download import WaveformDownloader
from pyfocal.services.inversion import GridSearchError, GridSearchProgress, InversionEngine
from pyfocal.services.project import ProjectError, load_project, save_project
from pyfocal.utils import ensure_event_layout, write_event_metadata
from pyfocal.utils.waveform_units import convert_stream_units, convert_trace_units, read_waveform_unit_from_event_root


def _request(root: Path, **options: str) -> InversionRequest:
    return InversionRequest(
        event=SeismicEvent(
            event_id="audit-test",
            origin_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            latitude=0.0,
            longitude=0.0,
            depth_km=10.0,
            magnitude=4.0,
            place="Synthetic",
        ),
        event_root=root,
        method="grid_search",
        extra_options=options,
    )


def test_promotion_rewrites_staging_window_paths(tmp_path: Path) -> None:
    engine = InversionEngine()
    inversion_dir = tmp_path / "inversion"

    def run_staged(req: InversionRequest, staging_dir: Path, *, progress=None) -> InversionResult:
        station_dir = staging_dir / "windows" / "XX.TEST.00"
        station_dir.mkdir(parents=True)
        path = station_dir / "Pz.sac"
        path.write_text("staged waveform", encoding="ascii")
        (staging_dir / "window_index.json").write_text(
            json.dumps({"XX.TEST.00": {"Pz": str(path)}}), encoding="ascii"
        )
        result = InversionResult(status="ok", summary="test", output_file=staging_dir / "results.json")
        engine._write_result(result, staging_dir, {})
        return result

    with patch.object(engine, "_run_in_directory", side_effect=run_staged):
        result = engine.run(_request(tmp_path))

    assert result.status == "ok"
    index = json.loads((inversion_dir / "window_index.json").read_text())
    path = Path(index["XX.TEST.00"]["Pz"])
    assert path == inversion_dir / "windows" / "XX.TEST.00" / "Pz.sac"
    assert path.read_text() == "staged waveform"
    assert not list(tmp_path.glob(".inversion.staging-*"))


def test_copied_bundle_uses_own_windows_when_original_still_exists(tmp_path: Path) -> None:
    original = tmp_path / "original.sac"
    original.write_text("old data", encoding="ascii")
    local = tmp_path / "moved" / "windows" / "XX.TEST.00" / "Pz.sac"
    local.parent.mkdir(parents=True)
    local.write_text("new data", encoding="ascii")
    inversion_dir = tmp_path / "moved"

    assert InversionEngine._window_path(inversion_dir, "XX.TEST.00", "Pz", original) == local
    assert WaveformAppraiser()._window_path(inversion_dir, "XX.TEST.00", "Pz", original) == local


def test_window_path_resolves_relative_to_inversion_not_cwd(tmp_path: Path) -> None:
    relative = Path("custom") / "Pz.sac"
    assert InversionEngine._window_path(tmp_path, "XX.TEST.00", "Pz", relative) == tmp_path / relative


def test_fit_resampling_normalizes_slower_traces_to_common_rate() -> None:
    engine = InversionEngine()
    observed = np.arange(9, dtype=float)
    design = np.column_stack([observed] * 6)
    matrix, data, delta = engine._resample_grid_fit_data(design, observed, 2.0, 1.0, np)

    assert delta == 1.0
    np.testing.assert_allclose(data, np.arange(17) / 2.0)
    np.testing.assert_allclose(matrix[:, 0], data)


def test_resampling_does_not_extrapolate_past_observed_support() -> None:
    observed = np.arange(5, dtype=float)
    design = np.column_stack([observed] * 6)
    _matrix, data, delta = InversionEngine()._resample_grid_fit_data(design, observed, 0.24, 1.0, np)

    assert delta == 1.0
    assert (len(data) - 1) * delta <= (len(observed) - 1) * 0.24


def test_shared_alignment_uses_same_seconds_for_mixed_input_rates() -> None:
    engine = InversionEngine()
    records = []
    for delta in (1.0, 2.0):
        time = np.arange(0.0, 81.0, delta)
        synthetic = np.exp(-((time - 35.0) / 7.0) ** 2)
        observed = engine._shift_fixed_support(synthetic, int(4.0 / delta), np)
        design = np.column_stack([synthetic] + [np.zeros_like(synthetic)] * 5)
        design, observed, fit_delta = engine._resample_grid_fit_data(design, observed, delta, 1.0, np)
        terms = engine._prepare_alignment_terms(design, observed, fit_delta, 10.0, np)
        records.append({"delta_s": fit_delta, "terms": terms})

    selected, lags, _scores = engine._station_alignment_selection(
        np.asarray([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]), {"records": records}, 0.0, np
    )
    assert all(record["delta_s"] == 1.0 for record in records)
    assert lags[selected[0]] == 4


def test_regional_fit_rate_accounts_for_optional_short_period_p(tmp_path: Path) -> None:
    req = _request(
        tmp_path,
        windowing_mode="regional_full_waveform",
        regional_include_p="true",
        p_period_range_s="2-4",
        regional_period_range_s="20-60",
        grid_fit_sample_rate_hz="0.1",
    )
    assert InversionEngine()._grid_fit_sample_rate_hz(req) == 2.0


class _BasisSolver:
    name = "test"
    path = Path("fake-model")

    def __init__(self) -> None:
        self.full_mt = False

    def enable_full_moment_tensor_basis(self) -> None:
        self.full_mt = True

    def prepare(self, *args: object, **kwargs: object) -> None:
        pass

    def get_greens_function(self, **kwargs: object) -> object:
        return object()

    def design_matrix(self, greens: object, phase: str, observed: Trace, *args: object) -> np.ndarray:
        design = np.zeros((observed.stats.npts, 6))
        if self.full_mt:
            design[:, :3] = 1.0
        return design


def _write_window(
    inversion_dir: Path,
    req: InversionRequest,
    data: np.ndarray,
    *,
    phase: str = "Regional_z",
) -> None:
    station_dir = inversion_dir / "windows" / "XX.TEST.00"
    station_dir.mkdir(parents=True)
    trace = Trace(data=np.asarray(data, dtype=np.float64))
    trace.stats.starttime = UTCDateTime(req.event.origin_time)
    trace.stats.delta = 1.0
    path = station_dir / f"{phase}.sac"
    trace.write(str(path), format="SAC")
    (inversion_dir / "window_index.json").write_text(
        json.dumps({"XX.TEST.00": {"meta": {"distance_deg": 1.0, "azimuth_deg": 0.0}, phase: str(path)}}),
        encoding="ascii",
    )


def test_direct_appraisal_enables_full_mt_basis_before_building_synthetics(tmp_path: Path) -> None:
    req = _request(tmp_path, windowing_mode="regional_full_waveform")
    inversion_dir = tmp_path / "inversion"
    _write_window(inversion_dir, req, np.full(16, 3.0))
    InversionEngine()._write_config(req, inversion_dir)
    solution = {key: 1.0 for key in ("m_tt", "m_pp", "m_rr", "m_tp", "m_rt", "m_rp")}
    solution["moment_magnitude"] = 4.0
    (inversion_dir / "results.json").write_text(
        json.dumps({"direct_least_squares": {"solution": solution}}), encoding="ascii"
    )
    solver = _BasisSolver()

    dataset = WaveformAppraiser().build(tmp_path, forward_solver=solver)

    assert solver.full_mt
    np.testing.assert_allclose(dataset.records[0].synthetic, 3.0)


@pytest.mark.parametrize("method", ["grid_search", "least_squares"])
def test_inversion_rejects_internal_nan_instead_of_compressing_time(tmp_path: Path, method: str) -> None:
    req = _request(tmp_path, windowing_mode="regional_full_waveform")
    inversion_dir = tmp_path / "inversion"
    data = np.ones(16)
    data[5] = np.nan
    _write_window(inversion_dir, req, data)
    engine = InversionEngine()
    solver = _BasisSolver()
    with patch.object(engine, "_open_forward_solver", return_value=solver):
        run = engine._run_instaseis_grid_search if method == "grid_search" else engine._run_direct_least_squares
        with pytest.raises(GridSearchError, match="non-finite or gapped samples"):
            run(req, inversion_dir)


def test_failed_gui_rerun_does_not_switch_to_diagnostic_directory(tmp_path: Path) -> None:
    queue = Queue()
    queue.put(InversionResult(status="error", summary="failed", output_file=tmp_path / "failed" / "results.json"))
    state = SimpleNamespace(event_root=tmp_path, inversion_dir=tmp_path / "inversion", project_file=None,
                            set_inversion_dir=Mock(), set_project_file=Mock())
    setup = SimpleNamespace(
        _inversion_queue=queue,
        run_button=Mock(),
        app_state=state,
        status_var=Mock(),
        _hide_grid_progress=Mock(),
        on_inversion_complete=Mock(),
    )

    InversionSetupSubtab._poll_inversion(setup, (state.event_root, state.inversion_dir, state.project_file))

    state.set_inversion_dir.assert_not_called()
    state.set_project_file.assert_not_called()
    setup._hide_grid_progress.assert_called_once()
    setup.on_inversion_complete.assert_called_once()


@pytest.mark.parametrize("changed", ["event_root", "inversion_dir", "project_file"])
def test_delayed_inversion_completion_stays_with_original_project(tmp_path: Path, changed: str) -> None:
    state = SimpleNamespace(
        event_root=tmp_path, inversion_dir=tmp_path / "old", project_file=None,
        selected_stations={"XX.TEST.00"}, set_inversion_dir=Mock(), set_project_file=Mock(),
    )
    setup = SimpleNamespace(
        app_state=state, build_request=lambda: _request(tmp_path), _inversion_queue=None,
        _poll_inversion=Mock(), run_button=Mock(), after=Mock(), status_var=Mock(),
        _show_grid_progress=Mock(), _hide_grid_progress=Mock(),
        on_inversion_complete=Mock(),
    )
    with patch("pyfocal.gui.inversion_tab.Thread"):
        InversionSetupSubtab._run_inversion(setup)
    workspace = setup.after.call_args.args[2]
    setup._show_grid_progress.reset_mock()
    setattr(state, changed, tmp_path / "new")
    # A poll before the result arrives must preserve the ORIGINAL workspace.
    setup._inversion_queue.put(GridSearchProgress("Evaluating mechanisms", 12, 100))
    InversionSetupSubtab._poll_inversion(setup, workspace)
    assert setup.after.call_args.args[2] == workspace
    setup._show_grid_progress.assert_not_called()
    setup._inversion_queue.put(InversionResult("ok", "finished", output_file=tmp_path / "old" / "results.json"))
    InversionSetupSubtab._poll_inversion(setup, workspace)
    state.set_inversion_dir.assert_not_called()
    state.set_project_file.assert_not_called()
    setup.on_inversion_complete.assert_not_called()
    setup.run_button.state.assert_called_with(["!disabled"])


def test_grid_progress_updates_the_bar_without_consuming_the_run(tmp_path: Path) -> None:
    workspace = (tmp_path, tmp_path / "inversion", None)
    setup = SimpleNamespace(
        app_state=SimpleNamespace(event_root=workspace[0], inversion_dir=workspace[1], project_file=None),
        _inversion_queue=Queue(), _poll_inversion=Mock(), after=Mock(),
        grid_progress_bar=Mock(), grid_progress_label=Mock(), grid_progress_frame=Mock(),
    )
    setup._show_grid_progress = InversionSetupSubtab._show_grid_progress.__get__(setup)
    setup.grid_progress_bar.cget.return_value = "determinate"
    stage = "Evaluating mechanisms"
    setup._inversion_queue.put(GridSearchProgress(stage, 12, 100))
    setup._inversion_queue.put(GridSearchProgress(stage, 30, 100))

    InversionSetupSubtab._poll_inversion(setup, workspace)

    setup.grid_progress_bar.configure.assert_called_once_with(mode="determinate", maximum=100, value=30)
    setup.grid_progress_label.configure.assert_called_once_with(text=f"{stage} (30/100)")
    setup.grid_progress_frame.grid.assert_called_once()
    setup.after.assert_called_once_with(100, setup._poll_inversion, workspace)
    assert setup._inversion_queue is not None


@pytest.mark.parametrize("project_state", ["no_event", "no_windows", "empty_windows"])
def test_results_drop_previous_station_cards(tmp_path: Path, project_state: str) -> None:
    event = None if project_state == "no_event" else tmp_path
    directory = tmp_path / "inversion"
    if project_state == "empty_windows":
        (directory / "windows").mkdir(parents=True)
    stale_card = Mock()
    results = SimpleNamespace(
        app_state=SimpleNamespace(event_root=event, inversion_dir=directory),
        station_windows={"OLD": {"Pz": tmp_path / "old.sac"}}, status_var=Mock(),
        station_container=Mock(),
    )
    results._current_fit_source = lambda: InversionResultsSubtab._current_fit_source(results)
    results._clear_windowed_data = lambda: InversionResultsSubtab._clear_windowed_data(results)
    results.station_container.winfo_children.return_value = [stale_card]
    InversionResultsSubtab._load_windowed_data(results)
    stale_card.destroy.assert_called_once()
    assert results.station_windows == {}


def test_refreshing_waveforms_preserves_explicit_empty_selection() -> None:
    trace = Trace(data=np.ones(16))
    trace.stats.network = "XX"
    trace.stats.station = "TEST"
    trace.stats.location = "00"
    trace.stats.channel = "BHZ"
    selector = SimpleNamespace(
        source_stream=[trace],
        _build_filtered_stream=lambda: [trace],
        selected_stations=set(),
        station_check_vars={"XX.TEST.00": object()},
        _render_station_cards=Mock(),
        _refresh_selected_list=Mock(),
        app_state=SimpleNamespace(selected_stations=set()),
        status_var=Mock(),
    )

    WaveformSelectionSubtab._refresh_station_panels(selector)

    assert selector.selected_stations == set()
    assert selector.app_state.selected_stations == set()


@pytest.mark.parametrize("processing_failure", ["zero_traces", "exception"])
def test_failed_processing_preserves_entire_previous_download(tmp_path: Path, processing_failure: str) -> None:
    event = _request(tmp_path).event
    req = DownloadRequest(event=event, provider="fake", output_root=tmp_path)
    event_root = ensure_event_layout(tmp_path, event)
    write_event_metadata(event_root, event)
    raw = event_root / "waveforms" / "raw" / "waveforms.mseed"
    processed = event_root / "waveforms" / "processed" / "old.sac"
    metadata = event_root / "waveforms" / "processing.json"
    raw.write_text("old raw", encoding="ascii")
    processed.write_text("old processed", encoding="ascii")
    metadata.write_text('{"response_output": "VEL"}', encoding="ascii")
    downloader = WaveformDownloader()
    # A list-shaped inventory suffices for station enumeration; its writer
    # remains separate from the real ObsPy stream used for raw staging.
    class Inventory(list):
        def write(self, path: str, **kwargs: object) -> None:
            Path(path).write_text("new inventory", encoding="ascii")

    class Network(list):
        code = "XX"

    inventory = Inventory([Network([SimpleNamespace(code="TEST")])])
    client = Mock()
    client.get_waveforms.return_value = Stream([Trace(data=np.ones(16))])
    process = Mock(return_value=0) if processing_failure == "zero_traces" else Mock(side_effect=ValueError("response failed"))
    with (
        patch("obspy.clients.fdsn.Client", return_value=client),
        patch.object(downloader, "_get_station_inventory", return_value=inventory),
        patch.object(downloader, "_process_and_write_sac", process),
    ):
        if processing_failure == "exception":
            with pytest.raises(RuntimeError, match="prior waveform data were preserved"):
                downloader.download(req)
        else:
            _root, message = downloader.download(req)
            assert "left unchanged" in message

    assert raw.read_text() == "old raw"
    assert processed.read_text() == "old processed"
    assert json.loads(metadata.read_text())["response_output"] == "VEL"
    diagnostic = list((event_root / "waveforms").glob(".download-staging-*"))
    assert len(diagnostic) == 1
    assert (diagnostic[0] / "raw" / "waveforms.mseed").is_file()


def test_download_promotion_archives_stale_sac_and_preserves_user_notes(tmp_path: Path) -> None:
    waveforms = tmp_path / "waveforms"
    staging = waveforms / ".download-staging-test"
    for directory in (waveforms / "raw", waveforms / "processed", staging / "raw", staging / "processed"):
        directory.mkdir(parents=True, exist_ok=True)
    old_sac = waveforms / "processed" / "old.SAC"
    old_sac.write_text("old processed", encoding="ascii")
    old_raw = waveforms / "raw" / "waveforms.mseed"
    old_raw.write_text("old raw", encoding="ascii")
    note = waveforms / "processed" / "notes.txt"
    note.write_text("user note", encoding="ascii")
    (staging / "processed" / "new.sac").write_text("new processed", encoding="ascii")
    (staging / "raw" / "waveforms.mseed").write_text("new raw", encoding="ascii")

    archive = WaveformDownloader._promote_download(staging, waveforms)

    assert archive is not None
    assert (archive / "processed" / "old.SAC").read_text() == "old processed"
    assert (archive / "raw" / "waveforms.mseed").read_text() == "old raw"
    assert not old_sac.exists()
    assert (waveforms / "processed" / "new.sac").read_text() == "new processed"
    assert old_raw.read_text() == "new raw"
    assert note.read_text() == "user note"
    assert not staging.exists()


def test_download_promotion_rolls_back_if_product_move_fails(tmp_path: Path) -> None:
    waveforms = tmp_path / "waveforms"
    staging = waveforms / ".download-staging-test"
    for directory in (waveforms / "raw", waveforms / "processed", staging / "raw", staging / "processed"):
        directory.mkdir(parents=True, exist_ok=True)
    old = waveforms / "processed" / "old.sac"
    old.write_text("old processed", encoding="ascii")
    new = staging / "processed" / "new.sac"
    new.write_text("new processed", encoding="ascii")
    original_replace = Path.replace

    def failing_replace(path: Path, target: Path) -> Path:
        if path == new:
            raise OSError("simulated promotion failure")
        return original_replace(path, target)

    with patch.object(Path, "replace", failing_replace):
        with pytest.raises(OSError, match="simulated promotion failure"):
            WaveformDownloader._promote_download(staging, waveforms)

    assert old.read_text() == "old processed"
    assert new.read_text() == "new processed"


def test_failed_unit_conversion_never_returns_unconverted_samples() -> None:
    trace = Trace(data=np.arange(16, dtype=float))
    with patch.object(Trace, "differentiate", side_effect=ValueError("derivative failed")):
        with pytest.raises(ValueError, match="from DISP to VEL"):
            convert_stream_units(Stream([trace]), "DISP", "VEL")
    np.testing.assert_allclose(trace.data, np.arange(16, dtype=float))


def test_unit_conversion_updates_sac_unit_header_without_mutating_source() -> None:
    trace = Trace(data=np.arange(16, dtype=float))
    trace.stats.sac = {"kuser0": "DISP"}

    converted = convert_trace_units(trace, "DISP", "VEL")

    assert converted.stats.sac.kuser0 == "VEL"
    assert trace.stats.sac.kuser0 == "DISP"


@pytest.mark.parametrize("payload", [[], {"response_output": "COUNTS"}])
def test_invalid_processing_units_are_not_silently_inverted_as_displacement(tmp_path: Path, payload: object) -> None:
    req = _request(tmp_path, windowing_mode="regional_full_waveform")
    waveforms = tmp_path / "waveforms"
    processed = waveforms / "processed"
    processed.mkdir(parents=True)
    Trace(data=np.ones(16)).write(str(processed / "data.sac"), format="SAC")
    (waveforms / "processing.json").write_text(json.dumps(payload), encoding="ascii")

    assert read_waveform_unit_from_event_root(tmp_path) is None
    summary = InversionEngine()._window_waveforms(req, tmp_path / "inversion")
    assert "must identify physical" in summary


def test_gui_taup_predictions_follow_selected_model_and_invalidate_cache() -> None:
    model_var = Mock()
    model_var.get.return_value = "iasp91"
    selector = SimpleNamespace(
        setup_tab=SimpleNamespace(velocity_model_var=model_var),
        _taup_model=None,
        _taup_model_name=None,
        _taup_cache={},
    )
    trace = Trace(data=np.ones(16))
    trace.stats.sac = {"evdp": 10.0, "gcarc": 20.0}

    def fake_model(model: str) -> object:
        time = 10.0 if model == "iasp91" else 20.0
        return SimpleNamespace(get_travel_times=lambda **kwargs: [SimpleNamespace(time=time)])

    with patch("obspy.taup.TauPyModel", side_effect=fake_model) as constructor:
        assert WaveformSelectionSubtab._predict_p_s_times(selector, trace) == (10.0, 10.0)
        model_var.get.return_value = "ak135"
        assert WaveformSelectionSubtab._predict_p_s_times(selector, trace) == (20.0, 20.0)
        assert constructor.call_count == 2
        assert selector._taup_model_name == "ak135"


def test_unimplemented_mcmc_does_not_replace_existing_artifacts(tmp_path: Path) -> None:
    inversion_dir = tmp_path / "inversion"
    inversion_dir.mkdir()
    results = inversion_dir / "results.json"
    results.write_text('{"status": "ok", "marker": "previous"}', encoding="ascii")
    engine = InversionEngine()
    req = _request(tmp_path)
    req.method = "bayesian_mcmc"

    with patch.object(engine, "_run_in_directory") as run:
        result = engine.run(req)

    assert result.status == "not_implemented"
    assert result.output_file is None
    run.assert_not_called()
    assert json.loads(results.read_text())["marker"] == "previous"
    assert not list(tmp_path.glob(".inversion.staging-*"))


def test_gui_refuses_to_invert_with_no_selected_stations(tmp_path: Path) -> None:
    setup = SimpleNamespace(
        build_request=lambda: _request(tmp_path),
        app_state=SimpleNamespace(selected_stations=set()),
        status_var=Mock(),
        _inversion_queue=None,
        inverter=Mock(),
    )
    with patch("pyfocal.gui.inversion_tab.messagebox.showinfo") as showinfo:
        InversionSetupSubtab._run_inversion(setup)

    assert "No stations selected" in setup.status_var.set.call_args.args[0]
    showinfo.assert_called_once()
    assert setup._inversion_queue is None
    setup.inverter.run.assert_not_called()


@pytest.mark.parametrize("units", [None, [], {}, "COUNTS"])
def test_project_rejects_invalid_units_as_project_error(tmp_path: Path, units: object) -> None:
    req = _request(tmp_path)
    (tmp_path / "metadata").mkdir()
    write_event_metadata(tmp_path, req.event)
    project_file = tmp_path / "project.pyfocal.json"
    save_project(project_file, event_root=tmp_path)
    payload = json.loads(project_file.read_text())
    payload["data_selection"]["waveform_units"] = units
    project_file.write_text(json.dumps(payload), encoding="ascii")

    with pytest.raises(ProjectError, match="waveform_units"):
        load_project(project_file)


class _FullRankBasisSolver(_BasisSolver):
    def design_matrix(self, greens: object, phase: str, observed: Trace, *args: object) -> np.ndarray:
        return np.tile(np.eye(6), (int(np.ceil(observed.stats.npts / 6)), 1))[:observed.stats.npts]


@pytest.mark.parametrize("phase", ["Pz", "Pr"])
@pytest.mark.parametrize("mode", ["shared_waveform_xcorr", None])
def test_direct_inversion_rejects_requested_shared_p_alignment(tmp_path: Path, phase: str, mode: str | None) -> None:
    options = {"p_time_alignment": mode} if mode is not None else {}
    req = _request(
        tmp_path,
        windowing_mode="regional_full_waveform",
        regional_include_p="true",
        **options,
    )
    inversion_dir = tmp_path / "inversion"
    _write_window(inversion_dir, req, np.ones(18), phase=phase)
    solver = _FullRankBasisSolver()
    solver.get_greens_function = Mock()

    with pytest.raises(GridSearchError, match="phase_pick_anchored.*none"):
        InversionEngine()._run_direct_least_squares(req, inversion_dir, forward_solver_override=solver)

    solver.get_greens_function.assert_not_called()


@pytest.mark.parametrize("mode", ["none", "phase_pick_anchored"])
def test_direct_inversion_keeps_supported_p_alignment_modes(tmp_path: Path, mode: str) -> None:
    req = _request(tmp_path, p_time_alignment=mode)
    inversion_dir = tmp_path / "inversion"
    moment = np.arange(1.0, 7.0)
    _write_window(inversion_dir, req, np.tile(moment, 3), phase="Pz")
    index_path = inversion_dir / "window_index.json"
    index = json.loads(index_path.read_text())
    index["XX.TEST.00"]["meta"]["Pz"] = {"anchor_shift_s": 0.0}
    index_path.write_text(json.dumps(index), encoding="ascii")

    result = InversionEngine()._run_direct_least_squares(
        req, inversion_dir, forward_solver_override=_FullRankBasisSolver()
    )

    assert result["waveform_count"] == 1
    assert result["solution"]["variance_reduction"] > 0.999999
    assert result["p_time_alignment"]["mode"] == mode


def test_direct_inversion_allows_fixed_appraisal_shifts_with_shared_p_setting(tmp_path: Path) -> None:
    req = _request(tmp_path, p_time_alignment="shared_waveform_xcorr")
    inversion_dir = tmp_path / "inversion"
    _write_window(inversion_dir, req, np.tile(np.arange(1.0, 7.0), 3), phase="Pz")

    result = InversionEngine().run_aligned_full_moment_tensor(
        req,
        inversion_dir,
        window_shifts={("XX.TEST.00", "Pz"): 0.0},
        selected_windows={("XX.TEST.00", "Pz")},
        forward_solver=_FullRankBasisSolver(),
    )

    assert result["solution"]["variance_reduction"] > 0.999999
    assert result["p_time_alignment"]["mode"] == "fixed_appraisal_window_shifts"


@pytest.mark.parametrize("has_excluded_p", [False, True])
def test_direct_inversion_does_not_reject_shared_p_setting_without_included_p(tmp_path: Path, has_excluded_p: bool) -> None:
    req = _request(
        tmp_path,
        windowing_mode="regional_full_waveform",
        regional_include_p="true",
        direct_max_time_shift_s="0.1",
    )
    inversion_dir = tmp_path / "inversion"
    _write_window(inversion_dir, req, np.tile(np.arange(1.0, 7.0), 3))
    index_path = inversion_dir / "window_index.json"
    index = json.loads(index_path.read_text())
    if has_excluded_p:
        # A saved P path must not activate a mode for a deselected channel.
        index["XX.TEST.00"]["Pz"] = index["XX.TEST.00"]["Regional_z"]
        index_path.write_text(json.dumps(index), encoding="ascii")

    result = InversionEngine()._run_direct_least_squares(
        req,
        inversion_dir,
        selected_windows={("XX.TEST.00", "Regional_z")},
        forward_solver_override=_FullRankBasisSolver(),
    )

    assert result["waveform_count"] == 1
    assert result["solution"]["variance_reduction"] > 0.999999
    assert result["p_time_alignment"]["mode"] == "none"


def test_response_prefilter_preserves_1_to_3_hz_passband_at_100_hz_sampling() -> None:
    from obspy.signal.invsim import cosine_sac_taper

    trace = Trace(data=np.zeros(16))
    trace.stats.sampling_rate = 100.0
    corners = WaveformDownloader()._response_prefilt(trace)

    np.testing.assert_allclose(corners, [0.001, 0.002, 45.0, 49.0])
    frequencies = np.asarray([1.0, 2.0, 3.0])
    np.testing.assert_allclose(cosine_sac_taper(frequencies, flimit=corners), 1.0)


@pytest.mark.parametrize("delta", [0.01, 0.5, 100.0])
def test_response_prefilter_corners_are_ascending_at_low_and_high_rates(delta: float) -> None:
    trace = SimpleNamespace(stats=SimpleNamespace(delta=delta))
    corners = WaveformDownloader()._response_prefilt(trace)
    nyquist = 0.5 / delta

    assert 0.0 < corners[0] < corners[1] < corners[2] < corners[3] < nyquist
    np.testing.assert_allclose(corners[:2], [0.001, 0.002])
    np.testing.assert_allclose(corners[2:], [0.90 * nyquist, 0.98 * nyquist])


@pytest.mark.parametrize("delta", [0.0, -1.0, np.nan, np.inf, None, "invalid"])
def test_response_prefilter_rejects_invalid_sample_intervals(delta: object) -> None:
    trace = SimpleNamespace(stats=SimpleNamespace(delta=delta))
    with pytest.raises(ValueError, match="finite, positive sample interval"):
        WaveformDownloader()._response_prefilt(trace)


def test_response_prefilter_rejects_nyquist_below_fixed_low_corners() -> None:
    trace = SimpleNamespace(stats=SimpleNamespace(delta=1000.0))
    with pytest.raises(ValueError, match="strictly ascending.*0.001/0.002"):
        WaveformDownloader()._response_prefilt(trace)


def _download_trace(station: str, start_offset_s: float = 0.0) -> Trace:
    trace = Trace(data=np.sin(np.arange(32, dtype=float) / 3.0))
    trace.stats.network = "XX"
    trace.stats.station = station
    trace.stats.location = "00"
    trace.stats.channel = "BHZ"
    trace.stats.starttime = UTCDateTime(2024, 1, 1) + start_offset_s
    trace.stats.delta = 0.01
    return trace


@pytest.mark.parametrize("issue", ["gap", "conflicting_overlap"])
def test_download_skips_unusable_channels_before_response_removal_and_records_qc(tmp_path: Path, issue: str) -> None:
    first = _download_trace("BAD")
    second = _download_trace("BAD", 10.0 if issue == "gap" else 0.16)
    second.data = second.data + 1.0
    stream = Stream([first, second, _download_trace("GOOD")])
    original_first = first.data.copy()
    downloader = WaveformDownloader(logger=Mock())
    req = DownloadRequest(event=_request(tmp_path).event, provider="fake", output_root=tmp_path)
    processed = tmp_path / "waveforms" / "processed"

    with (
        patch.object(Trace, "remove_response", autospec=True, return_value=None) as remove_response,
        patch.object(Stream, "rotate", return_value=None),
        patch.object(downloader, "_get_trace_coordinates", return_value={"latitude": 1.0, "longitude": 2.0}),
    ):
        written = downloader._process_and_write_sac(stream, object(), req, processed)

    assert written == 1
    assert remove_response.call_count == 1
    assert remove_response.call_args.args[0].stats.station == "GOOD"
    assert [path.name for path in processed.glob("*.sac")] == ["XX.GOOD.00.BHZ.sac"]
    metadata = json.loads((processed.parent / "processing.json").read_text())
    qc = metadata["gap_qc"]
    assert qc["skipped_channel_count"] == 1
    rejected = qc["skipped_channels"][0]
    assert rejected["trace_id"] == "XX.BAD.00.BHZ"
    assert rejected["masked_sample_count"] > 0
    assert any("raw data were retained" in call.args[0] for call in downloader.logger.log.call_args_list)
    assert len(stream) == 3
    np.testing.assert_array_equal(first.data, original_first)


def test_all_gapped_download_channels_leave_diagnostic_qc_without_sac(tmp_path: Path) -> None:
    stream = Stream([_download_trace("BAD"), _download_trace("BAD", 10.0)])
    downloader = WaveformDownloader()
    req = DownloadRequest(event=_request(tmp_path).event, provider="fake", output_root=tmp_path)
    processed = tmp_path / "waveforms" / "processed"
    with patch.object(Trace, "remove_response") as remove_response:
        written = downloader._process_and_write_sac(stream, object(), req, processed)

    assert written == 0
    remove_response.assert_not_called()
    assert not list(processed.glob("*.sac"))
    metadata = json.loads((processed.parent / "processing.json").read_text())
    assert metadata["gap_qc"]["skipped_channel_count"] == 1
    assert metadata["gap_qc"]["skipped_channels"][0]["missing_sample_count"] > 0


def test_download_merges_adjacent_contiguous_segments_without_inventing_samples(tmp_path: Path) -> None:
    stream = Stream([_download_trace("GOOD"), _download_trace("GOOD", 0.32)])
    downloader = WaveformDownloader()
    req = DownloadRequest(event=_request(tmp_path).event, provider="fake", output_root=tmp_path)
    processed = tmp_path / "waveforms" / "processed"
    with (
        patch.object(Trace, "remove_response", autospec=True, return_value=None) as remove_response,
        patch.object(Stream, "rotate", return_value=None),
        patch.object(downloader, "_get_trace_coordinates", return_value={"latitude": 1.0, "longitude": 2.0}),
    ):
        written = downloader._process_and_write_sac(stream, object(), req, processed)

    assert written == 1
    assert remove_response.call_count == 1
    assert remove_response.call_args.args[0].stats.npts == 64
    assert not np.ma.is_masked(remove_response.call_args.args[0].data)
    metadata = json.loads((processed.parent / "processing.json").read_text())
    assert metadata["gap_qc"]["skipped_channels"] == []


@pytest.mark.parametrize("start_microsecond,origin_microsecond", [(0, 0), (123456, 987654), (999999, 1)])
def test_processed_sac_roundtrip_preserves_origin_and_pre_origin_start(
    tmp_path: Path, start_microsecond: int, origin_microsecond: int,
) -> None:
    from obspy import read
    from obspy.io.sac import SACTrace

    origin = UTCDateTime(2024, 1, 1, 0, 0, 12, origin_microsecond)
    start = UTCDateTime(2023, 12, 31, 23, 59, 32, start_microsecond)
    event = _request(tmp_path).event
    event.origin_time = origin.datetime.replace(tzinfo=timezone.utc)
    req = DownloadRequest(event=event, provider="fake", output_root=tmp_path)
    trace = _download_trace("GOOD")
    trace.stats.starttime = start
    original_data = trace.data.copy()
    downloader = WaveformDownloader()
    processed = tmp_path / "waveforms" / "processed"

    with (
        patch.object(Trace, "remove_response", autospec=True, return_value=None),
        patch.object(Stream, "rotate", return_value=None),
        patch.object(downloader, "_get_trace_coordinates", return_value={"latitude": 1.0, "longitude": 2.0}),
    ):
        written = downloader._process_and_write_sac(Stream([trace]), object(), req, processed)

    assert written == 1
    path = processed / "XX.GOOD.00.BHZ.sac"
    loaded = read(str(path))[0]
    sac = SACTrace.read(str(path))
    expected_reference = UTCDateTime(start.datetime.replace(microsecond=(start_microsecond // 1000) * 1000))
    assert sac.reftime == expected_reference
    assert sac.b == pytest.approx(start_microsecond % 1000 * 1e-6, abs=1e-10)
    assert abs(loaded.stats.starttime - start) <= 1e-6
    # Relative SAC times are float32; the reconstructed origin is limited by o's ULP.
    origin_offset = origin - expected_reference
    origin_tolerance = abs(float(np.spacing(np.float32(origin_offset)))) / 2 + 1e-6
    assert sac.o == pytest.approx(origin_offset, abs=origin_tolerance, rel=0)
    assert abs(sac.reftime + sac.o - origin) <= origin_tolerance
    assert abs(loaded.stats.starttime + float(loaded.stats.sac.o - loaded.stats.sac.b) - origin) <= origin_tolerance
    assert loaded.stats.npts == trace.stats.npts
    assert loaded.stats.delta == pytest.approx(trace.stats.delta)
    assert trace.stats.starttime == start
    np.testing.assert_array_equal(trace.data, original_data)
