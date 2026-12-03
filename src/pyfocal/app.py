from __future__ import annotations


def main() -> None:
    try:
        import tkinter as tk
        from pathlib import Path
        from tkinter import filedialog, messagebox, ttk
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Tkinter is required for the PyFocal GUI. "
            "Install a Python build with Tk support (python3-tk on Linux)."
        ) from exc

    from pyfocal.gui.download_tab import DataDownloadTab
    from pyfocal.gui.event_tab import EventSelectionTab
    from pyfocal.gui.inversion_tab import (
        DataSelectionTab,
        InversionResultsTab,
        InversionTab,
    )
    from pyfocal.gui.log_tab import LogTab
    from pyfocal.gui.state import AppState
    from pyfocal.services import (
        DEFAULT_PROJECT_FILENAME,
        InversionEngine,
        ProjectError,
        USGSCatalogClient,
        WaveformDownloader,
        load_project,
        save_project,
    )
    from pyfocal.utils import AppLogger, read_event_metadata

    class PyFocalApp(tk.Tk):
        def __init__(self) -> None:
            super().__init__()
            self.title("PyFocal")
            self.geometry("1280x820")

            logger = AppLogger()
            app_state = AppState(logger=logger)
            catalog = USGSCatalogClient()
            downloader = WaveformDownloader(logger=logger)
            inverter = InversionEngine()

            workspace = ttk.Frame(self, padding=(8, 6))
            workspace.pack(fill=tk.X)
            ttk.Label(workspace, text="Current Event").pack(side=tk.LEFT)
            self.event_root_var = tk.StringVar(value="")
            ttk.Entry(
                workspace,
                textvariable=self.event_root_var,
                state="readonly",
                width=100,
            ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
            ttk.Button(
                workspace,
                text="Browse Existing Event",
                command=lambda: self._browse_event_root(app_state),
            ).pack(side=tk.LEFT)
            ttk.Button(
                workspace,
                text="Open Project",
                command=lambda: self._open_project(app_state),
            ).pack(side=tk.LEFT, padx=(6, 0))
            ttk.Button(
                workspace,
                text="Save Project As",
                command=lambda: self._save_project_as(app_state),
            ).pack(side=tk.LEFT, padx=(6, 0))
            app_state.subscribe_event_root(self._show_event_root)

            self.project_var = tk.StringVar(value="No project loaded")
            ttk.Label(
                self,
                textvariable=self.project_var,
                padding=(10, 0, 10, 4),
            ).pack(fill=tk.X)

            self.notebook = ttk.Notebook(self)
            self.notebook.pack(fill=tk.BOTH, expand=True)

            self.event_tab = EventSelectionTab(self.notebook, app_state, catalog)
            self.download_tab = DataDownloadTab(
                self.notebook,
                app_state,
                downloader,
            )
            self.inversion_tab = InversionTab(
                self.notebook,
                app_state,
                inverter,
            )
            self.selection_tab = DataSelectionTab(
                self.notebook,
                app_state,
                self.inversion_tab.setup_tab,
            )
            self.results_tab = InversionResultsTab(
                self.notebook,
                app_state,
                self.inversion_tab.setup_tab,
                inverter,
            )
            self.inversion_tab.setup_tab.on_inversion_complete = (
                lambda: self._on_inversion_complete(app_state)
            )
            self.log_tab = LogTab(self.notebook, logger)

            self.notebook.add(self.event_tab, text="1) Event Selection")
            self.notebook.add(self.download_tab, text="2) Data Download")
            self.notebook.add(self.selection_tab, text="3) Select Data")
            self.notebook.add(self.inversion_tab, text="4) Inversion")
            self.notebook.add(self.results_tab, text="5) Inversion Results")
            self.notebook.add(self.log_tab, text="6) Logs")
            self.notebook.bind(
                "<<NotebookTabChanged>>",
                lambda _: self._activate_tab(
                    self.notebook,
                    self.selection_tab,
                    self.results_tab,
                ),
            )

        def _show_event_root(self, root: Path | None) -> None:
            self.event_root_var.set(str(root) if root is not None else "No event selected")

        def _browse_event_root(self, app_state: AppState) -> None:
            selected = filedialog.askdirectory(
                title="Select a PyFocal event directory",
                initialdir=(
                    str(app_state.event_root.parent)
                    if app_state.event_root is not None
                    else str(app_state.project_root)
                ),
            )
            if not selected:
                return
            root = Path(selected).expanduser().resolve()
            event = read_event_metadata(root)
            if event is None:
                messagebox.showerror(
                    "Invalid event directory",
                    "Expected readable metadata/event.json in the selected directory.",
                )
                return
            app_state.selected_event = event
            app_state.selected_stations.clear()
            app_state.set_project_file(None)
            app_state.set_event_root(root)
            self.project_var.set("No project loaded")
            if self.notebook.select() == str(self.results_tab):
                self.results_tab.load_saved_results()

        def _open_project(self, app_state: AppState) -> None:
            selected = filedialog.askopenfilename(
                title="Open a PyFocal project",
                initialdir=(
                    str(app_state.project_file.parent)
                    if app_state.project_file is not None
                    else str(app_state.inversion_dir or app_state.project_root)
                ),
            )
            if not selected:
                return
            try:
                project = load_project(Path(selected))
            except ProjectError as exc:
                messagebox.showerror("Invalid PyFocal project", str(exc))
                return
            event = read_event_metadata(project.event_root)
            if event is None:
                messagebox.showerror(
                    "Invalid PyFocal project",
                    "The project event metadata could not be loaded.",
                )
                return

            app_state.selected_event = event
            app_state.set_event_root(project.event_root)
            app_state.set_inversion_dir(project.inversion_dir)
            app_state.waveform_units = project.waveform_units
            app_state.set_project_file(project.path)
            self.event_tab.show_loaded_event(event)
            self.inversion_tab.setup_tab.load_saved_config(
                app_state.inversion_dir
            )
            app_state.selected_stations = set(project.selected_stations)
            self.inversion_tab.setup_tab.waveform_units_var.set(
                project.waveform_units
            )
            self.selection_tab.load_project()
            self.results_tab.load_saved_results()
            self.project_var.set(
                f"Project: {project.name} | "
                f"Inversion: {app_state.inversion_dir or 'not configured'} | "
                f"File: {project.path}"
            )
            self.notebook.select(self.results_tab)

        def _save_project_as(self, app_state: AppState) -> None:
            if app_state.event_root is None:
                messagebox.showinfo(
                    "No event",
                    "Select or browse an event before saving a project.",
                )
                return
            default_path = (
                app_state.project_file
                or (
                    (app_state.inversion_dir or app_state.event_root)
                    / DEFAULT_PROJECT_FILENAME
                )
            )
            selected = filedialog.asksaveasfilename(
                title="Save PyFocal project",
                initialdir=str(default_path.parent),
                initialfile=default_path.name,
                defaultextension=".pyfocal.json",
            )
            if not selected:
                return
            try:
                project = save_project(
                    Path(selected),
                    event_root=app_state.event_root,
                    inversion_dir=(
                        app_state.inversion_dir
                        if app_state.inversion_dir is not None
                        and app_state.inversion_dir.is_dir()
                        else None
                    ),
                    selected_stations=app_state.selected_stations,
                    waveform_units=app_state.waveform_units,
                    name=(
                        f"{app_state.selected_event.event_id} "
                        f"{(app_state.inversion_dir or Path('inversion')).name}"
                        if app_state.selected_event is not None
                        else "PyFocal project"
                    ),
                )
            except ProjectError as exc:
                messagebox.showerror("Could not save project", str(exc))
                return
            app_state.set_project_file(project.path)
            self.project_var.set(
                f"Project: {project.name} | File: {project.path}"
            )

        def _on_inversion_complete(self, app_state: AppState) -> None:
            self.results_tab.load_saved_results()
            inversion_dir = app_state.inversion_dir
            if inversion_dir is None:
                return
            project_path = inversion_dir / DEFAULT_PROJECT_FILENAME
            if project_path.is_file():
                app_state.set_project_file(project_path)
                self.project_var.set(
                    f"Project: {app_state.selected_event.event_id if app_state.selected_event else 'PyFocal'} "
                    f"| Inversion: {inversion_dir} | File: {project_path}"
                )

        def _activate_tab(
            self,
            notebook: ttk.Notebook,
            selection_tab: DataSelectionTab,
            results_tab: InversionResultsTab,
        ) -> None:
            current = notebook.select()
            if current == str(selection_tab):
                selection_tab.activate()
            elif current == str(results_tab):
                results_tab.load_saved_results()

    app = PyFocalApp()
    app.mainloop()


if __name__ == "__main__":
    main()
