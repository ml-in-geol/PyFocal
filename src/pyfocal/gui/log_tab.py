from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from pyfocal.utils.logger import AppLogger


class LogTab(ttk.Frame):
    def __init__(self, master: tk.Misc, logger: AppLogger) -> None:
        super().__init__(master)
        self.logger = logger

        toolbar = ttk.Frame(self)
        toolbar.pack(fill=tk.X, padx=8, pady=6)
        ttk.Button(toolbar, text="Clear", command=self._clear).pack(side=tk.LEFT)

        self.text = tk.Text(self, wrap=tk.WORD, height=25)
        self.text.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
        self.text.configure(state=tk.DISABLED)

        self._displayed = 0
        self._refresh()

    def _refresh(self) -> None:
        # Downloads also write to the log from a worker. Only Tk's event
        # loop may update the text widget.
        lines = self.logger.messages[self._displayed:]
        if lines:
            self.text.configure(state=tk.NORMAL)
            self.text.insert(tk.END, "\n".join(lines) + "\n")
            self.text.see(tk.END)
            self.text.configure(state=tk.DISABLED)
            self._displayed += len(lines)
        self.after(150, self._refresh)

    def _clear(self) -> None:
        self.logger.messages.clear()
        self._displayed = 0
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.configure(state=tk.DISABLED)
