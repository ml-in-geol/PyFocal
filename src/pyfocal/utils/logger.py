from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable


@dataclass
class AppLogger:
    messages: list[str] = field(default_factory=list)
    _subscribers: list[Callable[[str], None]] = field(default_factory=list)

    def subscribe(self, callback: Callable[[str], None]) -> None:
        self._subscribers.append(callback)

    def log(self, message: str) -> None:
        line = f"[{datetime.utcnow().strftime('%H:%M:%S')} UTC] {message}"
        self.messages.append(line)
        for cb in self._subscribers:
            cb(line)
