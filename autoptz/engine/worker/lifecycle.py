"""Thread-safe lifecycle and subsystem-health contracts for camera workers."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import StrEnum


class WorkerState(StrEnum):
    """Observable lifecycle states for a camera worker."""

    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass(frozen=True)
class SubsystemHealth:
    """Latest progress/error snapshot for one worker subsystem."""

    name: str
    alive: bool
    last_progress_t: float = 0.0
    last_error: str = ""


class LifecycleState:
    """Small synchronized state holder shared by worker lifecycle paths."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = WorkerState.STOPPED
        self._changed_t = time.monotonic()
        self._error = ""
        self._shutdown_outcome = ""

    def transition(
        self,
        state: WorkerState,
        *,
        error: str = "",
        shutdown_outcome: str | None = None,
    ) -> None:
        with self._lock:
            self._state = state
            self._changed_t = time.monotonic()
            self._error = str(error or "")
            if shutdown_outcome is not None:
                self._shutdown_outcome = str(shutdown_outcome)

    def snapshot(self) -> tuple[WorkerState, float, str, str]:
        with self._lock:
            return self._state, self._changed_t, self._error, self._shutdown_outcome
