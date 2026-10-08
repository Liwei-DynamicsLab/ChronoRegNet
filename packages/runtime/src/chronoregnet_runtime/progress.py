"""Terminal progress reporting for the circadian-model production workflow.

The reporter deliberately uses only the Python standard library.  It provides
human-readable ``Step x/5`` messages in an interactive terminal and leaves a
machine-readable, atomically updated status record for long-running jobs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


PROGRESS_MODES = ("auto", "bar", "log", "quiet")


@dataclass
class _ProgressState:
    schema_version: str
    status: str
    updated_at: str
    device: str
    step: int
    step_total: int
    step_label: str
    completed: int | None
    total: int | None
    percent: float | None
    elapsed_seconds: float
    eta_seconds: float | None
    message: str


def add_progress_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the standardized non-algorithmic progress CLI arguments."""
    parser.add_argument(
        "--progress-mode",
        choices=PROGRESS_MODES,
        default="auto",
        help="Terminal progress display: auto, bar, log, or quiet (default: auto).",
    )
    parser.add_argument(
        "--progress-dir",
        type=Path,
        default=None,
        help="Directory for progress_status.json and progress_events.jsonl; defaults to <output>/progress.",
    )


class ProgressReporter:
    """Render one current step and persist a concise progress status record."""

    def __init__(
        self,
        progress_dir: Path,
        *,
        device: str,
        mode: str = "auto",
        step_total: int = 5,
    ) -> None:
        if mode not in PROGRESS_MODES:
            raise ValueError(f"Unsupported progress mode: {mode}")
        if step_total < 1:
            raise ValueError("step_total must be at least 1")
        self.progress_dir = Path(progress_dir)
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.progress_dir / "progress_status.json"
        self.events_path = self.progress_dir / "progress_events.jsonl"
        self.device = device
        self.mode = "bar" if mode == "auto" and sys.stdout.isatty() else ("log" if mode == "auto" else mode)
        self.step_total = step_total
        self._step_started = time.monotonic()
        self._last_rendered_percent: int | None = None
        self._last_line_was_bar = False
        self._state = _ProgressState(
            schema_version="1.0",
            status="initialized",
            updated_at=self._timestamp(),
            device=device,
            step=0,
            step_total=step_total,
            step_label="",
            completed=None,
            total=None,
            percent=None,
            elapsed_seconds=0.0,
            eta_seconds=None,
            message="Progress reporting initialized",
        )
        self._write_status()

    @staticmethod
    def _timestamp() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    @staticmethod
    def _format_duration(seconds: float | None) -> str:
        if seconds is None or seconds < 0:
            return "unknown"
        total = int(round(seconds))
        hours, remainder = divmod(total, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def _write_status(self) -> None:
        temporary = self.status_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(asdict(self._state), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, self.status_path)

    def _event(self, event: str) -> None:
        payload: dict[str, Any] = {"event": event, **asdict(self._state)}
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _line(self) -> str:
        state = self._state
        line = f"Step {state.step}/{state.step_total}: {state.step_label}"
        if state.completed is not None and state.total is not None:
            line += f" | {state.completed:,}/{state.total:,}"
        if state.percent is not None:
            line += f" ({state.percent:.1f}%)"
        line += f" | elapsed {self._format_duration(state.elapsed_seconds)}"
        if state.eta_seconds is not None:
            line += f" | ETA {self._format_duration(state.eta_seconds)}"
        if state.message:
            line += f" | {state.message}"
        return line

    def _render(self, *, force: bool = False) -> None:
        if self.mode == "quiet":
            return
        percent = None if self._state.percent is None else int(self._state.percent)
        if self.mode == "log" and not force:
            if percent is not None and percent >= 100:
                return
            if percent is not None and self._last_rendered_percent is not None:
                if percent < self._last_rendered_percent + 5 and percent < 100:
                    return
        line = self._line()
        if self.mode == "bar":
            if self._state.percent is None:
                display = line
            else:
                width = 24
                filled = min(width, max(0, round(width * self._state.percent / 100)))
                display = f"[{('=' * filled).ljust(width, '-')}] {line}"
            sys.stdout.write("\r" + display[:240].ljust(240))
            sys.stdout.flush()
            self._last_line_was_bar = True
        else:
            print(line, flush=True)
            self._last_line_was_bar = False
        self._last_rendered_percent = percent

    def start_step(self, step: int, label: str, *, total: int | None = None, message: str = "") -> None:
        if not 1 <= step <= self.step_total:
            raise ValueError(f"step must be in [1, {self.step_total}]")
        self._step_started = time.monotonic()
        self._last_rendered_percent = None
        self._state = _ProgressState(
            schema_version="1.0",
            status="running",
            updated_at=self._timestamp(),
            device=self.device,
            step=step,
            step_total=self.step_total,
            step_label=label,
            completed=0 if total is not None else None,
            total=total,
            percent=0.0 if total is not None else None,
            elapsed_seconds=0.0,
            eta_seconds=None,
            message=message,
        )
        self._write_status()
        self._event("step_started")
        self._render(force=True)

    def update(self, completed: int, *, total: int | None = None, message: str = "") -> None:
        if self._state.status != "running":
            raise RuntimeError("start_step must be called before update")
        if total is not None:
            self._state.total = total
        if self._state.total is not None and self._state.total < 1:
            raise ValueError("total must be at least 1")
        elapsed = time.monotonic() - self._step_started
        percent = None
        eta = None
        if self._state.total is not None:
            percent = min(100.0, 100.0 * completed / self._state.total)
            if completed > 0:
                eta = elapsed * (self._state.total - completed) / completed
        self._state.completed = completed
        self._state.percent = percent
        self._state.eta_seconds = eta
        self._state.elapsed_seconds = elapsed
        self._state.updated_at = self._timestamp()
        if message:
            self._state.message = message
        self._write_status()
        self._render()

    def complete_step(self, message: str = "completed") -> None:
        if self._state.status != "running":
            return
        if self._state.total is not None:
            if self._state.completed == self._state.total:
                self._state.message = message
                self._state.elapsed_seconds = time.monotonic() - self._step_started
                self._state.eta_seconds = 0.0
                self._state.updated_at = self._timestamp()
                self._write_status()
                if self.mode == "bar":
                    self._render(force=True)
            else:
                self.update(self._state.total, message=message)
        else:
            self._state.message = message
            self._state.elapsed_seconds = time.monotonic() - self._step_started
            self._state.updated_at = self._timestamp()
            self._write_status()
        self._event("step_completed")
        self._render(force=True)
        if self._last_line_was_bar:
            print()
            self._last_line_was_bar = False

    def complete(self, message: str = "run completed") -> None:
        self._state.status = "completed"
        self._state.message = message
        self._state.updated_at = self._timestamp()
        self._write_status()
        self._event("run_completed")
        self._render(force=True)
        if self._last_line_was_bar:
            print()
            self._last_line_was_bar = False

    def fail(self, error: BaseException) -> None:
        self._state.status = "failed"
        self._state.message = f"{type(error).__name__}: {error}"
        self._state.updated_at = self._timestamp()
        self._write_status()
        self._event("run_failed")
        self._render(force=True)
        if self._last_line_was_bar:
            print()
            self._last_line_was_bar = False


def build_reporter(
    args: argparse.Namespace,
    output_dir: Path,
    *,
    device: str,
    step_total: int = 5,
) -> ProgressReporter:
    """Build a reporter from standardized CLI arguments and an output location."""
    progress_dir = getattr(args, "progress_dir", None) or (Path(output_dir) / "progress")
    return ProgressReporter(
        progress_dir,
        device=device,
        mode=getattr(args, "progress_mode", "auto"),
        step_total=step_total,
    )
