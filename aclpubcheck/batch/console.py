"""Line-based progress for terminals, pipes and log files."""

from __future__ import annotations

import sys
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr
from typing import TextIO

from .model import (
    Event,
    PaperChanged,
    PaperResult,
    RunFinished,
    RunStarted,
    StageChanged,
    Status,
    printable,
)


def status_counts(results: tuple[PaperResult, ...]) -> str:
    counts = Counter(result.status for result in results)
    return ", ".join(f"{counts[status]} {status.value}" for status in Status if counts[status])


def print_diagnostic(line: str, stream: TextIO | None) -> None:
    """Best-effort diagnostics: unavailable streams must not interrupt batch work."""
    if stream is None:  # print(file=None) would redirect diagnostics to stdout
        return
    try:
        print(printable(line), file=stream, flush=True)
    except (OSError, ValueError):  # closed, unwritable, or lost during the run
        pass


class _DiagnosticStream:
    """Non-owning stderr proxy; also protects flushes made by multiprocessing."""

    def __init__(self, stream: TextIO | None) -> None:
        self._stream = stream

    def write(self, text: str) -> int:
        if self._stream is not None:
            try:
                return self._stream.write(text)
            except (OSError, ValueError):
                pass
        return len(text)

    def flush(self) -> None:
        if self._stream is not None:
            try:
                self._stream.flush()
            except (OSError, ValueError):
                pass

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


@contextmanager
def diagnostic_stderr() -> Iterator[None]:
    """Protect plain CLI work until its workers stop, then restore the caller's stream.

    POSIX multiprocessing flushes sys.stderr when starting each worker, outside our
    diagnostic prints. Keep those flushes safe even if a pipe fails during the run.
    This scope neither opens nor closes streams, and restores stderr on errors too.
    """
    with redirect_stderr(_DiagnosticStream(sys.stderr)):
        yield


class ConsoleSink:
    """Prints one line per stage and per finished paper, with progress and a rough ETA."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream or sys.stderr
        self._total = 0
        self._done = 0
        self._started = time.monotonic()

    def _print(self, line: str) -> None:
        print_diagnostic(line, self._stream)

    def __call__(self, event: Event) -> None:
        if isinstance(event, StageChanged):
            self._print(f"== {event.stage}" + (f": {event.detail}" if event.detail else ""))
        elif isinstance(event, RunStarted):
            self._total, self._done = len(event.results), 0
            self._started = time.monotonic()
            self._print(f"== checking {self._total} papers")
        elif isinstance(event, PaperChanged) and event.result.status.terminal:
            self._done += 1
            # papers cancelled together are counted in the final line instead
            if event.result.status is not Status.CANCELLED:
                self._print(self._line(event.result))
        elif isinstance(event, RunFinished):
            elapsed = time.monotonic() - self._started
            verb = "cancelled after" if event.cancelled else "finished in"
            self._print(f"== {verb} {elapsed:.1f}s: {status_counts(event.results)}")

    def _line(self, result: PaperResult) -> str:
        elapsed = time.monotonic() - self._started
        eta = elapsed / self._done * (self._total - self._done)
        width = len(str(self._total))
        duration = f"{result.duration:.1f}s" if result.duration is not None else "-"
        problems = "; ".join(dict.fromkeys(f.category for f in result.errors)) or result.message
        return (
            f"[{self._done:>{width}}/{self._total}] {result.record.paper_id} {result.status.value} "
            f"({duration}, eta {eta:.0f}s)" + (f" {problems}" if problems else "")
        )
