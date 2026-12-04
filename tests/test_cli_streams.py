"""Exercise real CLI processes: only the parent manages the child's stderr pipe."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import unittest

from batch_fixtures import entry
from pdf_fixtures import REFERENCES, TEXT, write_pages
from test_batch_cli import FIRST_PROGRESS, read_rows, write_manifest, write_single

SOURCE = Path(__file__).resolve().parents[1]
ENTRYPOINTS = {
    "module": [sys.executable, "-B", "-m", "aclpubcheck"],
    "installed": [str(Path(sysconfig.get_path("scripts")) / ("aclpubcheck.exe" if os.name == "nt" else "aclpubcheck"))],
}


class ActualCliStreamsTest(unittest.TestCase):
    def run_cli(self, entrypoint, root, mode, *, extra=(), cancel=None):
        """No child wrapper or Python stream substitution, including at interpreter exit."""
        output = root / "out"
        command = [*ENTRYPOINTS[entrypoint], "--papers-yml", str(root / "papers.yml"),
                   "--tui", "-o", str(output), "--num_workers", "1", *extra]
        reader = writer = None
        progress = threading.Event()
        progress_thread = None
        if mode != "healthy":
            read_fd, writer = os.pipe()
            if mode == "broken":
                os.close(read_fd)
            else:
                reader = os.fdopen(read_fd, "rb", buffering=0)
        process = None
        try:
            process = subprocess.Popen(
                command, cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=writer if writer is not None else subprocess.PIPE,
                start_new_session=os.name == "posix",
                env={**os.environ, "PYTHONPATH": str(SOURCE), "PYTHONDONTWRITEBYTECODE": "1"},
            )
            if writer is not None:
                os.close(writer)
                writer = None
            if mode == "lost":
                def read_progress():
                    while line := reader.readline():
                        if FIRST_PROGRESS.match(line.decode("utf8")):
                            progress.set()
                            return
                progress_thread = threading.Thread(target=read_progress, daemon=True)
                progress_thread.start()
                self.assertTrue(progress.wait(60), "no progress from " + repr(command))
                progress_thread.join(5)
                self.assertFalse(progress_thread.is_alive())
                self.assertIsNone(process.poll(), "batch ended before the pipe was disconnected")
                reader.close()  # actual fd 2 loses its reader while checking is still active
            if cancel is not None:
                if mode != "lost":
                    deadline = time.monotonic() + 60
                    while time.monotonic() < deadline and process.poll() is None:
                        summary = output / "summary.csv"
                        if summary.exists() and any(row["status"] == "violations" for row in read_rows(summary)):
                            break
                        time.sleep(0.05)
                    else:
                        self.fail("no live progress from " + repr(command))
                process.send_signal(cancel)
            stdout, stderr = process.communicate(timeout=60)
            if os.name == "posix":
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    try:
                        os.killpg(process.pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.05)
                else:
                    self.fail(f"process group {process.pid} remains after exit")
            self.assertEqual(stdout, b"", command)
            return process.returncode, stderr or b""
        finally:
            if process is not None and process.poll() is None:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.communicate(timeout=10)
            if process is not None and os.name == "posix":
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    pass
                else:  # a failed residual-group assertion must not leave our workers behind
                    os.killpg(process.pid, signal.SIGKILL)
            if writer is not None:
                os.close(writer)
            if progress_thread is not None:
                progress_thread.join(5)
            if reader is not None:
                reader.close()

    def assert_report(self, row):
        report = Path(row["report_dir"])
        self.assertEqual(json.loads((report / "errors-1.json").read_text()), {})
        self.assertIn("All Clear!", (report / "check.log").read_text(encoding="utf8"))

    def test_both_entrypoints_preserve_success_empty_and_usage_codes(self):
        for entrypoint in ENTRYPOINTS:
            for mode in ("healthy", "broken"):
                for case, expected in (("valid", 0), ("empty", 1), ("manifest-error", 2),
                                       ("workers-error", 2), ("parser-error", 2), ("mode-error", 2)):
                    with self.subTest(entrypoint=entrypoint, mode=mode, case=case), tempfile.TemporaryDirectory() as directory:
                        root = Path(directory)
                        write_single(root)
                        if case in ("empty", "manifest-error"):
                            (root / "papers.yml").write_text("[]\n" if case == "empty" else "papers: []\n", encoding="utf8")
                        extra = {"workers-error": ("--num_workers", "0"),
                                 "parser-error": ("--unknown-option",),
                                 "mode-error": ("unexpected.pdf",)}.get(case, ())
                        code, diagnostics = self.run_cli(entrypoint, root, mode, extra=extra)
                        self.assertEqual(code, expected, diagnostics.decode("utf8", errors="replace"))
                        summary = root / "out" / "summary.csv"
                        if case == "valid":
                            (row,) = read_rows(summary)
                            self.assertEqual((row["paper_id"], row["status"]), ("1", "passed"))
                            self.assert_report(row)
                            if mode == "healthy":
                                self.assertIn(b"[1/1] 1 passed", diagnostics)
                        elif case == "empty":
                            self.assertEqual(read_rows(summary), [])
                        else:
                            self.assertFalse(summary.exists())

    def test_summary_write_errors_still_fail_the_process(self):
        for entrypoint in ENTRYPOINTS:
            for mode in ("healthy", "broken"):
                with self.subTest(entrypoint=entrypoint, mode=mode), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    write_single(root)
                    (root / "out" / "summary.csv").mkdir(parents=True)
                    code, diagnostics = self.run_cli(entrypoint, root, mode)
                    self.assertEqual(code, 1, diagnostics.decode("utf8", errors="replace"))
                    self.assertTrue((root / "out" / "summary.csv").is_dir())
                    self.assertTrue((root / "out" / "input.json").is_file())
                    if mode == "healthy":
                        self.assertIn(b"Traceback", diagnostics)

    def write_long_batch(self, root, count):
        (root / "papers").mkdir()
        write_pages(root / "papers" / "shared.pdf", [TEXT] * 10 + [REFERENCES])
        write_manifest(root / "papers.yml", [entry(n, "shared.pdf") for n in range(count)])

    def test_pipe_lost_during_processing_preserves_results_and_exit(self):
        for entrypoint in ENTRYPOINTS:
            with self.subTest(entrypoint=entrypoint), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.write_long_batch(root, 20)
                code, diagnostics = self.run_cli(entrypoint, root, "lost")
                self.assertEqual(code, 0, diagnostics)
                rows = read_rows(root / "out" / "summary.csv")
                self.assertEqual([row["paper_id"] for row in rows], list(map(str, range(20))))
                self.assertEqual({row["status"] for row in rows}, {"violations"})
                for row in rows:
                    self.assertTrue((Path(row["report_dir"]) / "check.log").is_file())

    @unittest.skipIf(os.name != "posix", "requires POSIX process signals and process groups")
    def test_both_entrypoints_preserve_real_signal_exit_codes(self):
        for entrypoint in ENTRYPOINTS:
            for mode in ("healthy", "broken", "lost"):
                for number in (signal.SIGINT, signal.SIGTERM):
                    with self.subTest(entrypoint=entrypoint, mode=mode, signal=number), tempfile.TemporaryDirectory() as directory:
                        root = Path(directory)
                        self.write_long_batch(root, 150)
                        code, diagnostics = self.run_cli(entrypoint, root, mode, cancel=number)
                        self.assertEqual(code, 130, diagnostics)
                        rows = read_rows(root / "out" / "summary.csv")
                        self.assertEqual([row["paper_id"] for row in rows], list(map(str, range(150))))
                        self.assertEqual({row["status"] for row in rows}, {"violations", "cancelled"})


if __name__ == "__main__":
    unittest.main()
