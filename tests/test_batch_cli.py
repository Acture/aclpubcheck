"""The aclpubcheck command in batch mode, run as a subprocess the way a user runs it."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import unittest
from collections import Counter
from pathlib import Path
from typing import IO
from unittest.mock import patch

import yaml
from batch_fixtures import EXPECTED, crash_on_marker, entry, write_sample
from pdf_fixtures import REFERENCES, TEXT, write_pages, write_pdf

from aclpubcheck.batch.summary import COLUMNS
from aclpubcheck.formatchecker import main

ACLPUBCHECK = str(Path(sysconfig.get_path("scripts")) / "aclpubcheck")
OUTPUT = "aclpubcheck-batch"  # the default --output-dir, relative to the working directory
SAMPLE_IDS = ["1", "2", "3", "4", "5", "6", "7", "8", "8", "12", "13"]
# ConsoleSink pads the count to the width of the total: "[  1/150] ..."
FIRST_PROGRESS = re.compile(r"\[\s*1/\d+\] ")


def aclpubcheck(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [ACLPUBCHECK, *args],
        cwd=cwd,
        env={**os.environ, "TMPDIR": str(cwd)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def read_rows(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def write_manifest(path: Path, entries: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(entries, allow_unicode=True), encoding="utf8")


def write_single(
    root: Path, title: str | None = None, authors: list[dict[str, str]] | None = None
) -> None:
    """papers.yml with one clean paper, id 1, optionally with its own title and authors."""
    (root / "papers").mkdir()
    write_pdf(root / "papers" / "1.pdf", TEXT)
    write_manifest(root / "papers.yml", [entry(1, "1.pdf", title=title, authors=authors)])


def report_prefix(file: str) -> str:
    """The <n> of errors-<n>.json, derived from the PDF name the way Formatter does."""
    return Path(file).name.split("_")[0].removesuffix(".pdf")


class PapersYmlTest(unittest.TestCase):
    """One run over the offline sample, shared by the checks below."""

    root: Path
    result: subprocess.CompletedProcess[str]

    @classmethod
    def setUpClass(cls) -> None:
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        write_sample(cls.root)
        cls.result = aclpubcheck(cls.root, "--papers-yml", "papers.yml")

    def rows(self) -> list[dict[str, str]]:
        return read_rows(self.root / OUTPUT / "summary.csv")

    def test_every_entry_gets_its_expected_row(self) -> None:
        output = self.result.stdout + self.result.stderr
        self.assertEqual(self.result.returncode, 0, output)
        self.assertNotIn("Traceback", output)
        self.assertIn("== finished in", self.result.stderr)
        rows = self.rows()
        self.assertEqual([row["paper_id"] for row in rows], SAMPLE_IDS)
        for row in rows:
            self.assertEqual(row["status"], EXPECTED[row["paper_id"]], row)

    def test_input_snapshot_lists_every_entry(self) -> None:
        snapshot = json.loads((self.root / OUTPUT / "input.json").read_text(encoding="utf8"))
        self.assertEqual(snapshot["source"]["papers_yml"], "papers.yml")
        self.assertEqual([record["paper_id"] for record in snapshot["records"]], SAMPLE_IDS)

    def test_reports_exist_where_expected(self) -> None:
        rows = self.rows()
        for row in rows:
            with self.subTest(paper=row["paper_id"], status=row["status"]):
                if row["status"] in ("missing_file", "invalid_input"):
                    self.assertEqual(row["report_dir"], "")
                    continue
                report_dir = self.root / row["report_dir"]
                log = (report_dir / "check.log").read_text(encoding="utf8")
                self.assertIn("Checking", log)
                if row["status"] == "check_error":
                    self.assertIn("Traceback", log)
                    continue
                prefix = report_prefix(row["file"])
                errors = json.loads((report_dir / f"errors-{prefix}.json").read_text())
                if row["status"] == "passed":
                    self.assertEqual(errors, {})
                elif "Margin" in row["error_categories"]:
                    self.assertIn("Error.MARGIN", errors)
                    self.assertTrue((report_dir / f"errors-{prefix}-page-1.png").is_file())
                else:
                    self.assertIn("Error.PAGELIMIT", errors)
        # 12_camera.pdf and 12_old.pdf both write errors-12.*, each in its own directory
        report_dirs = {row["paper_id"]: row["report_dir"] for row in rows}
        self.assertNotEqual(report_dirs["12"], report_dirs["13"])

    def test_worker_output_stays_in_check_logs(self) -> None:
        for stream in (self.result.stdout, self.result.stderr):
            self.assertNotIn("Checking", stream)
            self.assertNotIn("All Clear", stream)
        for row in self.rows():
            if row["status"] == "passed":
                log = (self.root / row["report_dir"] / "check.log").read_text(encoding="utf8")
                self.assertIn("All Clear!", log)


class OptionsTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_tsv_summary_and_papers_dir(self) -> None:
        # without --papers-dir every entry would be missing_file: there is no papers/ next to it
        manifest = self.root / "manifest" / "accepted.yml"
        manifest.parent.mkdir()
        write_sample(self.root / "data").rename(manifest)
        result = aclpubcheck(
            self.root,
            "--papers-yml",
            "manifest/accepted.yml",
            "--papers-dir",
            "data/papers",
            "--summary",
            "out.tsv",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        header = (self.root / "out.tsv").read_text(encoding="utf8").splitlines()[0]
        self.assertEqual(header.split("\t"), list(COLUMNS))
        rows = read_rows(self.root / "out.tsv", delimiter="\t")
        self.assertEqual([row["paper_id"] for row in rows], SAMPLE_IDS)
        for row in rows:
            self.assertEqual(row["status"], EXPECTED[row["paper_id"]], row)
            self.assertEqual(row["source"], str(Path("manifest/accepted.yml")))
        self.assertFalse((self.root / OUTPUT / "summary.csv").exists())

    def test_temp_output_dir(self) -> None:
        write_sample(self.root)
        result = aclpubcheck(self.root, "--papers-yml", "papers.yml", "--temp-output-dir")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # the helper points TMPDIR at the test directory
        (output,) = self.root.glob("aclpubcheck-*")
        self.assertIn(f"summary: {output / 'summary.csv'}", result.stderr)
        self.assertEqual(len(read_rows(output / "summary.csv")), len(SAMPLE_IDS))
        self.assertFalse((self.root / OUTPUT).exists())

    def test_empty_papers_yml_writes_a_header_only_summary(self) -> None:
        (self.root / "papers.yml").write_text("[]\n", encoding="utf8")
        result = aclpubcheck(self.root, "--papers-yml", "papers.yml")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        summary = (self.root / OUTPUT / "summary.csv").read_text(encoding="utf8")
        self.assertEqual(summary.splitlines(), [",".join(COLUMNS)])

    def test_mapping_papers_yml_is_a_usage_error(self) -> None:
        (self.root / "papers.yml").write_text("papers:\n  - id: 1\n", encoding="utf8")
        result = aclpubcheck(self.root, "--papers-yml", "papers.yml")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("expected a list of papers", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_tui_without_a_terminal_falls_back_to_plain_progress(self) -> None:
        write_single(self.root)
        result = aclpubcheck(self.root, "--papers-yml", "papers.yml", "--tui")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("not an interactive terminal", result.stderr)
        self.assertIn("[1/1] 1 passed", result.stderr)

    @unittest.skipIf(sys.platform == "win32", "Windows forbids control characters in file names")
    def test_tui_fallback_neutralises_paths_and_input_errors(self) -> None:
        manifest = self.root / "papers\x1b[31m.yml"
        output = self.root / "out\x1b[31m"
        for contents, code in (("[]\n", 1), ("papers: []\n", 2)):
            with self.subTest(contents=contents):
                manifest.write_text(contents, encoding="utf8")
                result = aclpubcheck(self.root, "--papers-yml", str(manifest), "--tui", "-o", str(output))
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertNotIn("\x1b", result.stdout + result.stderr)
                self.assertIn("\ufffd[31m", result.stderr)
        self.assertTrue((output / "summary.csv").exists())  # display escaping must not change paths

    def test_summary_cells_cannot_start_a_formula(self) -> None:
        title = '=HYPERLINK("x")'
        write_single(self.root, title=title, authors=[{"name": "+cmd"}])
        result = aclpubcheck(self.root, "--papers-yml", "papers.yml")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        (row,) = read_rows(self.root / OUTPUT / "summary.csv")
        self.assertEqual(row["title"], "'" + title)
        self.assertEqual(row["authors"], "'+cmd")


class UsageErrorTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        write_manifest(self.root / "papers.yml", [entry(1, "1.pdf")])

    def assert_usage_error(self, message: str, *args: str) -> None:
        result = aclpubcheck(self.root, *args)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn(message, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse((self.root / OUTPUT).exists())

    def test_no_inputs(self) -> None:
        self.assert_usage_error("give PDF files or directories")

    def test_paths_with_papers_yml(self) -> None:
        self.assert_usage_error("cannot be combined", "paper.pdf", "--papers-yml", "papers.yml")

    def test_batch_options_in_path_mode(self) -> None:
        write_pdf(self.root / "paper.pdf", TEXT)
        self.assert_usage_error(
            "--summary, --check-references only apply with --papers-yml",
            "paper.pdf",
            "--check-references",
            "--summary",
            "out.csv",
        )

    def test_unwritable_output_dir(self) -> None:
        write_sample(self.root)
        (self.root / "taken").write_text("", encoding="utf8")
        self.assert_usage_error(
            "taken is not a directory", "--papers-yml", "papers.yml", "-o", "taken/out"
        )

    def test_paper_type_in_batch_mode(self) -> None:
        write_sample(self.root)
        self.assert_usage_error(
            "-p/--paper_type does not apply to batch checks",
            "--papers-yml",
            "papers.yml",
            "-p",
            "short",
        )

    def test_missing_papers_yml(self) -> None:
        self.assert_usage_error("cannot read papers", "--papers-yml", "missing.yml")

    def test_unparseable_papers_yml(self) -> None:
        (self.root / "papers.yml").write_text("- id: 1\n  title: [unclosed\n", encoding="utf8")
        self.assert_usage_error("cannot read papers", "--papers-yml", "papers.yml")


class TuiFallbackTest(unittest.TestCase):
    class Stream(io.StringIO):
        def __init__(self, terminal: bool = True) -> None:
            super().__init__()
            self.terminal = terminal

        def isatty(self) -> bool:
            return self.terminal

    def test_each_non_terminal_stream_uses_plain_progress_without_textual(self) -> None:
        for redirected in ("stdin", "stdout", "stderr", "__stderr__"):
            with self.subTest(redirected=redirected), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                manifest = root / "papers.yml"
                manifest.write_text("[]\n", encoding="utf8")
                streams = {name: self.Stream(name != redirected)
                           for name in ("stdin", "stdout", "stderr", "__stderr__")}
                with (
                    patch.multiple(sys, **streams),
                    patch.object(sys, "argv", ["aclpubcheck", "--papers-yml", str(manifest),
                                                "--tui", "-o", str(root / "out")]),
                    patch("aclpubcheck.batch.cli.importlib.util.find_spec", return_value=None) as find,
                ):
                    code = main()
                self.assertEqual(code, 1)
                self.assertIn("not an interactive terminal", streams["stderr"].getvalue())
                self.assertEqual(read_rows(root / "out" / "summary.csv"), [])
                find.assert_not_called()

    def test_missing_or_closed_stream_finishes_batch_without_textual(self) -> None:
        for name in ("stdin", "stdout", "stderr", "__stderr__"):
            for closed in (False, True):
                with self.subTest(name=name, closed=closed), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    title = "Paper 中文 [bold]\x1b[31m"
                    write_single(root, title=title)
                    unavailable = io.StringIO() if closed else None
                    if unavailable is not None:
                        unavailable.close()
                    streams = {key: self.Stream() for key in ("stdin", "stdout", "stderr", "__stderr__")}
                    streams[name] = unavailable
                    with (
                        patch.multiple(sys, **streams),
                        patch.object(sys, "argv", ["aclpubcheck", "--papers-yml", str(root / "papers.yml"),
                                                    "--tui", "-o", str(root / "out")]),
                        patch("aclpubcheck.batch.cli.importlib.util.find_spec", return_value=None) as find,
                    ):
                        code = main()
                    self.assertEqual(code, 0)
                    find.assert_not_called()
                    (row,) = read_rows(root / "out" / "summary.csv")
                    self.assertEqual((row["paper_id"], row["status"], row["title"]),
                                     ("1", "passed", "Paper 中文 [bold]\ufffd[31m"))
                    self.assertEqual(row["source"], str(root / "papers.yml"))
                    snapshot = json.loads((root / "out" / "input.json").read_text(encoding="utf8"))
                    self.assertEqual(snapshot["records"][0]["title"], title)
                    report = Path(row["report_dir"])
                    self.assertEqual(json.loads((report / "errors-1.json").read_text()), {})
                    self.assertIn("All Clear!", (report / "check.log").read_text(encoding="utf8"))
                    if name != "stderr":
                        diagnostics = streams["stderr"].getvalue()
                        self.assertIn("not an interactive terminal", diagnostics)
                        self.assertIn("[1/1] 1 passed", diagnostics)
                        self.assertIn("== finished in", diagnostics)
                        self.assertIn(f"summary: {root / 'out' / 'summary.csv'}", diagnostics)
                        self.assertNotIn("\x1b", diagnostics)
                    if name != "stdout":
                        self.assertEqual(streams["stdout"].getvalue(), "")

    def test_unavailable_standard_streams_still_write_summary(self) -> None:
        for closed in (False, True):
            with self.subTest(closed=closed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                write_single(root)
                unavailable = io.StringIO() if closed else None
                if unavailable is not None:
                    unavailable.close()
                with (
                    patch.multiple(sys, **{name: unavailable for name in ("stdin", "stdout", "stderr", "__stderr__")}),
                    patch.object(sys, "argv", ["aclpubcheck", "--papers-yml", str(root / "papers.yml"),
                                                "--tui", "-o", str(root / "out")]),
                    patch("aclpubcheck.batch.cli.importlib.util.find_spec", return_value=None) as find,
                ):
                    code = main()
                self.assertEqual(code, 0)
                self.assertEqual([row["status"] for row in read_rows(root / "out" / "summary.csv")], ["passed"])
                find.assert_not_called()

    def test_usage_errors_restore_unavailable_caller_streams(self) -> None:
        class WriteError(io.StringIO):
            def write(self, text: str) -> int:
                raise OSError("diagnostic write failed")

        for mode in ("healthy", "missing", "closed", "write-error"):
            for args in (("--unknown-option",), ("--papers-yml", "unused.yml", "unexpected.pdf")):
                with self.subTest(mode=mode, args=args):
                    stderr = None if mode == "missing" else WriteError() if mode == "write-error" else io.StringIO()
                    if mode == "closed":
                        stderr.close()
                    stdout = io.StringIO()
                    with patch.object(sys, "stderr", stderr), patch.object(sys, "stdout", stdout), \
                         patch.object(sys, "argv", ["aclpubcheck", *args]):
                        for _ in range(2):
                            with self.assertRaises(SystemExit) as caught:
                                main()
                            self.assertEqual(caught.exception.code, 2)
                            self.assertIs(sys.stderr, stderr)
                    self.assertEqual(stdout.getvalue(), "")
                    if stderr is not None and mode != "closed":
                        self.assertFalse(stderr.closed)
                    if mode == "healthy":
                        self.assertIn("usage:", stderr.getvalue())
                        self.assertIn("error:", stderr.getvalue())

    def test_closed_stderr_does_not_hide_runner_or_summary_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_single(root)
            stderr = io.StringIO()
            stderr.close()
            summary = root / "summary.csv"
            summary.mkdir()  # the parent is writable, but replacing a directory must fail
            with (
                patch.object(sys, "stderr", stderr),
                patch.object(sys, "argv", ["aclpubcheck", "--papers-yml", str(root / "papers.yml"),
                                            "--summary", str(summary), "-o", str(root / "out")]),
            ):
                with patch("aclpubcheck.batch.cli.run_batch", side_effect=ValueError("runner failed")):
                    with self.assertRaisesRegex(ValueError, "runner failed"):
                        main()
                self.assertIs(sys.stderr, stderr)
                with self.assertRaises(OSError):
                    main()
                self.assertIs(sys.stderr, stderr)

    def test_diagnostic_flush_failure_and_broken_pipe_preserve_real_results(self) -> None:
        class FlushError(io.StringIO):
            def flush(self) -> None:
                raise OSError("diagnostic flush failed")

        for mode in ("healthy", "flush-error", "broken-pipe"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                write_single(root)
                if mode == "broken-pipe":
                    reader, writer = os.pipe()
                    os.close(reader)
                    stream = io.TextIOWrapper(os.fdopen(writer, "wb"), encoding="utf8", line_buffering=True)
                else:
                    stream = FlushError() if mode == "flush-error" else io.StringIO()
                stdout = io.StringIO()
                try:
                    # Repeated main calls must restore, and never close, the caller's stream.
                    for run in range(2):
                        output = root / str(run)
                        with (
                            patch.object(sys, "stderr", stream),
                            patch.object(sys, "stdout", stdout),
                            patch.object(sys, "argv", ["aclpubcheck", "--papers-yml", str(root / "papers.yml"),
                                                        "--tui", "-o", str(output)]),
                            patch("aclpubcheck.batch.cli.importlib.util.find_spec", return_value=None) as find,
                        ):
                            self.assertEqual(main(), 0)
                            self.assertIs(sys.stderr, stream)
                            self.assertIs(sys.stdout, stdout)
                        self.assertFalse(stream.closed)
                        find.assert_not_called()
                        (row,) = read_rows(output / "summary.csv")
                        self.assertEqual((row["paper_id"], row["status"], row["details"]), ("1", "passed", ""))
                        report = Path(row["report_dir"])
                        self.assertEqual(json.loads((report / "errors-1.json").read_text()), {})
                        self.assertIn("All Clear!", (report / "check.log").read_text(encoding="utf8"))
                    self.assertEqual(stdout.getvalue(), "")
                    if mode == "healthy":
                        self.assertEqual(stream.getvalue().count("[1/1] 1 passed"), 2)
                finally:
                    try:
                        stream.close()
                    except OSError:  # the test owns the broken pipe, including its failed final flush
                        pass

    def test_pipe_lost_during_batch_does_not_break_replacement_workers(self) -> None:
        from aclpubcheck.batch import runner

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "papers").mkdir()
            for name in ("1.pdf", "crash2.pdf", "3.pdf"):
                write_pdf(root / "papers" / name, TEXT)
            write_manifest(root / "papers.yml", [entry(1, "1.pdf"), entry(2, "crash2.pdf"), entry(3, "3.pdf")])
            reader, writer = os.pipe()
            stream = io.TextIOWrapper(os.fdopen(writer, "wb"), encoding="utf8", line_buffering=True)

            class LoseReader:
                lost = False

                def write(self, text: str) -> int:
                    if "[1/3] 1 passed" in text and not self.lost:
                        os.close(reader)  # after a real check, before later pool/retry startups
                        self.lost = True
                    return stream.write(text)

                def __getattr__(self, name: str):
                    return getattr(stream, name)

            diagnostic = LoseReader()
            try:
                with (
                    patch.object(sys, "stderr", diagnostic),
                    patch.object(sys, "argv", ["aclpubcheck", "--papers-yml", str(root / "papers.yml"),
                                                "--tui", "--num_workers", "1", "-o", str(root / "out")]),
                    patch.object(runner, "run_check", crash_on_marker),
                    patch.object(runner, "_spawn_pool", wraps=runner._spawn_pool) as spawn,
                ):
                    self.assertEqual(main(), 0)
                    self.assertIs(sys.stderr, diagnostic)
                self.assertTrue(diagnostic.lost)
                self.assertFalse(stream.closed)
                self.assertGreaterEqual(spawn.call_count, 3)  # main pool, replacement, retry lane
                rows = read_rows(root / "out" / "summary.csv")
                self.assertEqual([row["status"] for row in rows], ["passed", "check_error", "passed"])
                self.assertIn("crashed", rows[1]["details"])  # the injected worker crash stays a real error
                for row in (rows[0], rows[2]):
                    report = Path(row["report_dir"])
                    self.assertEqual(json.loads((report / f"errors-{row['paper_id']}.json").read_text()), {})
                    self.assertIn("All Clear!", (report / "check.log").read_text(encoding="utf8"))
            finally:
                if not diagnostic.lost:
                    os.close(reader)
                try:
                    stream.close()
                except OSError:
                    pass

    def test_missing_textual_is_usage_error_before_creating_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out"
            stderr = self.Stream()
            with (
                patch.multiple(sys, stdin=self.Stream(), stdout=self.Stream(),
                               stderr=stderr, __stderr__=self.Stream()),
                patch.object(sys, "argv", ["aclpubcheck", "--papers-yml", "papers.yml",
                                            "--tui", "-o", str(output)]),
                patch("aclpubcheck.batch.cli.importlib.util.find_spec", return_value=None),
            ):
                code = main()
            self.assertEqual(code, 2)
            self.assertIn("pip install '.[tui]'", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_pipe_eof_finishes_without_waiting_for_keyboard_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "papers.yml").write_text("[]\n", encoding="utf8")
            result = subprocess.run(
                [ACLPUBCHECK, "--papers-yml", "papers.yml", "--tui"], cwd=root,
                input="", capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("not an interactive terminal", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertNotIn("\x1b", result.stderr)
            self.assertEqual(read_rows(root / OUTPUT / "summary.csv"), [])


class StderrReader(threading.Thread):
    """Drains the child's stderr so it never blocks on a full pipe; notes the first progress."""

    def __init__(self, stream: IO[str]) -> None:
        super().__init__(daemon=True)
        self.stream = stream
        self.lines: list[str] = []
        self.progressed = threading.Event()

    def run(self) -> None:
        for line in self.stream:
            self.lines.append(line)
            if FIRST_PROGRESS.match(line):
                self.progressed.set()


@unittest.skipIf(sys.platform == "win32", "SIGINT cannot target one process on Windows")
class InterruptTest(unittest.TestCase):
    COPIES = 150  # 11-page papers: several seconds of checking with one worker

    def test_sigint_cancels_and_keeps_every_row(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            papers = root / "papers"
            papers.mkdir()
            write_pages(papers / "0.pdf", [TEXT] * 10 + [REFERENCES])
            for number in range(1, self.COPIES):
                shutil.copyfile(papers / "0.pdf", papers / f"{number}.pdf")
            write_manifest(root / "papers.yml", [entry(n, f"{n}.pdf") for n in range(self.COPIES)])
            with subprocess.Popen(
                [ACLPUBCHECK, "--papers-yml", "papers.yml", "--num_workers", "1"],
                cwd=root,
                env={**os.environ, "TMPDIR": str(root)},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            ) as process:
                assert process.stderr is not None
                reader = StderrReader(process.stderr)
                reader.start()
                try:
                    if not reader.progressed.wait(120):
                        self.fail("no progress line:\n" + "".join(reader.lines))
                    process.send_signal(signal.SIGINT)
                    signalled = time.monotonic()
                    try:
                        code = process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        self.fail("still running 30 s after SIGINT:\n" + "".join(reader.lines))
                    stopped = time.monotonic() - signalled
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                reader.join(10)
            stderr = "".join(reader.lines)
            rows = read_rows(root / OUTPUT / "summary.csv")
        self.assertEqual(code, 130, stderr)
        self.assertLess(stopped, 30)
        self.assertIn("== cancelled after", stderr)
        self.assertNotIn("Traceback", stderr)
        self.assertNotIn("never retrieved", stderr)
        self.assertEqual([row["paper_id"] for row in rows], [str(n) for n in range(self.COPIES)])
        statuses = Counter(row["status"] for row in rows)
        self.assertFalse({"queued", "checking"} & statuses.keys(), statuses)
        self.assertGreater(statuses["cancelled"], 0, statuses)
        self.assertGreater(sum(statuses.values()) - statuses["cancelled"], 0, statuses)


class PathModeTest(unittest.TestCase):
    def test_paper_abbreviation_still_works(self) -> None:
        # --papers-yml and --papers-dir would otherwise make "--paper" ambiguous
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_pdf(root / "1234_clean.pdf", TEXT)
            result = aclpubcheck(root, "--paper", "long", "1234_clean.pdf")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("All Clear!", result.stdout)


if __name__ == "__main__":
    unittest.main()
