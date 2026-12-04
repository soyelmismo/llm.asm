#!/usr/bin/env python3
"""Unit and PTY tests for scripts/chat_cli.py interactive Tab model selector."""

from __future__ import annotations

import fcntl
import io
import os
from pathlib import Path
import pty
import re
import select
import struct
import sys
import termios
import threading
import time
import unittest
from unittest import mock

# Ensure scripts/ is importable regardless of cwd
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import chat_cli  # noqa: E402

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def make_fake_models() -> list[chat_cli.ModelSpec]:
    return [
        chat_cli.ModelSpec(
            name="gemma4",
            path=Path("/fake/models/gemma4/model.g4bin"),
            size_bytes=5 * 1024**3,
            ext=".g4bin",
            default_ctx=65536,
        ),
        chat_cli.ModelSpec(
            name="lfm3",
            path=Path("/fake/models/lfm3/model.lfm3bin"),
            size_bytes=2 * 1024**3,
            ext=".lfm3bin",
            default_ctx=65536,
        ),
        chat_cli.ModelSpec(
            name="qwen3",
            path=Path("/fake/models/qwen3/model.asmbin"),
            size_bytes=3 * 1024**3,
            ext=".asmbin",
            default_ctx=16384,
        ),
    ]


class PTYEditorHarness:
    """Runs RawLineEditor.read_line() connected to a real kernel PTY."""

    def __init__(
        self,
        editor: chat_cli.RawLineEditor,
        models: list[chat_cli.ModelSpec],
        active_model_name: str = "gemma4",
        prompt_plain: str = "[gemma4]> ",
        prompt_ansi: str = "\x1b[1;36m[gemma4]\x1b[0m> ",
        cols: int = 80,
        rows: int = 24,
    ) -> None:
        self.editor = editor
        self.models = models
        self.active_model_name = active_model_name
        self.prompt_plain = prompt_plain
        self.prompt_ansi = prompt_ansi
        self.master_fd, self.slave_fd = pty.openpty()
        winsize = struct.pack("HHHH", rows, cols, 0, 0)
        fcntl.ioctl(self.slave_fd, termios.TIOCSWINSZ, winsize)
        self.before_termios = termios.tcgetattr(self.slave_fd)
        self.after_termios: list | None = None
        self.output = bytearray()
        self._out_lock = threading.Lock()
        self._stop_reader = threading.Event()
        self._reader_thread = threading.Thread(target=self._drain_master, daemon=True)
        self.result: chat_cli.InputEvent | None = None
        self.error: BaseException | None = None
        self._editor_done = threading.Event()

    def _drain_master(self) -> None:
        while not self._stop_reader.is_set():
            try:
                r, _, _ = select.select([self.master_fd], [], [], 0.02)
            except (OSError, ValueError):
                break
            if not r:
                continue
            try:
                chunk = os.read(self.master_fd, 4096)
                if not chunk:
                    break
                with self._out_lock:
                    self.output.extend(chunk)
            except OSError:
                break

    def get_output(self) -> str:
        with self._out_lock:
            return self.output.decode("utf-8", errors="replace")

    def wait_for_output(self, needle: str, timeout: float = 2.0) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            text = self.get_output()
            if needle in text:
                return text
            time.sleep(0.01)
        return self.get_output()

    def send(self, data: bytes) -> None:
        os.write(self.master_fd, data)

    def start(self) -> None:
        self._reader_thread.start()

        def _run_editor() -> None:
            slave_in = os.fdopen(os.dup(self.slave_fd), "r", encoding="utf-8", closefd=True)
            slave_out = os.fdopen(os.dup(self.slave_fd), "w", encoding="utf-8", closefd=True)
            old_in, old_out = sys.stdin, sys.stdout
            try:
                sys.stdin = slave_in
                sys.stdout = slave_out
                self.result = self.editor.read_line(
                    self.prompt_plain,
                    self.prompt_ansi,
                    models=self.models,
                    active_model_name=self.active_model_name,
                )
            except BaseException as exc:
                self.error = exc
            finally:
                sys.stdin = old_in
                sys.stdout = old_out
                try:
                    self.after_termios = termios.tcgetattr(self.slave_fd)
                except OSError:
                    pass
                try:
                    slave_in.close()
                except OSError:
                    pass
                try:
                    slave_out.close()
                except OSError:
                    pass
                self._editor_done.set()

        self._editor_thread = threading.Thread(target=_run_editor, daemon=True)
        self._editor_thread.start()
        self.wait_for_output("[gemma4]")

    def is_done(self) -> bool:
        return self._editor_done.is_set()

    def finish(self, timeout: float = 3.0, expect_error: bool = False) -> tuple[chat_cli.InputEvent | None, str]:
        self._editor_done.wait(timeout=timeout)
        time.sleep(0.05)
        self._stop_reader.set()
        self._reader_thread.join(timeout=1.0)
        try:
            os.close(self.master_fd)
        except OSError:
            pass
        try:
            os.close(self.slave_fd)
        except OSError:
            pass
        if expect_error:
            return self.result, self.get_output()
        if self.error is not None:
            raise self.error
        assert self.result is not None, "RawLineEditor.read_line() timed out"
        return self.result, self.get_output()


class TestSelectorFormattingAndHelp(unittest.TestCase):
    def test_format_selector_lines_highlights_and_marks_active(self) -> None:
        models = make_fake_models()
        lines = chat_cli._format_selector_lines(
            models, selected_idx=1, active_model_name="gemma4", term_cols=100, term_rows=24
        )
        self.assertEqual(len(lines), 4)  # header + 3 models
        plain = [strip_ansi(l) for l in lines]
        self.assertIn("Select model", plain[0])
        self.assertIn("(active)", plain[1])
        self.assertNotIn("❯", plain[1])
        self.assertIn("❯ lfm3", plain[2])
        self.assertNotIn("(active)", plain[2])
        self.assertNotIn("❯", plain[3])

    def test_format_selector_lines_respects_narrow_terminal_width(self) -> None:
        models = make_fake_models()
        for term_cols in (24, 16, 10, 4, 2, 1):
            max_cols = max(1, term_cols - 1)
            lines = chat_cli._format_selector_lines(
                models, selected_idx=0, active_model_name="gemma4", term_cols=term_cols, term_rows=24
            )
            for line in lines:
                self.assertLessEqual(
                    len(strip_ansi(line)),
                    max_cols,
                    f"Line exceeded {max_cols} cols at term_cols={term_cols}: {strip_ansi(line)!r}",
                )

    def test_format_selector_lines_windows_large_model_list(self) -> None:
        models = [
            chat_cli.ModelSpec(
                name=f"model-{i}",
                path=Path(f"/fake/model-{i}.g4bin"),
                size_bytes=1024**3,
                ext=".g4bin",
                default_ctx=65536,
            )
            for i in range(10)
        ]
        lines = chat_cli._format_selector_lines(
            models, selected_idx=7, active_model_name="model-0", term_cols=80, term_rows=8
        )
        # max_visible = max(1, 8 - 2) = 6, plus 1 header = 7 lines
        self.assertEqual(len(lines), 7)
        joined = "\n".join(strip_ansi(l) for l in lines)
        self.assertIn("8/10", joined)
        self.assertIn("❯ model-7", joined)

        # Very short terminal (term_rows=3 -> max_visible=1 -> 2 lines total)
        short_lines = chat_cli._format_selector_lines(
            models, selected_idx=7, active_model_name="model-0", term_cols=80, term_rows=3
        )
        self.assertEqual(len(short_lines), 2)
        self.assertIn("❯ model-7", strip_ansi(short_lines[1]))

    def test_help_mentions_tab_interactive_model_selector(self) -> None:
        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            chat_cli.print_help(console=None)
        text = buf.getvalue()
        self.assertIn("Tab", text)
        self.assertIn("Interactive model selector", text)


class TestRawLineEditorPTY(unittest.TestCase):
    def test_tab_cycles_without_switching_until_enter(self) -> None:
        models = make_fake_models()
        harness = PTYEditorHarness(chat_cli.RawLineEditor(), models, active_model_name="gemma4")
        harness.start()

        # First Tab opens selector on active model (gemma4) without returning
        harness.send(b"\t")
        out = harness.wait_for_output("Select model")
        self.assertFalse(harness.is_done(), "Tab should not immediately switch models")
        self.assertIn("❯ gemma4", strip_ansi(out))
        self.assertIn("(active)", strip_ansi(out))
        self.assertIn("\x1b[4A", out)  # cursor-up 4 lines (1 header + 3 models)

        # Second Tab advances to lfm3 (still open)
        harness.send(b"\t")
        out = harness.wait_for_output("❯ lfm3")
        self.assertFalse(harness.is_done())
        self.assertIn("❯ lfm3", strip_ansi(out))

        # Third Tab -> qwen3, Fourth Tab -> wraps back to gemma4, Fifth Tab -> lfm3
        harness.send(b"\t")
        harness.wait_for_output("❯ qwen3")
        self.assertFalse(harness.is_done())
        harness.send(b"\t\t")
        time.sleep(0.08)
        self.assertFalse(harness.is_done())

        # Enter confirms lfm3
        harness.send(b"\r")
        ev, full_out = harness.finish()
        assert ev is not None
        self.assertEqual(ev.kind, "select_model")
        self.assertEqual(ev.text, "lfm3")
        self.assertEqual(ev.model, models[1])
        self.assertEqual(ev.model_index, 1)
        self.assertTrue(full_out.endswith("\r\x1b[J"))
        self.assertEqual(harness.after_termios, harness.before_termios)

    def test_shift_tab_and_arrow_keys_navigate_with_wraparound(self) -> None:
        models = make_fake_models()
        harness = PTYEditorHarness(chat_cli.RawLineEditor(), models, active_model_name="gemma4")
        harness.start()

        # Tab opens at 0 (gemma4)
        harness.send(b"\t")
        harness.wait_for_output("Select model")
        # Shift+Tab wraps backwards to 2 (qwen3)
        harness.send(b"\x1b[Z")
        harness.wait_for_output("❯ qwen3")
        # Up arrow moves to 1 (lfm3)
        harness.send(b"\x1b[A")
        harness.wait_for_output("❯ lfm3")
        # Down arrow moves to 2 (qwen3)
        harness.send(b"\x1b[B")
        time.sleep(0.06)
        # Down arrow wraps to 0 (gemma4)
        harness.send(b"\x1b[B")
        time.sleep(0.06)
        # Up arrow wraps to 2 (qwen3)
        harness.send(b"\x1b[A")
        time.sleep(0.06)
        self.assertFalse(harness.is_done())

        # Enter (\n) confirms qwen3
        harness.send(b"\n")
        ev, _ = harness.finish()
        assert ev is not None
        self.assertEqual(ev.kind, "select_model")
        self.assertEqual(ev.model, models[2])
        self.assertEqual(ev.model_index, 2)

    def test_shift_tab_from_closed_opens_on_previous_model(self) -> None:
        models = make_fake_models()
        harness = PTYEditorHarness(chat_cli.RawLineEditor(), models, active_model_name="gemma4")
        harness.start()

        harness.send(b"\x1b[Z")
        harness.wait_for_output("❯ qwen3")
        self.assertFalse(harness.is_done())
        harness.send(b"\r")
        ev, _ = harness.finish()
        assert ev is not None
        self.assertEqual(ev.kind, "select_model")
        self.assertEqual(ev.model, models[2])
        self.assertEqual(ev.model_index, 2)

    def test_esc_cancels_selector_and_erases_menu_without_switching(self) -> None:
        models = make_fake_models()
        harness = PTYEditorHarness(chat_cli.RawLineEditor(), models, active_model_name="gemma4")
        harness.start()

        harness.send(b"\t\t")
        harness.wait_for_output("❯ lfm3")
        # Bare Esc followed by >50ms pause so escape-sequence disambiguation resolves
        harness.send(b"\x1b")
        time.sleep(0.12)
        self.assertFalse(harness.is_done())

        out_after_esc = harness.get_output()
        # Last redraw after Esc must clear to end of screen (\r\x1b[J) and not re-draw selector
        last_clear = out_after_esc.rfind("\r\x1b[J")
        self.assertNotEqual(last_clear, -1)
        self.assertNotIn("Select model", out_after_esc[last_clear:])

        # Normal prompt editing resumes
        harness.send(b"hello world\r")
        ev, _ = harness.finish()
        assert ev is not None
        self.assertEqual(ev.kind, "submit")
        self.assertEqual(ev.text, "hello world")

    def test_ctrl_c_and_ctrl_g_cancel_selector_without_interrupting(self) -> None:
        models = make_fake_models()
        harness = PTYEditorHarness(chat_cli.RawLineEditor(), models, active_model_name="gemma4")
        harness.start()

        # Open selector, cancel with Ctrl+C
        harness.send(b"\t\t")
        harness.wait_for_output("❯ lfm3")
        harness.send(b"\x03")
        time.sleep(0.08)
        self.assertFalse(harness.is_done())

        # Open selector again, cancel with Ctrl+G
        harness.send(b"\t")
        time.sleep(0.08)
        harness.send(b"\x07")
        time.sleep(0.08)
        self.assertFalse(harness.is_done())

        harness.send(b"still here\r")
        ev, _ = harness.finish()
        assert ev is not None
        self.assertEqual(ev.kind, "submit")
        self.assertEqual(ev.text, "still here")

    def test_typing_normal_char_closes_selector_and_resumes_input(self) -> None:
        models = make_fake_models()
        harness = PTYEditorHarness(chat_cli.RawLineEditor(), models, active_model_name="gemma4")
        harness.start()

        harness.send(b"\t\t")
        harness.wait_for_output("❯ lfm3")
        # Type normal text while selector is open
        harness.send(b"ping\r")
        ev, full_out = harness.finish()
        assert ev is not None
        self.assertEqual(ev.kind, "submit")
        self.assertEqual(ev.text, "ping")
        # Verify selector was cleared when 'p' was typed
        idx_select = full_out.rfind("Select model")
        idx_clear_after = full_out.find("\r\x1b[J", idx_select)
        self.assertNotEqual(idx_clear_after, -1)

    def test_empty_models_tab_is_harmless_noop(self) -> None:
        harness = PTYEditorHarness(chat_cli.RawLineEditor(), models=[], active_model_name="")
        harness.start()

        harness.send(b"\t\x1b[Zok\r")
        ev, full_out = harness.finish()
        assert ev is not None
        self.assertEqual(ev.kind, "submit")
        self.assertEqual(ev.text, "ok")
        self.assertNotIn("Select model", full_out)

    def test_termios_restored_on_normal_flow(self) -> None:
        models = make_fake_models()
        harness = PTYEditorHarness(chat_cli.RawLineEditor(), models, active_model_name="gemma4")
        harness.start()

        harness.send(b"hello\r")
        ev, _ = harness.finish()
        assert ev is not None
        self.assertEqual(ev.kind, "submit")
        self.assertEqual(ev.text, "hello")
        self.assertEqual(harness.after_termios, harness.before_termios)

    def test_termios_restored_on_ctrl_d_eof_with_selector_open(self) -> None:
        models = make_fake_models()
        harness = PTYEditorHarness(chat_cli.RawLineEditor(), models, active_model_name="gemma4")
        harness.start()

        harness.send(b"\t")
        harness.wait_for_output("Select model")
        self.assertFalse(harness.is_done())
        # Ctrl+D on empty buffer while selector is open -> clean EOF + clear + restore termios
        harness.send(b"\x04")
        ev, full_out = harness.finish()
        assert ev is not None
        self.assertEqual(ev.kind, "eof")
        self.assertIn("\r\x1b[J\r\n", full_out)
        self.assertEqual(harness.after_termios, harness.before_termios)

    def test_termios_restored_on_injected_exception_with_selector_open(self) -> None:
        models = make_fake_models()
        harness = PTYEditorHarness(chat_cli.RawLineEditor(), models, active_model_name="gemma4")
        real_read = os.read
        calls = 0

        def flaky_read(fd: int, n: int) -> bytes:
            nonlocal calls
            if fd == harness.master_fd:
                return real_read(fd, n)
            calls += 1
            if calls == 2:
                raise RuntimeError("injected tty failure")
            return real_read(fd, n)

        with mock.patch.object(os, "read", side_effect=flaky_read):
            harness.start()
            harness.send(b"\t")
            harness.wait_for_output("Select model")
            harness.send(b"\t")
            _, _ = harness.finish(expect_error=True)

        self.assertIsInstance(harness.error, RuntimeError)
        self.assertIn("injected tty failure", str(harness.error))
        self.assertEqual(harness.after_termios, harness.before_termios)

    def test_narrow_terminal_and_wrapped_multiline_prompt_selector_cleanup(self) -> None:
        models = make_fake_models()
        # 16-column PTY: "[gemma4]> " (10 cols) + "abcdefghijklmno" (15 cols) = 25 cols -> wraps to row 1
        harness = PTYEditorHarness(
            chat_cli.RawLineEditor(),
            models,
            active_model_name="gemma4",
            cols=16,
            rows=24,
        )
        harness.start()

        harness.send(b"abcdefghijklmno")
        harness.wait_for_output("abcdefghijklmno")
        # Open selector while prompt is wrapped onto row 1 (prev_cursor_row == 1)
        harness.send(b"\t")
        out_open = harness.wait_for_output("Select")
        self.assertFalse(harness.is_done())
        # Must move up 1 row from wrapped prompt before clearing to end of screen
        self.assertIn("\x1b[1A\r\x1b[J", out_open)

        # Verify every rendered menu line fits strictly within cols-1 (15) visible columns
        last_open_start = out_open.rfind("\x1b[1A\r\x1b[J")
        open_segment = out_open[last_open_start:]
        rendered_menu_lines = open_segment.split("\r\n")[1:]
        self.assertEqual(len(rendered_menu_lines), 4)
        for mline in rendered_menu_lines:
            # Strip trailing cursor-up/reposition sequences appended after last menu line
            clean = strip_ansi(mline.split("\r")[0])
            self.assertLessEqual(len(clean), 15, f"Menu line wrapped in 16-col PTY: {clean!r}")

        # Cancel with bare Esc -> must move up 1 row and clear wrapped prompt + menu
        harness.send(b"\x1b")
        time.sleep(0.12)
        self.assertFalse(harness.is_done())
        out_after_esc = harness.get_output()
        last_clear = out_after_esc.rfind("\x1b[1A\r\x1b[J")
        self.assertNotEqual(last_clear, -1)
        self.assertNotIn("Select", out_after_esc[last_clear:])

        # Submit wrapped prompt cleanly
        harness.send(b"\r")
        ev, _ = harness.finish()
        assert ev is not None
        self.assertEqual(ev.kind, "submit")
        self.assertEqual(ev.text, "abcdefghijklmno")
        self.assertEqual(harness.after_termios, harness.before_termios)


class TestNonTTYAndREPLIntegration(unittest.TestCase):
    def test_non_tty_fallback_reads_and_handles_eof(self) -> None:
        editor = chat_cli.RawLineEditor()
        fake_in = io.StringIO("hello from pipe\n")
        fake_out = io.StringIO()
        with mock.patch.object(sys, "stdin", fake_in), mock.patch.object(sys, "stdout", fake_out):
            ev1 = editor.read_line("[m]> ", "[m]> ", models=make_fake_models(), active_model_name="gemma4")
            ev2 = editor.read_line("[m]> ", "[m]> ", models=make_fake_models(), active_model_name="gemma4")
        self.assertEqual(ev1, chat_cli.InputEvent("submit", "hello from pipe"))
        self.assertEqual(ev2, chat_cli.InputEvent("eof"))

    def test_repl_select_active_model_does_not_restart_and_different_model_switches(self) -> None:
        models = make_fake_models()
        started_models: list[str] = []

        class FakeBackend:
            def __init__(self, *args, **kwargs) -> None:
                self.is_remote = False
                self.proc = object()
                self.base_url = "http://127.0.0.1:9999"
                self.active_model = None
                self.active_model_name = ""
                self.active_ctx = 65536

            def start(self, model: chat_cli.ModelSpec, ctx=None, timeout_s=180.0) -> None:
                started_models.append(model.name)
                self.active_model = model
                self.active_model_name = model.name
                self.active_ctx = ctx or model.default_ctx
                self.proc = object()

            def stop(self) -> None:
                self.proc = None

        events = iter(
            [
                # Selecting already-active gemma4 -> must NOT restart backend
                chat_cli.InputEvent("select_model", text="gemma4", model=models[0], model_index=0),
                # Selecting lfm3 -> must switch once
                chat_cli.InputEvent("select_model", text="lfm3", model=models[1], model_index=1),
                # Selecting already-active lfm3 -> must NOT restart backend
                chat_cli.InputEvent("select_model", text="lfm3", model=models[1], model_index=1),
                chat_cli.InputEvent("eof"),
            ]
        )

        class FakeEditor:
            def read_line(self, *args, **kwargs) -> chat_cli.InputEvent:
                return next(events)

        out = io.StringIO()
        with (
            mock.patch.object(chat_cli, "discover_models", return_value=models),
            mock.patch.object(chat_cli, "BackendManager", FakeBackend),
            mock.patch.object(chat_cli, "RawLineEditor", FakeEditor),
            mock.patch.object(sys, "stdout", out),
        ):
            rc = chat_cli.main([])

        self.assertEqual(rc, 0)
        # Initial start (gemma4) + 1 switch (lfm3); selecting active models caused 0 restarts
        self.assertEqual(started_models, ["gemma4", "lfm3"])

    def test_repl_remote_url_mode_passes_empty_models_and_blocks_select_model(self) -> None:
        models = make_fake_models()
        start_calls: list[str] = []
        seen_models_args: list[object] = []

        class FakeRemoteBackend:
            def __init__(self, *args, remote_url=None, **kwargs) -> None:
                self.is_remote = remote_url is not None
                self.proc = None
                self.base_url = remote_url
                self.active_model = None
                self.active_model_name = ""
                self.active_ctx = 65536

            def connect_remote(self, ctx_override=None) -> None:
                self.active_model_name = "remote-gemma4"
                self.active_ctx = ctx_override or 65536

            def start(self, model: chat_cli.ModelSpec, ctx=None, timeout_s=180.0) -> None:
                start_calls.append(model.name)

            def stop(self) -> None:
                pass

        events = iter(
            [
                chat_cli.InputEvent("select_model", text="lfm3", model=models[1], model_index=1),
                chat_cli.InputEvent("eof"),
            ]
        )

        class RecordingEditor:
            def read_line(self, *args, **kwargs) -> chat_cli.InputEvent:
                seen_models_args.append(kwargs.get("models"))
                return next(events)

        out = io.StringIO()
        with (
            mock.patch.object(chat_cli, "discover_models", return_value=models),
            mock.patch.object(chat_cli, "BackendManager", FakeRemoteBackend),
            mock.patch.object(chat_cli, "RawLineEditor", RecordingEditor),
            mock.patch.object(sys, "stdout", out),
        ):
            rc = chat_cli.main(["--url", "http://127.0.0.1:8080"])

        self.assertEqual(rc, 0)
        self.assertEqual(seen_models_args, [[], []])
        self.assertEqual(start_calls, [])
        self.assertIn("Remote --url mode active", out.getvalue())


if __name__ == "__main__":
    unittest.main()
