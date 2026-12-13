"""Unit and regression tests for Batch 20 real-world corpus hardening."""

from pathlib import Path
import sys

import pytest

from uninform.codegen import _safe_i7_string
from uninform.glulx_cfg import _safe_str
from uninform.zcode_cfg import _has_internal_sentinel

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from benchmark_corpus import (  # noqa: E402
    AuditReport,
    BenchmarkResult,
    audit_decompiled_source,
    collect_story_files,
    format_markdown_table,
)


class TestNewlineEscaping:
    def test_glulx_safe_str_normalizes_newlines(self) -> None:
        assert _safe_str("Hello\nWorld\n") == "Hello[line break]World"
        assert _safe_str("Para 1\r\n\r\nPara 2\r\n") == "Para 1[paragraph break]Para 2"
        assert _safe_str('Say "hi"\nnext') == "Say 'hi'[line break]next"
        assert _safe_str("*** Impossible runtime cast ***\n") == "*** Impossible runtime cast ***"

    def test_codegen_safe_i7_string_escapes_single_newlines(self) -> None:
        raw = "[1: change left]\n[2: change right]\n"
        out = _safe_i7_string(raw)
        assert "\n" not in out
        assert "[line break]" in out
        assert "[bracket]1: change left[close bracket]" in out
        assert "[bracket]2: change right[close bracket]" in out

    def test_codegen_safe_i7_string_preserves_paragraph_breaks(self) -> None:
        raw = "First line.\n\nSecond paragraph.\nThird line."
        out = _safe_i7_string(raw)
        assert out == "First line.[paragraph break]Second paragraph.[line break]Third line."


class TestInternalSentinelFiltering:
    @pytest.mark.parametrize(
        "expr",
        [
            "__DEBUG_RULES_FALSE__ is false",
            "__DEBUG_RULES_ZERO__",
            "(((__HEADER_FLAG__:screen_width - 0) / 2) - 1) is not 0",
            "__LOOP_SIBLING__:the framed",
            "__CAP__:3 is 1",
            "__CATCH_FRAME__ is not 0",
            "__TABLE_ROW_IS_BLANK__",
            "__BOOL__:the lamp is lit",
        ],
    )
    def test_detects_internal_sentinels(self, expr: str) -> None:
        assert _has_internal_sentinel(expr) is True

    @pytest.mark.parametrize(
        "expr",
        [
            "the lamp is lit",
            "score is greater than 5",
            "the player carries the brass key",
            "n_1 is not 0",
        ],
    )
    def test_allows_clean_i7_expressions(self, expr: str) -> None:
        assert _has_internal_sentinel(expr) is False


class TestBenchmarkCorpusUtilities:
    def test_audit_clean_source(self) -> None:
        src = (
            '"Test Story" by Tester\n\n'
            'The Lab is a room.\n'
            'When play begins:\n'
            '\tsay "Welcome[line break]to the lab.".\n'
        )
        rep = audit_decompiled_source(src)
        assert rep.clean is True
        assert rep.sentinel_leaks == 0
        assert rep.tuple_leaks == 0
        assert rep.odd_quote_lines == 0
        assert rep.lines == 5

    def test_audit_detects_all_three_leak_classes(self) -> None:
        src = (
            'while __DEBUG_RULES_FALSE__ is false:\n'
            "\trepeat with n_1 running from 1 to ('var', 0):\n"
            '\t\tsay "broken line\n'
            'continued".\n'
        )
        rep = audit_decompiled_source(src)
        assert rep.clean is False
        assert rep.sentinel_leaks == 1
        assert rep.tuple_leaks == 1
        assert rep.odd_quote_lines == 2

    def test_collect_story_files_filters_extensions(self, tmp_path: Path) -> None:
        (tmp_path / "alpha.zblorb").write_bytes(b"FORM")
        (tmp_path / "beta.gblorb").write_bytes(b"FORM")
        (tmp_path / "gamma.ulx").write_bytes(b"Glul")
        (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
        found = collect_story_files([tmp_path])
        assert [p.name for p in found] == ["alpha.zblorb", "beta.gblorb", "gamma.ulx"]

    def test_format_markdown_table(self) -> None:
        results = [
            BenchmarkResult(
                name="Sample.zblorb",
                story_format="zcode",
                size_bytes=12345,
                elapsed_seconds=1.25,
                rooms=5,
                doors=1,
                things=12,
                rules=30,
                tables=2,
                variables=4,
                extensions=["Locksmith by Emily Short"],
                audit=AuditReport(lines=250, sentinel_leaks=0, tuple_leaks=0, odd_quote_lines=0),
            )
        ]
        table = format_markdown_table(results)
        assert "| Sample.zblorb | zcode | 1.25s | 5 | 12 | 30 | 250 | 0 |" in table
class TestMegagameHardening:
    def test_format_name_strips_stray_double_quotes(self) -> None:
        from uninform.codegen import _format_name
        assert '"' not in _format_name('"Domino Destruction Derby')
        assert _format_name('"Domino Destruction Derby') == "the Domino Destruction Derby"

    def test_table_cells_escape_multiline_strings(self) -> None:
        from uninform.codegen import decompile_to_source
        from uninform.model import TableColumn, Table, WorldModel
        model = WorldModel()
        model.tables.append(
            Table(
                name="Table of Warnings",
                columns=[
                    TableColumn(name="label", col_type="text", values=['"PREMENU"']),
                    TableColumn(
                        name="note",
                        col_type="text",
                        values=['"First line.\n\nSecond paragraph.\nThird line."'],
                    ),
                ],
            )
        )
        out = decompile_to_source(model)
        rep = audit_decompiled_source(out)
        assert rep.odd_quote_lines == 0
        assert "[paragraph break]" in out
        assert "[line break]" in out
