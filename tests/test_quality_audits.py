"""Regression tests for Issue #34: semantic lint checks, rule quality audit, and benchmark corpus audit."""

from types import SimpleNamespace

from scripts.benchmark_corpus import AuditReport, BenchmarkResult, audit_decompiled_source, format_markdown_table
from uninform.audit import RuleStubAuditReport, RuleStubEntry, _scan_rule_quality
from uninform.lint import validate_i7_source


class TestSemanticLintChecks:
    def test_clean_source_passes_all_semantic_checks(self) -> None:
        src = (
            '"Test Story" by "Tester".\n\n'
            "The Lab is a room.\n"
            "Instead of jumping:\n"
            "\tif the player is in the Lab:\n"
            '\t\tsay "[The noun] bounces cleanly.";\n'
            "\trepeat with N running from 1 to 5:\n"
            '\t\tsay "[N].";\n'
            "\tnow the score is 10.\n"
        )
        rep = validate_i7_source(src)
        assert rep.is_clean
        assert rep.issue_counts["tautological_conditions"] == 0
        assert rep.issue_counts["degenerate_loops"] == 0
        assert rep.issue_counts["brackets_outside_quotes"] == 0
        assert rep.issue_counts["literal_say_vars"] == 0
        assert rep.issue_counts["self_assignments"] == 0

    def test_detects_tautological_conditions(self) -> None:
        src = (
            "Instead of jumping:\n"
            "\tif 0 is not 0:\n"
            '\t\tsay "never";\n'
            "\twhile 1 is 1:\n"
            '\t\tsay "forever".\n'
        )
        rep = validate_i7_source(src)
        assert not rep.is_clean
        assert rep.issue_counts["tautological_conditions"] == 2

    def test_detects_degenerate_loops(self) -> None:
        src = (
            "Instead of jumping:\n"
            "\trepeat with i running from 1 to 0:\n"
            '\t\tsay "empty".\n'
        )
        rep = validate_i7_source(src)
        assert rep.issue_counts["degenerate_loops"] == 1

    def test_detects_brackets_outside_quotes(self) -> None:
        src = (
            "Instead of jumping:\n"
            "\tif [the noun] is the lamp:\n"
            '\t\tsay "bright".\n'
        )
        rep = validate_i7_source(src)
        assert rep.issue_counts["brackets_outside_quotes"] == 1

    def test_detects_literal_say_vars(self) -> None:
        src = (
            "Instead of jumping:\n"
            '\tsay "a1";\n'
            '\tsay "local_2";\n'
            '\tsay "entry 1 of row 2 of Table of Scores".\n'
        )
        rep = validate_i7_source(src)
        assert rep.issue_counts["literal_say_vars"] == 3

    def test_detects_self_assignments(self) -> None:
        src = (
            "Instead of jumping:\n"
            "\tnow the score is the score;\n"
            "\tnow global_42 is global_42.\n"
        )
        rep = validate_i7_source(src)
        assert rep.issue_counts["self_assignments"] == 2


class TestRuleQualityAudit:
    def test_scan_rule_quality_clean_rule(self) -> None:
        lifted = SimpleNamespace(
            multiline_body=['say "Hello [the noun]."'],
            body_text=None,
            code_actions=[],
        )
        q = _scan_rule_quality(lifted)
        assert all(v == 0 for v in q.values())

    def test_scan_rule_quality_counts_fallbacks(self) -> None:
        lifted = SimpleNamespace(
            multiline_body=[
                "if 0 is not 0:",
                "\trun phrase_1a2b with local_1;",
                "\tnow global_33 is (result of fn_3c4d for local_2);",
                "repeat with i running from 1 to 0:",
                '\tsay "hi".',
            ],
            body_text=None,
            code_actions=[],
        )
        q = _scan_rule_quality(lifted)
        assert q["raw_phrase_calls"] == 1
        assert q["raw_fn_calls"] == 1
        assert q["raw_globals"] == 1
        assert q["raw_locals"] == 2
        assert q["tautologies"] == 1
        assert q["degenerate_loops"] == 1

    def test_rule_stub_audit_report_formats_quality_breakdown(self) -> None:
        rep = RuleStubAuditReport(
            story_format="Z-Code (v8)",
            total_rules=4,
            substantive_count=3,
            author_do_nothing_count=1,
            fallback_stub_count=0,
            substantive_pct=75.0,
            author_do_nothing_pct=25.0,
            fallback_stub_pct=0.0,
            entries=[
                RuleStubEntry("r1", 0x100, "substantive", 5, "Clean"),
            ],
            clean_high_level_count=2,
            clean_high_level_pct=50.0,
            partially_lowered_count=1,
            partially_lowered_pct=25.0,
            fallback_token_counts={"raw_phrase_calls": 2, "raw_globals": 1, "tautologies": 0},
        )
        cli = rep.format_cli()
        assert "Clean High-Level:      2 (50.0%)" in cli
        assert "Partially Lowered:     1 (25.0%)" in cli
        assert "raw_phrase_calls: 2" in cli
        assert "tautologies" not in cli

        md = rep.format_markdown()
        assert "**Clean High-Level**: 2 (50.0%)" in md
        assert "**Partially Lowered**: 1 (25.0%)" in md
        assert "`raw_phrase_calls` | 2" in md


class TestBenchmarkCorpusAudit:
    def test_audit_decompiled_source_reports_lint_and_raw_calls(self) -> None:
        src = (
            '"Bench" by "Author".\n\n'
            "Instead of waiting:\n"
            "\tif 0 is not 0:\n"
            "\t\trun phrase_dead;\n"
            "\t\tnow global_55 is (result of fn_beef for 0);\n"
            '\t\tsay "a1".\n'
        )
        rep = audit_decompiled_source(src)
        assert rep.clean  # no sentinel/tuple/odd-quote leaks
        assert not rep.lint_clean
        assert rep.tautologies == 1
        assert rep.literal_say_vars == 1
        assert rep.raw_phrase_calls == 1
        assert rep.raw_fn_calls == 1
        assert rep.raw_globals == 1
        assert rep.lint_issues >= 2

    def test_format_markdown_table_includes_lint_and_raw_calls(self) -> None:
        res = BenchmarkResult(
            name="demo.z8",
            story_format="Z-code v8",
            size_bytes=1024,
            elapsed_seconds=0.12,
            rooms=1,
            things=2,
            doors=0,
            rules=3,
            tables=0,
            variables=0,
            extensions=0,
            audit=AuditReport(
                lines=40,
                sentinel_leaks=0,
                tuple_leaks=0,
                odd_quote_lines=0,
                lint_issues=2,
                raw_phrase_calls=3,
                raw_fn_calls=1,
            ),
        )
        table = format_markdown_table([res])
        assert "| Lint | RawCalls |" in table
        assert "| 2 | 4 |" in table
