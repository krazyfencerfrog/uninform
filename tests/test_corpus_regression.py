"""
Tests for automated corpus differential regression runner and markdown reporter.
"""

from pathlib import Path
import pytest

from uninform.regression import CorpusRegressionRunner, CorpusRegressionSummary, CorpusStoryResult
from uninform.compiler import compile_source



def test_corpus_story_discovery(tmp_path):
    runner = CorpusRegressionRunner()

    # Create dummy files
    (tmp_path / "game1.gblorb").write_bytes(b"dummy")
    (tmp_path / "game2.ulx").write_bytes(b"dummy")
    (tmp_path / "game3.z8").write_bytes(b"dummy")
    (tmp_path / "game4.z5").write_bytes(b"dummy")
    (tmp_path / "notes.txt").write_text("not a game")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")

    sub = tmp_path / "subdir"
    sub.mkdir()
    (sub / "nested.zblorb").write_bytes(b"dummy")

    discovered = runner.discover_stories([tmp_path], recursive=True)
    names = [p.name for p in discovered]
    assert "game1.gblorb" in names
    assert "game2.ulx" in names
    assert "game3.z8" in names
    assert "game4.z5" in names
    assert "nested.zblorb" in names
    assert "notes.txt" not in names
    assert "image.png" not in names






def test_markdown_report_formatting():
    res1 = CorpusStoryResult(
        story_path=Path("/tmp/story1.gblorb"),
        format="glulx",
        status="PASS",
        decompile_time=0.12,
        recompile_time=0.34,
        execution_time=0.05,
        total_time=0.51,
        walkthroughs_tested=2,
        turns_tested=10,
        turns_matched=10
    )
    res2 = CorpusStoryResult(
        story_path=Path("/tmp/story2.z8"),
        format="zcode",
        status="FAIL",
        decompile_time=0.08,
        recompile_time=0.25,
        execution_time=0.04,
        total_time=0.37,
        walkthroughs_tested=1,
        turns_tested=5,
        turns_matched=4,
        error_message="Discrepancy in room navigation"
    )

    summary = CorpusRegressionSummary(
        mode="minimal",
        total_stories=2,
        passed_stories=1,
        failed_stories=1,
        total_turns=15,
        matched_turns=14,
        total_duration=0.88,
        results=[res1, res2]
    )

    md = summary.format_markdown_report()
    assert "# Inform 7 Decompiler Corpus Regression Report" in md
    assert "story1.gblorb" in md
    assert "story2.z8" in md
    assert "✅ PASS" in md
    assert "❌ FAIL" in md
    assert "Discrepancy in room navigation" in md
