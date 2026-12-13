#!/usr/bin/env python3
"""Offline corpus benchmark and output-quality auditor for uninform.

Decompiles a directory or list of Inform 7 story binaries (.z5, .z8, .ulx,
.zblorb, .gblorb), measures wall-clock time and extracted WorldModel metrics,
and audits the generated Inform 7 source for common real-world leak classes:
  - Internal lifter sentinels (__DEBUG_RULES_, __HEADER_FLAG__, __LOOP_, etc.)
  - Raw Python tuple stringifications such as ('var', 0)
  - Odd-quote lines caused by unescaped newlines inside string literals
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

# Allow direct execution from repo root without editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from uninform.blorb import is_blorb, parse_blorb  # noqa: E402
from uninform.cli import load_model  # noqa: E402
from uninform.codegen import decompile_to_source  # noqa: E402
from uninform.lint import validate_i7_source  # noqa: E402

STORY_EXTENSIONS = {".z5", ".z8", ".ulx", ".zblorb", ".gblorb"}

_SENTINEL_RE = re.compile(
    r"__(?:DEBUG_RULES_|HEADER_FLAG__|LOOP_|CAP__|CATCH_FRAME__|TABLE_ROW_IS_BLANK__|BOOL__:)"
)
_TUPLE_LEAK_RE = re.compile(r"\('var',\s*\d+\)")


@dataclass
class AuditReport:
    lines: int
    sentinel_leaks: int
    tuple_leaks: int
    odd_quote_lines: int
    lint_issues: int = 0
    tautologies: int = 0
    degenerate_loops: int = 0
    literal_say_vars: int = 0
    raw_phrase_calls: int = 0
    raw_fn_calls: int = 0
    raw_globals: int = 0

    @property
    def clean(self) -> bool:
        return (
            self.sentinel_leaks == 0
            and self.tuple_leaks == 0
            and self.odd_quote_lines == 0
        )

    @property
    def lint_clean(self) -> bool:
        return self.clean and self.lint_issues == 0


@dataclass
class BenchmarkResult:
    name: str
    story_format: str
    size_bytes: int
    elapsed_seconds: float
    rooms: int
    doors: int
    things: int
    rules: int
    tables: int
    variables: int
    extensions: List[str]
    audit: AuditReport
    error: str = ""


def audit_decompiled_source(source: str) -> AuditReport:
    """Audit generated Inform 7 source for real-world leak classes."""
    lines = source.splitlines()
    sentinel_leaks = 0
    tuple_leaks = 0
    odd_quote_lines = 0
    for line in lines:
        if _SENTINEL_RE.search(line):
            sentinel_leaks += 1
        if _TUPLE_LEAK_RE.search(line):
            tuple_leaks += 1
        if line.count('"') % 2 == 1:
            odd_quote_lines += 1
    lint_rep = validate_i7_source(source)
    no_q = re.sub(r'"[^"]*"', '""', source)
    raw_phrase_calls = len(re.findall(r"\brun phrase_[0-9a-f]+\b", no_q))
    raw_fn_calls = len(re.findall(r"\bresult of fn_[0-9a-f]+\b", no_q))
    raw_globals = len(re.findall(r"(?m)^\t.*\bglobal_\d+\b", no_q))
    return AuditReport(
        lines=len(lines),
        sentinel_leaks=sentinel_leaks,
        tuple_leaks=tuple_leaks,
        odd_quote_lines=odd_quote_lines,
        lint_issues=lint_rep.total_issues,
        tautologies=lint_rep.issue_counts.get("tautological_conditions", 0),
        degenerate_loops=lint_rep.issue_counts.get("degenerate_loops", 0),
        literal_say_vars=lint_rep.issue_counts.get("literal_say_vars", 0),
        raw_phrase_calls=raw_phrase_calls,
        raw_fn_calls=raw_fn_calls,
        raw_globals=raw_globals,
    )


def detect_story_format(data: bytes) -> str:
    """Return 'glulx' or 'zcode' for raw or Blorb-wrapped story bytes."""
    if is_blorb(data):
        return parse_blorb(data).story_format
    return "glulx" if data[:4] == b"Glul" else "zcode"


def benchmark_story_file(path: Path, write_dir: Path | None = None) -> BenchmarkResult:
    """Decompile and audit a single story binary."""
    raw = path.read_bytes()
    t0 = time.perf_counter()
    try:
        fmt = detect_story_format(raw)
        model = load_model(path)
        source = decompile_to_source(model)
        elapsed = time.perf_counter() - t0
        audit = audit_decompiled_source(source)
        if write_dir is not None:
            write_dir.mkdir(parents=True, exist_ok=True)
            (write_dir / f"{path.stem}.ni").write_text(source, encoding="utf-8")
        return BenchmarkResult(
            name=path.name,
            story_format=fmt,
            size_bytes=len(raw),
            elapsed_seconds=round(elapsed, 2),
            rooms=len(model.rooms),
            doors=len(model.doors),
            things=len(model.things),
            rules=len(model.rules),
            tables=len(model.tables),
            variables=len(model.variables),
            extensions=list(model.included_extensions),
            audit=audit,
        )
    except Exception as exc:  # pragma: no cover - defensive CLI catch
        elapsed = time.perf_counter() - t0
        return BenchmarkResult(
            name=path.name,
            story_format="unknown",
            size_bytes=len(raw),
            elapsed_seconds=round(elapsed, 2),
            rooms=0,
            doors=0,
            things=0,
            rules=0,
            tables=0,
            variables=0,
            extensions=[],
            audit=AuditReport(0, 0, 0, 0),
            error=f"{type(exc).__name__}: {exc}",
        )


def collect_story_files(paths: Sequence[Path]) -> List[Path]:
    """Expand files and directories into a sorted list of story binaries."""
    found: List[Path] = []
    for p in paths:
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in STORY_EXTENSIONS:
                    found.append(child)
        elif p.is_file():
            found.append(p)
    return found


def format_markdown_table(results: Sequence[BenchmarkResult]) -> str:
    """Format benchmark results as a compact Markdown table."""
    header = (
        "| Story | Format | Time | Rooms | Things | Rules | Lines | Leaks | Lint | RawCalls |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    rows = [header]
    for r in results:
        if r.error:
            rows.append(f"| {r.name} | ERROR | {r.elapsed_seconds:.2f}s | - | - | - | - | {r.error} | - | - |")
            continue
        leaks = r.audit.sentinel_leaks + r.audit.tuple_leaks + r.audit.odd_quote_lines
        raw_calls = r.audit.raw_phrase_calls + r.audit.raw_fn_calls
        rows.append(
            f"| {r.name} | {r.story_format} | {r.elapsed_seconds:.2f}s | "
            f"{r.rooms} | {r.things} | {r.rules} | {r.audit.lines} | {leaks} | {r.audit.lint_issues} | {raw_calls} |"
        )
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark and audit uninform on a corpus of story files.")
    parser.add_argument("paths", nargs="+", type=Path, help="Story files or directories to benchmark.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional directory to write decompiled .ni files.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON instead of a Markdown table.")
    parser.add_argument(
        "--fail-on-leak",
        action="store_true",
        help="Return non-zero if any story crashes or contains leaked sentinels, tuples, or odd-quote lines.",
    )
    args = parser.parse_args(argv)

    story_files = collect_story_files(args.paths)
    if not story_files:
        print("No story files found.", file=sys.stderr)
        return 1

    results = [benchmark_story_file(p, write_dir=args.out_dir) for p in story_files]

    if args.as_json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print(format_markdown_table(results))

    if args.fail_on_leak:
        for r in results:
            if r.error or not r.audit.clean:
                return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
