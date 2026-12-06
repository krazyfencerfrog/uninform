#!/usr/bin/env python3
"""
Automated Inform 7 Corpus Differential Regression Runner.

Discovers story files across targets, executes decompile -> recompile -> solve -> differential
playthrough verification, prints real-time console status, and outputs a formatted Markdown report.

Usage:
    python scripts/run_corpus_regression.py [TARGET_PATHS...] [--mode MODE] [--report REPORT.md]
"""

import argparse
from pathlib import Path
import sys

from uninform.regression import CorpusRegressionRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="run_corpus_regression",
        description="Run automated differential regression verification across an Inform 7 story corpus."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        type=Path,
        default=[Path("test_data/general")],
        help="Target files or directories to verify (default: test_data/general)"
    )
    parser.add_argument(
        "--mode",
        choices=["all", "minimal", "expansive", "adversarial", "fuzz"],
        default="minimal",
        help="Pathfinding mode for walkthrough generation (default: minimal)"
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Path to save the Markdown verification report (default: print to stdout)"
    )
    parser.add_argument(
        "--fuzz-turns",
        type=int,
        default=40,
        help="Maximum turns for fuzz stress mode (default: 40)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for path generation (default: 42)"
    )
    parser.add_argument(
        "--glulxe",
        type=Path,
        help="Explicit path to glulxe binary"
    )
    parser.add_argument(
        "--dfrotz",
        type=Path,
        help="Explicit path to dfrotz binary"
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Do not print live progress messages"
    )

    args = parser.parse_args()

    runner = CorpusRegressionRunner(
        glulxe_path=args.glulxe,
        dfrotz_path=args.dfrotz
    )

    discovered = runner.discover_stories(args.targets)
    if not discovered:
        sys.stderr.write("No supported story files (.gblorb, .zblorb, .ulx, .z8, .z5) found.\n")
        sys.exit(1)

    if not args.quiet:
        print(f"Discovered {len(discovered)} stories in corpus:")
        for s in discovered:
            print(f"  - {s.name} ({s})")
        print(f"\nStarting differential regression suite in '{args.mode}' mode...\n")

    summary = runner.run_corpus(
        targets=args.targets,
        mode=args.mode,
        seed=args.seed,
        max_fuzz_turns=args.fuzz_turns
    )

    report_md = summary.format_markdown_report()

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report_md, encoding="utf-8")
        if not args.quiet:
            print(f"\nSaved regression report to {args.report}")
    else:
        print("\n" + report_md)

    if summary.all_passed:
        if not args.quiet:
            print("\nSUITE RESULT: ALL STORIES PASSED WITH 100% PARITY.")
        sys.exit(0)
    else:
        if not args.quiet:
            print(f"\nSUITE RESULT: FAILED - {summary.failed_stories} failed, {summary.error_stories} errors.")
        sys.exit(1)


if __name__ == "__main__":
    main()
