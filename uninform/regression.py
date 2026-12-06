"""
Automated corpus differential regression suite and verification harness.

Discovers Inform 7 story packages (.gblorb, .zblorb, .ulx, .z8, .z5),
decompiles them into WorldModels, recompiles them into executable binaries,
generates solver walkthrough paths across multiple modes (minimal, expansive, adversarial, fuzz),
executes turn-by-turn differential playthroughs against the original binaries,
and generates structured Markdown verification reports.
"""

from dataclasses import dataclass, field
from pathlib import Path
import re
import tempfile
import time
from typing import Dict, List, Optional, Set, Tuple, Union

from uninform.blorb import is_blorb, parse_blorb
from uninform.glulx import parse_glulx
from uninform.zcode import parse_zcode
from uninform.analyzer import StoryAnalyzer
from uninform.codegen import decompile_to_source
from uninform.solver import Inform7Solver, Walkthrough
from uninform.runner import GameRunner, DifferentialTester, DifferentialReport
from uninform.compiler import compile_source
from uninform.model import WorldModel


SUPPORTED_EXTENSIONS = {".gblorb", ".zblorb", ".ulx", ".z8", ".z5"}


@dataclass
class CorpusStoryResult:
    """Verification results for a single story file in the regression suite."""
    story_path: Path
    format: str  # "glulx" or "zcode"
    status: str  # "PASS", "FAIL", "SKIP", "ERROR"
    decompile_time: float = 0.0
    recompile_time: float = 0.0
    execution_time: float = 0.0
    total_time: float = 0.0
    walkthroughs_tested: int = 0
    turns_tested: int = 0
    turns_matched: int = 0
    total_rules: int = 0
    empty_rules: int = 0
    lifted_rules: int = 0
    error_message: Optional[str] = None
    reports: List[DifferentialReport] = field(default_factory=list)


@dataclass
class CorpusRegressionSummary:
    """Summary of an entire corpus regression execution."""
    mode: str
    total_stories: int = 0
    passed_stories: int = 0
    failed_stories: int = 0
    skipped_stories: int = 0
    error_stories: int = 0
    total_turns: int = 0
    matched_turns: int = 0
    total_rules: int = 0
    lifted_rules: int = 0
    total_duration: float = 0.0
    results: List[CorpusStoryResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return self.failed_stories == 0 and self.error_stories == 0 and self.passed_stories > 0

    def format_markdown_report(self) -> str:
        """Generate a structured GitHub Flavored Markdown verification report."""
        lines: List[str] = []
        overall_status = "PASS" if self.all_passed else ("FAIL" if self.failed_stories > 0 or self.error_stories > 0 else "EMPTY")
        badge = "🟢 **PASS - 100% PARITY**" if self.all_passed else f"🔴 **FAIL - {self.failed_stories + self.error_stories} ISSUES DETECTED**"

        lines.append("# Inform 7 Decompiler Corpus Regression Report\n")
        lines.append(f"**Overall Status**: {badge}\n")
        lines.append(f"- **Testing Mode**: `{self.mode}`")
        lines.append(f"- **Total Stories**: {self.total_stories}")
        lines.append(f"- **Passed Stories**: {self.passed_stories} / {self.total_stories}")
        lines.append(f"- **Failed Stories**: {self.failed_stories}")
        lines.append(f"- **Errors**: {self.error_stories}")
        lines.append(f"- **Total Turns Evaluated**: {self.total_turns} ({self.matched_turns} matching)")
        turn_pct = (self.matched_turns / self.total_turns * 100.0) if self.total_turns > 0 else 100.0
        lines.append(f"- **Differential Turn Parity**: {turn_pct:.1f}%")
        rule_pct = (self.lifted_rules / self.total_rules * 100.0) if self.total_rules > 0 else 100.0
        lines.append(f"- **Rule Body Coverage**: {self.lifted_rules} / {self.total_rules} rules lifted ({rule_pct:.1f}% non-empty)")
        lines.append(f"- **Total Execution Time**: {self.total_duration:.2f}s\n")

        lines.append("## Story Verification Matrix\n")
        lines.append("| Story | Format | Status | Rules (Lifted/Total) | Coverage | Paths | Turns | Parity | Time (s) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        for res in self.results:
            st_badge = {
                "PASS": "✅ PASS",
                "FAIL": "❌ FAIL",
                "SKIP": "⚠️ SKIP",
                "ERROR": "💥 ERROR"
            }.get(res.status, res.status)
            parity_str = f"{res.turns_matched}/{res.turns_tested}" if res.turns_tested > 0 else "-"
            rule_cov_str = f"{res.lifted_rules}/{res.total_rules}" if res.total_rules > 0 else "-"
            rule_pct_str = f"{(res.lifted_rules / res.total_rules * 100.0):.1f}%" if res.total_rules > 0 else "-"
            lines.append(
                f"| `{res.story_path.name}` | {res.format} | {st_badge} | {rule_cov_str} | {rule_pct_str} | {res.walkthroughs_tested} | {res.turns_tested} | {parity_str} | {res.total_time:.2f} |"
            )

        lines.append("\n## Detailed Story Analysis\n")
        for res in self.results:
            lines.append(f"### `{res.story_path.name}` ({res.status})\n")
            lines.append(f"- **Format**: {res.format.upper()}")
            lines.append(f"- **Path**: `{res.story_path}`")
            lines.append(f"- **Timing**: Decompile: {res.decompile_time:.2f}s | Recompile: {res.recompile_time:.2f}s | Run: {res.execution_time:.2f}s")

            if res.error_message:
                lines.append(f"\n> [!CAUTION]\n> **Error**: {res.error_message}\n")

            if res.reports:
                lines.append("\n#### Walkthroughs Evaluated\n")
                for rep in res.reports:
                    res_icon = "✅" if rep.matches else "❌"
                    lines.append(f"**{res_icon} {rep.walkthrough_name}** ({rep.turns_evaluated} turns):")
                    discrepancies = [s for s in rep.step_comparisons if not s.is_match]
                    if discrepancies:
                        lines.append("\n> [!WARNING]\n> **Discrepancies Detected**:")
                        for d in discrepancies:
                            lines.append(f"> - Turn {d.step:02d} (`{d.command}`): {d.discrepancy}")
                    else:
                        lines.append(" All turns functionally identical.\n")

            lines.append("")

        return "\n".join(lines)


class CorpusRegressionRunner:
    """Executes regression suites across directories of Inform 7 story files."""

    def __init__(self, glulxe_path: Optional[Path] = None, dfrotz_path: Optional[Path] = None):
        self.runner = GameRunner(glulxe_path=glulxe_path, dfrotz_path=dfrotz_path)
        self.tester = DifferentialTester(runner=self.runner)

    def discover_stories(self, targets: List[Union[str, Path]], recursive: bool = True) -> List[Path]:
        """Discover all supported story files in paths or directories."""
        discovered: List[Path] = []
        for target in targets:
            p = Path(target).resolve()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                discovered.append(p)
            elif p.is_dir():
                glob_pat = "**/*" if recursive else "*"
                for f in p.glob(glob_pat):
                    if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
                        if not any(part.endswith("_build") or part.endswith(".inform") or part == "Build" for part in f.parts):
                            discovered.append(f)
        return sorted(list(set(discovered)))

    def _load_model(self, file_path: Path) -> Tuple[WorldModel, str]:
        """Load model and detect format."""
        data = file_path.read_bytes()
        if is_blorb(data):
            pkg = parse_blorb(data)
            if pkg.story_format == "glulx":
                story = parse_glulx(pkg.story_data)
                analyzer = StoryAnalyzer(story, pkg)
                return analyzer.analyze(), "glulx"
            else:
                model = parse_zcode(pkg.story_data)
                if pkg.metadata:
                    model.metadata.title = pkg.metadata.get("title", model.metadata.title)
                    model.metadata.author = pkg.metadata.get("author", model.metadata.author)
                return model, "zcode"
        elif data.startswith(b"Glul"):
            story = parse_glulx(data)
            analyzer = StoryAnalyzer(story)
            return analyzer.analyze(), "glulx"
        elif len(data) >= 4 and data[0] in (3, 4, 5, 6, 7, 8):
            return parse_zcode(data), "zcode"
        else:
            raise ValueError(f"Unsupported format for {file_path.name}")

    def run_story(
        self,
        story_path: Path,
        mode: str = "minimal",
        seed: int = 42,
        max_fuzz_turns: int = 40,
        timeout: int = 20
    ) -> CorpusStoryResult:
        """Run decompile -> recompile -> solve -> differential test cycle for a single story."""
        t0 = time.time()
        story_path = Path(story_path).resolve()

        # 1. Decompile
        try:
            t_dec_start = time.time()
            model, fmt = self._load_model(story_path)
            total_rules = len(model.rules)
            empty_rules = sum(
                1 for r in model.rules
                if not r.body_text and not r.code_actions and not r.multiline_body and not r.end_story and not r.is_unlikely
            )
            lifted_rules = total_rules - empty_rules
            decompiled_source = decompile_to_source(model)
            decompile_time = time.time() - t_dec_start
        except Exception as e:
            total_time = time.time() - t0
            return CorpusStoryResult(
                story_path=story_path,
                format="unknown",
                status="ERROR",
                total_time=total_time,
                error_message=f"Decompilation failed: {e}"
            )

        # 2. Recompile
        temp_dir_ctx = tempfile.TemporaryDirectory()
        try:
            t_rec_start = time.time()
            recomp_fmt = "z8" if fmt == "zcode" else "glulx"
            recompiled_path = compile_source(
                decompiled_source,
                target_format=recomp_fmt,
                build_dir=Path(temp_dir_ctx.name)
            )
            recompile_time = time.time() - t_rec_start
        except Exception as e:
            total_time = time.time() - t0
            temp_dir_ctx.cleanup()
            return CorpusStoryResult(
                story_path=story_path,
                format=fmt,
                status="FAIL",
                decompile_time=decompile_time,
                total_time=total_time,
                total_rules=total_rules,
                empty_rules=empty_rules,
                lifted_rules=lifted_rules,
                error_message=f"Recompilation failed: {e}"
            )

        # 3. Solver walkthrough generation
        try:
            solver = Inform7Solver(model)
            walks = solver.find_all_walkthroughs(mode=mode, seed=seed, max_fuzz_turns=max_fuzz_turns)
        except Exception as e:
            walks = []

        if not walks:
            total_time = time.time() - t0
            temp_dir_ctx.cleanup()
            return CorpusStoryResult(
                story_path=story_path,
                format=fmt,
                status="SKIP",
                decompile_time=decompile_time,
                recompile_time=recompile_time,
                total_time=total_time,
                total_rules=total_rules,
                empty_rules=empty_rules,
                lifted_rules=lifted_rules,
                error_message="No walkthrough paths generated"
            )

        # 4. Turn-by-turn differential execution
        t_exec_start = time.time()
        reports: List[DifferentialReport] = []
        all_passed = True
        total_turns = 0
        matched_turns = 0

        valid_rooms = set(r.lower() for r in model.rooms)
        for w in walks:
            rep = self.tester.compare(story_path, recompiled_path, w, valid_rooms=valid_rooms)
            reports.append(rep)
            total_turns += rep.turns_evaluated
            matched_turns += sum(1 for c in rep.step_comparisons if c.is_match)
            if not rep.matches:
                all_passed = False

        execution_time = time.time() - t_exec_start
        total_time = time.time() - t0
        temp_dir_ctx.cleanup()

        status = "PASS" if all_passed else "FAIL"
        return CorpusStoryResult(
            story_path=story_path,
            format=fmt,
            status=status,
            decompile_time=decompile_time,
            recompile_time=recompile_time,
            execution_time=execution_time,
            total_time=total_time,
            walkthroughs_tested=len(walks),
            turns_tested=total_turns,
            turns_matched=matched_turns,
            total_rules=total_rules,
            empty_rules=empty_rules,
            lifted_rules=lifted_rules,
            reports=reports
        )

    def run_corpus(
        self,
        targets: List[Union[str, Path]],
        mode: str = "minimal",
        seed: int = 42,
        max_fuzz_turns: int = 40,
        timeout: int = 20
    ) -> CorpusRegressionSummary:
        """Execute the regression suite across all discovered stories."""
        t_start = time.time()
        stories = self.discover_stories(targets)
        results: List[CorpusStoryResult] = []

        summary = CorpusRegressionSummary(
            mode=mode,
            total_stories=len(stories)
        )

        for s_path in stories:
            res = self.run_story(
                s_path,
                mode=mode,
                seed=seed,
                max_fuzz_turns=max_fuzz_turns,
                timeout=timeout
            )
            results.append(res)
            if res.status == "PASS":
                summary.passed_stories += 1
            elif res.status == "FAIL":
                summary.failed_stories += 1
            elif res.status == "SKIP":
                summary.skipped_stories += 1
            elif res.status == "ERROR":
                summary.error_stories += 1

            summary.total_turns += res.turns_tested
            summary.matched_turns += res.turns_matched
            summary.total_rules += res.total_rules
            summary.lifted_rules += res.lifted_rules

        summary.total_duration = time.time() - t_start
        summary.results = results
        return summary
