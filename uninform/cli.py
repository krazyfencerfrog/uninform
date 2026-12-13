"""
Command-line interface for the Inform 7 decompiler, media extractor, linter, and tester.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Optional, Union

try:
    from importlib.metadata import version as _pkg_version
    PKG_VERSION = _pkg_version("uninform")
except Exception:
    PKG_VERSION = "0.2.0"
from uninform.blorb import detect_image_extension, is_blorb, parse_blorb
from uninform.glulx import parse_glulx
from uninform.zcode import parse_zcode
from uninform.analyzer import StoryAnalyzer
from uninform.codegen import decompile_to_source
from uninform.solver import Inform7Solver
from uninform.runner import DEFAULT_DFROTZ, DEFAULT_GLULXE, DifferentialTester, resolve_interpreter_paths
from uninform.compiler import DEFAULT_INFORM6_BIN, DEFAULT_NI_BIN, compile_source, resolve_toolchain_paths
from uninform.model import WorldModel
from uninform.regression import CorpusRegressionRunner
from uninform.package import export_project_bundle, count_bundle_assets


EXAMPLES_EPILOG = """examples:
  # Print decompiled Inform 7 source to stdout
  uninform story.zblorb

  # Save decompiled source to a file
  uninform story.zblorb -o story.ni

  # Export a complete Inform 7 project bundle (.inform + .materials with media)
  uninform story.zblorb --bundle ./output

  # Inspect story metadata, counts, and embedded Blorb media
  uninform story.zblorb --info

  # Extract only embedded Blorb cover art, figures, and sounds
  uninform story.zblorb --extract-media ./media

  # Check decompiled output for Inform 7 compile-readiness issues
  uninform story.zblorb --lint

  # Audit rule lifting coverage (substantive rules vs. fallback stubs)
  uninform story.zblorb --audit-stubs
"""


def load_model(file_path: Union[str, Path]) -> WorldModel:
    """Load and analyze a story package into a WorldModel."""
    file_path = Path(file_path)
    data = file_path.read_bytes()

    if is_blorb(data):
        pkg = parse_blorb(data)
        if pkg.story_format == "glulx":
            story = parse_glulx(pkg.story_data)
            analyzer = StoryAnalyzer(story, pkg)
            model = analyzer.analyze()
            model.blorb_pkg = pkg
            return model
        else:
            model = parse_zcode(pkg.story_data, blorb_pkg=pkg)
            model.blorb_pkg = pkg
            if pkg.metadata:
                model.metadata.title = pkg.metadata.get("title", model.metadata.title)
                model.metadata.author = pkg.metadata.get("author", model.metadata.author)
                model.metadata.headline = pkg.metadata.get("headline", model.metadata.headline)
                model.metadata.ifid = pkg.metadata.get("ifid", model.metadata.ifid)
                model.metadata.first_published = pkg.metadata.get("firstpublished", model.metadata.first_published)
                model.metadata.genre = pkg.metadata.get("genre", model.metadata.genre)
                model.metadata.description = pkg.metadata.get("description", model.metadata.description)
            return model
    elif data.startswith(b"Glul"):
        story = parse_glulx(data)
        analyzer = StoryAnalyzer(story)
        return analyzer.analyze()
    elif len(data) >= 4 and data[0] in (3, 4, 5, 6, 7, 8):
        return parse_zcode(data)
    else:
        raise ValueError(
            f"Unrecognized story format for '{file_path.name}'. "
            "Supported inputs: .zblorb, .gblorb, .z8, .z5, .ulx"
        )


def decompile_file(file_path: Union[str, Path], include_headings: bool = True) -> str:
    """Decompile a package or story file at file_path to Inform 7 source code."""
    model = load_model(file_path)
    return decompile_to_source(model, include_headings=include_headings)


def _print_story_info(file_path: Path, model: WorldModel) -> None:
    """Print a concise summary of a story file's metadata, world model, and media."""
    raw = file_path.read_bytes()
    pkg = getattr(model, "blorb_pkg", None)
    if pkg:
        fmt = f"Blorb ({pkg.story_format.upper()})"
        sb = pkg.story_data
    elif raw.startswith(b"Glul"):
        fmt = "Glulx"
        sb = raw
    else:
        fmt = f"Z-code v{raw[0]}"
        sb = raw

    extra = ""
    if sb and not sb.startswith(b"Glul") and len(sb) >= 24:
        serial = sb[18:24].decode("ascii", errors="replace")
        extra = f" (Z-v{sb[0]}, serial {serial})"

    print(f"File:     {file_path.name} ({len(raw):,} bytes)")
    print(f"Format:   {fmt}{extra}")
    if model.metadata.compiler:
        comp_parts = [model.metadata.compiler]
        if model.metadata.inform7_version:
            comp_parts.append(f"I7 {model.metadata.inform7_version}")
        if model.metadata.inform6_version:
            comp_parts.append(f"I6 {model.metadata.inform6_version}")
        if model.metadata.library_version:
            comp_parts.append(model.metadata.library_version)
        print(f"Compiler: {' / '.join(comp_parts)}")
    print(f"Title:    {model.metadata.title or 'Untitled'}")
    print(f"Author:   {model.metadata.author or 'Unknown'}")
    if model.metadata.headline:
        print(f"Headline: {model.metadata.headline}")
    if model.metadata.ifid:
        print(f"IFID:     {model.metadata.ifid}")
    print(
        f"World:    {len(model.rooms)} rooms, {len(model.doors)} doors, "
        f"{len(model.things)} things, {len(model.rules)} rules, {len(model.tables)} tables"
    )
    if pkg:
        pics = [r for r in pkg.resources if r.is_picture]
        snds = [r for r in pkg.resources if r.is_sound]
        dats = [r for r in pkg.resources if r.is_data]
        cover_s = "yes" if pkg.cover_image else "no"
        print(f"Media:    cover={cover_s}, {len(pics)} picture(s), {len(snds)} sound(s), {len(dats)} data chunk(s)")
    if model.metadata.compiler_warning:
        print(f"Warning:  {model.metadata.compiler_warning}")
    elif (
        sb
        and not sb.startswith(b"Glul")
        and len(model.rules) == 0
        and len(model.tables) == 0
        and not model.custom_actions
        and not model.custom_kinds
        and b"(Inform Parser)" not in sb
        and b"(property_numberspace_forcer)" not in sb
    ):
        print("Note:     Does not appear to be an Inform 7 story (likely Inform 6 or ZIL); Inform 7 recovery may be minimal.")


def _extract_media(file_path: Path, dest_dir: Path) -> None:
    """Extract Blorb cover art, figures, sounds, and data chunks into dest_dir."""
    raw = file_path.read_bytes()
    if not is_blorb(raw):
        raise ValueError(f"'{file_path.name}' is not a Blorb container (.zblorb/.gblorb); no embedded media to extract.")
    pkg = parse_blorb(raw)
    dest_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    if pkg.cover_image:
        ext = detect_image_extension(pkg.cover_image)
        (dest_dir / f"Cover{ext}").write_bytes(pkg.cover_image)
        written += 1

    for res in pkg.resources:
        if res.is_picture:
            sub = dest_dir / "Figures"
            sub.mkdir(parents=True, exist_ok=True)
            (sub / f"Figure {res.number}{res.extension}").write_bytes(res.data)
            written += 1
        elif res.is_sound:
            sub = dest_dir / "Sounds"
            sub.mkdir(parents=True, exist_ok=True)
            (sub / f"Sound {res.number}{res.extension}").write_bytes(res.data)
            written += 1
        elif res.is_data:
            sub = dest_dir / "Data"
            sub.mkdir(parents=True, exist_ok=True)
            (sub / f"Data {res.number}.dat").write_bytes(res.data)
            written += 1

    print(f"Extracted {written} media file(s) from '{file_path.name}' into {dest_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uninform",
        description="Decompile Inform 7 story packages (.zblorb, .gblorb, .z8, .z5, .ulx) into Inform 7 source code.",
        epilog=EXAMPLES_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", nargs="?", type=Path, help="Story file or Blorb package to decompile")
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {PKG_VERSION}")

    out_grp = parser.add_argument_group("Output options")
    out_grp.add_argument("-o", "--output", type=Path, metavar="FILE", help="Write decompiled Inform 7 source to FILE (default: stdout)")
    out_grp.add_argument(
        "-b", "--bundle", "-p", "--package", dest="package", type=Path, metavar="DIR",
        help="Export a full Inform 7 IDE bundle (.inform + .materials with extracted media) into DIR",
    )
    out_grp.add_argument("--extract-media", type=Path, metavar="DIR", help="Extract only embedded Blorb cover art, figures, and sounds into DIR")
    out_grp.add_argument("--json", action="store_true", help="Output extracted world model as JSON instead of Inform 7 source")
    out_grp.add_argument("--no-headings", action="store_true", help="Omit Chapter and Section headings in generated source")

    inspect_grp = parser.add_argument_group("Inspection & quality checks")
    inspect_grp.add_argument("--info", action="store_true", help="Show story metadata, world counts, and embedded Blorb media summary")
    inspect_grp.add_argument("--lint", action="store_true", help="Run static Inform 7 compile-readiness checks on the decompiled source")
    inspect_grp.add_argument("--audit-stubs", action="store_true", help="Audit rule lifting coverage (substantive rules vs. fallback stubs)")
    inspect_grp.add_argument("--audit-stubs-report", type=Path, metavar="FILE", help="Write Markdown rule stub audit report to FILE")
    inspect_grp.add_argument("--audit", action="store_true", help="Audit binary memory coverage and flag unmapped regions")
    inspect_grp.add_argument("--audit-report", type=Path, metavar="FILE", help="Write Markdown memory audit report to FILE")
    inspect_grp.add_argument("--audit-opcodes", action="store_true", help="Audit instruction-level opcode lifting across all rule routines")
    inspect_grp.add_argument("--audit-opcodes-report", type=Path, metavar="FILE", help="Write Markdown opcode audit report to FILE")

    test_grp = parser.add_argument_group("Solving & round-trip verification")
    test_grp.add_argument("--solve", action="store_true", help="Generate automated puzzle/exploration walkthroughs from the extracted model")
    test_grp.add_argument("--verify", action="store_true", help="Recompile and run differential playthrough checks (requires ni & inform6)")
    test_grp.add_argument("--recompiled", type=Path, metavar="FILE", help="Use an existing recompiled story file for --verify")
    test_grp.add_argument("--corpus", type=Path, metavar="DIR", help="Run batch regression suite across all story files in DIR")
    test_grp.add_argument("--report", type=Path, metavar="FILE", help="Write Markdown corpus regression report to FILE")
    test_grp.add_argument(
        "--mode", choices=["all", "minimal", "expansive", "adversarial", "dialogue", "fuzz"],
        default="all", help="Walkthrough search mode for --solve/--verify (default: all)",
    )
    test_grp.add_argument("--fuzz-turns", type=int, default=40, help="Turn count for fuzz mode (default: 40)")
    test_grp.add_argument("--seed", type=int, default=42, help="Random seed for fuzz mode (default: 42)")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # 0. Corpus regression mode
    if args.corpus:
        reg_runner = CorpusRegressionRunner()
        summary = reg_runner.run_corpus(
            targets=[args.corpus],
            mode=args.mode,
            seed=args.seed,
            max_fuzz_turns=args.fuzz_turns,
        )
        report_md = summary.format_markdown_report()
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(report_md, encoding="utf-8")
            print(f"Regression report saved to {args.report}")
        else:
            print(report_md)
        if not summary.all_passed:
            sys.exit(3)
        return

    if not args.input:
        parser.print_help(sys.stderr)
        sys.exit(1)

    if not args.input.is_file():
        sys.stderr.write(f"Error: Input file '{args.input}' not found.\n")
        sys.exit(1)

    # Media-only extraction mode (fast path, no full decompile needed)
    if args.extract_media:
        try:
            _extract_media(args.input, args.extract_media)
        except Exception as e:
            sys.stderr.write(f"Error: {e}\n")
            sys.exit(2)
        return

    # Audit modes
    if args.audit or args.audit_report:
        from uninform.audit import audit_story
        audit_rep = audit_story(args.input.read_bytes())
        if args.audit_report:
            args.audit_report.parent.mkdir(parents=True, exist_ok=True)
            args.audit_report.write_text(audit_rep.format_markdown(), encoding="utf-8")
            print(f"Memory audit report saved to {args.audit_report}")
        else:
            print(audit_rep.format_cli())
        return

    if args.audit_opcodes or args.audit_opcodes_report:
        from uninform.audit import audit_opcode_lifting
        op_rep = audit_opcode_lifting(args.input.read_bytes())
        if args.audit_opcodes_report:
            args.audit_opcodes_report.parent.mkdir(parents=True, exist_ok=True)
            args.audit_opcodes_report.write_text(op_rep.format_markdown(), encoding="utf-8")
            print(f"Opcode audit report saved to {args.audit_opcodes_report}")
        else:
            print(op_rep.format_cli())
        return

    if args.audit_stubs or args.audit_stubs_report:
        from uninform.audit import audit_rule_stubs
        stub_rep = audit_rule_stubs(args.input.read_bytes())
        if args.audit_stubs_report:
            args.audit_stubs_report.parent.mkdir(parents=True, exist_ok=True)
            args.audit_stubs_report.write_text(stub_rep.format_markdown(), encoding="utf-8")
            print(f"Rule stub audit report saved to {args.audit_stubs_report}")
        else:
            print(stub_rep.format_cli())
        return

    if args.verify:
        is_z_in = args.input.suffix.lower() in (".z5", ".z8", ".zblorb")
        if not args.recompiled:
            ni_bin, _, i6_bin = resolve_toolchain_paths()
            if ni_bin is None:
                sys.stderr.write(f"Error: Inform 7 compiler 'ni' not found at {DEFAULT_NI_BIN} or on PATH.\n")
                sys.exit(2)
            if i6_bin is None:
                sys.stderr.write(f"Error: Inform 6 compiler not found at {DEFAULT_INFORM6_BIN} or on PATH.\n")
                sys.exit(2)
        glulxe_bin, dfrotz_bin = resolve_interpreter_paths()
        interp_bin = dfrotz_bin if is_z_in else glulxe_bin
        interp_name = "dfrotz" if is_z_in else "glulxe"
        if interp_bin is None:
            default_interp = DEFAULT_DFROTZ if is_z_in else DEFAULT_GLULXE
            sys.stderr.write(f"Error: Interpreter '{interp_name}' not found at {default_interp} or on PATH.\n")
            sys.exit(2)

    try:
        model = load_model(args.input)

        # Quick info mode
        if args.info:
            _print_story_info(args.input, model)
            return

        if model.metadata.compiler_warning:
            sys.stderr.write(f"Warning: {model.metadata.compiler_warning}\n")

        # Compile-readiness lint mode
        if args.lint:
            from uninform.lint import validate_i7_source
            src = decompile_to_source(model, include_headings=not args.no_headings)
            lr = validate_i7_source(src, args.input.name)
            if lr.is_clean:
                print(f"OK: '{args.input.name}' passed static Inform 7 compile-readiness checks (0 issues, {len(src.splitlines())} lines).")
                return
            print(f"WARN: '{args.input.name}' has {lr.total_issues} compile-readiness issue(s):")
            for k, v in lr.issue_counts.items():
                if v > 0:
                    print(f"  - {k}: {v}")
            sys.exit(3)

        # Solution walkthrough mode
        if args.solve:
            solver = Inform7Solver(model)
            walks = solver.find_all_walkthroughs(mode=args.mode, seed=args.seed, max_fuzz_turns=args.fuzz_turns)
            print(f"=== Walkthroughs for '{args.input.name}' [{args.mode} mode] ({len(walks)} paths found) ===\n")
            for i, w in enumerate(walks, 1):
                print(f"Path {i}: {w.name} [{w.goal_type}]")
                print(f"  Description: {w.description}")
                print(f"  Commands ({len(w.commands)} turns):")
                print(f"    {' -> '.join(w.commands)}\n")
            return

        # Differential verification mode
        if args.verify:
            solver = Inform7Solver(model)
            walks = solver.find_all_walkthroughs(mode=args.mode, seed=args.seed, max_fuzz_turns=args.fuzz_turns)
            if not walks:
                print(f"No solvable walkthrough paths found for '{args.input.name}' in '{args.mode}' mode.")
                return

            temp_dir_ctx = None
            if args.recompiled:
                recompiled_path = args.recompiled
            else:
                print("Decompiling and recompiling story for differential verification...")
                decompiled_source = decompile_to_source(model)
                temp_dir_ctx = tempfile.TemporaryDirectory()
                fmt = "z8" if args.input.suffix.lower() in (".z5", ".z8", ".zblorb") else "glulx"
                recompiled_path = compile_source(decompiled_source, target_format=fmt, build_dir=Path(temp_dir_ctx.name))
                print(f"Recompiled story to {recompiled_path.name}\n")

            tester = DifferentialTester()
            overall_pass = True
            for w in walks:
                report = tester.compare(args.input, recompiled_path, w)
                print("=" * 60)
                print(report.summary)
                for step in report.step_comparisons:
                    mark = "✓" if step.is_match else "✗"
                    rm_info = f" -> {step.recompiled_room}" if step.recompiled_room else ""
                    print(f"  {mark} Turn {step.step:02d} [{step.command}]{rm_info}")
                    if not step.is_match:
                        print(f"     DISCREPANCY: {step.discrepancy}")
                print()
                if not report.matches:
                    overall_pass = False

            if overall_pass:
                print("VERIFICATION COMPLETE: ALL PATHS 100% FUNCTIONALLY IDENTICAL.")
            else:
                print("VERIFICATION FAILED: Discrepancies detected between original and recompiled game.")
                sys.exit(3)
            return

        # Project bundle export mode
        if args.package:
            pkg_ref = getattr(model, "blorb_pkg", None)
            if (pkg_ref and pkg_ref.story_format == "zcode") or args.input.suffix.lower() in (".z5", ".z8", ".zblorb"):
                story_hdr = pkg_ref.story_data if pkg_ref else args.input.read_bytes()[:1]
                fmt = "z5" if (story_hdr and story_hdr[0] == 5) or args.input.suffix.lower() == ".z5" else "z8"
            else:
                fmt = "glulx"
            inform_dir, mat_dir = export_project_bundle(
                model=model,
                output_path=args.package,
                blorb_pkg=getattr(model, "blorb_pkg", None),
                target_format=fmt,
                include_headings=not args.no_headings,
            )
            total_rules = len(model.rules)
            empty_rules = sum(
                1 for r in model.rules
                if not r.body_text and not r.code_actions and not r.multiline_body and not r.end_story and not r.is_unlikely
            )
            lifted_rules = total_rules - empty_rules
            cov = (lifted_rules / total_rules * 100.0) if total_rules > 0 else 100.0

            print("Exported Inform 7 project bundle:")
            print(f"  Project:   {inform_dir.name}")
            print(f"  Bundle:    {inform_dir}")
            print(f"  Source:    {inform_dir / 'Source' / 'story.ni'} ({lifted_rules}/{total_rules} rules lifted, {cov:.1f}% body coverage)")
            uuid_file = inform_dir / "uuid.txt"
            if uuid_file.is_file():
                print(f"  UUID:      {uuid_file.read_text(encoding='utf-8').strip()}")
            settings_file = inform_dir / "Settings.plist"
            if settings_file.is_file():
                print(f"  Settings:  {settings_file} ({fmt.upper()})")
            if mat_dir and mat_dir.is_dir():
                asset_count = count_bundle_assets(mat_dir)
                print(f"  Materials: {mat_dir} ({asset_count} multimedia asset(s) extracted)")

            if args.output:
                output_str = decompile_to_source(model, include_headings=not args.no_headings)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(output_str, encoding="utf-8")
                print(f"  Copy:      {args.output}")
            return

        # JSON dump mode
        if args.json:
            out_dict = {
                "metadata": {
                    "title": model.metadata.title,
                    "author": model.metadata.author,
                    "headline": model.metadata.headline,
                    "ifid": model.metadata.ifid,
                },
                "rooms": {name: {"description": r.description, "exits": r.exits} for name, r in model.rooms.items()},
                "doors": {name: {"room_a": d.room_a, "room_b": d.room_b, "key": d.matching_key, "locked": d.is_locked} for name, d in model.doors.items()},
                "things": {name: {"kind": t.kind, "location": t.location, "enterable": t.is_enterable, "fixed": t.is_fixed_in_place} for name, t in model.things.items()},
                "player_start": model.player.start_location,
                "rules": [{"heading": r.heading, "say": r.body_text} for r in model.rules],
            }
            output_str = json.dumps(out_dict, indent=2)
        else:
            output_str = decompile_to_source(model, include_headings=not args.no_headings)

        # Standard decompile output
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output_str, encoding="utf-8")
            total_rules = len(model.rules)
            empty_rules = sum(
                1 for r in model.rules
                if not r.body_text and not r.code_actions and not r.multiline_body and not r.end_story and not r.is_unlikely
            )
            lifted_rules = total_rules - empty_rules
            cov = (lifted_rules / total_rules * 100.0) if total_rules > 0 else 100.0
            print(f"Decompiled to {args.output} ({lifted_rules}/{total_rules} rules lifted, {cov:.1f}% body coverage)")
        else:
            sys.stdout.write(output_str)

    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        sys.exit(2)


if __name__ == "__main__":
    main()
