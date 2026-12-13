# uninform

[![CI](https://github.com/krazyfencerfrog/uninform/actions/workflows/ci.yml/badge.svg)](https://github.com/krazyfencerfrog/uninform/actions/workflows/ci.yml)

An independent, pure-Python decompiler that turns compiled **Inform 7** interactive fiction story files (`.zblorb`, `.gblorb`, `.z8`, `.z5`, `.z3`, `.ulx`) back into readable Inform 7 source code (`story.ni`) and project bundles (`.inform` + `.materials`).

> **Note:** This is an independent open-source project and is not affiliated with or endorsed by Graham Nelson or the Inform 7 development team.

## Quick Start

Requires **Python 3.10+** (zero third-party runtime dependencies).

```bash
git clone https://github.com/krazyfencerfrog/uninform.git
cd uninform
pip install -e .
```

Decompile a story file:

```bash
# Save Inform 7 source to a file
uninform story.zblorb -o story.ni

# Export a full Inform 7 IDE project (.inform + .materials with extracted cover/images/sounds)
uninform story.zblorb --bundle ./output

# Inspect metadata, room/rule counts, and embedded media without dumping code
uninform story.zblorb --info
```

*(You can also run it without installing via `python3 -m uninform story.zblorb -o story.ni`.)*

## Common Commands

| Task | Command |
|---|---|
| Print decompiled source to stdout | `uninform story.zblorb` |
| Save decompiled source to `story.ni` | `uninform story.zblorb -o story.ni` |
| Export `.inform` + `.materials` bundle | `uninform story.zblorb --bundle ./out` |
| Extract only Blorb images, audio, & cover art | `uninform story.zblorb --extract-media ./media` |
| Inspect story metadata & resource counts | `uninform story.zblorb --info` |
| Export extracted world model as JSON | `uninform story.zblorb --json -o world.json` |
| Check output for Inform 7 syntax/declaration issues | `uninform story.zblorb --lint` |
| Audit rule lifting coverage (non-stub %) | `uninform story.zblorb --audit-stubs` |
| Generate automated exploration walkthroughs | `uninform story.zblorb --solve [--mode all\|minimal\|expansive\|adversarial\|dialogue\|fuzz]` |
| Recompile & run differential playthrough test* | `uninform story.zblorb --verify [--mode all]` |

*\*`--verify` requires the Inform 7 (`ni`, build `6M62`) and Inform 6 (`inform6`) compilers plus an interpreter (`dfrotz` or `glulxe`). Binaries are resolved from `UNINFORM_NI_BIN`, `UNINFORM_INTERNAL_DIR`, `UNINFORM_INFORM6_BIN`, `UNINFORM_GLULXE`, and `UNINFORM_DFROTZ`, a local gitignored `toolchain/` directory, or `PATH`.*

## What It Recovers

- **World & Geography**: Rooms, regions, descriptions, 12-way compass and custom directions, two-sided doors, locks, matching keys, containers, supporters, people, scenery, multi-level custom sub-kinds and assemblies, inherited properties, and name-collision sanitization.
- **Rules, Activities & Control Flow**: Basic-block CFG + post-dominator + natural-loop lifters (`zcode_cfg.py` and `glulx_cfg.py`) reconstruct `if` / `otherwise:` branches, `repeat` / `while` loops, `say` prose (inline `[if ...]`, adaptive viewpoint/tense, pluralization), `now` state changes, timed events, `Global_Vars` slots, `MStack` action variables (`Setting action variables`), activities, custom rulebooks, NPC persuasion, parser recovery (`supplying a missing noun`), raw Inform 6 helper routines, and `end the story` outcomes.
- **Data Structures & Grammar**: Data tables (`Table of ...`) with row/cell mutations, dynamic lists, indexed text and regular-expression matching, relations, command rewriting, `Understand ... as ...` directives (including slash alternatives, optional filler tokens, and conversation verbs), and helper `To ...` phrases.
- **Multi-Version Z-Machine, Glulx 3.1.3 & Inform 10**: Supports Z-machine v3/v5/v8 (including ZSCII 10-bit escapes, custom alphabets/Unicode tables, abbreviations, streams, and header flags), full Glulx 3.1.3 opcode coverage (including IEEE-754 single- and double-precision real numbers), and Inform 7 `6L38`/`6M62` as well as Inform 10 (`v10.1` / Inter) Glulx and Z-code builds; extracts Blorb cover art (`Fspc`), figures (`PNG`/`JPEG`), audio (`OGG`/`AIFF`), alt-text (`RDes`), and scaling metadata (`Reso`); lifts screen, typography, status-line, and audio commands.
- **Standard Extension Detection**: Automatically detects 12 common Inform 7 extensions (including *Locksmith*, *Basic Help Menu*, *Complex Listing*, *Glulx Text Effects*, *Epistemology*, *Conversation Framework*, *Rideable Vehicles*, and more), emits clean `Include ...` directives, and strips extension boilerplate.
- **Release-Mode Rule Discovery**: Falls back to walking compiled RAM rulebook pointer arrays when rule-name strings are stripped in release builds.

## What Cannot Be Recovered

Inform 7 discards some source-only information during compilation, so no decompiler can restore:

- Author comments, formatting, and original `Volume` / `Book` / `Chapter` / `Section` organization
- Local variable names (`let X be ...`) or stripped rule/phrase names in release builds
- Exact stylistic phrasing where multiple Inform 7 sentences compile to identical bytecode

## How It Works

1. **Container & VM Parsing** (`blorb.py`, `zcode.py`, `glulx.py`): Unpacks Blorb resources/metadata and parses the VM object tree, properties, strings, dictionary, grammar, and rule tables.
2. **World & Symbol Analysis** (`analyzer.py`, `tables.py`, `extensions.py`): Builds a structured `WorldModel`, dynamically discovers compiler-build globals and veneer routines without story-specific hardcoding, and detects standard Inform 7 extensions.
3. **Bytecode & CFG Lifting** (`lifter_common.py`, `zcode_lifter.py`, `glulx_lifter.py`, `zcode_cfg.py`, `glulx_cfg.py`): Converts Z-code and Glulx routines into structured Inform 7 statements and control flow.
4. **Source & Bundle Generation** (`codegen.py`, `package.py`, `lint.py`): Emits clean `story.ni`, writes `.inform` / `.materials` bundles, and validates compile-readiness.

## Development & Testing

```bash
pip install -e ".[dev]"
pytest -v
```

Twelve original Inform 7 examples live in `examples/` (ranging from small mechanics tests like `LockedDoor.ni`, `LanternToggle.ni`, and `ScoringQuest.ni` to multi-room feature suites like `ClockworkObservatory.ni` and `EdgeCaseBazaar.ni`). Optional compiler/interpreter integration tests automatically skip if external binaries (`ni`, `inform6`, `glulxe`, `dfrotz`) are not present locally, while GitHub Actions (`.github/workflows/ci.yml`) runs pure-Python tests across Linux, macOS, and Windows plus a full zero-skip integration suite on Ubuntu. For batch evaluation and output-quality auditing against a local gitignored story directory, see `scripts/benchmark_corpus.py` and `scripts/run_corpus_regression.py`.

## License & Responsible Use

Released under the [MIT License](LICENSE).

`uninform` is a general-purpose reverse-engineering and preservation tool for open Interactive Fiction formats (Z-machine, Glulx, and Blorb). Users are responsible for respecting the copyright and license terms of any third-party story files they inspect and should not redistribute decompiled source code or extracted media from copyrighted works without permission.
