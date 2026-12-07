# AGENTS.md

Repository guidance for coding agents working in `uninform`.

## Project Scope & Clean-Room Rules
- **Never commit third-party copyrighted story assets**: Do not add `.z5`, `.z8`, `.ulx`, `.zblorb`, `.gblorb`, extracted media, game prose, room/item names, or puzzle solutions from external stories into `uninform/`, `tests/`, or `examples/`.
- **All tests must remain strictly synthetic**: Build minimal in-memory `WorldModel` fixtures, synthetic Z-code/Glulx byte arrays, or original Inform 7 snippets compiled at test time under `tmp_path`.
- **Generic fixes only**: Every decompiler, CFG lifter, solver, or differential-runner fix must handle general Inform 7 / Inform 6 / VM patterns rather than hardcoding story-specific strings or IDs.

## Architecture & Packaging Constraints
- **Zero runtime dependencies**: Keep `dependencies = []` in `pyproject.toml` (Python `>=3.10` standard library only).
- **Cross-platform I/O**: Pass explicit `encoding="utf-8"` on all `read_text`, `write_text`, and `subprocess.run(..., text=True)` calls so Windows (`cp1252` default) behaves identically to Linux and macOS.
- **Interpreter & compiler resolution**: Resolve `ni` (`6M62`), `Internal/`, `inform6`, `glulxe`, and `dfrotz` via `uninform.compiler.resolve_toolchain_paths` and `uninform.runner.resolve_interpreter_paths` (checking explicit args, `UNINFORM_*` env vars, gitignored `toolchain/`, and `PATH`). Pass `-m` to `dfrotz` to suppress `***MORE***` pagination.

## Testing & CI
- Local test command: `pytest -v tests/`
- GitHub Actions (`.github/workflows/ci.yml`) runs:
  - `cross-platform`: pure-Python suite across `ubuntu-latest`, `macos-latest`, and `windows-latest` (Python `3.10` and `3.12`).
  - `integration-ubuntu`: full suite with cached `ni`, `inform6`, `glulxe`, and `dfrotz` on `ubuntu-latest`, failing if any test is skipped.
- Guard compiler/interpreter tests with `resolve_toolchain_paths()` / `resolve_interpreter_paths()` so they skip cleanly on machines without the Inform toolchain and run unskipped in `integration-ubuntu`.
