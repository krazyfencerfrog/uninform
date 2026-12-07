"""
Turn-by-turn differential playthrough tests.
"""

from pathlib import Path
import shutil
import pytest

from uninform.compiler import compile_source, resolve_toolchain_paths
from uninform.analyzer import StoryAnalyzer
from uninform.codegen import decompile_to_source
from uninform.glulx import parse_glulx
from uninform.zcode import parse_zcode
from uninform.solver import Inform7Solver
from uninform.runner import GameRunner, DifferentialTester, DEFAULT_GLULXE, DEFAULT_DFROTZ

NI_BIN, _, I6_BIN = resolve_toolchain_paths()
GLULXE_BIN = DEFAULT_GLULXE if DEFAULT_GLULXE.is_file() else (Path(shutil.which("glulxe")) if shutil.which("glulxe") else None)
DFROTZ_BIN = DEFAULT_DFROTZ if DEFAULT_DFROTZ.is_file() else (Path(shutil.which("dfrotz")) if shutil.which("dfrotz") else None)


@pytest.mark.skipif(not GLULXE_BIN or not NI_BIN or not I6_BIN, reason="glulxe or ni toolchain missing")
def test_differential_lethal_item_and_modes(tmp_path):
    """Test differential parity with lethal items and multi-mode coverage."""
    src = """
"Minefield" by "Explorer"

The Clearing is a room. "A quiet clearing in the woods."
The Safe Haven is north of the Clearing. "A safe shelter."

The apple is in the Clearing. It is edible.
The stick of dynamite is in the Clearing.

After taking the stick of dynamite:
\tend the story saying "Boom! You exploded!".
"""
    orig_ulx = compile_source(src, target_format="glulx", build_dir=tmp_path / "orig")
    story = parse_glulx(orig_ulx.read_bytes())
    model = StoryAnalyzer(story).analyze()

    assert any(r.end_story and "dynamite" in r.heading for r in model.rules)

    decomp_src = decompile_to_source(model)
    recomp_ulx = compile_source(decomp_src, target_format="glulx", build_dir=tmp_path / "recomp")

    solver = Inform7Solver(model)
    assert "stick of dynamite" in solver.terminal_items

    tester = DifferentialTester(runner=GameRunner(glulxe_path=GLULXE_BIN))
    for mode in ["minimal", "expansive", "adversarial"]:
        walks = solver.find_all_walkthroughs(mode=mode)
        assert len(walks) >= 1
        for w in walks:
            report = tester.compare(orig_ulx, recomp_ulx, w)
            assert report.matches, f"Discrepancy in mode '{mode}':\n{report.summary}"


@pytest.mark.skipif(not DFROTZ_BIN or not NI_BIN or not I6_BIN, reason="dfrotz or ni toolchain missing")
def test_z8_banner_pagination_dict_aliases_and_teleport_differential(tmp_path):
    """Verify full Z8 differential parity across long banners, teleport doors, dict aliases, and carry limits."""
    long_intro = " ".join(f"Line {i} of the ancient chronicle unfolds before the keeper." for i in range(1, 22))
    src = f"""
"Lantern Keep" by SynthTester

When play begins:
\tsay "{long_intro}";
\tsay paragraph break.

The carrying capacity of the player is 1.

The Courtyard is a room. "A windswept stone courtyard."
The Crypt is a room. "Cold limestone arches disappear into gloom."

The stone panel is a closed unopenable door. It is east of the Courtyard and west of the Crypt.
The brass storm lantern is in the Courtyard.
The copper seal is in the Courtyard.
The iron anvil is in the Courtyard.
The stone water basin is fixed in place in the Courtyard.

Instead of pushing the stone panel:
\tmove the player to the Crypt;
\tsay "The stone panel slides aside, revealing the stairs down."

Instead of taking the iron anvil:
\tsay "The anvil is far too heavy to budge."

After going to the Crypt:
\tend the story finally saying "You reached the Crypt!".
"""
    orig_z8 = compile_source(src, target_format="z8", build_dir=tmp_path / "orig")
    model = parse_zcode(orig_z8.read_bytes())

    decomp_src = decompile_to_source(model)
    recomp_z8 = compile_source(decomp_src, target_format="z8", build_dir=tmp_path / "recomp")

    solver = Inform7Solver(model)
    assert "iron anvil" in solver.blocked_take_items
    tester = DifferentialTester(runner=GameRunner(dfrotz_path=DFROTZ_BIN))
    for mode in ["minimal", "expansive", "adversarial", "fuzz"]:
        walks = solver.find_all_walkthroughs(mode=mode)
        assert len(walks) >= 1
        for w in walks:
            report = tester.compare(orig_z8, recomp_z8, w)
            assert report.matches, f"Z8 discrepancy in mode '{mode}':\n{report.summary}"


@pytest.mark.skipif(not GLULXE_BIN or not NI_BIN or not I6_BIN, reason="glulxe or ni toolchain missing")
def test_glulx_tables_dialogue_and_locked_door_differential(tmp_path):
    """Verify Glulx differential parity with locked doors, containers, tables, dialogue rules, and carry limits."""
    src = """
"Harbor Watchtower" by SynthTester

The carrying capacity of the player is 1.

The Pier is a room. "Timber planks creak above dark harbor water."
The Watchtower is a room. "Glass lenses overlook the bay."

The iron gate is a locked door. It is north of the Pier and south of the Watchtower.
The silver key unlocks the iron gate.

The wooden chest is an openable closed container in the Pier. It is fixed in place.
The silver key is in the wooden chest.
The rope coil is in the Pier.

The bronze sentry is a person in the Watchtower.

Table of Signals
codeword (text)\tmeaning (text)\tpriority (number)
"solstice"\t"Raise the lantern"\t1
"equinox"\t"Sound the horn"\t2

Instead of answering the bronze sentry that "solstice":
\tsay "The sentry salutes and opens the inner logbook.";
\tend the story finally saying "Watchtower cleared!".
"""
    orig_ulx = compile_source(src, target_format="glulx", build_dir=tmp_path / "orig")
    story = parse_glulx(orig_ulx.read_bytes())
    model = StoryAnalyzer(story).analyze()

    assert any(t.name == "Table of Signals" for t in model.tables)
    decomp_src = decompile_to_source(model)
    recomp_ulx = compile_source(decomp_src, target_format="glulx", build_dir=tmp_path / "recomp")

    solver = Inform7Solver(model)
    tester = DifferentialTester(runner=GameRunner(glulxe_path=GLULXE_BIN))
    for mode in ["minimal", "expansive", "adversarial", "dialogue"]:
        walks = solver.find_all_walkthroughs(mode=mode)
        assert len(walks) >= 1
        for w in walks:
            report = tester.compare(orig_ulx, recomp_ulx, w)
            assert report.matches, f"Glulx discrepancy in mode '{mode}':\n{report.summary}"

