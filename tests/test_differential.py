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
