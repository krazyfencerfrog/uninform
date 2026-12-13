"""
Unit tests for the Glulx bytecode disassembler and semantic rule lifter.
"""

from pathlib import Path
import shutil
import pytest

from uninform.glulx import parse_glulx
from uninform.bytecode import GlulxLifter, GLULX_OPCODES
from uninform.compiler import compile_source, resolve_toolchain_paths

NI_BIN, _, I6_BIN = resolve_toolchain_paths()
HAS_INFORM_TOOLCHAIN = NI_BIN is not None and I6_BIN is not None


def compile_i7_story(src: str, tmp_path: Path) -> Path:
    return compile_source(src, target_format="glulx", build_dir=tmp_path)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_glulx_opcode_coverage():
    """Verify standard opcodes and operands are mapped in GLULX_OPCODES."""
    assert GLULX_OPCODES[0x00] == ("nop", 0)
    assert GLULX_OPCODES[0x10] == ("add", 3)
    assert GLULX_OPCODES[0x20] == ("jump", 1)
    assert GLULX_OPCODES[0x22] == ("jz", 2)
    assert GLULX_OPCODES[0x24] == ("jeq", 3)
    assert GLULX_OPCODES[0x30] == ("call", 3)
    assert GLULX_OPCODES[0x31] == ("return", 1)
    assert GLULX_OPCODES[0x72] == ("streamstr", 1)






@pytest.mark.skipif(not HAS_INFORM_TOOLCHAIN, reason="Inform 7 toolchain not found")
def test_lifter_containment_and_attribute_branch(tmp_path):
    """Verify lifting of general 'if the player carries X: ... otherwise: ...' branching rules."""
    from uninform.compiler import compile_source
    from uninform.analyzer import StoryAnalyzer
    from uninform.codegen import decompile_to_source

    src = """
"Branching Story" by Test Author

The Armory is a room. "An ancient stone armory."
The heavy chest is a container in the Armory. It is fixed in place.
The iron key is in the Armory. "An iron key lies here."

Instead of opening the heavy chest:
\tif the player carries the iron key:
\t\tnow the heavy chest is open;
\t\tsay "You turn the iron key and the heavy chest swings open.";
\totherwise:
\t\tsay "The heavy chest is firmly locked shut."
"""

    ulx_path = compile_source(src, build_dir=tmp_path / "branching")
    story = parse_glulx(ulx_path.read_bytes())
    analyzer = StoryAnalyzer(story)
    model = analyzer.analyze()
    decomp_src = decompile_to_source(model)

    assert "if the player carries the iron key:" in decomp_src
    assert "now the heavy chest is open;" in decomp_src
    assert "You turn the iron key and the heavy chest swings open." in decomp_src
    assert "otherwise:" in decomp_src
    assert "The heavy chest is firmly locked shut." in decomp_src


@pytest.mark.skipif(not HAS_INFORM_TOOLCHAIN, reason="Inform 7 toolchain not found")
def test_lifter_multi_condition_branch(tmp_path):
    """Verify lifting of compound 'if A and B: ... otherwise: ...' branching rules."""
    from uninform.compiler import compile_source
    from uninform.analyzer import StoryAnalyzer
    from uninform.codegen import decompile_to_source

    src = """
"Multi-Condition Story" by Test Author

The Armory is a room. "An ancient stone armory."
The heavy chest is a container in the Armory. It is fixed in place. It is closed.
The iron key is in the Armory. "An iron key lies here."
The bronze coin is in the Armory.

Instead of opening the heavy chest:
\tif the player carries the iron key and the player carries the bronze coin:
\t\tnow the heavy chest is open;
\t\tsay "You use both keys and open the chest.";
\totherwise:
\t\tsay "You need both the key and the coin."
"""

    ulx_path = compile_source(src, build_dir=tmp_path / "multi_branch")
    story = parse_glulx(ulx_path.read_bytes())
    analyzer = StoryAnalyzer(story)
    model = analyzer.analyze()
    decomp_src = decompile_to_source(model)

    assert "if the player carries the iron key and the player carries the bronze coin:" in decomp_src
    assert "now the heavy chest is open;" in decomp_src
    assert "You use both keys and open the chest." in decomp_src
    assert "otherwise:" in decomp_src
    assert "You need both the key and the coin." in decomp_src






def test_batch16_bytecode_module_split_exports():
    """Batch 16: verify GlulxLifter, ZCodeLifter, and shared helpers live in dedicated modules with backwards-compatible re-exports."""
    import uninform.bytecode as bc
    import uninform.glulx_lifter as gl
    import uninform.zcode_lifter as zl
    import uninform.lifter_common as lc

    assert bc.GlulxLifter is gl.GlulxLifter
    assert bc.GLULX_OPCODES is gl.GLULX_OPCODES
    assert bc.GlulxInstruction is gl.GlulxInstruction
    assert bc.GlulxOperand is gl.GlulxOperand
    assert bc.ZCodeLifter is zl.ZCodeLifter
    assert bc.get_zcode_op_name is zl.get_zcode_op_name
    assert bc.LiftedRule is lc.LiftedRule
    assert bc._conjugate_verb_tag is lc._conjugate_verb_tag
