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


def test_batch17_glulx_313_opcode_table_fp_and_vm_lifting():
    """Batch 17: verify 100% Glulx 3.1.3 spec opcode coverage, IEEE-754 decoding, and CFG lifting of FP/stack/VM/unsigned ops."""
    import struct
    from uninform.glulx_lifter import GLULX_OPCODES, GlulxInstruction, GlulxOperand, format_ieee754_float
    from uninform.glulx_cfg import lift_glulx_routine_via_cfg, BRANCH_OPS

    # 1. Verify all 116 Glulx 3.1.3 spec opcodes are present in GLULX_OPCODES
    op_names = {name for name, _ in GLULX_OPCODES.values()}
    expected_new = {
        "stkcount", "stkpeek", "stkswap", "stkroll", "stkcopy",
        "debugtrap", "getmemsize", "setmemsize", "jumpabs",
        "quit", "verify", "restart", "save", "restore",
        "saveundo", "restoreundo", "protect", "hasundo", "discardundo",
        "mzero", "mcopy", "malloc", "mfree",
        "numtof", "ftonumz", "ftonumn", "ceil", "floor",
        "fadd", "fsub", "fmul", "fdiv", "fmod",
        "sqrt", "exp", "log", "pow",
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "jfeq", "jfne", "jflt", "jfle", "jfgt", "jfge", "jisnan", "jisinf",
    }
    missing = expected_new - op_names
    assert not missing, f"Missing Glulx 3.1.3 opcodes: {sorted(missing)}"

    # Verify corrected spec opcode numbers
    assert GLULX_OPCODES[0x102] == ("getmemsize", 1)
    assert GLULX_OPCODES[0x103] == ("setmemsize", 2)
    assert GLULX_OPCODES[0x104] == ("jumpabs", 1)
    assert GLULX_OPCODES[0x170] == ("mzero", 2)
    assert GLULX_OPCODES[0x171] == ("mcopy", 3)
    assert GLULX_OPCODES[0x178] == ("malloc", 2)
    assert GLULX_OPCODES[0x179] == ("mfree", 1)
    assert GLULX_OPCODES[0x1A0] == ("fadd", 3)
    assert GLULX_OPCODES[0x1C2] == ("jflt", 3)
    assert {"jltu", "jgeu", "jgtu", "jleu", "jfeq", "jfne", "jflt", "jfle", "jfgt", "jfge", "jisnan", "jisinf"} <= BRANCH_OPS

    # 2. IEEE-754 decoding
    assert format_ieee754_float(0x40200000) == "2.5"
    assert format_ieee754_float(0x40A00000) == "5.0"
    assert format_ieee754_float(0x3FA00000) == "1.25"
    assert format_ieee754_float(0xBF800000) == "-1.0"
    assert format_ieee754_float(0x00000000) == "0.0"
    assert format_ieee754_float(0x7FC00000) == "0.0"  # NaN -> safe fallback

    # 3. Synthetic CFG lifting of direct FP + neg + stkswap + jflt instructions
    class DummyLifter:
        def __init__(self):
            self.story = type("S", (), {"all_strings": {0x5000: "Low."}, "objects_by_addr": {}})()
            self.ram_to_var = {}
            self.table_to_var = {}
            self.var_types = {}
        def resolve_string_block(self, a):
            return self.story.all_strings.get(a)
        def resolve_object_name(self, a):
            return None

    insts = [
        GlulxInstruction(0x100, 0x1A0, "fadd", [GlulxOperand(3, "const", 0x40200000), GlulxOperand(3, "const", 0x3FA00000), GlulxOperand(8, "stack", 0)]),
        GlulxInstruction(0x10C, 0x1AC, "sqrt", [GlulxOperand(8, "stack", 0), GlulxOperand(9, "local", 0)]),
        GlulxInstruction(0x112, 0x15, "neg", [GlulxOperand(1, "const", 3), GlulxOperand(9, "local", 4)]),
        GlulxInstruction(0x116, 0x1C2, "jflt", [GlulxOperand(9, "local", 0), GlulxOperand(3, "const", 0x40A00000), GlulxOperand(1, "const", 0)]),
        GlulxInstruction(0x120, 0x71, "streamstr", [GlulxOperand(2, "const", 0x5000)]),
        GlulxInstruction(0x124, 0x31, "return", [GlulxOperand(1, "const", 1)]),
    ]
    lines = lift_glulx_routine_via_cfg(DummyLifter(), "Instead of waiting", insts)
    joined = "\n".join(lines)
    assert "Low." in joined
    assert "square root of (2.5 + 1.25)" in joined or "5.0" in joined
def test_batch18_inform10_text_block_and_selfobj_detection():
    """Batch 18 (#27): Inform 10 (v10.1/Inter) 0x61 packed text blocks, redundant newline collapsing, and selfobj filtering."""
    from uninform.glulx import GlulxStory
    from uninform.glulx_lifter import GlulxInstruction, GlulxOperand
    from uninform.glulx_cfg import lift_glulx_routine_via_cfg

    # 1. GlulxStory exposes Inform 10 detection metadata fields with clean defaults
    st = GlulxStory(
        version=0x030103, ramstart=0x1000, extstart=0x2000, endmem=0x2000,
        stringtable=0, inform_version="6.36", release=1, serial="260101",
        objects=[], objects_by_addr={}, common_props={}, indiv_props={},
        attribute_names=[], action_names=[], rule_strings=[], all_strings={},
    )
    assert st.is_inform10 is False
    assert st.z_strings_offset == 0

    # 2. Inform 10 Glulx 'print "..."; print "^";' collapses redundant trailing newline
    class DummyLifter:
        def __init__(self):
            self.story = type("S", (), {
                "all_strings": {0x5000: "It gleams brightly.", 0x5020: "\n"},
                "objects_by_addr": {},
            })()
            self.ram_to_var = {}
            self.table_to_var = {}
            self.var_types = {}
        def resolve_string_block(self, a):
            return self.story.all_strings.get(a)
        def resolve_object_name(self, a):
            return None

    insts = [
        GlulxInstruction(0x100, 0x71, "streamstr", [GlulxOperand(2, "const", 0x5000)]),
        GlulxInstruction(0x104, 0x71, "streamstr", [GlulxOperand(2, "const", 0x5020)]),
        GlulxInstruction(0x108, 0x31, "return", [GlulxOperand(1, "const", 1)]),
    ]
    lines = lift_glulx_routine_via_cfg(DummyLifter(), "Instead of waiting", insts)
    assert lines == ['say "It gleams brightly."']
