"""
Tests for Z-Machine parser, topology extraction, and roundtrip recompilation.
"""

from pathlib import Path
import shutil
import struct
import subprocess
import pytest

from uninform.compiler import resolve_toolchain_paths
from uninform.runner import DEFAULT_DFROTZ
from uninform.zcode import parse_zcode
from uninform.codegen import decompile_to_source

REPO_ROOT = Path(__file__).resolve().parent.parent
NI_BIN, INTERNAL_DIR, INFORM6_BIN = resolve_toolchain_paths()


def compile_z8_story(source_text: str, tmp_path: Path) -> Path:
    """Compile an Inform 7 source text into a Z-code v8 story file."""
    proj_dir = tmp_path / "Story.inform"
    source_dir = proj_dir / "Source"
    build_dir = proj_dir / "Build"
    ext_dir = tmp_path / "External"
    trans_dir = tmp_path / "Transient"
    source_dir.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)
    ext_dir.mkdir(parents=True, exist_ok=True)
    trans_dir.mkdir(parents=True, exist_ok=True)

    (source_dir / "story.ni").write_text(source_text, encoding="utf-8")

    # Run ni with -format=z8
    ni_res = subprocess.run(
        [
            str(NI_BIN),
            "-internal", str(INTERNAL_DIR),
            "-external", str(ext_dir),
            "-transient", str(trans_dir),
            "-format=z8",
            "-project", str(proj_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    assert ni_res.returncode == 0, f"ni failed: {ni_res.stderr or ni_res.stdout}"

    # Run inform6 with -v8
    auto_inf = build_dir / "auto.inf"
    output_z8 = build_dir / "output.z8"
    i6_res = subprocess.run(
        [str(INFORM6_BIN), "-v8", "-w", str(auto_inf), str(output_z8)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    assert i6_res.returncode == 0, f"inform6 failed: {i6_res.stderr or i6_res.stdout}"
    assert output_z8.is_file()
    return output_z8




@pytest.mark.skipif(not NI_BIN or not INFORM6_BIN, reason="Inform 7 toolchain not found")
def test_z8_grammar_and_rule_extraction(tmp_path):
    src = """
"Z-Code Grammar Story" by Author

The Study is a room. "A book-lined study."
The player is in the Study.

The ancient tome is a thing in the Study. "A leatherbound tome rests on the lectern."

Pondering is an action applying to one thing.
Understand "ponder [something]" as pondering.

Instead of pondering the ancient tome:
\tsay "Ancient secrets unfold before your eyes."
"""
    z8_path = compile_z8_story(src, tmp_path / "orig")
    data = z8_path.read_bytes()
    model = parse_zcode(data)

    # Verify custom action recovered
    act_dict = dict(model.custom_actions)
    assert "pondering" in act_dict
    assert act_dict["pondering"] == "one thing"

    # Verify understand directive recovered
    assert any("ponder [something]" in u.patterns and u.target == "pondering" for u in model.understand_directives)

    # Verify rule recovered
    assert any(
        "pondering" in r.heading and "ancient tome" in r.heading and r.body_text and "Ancient secrets" in r.body_text
        for r in model.rules
    )

    decompiled_src = decompile_to_source(model)
    recompiled_z8 = compile_z8_story(decompiled_src, tmp_path / "recompiled")
    assert recompiled_z8.is_file()

    # If dfrotz is available, test interpreter execution
    dfrotz = DEFAULT_DFROTZ if DEFAULT_DFROTZ.is_file() else (
        Path(shutil.which("dfrotz")) if shutil.which("dfrotz") else (REPO_ROOT / "toolchain/frotz/dfrotz")
    )
    if dfrotz.is_file():
        p = subprocess.run(
            [str(dfrotz), "-m", str(recompiled_z8)],
            input="ponder ancient tome\nquit\ny\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        assert "Ancient secrets unfold before your eyes." in p.stdout











def test_zmachine_instruction_stepper_opcode_catalog():
    """Verify ZCodeLifter.step_instruction across opcode categories from the architecture specification."""
    from uninform.bytecode import ZCodeLifter

    class DummyStory:
        def __init__(self, data, version=8):
            self.raw_data = data
            self.version = version

    # 1. 2OP Short Form: je (op 1, branch), add (op 20, store)
    # je var, small_const (0x41), var=10, const=20, branch (1 byte: 0x85) -> 4 bytes
    # add var, small_const (0x54), var=10, const=5, store_var=1 -> 4 bytes
    # Build stream with 64-byte header
    header = bytearray(64)
    header[0] = 8
    struct.pack_into(">H", header, 4, 0x0100)
    struct.pack_into(">H", header, 14, 0x0200)

    stream_v8 = bytearray(header)
    stream_v8.extend([0x41, 10, 20, 0xc5])  # je: branch byte 0xc5 (bit6=1 -> 1-byte branch)
    stream_v8.extend([0x54, 10, 5, 1])      # add: store byte 1
    # 2. 1OP Short Form: get_child (op 2, store + branch), jz (op 0, branch 2-byte)
    stream_v8.extend([0xa2, 10, 2, 0x01, 0x20]) # get_child var 10, store 2, 2-byte branch (bit6=0)
    # 3. 0OP: print_ret (0xb3, text), verify (0xbd, branch 1-byte)
    # print_ret with 2 Z-words: 0x8000 terminates
    stream_v8.extend([0xb3, 0x11, 0x00, 0x80, 0x00])
    stream_v8.extend([0xbd, 0xc5]) # verify: branch byte 0xc5 (bit6=1)
    # 4. VAR: call_vs2 (VAR 12, store, 2 operand type bytes)
    # 0xec (call_vs2), types1=0x0f (2 large consts, 2 omitted), types2=0xff (all omitted), arg1=0x1234, arg2=0x5678, store=5
    stream_v8.extend([0xec, 0x0f, 0xff, 0x12, 0x34, 0x56, 0x78, 5])
    # 5. EXT: log_shift (EXT 2, store)
    # 0xbe, ext_op=2, types=0x0f (2 large consts, 2 omitted), arg1=0x0008, arg2=0x0001, store=3
    stream_v8.extend([0xbe, 2, 0x0f, 0x00, 0x08, 0x00, 0x01, 3])

    story = DummyStory(bytes(stream_v8), version=8)
    lifter = ZCodeLifter(story)

    pc = 64
    # Step 1: je
    next_pc = lifter.step_instruction(pc)
    assert next_pc == 68

    # Step 2: add
    pc = next_pc
    next_pc = lifter.step_instruction(pc)
    assert next_pc == 72

    # Step 3: get_child (store + 2-byte branch)
    pc = next_pc
    next_pc = lifter.step_instruction(pc)
    assert next_pc == 77

    # Step 4: print_ret (text)
    pc = next_pc
    next_pc = lifter.step_instruction(pc)
    assert next_pc == 82

    # Step 5: verify (1-byte branch)
    pc = next_pc
    next_pc = lifter.step_instruction(pc)
    assert next_pc == 84

    # Step 6: call_vs2 (2 type bytes + store)
    pc = next_pc
    next_pc = lifter.step_instruction(pc)
    assert next_pc == 92

    # Step 7: EXT log_shift (store)
    pc = next_pc
    next_pc = lifter.step_instruction(pc)
    assert next_pc == 100


def test_zmachine_v3_architecture_and_zscii():
    """Verify V3 header parsing, 31 property defaults, 9-byte object table, and ZSCII 13 decoding."""
    import struct
    from uninform.zcode import ZMachineParser

    # Build a minimal synthetic V3 header
    header = bytearray(64)
    header[0] = 3  # Version 3
    struct.pack_into(">H", header, 4, 0x0100)   # High memory
    struct.pack_into(">H", header, 10, 0x0040)  # Object table at offset 64
    struct.pack_into(">H", header, 14, 0x0200)  # Static memory

    # Property defaults: 31 words = 62 bytes (offsets 64..125)
    obj_data = bytearray(header)
    obj_data.extend(b"\x00" * (31 * 2))

    # Object 1 (9 bytes): 4 attrs + parent(1B) + sib(1B) + child(1B) + prop_addr(2B)
    prop_addr = len(obj_data) + 9  # = 135
    obj1 = bytearray([0x12, 0x34, 0x56, 0x78, 0, 0, 0]) + struct.pack(">H", prop_addr)
    obj_data.extend(obj1)

    # Property table at prop_addr (135): 0 name words, property 1 (len=1), value=42, terminator 0
    # In V3: prop header byte is 32 * (len - 1) + prop_id = 32 * 0 + 1 = 1
    obj_data.extend(bytearray([0, 1, 42, 0]))

    parser = ZMachineParser(bytes(obj_data))
    assert parser.version == 3

    objects = parser.parse_objects()
    assert len(objects) == 1
    assert objects[0].number == 1
    assert objects[0].attributes == b"\x12\x34\x56\x78"
    assert objects[0].properties[1] == b"*"  # chr(42)

    # Test ZSCII literal 13 (\n) decoding
    # Triplet: shift to A2 (5), then 6 (10-bit ZSCII follows in next 2 zchars: 0 and 13)
    # Z-word 1: zchar 5, zchar 6, zchar 0 -> (5 << 10) | (6 << 5) | 0 = 0x14c0
    # Z-word 2: zchar 13, pad 5, pad 5 with bit 15 set -> 0x8000 | (13 << 10) | (5 << 5) | 5
    w1 = (5 << 10) | (6 << 5) | 0
    w2 = 0x8000 | (13 << 10) | (5 << 5) | 5
    zscii_stream = struct.pack(">HH", w1, w2)
    parser.data = zscii_stream
    decoded, _ = parser.decode_zstring(0)
    assert "\n" in decoded


@pytest.mark.skipif(not NI_BIN or not INFORM6_BIN, reason="Inform 7 toolchain not found")
def test_z8_complex_mechanics_roundtrip(tmp_path):
    """Verify Z-code roundtrip with dynamic room text, custom topic actions, timed events, part-of, and numeric globals."""
    from uninform.runner import GameRunner, DifferentialTester
    from uninform.solver import Inform7Solver

    src = """
"Clockwork Observatory" by SynthTester

A thing can be damp or dry.

The cycle count is a number that varies. The cycle count is 0.

The Observatory is a room. "Copper domes curve overhead. The brass hatch is [if the brass hatch is open]wide open[otherwise]clamped shut[end if]."
The Boiler Room is east of the Observatory. "Warm pipes line the walls."

The brass hatch is an openable closed container in the Observatory. It is fixed in place.
The heating coil is in the Observatory. It is fixed in place.
The bronze lever is in the Observatory. It is fixed in place.
The brass filter is a damp thing in the Boiler Room.

Chanting is an action applying to one topic.
Understand "chant [text]" as chanting.
Carry out chanting:
\tsay "The dome resonates softly."

Instead of putting the brass filter on the heating coil when the brass filter is damp:
\tsay "Steam hisses around the brass filter.";
\tnow the brass filter is part of the heating coil;
\tthe filter dries in 2 turns from now.

At the time when the filter dries:
\tnow the brass filter is dry;
\tsay "The brass filter clicks dry."

Instead of taking the brass filter when the brass filter is part of the heating coil:
\tif the brass filter is dry:
\t\tnow the brass filter is carried by the player;
\t\tsay "You retrieve the dry brass filter.";
\totherwise:
\t\tsay "The brass filter is still steaming."

Instead of pulling the bronze lever when the brass filter is dry:
\tincrease the cycle count by 1;
\tsay "The dial advances.";
\tif the cycle count is 1:
\t\tend the story finally saying "Clockwork calibrated!"
"""
    orig_z8 = compile_z8_story(src, tmp_path / "orig")
    model = parse_zcode(orig_z8.read_bytes())

    act_dict = dict(model.custom_actions)
    assert "chanting" in act_dict
    assert act_dict["chanting"] == "one topic"
    assert any(vname.lower() == "cycle count" or vname.startswith("gvar_") for vname, _, _ in model.variables)
    assert len(model.things["brass filter"].dict_words) >= 1
    assert any("At the time when event_" in r.heading for r in model.rules)
    assert "wide open" in model.rooms["Observatory"].description
    assert "clamped shut" in model.rooms["Observatory"].description

    decomp_src = decompile_to_source(model)
    assert "now the brass filter is carried by the player" in decomp_src or "move the brass filter to the player" in decomp_src
    assert "A thing can be damp or dry." in decomp_src
    assert "A thing can be not " not in decomp_src
    recomp_z8 = compile_z8_story(decomp_src, tmp_path / "recomp")
    assert recomp_z8.is_file()

    # Check both solver paths and dfrotz differential parity on multi-step sequence
    solver = Inform7Solver(model)
    walks = solver.find_all_walkthroughs(mode="minimal")
    assert walks
    assert any("put " in c and "coil" in c for c in walks[0].commands) or any("wait" in c for c in walks[0].commands)

    dfrotz = DEFAULT_DFROTZ if DEFAULT_DFROTZ.is_file() else (
        Path(shutil.which("dfrotz")) if shutil.which("dfrotz") else None
    )
    if dfrotz and dfrotz.is_file():
        runner = GameRunner(dfrotz_path=dfrotz)
        cmds = [
            "look",
            "chant lumen",
            "open brass hatch",
            "look",
            "east",
            "take brass filter",
            "west",
            "put brass filter on heating coil",
            "take brass filter",
            "wait",
            "wait",
            "take brass filter",
            "pull bronze lever",
        ]
        orig_tr = runner.run(orig_z8, cmds)
        recomp_tr = runner.run(recomp_z8, cmds)
        assert len(orig_tr.turns) == len(cmds)
        assert len(recomp_tr.turns) == len(cmds)
        assert "wide open" in orig_tr.turns[3].response
        assert "wide open" in recomp_tr.turns[3].response
        assert "The dome resonates softly." in recomp_tr.turns[1].response
        assert "still steaming" in orig_tr.turns[8].response
        assert "still steaming" in recomp_tr.turns[8].response
        assert any("The brass filter clicks dry." in t.response for t in orig_tr.turns[9:11])
        assert any("The brass filter clicks dry." in t.response for t in recomp_tr.turns[9:11])
        assert "You retrieve the dry brass filter." in orig_tr.turns[11].response
        assert "You retrieve the dry brass filter." in recomp_tr.turns[11].response
        assert orig_tr.turns[12].story_ended is True
        assert recomp_tr.turns[12].story_ended is True


@pytest.mark.skipif(not NI_BIN or not INFORM6_BIN, reason="Inform 7 toolchain not found")
def test_z8_nested_say_spacing_holder_and_location_roundtrip(tmp_path):
    """Verify Z8 roundtrip for nested dynamic descriptions (To say), inline say spacing, holder/location checks, and switch-on-location."""
    from uninform.lint import validate_i7_source
    from uninform.runner import GameRunner

    src = """"Relay Station" by SynthTester

A thing can be powered.

The Control Deck is a room. "Switches bank the north wall."
The Crawlway is south of the Control Deck. "Narrow steel ribs arch overhead."
The Fuse Crate is a container in the Control Deck. It is openable and open.
The Relay Console is a supporter in the Control Deck. The description of the Relay Console is "A steel console. [console panel status]".
The power core is in the Control Deck.
The copper key is a powered thing in the Fuse Crate.
The wrench is a thing in the Crawlway.

To say console panel status:
\tif the power core is powered:
\t\tif the fuse crate is open:
\t\t\tsay "Both indicator lamps shine emerald.";
\t\totherwise:
\t\t\tsay "Only the left lamp flickers amber.".

Instead of switching on something:
\tsay "You toggle [the noun] with a crisp click.";
\tnow the noun is powered.

Instead of jumping:
\tif the location is the Control Deck:
\t\tsay "You hop beside the console.";
\totherwise:
\t\tsay "Your head grazes the crawlway ceiling."

Every turn when the copper key is powered:
\tif the relay console is the holder of the copper key:
\t\tif the location of the player is the Control Deck:
\t\t\tsay "The relay hums steadily."

Instead of sleeping when the copper key is powered and the relay console is the holder of the copper key:
\tend the story finally saying "Station online!"
"""
    orig_z8 = compile_z8_story(src, tmp_path / "orig_nested")
    model = parse_zcode(orig_z8.read_bytes())
    decomp_src = decompile_to_source(model)

    lint_rep = validate_i7_source(decomp_src)
    assert lint_rep.is_clean, f"Lint errors: {lint_rep.issues}"

    # Must not emit invalid nested [if ...] inside a single quoted property string
    assert "A thing can be edible" not in decomp_src
    assert "You toggle [the noun] with a crisp click." in decomp_src

    recomp_z8 = compile_z8_story(decomp_src, tmp_path / "recomp_nested")
    assert recomp_z8.is_file()

    dfrotz = DEFAULT_DFROTZ if DEFAULT_DFROTZ.is_file() else (
        Path(shutil.which("dfrotz")) if shutil.which("dfrotz") else None
    )
    if dfrotz and dfrotz.is_file():
        runner = GameRunner(dfrotz_path=dfrotz)
        cmds = [
            "examine relay console",
            "switch on power core",
            "examine relay console",
            "close fuse crate",
            "examine relay console",
            "open fuse crate",
            "take copper key",
            "put copper key on relay console",
            "jump",
            "south",
            "jump",
            "north",
            "sleep",
        ]
        orig_tr = runner.run(orig_z8, cmds)
        recomp_tr = runner.run(recomp_z8, cmds)
        assert "indicator lamps shine emerald" in recomp_tr.turns[2].response
        assert "left lamp flickers amber" in recomp_tr.turns[4].response
        assert "you toggle the power core with a crisp click." in recomp_tr.turns[1].response.lower()
        assert "you hop beside the console." in recomp_tr.turns[8].response.lower()
        assert "crawlway ceiling" in recomp_tr.turns[10].response.lower()
        assert recomp_tr.turns[12].story_ended == orig_tr.turns[12].story_ended is True


