from uninform.zcode import ZMachineParser, parse_zcode_to_story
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


def _encode_zword_triplet(z0: int, z1: int, z2: int, end: bool = False) -> bytes:
    w = ((1 if end else 0) << 15) | ((z0 & 0x1F) << 10) | ((z1 & 0x1F) << 5) | (z2 & 0x1F)
    return struct.pack(">H", w)


def test_batch12_zscii_unicode_custom_alphabet_and_abbreviations():
    """Verify ZSCII 10-bit escapes, custom v5 alphabet table, custom Unicode table, and abbreviations."""
    buf = bytearray(0x400)
    buf[0] = 5  # Z-machine v5
    struct.pack_into(">H", buf, 4, 0x200)   # high_mem
    struct.pack_into(">H", buf, 14, 0x200)  # static_mem
    struct.pack_into(">H", buf, 24, 0x060)  # abbrev_addr
    struct.pack_into(">H", buf, 0x34, 0x100)  # custom alphabet table
    struct.pack_into(">H", buf, 0x36, 0x160)  # header extension table

    # Header extension table: 3 words, word 3 -> custom Unicode table at 0x170
    struct.pack_into(">H", buf, 0x160, 3)
    struct.pack_into(">H", buf, 0x166, 0x170)
    # Custom Unicode table: 2 entries -> ZSCII 155 = U+00E9 ('é'), ZSCII 156 = U+2014 ('—')
    buf[0x170] = 2
    struct.pack_into(">H", buf, 0x171, 0x00E9)
    struct.pack_into(">H", buf, 0x173, 0x2014)

    # Custom alphabet table at 0x100 (78 bytes): put ZSCII 155 ('é') at A2 slot 2 (zchar 8)
    a0 = b"abcdefghijklmnopqrstuvwxyz"
    a1 = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    a2 = bytearray(b" \n0123456789.,!?_#'\"/\\-:()")
    a2[2] = 155  # custom A2 zchar 8 -> 'é'
    buf[0x100:0x11A] = a0
    buf[0x11A:0x134] = a1
    buf[0x134:0x14E] = a2

    # Abbreviation #0 at byte address 0x080 (word addr 0x040): "caf" + A2[2]('é')
    struct.pack_into(">H", buf, 0x060, 0x080 // 2)
    # 'c'=8, 'a'=6, 'f'=11; shift-A2=5, zchar=8 ('é'), pad=5
    abbrev_bytes = _encode_zword_triplet(8, 6, 11, end=False) + _encode_zword_triplet(5, 8, 5, end=True)
    buf[0x080:0x080 + len(abbrev_bytes)] = abbrev_bytes

    # Main string at 0x220: abbrev 0 ("café") + 10-bit ZSCII 156 ('—') + "ok"
    # abbrev 1, idx 0, shift-A2(5) | 6 (10-bit escape), 156>>5=4, 156&31=28 | 'o'=20, 'k'=16, pad=5
    str_bytes = (
        _encode_zword_triplet(1, 0, 5, end=False)
        + _encode_zword_triplet(6, 156 >> 5, 156 & 31, end=False)
        + _encode_zword_triplet(20, 16, 5, end=True)
    )
    buf[0x220:0x220 + len(str_bytes)] = str_bytes

    parser = ZMachineParser(bytes(buf))
    decoded, _ = parser.decode_zstring(0x220)
    assert decoded == "café—ok"

    # Also verify default ZSCII table (without custom Unicode table) decodes standard accented chars
    buf2 = bytearray(0x300)
    buf2[0] = 8
    struct.pack_into(">H", buf2, 4, 0x100)
    # 10-bit ZSCII 170 ('é') + 165 ('ï') + 157 ('ü') + 213 ('ç')
    s2 = (
        _encode_zword_triplet(5, 6, 170 >> 5, end=False)
        + _encode_zword_triplet(170 & 31, 5, 6, end=False)
        + _encode_zword_triplet(165 >> 5, 165 & 31, 5, end=False)
        + _encode_zword_triplet(6, 157 >> 5, 157 & 31, end=False)
        + _encode_zword_triplet(5, 6, 213 >> 5, end=False)
        + _encode_zword_triplet(213 & 31, 5, 5, end=True)
    )
    buf2[0x120:0x120 + len(s2)] = s2
    p_std = ZMachineParser(bytes(buf2))
    assert p_std.decode_zstring(0x120)[0] == "éïüç"


def test_batch12_v3_object_table_and_opcode_decoding():
    """Verify v3 4-byte attr / 9-byte object layout, scale=2, short properties, and v3 opcode decoding."""
    from uninform.bytecode import ZCodeLifter
    from uninform.zcode_cfg import decode_z_inst, lift_routine_via_cfg
    from uninform.model import WorldModel
    from uninform.audit import audit_story

    buf = bytearray(0x300)
    buf[0] = 3  # Z-machine v3
    struct.pack_into(">H", buf, 2, 2)       # release 2
    struct.pack_into(">H", buf, 4, 0x180)   # high_mem
    struct.pack_into(">H", buf, 6, 0x180)   # init_pc
    struct.pack_into(">H", buf, 8, 0x160)   # dict_addr
    struct.pack_into(">H", buf, 10, 0x060)  # obj_table_addr
    struct.pack_into(">H", buf, 12, 0x140)  # globals_addr
    struct.pack_into(">H", buf, 14, 0x160)  # static_mem

    # v3 object table: 31 defaults (62 bytes: 0x060..0x09E), then 9-byte object entries
    obj_start = 0x060 + 62
    prop_addr = obj_start + 9
    # Object 1: attr bit 0 set (0x80000000), parent=0, sib=0, child=0, prop_addr=0x0C0
    buf[obj_start:obj_start + 4] = b"\x80\x00\x00\x00"
    struct.pack_into(">BBBH", buf, obj_start + 4, 0, 0, 0, prop_addr)

    # Property table at 0x0C0: name "hi" (1 word) + prop #5 len 2 (b0 = (1<<5)|5 = 0x25) + 0x00 terminator
    name_w = _encode_zword_triplet(13, 14, 5, end=True)  # 'h'=13, 'i'=14
    buf[prop_addr] = 1
    buf[prop_addr + 1:prop_addr + 3] = name_w
    buf[prop_addr + 3] = 0x25  # prop 5, length 2
    struct.pack_into(">H", buf, prop_addr + 4, 0x1234)
    buf[prop_addr + 6] = 0x00

    # v3 routine at 0x180: 2 locals (initial values 0x0001, 0x0002), then:
    # 0xb9 (pop in v3), 0x9f 0x05 0x01 (not 5 -> local1 in v3), 0xb3 <"ok"> (print_ret)
    r_addr = 0x180
    buf[r_addr] = 2
    struct.pack_into(">HH", buf, r_addr + 1, 1, 2)
    pc0 = r_addr + 5
    buf[pc0] = 0xB9  # pop (v1-v4, no store byte)
    buf[pc0 + 1:pc0 + 4] = bytes([0x9F, 0x05, 0x01])  # 1OP:15 not 5 -> local1
    ok_w = _encode_zword_triplet(20, 16, 5, end=True)  # "ok"
    buf[pc0 + 4] = 0xB3  # print_ret
    buf[pc0 + 5:pc0 + 7] = ok_w

    raw = bytes(buf)
    parser = ZMachineParser(raw)
    objs = parser.parse_objects()
    assert len(objs) == 1
    assert objs[0].name == "hi"
    assert objs[0].attributes == b"\x80\x00\x00\x00"
    assert objs[0].properties[5] == b"\x12\x34"

    story = parse_zcode_to_story(raw)
    lifter = ZCodeLifter(story, WorldModel())
    assert lifter.scale == 2
    zi_pop = decode_z_inst(lifter, pc0)
    assert zi_pop is not None and zi_pop.op == "pop" and zi_pop.next_pc == pc0 + 1
    zi_not = decode_z_inst(lifter, pc0 + 1)
    assert zi_not is not None and zi_not.op == "not" and zi_not.store == 1 and zi_not.next_pc == pc0 + 4

    lifted = lift_routine_via_cfg(lifter, "v3_test", pc0, pc0 + 7)
    assert any('say "ok"' in ln for ln in lifted)

    rep = audit_story(raw)
    assert rep.story_format == "Z-Machine v3"


def test_batch12_zcode_media_opcodes_lifting():
    """Verify Z-code @sound_effect, @draw_picture, and @erase_picture CFG lifting."""
    from uninform.bytecode import ZCodeLifter
    from uninform.zcode_cfg import lift_routine_via_cfg
    from uninform.model import WorldModel

    buf = bytearray(0x300)
    buf[0] = 8
    struct.pack_into(">H", buf, 4, 0x100)
    struct.pack_into(">H", buf, 14, 0x100)
    pc = 0x120
    # sound_effect 4 2 255: 0xF5, types=01_01_01_11 (0x57), ops=4, 2, 255
    # sound_effect 4 3:     0xF5, types=01_01_11_11 (0x5F), ops=4, 3
    # EXT draw_picture 3 1 1: 0xBE, 0x05, types=01_01_01_11 (0x57), ops=3, 1, 1
    # EXT erase_picture 3:    0xBE, 0x07, types=01_11_11_11 (0x7F), ops=3
    # rtrue: 0xB0
    code = bytes([
        0xF5, 0x57, 4, 2, 255,
        0xF5, 0x5F, 4, 3,
        0xBE, 0x05, 0x57, 3, 1, 1,
        0xBE, 0x07, 0x7F, 3,
        0xB0,
    ])
    buf[pc:pc + len(code)] = code
    story = parse_zcode_to_story(bytes(buf))
    lifter = ZCodeLifter(story, WorldModel())
    lines = lift_routine_via_cfg(lifter, "media_test", pc, pc + len(code))
    assert "play the sound of Sound 4" in lines
    assert "stop the sound of Sound 4" in lines
    assert "display the Figure of Figure 3" in lines
    assert "clear the Figure of Figure 3" in lines


def test_batch13_zcode_streams_catch_throw_check_arg_count_and_header_flags():
    """Verify Batch 13 Z-code decoding & CFG lifting: streams, catch/throw, check_arg_count, table/dict ops, header flags, check_unicode, and indirect calls."""
    from uninform.bytecode import ZCodeLifter
    from uninform.zcode_cfg import decode_z_inst, lift_routine_via_cfg
    from uninform.model import WorldModel

    buf = bytearray(0x400)
    buf[0] = 8
    struct.pack_into(">H", buf, 4, 0x100)
    struct.pack_into(">H", buf, 14, 0x100)

    # Routine 1 at 0x120: output_stream 3 + suppressed print + output_stream -3 + output_stream 2 + input_stream 0 + check_unicode + header loadb + tokenise/encode_text/copy_table + indirect call_vn2 + print "Visible." + rtrue
    pc = 0x120
    hidden_w = _encode_zword_triplet(13, 14, 5, end=True)  # "hi"
    vis_w = _encode_zword_triplet(20, 16, 5, end=True)     # "ok"
    code = bytearray([
        # output_stream 3, 0x0080 (VAR:19 = 0xF3, types=01_00_11_11=0x4F)
        0xF3, 0x4F, 3, 0x00, 0x80,
        # print "hi" (inside stream 3 -> must NOT leak into visible prose)
        0xB2, hidden_w[0], hidden_w[1],
        # output_stream -3 (0xFFFD) (types=00_11_11_11=0x3F)
        0xF3, 0x3F, 0xFF, 0xFD,
        # output_stream 2 (transcript on) (types=01_11_11_11=0x7F)
        0xF3, 0x7F, 2,
        # input_stream 0 (VAR:20 = 0xF4, types=01_11_11_11=0x7F)
        0xF4, 0x7F, 0,
        # EXT check_unicode 0x00E9 -> local1 (0xBE, 12, types=00_11_11_11=0x3F, 0x00, 0xE9, store=1)
        0xBE, 12, 0x3F, 0x00, 0xE9, 0x01,
        # loadb 0, 1 -> local2 (2OP:16 = 0x10, ops=0, 1, store=2) -> flags1
        0x10, 0, 1, 2,
        # tokenise (VAR:27 = 0xFB, types=01_01_11_11=0x5F, ops=0x40, 0x50)
        0xFB, 0x5F, 0x40, 0x50,
        # encode_text (VAR:28 = 0xFC, types=01_01_01_01=0x55, ops=1, 2, 3, 4)
        0xFC, 0x55, 1, 2, 3, 4,
        # copy_table (VAR:29 = 0xFD, types=01_01_01_11=0x57, ops=1, 2, 3)
        0xFD, 0x57, 1, 2, 3,
        # indirect call_vn2 (local3, 7) (VAR:26 = 0xFA, types1=10_01_11_11=0x9F, types2=0xFF, var=3, imm=7)
        0xFA, 0x9F, 0xFF, 3, 7,
        # print "ok"
        0xB2, vis_w[0], vis_w[1],
        # rtrue
        0xB0,
    ])
    buf[pc:pc + len(code)] = code

    # Routine 2 at 0x180: catch -> local1; check_arg_count 2 (branch on true -> offset 5); throw 1, local1; rfalse
    pc2 = 0x180
    code2 = bytearray([
        0xB9, 0x01,              # catch -> local1
        0xFF, 0x7F, 2, 0xC5,     # check_arg_count 2 (branch true, 1-byte offset 5 -> next_pc + 3 = pc2+9)
        0x3C, 1, 1,              # 2OP:28 throw (small const 1, var local1)
        0xB1,                    # rfalse
    ])
    buf[pc2:pc2 + len(code2)] = code2

    story = parse_zcode_to_story(bytes(buf))
    lifter = ZCodeLifter(story, WorldModel())

    # Verify check_unicode decoded as store instruction (not branch!)
    cu_pc = pc + 5 + 3 + 4 + 3 + 3
    zi_cu = decode_z_inst(lifter, cu_pc)
    assert zi_cu is not None and zi_cu.op == "check_unicode" and zi_cu.store == 1 and zi_cu.next_pc == cu_pc + 6

    lines = lift_routine_via_cfg(lifter, "b13_streams", pc, pc + len(code))
    joined = "\n".join(lines)
    assert "switch the story transcript on" in joined
    assert 'say "ok"' in joined
    assert 'say "hi"' not in joined  # suppressed inside memory stream 3!
    assert "apply " in joined and " to 7" in joined  # indirect call preserved!

    # Verify catch / check_arg_count / throw decoding & lifting
    zi_catch = decode_z_inst(lifter, pc2)
    assert zi_catch is not None and zi_catch.op == "catch" and zi_catch.store == 1
    zi_cac = decode_z_inst(lifter, pc2 + 2)
    assert zi_cac is not None and zi_cac.op == "check_arg_count" and zi_cac.branch_on_true is True
    zi_throw = decode_z_inst(lifter, pc2 + 6)
    assert zi_throw is not None and zi_throw.op == "throw"
    lines2 = lift_routine_via_cfg(lifter, "b13_unwind", pc2, pc2 + len(code2))
    assert any("arg_count is less than 2" in ln for ln in lines2)
    assert any("stop the action" in ln for ln in lines2)


def test_batch13_glulx_indirect_calls_gestalt_streams_catch_throw():
    """Verify Batch 13 Glulx CFG lifting: gestalt, Glk streams, mcopy/mzero, catch/throw, and indirect calls."""
    from types import SimpleNamespace
    from uninform.glulx_cfg import lift_glulx_routine_via_cfg
    from uninform.bytecode import GlulxInstruction, GlulxOperand
    from uninform.model import WorldModel

    op = lambda kind, val, mode=1: GlulxOperand(kind=kind, val=val, mode=mode)
    dummy_story = SimpleNamespace(all_strings={0x300: "Glulx stream ok."}, objects=[], objects_by_addr={})
    dummy_lifter = SimpleNamespace(story=dummy_story, model=WorldModel(), data=b"\x00" * 0x400, ramstart=0x200)

    insts = [
        GlulxInstruction(0x100, 0x100, "gestalt", [op("const", 4), op("const", 0), op("local", 1)]),
        GlulxInstruction(0x106, 0x149, "setiosys", [op("const", 2), op("const", 0)]),
        GlulxInstruction(0x10C, 0x103, "mcopy", [op("const", 16), op("const", 0x220), op("const", 0x240)]),
        GlulxInstruction(0x114, 0x102, "mzero", [op("const", 16), op("const", 0x260)]),
        GlulxInstruction(0x11A, 0x130, "glk", [op("const", 0x0043), op("const", 3), op("const", 0, mode=0)]),
        GlulxInstruction(0x122, 0x162, "callfii", [op("local", 2), op("const", 5), op("const", 9), op("const", 0, mode=0)]),
        GlulxInstruction(0x12A, 0x72, "streamstr", [op("const", 0x300)]),
        GlulxInstruction(0x130, 0x32, "catch", [op("local", 3), op("const", 0)]),
        GlulxInstruction(0x136, 0x33, "throw", [op("const", 1), op("local", 3)]),
    ]
    lines = lift_glulx_routine_via_cfg(dummy_lifter, "b13_glulx", insts)
    joined = "\n".join(lines)
    assert "apply " in joined and " to 5, 9" in joined
    assert 'say "Glulx stream ok."' in joined
    assert "stop the action" in joined


def test_batch14_mstack_action_variables_missing_noun_and_codegen():
    """Verify Batch 14 pure-Python lifting: Z-code & Glulx MStack action variables, missing-noun object stores, and codegen declarations."""
    from types import SimpleNamespace
    from uninform.bytecode import ZCodeLifter
    from uninform.zcode_cfg import lift_routine_via_cfg
    from uninform.glulx_cfg import lift_glulx_routine_via_cfg
    from uninform.bytecode import GlulxInstruction, GlulxOperand
    from uninform.model import WorldModel, Rule, UnderstandDirective
    from uninform.codegen import decompile_to_source

    # 1. Glulx MStack read/write (aload/astore) + var_noun_addr copy
    op = lambda kind, val, mode=1: GlulxOperand(kind=kind, val=val, mode=mode)
    dummy_obj = SimpleNamespace(short_name="pocket scanner", addr=0x85E25)
    dummy_story = SimpleNamespace(
        all_strings={0x300: "Rating: "},
        objects=[dummy_obj],
        objects_by_addr={0x85E25: dummy_obj},
    )
    model_g = WorldModel()
    dummy_lifter = SimpleNamespace(
        story=dummy_story,
        model=model_g,
        data=b"\x00" * 0x400,
        ramstart=0x200,
        mstvo_addr=0x248ED,
        var_noun_addr=0x70E1C,
        resolve_object_name=lambda o, h="": "the pocket scanner" if getattr(o, "val", o) == 0x85E25 else None,
    )
    insts_set = [
        GlulxInstruction(0x100, 0x162, "callfii", [op("const", 0x248ED), op("const", 20012), op("const", 1), op("stack", 0)]),
        GlulxInstruction(0x10C, 0x49, "astore", [op("const", 0x7668B), op("stack", 0), op("const", 7)]),
        GlulxInstruction(0x114, 0x31, "return", [op("const", 0)]),
    ]
    lines_set = lift_glulx_routine_via_cfg(dummy_lifter, "Setting action variables for examining", insts_set)
    assert any("now act var 20012 1 is 7" in ln for ln in lines_set)
    assert all("__MSTACK_" not in ln for ln in lines_set)
    assert ("examining", "act var 20012 1", "number") in model_g.action_variables

    insts_read = [
        GlulxInstruction(0x120, 0x72, "streamstr", [op("const", 0x300)]),
        GlulxInstruction(0x126, 0x162, "callfii", [op("const", 0x248ED), op("const", 20012), op("const", 1), op("stack", 0)]),
        GlulxInstruction(0x132, 0x48, "aload", [op("const", 0x7668B), op("stack", 0), op("ram", 0x70D78)]),
        GlulxInstruction(0x13A, 0x71, "streamnum", [op("ram", 0x70D78)]),
        GlulxInstruction(0x140, 0x31, "return", [op("const", 1)]),
    ]
    lines_read = lift_glulx_routine_via_cfg(dummy_lifter, "After examining something", insts_read)
    assert any("[act var 20012 1]" in ln for ln in lines_read)
    assert all("__MSTACK_" not in ln for ln in lines_read)

    insts_mn = [
        GlulxInstruction(0x150, 0x40, "copy", [op("const", 0x85E25), op("ram", 0x70E1C)]),
        GlulxInstruction(0x158, 0x31, "return", [op("const", 1)]),
    ]
    lines_mn = lift_glulx_routine_via_cfg(dummy_lifter, "Rule for supplying a missing noun while zapping", insts_mn)
    assert any("now the noun is the pocket scanner" in ln for ln in lines_mn)

    # 2. Codegen: emits action variable declaration & retains 0-noun Understand pattern for missing-noun actions
    model_g.custom_actions.append(("zapping", "one thing"))
    model_g.rules.append(Rule(heading="Rule for supplying a missing noun while zapping", multiline_body=["now the noun is the pocket scanner;"]))
    model_g.understand_directives.append(UnderstandDirective(patterns=["zap", "zap [something]"], target="zapping"))
    src_out = decompile_to_source(model_g)
    assert "The examining action has a number called act var 20012 1." in src_out
    assert 'Understand "zap" or "zap [something]" as zapping.' in src_out


def test_batch15_malformed_binary_fuzzing_and_legacy_v5_scale4():
    """Batch 15: verify malformed binary resilience (zcode/glulx/blorb), legacy v5 scale=4 lifting, and reserved-word entity codegen."""
    from uninform.glulx import parse_glulx, GlulxError
    from uninform.blorb import parse_blorb, BlorbError
    from uninform.bytecode import ZCodeLifter
    from uninform.zcode_cfg import lift_routine_via_cfg
    from uninform.model import WorldModel, Room, Thing, Player
    from uninform.codegen import decompile_to_source

    # 1. Malformed / truncated / corrupted binary fuzzing across zcode, glulx, blorb
    malformed_samples = [
        b"",
        b"\x05\x00\x00\x00",
        bytes([8]) + b"\x00" * 63,
        bytes([8]) + b"\xff" * 127,
        bytes([5]) + b"\x00" * 9 + struct.pack(">H", 0x0040) + b"\x00" * 52 + b"\xff" * 64,
        b"Glul" + b"\x00" * 32,
        b"Glul\x00\x03\x01\x02" + b"\xff" * 60,
        b"FORM\x00\x00\x00\x04IFRS",
        b"FORM\xff\xff\xff\xffIFRSRIdx\xff\xff\xff\xff\x00\x00\x00\x01",
        b"FORM\x00\x00\x00\x14IFRSRIdx\x00\x00\x00\x08\x00\x00\x00\x05",
        bytes(range(256)),
    ]
    for blob in malformed_samples:
        try:
            parse_zcode(blob)
        except ValueError:
            pass
        try:
            parse_glulx(blob)
        except (ValueError, GlulxError):
            pass
        try:
            parse_blorb(blob)
        except (ValueError, BlorbError):
            pass

    # 2. Legacy Z-machine v5 (scale=4) packed address lifting (6G60/6L38 v5 compatibility)
    buf = bytearray(0x400)
    buf[0] = 5  # Z-machine v5 -> scale = 4
    buf[18:24] = b"140501"
    struct.pack_into(">H", buf, 4, 0x100)   # high_mem
    struct.pack_into(">H", buf, 14, 0x100)  # static_mem
    # Place encoded Z-string "ok" at byte addr 0x200 (packed addr = 0x200 // 4 = 0x0080)
    ok_w = _encode_zword_triplet(20, 16, 5, end=True)
    buf[0x200:0x202] = ok_w
    # Routine at 0x120 (0 locals): print_paddr 0x0080 (0x8D 0x00 0x80), rtrue (0xB0)
    buf[0x120:0x125] = bytes([0, 0x8D, 0x00, 0x80, 0xB0])
    story_v5 = parse_zcode_to_story(bytes(buf))
    lifter_v5 = ZCodeLifter(story_v5, WorldModel())
    assert lifter_v5.scale == 4
    lifted_v5 = lift_routine_via_cfg(lifter_v5, "Instead of waiting", 0x121, 0x126)
    assert any("ok" in ln for ln in lifted_v5)

    # 3. Reserved-word & overlapping-suffix entity codegen safety
    wm = WorldModel()
    wm.rooms["Hall of Mirrors"] = Room(name="Hall of Mirrors", description="A gleaming hall.")
    wm.rooms["Room 101"] = Room(name="Room 101", description="An office.")
    wm.player = Player(start_location="Hall of Mirrors")
    wm.things["iron key"] = Thing(name="iron key", kind="thing", location="Hall of Mirrors")
    wm.things["red iron key"] = Thing(name="red iron key", kind="thing", location="Hall of Mirrors")
    wm.things["Salt-and-Pepper Shaker"] = Thing(
        name="Salt-and-Pepper Shaker",
        kind="thing",
        location="Hall of Mirrors",
        printed_name="Salt and Pepper Shaker",
    )
    src_out = decompile_to_source(wm)
    assert "A thing called the iron key is in the Hall of Mirrors." in src_out
    assert "A thing called the red iron key is in the Hall of Mirrors." in src_out
    assert 'The printed name of the Salt-and-Pepper Shaker is "Salt and Pepper Shaker".' in src_out or 'The printed name of Salt-and-Pepper Shaker is "Salt and Pepper Shaker".' in src_out


def test_package_public_exports():
    """Verify every symbol listed in uninform.__all__ is importable."""
    import uninform

    for sym in uninform.__all__:
        assert hasattr(uninform, sym), f"uninform.__all__ exports missing symbol: {sym}"
    assert "parse_zcode" in uninform.__all__
    assert "decompile_file" in uninform.__all__
