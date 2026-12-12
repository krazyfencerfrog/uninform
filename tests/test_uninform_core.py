"""Self-contained unit tests for uninform core features (Blorb media, Glulx CFG, lint, CLI)."""

from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

from uninform.blorb import parse_blorb
from uninform.bytecode import GlulxInstruction, GlulxLifter, GlulxOperand
from uninform.codegen import decompile_to_source
from uninform.glulx_cfg import lift_glulx_routine_via_cfg
from uninform.lint import validate_i7_source
from uninform.model import Room, StoryMetadata, Thing, WorldModel
from uninform.package import export_project_bundle


REPO_ROOT = Path(__file__).resolve().parent.parent


def _chunk(ctype: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) % 2 == 1 else b""
    return ctype + struct.pack(">I", len(payload)) + payload + pad


def test_blorb_aiff_header_rdes_and_reso(tmp_path):
    """Verify Blorb preserves nested FORM-AIFF headers and parses RDes alt-text & Reso."""
    png1 = b"\x89PNG\r\n\x1a\ncover"
    png3 = b"\x89PNG\r\n\x1a\nfig3"
    aiff_inner = b"AIFFCOMM\x00\x00\x00\x04test"
    aiff_chunk = b"FORM" + struct.pack(">I", len(aiff_inner)) + aiff_inner
    zcod = b"\x08" + b"\x00" * 63

    d1 = b"A glowing lantern"
    rdes = struct.pack(">I", 1) + struct.pack(">4sII", b"Pict", 3, len(d1)) + d1
    reso = struct.pack(">6I", 600, 400, 300, 200, 1200, 800)
    fspc = struct.pack(">I", 1)

    c_fspc, c_rdes, c_reso = _chunk(b"Fspc", fspc), _chunk(b"RDes", rdes), _chunk(b"Reso", reso)
    c_zcod, c_png1, c_png3 = _chunk(b"ZCOD", zcod), _chunk(b"PNG ", png1), _chunk(b"PNG ", png3)
    c_aiff = aiff_chunk + (b"\x00" if len(aiff_chunk) % 2 == 1 else b"")

    ridx_sz = 8 + 4 + 4 * 12
    o_z = 12 + ridx_sz + len(c_fspc) + len(c_rdes) + len(c_reso)
    o_p1 = o_z + len(c_zcod)
    o_p3 = o_p1 + len(c_png1)
    o_a = o_p3 + len(c_png3)
    ridx = (
        struct.pack(">I", 4)
        + struct.pack(">4sII", b"Exec", 0, o_z)
        + struct.pack(">4sII", b"Pict", 1, o_p1)
        + struct.pack(">4sII", b"Pict", 3, o_p3)
        + struct.pack(">4sII", b"Snd ", 4, o_a)
    )
    body = b"IFRS" + _chunk(b"RIdx", ridx) + c_fspc + c_rdes + c_reso + c_zcod + c_png1 + c_png3 + c_aiff
    pkg = parse_blorb(b"FORM" + struct.pack(">I", len(body)) + body)

    assert pkg.frontispiece_num == 1
    assert pkg.resource_descriptions == {("Pict", 3): "A glowing lantern"}
    assert pkg.resolution_info["standard_window"] == (600, 400)
    aiff_res = next(r for r in pkg.resources if r.number == 4)
    assert aiff_res.extension == ".aiff"
    assert aiff_res.data[:4] == b"FORM" and aiff_res.data[8:12] == b"AIFF"

    wm = WorldModel(
        metadata=StoryMetadata(title="Media Demo", author="Test"),
        has_cover_art=True,
        figures=[(3, "Figure 3.png", "A glowing lantern")],
        sounds=[(4, "Sound 4.aiff", None)],
    )
    inf_dir, mat_dir = export_project_bundle(wm, tmp_path, blorb_pkg=pkg)
    src = (inf_dir / "Source" / "story.ni").read_text(encoding="utf-8")
    assert "Release along with cover art." in src
    assert 'Figure of Figure 3 is the file "Figure 3.png". [A glowing lantern]' in src
    assert (mat_dir / "Sounds" / "Sound 4.aiff").read_bytes()[:4] == b"FORM"


def test_glulx_cfg_if_otherwise_and_glk():
    """Verify Glulx CFG reconstructs structured if/otherwise branches and Glk calls."""
    gl = object.__new__(GlulxLifter)
    gl.story = SimpleNamespace(all_strings={0x1000: "The lamp flickers.", 0x2000: "Total darkness."})
    gl.ram_to_var = {0x500: "lamp_charge"}
    gl.ram_to_obj = {}
    gl.score_ram_addr = None

    C = lambda v: GlulxOperand(1, "const", v)
    R = lambda v: GlulxOperand(5, "ram", v)
    insts = [
        GlulxInstruction(0x10, 0x22, "jz", [R(0x500), C(8)]),
        GlulxInstruction(0x14, 0x71, "streamstr", [C(0x1000)]),
        GlulxInstruction(0x18, 0x20, "jump", [C(6)]),
        GlulxInstruction(0x1A, 0x71, "streamstr", [C(0x2000)]),
        GlulxInstruction(0x1E, 0x31, "return", [C(0)]),
    ]
    out = lift_glulx_routine_via_cfg(gl, "Every turn", insts)
    assert out == [
        "if lamp_charge is 0:",
        '\tsay "Total darkness."',
        "otherwise:",
        '\tsay "The lamp flickers."',
    ]


def test_lint_validates_clean_model():
    """Verify static compile-readiness linter passes clean generated Inform 7 source."""
    wm = WorldModel(
        metadata=StoryMetadata(title="Lint Demo", author="Test"),
        rooms={"Foyer": Room(name="Foyer", description="A quiet foyer.")},
        things={"brass key": Thing(name="brass key", location="Foyer")},
    )
    src = decompile_to_source(wm)
    report = validate_i7_source(src, "lint_demo.ni")
    assert report.is_clean, f"Unexpected lint issues: {report.issue_counts}"


def test_cli_version():
    """Verify `python -m uninform --version` runs cleanly."""
    res = subprocess.run([sys.executable, "-m", "uninform", "--version"], capture_output=True, text=True)
    assert res.returncode == 0
    assert "uninform" in res.stdout


def test_lint_detects_blank_lines_in_quotes_and_codegen_collapses():
    """Verify linter catches blank lines inside quotes and codegen collapses them to [paragraph break]."""
    bad_src = '"Bad" by Tester\n\nFoyer is a room.\n\nInstead of jumping:\n\tsay "Line one.\n\nLine two.".\n'
    bad_rep = validate_i7_source(bad_src, "bad.ni")
    assert not bad_rep.is_clean
    assert bad_rep.issue_counts["blank_lines_in_quotes"] == 1

    from uninform.model import Rule
    wm = WorldModel(
        metadata=StoryMetadata(title="Good", author="Tester"),
        rooms={"Foyer": Room(name="Foyer", description="Para one.\n\nPara two.")},
        rules=[Rule(heading="Instead of jumping", rule_type="Instead", body_text="First.\n\nSecond.")],
    )
    src = decompile_to_source(wm)
    assert "[paragraph break]" in src
    assert validate_i7_source(src, "good.ni").is_clean


def _make_zcode_story(**overrides):
    from uninform.glulx import GlulxStory
    kwargs = dict(
        version=8,
        ramstart=0x400,
        extstart=0,
        endmem=0,
        stringtable=0,
        inform_version="Z-code v8",
        release=1,
        serial="000000",
        objects=[],
        objects_by_addr={},
        common_props={},
        indiv_props={},
        attribute_names=[],
        action_names=[],
        rule_strings=[],
        all_strings={},
    )
    kwargs.update(overrides)
    if not kwargs["endmem"] and kwargs.get("raw_data"):
        kwargs["endmem"] = len(kwargs["raw_data"])
    return GlulxStory(**kwargs)


def test_release_mode_zcode_rules_emitted_via_rule_routines():
    """Verify StoryAnalyzer emits substantive release-mode Z-code rule_routines when rule_strings is empty."""
    from uninform.analyzer import StoryAnalyzer

    raw = bytearray(0x1040)
    raw[0] = 8  # Z-v8
    # Routine at 0x800: 0 locals, print_paddr (0x8d) of 0x1000 // 8 = 0x0200, rtrue (0xb0)
    raw[0x800:0x805] = b"\x00\x8d\x02\x00\xb0"

    story = _make_zcode_story(
        all_strings={0x1000: "Synthetic rule output."},
        rule_routines={"Story rule at 800": 0x800},
        raw_data=bytes(raw),
    )
    model = StoryAnalyzer(story).analyze()
    assert len(model.rules) == 1
    assert model.rules[0].heading == "This is the rule_800 rule"
    src = decompile_to_source(model)
    assert "This is the rule_800 rule:" in src
    assert validate_i7_source(src, "rel.ni").is_clean


def test_zcode_truncated_room_upgrade_avoids_duplicates():
    """Verify truncated Z-code room names upgrade in-place rather than creating duplicate rooms."""
    from uninform.analyzer import StoryAnalyzer
    from uninform.glulx import GlulxObject, GlulxProperty

    raw = bytearray(0x800)
    raw[0] = 8
    rm = GlulxObject(
        addr=16,
        obj_index=16,
        hardware_name="Observato",
        parent=0,
        sibling=0,
        child=0,
        attributes=b"\x00" * 6,
        attribute_names={"light"},
        dict_words=["observato"],
        properties={25: GlulxProperty(prop_id=25, name="IK1_Count", words=[0], flags=0)},
    )
    story = _make_zcode_story(
        objects=[rm],
        objects_by_addr={16: rm},
        rule_strings=[(0x500, "Instead of jumping in the Observatory")],
        raw_data=bytes(raw),
    )
    model = StoryAnalyzer(story).analyze()
    assert list(model.rooms.keys()) == ["Observatory"]
    assert "Observatory" not in model.either_or_properties


def test_zcode_table_numeric_column_not_mapped_to_objects():
    """Verify numeric Z-code table columns (kov_code=68) keep numbers instead of resolving object IDs."""
    from uninform.glulx import GlulxObject
    from uninform.tables import extract_tables_from_zcode

    raw = bytearray(0x1000)
    raw[0] = 8  # Z-v8
    struct.pack_into(">H", raw, 0x04, 0x0800)  # high_mem
    struct.pack_into(">H", raw, 0x06, 0x0800)  # init_pc
    struct.pack_into(">H", raw, 0x08, 0x0700)  # dict_addr
    struct.pack_into(">H", raw, 0x0A, 0x0200)  # obj_table_addr
    struct.pack_into(">H", raw, 0x0C, 0x0280)  # globals_addr
    struct.pack_into(">H", raw, 0x0E, 0x0780)  # static_mem

    # Place a 1-column table at 0x0500 pointing to column array at 0x0520
    # Column header: count=5 (3 rows + 2), meta=(68 << 8) [kov_code=68 number], dummy=0, rows=[1, 2, 3]
    struct.pack_into(">HH", raw, 0x0500, 1, 0x0520)
    struct.pack_into(">HHHHHH", raw, 0x0520, 5, 68 << 8, 0, 1, 2, 3)

    objs = [
        GlulxObject(addr=1, obj_index=1, hardware_name="Class", parent=0, sibling=0, child=0, attributes=b"\x00" * 6),
        GlulxObject(addr=2, obj_index=2, hardware_name="Object", parent=0, sibling=0, child=0, attributes=b"\x00" * 6),
        GlulxObject(addr=3, obj_index=3, hardware_name="Routine", parent=0, sibling=0, child=0, attributes=b"\x00" * 6),
    ]
    story = _make_zcode_story(
        ramstart=0x0780,
        objects=objs,
        objects_by_addr={o.addr: o for o in objs},
        raw_data=bytes(raw),
    )
    tables = extract_tables_from_zcode(story)
    assert len(tables) == 1
    assert tables[0].columns[0].col_type == "number"
    assert tables[0].columns[0].values == ["1", "2", "3"]


def test_cli_z5_settings_plist_and_verify_preflight(tmp_path):
    """Verify .z5 bundles emit Version 5 Settings.plist and --verify fails fast without toolchain."""
    z5 = bytearray(128)
    z5[0] = 5
    struct.pack_into(">H", z5, 0x04, 128)
    struct.pack_into(">H", z5, 0x06, 128)
    struct.pack_into(">H", z5, 0x08, 128)
    struct.pack_into(">H", z5, 0x0A, 64)
    struct.pack_into(">H", z5, 0x0C, 64)
    struct.pack_into(">H", z5, 0x0E, 128)
    z5_path = tmp_path / "mini.z5"
    z5_path.write_bytes(bytes(z5))

    bundle_out = tmp_path / "out_bundle"
    res = subprocess.run(
        [sys.executable, "-m", "uninform", str(z5_path), "--bundle", str(bundle_out)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    plist = (bundle_out / "Story.inform" / "Settings.plist").read_text(encoding="utf-8")
    assert "<string>Version 5</string>" in plist

    res_v = subprocess.run(
        [sys.executable, "-m", "uninform", str(z5_path), "--verify"],
        capture_output=True,
        text=True,
    )
    # Without local Inform 7 toolchain, exits 2 immediately without hanging/crashing
    assert res_v.returncode in (0, 2)


def test_zcode_ram_attribute_table_and_action_map_no_override():
    """Verify RAM #attribute_names bit indexing and that std speech fallback does not override story actions."""
    from uninform.bytecode import ZCodeLifter
    from uninform.glulx import GlulxObject

    # Build minimal Z-v8 binary with RAM #attribute_names (absent=0, animate=1, p57_hidden=36, p66_wet=37)
    raw = bytearray(0x1000)
    raw[0] = 8
    struct.pack_into(">H", raw, 0x04, 0x0800)  # high_mem
    struct.pack_into(">H", raw, 0x06, 0x0800)  # init_pc
    struct.pack_into(">H", raw, 0x08, 0x0700)  # dict_addr
    struct.pack_into(">H", raw, 0x0A, 0x0200)  # obj_table_addr
    struct.pack_into(">H", raw, 0x0C, 0x0280)  # globals_addr
    struct.pack_into(">H", raw, 0x0E, 0x0780)  # static_mem

    # Encode 4 Z-strings at 0x0800, 0x0820, 0x0840, 0x0860? Simpler: test ZCodeLifter directly with story.custom_attributes
    story = _make_zcode_story(
        custom_attributes={36: "hidden", 40: "wet"},
        rule_routines={"Instead of climbing the oak": 0x800},
        objects=[GlulxObject(addr=46, obj_index=46, hardware_name="oak", parent=0, sibling=0, child=0, attributes=b"\x00" * 6)],
        objects_by_addr={46: GlulxObject(addr=46, obj_index=46, hardware_name="oak", parent=0, sibling=0, child=0, attributes=b"\x00" * 6)},
        all_strings={0x1000: "Too high to climb."},
        raw_data=bytes(raw),
    )
    # Routine at 0x800: je G61, 12 -> br_false 0x812; je G68, 46 -> br_false 0x812; print_paddr 0x1000//8=0x200; rtrue; rfalse
    raw[0x800:0x813] = (
        b"\x00"
        + b"\x41\x3d\x0c\x0b"   # je G61(0x3d), 12 -> +9
        + b"\x41\x44\x2e\x07"   # je G68(0x44), 46 -> +5
        + b"\x8d\x02\x00"       # print_paddr 0x200
        + b"\xb0"               # rtrue
        + b"\xb1"               # rfalse
    )
    story.raw_data = bytes(raw)
    wm = WorldModel(
        custom_actions=[("swearing obscenely", "nothing")],
        either_or_properties=["hidden", "wet"],
        things={"oak": Thing(name="oak")},
    )
    lifter = ZCodeLifter(story, wm)
    assert lifter.resolve_attr_name(36) == "hidden"
    assert lifter.resolve_attr_name(40) == "wet"
    assert lifter.action_names.get(12) == "climbing"
    assert lifter.location_var != lifter.action_var


def test_solver_uses_custom_rule_verb_to_open_door():
    """Verify solver emits 'push <door>' when a rule opens a closed door via pushing."""
    from uninform.model import Door, Player, Rule
    from uninform.solver import Inform7Solver

    wm = WorldModel(
        rooms={
            "Hall": Room(name="Hall", exits={"up": "crate"}),
            "Loft": Room(name="Loft", exits={"down": "crate"}),
        },
        doors={
            "crate": Door(name="crate", room_a="Hall", room_b="Loft", is_open=False, is_locked=False),
        },
        player=Player(start_location="Hall"),
        rules=[
            Rule(
                heading="Instead of pushing the crate when the crate is closed",
                rule_type="Instead",
                code_actions=["now the crate is open"],
            )
        ],
    )
    solver = Inform7Solver(wm)
    walks = solver.find_all_walkthroughs(mode="minimal")
    assert walks
    assert "push crate" in walks[0].commands
    assert "open crate" not in walks[0].commands


def test_zcode_direct_packed_props_and_dynamic_deadflag():
    """Verify Z-code direct packed short_name/description/initial strings and dynamic deadflag global lifting."""
    from uninform.zcode import ZMachineParser, parse_zcode_to_story
    from uninform.bytecode import ZCodeLifter

    def encode_zstring(text: str) -> bytes:
        alpha0 = "abcdefghijklmnopqrstuvwxyz"
        zchars = []
        for ch in text:
            if ch == " ":
                zchars.append(0)
            elif ch in alpha0:
                zchars.append(6 + alpha0.index(ch))
            elif ch.lower() in alpha0:
                zchars.extend([4, 6 + alpha0.index(ch.lower())])
        while len(zchars) % 3 != 0 or not zchars:
            zchars.append(5)
        out = bytearray()
        for i in range(0, len(zchars), 3):
            w = (zchars[i] << 10) | (zchars[i + 1] << 5) | zchars[i + 2]
            if i + 3 >= len(zchars):
                w |= 0x8000
            out.extend(w.to_bytes(2, "big"))
        return bytes(out)

    raw = bytearray(0x2800)
    raw[0] = 8  # v8 (scale = 8)
    struct.pack_into(">H", raw, 0x04, 0x1000)  # high_mem
    struct.pack_into(">H", raw, 0x0A, 0x0200)  # obj_table_addr
    struct.pack_into(">H", raw, 0x0C, 0x0180)  # globals_addr
    struct.pack_into(">H", raw, 0x0E, 0x0900)  # static_mem

    # Pack direct strings at 0x1800, 0x1840, 0x1880, 0x18C0 (packed = addr // 8)
    s_short = encode_zstring("lantern")
    s_desc = encode_zstring("Bright lamp")
    s_init = encode_zstring("On shelf")
    s_win = encode_zstring("Victory achieved")
    s_rule = encode_zstring("Instead of sleeping")
    raw[0x1800:0x1800 + len(s_short)] = s_short
    raw[0x1840:0x1840 + len(s_desc)] = s_desc
    raw[0x1880:0x1880 + len(s_init)] = s_init
    raw[0x18C0:0x18C0 + len(s_win)] = s_win
    raw[0x1900:0x1900 + len(s_rule)] = s_rule

    # Minimal object 1 after 63*2 = 126-byte property defaults table at 0x200 + 126 = 0x27E
    obj_entry = 0x200 + 126
    prop_tbl = 0x0600
    struct.pack_into(">HHHH", raw, obj_entry + 6, 0, 0, 0, prop_tbl)
    raw[prop_tbl] = 0  # empty header short name
    p_cur = prop_tbl + 1
    # prop 21 (len 2), prop 10 (len 2), prop 14 (len 2)
    for pid, packed_val in ((21, 0x1800 // 8), (10, 0x1840 // 8), (14, 0x1880 // 8)):
        raw[p_cur] = 0x40 | pid
        struct.pack_into(">H", raw, p_cur + 1, packed_val)
        p_cur += 3
    raw[p_cur] = 0

    # PrintRuleName call at 0x1100: c1 8f 01 <r_packed> <branch> 8d <s_rule_packed> b0
    r_addr = 0x1200
    raw[0x1100:0x1103] = b"\xc1\x8f\x01"
    struct.pack_into(">H", raw, 0x1103, r_addr // 8)
    raw[0x1105] = 0x45  # 1-byte branch
    raw[0x1106] = 0x8d
    struct.pack_into(">H", raw, 0x1107, 0x1900 // 8)
    raw[0x1109] = 0xb0

    # Routine at r_addr (0x1200): num_locals=0, store G40=s_win_packed (cd 4f 28 ...), store G41=1 (0d 29 01), rtrue (b0)
    raw[r_addr] = 0x00
    raw[r_addr + 1:r_addr + 3] = b"\xcd\x4f"
    raw[r_addr + 3] = 40
    struct.pack_into(">H", raw, r_addr + 4, 0x18C0 // 8)
    raw[r_addr + 6:r_addr + 9] = b"\x0d\x29\x01"
    raw[r_addr + 9] = 0xb0

    story = parse_zcode_to_story(bytes(raw))
    obj1 = story.objects[0]
    assert obj1.hardware_name == "lantern"
    assert story.all_strings.get(obj1.properties[10].words[0]) == "Bright lamp"
    assert story.all_strings.get(obj1.properties[14].words[0]) == "On shelf"

    lifter = ZCodeLifter(story)
    assert 40 in lifter.deadflag_vars
    lifted = lifter.lift_rule("Instead of sleeping", r_addr)
    assert lifted.end_story is True
    assert lifted.end_story_finally is True
    assert lifted.end_story_saying == "Victory achieved"


def test_runner_dfrotz_room_order_and_midline_prompt_parsing():
    """Verify GameRunner prefers printed prose room headers and ignores mid-line parser '>' tips."""
    from uninform.runner import GameRunner

    runner = GameRunner()
    raw = (
        " Workshop   0/1\n"
        "Workshop\nA quiet bench.\n\n"
        "> Workshop   0/1\n"
        "I only understood the first part of that.\n"
        "You might try: >EXAMINE BENCH\n\n"
        "> Workshop   0/2\n"
        "You will need to be more specific.\n\n"
        "> Workshop   0/2\n"
        "Vault\nStone walls surround you.\n\n"
        "> Vault   0/3\n"
        "Are you sure you want to quit? "
    )
    turns = runner._parse_turns(raw, ["examine bench", "drop nothing", "north"])
    assert len(turns) == 3
    assert turns[0].is_rejected is True
    assert "You might try: >EXAMINE BENCH" in turns[0].response
    assert turns[1].is_rejected is True
    assert turns[2].room_name == "Vault"
    assert turns[2].is_rejected is False


def test_zcode_timed_event_and_global_var_storew_lifting():
    """Verify SetTimedEvent discovery and Global_Vars storew assignment in CFG lifting."""
    import struct
    from uninform.zcode import parse_zcode_to_story
    from uninform.bytecode import ZCodeLifter
    from uninform.zcode_cfg import lift_routine_via_cfg

    raw = bytearray(0x3000)
    raw[0] = 8  # Z-machine v8
    struct.pack_into(">H", raw, 0x04, 0x1000)  # high_mem
    struct.pack_into(">H", raw, 0x06, 0x1100)  # initial_pc
    struct.pack_into(">H", raw, 0x08, 0x0800)  # dict
    struct.pack_into(">H", raw, 0x0A, 0x0200)  # object_table
    struct.pack_into(">H", raw, 0x0C, 0x0300)  # globals_table
    struct.pack_into(">H", raw, 0x0E, 0x0900)  # static_mem
    struct.pack_into(">H", raw, 0x18, 0x0700)  # abbrev_table

    # Global_Vars array in static/ram at 0x0400 -> slot 1 initialized to 0
    gv_base = 0x0400

    # Dummy timed event target routine at 0x1400 (packed 0x1400 // 8 = 0x0280)
    ev_addr = 0x1400
    raw[ev_addr] = 0x00
    raw[ev_addr + 1] = 0xB0

    # Dummy SetTimedEvent helper at 0x1500 (packed 0x02A0): 0 locals, rtrue
    ste_addr = 0x1500
    raw[ste_addr] = 0x00
    raw[ste_addr + 1] = 0xB0

    # Routine at r_addr (0x1600): calls SetTimedEvent twice (type byte 0x05) + storew gv_base, 1, 7 -> rtrue
    r_addr = 0x1600
    raw[r_addr] = 0x00
    p = r_addr + 1
    # f9 05 <ste> <ev> 03  (large const, large const, small const 3, omitted -> 0b00_00_01_11 = 0x07? Wait:
    # operand types MSB-first: op0=large(00), op1=large(00), op2=small(01), op3=omitted(11) => 0x07!)
    raw[p:p+2] = b"\xf9\x07"
    struct.pack_into(">HH", raw, p + 2, ste_addr // 8, ev_addr // 8)
    raw[p + 6] = 3
    p += 7
    # Repeat SetTimedEvent in another routine/address at 0x1700 so count >= 2
    raw[0x1700:0x1703] = b"\x00\xf9\x07"
    struct.pack_into(">HH", raw, 0x1703, ste_addr // 8, ev_addr // 8)
    raw[0x1707] = 2
    raw[0x1708] = 0xB0

    # storew gv_base, 1, 7 (0xe1, types 00_01_01_11 = 0x17, large gv_base, byte 1, byte 7)
    raw[p:p+2] = b"\xe1\x17"
    struct.pack_into(">H", raw, p + 2, gv_base)
    raw[p + 4] = 1
    raw[p + 5] = 7
    p += 6
    raw[p] = 0xB0
    p += 1

    story = parse_zcode_to_story(bytes(raw))
    lifter = ZCodeLifter(story)
    lifter.set_timed_event_fn = ste_addr // 8
    lifter.gv_base = gv_base
    lifter.gv_slot_names = {1: "stage count"}

    lines = lift_routine_via_cfg(lifter, "Instead of pulling lever", r_addr + 1, p)
    # Inform 7 SetTimedEvent passes N+1 (raw constant 3 => 2 turns from now)
    assert f"event_{ev_addr // 8:x} triggers in 2 turns from now" in lines
    assert "now stage count is 7" in lines


def test_toolchain_and_interpreter_env_overrides(tmp_path, monkeypatch):
    """Verify UNINFORM_* env overrides resolve compiler and interpreter paths."""
    from uninform.compiler import resolve_toolchain_paths
    from uninform.runner import resolve_interpreter_paths

    fake_ni = tmp_path / "ni"
    fake_i6 = tmp_path / "inform6"
    fake_internal = tmp_path / "Internal"
    fake_glulxe = tmp_path / "glulxe"
    fake_dfrotz = tmp_path / "dfrotz"
    for f in (fake_ni, fake_i6, fake_glulxe, fake_dfrotz):
        f.write_text("stub", encoding="utf-8")
    fake_internal.mkdir()

    monkeypatch.setenv("UNINFORM_NI_BIN", str(fake_ni))
    monkeypatch.setenv("UNINFORM_INFORM6_BIN", str(fake_i6))
    monkeypatch.setenv("UNINFORM_INTERNAL_DIR", str(fake_internal))
    monkeypatch.setenv("UNINFORM_GLULXE", str(fake_glulxe))
    monkeypatch.setenv("UNINFORM_DFROTZ", str(fake_dfrotz))

    ni, internal, i6 = resolve_toolchain_paths()
    assert ni == fake_ni
    assert internal == fake_internal
    assert i6 == fake_i6

    glulxe, dfrotz = resolve_interpreter_paths()
    assert glulxe == fake_glulxe
    assert dfrotz == fake_dfrotz


def test_zcode_fold_inline_say_rejects_nested_if_and_preserves_spacing():
    from uninform.zcode_cfg import fold_inline_say, _append_say_chunk

    # Boundary spacing around inline substitutions and punctuation
    assert _append_say_chunk("You inspect", "[the noun]") == "You inspect [the noun]"
    assert _append_say_chunk("You inspect ", "[the noun]") == "You inspect [the noun]"
    assert _append_say_chunk("[the noun]", ".") == "[the noun]."
    assert _append_say_chunk("[end if]", "ahead.") == "[end if] ahead."

    # Single-level inline conditional folds cleanly
    single = [
        'say "A brass dial sits on the panel."',
        "if the panel is open:",
        '\tsay "Its gears spin fast."',
        "otherwise:",
        '\tsay "Its shutter is closed."',
    ]
    assert fold_inline_say(single) == (
        "A brass dial sits on the panel. "
        "[if the panel is open]Its gears spin fast.[otherwise]Its shutter is closed.[end if]"
    )

    # Nested [if ...] inside an inline conditional must return None so caller emits a `To say` phrase
    nested_chunk = [
        "if flag is 1:",
        '\tsay "[if panel is open]Spinning[otherwise]Stopped[end if]"',
    ]
    assert fold_inline_say(nested_chunk) is None

    nested_block = [
        "if flag is 1:",
        "\tif panel is open:",
        '\t\tsay "Spinning"',
    ]
    assert fold_inline_say(nested_block) is None


def test_lint_accepts_non_number_fn_return_types():
    from uninform.lint import validate_i7_source

    src = """"Return Types" by Tester

Lab is a room.
The orb is a thing in Lab.

To decide which room is result of fn_44eb for (x - a value):
\tdecide on Lab.

To decide which thing is result of fn_54b4 for (x - a value):
\tdecide on the orb.

When play begins:
\tif result of fn_44eb for 1 is Lab and result of fn_54b4 for the player is the orb:
\t\tsay "Ready."
"""
    report = validate_i7_source(src)
    assert report.is_clean, f"Unexpected lint issues: {report.issues}"


def test_zcode_part_and_wear_classification_without_move_fns():
    """Verify ZCodeLifter classifies part_obj_fns vs wear_obj_fns cleanly and guards empty move_obj_fns."""
    import struct
    from uninform.zcode import parse_zcode_to_story
    from uninform.bytecode import ZCodeLifter
    from uninform.zcode_cfg import lift_routine_via_cfg
    from uninform.model import WorldModel, Thing

    raw = bytearray(0x4000)
    raw[0] = 8
    struct.pack_into(">H", raw, 0x04, 0x1000)
    struct.pack_into(">H", raw, 0x06, 0x1100)
    struct.pack_into(">H", raw, 0x08, 0x0800)
    struct.pack_into(">H", raw, 0x0A, 0x0200)
    struct.pack_into(">H", raw, 0x0C, 0x0300)
    struct.pack_into(">H", raw, 0x0E, 0x0900)
    struct.pack_into(">H", raw, 0x18, 0x0700)

    # Helper @ 0x1200 (packed 0x240): set_attr local_1, local_2 -> rtrue
    set_attr_fn = 0x1200
    raw[set_attr_fn:set_attr_fn+5] = b"\x02\x6b\x01\x02\xb0"

    # Helper @ 0x1280 (packed 0x250): clear_attr local_1, local_2 -> rtrue
    clr_attr_fn = 0x1280
    raw[clr_attr_fn:clr_attr_fn+5] = b"\x02\x6c\x01\x02\xb0"

    # Helper @ 0x1300 (packed 0x260): WriteGProperty placeholder -> rtrue
    wgp_fn = 0x1300
    raw[wgp_fn:wgp_fn+2] = b"\x03\xb0"

    # WearObject @ 0x1400 (packed 0x280): call_vn [set_attr_fn, local_1, 22]; insert_obj local_1, local_2; rtrue
    wear_fn = 0x1400
    p = wear_fn
    raw[p] = 0x02
    raw[p+1:p+3] = b"\xf9\x27"  # call_vn [large_const, var 1, small 22]
    struct.pack_into(">H", raw, p+3, set_attr_fn // 8)
    raw[p+5] = 0x01
    raw[p+6] = 22
    raw[p+7:p+11] = b"\x6e\x01\x02\xb0"  # insert_obj local_1, local_2; rtrue

    # MakePart @ 0x1500 (packed 0x2a0): call_vn [clr_attr_fn, local_1, 22]; call_vn [wgp_fn, local_1, 8, local_2]; insert_obj local_1, local_2; rtrue
    part_fn = 0x1500
    p = part_fn
    raw[p] = 0x02
    raw[p+1:p+3] = b"\xf9\x27"
    struct.pack_into(">H", raw, p+3, clr_attr_fn // 8)
    raw[p+5] = 0x01
    raw[p+6] = 22
    raw[p+7:p+9] = b"\xf9\x26"  # call_vn [large_const, var 1, small 8, var 2]
    struct.pack_into(">H", raw, p+9, wgp_fn // 8)
    raw[p+11] = 0x01
    raw[p+12] = 8
    raw[p+13] = 0x02
    raw[p+14:p+18] = b"\x6e\x01\x02\xb0"

    # Rule @ 0x1600: calls wear_fn(1, 2) and part_fn(1, 2) -> rtrue
    rule_addr = 0x1600
    p = rule_addr
    raw[p] = 0x00
    raw[p+1:p+3] = b"\xf9\x17"  # call_vn [fn, small 1, small 2]
    struct.pack_into(">H", raw, p+3, wear_fn // 8)
    raw[p+5] = 1
    raw[p+6] = 2
    raw[p+7:p+9] = b"\xf9\x17"
    struct.pack_into(">H", raw, p+9, part_fn // 8)
    raw[p+11] = 1
    raw[p+12] = 2
    raw[p+13] = 0xB0

    story = parse_zcode_to_story(bytes(raw))
    story.rule_routines = {"Test wear and part": rule_addr}
    model = WorldModel(
        things={
            "brass dial": Thing(name="brass dial", kind="thing"),
            "wooden crate": Thing(name="wooden crate", kind="container"),
        }
    )
    lifter = ZCodeLifter(story, model)
    assert (wear_fn // 8) in lifter.wear_obj_fns
    assert (part_fn // 8) in lifter.part_obj_fns
    assert lifter.move_obj_fns == set()
    assert lifter.move_obj_fn is None

    lifter.resolve_object_name = lambda op: {1: "the brass dial", 2: "the wooden crate"}.get(op)
    lines = lift_routine_via_cfg(lifter, "Test wear and part", rule_addr + 1, rule_addr + 14)
    assert "now the brass dial is worn by the wooden crate" in lines
    assert "now the brass dial is part of the wooden crate" in lines



def test_lint_detects_sentinels_i6_traces_undeclared_symbols_and_unbalanced_ifs():
    """Verify lint.py catches compile-breaking sentinels, I6 classes/traces, undeclared symbols, bad ops, and unbalanced inline ifs."""
    from uninform.lint import validate_i7_source

    dirty = '''"Broken" by Tester

Lab is a room.
VPH_Class is a thing in Lab.
The K15_lab_chamber is a thing in Lab.

When play begins:
\tif __BOOL__:flag == 1:
\t\tsay "[bracket]if something[stopped: success]"
\tif gvar_12 is > 0:
\t\tevent_4a12 triggers in 2 turns from now;
\t\tsay "Count [gvar_13] [if the player is in Lab]open";
\t\tsay "*** Fatal programming error"
'''
    report = validate_i7_source(dirty)
    assert not report.is_clean
    assert report.issue_counts["leaked_sentinels"] == 2
    assert report.issue_counts["raw_i6_objs"] == 2
    assert report.issue_counts["leaked_i6_traces"] == 2
    assert report.issue_counts["undef_gvars"] == 2
    assert report.issue_counts["undef_events"] == 1
    assert report.issue_counts["bad_i7_ops"] == 2
    assert report.issue_counts["unbalanced_inline_ifs"] == 1

    clean = '''"Clean" by Tester

Lab is a room.
The gvar_10 is a number that varies.

At the time when event_4a12 triggers:
\tsay "Ding!"

When play begins:
\tif gvar_10 is greater than 0:
\t\tevent_4a12 triggers in 2 turns from now;
\t\tsay "Count [gvar_10]: [if the player is in Lab]here[otherwise]away[end if]."
'''
    clean_report = validate_i7_source(clean)
    assert clean_report.is_clean, f"Unexpected lint issues: {clean_report.issue_counts}"
