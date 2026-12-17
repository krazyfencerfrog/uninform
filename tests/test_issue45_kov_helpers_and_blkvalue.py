"""Regression tests for Issue #45: 1-arg KOV property helpers, BlkValue event wrapper unwrapping, KOV enum normalization, and +0/-0 arithmetic simplification."""

from pathlib import Path
from types import SimpleNamespace

from uninform.codegen import decompile_to_source
from uninform.zcode import parse_zcode
from uninform.zcode_cfg import format_kov_prop_value
from uninform.zcode_lifter import ZCodeLifter


def _make_stub_lifter(data: bytes, **kwargs) -> ZCodeLifter:
    lifter = object.__new__(ZCodeLifter)
    lifter.data = data
    lifter.scale = 8
    lifter.parser = SimpleNamespace(version=8, high_mem=0x0100)
    lifter.read_gprop3_fn = kwargs.get("read_gprop3_fn", 0x0200)
    lifter.write_gprop_fn = kwargs.get("write_gprop_fn", 0x0210)
    lifter._prop_val_getter_cache = {}
    lifter._prop_val_setter_cache = {}
    lifter.prop_id_to_name = kwargs.get("prop_id_to_name", {})
    lifter.prop_id_to_kov = kwargs.get("prop_id_to_kov", {})
    lifter.model = kwargs.get("model", None)
    return lifter


def test_format_kov_prop_value_model_dict_fallback():
    """format_kov_prop_value resolves enum integers from model.thing_kov_properties + model.kinds_of_value dict."""
    model = SimpleNamespace(
        thing_kov_properties={"lamp state": "lamp state"},
        kinds_of_value={"lamp state": ["dormant", "glowing", "flickering"]},
    )
    lifter = _make_stub_lifter(
        b"\x00" * 0x200,
        prop_id_to_name={77: "lamp state"},
        prop_id_to_kov={},
        model=model,
    )
    assert format_kov_prop_value(lifter, 77, "1") == "dormant"
    assert format_kov_prop_value(lifter, 77, "2") == "glowing"
    assert format_kov_prop_value(lifter, 77, "3") == "flickering"
    assert format_kov_prop_value(lifter, 77, "99") == "99"


def test_match_prop_val_getter_and_setter():
    """ZCodeLifter matches 1-local ReadGProperty==const predicates and WriteGProperty(..., const) setters."""
    buf = bytearray(0x0400)
    # Getter at 0x0100 (packed 0x20): 1 local; call_vs 0x0200, 9, local1, 77 -> sp; je sp, 2 ?rtrue; rfalse
    getter_pc = 0x0100
    buf[getter_pc : getter_pc + 14] = bytes([
        0x01,                    # 1 local
        0xE0, 0x19,              # call_vs (large, small, var, small)
        0x02, 0x00,              # read_gprop3_fn = 0x0200
        0x09,                    # OBJECT_TY = 9 (6G60)
        0x01,                    # local1
        0x4D,                    # prop_id = 77
        0x00,                    # store -> sp
        0x41, 0x00, 0x02, 0xC1,  # je (var, small) sp, 2 ?rtrue
        0xB1,                    # rfalse
    ])

    # Setter at 0x0120 (packed 0x24): 1 local; call_vn2 0x0210, 10, local1, 77, 3; rtrue
    setter_pc = 0x0120
    buf[setter_pc : setter_pc + 11] = bytes([
        0x01,                    # 1 local
        0xFA, 0x19, 0x7F,        # call_vn2 (large, small, var, small, small)
        0x02, 0x10,              # write_gprop_fn = 0x0210
        0x0A,                    # OBJECT_TY = 10 (6M62)
        0x01,                    # local1
        0x4D,                    # prop_id = 77
        0x03,                    # const_val = 3
        0xB0,                    # rtrue
    ])

    # Non-matching 0-local routine at 0x0140 (packed 0x28)
    buf[0x0140 : 0x0142] = bytes([0x00, 0xB0])

    lifter = _make_stub_lifter(bytes(buf))
    assert lifter.match_prop_val_getter(0x20) == (77, 2)
    assert lifter.match_prop_val_setter(0x24) == (77, 3)
    assert lifter.match_prop_val_getter(0x28) is None
    assert lifter.match_prop_val_setter(0x28) is None


def test_unwrap_blkvalue_wrapper():
    """unwrap_blkvalue_wrapper unwraps 0-local BlkValueCreate/call_2s inner(sp)/BlkValueFree frames."""
    buf = bytearray(0x0400)
    w_pc = 0x0100
    buf[w_pc : w_pc + 26] = bytes([
        0x00,                                # 0 locals
        0xE0, 0x3F, 0x02, 0x20, 0x00,        # call_vs 0x0220 -> sp
        0xE1, 0x5B, 0x00, 0x00, 0x00,        # storew 0, 0, sp
        0xD9, 0x2F, 0x00, 0x30, 0x00, 0x00,  # call_2s 0x0030, sp -> sp
        0x55, 0x00, 0x01, 0x00,              # sub sp, 1 -> sp
        0xDA, 0x2F, 0x02, 0x30, 0x00,        # call_2n 0x0230, sp
        0xB8,                                # ret_popped
    ])
    buf[0x0180 : 0x0182] = bytes([0x00, 0xB0])

    lifter = _make_stub_lifter(bytes(buf))
    assert lifter.unwrap_blkvalue_wrapper(0x0100) == 0x0180
    assert lifter.unwrap_blkvalue_wrapper(0x0180) == 0x0180


def test_zcode_v8_roundtrip_kov_enum_and_timed_event(tmp_path: Path):
    """Compile an Inform 7 v8 story with a printed thing-owned KOV enum property and timed event; verify clean decompile & rebuild."""
    from tests.test_zcode import compile_z8_story

    src = """"Test45" by "Tester"

The Study is a room.
A lamp state is a kind of value. The lamp states are dormant, glowing, and flickering.
A thing has a lamp state.
The lantern is a thing in the Study. The lamp state of the lantern is dormant.

Instead of examining the lantern:
\tif the lamp state of the lantern is dormant:
\t\tnow the lamp state of the lantern is glowing;
\t\tsay "The lantern is now [lamp state of the lantern].";
\t\tthe spark fades in 2 turns from now;
\totherwise:
\t\tsay "The lantern is [lamp state of the lantern]."

At the time when the spark fades:
\tnow the lamp state of the lantern is flickering;
\tsay "The lantern flickers."
"""
    z8_path = compile_z8_story(src, tmp_path / "orig")
    decomp = decompile_to_source(parse_zcode(z8_path.read_bytes()))

    assert "glowing" in decomp and "flickering" in decomp and "dormant" in decomp
    assert "lamp state of the lantern is 1" not in decomp
    assert "lamp state of the lantern is 2" not in decomp
    assert "lamp state of the lantern is 3" not in decomp

    z8_rebuilt = compile_z8_story(decomp, tmp_path / "rebuilt")
    assert z8_rebuilt.exists() and z8_rebuilt.stat().st_size > 0
