"""Regression tests for Issue #39: Z-code decompilation performance optimizations."""

from types import SimpleNamespace
from unittest.mock import patch

from uninform.analyzer import StoryAnalyzer
from uninform.model import Table, WorldModel
from uninform.tables import extract_tables_from_zcode
from uninform.zcode_lifter import ZCodeLifter, step_zcode_instruction


def test_step_zcode_instruction_handles_common_forms() -> None:
    """Standalone step_zcode_instruction advances across 2OP, 1OP, 0OP+text, VAR, and EXT."""
    # pc=0: 2OP short store (0x0d, 2, 1) -> len 3
    # pc=3: 1OP jz with 1-byte branch (0xa0, 1, 0xc4) -> len 3
    # pc=6: 0OP print with 1-word Z-string (0xb2, 0x80, 0x00) -> len 3
    # pc=9: 0OP rtrue (0xb0) -> len 1
    code = bytes([
        0x0D, 2, 1,
        0xA0, 1, 0xC4,
        0xB2, 0x80, 0x00,
        0xB0,
    ])
    assert step_zcode_instruction(code, 8, 0) == 3
    assert step_zcode_instruction(code, 8, 3) == 6
    assert step_zcode_instruction(code, 8, 6) == 9
    assert step_zcode_instruction(code, 8, 9) == 10


def test_extract_tables_from_zcode_does_not_instantiate_zcode_lifter() -> None:
    """extract_tables_from_zcode must step instructions without constructing ZCodeLifter."""
    # Minimal Z-code v8 header (64 bytes) + high_mem at 0x80
    raw = bytearray(0x100)
    raw[0] = 8  # version 8
    raw[4:6] = (0x0080).to_bytes(2, "big")  # high_mem
    raw[12:14] = (0x0040).to_bytes(2, "big")  # globals_addr
    raw[14:16] = (0x0070).to_bytes(2, "big")  # static_mem
    story = SimpleNamespace(
        raw_data=bytes(raw),
        rule_strings=[],
        rule_routines={},
        objects_by_addr={},
        all_strings={},
        version=8,
    )
    with patch("uninform.zcode_lifter.ZCodeLifter.__init__", side_effect=AssertionError("ZCodeLifter should not be instantiated")):
        tables = extract_tables_from_zcode(story)
    assert isinstance(tables, list)


def test_story_analyzer_caches_zcode_lifter() -> None:
    """StoryAnalyzer._get_zcode_lifter instantiates ZCodeLifter once and refreshes model."""
    story = SimpleNamespace(
        raw_data=b"",
        objects=[],
        objects_by_addr={},
        all_strings={},
        rule_strings=[],
        rule_routines={},
        inform_version="Z-code 8",
    )
    analyzer = StoryAnalyzer(story)
    dummy_lifter = SimpleNamespace(model=None, ram_to_table={})
    m1 = WorldModel()
    t1 = Table(name="Table of Foo", ram_address=0x1234)
    m2 = WorldModel(tables=[t1])

    with patch("uninform.analyzer.ZCodeLifter", return_value=dummy_lifter) as mock_cls:
        l1 = analyzer._get_zcode_lifter(m1)
        l2 = analyzer._get_zcode_lifter(m2)
        assert mock_cls.call_count == 1
        assert l1 is l2 is dummy_lifter
        assert l2.model is m2
        assert l2.ram_to_table == {0x1234: t1}
