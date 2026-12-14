"""Regression tests for Issue #37: Z-code YesOrNo() fingerprinting and sw__var (var 255) suppression."""

from types import SimpleNamespace
from typing import Dict, Optional, Set

from uninform.model import WorldModel
from uninform.zcode_cfg import lift_routine_via_cfg
from uninform.zcode_lifter import ZCodeLifter


class _DummyZParser:
    version = 8
    high_mem = 0x1000
    static_mem = 0x0800
    globals_addr = 0x0100

    def decode_zstring(self, addr: int) -> tuple[str, int]:
        return "", addr + 2


class _DummyZLifter:
    step_instruction = ZCodeLifter.step_instruction
    decode_branch = ZCodeLifter.decode_branch
    is_yes_or_no_fn = ZCodeLifter.is_yes_or_no_fn
    follow_rule_fn = None
    print_str_fn = None
    try_action_addr = None
    write_gprop_fn = None
    adj_setters: Dict[int, str] = {}
    adj_setter_negated: Dict[int, bool] = {}
    action_names: Dict[int, str] = {}
    custom_text_prop_names: Dict[int, str] = {}
    addr_to_rule_heading: Dict[int, str] = {}

    def __init__(self, data: bytearray) -> None:
        self.data = data
        self.scale = 8
        self.parser = _DummyZParser()
        self.story = SimpleNamespace(
            inform_version="Z-code v8",
            all_strings={},
            objects=[],
            objects_by_addr={},
            rule_routines={},
            raw_data=bytes(self.data),
        )
        self.model = WorldModel()
        self.gv_var_info: Dict[str, tuple[str, str]] = {}
        self.gv_slot_names: Dict[int, str] = {}
        self.pronoun_say_addrs: Dict[int, str] = {}
        self.place_in_scope_fn = None
        self.debug_rules_var = None
        self.deadflag_vars: Set[int] = set()
        self.table_rows_fn = None
        self.list_get_length_fn = None
        self._active_local_names: Dict[int, str] = {}
        self.ram_to_table: Dict[int, object] = {}
        self.db_rule_fn = None
        self.text_print_fn = None
        self.rulebook_succeeds_fn = None
        self.rulebook_fails_fn = None

    def resolve_object_name(self, op) -> Optional[str]:
        return None

    def resolve_var_name(self, var_num: int) -> Optional[str]:
        return None

    def resolve_attr_name(self, attr_num: int) -> Optional[str]:
        return None

    def resolve_prop_name(self, prop_num: int) -> Optional[str]:
        return None

    def resolve_string_block(self, addr: int) -> Optional[str]:
        return None


class TestZCodeYesOrNoAndSwVar:
    def test_yes_or_no_fingerprinted_and_lifted_to_player_consents(self) -> None:
        """Z-code routine with aread + multi-word dictionary je lifts to 'if the player consents:'."""
        data = bytearray(0x2600)
        scale = 8
        yn_packed = 0x2100 // scale     # 0x0420
        other_packed = 0x2180 // scale  # 0x0430

        yn_body = bytes([
            1,
            0xE4, 0x0F, 0x09, 0x00, 0x09, 0x80, 0xFF,
            0xC1, 0x83, 1, 0x0A, 0x00, 0x0A, 0x10, 0xC1,
            0xB1,
        ])
        data[0x2100 : 0x2100 + len(yn_body)] = yn_body
        data[0x2180:0x2182] = bytes([0, 0xB0])

        rule_body = bytes([
            0,
            0x88, (yn_packed >> 8) & 0xFF, yn_packed & 0xFF, 0x00,
            0xA0, 0x00, 0xC6,
            0x54, 33, 1, 33,
            0xB0,
        ])
        data[0x2000 : 0x2000 + len(rule_body)] = rule_body

        lifter = _DummyZLifter(data)
        assert lifter.is_yes_or_no_fn(yn_packed)
        assert not lifter.is_yes_or_no_fn(other_packed)

        lines = lift_routine_via_cfg(lifter, "Instead of quitting:", 0x2001, 0x2000 + len(rule_body))
        joined = "\n".join(lines)
        assert "fn_" not in joined
        assert "if the player consents:" in joined
        assert "increase global_33 by 1" in joined

    def test_sw_var_255_suppressed_from_output(self) -> None:
        """Unaliased Z-code var 255 (sw__var / temp_global) never leaks as global_255 or __SW_VAR__."""
        data = bytearray(0x2400)
        rule_body = bytes([
            0,
            0x96, 0xFF,
            0xA0, 0xFF, 0xC6,
            0x54, 33, 1, 33,
            0xAB, 0xFF,
        ])
        data[0x2000 : 0x2000 + len(rule_body)] = rule_body

        lifter = _DummyZLifter(data)
        lines = lift_routine_via_cfg(lifter, "To decide which number is test_sw:", 0x2001, 0x2000 + len(rule_body))
        joined = "\n".join(lines)
        assert "global_255" not in joined
        assert "__SW_VAR__" not in joined
        assert "decide on 0" in joined
