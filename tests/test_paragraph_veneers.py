"""Regression tests for Issue #35: structural fingerprinting of Inform 7 paragraphing veneers."""

from types import SimpleNamespace
from typing import Dict, List, Optional, Set

from uninform.glulx_cfg import lift_glulx_routine_via_cfg
from uninform.glulx_lifter import GlulxInstruction, GlulxLifter, GlulxOperand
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
    discover_paragraph_veneers = ZCodeLifter.discover_paragraph_veneers
    follow_rule_fn = None
    print_str_fn = None
    try_action_addr = None
    write_gprop_fn = None
    adj_setters: Dict[int, str] = {}
    adj_setter_negated: Dict[int, bool] = {}
    action_names: Dict[int, str] = {}
    custom_text_prop_names: Dict[int, str] = {}
    addr_to_rule_heading: Dict[int, str] = {}

    def __init__(self, data: bytearray, rule_routines: Dict[str, int]) -> None:
        self.data = data
        self.scale = 8
        self.parser = _DummyZParser()
        self.story = SimpleNamespace(
            inform_version="Z-code v8",
            all_strings={},
            objects=[],
            objects_by_addr={},
            rule_routines=rule_routines,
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
        self.para_helper_fn: Optional[int] = None
        self.divide_paragraph_fn: Optional[int] = None
        self.run_paragraph_on_fn: Optional[int] = None
        self.para_noop_fns: Set[int] = set()
        self.say_p_var: Optional[int] = None
        self.say_pc_var: Optional[int] = None
        self.say_pc_save_var: Optional[int] = None
        self.internal_para_vars: Set[int] = set()
        self.db_rule_fn = None
        self.text_print_fn = None
        self.rulebook_succeeds_fn = None
        self.rulebook_fails_fn = None

    def resolve_object_name(self, op) -> Optional[str]:
        return None

    def resolve_var_name(self, var_num: int) -> Optional[str]:
        return f"global_{var_num}" if var_num >= 0x10 else None

    def resolve_attr_name(self, attr_num: int) -> Optional[str]:
        return None

    def resolve_prop_name(self, prop_num: int) -> Optional[str]:
        return None

    def resolve_string_block(self, addr: int) -> Optional[str]:
        return None


class _DummyGlulxLifter:
    discover_paragraph_veneers = GlulxLifter.discover_paragraph_veneers

    def __init__(self, routines: Dict[int, List[GlulxInstruction]], rule_routines: Dict[str, int]) -> None:
        self.data = bytearray(0x800)
        self.ramstart = 0x600
        self.story = SimpleNamespace(
            inform_version="Glulx",
            all_strings={0x500: "Hello world."},
            objects=[],
            objects_by_addr={},
            rule_routines=rule_routines,
            raw_data=bytes(self.data),
            ramstart=self.ramstart,
        )
        self.model = WorldModel()
        self.routines = routines
        self.gv_var_info: Dict[str, tuple[str, str]] = {}
        self.gv_slot_names: Dict[int, str] = {}
        self.ram_to_table: Dict[int, object] = {}
        self.global_names: Dict[int, str] = {}
        self.ram_to_obj: Dict[int, object] = {}
        self.divide_paragraph_addr: Optional[int] = None
        self.run_paragraph_on_addr: Optional[int] = None
        self.para_noop_addrs: Set[int] = set()
        self.say_p_addr: Optional[int] = None
        self.say_pc_addr: Optional[int] = None
        self.say_pc_save_addr: Optional[int] = None
        self.internal_para_ram_addrs: Set[int] = set()

    def disassemble_routine(self, addr: int, max_instructions: int = 90, strict_return: bool = True) -> List[GlulxInstruction]:
        return self.routines.get(addr, [])[:max_instructions]

    def resolve_operand(self, op: GlulxOperand, stack: Optional[List[str]] = None) -> Optional[str]:
        if op.kind == "const":
            return str(op.val)
        if op.kind == "local":
            return f"local_{op.val // 4}"
        if op.kind == "stack":
            return stack.pop() if stack else "0"
        return f"ram_{op.val:x}"


class TestParagraphVeneers:
    def test_glulx_fingerprints_divide_paragraph_and_run_paragraph_on(self) -> None:
        """Glulx DivideParagraphPoint and RunParagraphOn are fingerprinted structurally and lifted cleanly."""
        say_p = 0x620
        say_pc = 0x624
        say_pc_save = 0x628
        dpp_addr = 0x200
        rpo_addr = 0x280
        pc_noop_addr = 0x2C0
        rule_addr = 0x100

        routines: Dict[int, List[GlulxInstruction]] = {
            dpp_addr: [
                GlulxInstruction(0x200, 0x22, "jz", [GlulxOperand(5, "ram", say_p), GlulxOperand(1, "const", 20)]),
                GlulxInstruction(0x204, 0x70, "streamchar", [GlulxOperand(1, "const", 10)]),
                GlulxInstruction(0x208, 0x40, "copy", [GlulxOperand(0, "const", 0), GlulxOperand(5, "ram", say_p)]),
                GlulxInstruction(0x20C, 0x19, "bitor", [GlulxOperand(5, "ram", say_pc), GlulxOperand(1, "const", 1), GlulxOperand(5, "ram", say_pc)]),
                GlulxInstruction(0x210, 0x18, "bitand", [GlulxOperand(5, "ram", say_pc), GlulxOperand(1, "const", 2), GlulxOperand(8, "stack", 0)]),
                GlulxInstruction(0x214, 0x18, "bitand", [GlulxOperand(5, "ram", say_pc), GlulxOperand(1, "const", 4), GlulxOperand(8, "stack", 0)]),
                GlulxInstruction(0x218, 0x19, "bitor", [GlulxOperand(5, "ram", say_pc), GlulxOperand(1, "const", 16), GlulxOperand(5, "ram", say_pc)]),
                GlulxInstruction(0x21C, 0x18, "bitand", [GlulxOperand(5, "ram", say_pc), GlulxOperand(1, "const", 1), GlulxOperand(5, "ram", say_pc_save)]),
                GlulxInstruction(0x220, 0x31, "return", [GlulxOperand(1, "const", 1)]),
            ],
            rpo_addr: [
                GlulxInstruction(0x280, 0x40, "copy", [GlulxOperand(0, "const", 0), GlulxOperand(5, "ram", say_p)]),
                GlulxInstruction(0x284, 0x19, "bitor", [GlulxOperand(5, "ram", say_pc), GlulxOperand(1, "const", 2), GlulxOperand(5, "ram", say_pc)]),
                GlulxInstruction(0x288, 0x19, "bitor", [GlulxOperand(5, "ram", say_pc), GlulxOperand(1, "const", 4), GlulxOperand(5, "ram", say_pc)]),
                GlulxInstruction(0x28C, 0x31, "return", [GlulxOperand(1, "const", 1)]),
            ],
            pc_noop_addr: [
                GlulxInstruction(0x2C0, 0x40, "copy", [GlulxOperand(1, "const", 1), GlulxOperand(5, "ram", say_p)]),
                GlulxInstruction(0x2C4, 0x31, "return", [GlulxOperand(1, "const", 1)]),
            ],
            rule_addr: [
                GlulxInstruction(0x100, 0x72, "streamstr", [GlulxOperand(2, "const", 0x500)]),
                GlulxInstruction(0x104, 0x160, "callf", [GlulxOperand(2, "const", dpp_addr), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x108, 0x160, "callf", [GlulxOperand(2, "const", rpo_addr), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x10C, 0x160, "callf", [GlulxOperand(2, "const", pc_noop_addr), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x110, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
        }

        lifter = _DummyGlulxLifter(routines, rule_routines={"test_rule": rule_addr})
        lifter.discover_paragraph_veneers()

        assert lifter.divide_paragraph_addr == dpp_addr
        assert lifter.run_paragraph_on_addr == rpo_addr
        assert pc_noop_addr in lifter.para_noop_addrs
        assert lifter.say_p_addr == say_p
        assert lifter.say_pc_addr == say_pc
        assert lifter.say_pc_save_addr == say_pc_save

        lines = lift_glulx_routine_via_cfg(lifter, "Carry out testing:", routines[rule_addr])
        joined = "\n".join(lines)
        assert "run phrase_" not in joined
        assert "Hello world." in joined
        assert "[run paragraph on]" in joined

    def test_zcode_fingerprints_divide_paragraph_and_run_paragraph_on(self) -> None:
        """Z-code DivideParagraphPoint and RunParagraphOn are fingerprinted structurally and lifted cleanly."""
        data = bytearray(0x2600)
        scale = 8
        dpp_packed = 0x2100 // scale  # 0x0420
        rpo_packed = 0x2180 // scale  # 0x0430
        say_p = 32
        say_pc = 33

        # DivideParagraphPoint @ 0x2100 (0 locals):
        # jz say_p (+14), new_line, store say_p=0, or say_pc|1->say_pc, and say_pc&2->sp, and say_pc&4->sp, or say_pc|16->say_pc, rtrue
        dpp_body = bytes([
            0,
            0xA0, say_p, 0xCE,       # jz say_p -> +14
            0xBB,                    # new_line
            0x0D, say_p, 0,          # store say_p, 0
            0x48, say_pc, 1, say_pc, # or say_pc, 1 -> say_pc
            0x49, say_pc, 2, 0,      # and say_pc, 2 -> sp
            0x49, say_pc, 4, 0,      # and say_pc, 4 -> sp
            0x48, say_pc, 16, say_pc,# or say_pc, 16 -> say_pc
            0xB0,                    # rtrue
        ])
        data[0x2100 : 0x2100 + len(dpp_body)] = dpp_body

        # RunParagraphOn @ 0x2180 (1 local):
        # store say_p=0, or say_pc|2->say_pc, or say_pc|4->say_pc, rtrue
        rpo_body = bytes([
            1,
            0x0D, say_p, 0,          # store say_p, 0
            0x48, say_pc, 2, say_pc, # or say_pc, 2 -> say_pc
            0x48, say_pc, 4, say_pc, # or say_pc, 4 -> say_pc
            0xB0,                    # rtrue
        ])
        data[0x2180 : 0x2180 + len(rpo_body)] = rpo_body

        # Rule @ 0x2000 (0 locals): call_1n dpp, call_1n rpo, store say_p=1, rtrue
        rule_body = bytes([
            0,
            0x8F, (dpp_packed >> 8) & 0xFF, dpp_packed & 0xFF,
            0x8F, (rpo_packed >> 8) & 0xFF, rpo_packed & 0xFF,
            0x0D, say_p, 1,
            0xB0,
        ])
        data[0x2000 : 0x2000 + len(rule_body)] = rule_body

        lifter = _DummyZLifter(data, rule_routines={"test_rule": 0x2000})
        lifter.discover_paragraph_veneers()

        assert lifter.divide_paragraph_fn == dpp_packed
        assert lifter.run_paragraph_on_fn == rpo_packed
        assert lifter.say_p_var == say_p
        assert lifter.say_pc_var == say_pc

        lines = lift_routine_via_cfg(lifter, "Carry out testing:", 0x2001, 0x2000 + len(rule_body))
        joined = "\n".join(lines)
        assert "run phrase_" not in joined
        assert "global_32" not in joined
        assert "[run paragraph on]" in joined
