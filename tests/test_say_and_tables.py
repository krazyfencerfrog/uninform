"""Regression tests for Issue #32: say substitutions and table-entry lifting."""

from types import SimpleNamespace
from typing import Dict, List, Optional

from uninform.glulx_cfg import lift_glulx_routine_via_cfg
from uninform.glulx_lifter import GlulxInstruction, GlulxOperand
from uninform.model import Table, TableColumn, WorldModel
from uninform.zcode_cfg import format_say_var_token, lift_routine_via_cfg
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
    follow_rule_fn = None
    print_str_fn = None
    try_action_addr = None
    write_gprop_fn = None
    adj_setters: Dict[int, str] = {}
    adj_setter_negated: Dict[int, bool] = {}
    action_names: Dict[int, str] = {}
    custom_text_prop_names: Dict[int, str] = {}
    addr_to_rule_heading: Dict[int, str] = {}

    def __init__(self, code_bytes: bytes, base_addr: int = 0x2000) -> None:
        self.data = bytearray(base_addr + len(code_bytes) + 32)
        self.data[base_addr : base_addr + len(code_bytes)] = code_bytes
        self.scale = 8
        self.parser = _DummyZParser()
        self.story = SimpleNamespace(
            inform_version="Z-code v8",
            all_strings={},
            objects=[],
            objects_by_addr={},
            raw_data=bytes(self.data),
        )
        self.model = WorldModel()
        self.gv_var_info: Dict[str, tuple[str, str]] = {}
        self.gv_slot_names: Dict[int, str] = {}
        self.pronoun_say_addrs: Dict[int, str] = {}
        self.place_in_scope_fn = None
        self.debug_rules_var = None
        self.deadflag_vars: set[int] = set()
        self.table_rows_fn = None
        self.list_get_length_fn = None
        self._active_local_names: Dict[int, str] = {}
        self.custom_local_names: Dict[int, str] = {}
        self.ram_to_table: Dict[int, Table] = {}
        self.text_print_fn: Optional[int] = 0x0300
        self.table_lookup_fn: Optional[int] = 0x0310
        self.string_blocks: Dict[int, str] = {}

    def resolve_object_name(self, op) -> Optional[str]:
        return None

    def resolve_var_name(self, var_num: int) -> Optional[str]:
        if var_num in self.custom_local_names:
            return self.custom_local_names[var_num]
        return f"global_{var_num}" if var_num >= 0x10 else None

    def resolve_attr_name(self, attr_num: int) -> Optional[str]:
        return None

    def resolve_prop_name(self, prop_num: int) -> Optional[str]:
        return None

    def resolve_string_block(self, addr: int) -> Optional[str]:
        return self.string_blocks.get(addr)


class _DummyGlulxLifter:
    def __init__(self) -> None:
        self.data = bytearray(0x400)
        self.ramstart = 0x200
        self.story = SimpleNamespace(
            inform_version="Glulx",
            all_strings={},
            objects=[],
            objects_by_addr={},
            raw_data=bytes(self.data),
            ramstart=0x200,
        )
        self.model = WorldModel()
        self.gv_var_info: Dict[str, tuple[str, str]] = {}
        self.gv_slot_names: Dict[int, str] = {}
        self.ram_to_table: Dict[int, Table] = {}
        self.global_names: Dict[int, str] = {}
        self.ram_to_obj: Dict[int, object] = {}
        self.table_lookup_addr = 0x180
        self.text_ty_say_addr = 0x190
        self.string_blocks: Dict[int, str] = {}

    def resolve_operand(self, op: GlulxOperand, stack: Optional[List[str]] = None) -> Optional[str]:
        if op.kind == "const":
            return str(op.val)
        if op.kind == "local":
            return f"local_{op.val // 4}"
        if op.kind == "stack":
            return stack.pop() if stack else "0"
        return f"ram_{op.val:x}"

    def resolve_string_block(self, addr: int) -> Optional[str]:
        return self.string_blocks.get(addr)


class TestSaySubstitutionsAndTableEntries:
    def test_format_say_var_token_strips_article_on_table_entry(self) -> None:
        assert format_say_var_token("the reply entry") == "reply entry"
        assert format_say_var_token("the score") == "score"
        assert format_say_var_token("a1") == "a1"

    def test_zcode_text_print_brackets_runtime_param(self) -> None:
        """TEXT_TY_Say(a1) must emit say "[a1]", never literal say "a1"."""
        # VAR:0x1a (call_2n): opcode 0xda, types 0b00_10_11_11 = 0x2f, fn=0x0300, arg=var 1
        code = bytes([
            0xDA, 0x2F, 0x03, 0x00, 1,  # call_2n 0x0300, local_1
            0xB0,                        # rtrue
        ])
        lifter = _DummyZLifter(code, base_addr=0x2000)
        lifter.custom_local_names[1] = "a1"
        lines = lift_routine_via_cfg(lifter, "To say helper (a1 - text):", 0x2000, 0x2000 + len(code))
        joined = "\n".join(lines)
        assert 'say "a1"' not in joined
        assert 'say "[a1]"' in joined

    def test_zcode_text_print_keeps_literal_string_block(self) -> None:
        """TEXT_TY_Say(string_block_addr) emits a literal string without brackets."""
        # VAR:0x1a (call_2n): types 0b00_00_11_11 = 0x0f, fn=0x0300, arg=0x0400
        code = bytes([
            0xDA, 0x0F, 0x03, 0x00, 0x04, 0x00,  # call_2n 0x0300, 0x0400
            0xB0,                                 # rtrue
        ])
        lifter = _DummyZLifter(code, base_addr=0x2000)
        lifter.string_blocks[0x0400] = "Hello there."
        lines = lift_routine_via_cfg(lifter, "To run test_lit:", 0x2000, 0x2000 + len(code))
        joined = "\n".join(lines)
        assert 'say "Hello there."' in joined
        assert 'say "[Hello there.]"' not in joined

    def test_zcode_table_entry_in_condition_has_no_brackets(self) -> None:
        """TableLookUpEntry used in a condition must emit 'the reply entry', not '[reply entry]'."""
        # pc+0:  call_vs 0x0310, 0x0500 (table), 1 (col), 1 (row) -> sp (0):
        #        opcode 0xe0, types 0b00_00_01_01 = 0x05, 0x03 0x10, 0x05 0x00, 0x01, 0x01, store=0 (9 bytes)
        # pc+9:  je global_33, sp -> pc+17 (branch true +6 -> 9+4+6-2=17): [0x61, 33, 0, 0xc6] (4 bytes)
        # pc+13: add global_33, 1 -> global_33: [0x54, 33, 1, 33] (4 bytes)
        # pc+17: rtrue: [0xb0]
        code = bytes([
            0xE0, 0x05, 0x03, 0x10, 0x05, 0x00, 0x01, 0x01, 0x00,
            0x61, 33, 0, 0xC6,
            0x54, 33, 1, 33,
            0xB0,
        ])
        lifter = _DummyZLifter(code, base_addr=0x2000)
        tbl = Table(name="Table of Replies", ram_address=0x0500, columns=[TableColumn(name="reply", col_type="number")])
        lifter.ram_to_table[0x0500] = tbl
        lines = lift_routine_via_cfg(lifter, "To run test_tbl_cond:", 0x2000, 0x2000 + len(code))
        joined = "\n".join(lines)
        assert "[reply entry]" not in joined
        assert "the reply entry" in joined

    def test_zcode_global_table_pointer_ct0_resolves_column_and_says_bracketed(self) -> None:
        """store ct_0, TableAddr; TableLookUpEntry(ct_0, 1, local_1) -> TEXT_TY_Say emits say "[reply entry]"."""
        # pc+0:  store global_40, 0x0500 -> VAR/2OP:13 small_const(40), large_const(0x0500)
        #        Use VAR form 0xcd (2OP:13 store): types 0b01_00_11_11 = 0x4f, 40, 0x05, 0x00 (5 bytes)
        # pc+5:  call_vs 0x0310, global_40, 1, local_1 -> sp:
        #        opcode 0xe0, types 0b00_10_01_10 = 0x26, 0x03 0x10, 40, 1, 1, store=0 (8 bytes)
        # pc+13: call_2n 0x0300, sp:
        #        opcode 0xda, types 0b00_10_11_11 = 0x2f, 0x03 0x00, 0 (5 bytes)
        # pc+18: rtrue: [0xb0]
        code = bytes([
            0xCD, 0x4F, 40, 0x05, 0x00,
            0xE0, 0x26, 0x03, 0x10, 40, 1, 1, 0,
            0xDA, 0x2F, 0x03, 0x00, 0,
            0xB0,
        ])
        lifter = _DummyZLifter(code, base_addr=0x2000)
        tbl = Table(name="Table of Replies", ram_address=0x0500, columns=[TableColumn(name="reply", col_type="text")])
        lifter.ram_to_table[0x0500] = tbl
        lines = lift_routine_via_cfg(lifter, "To run test_ct0:", 0x2000, 0x2000 + len(code))
        joined = "\n".join(lines)
        assert 'say "[reply entry]"' in joined
        assert "of the table" not in joined

    def test_glulx_table_entry_condition_and_say_substitutions(self) -> None:
        """Glulx ram_tables (ct_0), unbracketed condition entries, and bracketed TEXT_TY_Say."""
        # 0x100: copy 0x300 (TableAddr) -> ram 0x220 (ct_0)
        # 0x104: callfiii 0x180 (table_lookup), ram 0x220, 1, local_0 -> local_4
        # 0x108: jne local_4, 5 -> 0x114 (offset = 0x114 - 0x10c + 2 = 10)
        # 0x10c: callfi 0x190 (text_ty_say), local_4 -> discard (local_8)
        # 0x110: callfi 0x190 (text_ty_say), local_0 -> discard (local_8)
        # 0x114: return 0
        insts = [
            GlulxInstruction(0x100, 0x40, "copy", [GlulxOperand(2, "const", 0x300), GlulxOperand(6, "ram", 0x220)]),
            GlulxInstruction(
                0x104,
                0x163,
                "callfiii",
                [
                    GlulxOperand(2, "const", 0x180),
                    GlulxOperand(6, "ram", 0x220),
                    GlulxOperand(1, "const", 1),
                    GlulxOperand(9, "local", 0),
                    GlulxOperand(9, "local", 4),
                ],
            ),
            GlulxInstruction(0x108, 0x25, "jne", [GlulxOperand(9, "local", 4), GlulxOperand(1, "const", 5), GlulxOperand(1, "const", 10)]),
            GlulxInstruction(0x10C, 0x161, "callfi", [GlulxOperand(2, "const", 0x190), GlulxOperand(9, "local", 4), GlulxOperand(9, "local", 8)]),
            GlulxInstruction(0x110, 0x161, "callfi", [GlulxOperand(2, "const", 0x190), GlulxOperand(9, "local", 0), GlulxOperand(9, "local", 8)]),
            GlulxInstruction(0x114, 0x31, "return", [GlulxOperand(0, "const", 0)]),
        ]
        lifter = _DummyGlulxLifter()
        tbl = Table(name="Table of Replies", ram_address=0x300, columns=[TableColumn(name="reply", col_type="text")])
        lifter.ram_to_table[0x300] = tbl
        lines = lift_glulx_routine_via_cfg(lifter, "To run test_glulx_tbl:", insts)
        joined = "\n".join(lines)
        assert "if the reply entry is 5:" in joined
        assert "if [reply entry]" not in joined
        assert "[reply entry]" in joined
        assert "[local_0]" in joined
        assert 'say "local_0"' not in joined
