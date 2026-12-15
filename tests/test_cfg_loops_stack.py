"""Regression tests for Issue #31: CFG symbolic stack carry and loop variable binding."""

from types import SimpleNamespace
from typing import Dict, List, Optional

from uninform.glulx_cfg import GlulxBasicBlock, lift_glulx_routine_via_cfg
from uninform.glulx_lifter import GlulxInstruction, GlulxOperand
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
    def __init__(self, code_bytes: bytes, base_addr: int = 0x2000) -> None:
        self.data = bytearray(base_addr + len(code_bytes) + 32)
        self.data[base_addr : base_addr + len(code_bytes)] = code_bytes
        self.scale = 8
        self.parser = _DummyZParser()
        self.story = SimpleNamespace(all_strings={}, objects=[], objects_by_addr={}, raw_data=bytes(self.data))
        self.model = WorldModel()
        self.gv_var_info: Dict[str, tuple[str, str]] = {}
        self.pronoun_say_addrs: Dict[int, str] = {}
        self.place_in_scope_fn = None
        self.debug_rules_var = None
        self.deadflag_vars: set[int] = set()
        self.table_rows_fn = None
        self.list_get_length_fn = None
        self._active_local_names: Dict[int, str] = {}
        self.ram_to_table: Dict[int, object] = {}
        self.gv_slot_names: Dict[int, str] = {}
        self.rulebook_fn_names: Dict[int, str] = {}
        self.test_attr_setters: Dict[int, str] = {}

    def resolve_object_name(self, op) -> Optional[str]:
        return None

    def resolve_var_name(self, var_num: int) -> Optional[str]:
        return f"global_{var_num}" if var_num >= 0x10 else None

    def resolve_attr_name(self, attr_num: int) -> Optional[str]:
        return {1: "lit", 2: "open"}.get(attr_num)

    def resolve_prop_name(self, prop_num: int) -> Optional[str]:
        return None

    def resolve_string_block(self, addr: int) -> Optional[str]:
        return None

    follow_rule_fn = None
    print_str_fn = None
    try_action_addr = None
    write_gprop_fn = None
    adj_setters: Dict[int, str] = {}
    adj_setter_negated: Dict[int, bool] = {}
    action_names: Dict[int, str] = {}
    custom_text_prop_names: Dict[int, str] = {}
    addr_to_rule_heading: Dict[int, str] = {}


class TestZCodeCFGStackAndLoops:
    def test_bitwise_and_pushes_to_stack_for_jz(self) -> None:
        """and (var, 33), 2 -> sp; jz sp should not collapse to 'if 0 is not 0:'."""
        # 2OP:9 (and) with var1=33 (global_33), small_const=2 -> store 0 (stack):
        # opcode byte 0x49 (2OP, op1=var, op2=small const): [0x49, 33, 2, 0]
        # 1OP:0 (jz) with var=0 (stack), branch on true offset +4 (skip sub):
        # opcode byte 0xa0 (1OP, var): [0xa0, 0, 0xc4] -> target = pc+3 + 4 - 2 = pc+5
        # 2OP:21 (sub) with var1=33, small_const=2 -> store 33: [0x55, 33, 2, 33]
        # 0OP:0 (rtrue): [0xb0]
        code = bytes([
            0x49, 33, 2, 0,       # pc+0: and global_33, 2 -> sp
            0xA0, 0, 0xC6,        # pc+4: jz sp -> branch true to pc+4+3+6-2 = pc+11 (rtrue)
            0x55, 33, 2, 33,      # pc+7: sub global_33, 2 -> global_33
            0xB0,                 # pc+11: rtrue
        ])
        lifter = _DummyZLifter(code, base_addr=0x2000)
        lines = lift_routine_via_cfg(lifter, "To run test_bit:", 0x2000, 0x2000 + len(code))
        joined = "\n".join(lines)
        assert "if 0 is not 0:" not in joined
        assert "bit-and" not in joined
        assert "__BITOP__" not in joined
        assert "decrease global_33 by 2" in joined

    def test_call_1s_pushes_result_to_stack_for_jz(self) -> None:
        """call_1s fn -> sp; jz sp should preserve (result of fn_XXXX for 0), not 0."""
        # 1OP:8 (call_1s) with large const 0x0500 -> store 0 (sp): [0x88, 0x05, 0x00, 0x00]
        # 1OP:0 (jz) with var=0 (sp), branch true to rtrue (+6 -> pc+4+3+6-2 = pc+11): [0xa0, 0x00, 0xc6]
        # 2OP:20 (add) global_33, 1 -> global_33: [0x54, 33, 1, 33]
        # 0OP:0 (rtrue): [0xb0]
        code = bytes([
            0x88, 0x05, 0x00, 0x00,  # pc+0: call_1s 0x0500 -> sp
            0xA0, 0x00, 0xC6,        # pc+4: jz sp -> pc+11
            0x54, 33, 1, 33,         # pc+7: add global_33, 1 -> global_33
            0xB0,                    # pc+11: rtrue
        ])
        lifter = _DummyZLifter(code, base_addr=0x2000)
        lines = lift_routine_via_cfg(lifter, "To run test_call1s:", 0x2000, 0x2000 + len(code))
        joined = "\n".join(lines)
        assert "if 0 is not 0:" not in joined
        assert "(result of fn_500 for 0)" in joined

    def test_counted_loop_extracts_stack_computed_upper_bound(self) -> None:
        """call_2s fn, local_1 -> sp; jg local_2, sp should emit the real upper bound, not 0."""
        # pc+0:  store local_2 = 1          -> 2OP:13 small_const, small_const: [0x0d, 2, 1] (3 bytes)
        # pc+3:  call_2s 0x0600, local_1 -> sp -> 2OP:25 large_const, var -> [0xc0? use VAR 0xd9]:
        #        VAR:0x19 (call_2s): opcode 0xd9, types 0b00_10_11_11 = 0x2f, 0x06, 0x00, 1, store=0 (6 bytes, ends pc+9)
        # pc+9:  jg local_2, sp -> exit (pc+20):
        #        2OP:3 (jg) var, var -> opcode 0x63, ops=[2, 0], branch true +9 (pc+9+4+9-2 = pc+20): [0x63, 2, 0, 0xc9] (4 bytes, ends pc+13)
        # pc+13: add global_33, 1 -> global_33: [0x54, 33, 1, 33] (4 bytes, ends pc+17)
        # pc+17: inc local_2: 1OP:5 small_const 2 -> [0x95, 2] (2 bytes, ends pc+19)
        # pc+19: jump -14 (target = pc+19+3 + (-14) - 2 = pc+6? wait: target = next_pc + offset - 2;
        #        next_pc = pc+22, want target = pc+3 -> offset = 3 - 22 + 2 = -17 = 0xFFEF): [0x8c, 0xff, 0xef] (3 bytes, ends pc+22)
        # pc+22: rtrue: [0xb0]
        # Recalculate jg branch target to pc+22: pc+9 + 4 + off - 2 = pc+22 -> off = 11 -> 0xcb!
        code = bytes([
            0x0D, 2, 1,                    # pc+0:  store local_2, 1
            0xD9, 0x2F, 0x06, 0x00, 1, 0,  # pc+3:  call_2s 0x0600, local_1 -> sp
            0x63, 2, 0, 0xCB,              # pc+9:  jg local_2, sp -> pc+22
            0x54, 33, 1, 33,               # pc+13: add global_33, 1 -> global_33
            0x95, 2,                       # pc+17: inc local_2
            0x8C, 0xFF, 0xEF,              # pc+19: jump -> pc+3
            0xB0,                          # pc+22: rtrue
        ])
        lifter = _DummyZLifter(code, base_addr=0x2000)
        lines = lift_routine_via_cfg(lifter, "To run test_loop:", 0x2000, 0x2000 + len(code))
        joined = "\n".join(lines)
        assert "running from 1 to 0:" not in joined
        assert "repeat with n_1 running from 1 to (result of fn_600 for local_1):" in joined

    def test_inc_invalidates_stale_constant_local(self) -> None:
        """store local_3, 0; inc local_3; je local_3, 5 should test local_3, not 'if 0 is 5:'."""
        # pc+0: store local_3, 0        -> [0x0d, 3, 0] (3 bytes)
        # pc+3: inc local_3             -> [0x95, 3] (2 bytes)
        # pc+5: je local_3, 5 -> pc+13  -> [0x41, 3, 5, 0xc6] (4 bytes: next=9, 9+6-2=13)
        # pc+9: add global_33, 1 -> global_33 -> [0x54, 33, 1, 33] (4 bytes)
        # pc+13: rtrue                  -> [0xb0]
        code = bytes([
            0x0D, 3, 0,
            0x95, 3,
            0x41, 3, 5, 0xC6,
            0x54, 33, 1, 33,
            0xB0,
        ])
        lifter = _DummyZLifter(code, base_addr=0x2000)
        lines = lift_routine_via_cfg(lifter, "To run test_inc:", 0x2000, 0x2000 + len(code))
        joined = "\n".join(lines)
        assert "if 0 is" not in joined
        assert "local_3 is" in joined

    def test_nested_tree_loops_bind_unique_loop_vars(self) -> None:
        """Nested get_sibling loops bind local_1 -> item and local_2 -> item_2 without shadowing."""
        # Outer loop header @ pc+0: jz local_1 -> exit (pc+20)
        #   [0xa0, 1, 0xd1] -> pc+0..3, next=3, 3+17-2=18? Wait:
        # Let's lay out exact bytes:
        # pc+0:  jz local_1 -> pc+22     : [0xa0, 1, 0xd5] (next=3, 3+21-2=22)
        # pc+3:  jz local_2 -> pc+15     : [0xa0, 2, 0xcb] (next=6, 6+11-2=15)
        # pc+6:  test_attr local_2, 1 -> pc+10 (skip? no, branch false to pc+10):
        #        2OP:10 var, small_const: [0x4a, 2, 1, 0x44] (4 bytes: next=10, branch false +4 -> 12? wait: off=2 -> 10+2-2=10; off=4 -> 12)
        #        Let's branch false to pc+11 (skip nothing) or simply:
        #        pc+6:  ret local_2      : [0xab, 2] (2 bytes -> pc+8) -> wait, ret ends block, use print_obj or add!
        #        pc+6:  test_attr local_2, 1 (branch false -> pc+14): [0x4a, 2, 1, 0x46] (4 bytes: next=10, 10+6-2=14)
        #        pc+10: add global_33, 1 -> global_33: [0x54, 33, 1, 33] (4 bytes -> pc+14)
        #        pc+14: get_sibling local_2 -> store 2, branch true -> pc+3:
        #               1OP:1 var: [0xa1, 2, 2, 0x80 | 0x3f? 2-byte branch: 0x3f = 63, need negative! 2-byte signed 14-bit]
        #               Easier: get_sibling local_2 -> store 2, branch true +2 (fallthrough) + jump pc+3!
        #               pc+14: get_sibling local_2 -> store 2, branch true +2: [0xa1, 2, 2, 0xc2] (4 bytes -> pc+18)
        #               pc+18: jump -> pc+3: next=21, off = 3 - 21 + 2 = -16 = 0xfff0 -> [0x8c, 0xff, 0xf0] (3 bytes -> pc+21)
        #        pc+21: get_sibling local_1 -> store 1, branch true +2: [0xa1, 1, 1, 0xc2] (4 bytes -> pc+25)
        #        pc+25: jump -> pc+0: next=28, off = 0 - 28 + 2 = -26 = 0xffe6 -> [0x8c, 0xff, 0xe6] (3 bytes -> pc+28)
        #        pc+28: rtrue: [0xb0]
        # Recalculate jz targets:
        # pc+0 jz local_1 -> pc+28: next=3, off = 28 - 3 + 2 = 27 = 0x1b -> 0xc0 | 0x1b = 0xdb
        # pc+3 jz local_2 -> pc+21: next=6, off = 21 - 6 + 2 = 17 = 0x11 -> 0xc0 | 0x11 = 0xd1
        code = bytes([
            0xA0, 1, 0xDB,           # pc+0:  jz local_1 -> pc+28 (exit outer)
            0xA0, 2, 0xD1,           # pc+3:  jz local_2 -> pc+21 (exit inner)
            0x4A, 2, 1, 0x46,        # pc+6:  test_attr local_2, 1 (branch false -> pc+14)
            0x54, 33, 1, 33,         # pc+10: add global_33, 1 -> global_33
            0xA1, 2, 2, 0xC2,        # pc+14: get_sibling local_2 -> local_2 (branch true -> pc+18)
            0x8C, 0xFF, 0xF0,        # pc+18: jump -> pc+3
            0xA1, 1, 1, 0xC2,        # pc+21: get_sibling local_1 -> local_1 (branch true -> pc+25)
            0x8C, 0xFF, 0xE6,        # pc+25: jump -> pc+0
            0xB0,                    # pc+28: rtrue
        ])
        lifter = _DummyZLifter(code, base_addr=0x2000)
        lines = lift_routine_via_cfg(lifter, "To run test_nested:", 0x2000, 0x2000 + len(code))
        joined = "\n".join(lines)
        assert "repeat with item running through things:" in joined
        assert "repeat with item_2 running through things:" in joined
        assert "if item_2 is " in joined

    def test_save_restore_global_suppresses_self_assignment(self) -> None:
        """Save/restore of a global via a local (local_2 = global_122; ...; global_122 = local_2) suppresses self-assignment."""
        # store local_2, global_122: 2OP:13 (small_const=2, var=122) -> opcode 0x2d [0x2d, 2, 122]
        # add global_33, 1 -> global_33: [0x54, 33, 1, 33]
        # store global_122, local_2: 2OP:13 (small_const=122, var=2) -> opcode 0x2d [0x2d, 122, 2]
        # rtrue: [0xb0]
        code = bytes([
            0x2D, 2, 122,
            0x54, 33, 1, 33,
            0x2D, 122, 2,
            0xB0,
        ])
        lifter = _DummyZLifter(code, base_addr=0x2000)
        lines = lift_routine_via_cfg(lifter, "To run test_save_restore:", 0x2000, 0x2000 + len(code))
        joined = "\n".join(lines)
        assert "now global_122 is global_122" not in joined
        assert "increase global_33 by 1" in joined

    def test_constant_tautology_condition_suppressed(self) -> None:
        """Constant numeric literal conditions like '1 is 0' must not emit 'if 1 is 0:'."""
        # store local_1, 1: 2OP:13 small, small -> [0x0d, 1, 1]
        # je local_1, 0 -> branch true +6 (skip add): 2OP:1 var, small -> [0x41, 1, 0, 0xc6]
        # add global_33, 1 -> global_33: [0x54, 33, 1, 33]
        # rtrue: [0xb0]
        code = bytes([
            0x0D, 1, 1,
            0x41, 1, 0, 0xC6,
            0x54, 33, 1, 33,
            0xB0,
        ])
        lifter = _DummyZLifter(code, base_addr=0x2000)
        lines = lift_routine_via_cfg(lifter, "To run test_taut:", 0x2000, 0x2000 + len(code))
        joined = "\n".join(lines)
        assert "if 1 is 0:" not in joined
        assert "if 1 is not 0:" not in joined
        assert "__TAUTOLOGY__" not in joined
        assert "increase global_33 by 1" in joined

    def test_degenerate_counted_loop_1_to_0_suppressed(self) -> None:
        """Counted loop whose upper bound collapses to 0 must not emit 'running from 1 to 0:'."""
        # pc+0:  store local_2, 1          -> [0x0d, 2, 1] (3 bytes)
        # pc+3:  jg local_2, 0 -> exit pc+16: 2OP:3 var, small -> [0x43, 2, 0, 0xcb] (4 bytes; target = pc+7 + 11 - 2 = pc+16)
        # pc+7:  add global_33, 1 -> global_33: [0x54, 33, 1, 33] (4 bytes)
        # pc+11: inc local_2               -> [0x95, 2] (2 bytes)
        # pc+13: jump -11 (to pc+3)        -> [0x8c, 0xff, 0xf5] (3 bytes; target = pc+16 - 11 - 2 = pc+3)
        # pc+16: rtrue                     -> [0xb0]
        code = bytes([
            0x0D, 2, 1,
            0x43, 2, 0, 0xCB,
            0x54, 33, 1, 33,
            0x95, 2,
            0x8C, 0xFF, 0xF5,
            0xB0,
        ])
        lifter = _DummyZLifter(code, base_addr=0x2000)
        lines = lift_routine_via_cfg(lifter, "To run test_degen_loop:", 0x2000, 0x2000 + len(code))
        joined = "\n".join(lines)
        assert "running from 1 to 0:" not in joined
        assert "increase global_33 by 1" in joined


class _DummyGlulxLifter:
    def __init__(self) -> None:
        self.data = bytearray(0x400)
        self.ramstart = 0x200
        self.story = SimpleNamespace(all_strings={}, objects=[], objects_by_addr={}, raw_data=bytes(self.data), ramstart=0x200)
        self.model = WorldModel()
        self.gv_var_info: Dict[str, tuple[str, str]] = {}
        self.gv_slot_names: Dict[int, str] = {}
        self.ram_to_table: Dict[int, object] = {}
        self.global_names: Dict[int, str] = {}
        self.ram_to_obj: Dict[int, object] = {}
        self.list_get_length_addr = 0x180
        self.table_rows_addr = None

    def resolve_operand(self, op: GlulxOperand, stack: Optional[List[str]] = None) -> Optional[str]:
        if op.kind == "const":
            return str(op.val)
        if op.kind == "local":
            return f"local_{op.val // 4}"
        if op.kind == "stack":
            return stack.pop() if stack else "0"
        return f"ram_{op.val:x}"


class TestGlulxCFGStackAndLoops:
    def test_glulx_counted_loop_extracts_stack_bound(self) -> None:
        """Glulx jgt local_1, stack should extract the stack-computed upper bound."""
        # 0x100: copy 1 -> local_4
        # 0x104 (hdr): callfi 0x180 (list_get_length_addr), local_0 -> stack
        # 0x108: jgt local_4, stack -> 0x114 (offset = 0x114 - 0x10c + 2 = 10)
        # 0x10c (body): add local_4, 1 -> local_4
        # 0x110: jump -> 0x104 (offset = 0x104 - 0x114 + 2 = -14)
        # 0x114 (exit): return 0
        insts = [
            GlulxInstruction(0x100, 0x40, "copy", [GlulxOperand(1, "const", 1), GlulxOperand(9, "local", 4)]),
            GlulxInstruction(0x104, 0x161, "callfi", [GlulxOperand(2, "const", 0x180), GlulxOperand(9, "local", 0), GlulxOperand(8, "stack", 0)]),
            GlulxInstruction(0x108, 0x28, "jgt", [GlulxOperand(9, "local", 4), GlulxOperand(8, "stack", 0), GlulxOperand(1, "const", 14)]),
            GlulxInstruction(0x10C, 0x71, "streamnum", [GlulxOperand(1, "const", 42)]),
            GlulxInstruction(0x110, 0x10, "add", [GlulxOperand(9, "local", 4), GlulxOperand(1, "const", 1), GlulxOperand(9, "local", 4)]),
            GlulxInstruction(0x114, 0x20, "jump", [GlulxOperand(1, "const", -18)]),
            GlulxInstruction(0x118, 0x31, "return", [GlulxOperand(0, "const", 0)]),
        ]
        lifter = _DummyGlulxLifter()
        lines = lift_glulx_routine_via_cfg(lifter, "To run test_glulx_loop:", insts)
        joined = "\n".join(lines)
        assert "running from 1 to 0:" not in joined
        assert "repeat with n_1 running through local_0:" in joined
