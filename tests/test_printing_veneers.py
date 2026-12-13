"""Regression tests for Issue #33 (printing veneer fingerprinting) and GlulxParser.parse()."""

import struct
from types import SimpleNamespace
from typing import Dict, List, Optional, Set

from uninform.glulx import parse_glulx
from uninform.glulx_cfg import lift_glulx_routine_via_cfg
from uninform.glulx_lifter import GlulxInstruction, GlulxLifter, GlulxOperand
from uninform.lifter_common import format_article_say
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
    discover_printing_veneers = ZCodeLifter.discover_printing_veneers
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
        self.print_short_name_fn: Optional[int] = None
        self.preface_by_article_fn: Optional[int] = None
        self.article_printer_fns: Dict[int, str] = {}
        self.db_rule_fn = None
        self.text_print_fn = None
        self.rulebook_succeeds_fn = None
        self.rulebook_fails_fn = None

    def resolve_object_name(self, op) -> Optional[str]:
        if op == ("var", 1):
            return "the noun"
        return None

    def resolve_var_name(self, var_num: int) -> Optional[str]:
        if var_num == 1:
            return "the noun"
        return f"global_{var_num}" if var_num >= 0x10 else None

    def resolve_attr_name(self, attr_num: int) -> Optional[str]:
        return None

    def resolve_prop_name(self, prop_num: int) -> Optional[str]:
        return None

    def resolve_string_block(self, addr: int) -> Optional[str]:
        return None


class _DummyGlulxLifter:
    discover_printing_veneers = GlulxLifter.discover_printing_veneers

    def __init__(self, routines: Dict[int, List[GlulxInstruction]], rule_routines: Dict[str, int]) -> None:
        self.data = bytearray(0x800)
        self.ramstart = 0x600
        self.story = SimpleNamespace(
            inform_version="Glulx",
            all_strings={},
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
        self.def_art_addrs: Set[int] = set()
        self.print_short_name_addr: Optional[int] = None
        self.preface_by_article_addr: Optional[int] = None
        self.article_printer_addrs: Dict[int, str] = {}
        self.adj_helpers: Dict[int, str] = {}
        self.test_attr_helpers: Dict[int, str] = {}

    def disassemble_routine(self, addr: int, max_instructions: int = 90) -> List[GlulxInstruction]:
        return self.routines.get(addr, [])[:max_instructions]

    def resolve_operand(self, op: GlulxOperand, stack: Optional[List[str]] = None) -> Optional[str]:
        if op.kind == "const":
            return str(op.val)
        if op.kind == "local":
            return f"local_{op.val // 4}"
        if op.kind == "stack":
            return stack.pop() if stack else "0"
        return f"ram_{op.val:x}"


class TestPrintingVeneers:
    def test_format_article_say_modes(self) -> None:
        assert format_article_say("the noun", "The") == "[The noun]"
        assert format_article_say("the noun", "the") == "[the noun]"
        assert format_article_say("the noun", "a") == "[a noun]"
        assert format_article_say("the noun", "A") == "[A noun]"
        assert format_article_say("the noun", "bare") == "[noun]"
        assert format_article_say("item_2", "the") == "[the item_2]"
        assert format_article_say("the brass lantern", "A") == "[A brass lantern]"

    def test_zcode_discover_and_lift_article_veneers(self) -> None:
        """Z-code CDefArt/DefArt/InDefArt/CInDefArt/PrintShortName are fingerprinted and lifted."""
        data = bytearray(0x2800)
        scale = 8
        preface_packed = 0x2200 // scale  # 0x0440
        cdef_packed = 0x2100 // scale     # 0x0420
        def_packed = 0x2120 // scale      # 0x0424
        indef_packed = 0x2140 // scale    # 0x0428
        cindef_packed = 0x2160 // scale   # 0x042c
        short_packed = 0x2180 // scale    # 0x0430

        # PrefaceByArticle @ 0x2200: 2 locals, rtrue
        data[0x2200:0x2202] = bytes([2, 0xB0])

        # Helper to encode routine: [n_locals=1, call_vn PrefaceByArticle, local_1, acode (, cap), rtrue]
        def _put_wrapper(addr: int, acode: int, cap: Optional[int] = None) -> None:
            if cap is None:
                # VAR:0x19 (call_vn = 0xf9): types 0b00_10_01_11 = 0x27, preface_hi, preface_lo, var 1, acode
                body = bytes([1, 0xF9, 0x27, (preface_packed >> 8) & 0xFF, preface_packed & 0xFF, 1, acode, 0xB0])
            else:
                # VAR:0x19 (call_vn = 0xf9): types 0b00_10_01_01 = 0x25, preface_hi, preface_lo, var 1, acode, cap
                body = bytes([1, 0xF9, 0x25, (preface_packed >> 8) & 0xFF, preface_packed & 0xFF, 1, acode, cap, 0xB0])
            data[addr : addr + len(body)] = body

        _put_wrapper(0x2100, 0)
        _put_wrapper(0x2120, 1)
        _put_wrapper(0x2140, 2)
        _put_wrapper(0x2160, 2, 1)
        # PrintShortName @ 0x2180: 1 local, print_obj local_1 (1OP:10 var = 0xaa, 1), rtrue
        data[0x2180:0x2184] = bytes([1, 0xAA, 1, 0xB0])

        # Rule routine @ 0x2000: 1 local, calls all 5 wrappers via call_2n on local_1
        def _call2n(fn_p: int) -> bytes:
            return bytes([0xDA, 0x2F, (fn_p >> 8) & 0xFF, fn_p & 0xFF, 1])

        rule_body = (
            bytes([1])
            + _call2n(cdef_packed)
            + _call2n(def_packed)
            + _call2n(indef_packed)
            + _call2n(cindef_packed)
            + _call2n(short_packed)
            + bytes([0xB0])
        )
        data[0x2000 : 0x2000 + len(rule_body)] = rule_body

        lifter = _DummyZLifter(data, rule_routines={"test_rule": 0x2000})
        lifter.discover_printing_veneers()

        assert lifter.preface_by_article_fn == preface_packed
        assert lifter.article_printer_fns[cdef_packed] == "The"
        assert lifter.article_printer_fns[def_packed] == "the"
        assert lifter.article_printer_fns[indef_packed] == "a"
        assert lifter.article_printer_fns[cindef_packed] == "A"
        assert lifter.article_printer_fns[short_packed] == "bare"

        lines = lift_routine_via_cfg(lifter, "Carry out testing:", 0x2001, 0x2000 + len(rule_body))
        joined = "\n".join(lines)
        assert "run phrase_" not in joined
        assert "[The noun]" in joined
        assert "[the noun]" in joined
        assert "[a noun]" in joined
        assert "[A noun]" in joined
        assert "[noun]" in joined

    def test_glulx_discover_and_lift_article_veneers(self) -> None:
        """Glulx CDefArt/DefArt/InDefArt/CInDefArt cluster is fingerprinted and lifted."""
        preface_addr = 0x300
        cdef_addr = 0x200
        def_addr = 0x220
        indef_addr = 0x240
        cindef_addr = 0x260
        rule_addr = 0x100

        routines: Dict[int, List[GlulxInstruction]] = {
            cdef_addr: [
                GlulxInstruction(cdef_addr, 0x162, "callfii", [
                    GlulxOperand(2, "const", preface_addr),
                    GlulxOperand(9, "local", 0),
                    GlulxOperand(1, "const", 0),
                    GlulxOperand(0, "const", 0),
                ]),
                GlulxInstruction(cdef_addr + 4, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
            def_addr: [
                GlulxInstruction(def_addr, 0x162, "callfii", [
                    GlulxOperand(2, "const", preface_addr),
                    GlulxOperand(9, "local", 0),
                    GlulxOperand(1, "const", 1),
                    GlulxOperand(0, "const", 0),
                ]),
                GlulxInstruction(def_addr + 4, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
            indef_addr: [
                GlulxInstruction(indef_addr, 0x162, "callfii", [
                    GlulxOperand(2, "const", preface_addr),
                    GlulxOperand(9, "local", 0),
                    GlulxOperand(1, "const", 2),
                    GlulxOperand(0, "const", 0),
                ]),
                GlulxInstruction(indef_addr + 4, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
            cindef_addr: [
                GlulxInstruction(cindef_addr, 0x163, "callfiii", [
                    GlulxOperand(2, "const", preface_addr),
                    GlulxOperand(9, "local", 0),
                    GlulxOperand(1, "const", 2),
                    GlulxOperand(1, "const", 1),
                    GlulxOperand(0, "const", 0),
                ]),
                GlulxInstruction(cindef_addr + 4, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
            rule_addr: [
                GlulxInstruction(0x100, 0x161, "callfi", [GlulxOperand(2, "const", cdef_addr), GlulxOperand(9, "local", 0), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x104, 0x161, "callfi", [GlulxOperand(2, "const", def_addr), GlulxOperand(9, "local", 0), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x108, 0x161, "callfi", [GlulxOperand(2, "const", indef_addr), GlulxOperand(9, "local", 0), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x10C, 0x161, "callfi", [GlulxOperand(2, "const", cindef_addr), GlulxOperand(9, "local", 0), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x110, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
        }

        lifter = _DummyGlulxLifter(routines, rule_routines={"test_rule": rule_addr})
        lifter.discover_printing_veneers()

        assert lifter.preface_by_article_addr == preface_addr
        assert lifter.article_printer_addrs[cdef_addr] == "The"
        assert lifter.article_printer_addrs[def_addr] == "the"
        assert lifter.article_printer_addrs[indef_addr] == "a"
        assert lifter.article_printer_addrs[cindef_addr] == "A"

        lines = lift_glulx_routine_via_cfg(lifter, "Carry out testing:", routines[rule_addr])
        joined = "\n".join(lines)
        assert "[The local_0]" in joined
        assert "[the local_0]" in joined
        assert "[a local_0]" in joined
        assert "[A local_0]" in joined

    def test_parse_glulx_minimal_header_succeeds(self) -> None:
        """Regression test for GlulxParser.parse() calling detect_glulx_origin with _str_cache."""
        buf = bytearray(256)
        buf[0:4] = b"Glul"
        struct.pack_into(">I", buf, 4, 0x00030102)   # Glulx version 3.1.2
        struct.pack_into(">I", buf, 8, 128)          # ramstart
        struct.pack_into(">I", buf, 12, 256)         # extstart
        struct.pack_into(">I", buf, 16, 256)         # endmem
        struct.pack_into(">I", buf, 20, 4096)        # stacksize
        struct.pack_into(">I", buf, 24, 64)          # startfunc
        struct.pack_into(">I", buf, 28, 0)           # decodingtbl
        # Uncompressed C-string "Class" at 0x50 (type byte 0xE0)
        buf[0x50:0x57] = b"\xe0Class\x00"
        # Minimal Glulx object at ramstart (0x80): type 0x70, name=0x50, prop_table=0xC0
        buf[0x80] = 0x70
        struct.pack_into(">IIIIII", buf, 0x88, 0, 0x50, 0xC0, 0, 0, 0)
        struct.pack_into(">I", buf, 0xC0, 0)
        story = parse_glulx(bytes(buf))
        assert story.ramstart == 128
        assert story.compiler_origin is not None

    def test_zcode_defart_with_leading_ofclass_call_vs_not_misclassified(self) -> None:
        """DefArt calling call_vs OfClass(local_1, 2) before call_vn PrefaceByArticle(local_1, 1) must stay 'the'."""
        data = bytearray(0x2800)
        scale = 8
        ofclass_packed = 0x2280 // scale
        preface_packed = 0x2200 // scale
        cdef_packed = 0x2100 // scale
        def_packed = 0x2120 // scale
        indef_packed = 0x2140 // scale

        data[0x2280:0x2282] = bytes([2, 0xB0])
        data[0x2200:0x2202] = bytes([2, 0xB0])

        # CDefArt @ 0x2100: call_vn PrefaceByArticle, local_1, 0; rtrue
        data[0x2100:0x2108] = bytes([1, 0xF9, 0x27, (preface_packed >> 8) & 0xFF, preface_packed & 0xFF, 1, 0, 0xB0])
        # DefArt @ 0x2120: call_vs OfClass, local_1, 2 -> sp (0xE0 = call_vs, types 0x27, store=0),
        #                  call_vn PrefaceByArticle, local_1, 1, rtrue
        data[0x2120:0x2130] = bytes([
            1,
            0xE0, 0x27, (ofclass_packed >> 8) & 0xFF, ofclass_packed & 0xFF, 1, 2, 0,
            0xF9, 0x27, (preface_packed >> 8) & 0xFF, preface_packed & 0xFF, 1, 1,
            0xB0,
        ])
        # InDefArt @ 0x2140: call_vn PrefaceByArticle, local_1, 2; rtrue
        data[0x2140:0x2148] = bytes([1, 0xF9, 0x27, (preface_packed >> 8) & 0xFF, preface_packed & 0xFF, 1, 2, 0xB0])

        def _call2n(fn_p: int) -> bytes:
            return bytes([0xDA, 0x2F, (fn_p >> 8) & 0xFF, fn_p & 0xFF, 1])

        rule_body = bytes([1]) + _call2n(cdef_packed) + _call2n(def_packed) + _call2n(indef_packed) + bytes([0xB0])
        data[0x2000 : 0x2000 + len(rule_body)] = rule_body

        lifter = _DummyZLifter(data, rule_routines={"test_rule": 0x2000})
        lifter.discover_printing_veneers()

        assert lifter.preface_by_article_fn == preface_packed
        assert lifter.article_printer_fns[cdef_packed] == "The"
        assert lifter.article_printer_fns[def_packed] == "the"
        assert lifter.article_printer_fns[indef_packed] == "a"

    def test_glulx_ignores_value_returning_calls_and_known_runtime_helpers(self) -> None:
        """Glulx discover_printing_veneers ignores non-void calls (mode != 0) and excluded runtime helpers."""
        preface_addr = 0x300
        helper_addr = 0x380
        cdef_addr = 0x200
        def_addr = 0x220
        text_say_addr = 0x280
        table_sort_addr = 0x2A0
        rule_addr = 0x100

        routines: Dict[int, List[GlulxInstruction]] = {
            cdef_addr: [
                GlulxInstruction(cdef_addr, 0x162, "callfii", [
                    GlulxOperand(2, "const", preface_addr),
                    GlulxOperand(9, "local", 0),
                    GlulxOperand(1, "const", 0),
                    GlulxOperand(0, "const", 0),
                ]),
                GlulxInstruction(cdef_addr + 4, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
            def_addr: [
                # Leading value-returning call (dest mode=8 stack) must be ignored
                GlulxInstruction(def_addr, 0x162, "callfii", [
                    GlulxOperand(2, "const", helper_addr),
                    GlulxOperand(9, "local", 0),
                    GlulxOperand(1, "const", 2),
                    GlulxOperand(8, "stack", 0),
                ]),
                GlulxInstruction(def_addr + 4, 0x162, "callfii", [
                    GlulxOperand(2, "const", preface_addr),
                    GlulxOperand(9, "local", 0),
                    GlulxOperand(1, "const", 1),
                    GlulxOperand(0, "const", 0),
                ]),
                GlulxInstruction(def_addr + 8, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
            text_say_addr: [
                GlulxInstruction(text_say_addr, 0x162, "callfii", [
                    GlulxOperand(2, "const", preface_addr),
                    GlulxOperand(9, "local", 0),
                    GlulxOperand(1, "const", 0),
                    GlulxOperand(0, "const", 0),
                ]),
                GlulxInstruction(text_say_addr + 4, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
            table_sort_addr: [
                GlulxInstruction(table_sort_addr, 0x162, "callfii", [
                    GlulxOperand(2, "const", preface_addr),
                    GlulxOperand(9, "local", 0),
                    GlulxOperand(1, "const", 1),
                    GlulxOperand(0, "const", 0),
                ]),
                GlulxInstruction(table_sort_addr + 4, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
            rule_addr: [
                GlulxInstruction(0x100, 0x161, "callfi", [GlulxOperand(2, "const", cdef_addr), GlulxOperand(9, "local", 0), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x104, 0x161, "callfi", [GlulxOperand(2, "const", def_addr), GlulxOperand(9, "local", 0), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x108, 0x161, "callfi", [GlulxOperand(2, "const", text_say_addr), GlulxOperand(9, "local", 0), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x10C, 0x161, "callfi", [GlulxOperand(2, "const", table_sort_addr), GlulxOperand(9, "local", 0), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x110, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
        }

        lifter = _DummyGlulxLifter(routines, rule_routines={"test_rule": rule_addr})
        lifter.text_ty_say_addr = text_say_addr
        lifter.table_sort_addr = table_sort_addr
        lifter.discover_printing_veneers()

        assert lifter.preface_by_article_addr == preface_addr
        assert lifter.article_printer_addrs[cdef_addr] == "The"
        assert lifter.article_printer_addrs[def_addr] == "the"
        assert text_say_addr not in lifter.article_printer_addrs
        assert table_sort_addr not in lifter.article_printer_addrs
