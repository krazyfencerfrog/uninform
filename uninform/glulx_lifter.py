"""
Glulx bytecode disassembler and Inform 7 semantic rule lifter.

Decodes Glulx machine instructions from routine code addresses,
reconstructs control flow and runtime calls, and lifts Inform 6
virtual machine operations into clean Inform 7 statements.
"""

from dataclasses import dataclass, field
import struct
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from uninform.codegen import _safe_i7_string
from uninform.lifter_common import (
    LiftedRule,
    ZERO_ARG_ACTIONS,
    _INVERT_CMP,
    _TENSE_NAMES,
    _VIEWPOINT_NAMES,
    _canonicalize_scene_name,
    _conjugate_verb_tag,
    _extract_recurring_scenes_from_vph,
    _format_i7_cond,
    _match_pronoun_strings,
    _merge_say_statements,
    _parse_scene_trace_string,
    _past_participle,
)


# Glulx opcodes: (name, operand_count)
GLULX_OPCODES: Dict[int, Tuple[str, int]] = {
    0x00: ("nop", 0),
    0x10: ("add", 3),
    0x11: ("sub", 3),
    0x12: ("mul", 3),
    0x13: ("div", 3),
    0x14: ("mod", 3),
    0x15: ("neg", 2),
    0x18: ("bitand", 3),
    0x19: ("bitor", 3),
    0x1A: ("bitxor", 3),
    0x1B: ("bitnot", 2),
    0x1C: ("shiftl", 3),
    0x1D: ("sshiftr", 3),
    0x1E: ("ushiftr", 3),
    0x20: ("jump", 1),
    0x22: ("jz", 2),
    0x23: ("jnz", 2),
    0x24: ("jeq", 3),
    0x25: ("jne", 3),
    0x26: ("jlt", 3),
    0x27: ("jge", 3),
    0x28: ("jgt", 3),
    0x29: ("jle", 3),
    0x2A: ("jltu", 3),
    0x2B: ("jgeu", 3),
    0x2C: ("jgtu", 3),
    0x2D: ("jleu", 3),
    0x30: ("call", 3),
    0x31: ("return", 1),
    0x32: ("catch", 2),
    0x33: ("throw", 2),
    0x34: ("tailcall", 2),
    0x40: ("copy", 2),
    0x41: ("copys", 2),
    0x42: ("copyb", 2),
    0x44: ("sexs", 2),
    0x45: ("sexb", 2),
    0x48: ("aload", 3),
    0x49: ("aloads", 3),
    0x4A: ("aloadb", 3),
    0x4B: ("aloadbit", 3),
    0x4C: ("astore", 3),
    0x4D: ("astores", 3),
    0x4E: ("astoreb", 3),
    0x4F: ("astorebit", 3),
    0x50: ("stkcount", 1),
    0x51: ("stkpeek", 2),
    0x52: ("stkswap", 0),
    0x53: ("stkroll", 2),
    0x54: ("stkcopy", 1),
    0x70: ("streamchar", 1),
    0x71: ("streamnum", 1),
    0x72: ("streamstr", 1),
    0x73: ("streamunichar", 1),
    0x100: ("gestalt", 3),
    0x101: ("debugtrap", 1),
    0x102: ("getmemsize", 1),
    0x103: ("setmemsize", 2),
    0x104: ("jumpabs", 1),
    0x110: ("random", 2),
    0x111: ("setrandom", 1),
    0x120: ("quit", 0),
    0x121: ("verify", 1),
    0x122: ("restart", 0),
    0x123: ("save", 2),
    0x124: ("restore", 2),
    0x125: ("saveundo", 1),
    0x126: ("restoreundo", 1),
    0x127: ("protect", 2),
    0x128: ("hasundo", 1),
    0x129: ("discardundo", 0),
    0x130: ("glk", 3),
    0x140: ("getstringtbl", 1),
    0x141: ("setstringtbl", 1),
    0x148: ("getiosys", 2),
    0x149: ("setiosys", 2),
    0x150: ("linearsearch", 8),
    0x151: ("binarysearch", 8),
    0x152: ("linkedsearch", 7),
    0x160: ("callf", 2),
    0x161: ("callfi", 3),
    0x162: ("callfii", 4),
    0x163: ("callfiii", 5),
    0x170: ("mzero", 2),
    0x171: ("mcopy", 3),
    0x178: ("malloc", 2),
    0x179: ("mfree", 1),
    0x180: ("accelfunc", 2),
    0x181: ("accelparam", 2),
    0x190: ("numtof", 2),
    0x191: ("ftonumz", 2),
    0x192: ("ftonumn", 2),
    0x198: ("ceil", 2),
    0x199: ("floor", 2),
    0x1A0: ("fadd", 3),
    0x1A1: ("fsub", 3),
    0x1A2: ("fmul", 3),
    0x1A3: ("fdiv", 3),
    0x1A4: ("fmod", 4),
    0x1A8: ("sqrt", 2),
    0x1A9: ("exp", 2),
    0x1AA: ("log", 2),
    0x1AB: ("pow", 3),
    0x1B0: ("sin", 2),
    0x1B1: ("cos", 2),
    0x1B2: ("tan", 2),
    0x1B3: ("asin", 2),
    0x1B4: ("acos", 2),
    0x1B5: ("atan", 2),
    0x1B6: ("atan2", 3),
    0x1C0: ("jfeq", 4),
    0x1C1: ("jfne", 4),
    0x1C2: ("jflt", 3),
    0x1C3: ("jfle", 3),
    0x1C4: ("jfgt", 3),
    0x1C5: ("jfge", 3),
    0x1C8: ("jisnan", 2),
    0x1C9: ("jisinf", 2),
}


def format_ieee754_float(u32: int) -> str:
    """Decode a 32-bit IEEE-754 float bit pattern into a clean Inform 7 real number literal."""
    import math
    val = struct.unpack(">f", struct.pack(">I", u32 & 0xFFFFFFFF))[0]
    if math.isnan(val):
        return "0.0"
    if math.isinf(val):
        return "-999999.0" if val < 0 else "999999.0"
    if val == 0.0:
        return "0.0"
    s = f"{val:.7g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s




@dataclass
class GlulxOperand:
    mode: int
    kind: str  # 'const', 'ram', 'local', 'stack'
    val: int


@dataclass
class GlulxInstruction:
    addr: int
    opcode: int
    name: str
    operands: List[GlulxOperand]




class GlulxLifter:
    """Disassembles Glulx routines and reconstructs Inform 7 semantics."""

    def __init__(self, story, model=None):
        self.story = story
        self.model = model
        self.data = story.raw_data
        self.ramstart = story.ramstart

        self.move_object_addr: Optional[int] = None
        self.wear_object_addr: Optional[int] = None
        self.make_part_addr: Optional[int] = None
        self.remove_from_play_addr: Optional[int] = None
        self.holder_of_addr: Optional[int] = None
        self.change_player_addr: Optional[int] = None
        self.of_class_addr: Optional[int] = None
        self.gv_base: Optional[int] = None
        self.text_ty_copy_addr: Optional[int] = None
        self.da_truthstate_addr: Optional[int] = None
        self.gv_var_info: Dict[str, Tuple[str, str]] = {}
        self.def_art_addrs: Set[int] = set()
        self.preface_by_article_addr: Optional[int] = None
        self.article_printer_addrs: Dict[int, str] = {}
        self.table_row_corr_addr: Optional[int] = None
        self.table_lookup_addr: Optional[int] = None
        self.table_sort_addr: Optional[int] = None
        self.table_rows_addr: Optional[int] = None
        self.table_row_is_blank_addr: Optional[int] = None
        self.table_blank_row_addr: Optional[int] = None
        self.table_blank_out_row_addr: Optional[int] = None
        self.exists_table_lookup_corr_addr: Optional[int] = None
        self.blk_value_copy_addr: Optional[int] = None
        self.list_insert_addr: Optional[int] = None
        self.list_remove_value_addr: Optional[int] = None
        self.list_get_item_addr: Optional[int] = None
        self.list_get_length_addr: Optional[int] = None
        self.list_sort_addr: Optional[int] = None
        self.text_blob_access_addr: Optional[int] = None
        self.text_get_blob_addr: Optional[int] = None
        self.text_to_case_addr: Optional[int] = None
        self.text_replace_re_addr: Optional[int] = None
        self.text_re_get_match_var_addr: Optional[int] = None
        self.snippet_includes_addr: Optional[int] = None
        self.snippet_matches_addr: Optional[int] = None
        self.splice_snippet_addr: Optional[int] = None
        self.players_command_ram: Optional[int] = None
        self.matched_text_ram: Optional[int] = None
        self.i7sframe_ram: Optional[int] = None
        self.text_ty_say_addr: Optional[int] = None
        self.set_timed_event_addr: Optional[int] = None
        self.map_route_to_addr: Optional[int] = None
        self.print_short_name_addr: Optional[int] = None
        self.thedark_addr: Optional[int] = next(
            (o.addr for o in getattr(story, "objects", []) if (o.short_name or o.hardware_name) == "(darkness object)"),
            None,
        )
        self.ram_to_table: Dict[int, Any] = {
            t.ram_address: t for t in getattr(model, "tables", []) if getattr(t, "ram_address", None)
        }
        self.set_either_or_addr: Optional[int] = None
        self.yes_or_no_addr: Optional[int] = None
        self.db_rule_addr: Optional[int] = None
        self.adj_helpers: Dict[int, Tuple[int, bool]] = {}  # routine_addr -> (attr_id, is_negated)
        self.test_attr_helpers: Dict[int, int] = {}  # routine_addr -> attr_id
        self.attr_id_to_name: Dict[int, str] = {
            2: "wearable",
            6: "edible",
            7: "enterable",
            8: "lit",
            9: "lockable",
            10: "locked",
            11: "handled",
            12: "switched on",
            13: "open",
            14: "openable",
            15: "scenery",
            17: "fixed in place",
            20: "transparent",
            32: "pushable between rooms",
        }
        for ca_idx, ca_name in getattr(self.story, "custom_attributes", {}).items():
            clean_ca = ca_name.replace("_", " ")
            if clean_ca not in self.attr_id_to_name.values():
                self.attr_id_to_name[ca_idx] = clean_ca
        for i, name in enumerate(getattr(self.story, "attribute_names", [])):
            clean = name
            if clean.startswith("p") and "_" in clean:
                clean = clean.split("_", 1)[1]
            clean = clean.replace("_", " ")
            if clean == "on":
                clean = "switched on"
            elif clean == "static":
                clean = "fixed in place"
            elif clean == "clothing":
                clean = "wearable"
            elif clean == "moved":
                clean = "handled"
            elif clean == "light":
                clean = "lit"
            elif clean == "concealed":
                clean = "undescribed"
            elif clean == "ambigpluralname":
                clean = "ambiguously plural"
            if clean not in ("workflag", "workflag2", "<unknown attribute>", "mark as room", "mark as thing"):
                self.attr_id_to_name[i] = clean
        for i, name in getattr(self.story, "custom_attributes", {}).items():
            self.attr_id_to_name[i] = name.replace("_", " ")

        # Global variable offsets from ramstart
        self.var_player_addr: Optional[int] = None
        self.var_actor_addr: Optional[int] = None
        self.var_noun_addr: Optional[int] = None
        self.var_second_addr: Optional[int] = None
        self.var_action_addr: Optional[int] = None
        self.mstvo_addr: Optional[int] = None
        self.var_score_addr: Optional[int] = None
        self.score_ram_addr: Optional[int] = None
        self.var_location_addr: Optional[int] = None
        self.deadflag_addr: Optional[int] = None
        self.turns_ram_addr: Optional[int] = None
        self.time_ram_addr: Optional[int] = None
        self.max_score_addr: Optional[int] = None
        self.max_score_val: Optional[int] = None
        self.use_scoring: bool = False
        self.print_time_of_day_addr: Optional[int] = None
        self.time_normalise_addr: Optional[int] = None
        self.scene_utility_addr: Optional[int] = None
        self.recurring_scenes: List[str] = []
        self.scene_by_idx: Dict[int, str] = {0: "Entire Game"}
        self.kov_printer_map: Dict[int, Tuple[str, str]] = {}
        self.kov_unit_map: Dict[int, str] = {}
        self.prop_id_to_kov: Dict[int, Tuple[str, str]] = {}
        self.prop_id_to_name: Dict[int, str] = {}
        self.try_action_addr: Optional[int] = None
        self.action_var_addr: Optional[int] = None
        self.action_names: Dict[int, str] = {
            9: "swearing obscenely",
            10: "swearing mildly",
        }
        self.action_prepositions: Dict[int, str] = {}
        self.action_arities: Dict[int, str] = {}

        # Variable, table & property lifter symbols
        self.ram_to_var: Dict[int, str] = {}
        # Discover MstVO(frame_id, offset) routine: called as callfii <fn>, const(20007=0x4e27), const(0..4)
        _mstvo_votes: Dict[int, int] = {}
        _pat_20007 = b"\x4e\x27"
        _ms_p = 0
        while _ms_p < self.ramstart:
            _ms_p = self.data.find(_pat_20007, _ms_p, self.ramstart)
            if _ms_p == -1:
                break
            # callfii opcode 0x81 0x62 (or 0x162): 2-byte op + 2-byte modes + 4-byte fn_addr + 2-byte 0x4e27
            if _ms_p >= 8 and self.data[_ms_p - 8 : _ms_p - 6] == b"\x81\x62":
                _fn_cand = struct.unpack(">I", self.data[_ms_p - 4 : _ms_p])[0]
                if 0x100 <= _fn_cand < self.ramstart:
                    _mstvo_votes[_fn_cand] = _mstvo_votes.get(_fn_cand, 0) + 1
            _ms_p += 2
        if _mstvo_votes:
            self.mstvo_addr = max(_mstvo_votes, key=_mstvo_votes.get)
        # Discover var_action_addr from first jne <ram>, const(<action_id>) across rule_routines
        _act_ram_votes: Dict[int, int] = {}
        for _rh, _ra in list(self.story.rule_routines.items())[:80]:
            if any(_rh.startswith(px) for px in ("Instead of ", "After ", "Before ", "Check ", "Carry out ", "Report ", "Setting action variables ", "Rule for supplying a missing ")):
                _ins_a = self.disassemble_routine(_ra, max_instructions=3, strict_return=False)
                if _ins_a and _ins_a[0].name in ("jne", "jeq") and len(_ins_a[0].operands) >= 2:
                    _o0, _o1 = _ins_a[0].operands[0], _ins_a[0].operands[1]
                    if _o0.kind == "ram" and _o1.kind == "const" and 0 <= _o1.val < 500:
                        _act_ram_votes[_o0.val] = _act_ram_votes.get(_o0.val, 0) + 1
        if _act_ram_votes:
            self.var_action_addr = max(_act_ram_votes, key=_act_ram_votes.get)
        self.table_to_var: Dict[Tuple[int, int], str] = {}
        self.var_types: Dict[str, str] = {}
        self.real_binop_addrs: Dict[int, str] = {}
        self.real_cmp_addr: Optional[int] = None
        self.real_say_addr: Optional[int] = None
        self.num_to_real_addr: Optional[int] = None
        self.real_to_num_addr: Optional[int] = None
        self.quip_to_name: Dict[int, str] = {}
        self.quip_dispatcher_addr: Optional[int] = None
        self.quip_avail_addr: Optional[int] = None
        self.read_gproperty_addr: Optional[int] = None
        self.read_gproperty_addrs: Set[int] = set()
        self.write_gproperty_addr: Optional[int] = None
        self.var_table_base: Optional[int] = None
        self.quip_current_offset: Optional[int] = None
        self.kov_enums: Dict[str, Dict[int, str]] = {}

        self.divide_paragraph_addr: Optional[int] = None
        self.run_paragraph_on_addr: Optional[int] = None
        self.para_noop_addrs: Set[int] = set()
        self.say_p_addr: Optional[int] = None
        self.say_pc_addr: Optional[int] = None
        self.say_pc_save_addr: Optional[int] = None
        self.internal_para_ram_addrs: Set[int] = set()

        self._discover_runtime_symbols()

        self.discover_inform10_prop_setters()
        self.discover_paragraph_veneers()
        self.discover_printing_veneers()

    def _discover_runtime_symbols(self) -> None:
        """Empirically discover runtime routine addresses and global variable locations."""
        # 1. Discover MoveObject, noun, actor, player from 'standard taking rule'
        taking_routine = self._find_rule_routine_by_name("standard taking rule")
        if taking_routine:
            instructions = self.disassemble_routine(taking_routine, max_instructions=30)
            for i, inst in enumerate(instructions):
                # DB_Rule check: callfii DB_Rule, const, const, 0
                if inst.name == "callfii" and len(inst.operands) >= 3:
                    if inst.operands[1].kind == "const" and inst.operands[2].kind == "const":
                        self.db_rule_addr = inst.operands[0].val

                if inst.name in ("callfii", "call") and len(inst.operands) >= 3:
                    fn_op = inst.operands[0]
                    arg1 = inst.operands[1]
                    arg2 = inst.operands[2]
                    # MoveObject(noun, actor)
                    if arg1.kind == "ram" and arg2.kind == "ram":
                        self.move_object_addr = fn_op.val
                        self.var_noun_addr = arg1.val
                        self.var_second_addr = arg1.val + 4
                        self.var_actor_addr = arg2.val
                        # Check subsequent instruction for player comparison: if (actor == player)
                        for next_inst in instructions[i+1:i+4]:
                            if next_inst.name in ("jeq", "jne") and len(next_inst.operands) >= 2:
                                if next_inst.operands[0].val == self.var_actor_addr and next_inst.operands[1].kind == "ram":
                                    self.var_player_addr = next_inst.operands[1].val
                                    self.var_location_addr = self.var_player_addr + 4
                                    break
                        break

        # Fallback for MoveObject if taking rule was not found:
        if not self.move_object_addr:
            for i in range(0, min(len(self.data) - 30, 0x100000)):
                if self.data[i] in (0xc0, 0xc1) and self.data[i+1] == 4 and self.data[i+2] in (4, 5, 6):
                    pc = i + 5
                    if self.data[pc] == 0x23 and self.data[pc+1] == 0x19 and self.data[pc+2] == 0:
                        sub = self.data[pc:pc+25]
                        if b"\x0f" in sub:
                            self.move_object_addr = i
                            break

        # 2. Discover adjective helpers: Adj_XX routines
        for i in range(0, min(self.ramstart, len(self.data) - 25)):
            if self.data[i] in (0xc0, 0xc1) and self.data[i+1] == 4 and self.data[i+2] == 1 and self.data[i+3] == 0 and self.data[i+4] == 0:
                pc = i + 5
                if self.data[pc] == 0x22 and self.data[pc+1] == 0x19 and self.data[pc+2] == 0:
                    pc += 4
                    if pc + 10 < len(self.data) and self.data[pc] == 0x81 and self.data[pc+1] in (0x62, 0x63):
                        insts = self.disassemble_routine(i, max_instructions=5)
                        for inst in insts:
                            if inst.name in ("callfii", "callfiii"):
                                set_fn = inst.operands[0].val
                                self.set_either_or_addr = set_fn
                                attr_id = inst.operands[2].val
                                is_negated = False
                                if len(inst.operands) >= 4 and inst.operands[3].kind == "const":
                                    is_negated = (inst.operands[3].val != 0)
                                self.adj_helpers[i] = (attr_id, is_negated)
                                break

        # Discover player and location address via consensus across rule entry checks (jne ram:actor, ram:player)
        if self.var_actor_addr and not self.var_player_addr:
            player_cand_counts: Dict[int, int] = {}
            for pos, heading in getattr(self.story, "rule_strings", []):
                addr = self._find_rule_routine_by_name(heading)
                if addr:
                    insts = self.disassemble_routine(addr, max_instructions=10)
                    for inst in insts:
                        if inst.name in ("jeq", "jne") and len(inst.operands) >= 2:
                            if inst.operands[0].kind == "ram" and inst.operands[0].val == self.var_actor_addr:
                                if inst.operands[1].kind == "ram" and inst.operands[1].val >= self.ramstart:
                                    cand = inst.operands[1].val
                                    player_cand_counts[cand] = player_cand_counts.get(cand, 0) + 1
            if player_cand_counts:
                self.var_player_addr = max(player_cand_counts.items(), key=lambda x: x[1])[0]
                self.var_location_addr = self.var_player_addr + 4

        # 4. Discover YesOrNo routine
        self.yes_or_no_addr = self._discover_yes_or_no()

        # 5. Discover deadflag_addr from scene machinery [Scene 'Entire Game' ends] or death strings
        for s_ptr, s in self.story.all_strings.items():
            if ("Entire Game" in s and "ends" in s) or ("scene change machinery is stuck" in s.lower()) or ("[Scene " in s and "ends" in s):
                packed = struct.pack(">I", s_ptr)
                idx = self.data.find(packed)
                if idx != -1:
                    for b in range(idx, max(0, idx - 200), -1):
                        if self.data[b] in (0xc0, 0xc1):
                            insts = self.disassemble_routine(b, max_instructions=30)
                            if any(i.addr <= idx <= i.addr + 15 for i in insts):
                                for inst in insts:
                                    if inst.name in ("jz", "jnz", "jeq", "jne") and inst.operands and inst.operands[0].kind == "ram":
                                        self.deadflag_addr = inst.operands[0].val
                                        break
                                break
                    if self.deadflag_addr:
                        break

        # Fallback for deadflag: scan routines for streamstr referencing scene end
        if not self.deadflag_addr:
            for rw in list(getattr(self.story, "rule_routines", {}).values()):
                insts = self.disassemble_routine(rw, max_instructions=40)
                for i, inst in enumerate(insts):
                    if inst.name == "streamstr" and inst.operands:
                        s = self.story.all_strings.get(inst.operands[0].val, "")
                        if "[Scene " in s and "ends" in s:
                            for prev in insts[:i]:
                                if prev.name in ("jz", "jnz", "jeq", "jne") and prev.operands and prev.operands[0].kind == "ram":
                                    self.deadflag_addr = prev.operands[0].val
                                    break
                    if self.deadflag_addr:
                        break
                if self.deadflag_addr:
                    break

        # 5b. Discover score, MAX_SCORE, turns from ANNOUNCE_SCORE_R (" out of a possible ") and Carry out requesting the score
        for s_ptr, s_txt in getattr(self.story, "all_strings", {}).items():
            if s_txt == " out of a possible ":
                ref_pos = self.data.find(struct.pack(">I", s_ptr))
                if ref_pos != -1:
                    r_start = None
                    for b in range(ref_pos, max(0, ref_pos - 450), -1):
                        if self.data[b] in (0xc0, 0xc1) and b + 2 < len(self.data):
                            try:
                                test_ins = self.disassemble_routine(b, max_instructions=55)
                            except Exception:
                                continue
                            if any(ti.name == "streamstr" and ti.operands and ti.operands[0].val == s_ptr for ti in test_ins):
                                r_start = b
                                break
                    if r_start:
                        ann_ins = self.disassemble_routine(r_start, max_instructions=65)
                        ref_idx = next((idx for idx, ins in enumerate(ann_ins) if ins.name == "streamstr" and ins.operands and ins.operands[0].val == s_ptr), None)
                        if ref_idx is not None:
                            for prev in reversed(ann_ins[:ref_idx]):
                                if prev.name == "copy" and prev.operands and prev.operands[0].kind == "ram":
                                    if not (len(prev.operands) >= 2 and prev.operands[1].kind == "stack"):
                                        self.var_score_addr = prev.operands[0].val
                                        self.score_ram_addr = self.var_score_addr
                                        break
                            seen_in = False
                            for nxt_i in ann_ins[ref_idx + 1 :]:
                                if nxt_i.name == "streamstr" and nxt_i.operands:
                                    ns = self.story.all_strings.get(nxt_i.operands[0].val, "")
                                    if ", in " in ns:
                                        seen_in = True
                                elif nxt_i.name == "copy" and nxt_i.operands and nxt_i.operands[0].kind == "ram":
                                    if not (len(nxt_i.operands) >= 2 and nxt_i.operands[1].kind == "stack"):
                                        rv = nxt_i.operands[0].val
                                        if not seen_in and self.max_score_addr is None:
                                            self.max_score_addr = rv
                                            if self.ramstart <= rv <= len(self.data) - 4:
                                                self.max_score_val = struct.unpack(">I", self.data[rv : rv + 4])[0]
                                        elif seen_in and self.turns_ram_addr is None:
                                            self.turns_ram_addr = rv
                                            break
                break
        score_routine = self._find_rule_routine_by_name("Carry out requesting the score")
        if score_routine and not self.var_score_addr:
            insts = self.disassemble_routine(score_routine, max_instructions=40)
            for i, inst in enumerate(insts):
                if inst.name == "streamnum":
                    for prev in reversed(insts[:i]):
                        if prev.name == "copy" and prev.operands[0].kind == "ram":
                            src_addr = prev.operands[0].val
                            prev_idx = insts.index(prev)
                            for earlier in reversed(insts[:prev_idx]):
                                if earlier.name == "copy" and len(earlier.operands) >= 2 and earlier.operands[1].kind == "ram" and earlier.operands[1].val == src_addr and earlier.operands[0].kind == "ram":
                                    src_addr = earlier.operands[0].val
                            self.var_score_addr = src_addr
                            self.score_ram_addr = src_addr
                            break
                    if self.var_score_addr:
                        break
        if self.turns_ram_addr is None and self.deadflag_addr:
            self.turns_ram_addr = self.deadflag_addr + 16
        if self.time_ram_addr is None and self.deadflag_addr:
            self.time_ram_addr = self.deadflag_addr + 20
        if self.var_score_addr:
            self.ram_to_var[self.var_score_addr] = "the score"
        if self.turns_ram_addr:
            self.ram_to_var[self.turns_ram_addr] = "turn count"
        if self.time_ram_addr:
            self.ram_to_var[self.time_ram_addr] = "the time of day"

        # 6. Discover attribute testing helpers
        for i in range(0, min(self.ramstart, len(self.data) - 25)):
            if self.data[i] in (0xc0, 0xc1) and self.data[i+1] == 4 and self.data[i+2] == 1 and self.data[i+3] == 0:
                insts = self.disassemble_routine(i, max_instructions=5)
                for inst in insts:
                    if inst.name == "callfii" and len(inst.operands) >= 4:
                        if inst.operands[1].kind == "local" and inst.operands[1].val == 0:
                            if inst.operands[2].kind == "const" and inst.operands[3].kind == "stack":
                                self.test_attr_helpers[i] = inst.operands[2].val
                                break

        # 7. Discover actions and TryAction dispatcher
        self._discover_actions_and_try_action()

        # 8. Discover ReadGProperty and WriteGProperty routines
        indiv_props = getattr(self.story, "indiv_props", {})
        if indiv_props:
            prop2_counts: Dict[int, int] = {}
            prop3_counts: Dict[int, int] = {}
            rgp_scan = list(getattr(self.story, "rule_routines", {}).values())[:80]
            for obj_p in getattr(self.story, "objects", []):
                for pid_p in (10, 14, 21):
                    pr_p = obj_p.properties.get(pid_p)
                    if pr_p and pr_p.words:
                        wp_r = pr_p.words[0]
                        if self.ramstart <= wp_r < len(self.data) - 8 and struct.unpack(">II", self.data[wp_r:wp_r+8])[0] == 0x61:
                            pa_r = struct.unpack(">I", self.data[wp_r+4:wp_r+8])[0]
                            if 0x100 <= pa_r < self.ramstart and pa_r not in rgp_scan:
                                rgp_scan.append(pa_r)
            for rw in rgp_scan:
                insts = self.disassemble_routine(rw, max_instructions=35)
                for inst in insts:
                    if inst.name in ("callfiii", "callfii", "call") and len(inst.operands) >= 3:
                        fn = inst.operands[0].val
                        if fn >= self.ramstart:
                            continue
                        args_r = inst.operands[1:-1]
                        if len(args_r) == 2 and args_r[1].kind == "const" and args_r[1].val in (7, 8, 9):
                            prop2_counts[fn] = prop2_counts.get(fn, 0) + (2 if args_r[1].val == 8 else 1)
                        elif len(args_r) >= 3 and any(op.kind == "const" and (op.val in indiv_props or op.val == 8) for op in args_r):
                            prop3_counts[fn] = prop3_counts.get(fn, 0) + 1
            if prop3_counts:
                self.read_gproperty_addr = max(prop3_counts.items(), key=lambda x: x[1])[0]
            elif prop2_counts:
                self.read_gproperty_addr = max(prop2_counts.items(), key=lambda x: x[1])[0]
            self.read_gproperty_addrs = set()
            if prop3_counts:
                self.read_gproperty_addrs.add(max(prop3_counts.items(), key=lambda x: x[1])[0])
            if prop2_counts:
                self.read_gproperty_addrs.add(max(prop2_counts.items(), key=lambda x: x[1])[0])
            if self.read_gproperty_addr:
                for off in range(self.read_gproperty_addr + 30, min(self.read_gproperty_addr + 600, len(self.data) - 10)):
                    # WriteGProperty has a valid Glulx locals header (0xc0/0xc1, 4, 4..8, 0, 0) and starts with jne local_0, 0xa.
                    if (
                        self.data[off] in (0xc0, 0xc1)
                        and self.data[off + 1] == 4
                        and 4 <= self.data[off + 2] <= 8
                        and self.data[off + 3] == 0
                        and self.data[off + 4] == 0
                    ):
                        ins_w = self.disassemble_routine(off, max_instructions=3)
                        if (
                            ins_w
                            and ins_w[0].name == "jne"
                            and len(ins_w[0].operands) >= 2
                            and ins_w[0].operands[0].kind == "local"
                            and ins_w[0].operands[0].val == 0
                            and ins_w[0].operands[1].kind == "const"
                            and ins_w[0].operands[1].val == 0xA
                        ):
                            self.write_gproperty_addr = off
                            break

        # 8b. Discover MakePart, RemoveFromPlay, and HolderOf routines in ROM
        mp_cnt: Dict[int, int] = {}
        rfp_cnt: Dict[int, int] = {}
        hold_cnt: Dict[int, int] = {}
        cp_cnt: Dict[int, int] = {}
        for rw in list(getattr(self.story, "rule_routines", {}).values())[:80]:
            insts_rw = self.disassemble_routine(rw, max_instructions=45)
            for idx_rw, ins_rw in enumerate(insts_rw):
                if ins_rw.name == "callfii" and len(ins_rw.operands) >= 4:
                    fn_c = ins_rw.operands[0].val
                    if (
                        fn_c not in (self.move_object_addr, self.db_rule_addr, self.set_either_or_addr)
                        and ins_rw.operands[1].val >= self.ramstart
                        and ins_rw.operands[2].val >= self.ramstart
                        and ins_rw.operands[3].mode == 0
                        and fn_c < self.ramstart
                    ):
                        sub_i = self.disassemble_routine(fn_c, max_instructions=25)
                        has_rtp63 = any(si.name == "callfii" and len(si.operands) >= 2 and si.operands[1].kind == "const" and si.operands[1].val == 63 for si in sub_i)
                        has_rgp = bool(self.read_gproperty_addrs and any(si.operands and si.operands[0].val in self.read_gproperty_addrs for si in sub_i))
                        if has_rtp63 or has_rgp:
                            mp_cnt[fn_c] = mp_cnt.get(fn_c, 0) + 1
                elif ins_rw.name == "callfi" and len(ins_rw.operands) >= 3:
                    fn_c = ins_rw.operands[0].val
                    dest_c = ins_rw.operands[2]
                    if fn_c < self.ramstart and ins_rw.operands[1].val >= self.ramstart:
                        if dest_c.mode == 0 and fn_c not in self.adj_helpers:
                            sub_i = self.disassemble_routine(fn_c, max_instructions=25)
                            has_rtp4 = any(
                                si.name == "callfii"
                                and len(si.operands) >= 3
                                and si.operands[1].kind == "const"
                                and si.operands[1].val == 4
                                and si.operands[2].kind == "local"
                                for si in sub_i
                            )
                            if has_rtp4:
                                cp_cnt[fn_c] = cp_cnt.get(fn_c, 0) + 1
                            elif any(si.name == "callfi" and len(si.operands) >= 2 and si.operands[1].kind == "const" and si.operands[1].val == 16 for si in sub_i):
                                rfp_cnt[fn_c] = rfp_cnt.get(fn_c, 0) + 1
                        elif dest_c.kind == "stack" and idx_rw + 1 < len(insts_rw) and insts_rw[idx_rw + 1].name in ("jeq", "jne"):
                            if fn_c not in self.test_attr_helpers and self._is_holder_of_routine(fn_c):
                                hold_cnt[fn_c] = hold_cnt.get(fn_c, 0) + 1
        if mp_cnt:
            self.make_part_addr = max(mp_cnt.items(), key=lambda x: x[1])[0]
        if cp_cnt:
            self.change_player_addr = max(cp_cnt.items(), key=lambda x: x[1])[0]
        if rfp_cnt:
            self.remove_from_play_addr = max(rfp_cnt.items(), key=lambda x: x[1])[0]
        if hold_cnt:
            self.holder_of_addr = max(hold_cnt.items(), key=lambda x: x[1])[0]

        # 8c. Discover TableRowCorr, TableLookUpEntry, TEXT_TY_Say, and topic understood RAM in Glulx
        if self.ram_to_table:
            trc_cnt: Dict[int, int] = {}
            tlk_cnt: Dict[int, int] = {}
            say_cnt: Dict[int, int] = {}
            for rw in list(getattr(self.story, "rule_routines", {}).values()):
                insts_rw = self.disassemble_routine(rw, max_instructions=90)
                if not insts_rw:
                    continue
                loc_tbls: Dict[int, int] = {}
                sim_st: List[int] = []
                for idx_rw, ins_rw in enumerate(insts_rw):
                    nm_r = ins_rw.name
                    if nm_r == "copy" and len(ins_rw.operands) >= 2:
                        s_op, d_op = ins_rw.operands[0], ins_rw.operands[1]
                        if s_op.kind == "const" and s_op.val in self.ram_to_table:
                            if d_op.kind == "local":
                                loc_tbls[d_op.val] = s_op.val
                            elif d_op.kind == "stack":
                                sim_st.append(s_op.val)
                        elif s_op.kind == "local" and s_op.val in loc_tbls and d_op.kind == "stack":
                            sim_st.append(loc_tbls[s_op.val])
                    elif nm_r == "callfiii" and len(ins_rw.operands) >= 5:
                        fn_c = ins_rw.operands[0].val
                        a0, a1, a2, dst_c = ins_rw.operands[1], ins_rw.operands[2], ins_rw.operands[3], ins_rw.operands[4]
                        tbl_v = None
                        if a0.kind == "const" and a0.val in self.ram_to_table:
                            tbl_v = a0.val
                        elif a0.kind == "local" and a0.val in loc_tbls:
                            tbl_v = loc_tbls[a0.val]
                        elif a0.kind == "stack" and sim_st:
                            tbl_v = sim_st.pop()
                        if tbl_v is not None and a1.kind == "const":
                            if dst_c.kind == "local" and idx_rw + 1 < len(insts_rw) and insts_rw[idx_rw + 1].name in ("jz", "jnz"):
                                trc_cnt[fn_c] = trc_cnt.get(fn_c, 0) + 1
                                if a2.kind == "ram" and a2.val not in self.ram_to_var:
                                    self.ram_to_var[a2.val] = "the topic understood"
                            elif dst_c.kind == "stack" and idx_rw + 1 < len(insts_rw) and insts_rw[idx_rw + 1].name == "callfi":
                                nxt_c = insts_rw[idx_rw + 1]
                                if len(nxt_c.operands) >= 3 and nxt_c.operands[1].kind == "stack":
                                    tlk_cnt[fn_c] = tlk_cnt.get(fn_c, 0) + 1
                                    say_fn = nxt_c.operands[0].val
                                    say_cnt[say_fn] = say_cnt.get(say_fn, 0) + 1
            if trc_cnt:
                self.table_row_corr_addr = max(trc_cnt.items(), key=lambda x: x[1])[0]
            if tlk_cnt:
                self.table_lookup_addr = max(tlk_cnt.items(), key=lambda x: x[1])[0]
            if say_cnt:
                self.text_ty_say_addr = max(say_cnt.items(), key=lambda x: x[1])[0]

        # 8d. Discover SetTimedEvent (callfiii [fn, ev_routine, turns, 0, 0]) in Glulx ROM
        ste_g: Dict[int, int] = {}
        for rw in list(getattr(self.story, "rule_routines", {}).values()):
            for ins_rw in self.disassemble_routine(rw, max_instructions=70):
                if ins_rw.name == "callfiii" and len(ins_rw.operands) >= 5:
                    fn_c = ins_rw.operands[0].val
                    ev_op, t_op, z_op, d_op = ins_rw.operands[1], ins_rw.operands[2], ins_rw.operands[3], ins_rw.operands[4]
                    if (
                        fn_c < self.ramstart
                        and ev_op.kind == "const"
                        and 0x100 <= ev_op.val < self.ramstart - 4
                        and ev_op.val != rw
                        and self.data[ev_op.val] in (0xc0, 0xc1)
                        and t_op.kind == "const"
                        and 1 <= t_op.val <= 200
                        and z_op.kind == "const"
                        and z_op.val == 0
                        and d_op.mode == 0
                    ):
                        ste_g[fn_c] = ste_g.get(fn_c, 0) + 1
        if ste_g:
            self.set_timed_event_addr = max(ste_g.items(), key=lambda x: x[1])[0]

        # 8d2. Discover MapRouteTo (4-arg call storing into local/stack, callee starts with jnz local_0 -> return 0)
        # and PrintShortName (callfi saving/restoring a RAM global with -1 before calling inner printer)
        for rw in list(getattr(self.story, "rule_routines", {}).values()):
            insts_mr = self.disassemble_routine(rw, max_instructions=90)
            for idx_mr, ins_mr in enumerate(insts_mr):
                if (
                    ins_mr.name == "call"
                    and len(ins_mr.operands) >= 3
                    and ins_mr.operands[0].kind == "const"
                    and ins_mr.operands[1].kind == "const"
                    and ins_mr.operands[1].val == 4
                    and ins_mr.operands[2].kind in ("local", "stack")
                ):
                    fn_mr = ins_mr.operands[0].val
                    if 0x100 <= fn_mr < self.ramstart and fn_mr not in (self.try_action_addr, self.move_object_addr, self.write_gproperty_addr):
                        sub_mr = self.disassemble_routine(fn_mr, max_instructions=10, strict_return=False)
                        if (
                            len(sub_mr) >= 6
                            and sub_mr[0].name == "jnz" and sub_mr[1].name == "return" and sub_mr[1].operands and sub_mr[1].operands[0].val == 0
                            and sub_mr[2].name == "jnz" and sub_mr[3].name == "return" and sub_mr[3].operands and sub_mr[3].operands[0].val == 0
                            and sub_mr[4].name in ("jeq", "jne") and sub_mr[5].name == "return" and sub_mr[5].operands and sub_mr[5].operands[0].val == 0
                        ):
                            self.map_route_to_addr = fn_mr
                elif (
                    ins_mr.name == "callfi"
                    and len(ins_mr.operands) >= 3
                    and ins_mr.operands[0].kind == "const"
                    and ins_mr.operands[2].mode == 0
                ):
                    fn_ps = ins_mr.operands[0].val
                    if 0x100 <= fn_ps < self.ramstart and fn_ps not in self.def_art_addrs and fn_ps not in self.adj_helpers:
                        sub_ps = self.disassemble_routine(fn_ps, max_instructions=8)
                        if (
                            len(sub_ps) >= 5
                            and sub_ps[0].name == "copy" and sub_ps[0].operands[0].kind == "ram"
                            and sub_ps[1].name == "copy" and sub_ps[1].operands[0].kind == "const" and sub_ps[1].operands[0].val in (-1, 0xFFFFFFFF)
                            and sub_ps[2].name in ("callfi", "call")
                            and sub_ps[3].name == "copy" and sub_ps[3].operands[1].kind == "ram"
                            and sub_ps[3].operands[1].val == sub_ps[0].operands[0].val
                        ):
                            self.print_short_name_addr = fn_ps

        # 8e. Discover WearObject (callfii passing actor, inner MoveObject + worn=0x16) and DefArt (aloadbit 0x24)
        for rw in list(getattr(self.story, "rule_routines", {}).values()):
            for ins_rw in self.disassemble_routine(rw, max_instructions=70):
                if ins_rw.name == "callfii" and len(ins_rw.operands) >= 4:
                    fn_c = ins_rw.operands[0].val
                    if fn_c < self.ramstart and fn_c not in (self.move_object_addr, self.make_part_addr, self.db_rule_addr, self.set_either_or_addr):
                        sub_i = self.disassemble_routine(fn_c, max_instructions=30)
                        has_mv = self.move_object_addr and any(si.operands and si.operands[0].val == self.move_object_addr for si in sub_i)
                        has_worn = any(any(op.kind == "const" and op.val == 0x16 for op in si.operands) for si in sub_i)
                        if has_mv and has_worn:
                            self.wear_object_addr = fn_c
                elif ins_rw.name == "callfi" and len(ins_rw.operands) >= 3:
                    fn_c = ins_rw.operands[0].val
                    if fn_c < self.ramstart and fn_c not in self.def_art_addrs and fn_c not in self.adj_helpers and fn_c not in self.test_attr_helpers:
                        sub_i = self.disassemble_routine(fn_c, max_instructions=25)
                        if any(si.name == "aloadbit" and len(si.operands) >= 2 and si.operands[1].kind == "const" and si.operands[1].val == 0x24 for si in sub_i):
                            self.def_art_addrs.add(fn_c)

        # 9. Discover Variable Table, Offsets, Quips, and Dispatchers
        rule_headings = []
        if getattr(self.story, "rule_strings", None):
            rule_headings = [h for _, h in self.story.rule_strings]
        elif self.model and getattr(self.model, "rules", None):
            rule_headings = [r.heading for r in self.model.rules]

        if self.model:
            self.var_types = {v[0]: v[1] for v in getattr(self.model, "variables", [])}

        for heading in rule_headings:
            rw = self._find_rule_routine_by_name(heading)
            if not rw:
                continue

            # Quip mapping: "when the current quip is <quip>"
            m_q = re.search(r"current quip is\s+([a-zA-Z0-9_\-]+)", heading)
            if m_q:
                qname = m_q.group(1)
                insts = self.disassemble_routine(rw, max_instructions=15)
                for i, inst in enumerate(insts):
                    if inst.name == "aload" and len(inst.operands) >= 3:
                        if inst.operands[1].kind == "const":
                            self.var_table_base = inst.operands[0].val
                            self.quip_current_offset = inst.operands[1].val
                            for next_i in insts[i+1:i+3]:
                                if next_i.name in ("jeq", "jne"):
                                    for op in next_i.operands:
                                        if op.kind == "const":
                                            self.quip_to_name[op.val] = qname

            # Also bind named time/value variables referenced directly in rule headings (e.g. "time of day is after the chime time")
            if self.model and getattr(self.model, "variables", None):
                for mv in self.model.variables:
                    vn_m = mv[0]
                    if re.search(rf"\b{re.escape(vn_m)}\b", heading, re.IGNORECASE):
                        if any(self.table_to_var.get(k) == vn_m for k in self.table_to_var):
                            continue
                        insts_v = self.disassemble_routine(rw, max_instructions=30)
                        for iv in insts_v:
                            if iv.name == "aload" and len(iv.operands) >= 3 and iv.operands[0].kind == "const" and iv.operands[1].kind == "const":
                                if self.ramstart <= iv.operands[0].val < len(self.data) - 64 and 10 <= iv.operands[1].val < 80 and iv.operands[0].val not in self.ram_to_table:
                                    self.table_to_var[(iv.operands[0].val, iv.operands[1].val)] = vn_m
                                    self.var_table_base = iv.operands[0].val
                                    break

            # Variable mapping from rule heading conditions
            clauses = re.findall(
                r"\b([a-zA-Z0-9_\-]+)\s+(?:is|is not|>|<|is greater than|is less than)\s+(\d+)\b",
                heading,
                re.IGNORECASE,
            )
            if self.model and getattr(self.model, "variables", None):
                clauses = [
                    (v, int(val)) for v, val in clauses
                    if any(v.lower() == mv[0].lower() for mv in self.model.variables)
                ]
            else:
                clauses = [(v, int(val)) for v, val in clauses]
            if clauses:
                insts = self.disassemble_routine(rw, max_instructions=35)
                c_idx = 0
                for i, inst in enumerate(insts):
                    if c_idx >= len(clauses):
                        break
                    vname, exp_val = clauses[c_idx]
                    if inst.name == "aload" and len(inst.operands) >= 3:
                        b, o = inst.operands[0], inst.operands[1]
                        if b.kind == "const" and o.kind == "const":
                            for next_i in insts[i+1:i+4]:
                                if next_i.name in ("jeq", "jne", "jgt", "jlt", "jge", "jle"):
                                    val_ops = [op.val for op in next_i.operands if op.kind == "const"]
                                    if exp_val in val_ops:
                                        self.table_to_var[(b.val, o.val)] = vname
                                        self.var_table_base = b.val
                                        c_idx += 1
                                        break
                                elif next_i.name in ("jz", "jnz") and exp_val == 0:
                                    self.table_to_var[(b.val, o.val)] = vname
                                    self.var_table_base = b.val
                                    c_idx += 1
                                    break
                    elif inst.name in ("jeq", "jne", "jgt", "jlt", "jge", "jle"):
                        ram_ops = [op.val for op in inst.operands if op.kind == "ram"]
                        val_ops = [op.val for op in inst.operands if op.kind == "const"]
                        if ram_ops and exp_val in val_ops:
                            self.ram_to_var[ram_ops[0]] = vname
                            c_idx += 1
                    elif inst.name in ("jz", "jnz") and exp_val == 0:
                        ram_ops = [op.val for op in inst.operands if op.kind == "ram"]
                        if ram_ops:
                            self.ram_to_var[ram_ops[0]] = vname
                            c_idx += 1

        # 9b. Discover Global_Vars base, user slots, TEXT_TY_Copy, TEXT_TY_Say, DA_TruthState, and OfClass in Glulx
        oc_glx: Dict[int, int] = {}
        gv_base_glx: Dict[int, int] = {}
        gv_slots_glx: Dict[int, Set[int]] = {}
        copy_glx: Dict[int, int] = {}
        say_glx: Dict[int, int] = {}
        truth_glx: Dict[int, int] = {}
        text_slots_g: Set[int] = set()
        truth_slots_g: Set[int] = set()
        math_slots_g: Set[int] = set()
        time_slots_g: Set[int] = set()
        real_slots_g: Set[int] = set()
        scan_routines_g = [self._unwrap_kernel_routine(a) for a in getattr(self.story, "rule_routines", {}).values()]
        seen_scan_g = set(scan_routines_g)
        for obj_g in getattr(self.story, "objects", []):
            for pr_g in getattr(obj_g, "properties", {}).values():
                if pr_g.words:
                    p_addr_g = pr_g.words[0]
                    if self.ramstart <= p_addr_g < len(self.data) - 8:
                        t_g, fn_g = struct.unpack(">II", self.data[p_addr_g:p_addr_g+8])
                        if t_g == 0x61 and 0 < fn_g < self.ramstart and fn_g not in seen_scan_g:
                            seen_scan_g.add(fn_g)
                            scan_routines_g.append(fn_g)
        for rw_g in scan_routines_g:
            ins_g = self.disassemble_routine(rw_g, max_instructions=90)
            for idx_g, ig in enumerate(ins_g):
                if ig.name == "callfii" and len(ig.operands) >= 4:
                    fn_c, cls_op = ig.operands[0].val, ig.operands[2]
                    if fn_c < self.ramstart and cls_op.kind == "const" and cls_op.val in self.story.objects_by_addr:
                        sn_c = self.story.objects_by_addr[cls_op.val].short_name or ""
                        if sn_c.startswith("K") and "_" in sn_c and sn_c.split("_", 1)[0][1:].isdigit():
                            oc_glx[fn_c] = oc_glx.get(fn_c, 0) + 1
                if ig.name in ("aload", "astore") and len(ig.operands) >= 3:
                    b_op, s_op, d_op = ig.operands[0], ig.operands[1], ig.operands[2]
                    if (
                        b_op.kind == "const"
                        and self.ramstart <= b_op.val < len(self.data) - 64
                        and b_op.val not in self.ram_to_table
                        and s_op.kind == "const"
                        and 10 <= s_op.val < 80
                    ):
                        gv_base_glx[b_op.val] = gv_base_glx.get(b_op.val, 0) + 1
                        gv_slots_glx.setdefault(b_op.val, set()).add(s_op.val)
                        if ig.name == "aload" and d_op.kind == "stack" and idx_g + 1 < len(ins_g):
                            ni_g = ins_g[idx_g + 1]
                            if ni_g.name in ("add", "sub", "mul", "div", "mod"):
                                if ni_g.name == "add" and len(ni_g.operands) >= 2 and ni_g.operands[1].kind == "const" and ni_g.operands[1].val == 1200:
                                    time_slots_g.add(s_op.val)
                                elif ni_g.name == "mod" and len(ni_g.operands) >= 2 and ni_g.operands[1].kind == "const" and ni_g.operands[1].val == 1440:
                                    time_slots_g.add(s_op.val)
                                else:
                                    math_slots_g.add(s_op.val)
                            elif ni_g.name == "callfii" and len(ni_g.operands) >= 4 and ni_g.operands[1].kind == "stack":
                                fn_f2 = ni_g.operands[0].val if ni_g.operands[0].kind == "const" else 0
                                sub_f2 = self.disassemble_routine(fn_f2, max_instructions=10, strict_return=False) if 0x100 <= fn_f2 < self.ramstart else []
                                f2_ops = [si.name for si in sub_f2]
                                if len(f2_ops) <= 4 and any(op_r in f2_ops for op_r in ("fadd", "fsub", "fmul", "fdiv")):
                                    for op_r, sym_r in (("fadd", "+"), ("fsub", "-"), ("fmul", "*"), ("fdiv", "/")):
                                        if op_r in f2_ops:
                                            self.real_binop_addrs[fn_f2] = sym_r
                                            break
                                    real_slots_g.add(s_op.val)
                                elif any(op_r in f2_ops for op_r in ("jflt", "jfeq", "jfgt", "jfle", "jfge", "jisnan")):
                                    self.real_cmp_addr = fn_f2
                                    real_slots_g.add(s_op.val)
                                    if idx_g >= 1 and ins_g[idx_g - 1].name == "aload" and len(ins_g[idx_g - 1].operands) >= 3:
                                        pb_op, ps_op, pd_op = ins_g[idx_g - 1].operands[:3]
                                        if pb_op.kind == "const" and pb_op.val == b_op.val and ps_op.kind == "const" and pd_op.kind == "stack":
                                            real_slots_g.add(ps_op.val)
                                else:
                                    txt_cand = ni_g.operands[2]
                                    if txt_cand.kind == "const" and self.ramstart <= txt_cand.val < len(self.data) - 8:
                                        tag_c = struct.unpack(">I", self.data[txt_cand.val:txt_cand.val+4])[0]
                                        if tag_c in (0x23, 0x24, 0x60, 0x61):
                                            copy_glx[ni_g.operands[0].val] = copy_glx.get(ni_g.operands[0].val, 0) + 1
                                            text_slots_g.add(s_op.val)
                            elif ni_g.name == "callfi" and len(ni_g.operands) >= 3 and ni_g.operands[1].kind == "stack":
                                fn_s = ni_g.operands[0].val
                                if fn_s not in self.def_art_addrs and fn_s not in self.test_attr_helpers:
                                    sub_s = self.disassemble_routine(fn_s, max_instructions=35, strict_return=False)
                                    strs_s = {
                                        self.story.all_strings.get(si.operands[0].val)
                                        for si in sub_s
                                        if si.name == "streamstr" and si.operands and si.operands[0].kind == "const"
                                    }
                                    if {"true", "false"}.issubset(strs_s):
                                        truth_glx[fn_s] = truth_glx.get(fn_s, 0) + 1
                                        truth_slots_g.add(s_op.val)
                                    elif "<no time>" in strs_s or {"am", "pm"}.issubset(strs_s) or {" am", " pm"}.issubset(strs_s):
                                        self.print_time_of_day_addr = fn_s
                                        time_slots_g.add(s_op.val)
                                    elif (
                                        any(si.name in ("jisnan", "jisinf", "ftonumz", "ftonumn", "fadd", "fsub", "fmul", "fdiv") for si in sub_s)
                                        or (
                                            len(sub_s) <= 3
                                            and sub_s
                                            and sub_s[0].name == "callfi"
                                            and sub_s[0].operands
                                            and sub_s[0].operands[0].kind == "const"
                                            and 0x100 <= sub_s[0].operands[0].val < self.ramstart
                                            and any(
                                                si2.name in ("jisnan", "jisinf", "ftonumz", "ftonumn", "fsub", "fmul", "fdiv")
                                                for si2 in self.disassemble_routine(sub_s[0].operands[0].val, max_instructions=25, strict_return=False)
                                            )
                                        )
                                    ):
                                        self.real_say_addr = fn_s
                                        real_slots_g.add(s_op.val)
                                    elif any(si.name == "streamnum" for si in sub_s):
                                        math_slots_g.add(s_op.val)
                                    elif ni_g.operands[2].mode == 0 and any(si.name in ("streamstr", "streamchar", "glk", "call", "callf", "callfi", "callfii", "callfiii") for si in sub_s):
                                        say_glx[fn_s] = say_glx.get(fn_s, 0) + 1
                                        text_slots_g.add(s_op.val)
                                    elif any(si.name in ("add", "sub", "mul", "div", "mod", "jgt", "jlt", "jge", "jle") for si in sub_s):
                                        math_slots_g.add(s_op.val)
                            elif ni_g.name == "mod" and len(ni_g.operands) >= 2 and ni_g.operands[1].val == 1440:
                                time_slots_g.add(s_op.val)
                        if ig.name in ("callfi", "call") and len(ig.operands) >= 2 and ig.operands[0].kind == "const":
                            fn_nrm = ig.operands[0].val
                            if fn_nrm < self.ramstart and self.time_normalise_addr is None:
                                sub_n = self.disassemble_routine(fn_nrm, max_instructions=10, strict_return=False)
                                if any(si.name == "mod" and len(si.operands) >= 2 and si.operands[1].kind == "const" and si.operands[1].val == 1440 for si in sub_n):
                                    self.time_normalise_addr = fn_nrm
                        if ig.name == "astore" and d_op.kind == "stack":
                            for back_g in range(max(0, idx_g - 8), idx_g):
                                if ins_g[back_g].name == "callfi" and ins_g[back_g].operands[0].val == self.time_normalise_addr:
                                    time_slots_g.add(s_op.val)
                                    break
        if oc_glx:
            self.of_class_addr = max(oc_glx.items(), key=lambda x: x[1])[0]
        if copy_glx:
            self.text_ty_copy_addr = max(copy_glx.items(), key=lambda x: x[1])[0]
        if truth_glx:
            self.da_truthstate_addr = max(truth_glx.items(), key=lambda x: x[1])[0]
        if say_glx and not self.text_ty_say_addr:
            self.text_ty_say_addr = max(say_glx.items(), key=lambda x: x[1])[0]
        if gv_base_glx:
            self.gv_base = max(gv_base_glx.items(), key=lambda x: x[1])[0]
            if not self.var_table_base:
                self.var_table_base = self.gv_base
            from uninform.zcode_cfg import format_minutes_as_time
            for sl_g in sorted(gv_slots_glx.get(self.gv_base, ())):
                vname_g = self.table_to_var.setdefault((self.gv_base, sl_g), f"gvar_{sl_g}")
                wv_g = struct.unpack(">I", self.data[self.gv_base + sl_g*4 : self.gv_base + sl_g*4 + 4])[0]
                is_text_init = False
                is_list_init = False
                list_decl_g = ""
                init_str = ""
                if self.ramstart <= wv_g < len(self.data) - 8:
                    t_blk, sp_blk = struct.unpack(">II", self.data[wv_g:wv_g+8])
                    if t_blk in (0x23, 0x24, 0x60, 0x61) and sp_blk in self.story.all_strings:
                        is_text_init = True
                        init_str = f'"{_safe_i7_string(self.story.all_strings[sp_blk])}"'
                    elif sp_blk == 0 and self.ramstart <= t_blk < len(self.data) - 20:
                        _lhdr, _lkind, _lmax, _lelem, _llen = struct.unpack(">5I", self.data[t_blk:t_blk+20])
                        if _lkind == 34 and _lmax == 0x7FFFFFFF and 0 <= _llen <= 200 and t_blk + 20 + _llen * 4 <= len(self.data):
                            is_list_init = True
                            _vals_g = []
                            for _li in range(_llen):
                                _lv = struct.unpack(">I", self.data[t_blk + 20 + _li * 4 : t_blk + 24 + _li * 4])[0]
                                if _lelem == 11:
                                    _vals_g.append(str(_lv - 0x100000000 if (_lv & 0x80000000) else _lv))
                                elif _lelem == 13:
                                    _vals_g.append("true" if _lv else "false")
                                elif _lelem == 14:
                                    _ls = self.resolve_string_block(_lv)
                                    _vals_g.append(f'"{_safe_i7_string(_ls or "")}"')
                                elif _lelem == 10 and _lv in self.story.objects_by_addr:
                                    _vals_g.append(self.resolve_object_name(_lv) or "nothing")
                                else:
                                    _vals_g.append(str(_lv))
                            _ek_map = {11: "numbers", 14: "texts", 10: "objects", 13: "truth states"}
                            list_decl_g = f"list of {_ek_map.get(_lelem, 'numbers')} that varies"
                            init_str = "{" + ", ".join(_vals_g) + "}"
                if is_list_init:
                    self.gv_var_info[vname_g] = (list_decl_g, init_str)
                elif sl_g in real_slots_g:
                    self.gv_var_info[vname_g] = ("real number that varies", format_ieee754_float(wv_g))
                elif sl_g in time_slots_g:
                    self.gv_var_info[vname_g] = ("time that varies", format_minutes_as_time(wv_g))
                elif is_text_init or (sl_g in text_slots_g and sl_g not in math_slots_g):
                    self.gv_var_info[vname_g] = ("text that varies", init_str or '""')
                elif sl_g in truth_slots_g and sl_g not in math_slots_g:
                    self.gv_var_info[vname_g] = ("truth state that varies", "true" if wv_g == 1 else "false")
                else:
                    s_num = wv_g - 0x100000000 if (wv_g & 0x80000000) else wv_g
                    self.gv_var_info[vname_g] = ("number that varies", str(s_num))
        # Discover custom Rel_Record structures in Glulx RAM for RGuard_* lifting
        self.rel_prop_to_verb: Dict[int, Tuple[str, str]] = {}
        self.rel_rec_to_verb: Dict[int, Tuple[str, str]] = {}
        _rel_verb_map_g = {
            "similarity": ("resemble", "resembles"),
            "reference": ("mention", "mentions"),
            "underlying": ("underlie", "underlies"),
            "suggestion": ("suggest", "suggests"),
        }
        _rel_sig_glx = struct.pack(">IIIII", 0x060D0000, 0x1E, 0x7FFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
        _rp_g = self.ramstart
        _ridx_g = 0
        while True:
            _rp_g = self.data.find(_rel_sig_glx, _rp_g)
            if _rp_g == -1 or _rp_g + 44 > len(self.data):
                break
            if _ridx_g >= 17:
                _rec_addr_g = _rp_g - 4
                _np_g, _pm_g, _da_g, _kd_g, _hd_g, _dp_g = struct.unpack(">IIIIII", self.data[_rp_g+20:_rp_g+44])
                _rn_g = getattr(self.story, "all_strings", {}).get(_np_g, "")
                _vr_g = _rn_g.replace(" relation", "").strip().lower()
                if _vr_g in _rel_verb_map_g:
                    _vi_g, _v3_g = _rel_verb_map_g[_vr_g]
                elif _vr_g.endswith("ation"):
                    _vi_g = _vr_g[:-3] + "e"
                    _v3_g = _vi_g + "s"
                elif _vr_g.endswith("ion"):
                    _vi_g, _v3_g = _vr_g[:-3], _vr_g[:-3] + "s"
                elif _vr_g.endswith("ing"):
                    _vi_g, _v3_g = _vr_g[:-3], _vr_g[:-3] + "s"
                else:
                    _vi_g, _v3_g = _vr_g, _vr_g + "s"
                if _vi_g:
                    self.rel_rec_to_verb[_rec_addr_g] = (_vi_g, _v3_g)
                    if 0 < _da_g < 0x1000:
                        self.rel_prop_to_verb[_da_g] = (_vi_g, _v3_g)
            _ridx_g += 1
            _rp_g += 44

        # Scan for all KOV enumeration tables via <illegal ...> printer routines
        self.kov_enums = {}
        for s_addr, s in getattr(self.story, "all_strings", {}).items():
            if s.startswith("<illegal ") and s.endswith(">"):
                kov_kind = s[9:-1].strip()
                needle = struct.pack(">I", s_addr)
                pos = self.data.find(needle)
                if pos != -1:
                    enum_dict: Dict[int, str] = {}
                    # Bound scan strictly inside enclosing routine so earlier enum routines do not bleed
                    start_scan = max(0, pos - 400)
                    for b_hdr in range(pos - 4, max(0, pos - 1200), -1):
                        if self.data[b_hdr] in (0xc0, 0xc1) and self.data[b_hdr + 1 : b_hdr + 4] == b"\x04\x01\x00":
                            start_scan = b_hdr
                            break
                    for p in range(start_scan, pos):
                        if self.data[p] == 0x72 and self.data[p+1] == 0x03 and p + 6 <= len(self.data):
                            val_s_addr = struct.unpack(">I", self.data[p+2:p+6])[0]
                            val_str = self.story.all_strings.get(val_s_addr)
                            if val_str and not val_str.startswith("<illegal"):
                                for j in range(p - 1, max(0, p - 15), -1):
                                    if self.data[j] == 0x25:  # jne
                                        modes_byte = self.data[j+1]
                                        mode2 = (modes_byte >> 4) & 0x0f
                                        if mode2 == 3 and p >= 5:
                                            val = struct.unpack(">I", self.data[p-5:p-1])[0]
                                        elif mode2 == 2 and p >= 3:
                                            val = struct.unpack(">H", self.data[p-3:p-1])[0]
                                        elif p >= 2:
                                            val = self.data[p-2]
                                        else:
                                            val = 0
                                        enum_dict[val] = val_str
                                        break
                    if enum_dict:
                        self.kov_enums[kov_kind] = enum_dict
                        if "quip" in kov_kind:
                            self.quip_to_name.update(enum_dict)

        # Discover quip dispatcher and quip availability helper addresses
        if self.quip_to_name:
            dispatch_cnt: Dict[int, int] = {}
            avail_cnt: Dict[int, int] = {}
            for heading in rule_headings:
                rw = self._find_rule_routine_by_name(heading)
                if not rw:
                    continue
                insts = self.disassemble_routine(rw, max_instructions=30)
                for inst in insts:
                    if inst.name == "callfi" and len(inst.operands) >= 2:
                        fn, qid = inst.operands[0].val, inst.operands[1].val
                        if qid in self.quip_to_name:
                            dispatch_cnt[fn] = dispatch_cnt.get(fn, 0) + 1
                    elif inst.name == "callfii" and len(inst.operands) >= 3:
                        fn, qid, actor_op = inst.operands[0].val, inst.operands[1].val, inst.operands[2]
                        if qid in self.quip_to_name and actor_op.val >= self.ramstart and "quipping" in heading.lower():
                            avail_cnt[fn] = avail_cnt.get(fn, 0) + 1
            if dispatch_cnt:
                self.quip_dispatcher_addr = max(dispatch_cnt.items(), key=lambda x: x[1])[0]
            if avail_cnt:
                self.quip_avail_addr = max(avail_cnt.items(), key=lambda x: x[1])[0]

        # Pre-populate scene_by_idx, time_ram_addr, recurring_scenes from DetectSceneChange
        self._detect_scene_change_addr: Optional[int] = None
        for s_ptr, s in getattr(self.story, "all_strings", {}).items():
            if "[Scene 'Entire Game' ends]" in s:
                idx_dsc = self.data.find(struct.pack(">I", s_ptr))
                if idx_dsc != -1:
                    for cand in range(idx_dsc, max(0, idx_dsc - 120), -1):
                        if self.data[cand] in (0xc0, 0xc1) and self.data[cand + 1 : cand + 4] == b"\x04\x02\x00":
                            try:
                                test_i = self.disassemble_routine(cand, max_instructions=40)
                            except Exception:
                                continue
                            if any(ti.name == "streamstr" and ti.operands and ti.operands[0].val == s_ptr for ti in test_i):
                                self._detect_scene_change_addr = cand
                                for ti in test_i:
                                    if ti.name == "astore" and len(ti.operands) >= 3 and ti.operands[1].kind == "const" and ti.operands[1].val == 0 and ti.operands[2].kind == "ram":
                                        rv = ti.operands[2].val
                                        if rv != self.var_score_addr and rv != self.turns_ram_addr and rv != self.deadflag_addr:
                                            self.time_ram_addr = rv
                                            self.ram_to_var[rv] = "the time of day"
                                            break
                                break
                break

        # Discover PrintTimeOfDay by finding ROM routines printing "am" and "pm" called on time_ram_addr or from rules
        for rw_t in list(getattr(self.story, "rule_routines", {}).values()):
            for ins_t in self.disassemble_routine(rw_t, max_instructions=90):
                if ins_t.name == "callfi" and len(ins_t.operands) >= 2 and ins_t.operands[0].val < self.ramstart:
                    fn_pt = ins_t.operands[0].val
                    if ins_t.operands[1].kind == "ram" and ins_t.operands[1].val == self.time_ram_addr:
                        self.print_time_of_day_addr = fn_pt
                        break
                    sub_pt = self.disassemble_routine(fn_pt, max_instructions=45)
                    pt_strs = {
                        self.story.all_strings.get(si.operands[0].val)
                        for si in sub_pt
                        if si.name == "streamstr" and si.operands and si.operands[0].kind == "const"
                    }
                    if {"am", "pm"}.issubset(pt_strs) or {" am", " pm"}.issubset(pt_strs):
                        self.print_time_of_day_addr = fn_pt
                        break
            if self.print_time_of_day_addr:
                break

        self.extract_scene_triggers()
        self._discover_kovs_and_units_glulx()

    def _discover_kovs_and_units_glulx(self) -> None:
        """Discover enum & unit KOV printer routines from PrintKindValuePair and map properties to KOVs."""
        ptod_addr = self.print_time_of_day_addr
        pkvp_insts: List[Any] = []
        if ptod_addr:
            idx_pt = self.data.find(struct.pack(">I", ptod_addr))
            while idx_pt != -1:
                for cand in range(idx_pt, max(0, idx_pt - 1500), -1):
                    if self.data[cand] in (0xc0, 0xc1) and self.data[cand + 1 : cand + 4] == b"\x04\x02\x00":
                        try:
                            ins_c = self.disassemble_routine(cand, max_instructions=320)
                        except Exception:
                            ins_c = []
                        if any(
                            i + 1 < len(ins_c)
                            and ins_c[i].name == "jne"
                            and len(ins_c[i].operands) >= 2
                            and ins_c[i].operands[1].val == 0x2a
                            and ins_c[i + 1].name == "callfi"
                            and ins_c[i + 1].operands[0].val == ptod_addr
                            for i in range(len(ins_c) - 1)
                        ):
                            pkvp_insts = ins_c
                            break
                if pkvp_insts:
                    break
                idx_pt = self.data.find(struct.pack(">I", ptod_addr), idx_pt + 1)

        # Fallback: locate PrintKindValuePair directly by consecutive jne ..., 0x2a..0x2c + callfi ..., local:4
        if not pkvp_insts:
            for pos in range(0x100, max(0x100, self.ramstart - 20)):
                if self.data[pos : pos + 2] == b"\xc1\x04" and self.data[pos + 2 : pos + 4] == b"\x02\x00":
                    ins_c = self.disassemble_routine(pos, max_instructions=320)
                    hits = sum(
                        1
                        for i in range(len(ins_c) - 1)
                        if ins_c[i].name == "jne" and len(ins_c[i].operands) >= 2 and ins_c[i].operands[1].val in (0x29, 0x2a, 0x2b)
                        and ins_c[i + 1].name == "callfi" and len(ins_c[i + 1].operands) >= 2 and ins_c[i + 1].operands[1].kind == "local"
                    )
                    if hits >= 2:
                        pkvp_insts = ins_c
                        break

        BUILTIN_SKIP = {"scene", "figure name", "sound name", "external file", "natural language", "am", "pm", " am", " pm", "true", "false"}
        cand_printers: Set[int] = set()
        for i in range(len(pkvp_insts) - 1):
            ik, ic = pkvp_insts[i], pkvp_insts[i + 1]
            if ik.name == "jne" and len(ik.operands) >= 2 and ik.operands[1].kind == "const" and ik.operands[1].val >= 47:
                if ic.name == "callfi" and len(ic.operands) >= 2 and ic.operands[0].val < self.ramstart:
                    cand_printers.add(ic.operands[0].val)

        # Inspect candidate printer routines for <illegal KOV> or numeric unit suffix
        for fn_p in sorted(cand_printers):
            sub = self.disassemble_routine(fn_p, max_instructions=70, strict_return=False)
            strs = [
                (si.name, self.story.all_strings.get(si.operands[0].val, ""))
                for si in sub
                if si.name in ("streamstr", "streamnum") and (si.name == "streamnum" or (si.operands and si.operands[0].kind == "const"))
            ]
            ill = next((s[9:-1].strip() for nm, s in strs if nm == "streamstr" and s.startswith("<illegal ") and s.endswith(">")), None)
            if ill and ill not in BUILTIN_SKIP and not ill.endswith(" condition"):
                self.kov_printer_map[fn_p] = ("enum", ill)
            elif any(nm == "streamnum" for nm, _ in strs):
                lit_strs = [s for nm, s in strs if nm == "streamstr" and s]
                if lit_strs:
                    unit_cand = lit_strs[-1].strip()
                    if unit_cand and unit_cand not in BUILTIN_SKIP and not unit_cand.startswith("<") and len(unit_cand) <= 24:
                        self.kov_unit_map[fn_p] = unit_cand

        # Also map ReadGProperty(10, obj, prop_id) -> printer calls in rules
        if self.read_gproperty_addrs and (self.kov_printer_map or self.kov_unit_map):
            for rw_g in list(getattr(self.story, "rule_routines", {}).values()):
                ins_g = self.disassemble_routine(rw_g, max_instructions=120)
                for idx_g in range(len(ins_g) - 1):
                    i0, i1 = ins_g[idx_g], ins_g[idx_g + 1]
                    if (
                        i0.name == "callfiii"
                        and i0.operands[0].val in self.read_gproperty_addrs
                        and len(i0.operands) >= 4
                        and i0.operands[1].val == 10
                        and i0.operands[3].kind == "const"
                        and i1.name == "callfi"
                        and len(i1.operands) >= 2
                    ):
                        prop_id = i0.operands[3].val
                        fn_call = i1.operands[0].val
                        raw_p = getattr(self.story, "indiv_props", {}).get(prop_id, "")
                        clean_p = re.sub(r"^p\d+_", "", raw_p).replace("_", " ").strip() if raw_p else f"property {prop_id}"
                        self.prop_id_to_name[prop_id] = clean_p
                        if fn_call in self.kov_printer_map:
                            self.prop_id_to_kov[prop_id] = self.kov_printer_map[fn_call]
                        elif fn_call in self.kov_unit_map:
                            self.prop_id_to_kov[prop_id] = ("unit", self.kov_unit_map[fn_call])

        # Also record all author-defined individual properties (p<N>_<name>) so unprinted custom props promote cleanly.
        for prop_id, raw_p in getattr(self.story, "indiv_props", {}).items():
            if prop_id not in self.prop_id_to_name and raw_p and re.match(r"^p\d+_", raw_p):
                if not any(k in raw_p for k in ("recurring", "adaptive_text", "opposite", "relation_stor")):
                    self.prop_id_to_name[prop_id] = re.sub(r"^p\d+_", "", raw_p).replace("_", " ").strip()

    def extract_scene_triggers(self) -> Tuple[List[str], List[str]]:
        """Extract scene beginning/ending trigger sentences and recurring scenes from Glulx DetectSceneChange."""
        dsc_addr = getattr(self, "_detect_scene_change_addr", None)
        if not dsc_addr:
            return [], []
        insts = self.disassemble_routine(dsc_addr, max_instructions=450)
        scene_status_addr = None
        for ins in insts[:25]:
            if ins.name == "aload" and len(ins.operands) >= 2 and ins.operands[0].kind == "const" and ins.operands[1].val == 0:
                scene_status_addr = ins.operands[0].val
                break
        if not scene_status_addr:
            return [], []

        raw_traces = []
        scene_by_idx: Dict[int, str] = {0: "Entire Game"}
        self.scene_by_idx = scene_by_idx
        blk_start_idx = 0
        for idx_i, ins in enumerate(insts):
            if ins.name == "streamstr" and ins.operands and ins.operands[0].kind == "const":
                s_tr = self.story.all_strings.get(ins.operands[0].val, "")
                if "scene change machinery is stuck" in s_tr.lower():
                    break
                parsed = _parse_scene_trace_string(s_tr)
                if parsed:
                    sc_name, act_base, outcome, has_in = parsed
                    sc_idx = None
                    for prev_i in range(blk_start_idx, idx_i):
                        pi = insts[prev_i]
                        if pi.name in ("aload", "astore") and len(pi.operands) >= 2 and pi.operands[0].kind == "const" and pi.operands[0].val == scene_status_addr and pi.operands[1].kind == "const":
                            sc_idx = pi.operands[1].val
                    sc_canon = _canonicalize_scene_name(sc_name, self.model) if sc_name != "Entire Game" else "Entire Game"
                    if sc_idx is not None and sc_canon != "Entire Game":
                        scene_by_idx[sc_idx] = sc_canon
                    raw_traces.append((idx_i, blk_start_idx, sc_idx, sc_canon, act_base, outcome, has_in))
                    blk_start_idx = idx_i + 1

        self.recurring_scenes = _extract_recurring_scenes_from_vph(self.story, scene_by_idx, is_zcode=False)

        # Locate .CScene target (jump destination near "scene change machinery is stuck")
        cscene_idx = next(
            (i for i, ins in enumerate(insts) if ins.name == "streamstr" and ins.operands and "scene change machinery" in self.story.all_strings.get(ins.operands[0].val, "").lower()),
            len(insts) - 1,
        )
        cscene_addr_min = insts[max(0, cscene_idx - 6)].addr if insts else 0
        triggers: List[str] = []
        last_parent_event: Optional[str] = None
        for idx_t, (tr_idx, blk_start, sc_idx, sc_name, act_base, outcome, has_in) in enumerate(raw_traces):
            if sc_name == "Entire Game":
                continue
            if act_base == "ends" and not outcome and idx_t + 1 < len(raw_traces):
                nxt_tr = raw_traces[idx_t + 1]
                if nxt_tr[3].lower() in (sc_name.lower(), sc_name.lower().removeprefix("the ")) and nxt_tr[5]:
                    outcome = nxt_tr[5]
                    has_in = nxt_tr[6]
            elif outcome and idx_t > 0 and raw_traces[idx_t - 1][3].lower() in (sc_name.lower(), sc_name.lower().removeprefix("the ")) and raw_traces[idx_t - 1][4] == "ends" and not raw_traces[idx_t - 1][5]:
                continue

            cond_start = blk_start
            has_set_changed = False
            for k in range(blk_start, tr_idx):
                ins_k = insts[k]
                if ins_k.name == "jump" and ins_k.operands and k + 1 < len(insts):
                    j_dest = insts[k + 1].addr + ins_k.operands[0].val - 2
                    if j_dest >= cscene_addr_min:
                        last_parent_event = None
                        cond_start = k + 1
                elif ins_k.name == "aload" and len(ins_k.operands) >= 2 and ins_k.operands[0].kind == "const" and ins_k.operands[0].val == scene_status_addr:
                    if k >= cond_start:
                        cond_start = k
                elif ins_k.name == "copy" and len(ins_k.operands) >= 2 and ins_k.operands[0].val == 1 and ins_k.operands[1].kind == "local" and ins_k.operands[1].val == 4:
                    if k >= cond_start:
                        has_set_changed = True

            verb_phrase = f"ends {'in ' if has_in else ''}{outcome}" if outcome else act_base
            if not has_set_changed and last_parent_event:
                triggers.append(f"{sc_name} {verb_phrase} when {last_parent_event}.")
                continue

            cond_clauses: List[str] = []
            k = cond_start
            while k < tr_idx:
                ik = insts[k]
                if ik.name == "bitand" and len(ik.operands) >= 2 and ik.operands[1].val == 1:
                    if k >= 1 and insts[k - 1].name == "aload" and insts[k - 1].operands[0].kind == "const":
                        if not cond_clauses:
                            cond_clauses.append("play begins")
                elif (
                    ik.name == "aload"
                    and len(ik.operands) >= 3
                    and ik.operands[0].kind == "const"
                    and self.gv_base is not None
                    and ik.operands[0].val == self.gv_base
                    and ik.operands[1].kind == "const"
                    and ik.operands[2].kind == "stack"
                ):
                    slot = ik.operands[1].val
                    gv_name = self.table_to_var.get((self.gv_base, slot), f"gvar_{slot}")
                    var_type = self.gv_var_info.get(gv_name, ("number that varies", "0"))[0]
                    k2 = k + 1
                    handled_gv = False
                    if k2 < tr_idx and insts[k2].name == "jz" and insts[k2].operands and insts[k2].operands[0].kind == "stack":
                        # Check for I6 truth-state normalization: jz -> copy 1 -> jump -> copy 0 -> jeq/jne
                        k_cmp = None
                        for ks in range(k2 + 1, min(k2 + 7, tr_idx)):
                            if (
                                insts[ks].name in ("jeq", "jne")
                                and len(insts[ks].operands) >= 2
                                and insts[ks].operands[0].kind == "stack"
                                and insts[ks].operands[1].kind == "const"
                            ):
                                k_cmp = ks
                                break
                        if k_cmp is not None:
                            cmp_true = _INVERT_CMP.get(insts[k_cmp].name[1:], "eq")
                            val = insts[k_cmp].operands[1].val
                            want_true = (cmp_true == "eq" and val != 0) or (cmp_true == "ne" and val == 0)
                            if var_type == "truth state that varies":
                                cond_clauses.append(f"{gv_name} is {'true' if want_true else 'false'}")
                            else:
                                cond_clauses.append(f"{gv_name} is {'not 0' if want_true else '0'}")
                            k = k_cmp + 1
                            handled_gv = True
                        else:
                            if var_type == "truth state that varies":
                                cond_clauses.append(f"{gv_name} is true")
                            else:
                                cond_clauses.append(f"{gv_name} is not 0")
                            k = k2 + 1
                            handled_gv = True
                    elif k2 < tr_idx and insts[k2].name == "jnz" and insts[k2].operands and insts[k2].operands[0].kind == "stack":
                        if var_type == "truth state that varies":
                            cond_clauses.append(f"{gv_name} is false")
                        else:
                            cond_clauses.append(f"{gv_name} is 0")
                        k = k2 + 1
                        handled_gv = True
                    elif (
                        k2 < tr_idx
                        and insts[k2].name in ("jlt", "jle", "jgt", "jge", "jeq", "jne")
                        and len(insts[k2].operands) >= 2
                        and insts[k2].operands[0].kind == "stack"
                        and insts[k2].operands[1].kind == "const"
                    ):
                        cmp_true = _INVERT_CMP.get(insts[k2].name[1:], "eq")
                        val = insts[k2].operands[1].val
                        if var_type == "truth state that varies" and cmp_true in ("eq", "ne") and val in (0, 1):
                            want_true = (cmp_true == "eq" and val == 1) or (cmp_true == "ne" and val == 0)
                            cond_clauses.append(f"{gv_name} is {'true' if want_true else 'false'}")
                        else:
                            cond_clauses.append(_format_i7_cond(gv_name, cmp_true, val))
                        k = k2 + 1
                        handled_gv = True
                    if handled_gv:
                        continue
                elif ik.name in ("jlt", "jle", "jgt", "jge", "jeq", "jne") and len(ik.operands) >= 2:
                    op0, op1 = ik.operands[0], ik.operands[1]
                    if (
                        op0.kind == "stack"
                        and k >= 1
                        and insts[k - 1].name == "callfii"
                        and len(insts[k - 1].operands) >= 4
                        and insts[k - 1].operands[2].kind == "const"
                        and insts[k - 1].operands[2].val == 1
                    ):
                        self.scene_utility_addr = insts[k - 1].operands[0].val
                        sc_1b = insts[k - 1].operands[1].val
                        s_ref = scene_by_idx.get(sc_1b - 1, sc_name)
                        mins = op1.val
                        cmp_true = _INVERT_CMP.get(ik.name[1:], "eq")
                        unit = "minute" if mins == 1 else "minutes"
                        if cmp_true == "eq":
                            cond_clauses.append(f"the time since {s_ref} began is {mins} {unit}")
                        else:
                            cond_clauses.append(_format_i7_cond(f"the time since {s_ref} began", cmp_true, f"{mins} {unit}"))
                    elif op0.kind == "ram" and op1.kind == "const":
                        v_nm = None
                        if op0.val == self.turns_ram_addr:
                            v_nm = "the turn count"
                        elif op0.val == self.var_score_addr:
                            v_nm = "the score"
                        elif op0.val == self.time_ram_addr:
                            v_nm = "the time of day"
                        if v_nm:
                            cmp_true = _INVERT_CMP.get(ik.name[1:], "ge")
                            cond_clauses.append(_format_i7_cond(v_nm, cmp_true, op1.val))
                k += 1

            if cond_clauses:
                triggers.append(f"{sc_name} {verb_phrase} when {' and '.join(cond_clauses)}.")
                last_parent_event = f"{sc_name} {verb_phrase}"

        return triggers, []

    def _discover_actions_and_try_action(self) -> None:
        """Empirically discover action IDs, arities, prepositions, and the TryAction routine address."""
        from uninform.model import STANDARD_ACTIONS

        ACTION_PREPS = "(?:to|at|with|for|about|on|upon|in|into|under|inside|from|off)"

        # 1. First pass: find self.action_var_addr by consensus across rule routines
        ram_counts: Dict[int, int] = {}
        for pos, heading in getattr(self.story, "rule_strings", []):
            if not heading.startswith(("Before", "Instead", "After", "Check", "Carry out", "Report")):
                continue
            addr = self._find_rule_routine_by_name(heading)
            if addr:
                insts = self.disassemble_routine(addr, max_instructions=6)
                for inst in insts:
                    if inst.name in ("jeq", "jne") and len(inst.operands) >= 2:
                        if inst.operands[0].kind == "ram" and inst.operands[1].kind == "const" and 0 <= inst.operands[1].val < 2000:
                            ram_counts[inst.operands[0].val] = ram_counts.get(inst.operands[0].val, 0) + 1
                            break

        if ram_counts:
            self.action_var_addr, _ = max(ram_counts.items(), key=lambda x: x[1])
        if getattr(self, "var_actor_addr", None):
            self.ram_to_var[self.var_actor_addr] = "the person asked"

        # Standard Inform 6 / Inform 7 action names mapping
        STANDARD_I6_ACTIONS = {
            "Go": ("going", "one thing", None),
            "Take": ("taking", "one thing", None),
            "Drop": ("dropping", "one thing", None),
            "Look": ("looking", "nothing", None),
            "Examine": ("examining", "one thing", None),
            "Inv": ("taking inventory", "nothing", None),
            "Wait": ("waiting", "nothing", None),
            "Eat": ("eating", "one thing", None),
            "Enter": ("entering", "one thing", None),
            "Exit": ("exiting", "nothing", None),
            "GetOff": ("getting off", "one thing", None),
            "Open": ("opening", "one thing", None),
            "Close": ("closing", "one thing", None),
            "Wear": ("wearing", "one thing", None),
            "Disrobe": ("taking off", "one thing", None),
            "Give": ("giving it to", "two things", "to"),
            "Show": ("showing it to", "two things", "to"),
            "PutOn": ("putting it on", "two things", "on"),
            "Insert": ("inserting it into", "two things", "into"),
            "Lock": ("locking it with", "two things", "with"),
            "Unlock": ("unlocking it with", "two things", "with"),
            "SwitchOn": ("switching on", "one thing", None),
            "SwitchOff": ("switching off", "one thing", None),
            "Touch": ("touching", "one thing", None),
            "Kiss": ("kissing", "one thing", None),
            "Attack": ("attacking", "one thing", None),
            "ThrowAt": ("throwing it at", "two things", "at"),
            "Smell": ("smelling", "one thing", None),
            "Listen": ("listening to", "one thing", "to"),
            "Drink": ("drinking", "one thing", None),
            "Pull": ("pulling", "one thing", None),
            "Push": ("pushing", "one thing", None),
            "Turn": ("turning", "one thing", None),
            "Search": ("searching", "one thing", None),
            "Consult": ("consulting it about", "two things", "about"),
            "Answer": ("answering it that", "two things", "that"),
            "Ask": ("asking it about", "two things", "about"),
            "Tell": ("telling it about", "two things", "about"),
            "AskFor": ("asking it for", "two things", "for"),
            "LookUnder": ("looking under", "one thing", "under"),
            "WakeOther": ("waking", "one thing", None),
            "Jump": ("jumping", "nothing", None),
            "Climb": ("climbing", "one thing", None),
            "Wave": ("waving", "one thing", None),
            "Tie": ("tying it to", "two things", "to"),
            "Rub": ("rubbing", "one thing", None),
            "Squeeze": ("squeezing", "one thing", None),
            "Swing": ("swinging", "one thing", None),
            "Blow": ("blowing", "one thing", None),
        }
        for act_id, act_raw in enumerate(getattr(self.story, "action_names", [])):
            if act_raw in STANDARD_I6_ACTIONS:
                aname, arity, prep = STANDARD_I6_ACTIONS[act_raw]
                self.action_names[act_id] = aname
                self.action_arities[act_id] = arity
                if prep:
                    self.action_prepositions[act_id] = prep
            elif act_raw.startswith("A") and "_" in act_raw:
                parts = act_raw.split("_", 1)
                aname = parts[1].replace("_", " ").lower()
                self.action_names[act_id] = aname
                known_arity = None
                if self.model and hasattr(self.model, "custom_actions"):
                    for ca, ar in self.model.custom_actions:
                        if ca.lower() == aname:
                            known_arity = ar
                            break
                if known_arity:
                    self.action_arities[act_id] = known_arity
                    if known_arity in ("two things", "one topic and one thing") and " it " in aname:
                        verb, prep = aname.split(" it ", 1)
                        self.action_prepositions[act_id] = prep.strip()
                else:
                    ONE_THING_PREP_ACTIONS = {
                        "talking to", "listening to", "pointing at", "looking at", "waving to", "swearing at",
                        "waiting for", "sleeping in", "jumping on", "pointing to", "reaching into"
                    }
                    if aname in ONE_THING_PREP_ACTIONS:
                        self.action_arities[act_id] = "one thing"
                    else:
                        for prep in ("to", "at", "with", "for", "about", "on", "into", "under", "from"):
                            if f" it {prep}" in aname or aname.endswith(" " + prep):
                                self.action_prepositions[act_id] = prep
                                self.action_arities[act_id] = "two things"
                                break

        # 2. Build prioritized candidate action definitions: (action_name, arity, preposition)
        action_candidates: List[Tuple[str, str, Optional[str]]] = []

        # Custom actions from model
        if self.model and hasattr(self.model, "custom_actions"):
            for act, arity in self.model.custom_actions:
                prep = None
                if arity in ("two things", "one topic and one thing") and " it " in act:
                    prep = act.split(" it ", 1)[1].strip()
                action_candidates.append((act.lower(), arity, prep))

        # Standard two-noun actions
        for act, prep in [
            ("inserting it into", "into"), ("putting it on", "on"),
            ("locking it with", "with"), ("unlocking it with", "with"),
            ("giving it to", "to"), ("showing it to", "to"),
            ("throwing it at", "at"), ("tying it to", "to"),
            ("pushing it to", "to"), ("asking it about", "about"),
            ("telling it about", "about"), ("consulting it about", "about"),
            ("answering it that", "that")
        ]:
            if not any(c[0] == act for c in action_candidates):
                action_candidates.append((act, "two things", prep))

        # Standard zero-arg actions
        for act in ZERO_ARG_ACTIONS:
            low = act.lower()
            if not any(c[0] == low for c in action_candidates):
                action_candidates.append((low, "nothing", None))

        # Standard one-arg actions
        for act in STANDARD_ACTIONS:
            low = act.lower()
            if not any(c[0] == low for c in action_candidates):
                action_candidates.append((low, "one thing", None))

        # Sort candidate definitions by length descending to match most specific action names first
        action_candidates.sort(key=lambda c: len(c[0]), reverse=True)

        # 3. Match rule headings against action candidates and discover action IDs
        for pos, heading in getattr(self.story, "rule_strings", []):
            if not heading.startswith(("Before", "Instead", "After", "Check", "Carry out", "Report")):
                continue
            h_clean = re.sub(r"^(?:Before|Instead of|After|Check|Carry out|Report)\s+(?:trying\s+)?", "", heading, flags=re.I).strip()
            h_lower = h_clean.lower()
            matched_act = None
            matched_arity = None
            matched_prep = None

            for act_name, arity, prep in action_candidates:
                if arity in ("two things", "one topic and one thing") and " it " in act_name:
                    verb, p = act_name.split(" it ", 1)
                    if (h_lower == verb or h_lower.startswith(verb + " ")) and f" {p} " in h_lower:
                        matched_act = act_name
                        matched_arity = arity
                        matched_prep = prep
                        break
                else:
                    if h_lower == act_name or h_lower.startswith(act_name + " ") or h_lower.startswith(act_name + ":") or h_lower.startswith(act_name + ","):
                        matched_act = act_name
                        matched_arity = arity
                        matched_prep = prep
                        break

            if not matched_act:
                m = re.search(rf"\b([a-zA-Z0-9_\-]+ing(?:\s+{ACTION_PREPS})?)\b", h_clean, re.I)
                if m:
                    matched_act = m.group(1).lower()

            if matched_act and self.action_var_addr:
                addr = self._find_rule_routine_by_name(heading)
                if addr:
                    insts = self.disassemble_routine(addr, max_instructions=6)
                    for inst in insts:
                        if inst.name in ("jeq", "jne") and len(inst.operands) >= 2:
                            if inst.operands[0].kind == "ram" and inst.operands[0].val == self.action_var_addr:
                                if inst.operands[1].kind == "const" and 0 <= inst.operands[1].val < 2000:
                                    act_id = inst.operands[1].val
                                    if act_id not in self.action_names:
                                        self.action_names[act_id] = matched_act
                                        if matched_prep:
                                            self.action_prepositions[act_id] = matched_prep
                                        if matched_arity:
                                            self.action_arities[act_id] = matched_arity
                                    break

        # 3b. Discover heap/table/list/text/snippet runtime routines from user rule callees
        self._discover_heap_table_text_routines()
        self.carry_out_activity_addr: int = 0
        self.custom_activities: Dict[int, str] = {}
        self.activity_rulebook_ids: Set[int] = set()
        self.follow_rulebook_addr: int = 0
        self.rb_to_rule_addr: int = 0
        self.rulebooks_array_addr: int = 0
        self.discovered_custom_rulebooks: Dict[int, Tuple[str, List[Tuple[int, str]]]] = {}
        self.particular_possession_ram: int = 0
        self.story_tense_ram: int = 0
        self.story_viewpoint_ram: int = 0
        self.prior_named_rams: Set[int] = set()
        self.regarding_single_obj_addr: int = 0
        self.pn_to_vp_addr: int = 0
        self.pronoun_say_addrs: Dict[int, str] = {}
        self.conjugate_verb_addrs: Dict[int, str] = {}
        self.rulebook_succeeds_addr: int = 0
        self.rulebook_fails_addr: int = 0
        self._discover_activity_rulebook_prose_routines()
        self._discover_batch11_routines()

        # 4. Discover TryAction routine by finding the most frequently called 5-arg routine across rules
        _non_try_g = {
            a for a in (
                self.text_replace_re_addr, self.list_insert_addr, self.table_lookup_addr,
                self.exists_table_lookup_corr_addr, self.text_blob_access_addr,
            ) if a
        }
        call5_counts: Dict[int, int] = {}
        for pos, heading in getattr(self.story, "rule_strings", []):
            addr = self._find_rule_routine_by_name(heading)
            if addr:
                addr = self._unwrap_kernel_routine(addr)
                insts = self.disassemble_routine(addr, max_instructions=50)
                for inst in insts:
                    if inst.name == "call" and len(inst.operands) >= 2 and inst.operands[1].val == 5:
                        fn = inst.operands[0].val
                        if fn not in _non_try_g:
                            call5_counts[fn] = call5_counts.get(fn, 0) + 1

        if call5_counts:
            top_fn, count = max(call5_counts.items(), key=lambda x: x[1])
            if count >= 1:
                self.try_action_addr = top_fn

    def resolve_string_block(self, addr: int) -> Optional[str]:
        """Resolve an Inform 7 Glulx TEXT_TY string block in RAM to its underlying string."""
        if self.ramstart <= addr < len(self.data) - 8:
            tag, sp = struct.unpack(">II", self.data[addr:addr+8])
            if tag in (0x23, 0x24, 0x60, 0x61) and sp in self.story.all_strings:
                return self.story.all_strings[sp]
        return None

    def _unwrap_kernel_routine(self, addr: int) -> int:
        """Unwrap Inform 7 StackFrameCreate / BlkValueCreateOnStack / KERNEL_k wrapper routines."""
        ins = self.disassemble_routine(addr, max_instructions=25)
        if len(ins) >= 4 and ins[0].name == "copy" and ins[-2].name == "copy" and ins[-1].name == "return":
            if ins[0].operands and ins[0].operands[0].kind == "ram":
                for i in ins:
                    if i.name == "callf" and len(i.operands) >= 2 and i.operands[0].kind == "const" and i.operands[1].kind == "local":
                        if 0x24 <= i.operands[0].val < self.ramstart:
                            self.i7sframe_ram = ins[0].operands[0].val
                            return i.operands[0].val
        return addr

    def _discover_heap_table_text_routines(self) -> None:
        """Discover standard I7 table, list, text/regex, and snippet routines on Glulx via structural fingerprints."""
        callees: Set[int] = set()
        for a in getattr(self.story, "rule_routines", {}).values():
            ua = self._unwrap_kernel_routine(a)
            for ins in self.disassemble_routine(ua, max_instructions=150, strict_return=False):
                if ins.name in ("call", "callf", "callfi", "callfii", "callfiii") and ins.operands and ins.operands[0].kind == "const":
                    t = ins.operands[0].val
                    if 0x24 <= t < self.ramstart:
                        callees.add(t)

        # Pass 1: string-anchored and primary structural routines
        ins_cache: Dict[int, List[Any]] = {}
        for addr in sorted(callees):
            ins = self.disassemble_routine(addr, max_instructions=65, strict_return=False)
            ins_cache[addr] = ins
            strs = [
                self.story.all_strings[o.val]
                for i in ins for o in i.operands
                if o.kind == "const" and o.val in self.story.all_strings
            ]
            if any("After moving blanks to back:" in s or "Final state:" in s for s in strs):
                self.table_sort_addr = addr
            elif any("copy to null value" in s for s in strs):
                self.blk_value_copy_addr = addr
            elif any("Couldn't add at entry " in s for s in strs):
                self.list_insert_addr = addr
            elif any("Couldn't remove: the value " in s for s in strs):
                self.list_remove_value_addr = addr
            elif any("Couldn't read from entry " in s for s in strs):
                self.list_get_item_addr = addr
            elif any(" unallocated! ***" in s for s in strs):
                self.text_re_get_match_var_addr = addr

        # Pass 2: structural fingerprints for non-string routines
        for addr, ins in ins_cache.items():
            if addr in (
                self.table_sort_addr, self.blk_value_copy_addr,
                self.list_insert_addr, self.list_remove_value_addr,
                self.list_get_item_addr, self.text_re_get_match_var_addr,
            ):
                continue
            names = [i.name for i in ins]
            has_div100_l0 = any(
                i.name == "div" and len(i.operands) >= 2 and i.operands[0].kind == "local" and i.operands[0].val == 0
                and i.operands[1].kind == "const" and i.operands[1].val == 100
                for i in ins[:10]
            )
            has_div100_l1 = any(
                i.name == "div" and len(i.operands) >= 2 and i.operands[0].kind == "local" and i.operands[0].val == 4
                and i.operands[1].kind == "const" and i.operands[1].val == 100
                for i in ins[:10]
            )
            has_rtp_40 = any(i.name == "callfiii" and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val == 40 for i in ins[:25])
            has_rtp_41 = any(i.name == "callfiii" and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val == 41 for i in ins[:25])
            has_rtp_24 = any(i.name == "callfi" and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val == 24 for i in ins[:10])
            has_rtp_25 = any(i.name == "callfii" and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val == 25 for i in ins[:20])
            has_rtp_65 = any(i.name == "callfi" and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val == 65 for i in ins[:10])
            has_const_120 = any(o.kind == "const" and o.val == 120 for i in ins for o in i.operands)

            # Snippets
            if has_div100_l1 and (has_rtp_41 or len(ins) >= 15):
                self.snippet_includes_addr = addr
                continue
            if has_div100_l0 and (has_rtp_40 or has_const_120):
                self.splice_snippet_addr = addr
                # Extract players_command_ram from the final add 100, ... -> ram store
                full_sp = self.disassemble_routine(addr, max_instructions=120, strict_return=False)
                for k_i in range(len(full_sp) - 1, -1, -1):
                    ik = full_sp[k_i]
                    if ik.name == "add" and len(ik.operands) >= 3 and ik.operands[0].kind == "const" and ik.operands[0].val == 100 and ik.operands[2].kind == "ram":
                        self.players_command_ram = ik.operands[2].val
                        break
                    if ik.name == "add" and len(ik.operands) >= 3 and ik.operands[1].kind == "const" and ik.operands[1].val == 100 and ik.operands[2].kind == "ram":
                        self.players_command_ram = ik.operands[2].val
                        break
                continue
            if has_div100_l0 and len(ins) <= 16 and any(i.name == "callfii" and i.operands and i.operands[0].kind == "local" for i in ins):
                self.snippet_matches_addr = addr
                continue

            # Table routines
            if len(ins) <= 8 and any(i.name == "sub" and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val == 2 for i in ins) and any(i.name in ("aload", "callfii") and len(i.operands) >= 3 and i.operands[-2].kind == "const" and i.operands[-2].val == 1 for i in ins[:2]):
                self.table_rows_addr = addr
                continue
            if has_rtp_65 and any(i.name == "jlt" and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val == 100 for i in ins[:12]):
                if not self.table_lookup_addr:
                    self.table_lookup_addr = addr
                continue
            if any(i.name == "jlt" and len(i.operands) >= 2 and i.operands[0].kind == "local" and i.operands[0].val == 4 and i.operands[1].kind == "const" and i.operands[1].val == 100 for i in ins[:6]) and any(i.name == "jlt" and len(i.operands) >= 2 and i.operands[0].kind == "local" and i.operands[0].val == 8 and i.operands[1].kind == "const" and i.operands[1].val == 100 for i in ins[:10]) and any(i.name == "mul" for i in ins[:12]):
                self.exists_table_lookup_corr_addr = addr
                continue
            if len(ins) <= 16 and any(o.kind == "const" and o.val in (-0x215231ef, 0xdeadce11) for i in ins for o in i.operands) and any(i.name == "return" and i.operands and i.operands[0].val == 1 for i in ins[-3:]):
                self.table_row_is_blank_addr = addr
                continue
            if has_rtp_24 and len(ins) <= 16:
                self.table_blank_out_row_addr = addr
                continue
            if has_rtp_25 and len(ins) <= 16 and "random" not in names:
                self.table_blank_row_addr = addr
                continue

            # List routines
            if len(ins) <= 10 and any(i.name in ("jeq", "jne") and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val == 34 for i in ins):
                self.list_get_length_addr = addr
                continue
            if "random" in names and any(i.name in ("jeq", "jne") and len(i.operands) >= 2 and i.operands[0].kind == "local" and i.operands[0].val == 4 and i.operands[1].kind == "const" and i.operands[1].val == 2 for i in ins[:10]):
                self.list_sort_addr = addr
                continue

            # Text / Regex routines
            if any(i.name == "call" and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val == 6 for i in ins) and any(i.name in ("jeq", "jne") and len(i.operands) >= 2 and i.operands[0].kind == "local" and i.operands[0].val == 12 and i.operands[1].kind == "const" and i.operands[1].val in (0, 1) for i in ins[:6]):
                self.text_replace_re_addr = addr
                continue
            if any(i.name == "call" and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val == 5 for i in ins) and any(i.name in ("jeq", "jne") and len(i.operands) >= 2 and i.operands[0].kind == "local" and i.operands[0].val == 4 and i.operands[1].kind == "const" and i.operands[1].val == 1 for i in ins[:8]):
                self.text_blob_access_addr = addr
                continue
            if len(ins) <= 15 and any(i.name in ("jeq", "jne") and len(i.operands) >= 2 and i.operands[0].kind == "local" and i.operands[0].val == 12 and i.operands[1].kind == "const" and i.operands[1].val == 1 for i in ins[:8]) and any(i.name == "return" and i.operands and i.operands[0].kind == "local" and i.operands[0].val == 0 for i in ins[-3:]):
                self.text_get_blob_addr = addr
                continue
            if any(i.name in ("jlt", "jge") and len(i.operands) >= 2 and i.operands[0].kind == "local" and i.operands[0].val == 8 and i.operands[1].kind == "const" and i.operands[1].val == 2 for i in ins) and any(i.name == "jeq" and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val in (46, 33, 63, 32) for i in ins):
                self.text_to_case_addr = addr
                continue

    def _get_action_preposition(self, act_name: str) -> str:
        act = act_name.lower().split()[0]
        if self.model and hasattr(self.model, "custom_actions"):
            for ca, arity in self.model.custom_actions:
                if arity in ("two things", "one topic and one thing") and " it " in ca:
                    v, p = ca.split(" it ", 1)
                    if v.lower() == act:
                        return p.strip()
        if act in ("asking", "telling", "consulting"):
            return "about"
        if act in ("inserting",):
            return "into"
        if act in ("putting",):
            return "on"
        if act in ("locking", "unlocking"):
            return "with"
        if act in ("throwing",):
            return "at"
        if act in ("giving", "showing", "tying", "pushing"):
            return "to"
        return "to"

    def _discover_yes_or_no(self) -> Optional[int]:
        """Find YesOrNo routine by locating the unique routine comparing 'yes' and 'no' dictionary words."""
        yes_pos = self.data.find(b"\x60yes\x00")
        no_pos = self.data.find(b"\x60no\x00")
        if yes_pos == -1 or no_pos == -1:
            return None

        pat_yes = struct.pack(">I", yes_pos)
        pat_no = struct.pack(">I", no_pos)

        pos = 0
        while True:
            pos = self.data.find(pat_yes, pos)
            if pos == -1 or pos >= self.ramstart:
                break
            sub = self.data[max(0, pos-60):min(len(self.data), pos+60)]
            if pat_no in sub:
                for b in range(1, 200):
                    if pos - b >= 0 and self.data[pos-b] in (0xc0, 0xc1):
                        return pos - b
            pos += 1
        return None

    def _find_rule_routine_by_name(self, rule_name: str) -> Optional[int]:
        """Find the code address of a named rule via PrintRule string reference."""
        # 1. Check pre-extracted rule_routines dict first
        if hasattr(self.story, "rule_routines") and self.story.rule_routines:
            if rule_name in self.story.rule_routines:
                return self.story.rule_routines[rule_name]
            clean_name = re.sub(r"\b(Before|Instead of|After|Check|Carry out|Report)\s+trying\s+", r"\1 ", rule_name, flags=re.I)
            if clean_name in self.story.rule_routines:
                return self.story.rule_routines[clean_name]
            trying_name = re.sub(r"\b(Before|Instead of|After|Check|Carry out|Report)\s+", r"\1 trying ", rule_name, flags=re.I)
            if trying_name in self.story.rule_routines:
                return self.story.rule_routines[trying_name]

        # 2. String search with normalization fallback
        target_norm = re.sub(r"\b(Before|Instead of|After|Check|Carry out|Report)\s+trying\s+", r"\1 ", rule_name, flags=re.I).strip().lower()
        matched_str_addrs: List[int] = []
        for a, s in self.story.all_strings.items():
            if s == rule_name:
                matched_str_addrs = [a]
                break
            s_norm = re.sub(r"\b(Before|Instead of|After|Check|Carry out|Report)\s+trying\s+", r"\1 ", s, flags=re.I).strip().lower()
            if s_norm == target_norm:
                matched_str_addrs.append(a)

        for str_addr in matched_str_addrs:
            pat = struct.pack(">I", str_addr)
            target = b"\x72\x03" + pat
            pos = 0
            while True:
                pos = self.data.find(target, pos)
                if pos == -1:
                    break
                for b in range(1, 25):
                    if pos - b >= 0:
                        cw = struct.unpack(">I", self.data[pos-b:pos-b+4])[0]
                        if 0x1000 <= cw < self.ramstart and self.data[cw] in (0xc0, 0xc1):
                            return cw
                pos += 1
        return None

    def _discover_batch11_routines(self) -> None:
        """Discover Batch 11 VM lifecycle, status-line, Glk style, and screen-I/O routines on Glulx."""
        self.use_undo_prevention: bool = False
        self._glk_dispatch_cache: Dict[int, bool] = {}
        self._vm_clear_cache: Dict[int, bool] = {}
        self._wait_key_cache: Dict[int, bool] = {}
        self._vm_picture_cache: Dict[int, bool] = {}
        self._display_figure_cache: Dict[int, bool] = {}
        self._vm_sound_cache: Dict[int, bool] = {}

        # 1. Status line & location RAM globals (fixed 6M62 layout relative to deadflag_addr)
        df = getattr(self, "deadflag_addr", None)
        if df:
            self.ram_to_var.setdefault(df + 0x28, "the left hand status line")
            self.ram_to_var.setdefault(df + 0x2C, "the right hand status line")
            self.ram_to_var.setdefault(df + 0x34, "location")
            self.location_addr = df + 0x34

        # 2. Detect `Use undo prevention.` via immediately undo rule -> Perform_Undo
        for r_addr, r_name in getattr(self.story, "rule_addr_to_name", {}).items():
            if r_name.strip().lower() == "immediately undo rule":
                insts = self.disassemble_routine(r_addr, max_instructions=10)
                for ins in insts:
                    if ins.name == "callf" and ins.operands and ins.operands[0].kind == "const":
                        pu_addr = ins.operands[0].val
                        if 0x100 <= pu_addr < self.ramstart:
                            pu_insts = self.disassemble_routine(pu_addr, max_instructions=8)
                            if (
                                pu_insts
                                and len(pu_insts) <= 4
                                and pu_insts[0].name == "callfi"
                                and len(pu_insts[0].operands) >= 2
                                and pu_insts[0].operands[1].kind == "const"
                                and pu_insts[0].operands[1].val == 0x41
                            ):
                                self.use_undo_prevention = True
                        break
                break

    def is_glk_dispatch_fn(self, addr: int) -> bool:
        if addr in self._glk_dispatch_cache:
            return self._glk_dispatch_cache[addr]
        ok = False
        if 0x100 <= addr < self.ramstart:
            ins = self.disassemble_routine(addr, max_instructions=8)
            if ins and len(ins) <= 7 and any(i.name == "glk" for i in ins):
                ok = True
        self._glk_dispatch_cache[addr] = ok
        return ok

    def is_vm_clear_screen_fn(self, addr: int) -> bool:
        if addr in self._vm_clear_cache:
            return self._vm_clear_cache[addr]
        ok = False
        if 0x100 <= addr < self.ramstart:
            ins = self.disassemble_routine(addr, max_instructions=20)
            for i in ins:
                if i.name == "callfi" and i.operands and i.operands[0].kind == "const":
                    sub_a = i.operands[0].val
                    if 0x100 <= sub_a < self.ramstart:
                        sub_i = self.disassemble_routine(sub_a, max_instructions=6)
                        if any(si.name == "glk" and si.operands and si.operands[0].kind == "const" and si.operands[0].val == 0x2A for si in sub_i):
                            ok = True
                            break
        self._vm_clear_cache[addr] = ok
        return ok

    def is_wait_for_any_key_fn(self, addr: int) -> bool:
        if addr in self._wait_key_cache:
            return self._wait_key_cache[addr]
        ok = False
        if 0x100 <= addr < self.ramstart:
            ins = self.disassemble_routine(addr, max_instructions=16)
            if ins and len(ins) <= 14 and ins[0].name == "callf" and any(
                i.name in ("jeq", "jne") and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val in (-4, -5, -10, -11, -12, -13, 0xFFFFFFFC, 0xFFFFFFFB, 0xFFFFFFF6)
                for i in ins
            ):
                ok = True
        self._wait_key_cache[addr] = ok
        return ok

    def is_vm_picture_fn(self, addr: int) -> bool:
        if addr in self._vm_picture_cache:
            return self._vm_picture_cache[addr]
        ok = False
        if 0x100 <= addr < self.ramstart:
            ins = self.disassemble_routine(addr, max_instructions=60, strict_return=False)
            for i in ins:
                if i.name == "glk" and i.operands and i.operands[0].kind == "const" and i.operands[0].val in (0x00E1, 0x00E2):
                    ok = True
                    break
                if i.name == "copy" and len(i.operands) >= 2 and i.operands[0].kind == "const" and i.operands[0].val in (0x00E1, 0x00E2):
                    ok = True
                    break
                if i.name == "streamstr" and i.operands and i.operands[0].kind == "const":
                    if "[Picture number " in self.story.all_strings.get(i.operands[0].val, ""):
                        ok = True
                        break
                if i.name in ("callfii", "callfiii", "callfi", "call") and i.operands and i.operands[0].kind == "const":
                    if self.is_glk_dispatch_fn(i.operands[0].val) and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val in (0x00E1, 0x00E2):
                        ok = True
                        break
        self._vm_picture_cache[addr] = ok
        return ok

    def is_display_figure_fn(self, addr: int) -> bool:
        if addr in self._display_figure_cache:
            return self._display_figure_cache[addr]
        ok = False
        if 0x100 <= addr < self.ramstart:
            if self.is_vm_picture_fn(addr):
                ok = True
            else:
                ins = self.disassemble_routine(addr, max_instructions=100, strict_return=False)
                for i in ins:
                    if i.name in ("callfi", "callfii", "call") and i.operands and i.operands[0].kind == "const":
                        if self.is_vm_picture_fn(i.operands[0].val):
                            ok = True
                            break
        self._display_figure_cache[addr] = ok
        return ok

    def is_array_load_veneer_fn(self, addr: int) -> bool:
        cache = getattr(self, "_arr_load_veneer_cache", None)
        if cache is None:
            cache = {}
            self._arr_load_veneer_cache = cache
        if addr in cache:
            return cache[addr]
        ok = False
        if 0x100 <= addr < self.ramstart:
            ins = self.disassemble_routine(addr, max_instructions=18)
            if ins and any(i.name == "aload" for i in ins) and not any(i.name in ("astore", "streamstr") for i in ins):
                ok = True
        cache[addr] = ok
        return ok

    def is_vm_sound_effect_fn(self, addr: int) -> bool:
        if addr in self._vm_sound_cache:
            return self._vm_sound_cache[addr]
        ok = False
        if 0x100 <= addr < self.ramstart:
            ins = self.disassemble_routine(addr, max_instructions=60, strict_return=False)
            for i in ins:
                if i.name == "glk" and i.operands and i.operands[0].kind == "const" and i.operands[0].val in (0x00F8, 0x00F9):
                    ok = True
                    break
                if i.name == "copy" and len(i.operands) >= 2 and i.operands[0].kind == "const" and i.operands[0].val in (0x00F8, 0x00F9):
                    ok = True
                    break
                if i.name == "streamstr" and i.operands and i.operands[0].kind == "const":
                    if "[Sound effect number " in self.story.all_strings.get(i.operands[0].val, ""):
                        ok = True
                        break
                if i.name in ("callfii", "callfiii", "callfi", "call") and i.operands and i.operands[0].kind == "const":
                    if self.is_glk_dispatch_fn(i.operands[0].val) and len(i.operands) >= 2 and i.operands[1].kind == "const" and i.operands[1].val in (0x00F8, 0x00F9):
                        ok = True
                        break
        self._vm_sound_cache[addr] = ok
        return ok

    def _discover_activity_rulebook_prose_routines(self) -> None:
        """Discover custom activities, custom rulebooks, particular_possession, and adaptive prose routines on Glulx."""
        # 1. Custom activities via Activity_before_rulebooks (29, 32, 35, 38, 41, 44, 47, 50, ...)
        pat = struct.pack(">8I", 29, 32, 35, 38, 41, 44, 47, 50)
        ab_pos = self.data.find(pat)
        act_ids_found: List[int] = []
        if ab_pos != -1:
            for idx in range(34, 96):
                off = ab_pos + idx * 4
                if off + 4 > len(self.data):
                    break
                rb_b = struct.unpack(">I", self.data[off:off + 4])[0]
                if rb_b == 0xFFFFFFFF or rb_b == 0 or rb_b > 10000:
                    break
                act_ids_found.append(idx)
                self.activity_rulebook_ids.update({rb_b, rb_b + 1, rb_b + 2})

        # Match custom activity names from rule_routines ("Before <act>", "For <act>", "After <act>")
        act_rule_names: List[str] = []
        for h in getattr(self.story, "rule_routines", {}):
            m_for = re.match(r"^For\s+([a-z][a-z0-9 _-]+)$", h)
            if m_for:
                cand = m_for.group(1).strip().lower()
                if not any(cand.startswith(p) for p in ("printing ", "writing ", "listing ", "deciding ", "clarifying ", "asking ", "supplying ", "reading ", "constructing ", "amusing ", "starting ", "ending ", "choosing ", "grouping ")):
                    if cand not in act_rule_names:
                        act_rule_names.append(cand)
        for i_a, aid in enumerate(act_ids_found):
            self.custom_activities[aid] = act_rule_names[i_a] if i_a < len(act_rule_names) else f"activity_{aid}"

        # 2. Scan rule_routines for CarryOutActivity, FollowRulebook, RULEBOOK_TY_to_RULE_TY,
        #    particular_possession, RegardingSingleObject, PNToVP, Pronoun routines, ConjugateVerb_*
        all_rule_ins: Dict[str, List[GlulxInstruction]] = {}
        callees: Set[int] = set()
        for h, a in getattr(self.story, "rule_routines", {}).items():
            ua = self._unwrap_kernel_routine(a)
            ins_list = self.disassemble_routine(ua, max_instructions=150, strict_return=False)
            all_rule_ins[h] = ins_list
            for ins in ins_list:
                if ins.name in ("callf", "callfi", "callfii", "callfiii", "call") and ins.operands and ins.operands[0].mode in (1, 2, 3):
                    t = ins.operands[0].val
                    if 0x24 <= t < self.ramstart:
                        callees.add(t)

            # particular_possession from "Rule for deciding the concealed possessions"
            if h.lower().startswith("rule for deciding the concealed possessions"):
                for idx_i, ins in enumerate(ins_list):
                    if ins.name in ("jne", "jeq") and len(ins.operands) >= 2 and ins.operands[0].mode in (13, 14, 15):
                        if idx_i + 1 < len(ins_list) and ins_list[idx_i + 1].name == "return" and ins_list[idx_i + 1].operands and ins_list[idx_i + 1].operands[0].val == 1:
                            self.particular_possession_ram = ins.operands[0].val
                            break

        if not self.particular_possession_ram and getattr(self, "players_command_ram", 0):
            self.particular_possession_ram = self.players_command_ram + 16

        # Classify callees
        for addr in callees:
            sub = self.disassemble_routine(addr, max_instructions=90, strict_return=False)
            if not sub:
                continue
            # FollowRulebook: prints "I7 arrays corrupted"
            strs: Set[str] = set()
            first_str: Optional[str] = None
            for s_ins in sub:
                if s_ins.name == "streamstr" and s_ins.operands and s_ins.operands[0].mode in (1, 2, 3):
                    sv = self.story.all_strings.get(s_ins.operands[0].val, "")
                    if sv:
                        strs.add(sv)
                        if first_str is None:
                            first_str = sv
            if any("I7 arrays corrupted" in sv for sv in strs):
                self.follow_rulebook_addr = addr
                # Extract rulebooks_array from FollowRulebook bytes: aload [const4, local0, local]
                chunk = self.data[addr:min(len(self.data), addr + 450)]
                for ci in range(len(chunk) - 8):
                    if chunk[ci] == 0x48 and (chunk[ci + 1] & 0x0F) == 3 and (chunk[ci + 1] >> 4) == 9 and chunk[ci + 7] == 0:
                        cand = struct.unpack(">I", chunk[ci + 3:ci + 7])[0]
                        if self.ramstart <= cand < len(self.data) - 365 * 4:
                            self.rulebooks_array_addr = cand
                            break
                continue

            # RULEBOOK_TY_to_RULE_TY: 1-instruction `return local0`
            if len(sub) == 1 and sub[0].name == "return" and sub[0].operands and sub[0].operands[0].mode in (9, 10) and sub[0].operands[0].val == 0:
                self.rb_to_rule_addr = addr
                continue

            # CarryOutActivity: calls 3 distinct routines with local0 (Begin/For/EndActivity)
            if len(sub) <= 10:
                c_targets = []
                for s_ins in sub:
                    if s_ins.name in ("callfi", "callfii") and len(s_ins.operands) >= 2 and s_ins.operands[0].mode in (1, 2, 3) and s_ins.operands[1].mode in (9, 10) and s_ins.operands[1].val == 0:
                        c_targets.append(s_ins.operands[0].val)
                if len(c_targets) == 3 and len(set(c_targets)) == 3:
                    self.carry_out_activity_addr = addr
                    continue

            # RegardingSingleObject: copies 1, -1, local0 to 3 consecutive RAM globals
            if len(sub) <= 6:
                writes = []
                for s_ins in sub:
                    if s_ins.name == "copy" and len(s_ins.operands) == 2 and s_ins.operands[1].mode in (13, 14, 15):
                        writes.append((s_ins.operands[0].mode, s_ins.operands[0].val, s_ins.operands[1].val))
                if len(writes) == 3:
                    vals = [w[1] for w in writes if w[0] in (1, 2, 3)]
                    rams = sorted(w[2] for w in writes)
                    if 1 in vals and (-1 in vals or 0xFFFFFFFF in vals) and rams[1] - rams[0] == 4 and rams[2] - rams[1] == 4:
                        self.regarding_single_obj_addr = addr
                        self.prior_named_rams.update(rams)
                        if not self.story_tense_ram:
                            self.story_tense_ram = rams[2] + 4
                        if not self.story_viewpoint_ram:
                            self.story_viewpoint_ram = rams[2] + 8
                        continue

            # Pronoun substitution routine
            ptag = _match_pronoun_strings(strs)
            if ptag:
                self.pronoun_say_addrs[addr] = ptag
                # Also extract story_viewpoint_ram if compared against 1, 2, 3, 4
                for s_ins in sub:
                    if s_ins.name in ("jne", "jeq") and len(s_ins.operands) >= 2 and s_ins.operands[0].mode in (13, 14, 15) and s_ins.operands[1].mode in (1, 2, 3) and s_ins.operands[1].val == 4:
                        self.story_viewpoint_ram = s_ins.operands[0].val
                        self.story_tense_ram = self.story_viewpoint_ram - 4
                        break
                continue

            # ConjugateVerb_N: first printed string is a lowercase infinitive verb and switches on local0 == 1/2/3
            if first_str and re.fullmatch(r"[a-z]+", first_str) and len(strs) >= 4:
                has_fn123 = {
                    s_ins.operands[1].val
                    for s_ins in sub[:15]
                    if s_ins.name in ("jeq", "jne") and len(s_ins.operands) >= 2 and s_ins.operands[1].mode in (1, 2, 3) and s_ins.operands[1].val in (1, 2, 3)
                } == {1, 2, 3}
                if has_fn123:
                    self.conjugate_verb_addrs[addr] = first_str
                    continue

        # 3. Extract PNToVP and story_tense_ram from ConjugateVerb call sites, and custom_rulebooks from FollowRulebook call sites
        for h, ins_list in all_rule_ins.items():
            for idx_i, ins in enumerate(ins_list):
                if ins.name == "callfiii" and len(ins.operands) >= 4 and ins.operands[0].mode in (1, 2, 3) and ins.operands[0].val in self.conjugate_verb_addrs:
                    if ins.operands[3].mode in (13, 14, 15):
                        self.story_tense_ram = ins.operands[3].val
                        self.story_viewpoint_ram = self.story_tense_ram + 4
                    if idx_i > 0 and ins_list[idx_i - 1].name == "callf" and ins_list[idx_i - 1].operands and ins_list[idx_i - 1].operands[0].mode in (1, 2, 3):
                        self.pn_to_vp_addr = ins_list[idx_i - 1].operands[0].val

                if self.follow_rulebook_addr and self.rulebooks_array_addr and ins.name == "callfi" and len(ins.operands) >= 2 and ins.operands[0].mode in (1, 2, 3) and ins.operands[0].val == self.follow_rulebook_addr:
                    rb_id = None
                    if ins.operands[1].mode in (1, 2, 3):
                        rb_id = ins.operands[1].val
                    elif ins.operands[1].mode == 8 and idx_i > 0:
                        prev = ins_list[idx_i - 1]
                        if prev.name == "callfi" and len(prev.operands) >= 2 and prev.operands[0].mode in (1, 2, 3) and prev.operands[0].val == self.rb_to_rule_addr and prev.operands[1].mode in (1, 2, 3):
                            rb_id = prev.operands[1].val
                    if rb_id is not None and rb_id >= 362 and rb_id not in self.activity_rulebook_ids and rb_id not in self.discovered_custom_rulebooks:
                        rb_off = self.rulebooks_array_addr + rb_id * 4
                        if rb_off + 4 <= len(self.data):
                            rb_routine = struct.unpack(">I", self.data[rb_off:rb_off + 4])[0]
                            if 0x24 <= rb_routine < self.ramstart:
                                ordered_rules: List[Tuple[int, str]] = []
                                r_names_map = getattr(self.story, "rule_addr_to_name", {})
                                for sub_r in self.disassemble_routine(rb_routine, max_instructions=60, strict_return=False):
                                    if sub_r.name in ("callf", "callfi", "call") and sub_r.operands and sub_r.operands[0].mode in (1, 2, 3):
                                        t_r = sub_r.operands[0].val
                                        if t_r in r_names_map and all(x[0] != t_r for x in ordered_rules):
                                            ordered_rules.append((t_r, r_names_map[t_r]))
                                self.discovered_custom_rulebooks[rb_id] = (f"rulebook_{rb_id}", ordered_rules)
                                for tr_a, _ in ordered_rules:
                                    for tr_i in self.disassemble_routine(tr_a, max_instructions=60, strict_return=False):
                                        if tr_i.name == "callf" and tr_i.operands and tr_i.operands[0].mode in (1, 2, 3):
                                            callees.add(tr_i.operands[0].val)

        # 4. Discover RulebookSucceeds (callfiii [_, 1, l0, l1, 0]; return 1) and RulebookFails (arg0 == 2)
        for c_addr in callees:
            sub_rb = self.disassemble_routine(c_addr, max_instructions=4, strict_return=False)
            if (
                len(sub_rb) == 2
                and sub_rb[0].name == "callfiii"
                and len(sub_rb[0].operands) >= 5
                and sub_rb[0].operands[1].mode in (1, 2, 3)
                and sub_rb[0].operands[1].val in (1, 2)
                and sub_rb[1].name == "return"
                and sub_rb[1].operands
                and sub_rb[1].operands[0].val == 1
            ):
                if sub_rb[0].operands[1].val == 1:
                    self.rulebook_succeeds_addr = c_addr
                elif sub_rb[0].operands[1].val == 2:
                    self.rulebook_fails_addr = c_addr

    def _is_holder_of_routine(self, fn_addr: int) -> bool:
        """Structurally verify whether a Glulx routine is Inform 7's HolderOf (parent) helper."""
        cache = getattr(self, "_holder_of_check_cache", None)
        if cache is None:
            cache = {}
            self._holder_of_check_cache = cache
        if fn_addr in cache:
            return cache[fn_addr]
        ramstart = getattr(self, "ramstart", 0)
        res = False
        if 0x100 <= fn_addr < ramstart:
            sub_i = self.disassemble_routine(fn_addr, max_instructions=18)
            if sub_i and len(sub_i) <= 16:
                has_parent_aload = any(
                    si.name == "aload"
                    and len(si.operands) >= 2
                    and si.operands[0].kind == "local"
                    and si.operands[0].val == 0
                    and si.operands[1].kind == "const"
                    and si.operands[1].val == 5
                    for si in sub_i
                )
                has_aloadbit = any(si.name == "aloadbit" for si in sub_i)
                of_cls = getattr(self, "of_class_addr", None)
                has_ofclass = bool(
                    of_cls
                    and any(
                        si.name in ("callfii", "callfiii")
                        and si.operands
                        and si.operands[0].kind == "const"
                        and si.operands[0].val == of_cls
                        for si in sub_i
                    )
                )
                res = has_parent_aload and not has_aloadbit and not has_ofclass
        cache[fn_addr] = res
        return res

    def discover_inform10_prop_setters(self, extra_candidates: Optional[Set[int]] = None) -> None:
        """Structurally fingerprint Inform 10 1-arg WriteGProperty either-or property setter wrappers."""
        ramstart = getattr(self, "ramstart", 0)
        data = self.data
        data_len = len(data)
        candidates: Set[int] = set(extra_candidates or ())
        for _, r_addr in getattr(self.story, "rule_routines", {}).items():
            if not (0x100 <= r_addr < ramstart):
                continue
            for gi in self.disassemble_routine(r_addr, max_instructions=90):
                if gi.name == "callfi" and len(gi.operands) >= 3 and gi.operands[0].kind == "const" and gi.operands[2].mode == 0:
                    tgt = gi.operands[0].val
                    if 0x100 <= tgt < ramstart and tgt not in self.adj_helpers:
                        candidates.add(tgt)

        for fn in candidates:
            if fn in self.adj_helpers:
                continue
            sub_i = self.disassemble_routine(fn, max_instructions=12)
            if not sub_i or len(sub_i) > 10:
                continue
            # Pattern: [jz local:0,] copy const:(0|1)->sp, copy const:meta_addr->sp, copy local:0->sp, copy const:kind->sp, call const:wgp, const:4, ...
            pushed: List[GlulxOperand] = []
            call_wgp: Optional[int] = None
            for si in sub_i:
                if si.name == "copy" and len(si.operands) >= 2 and si.operands[1].kind == "stack":
                    pushed.append(si.operands[0])
                elif si.name == "call" and len(si.operands) >= 2 and si.operands[0].kind == "const" and si.operands[1].kind == "const" and si.operands[1].val == 4:
                    call_wgp = si.operands[0].val
                    break
            if call_wgp is None or len(pushed) < 4:
                continue
            val_op, meta_op, obj_op, kind_op = pushed[-4], pushed[-3], pushed[-2], pushed[-1]
            if (
                val_op.kind == "const" and val_op.val in (0, 1)
                and meta_op.kind == "const" and ramstart <= meta_op.val <= data_len - 16
                and obj_op.kind == "local" and obj_op.val == 0
                and kind_op.kind == "const" and 1 <= kind_op.val <= 64
            ):
                tag, attr_id, flags, name_ptr = struct.unpack(">IIII", data[meta_op.val : meta_op.val + 16])
                if tag == 2 and 0 <= attr_id < 128 and flags <= 16:
                    self.adj_helpers[fn] = (attr_id, val_op.val == 0)
                    if self.write_gproperty_addr is None and 0x100 <= call_wgp < ramstart:
                        self.write_gproperty_addr = call_wgp
                    prop_nm = getattr(self.story, "all_strings", {}).get(name_ptr)
                    if prop_nm and hasattr(self.story, "custom_attributes"):
                        self.story.custom_attributes.setdefault(attr_id, prop_nm)

    def discover_paragraph_veneers(self, extra_candidates: Optional[Set[int]] = None) -> None:
        """Structurally fingerprint DivideParagraphPoint, RunParagraphOn, and say__p/say__pc globals."""
        ramstart = getattr(self, "ramstart", 0)
        candidates: Set[int] = set(extra_candidates or ())
        for _, r_addr in getattr(self.story, "rule_routines", {}).items():
            if not (0x100 <= r_addr < ramstart):
                continue
            insts = self.disassemble_routine(r_addr, max_instructions=90)
            for gi in insts:
                if gi.name in ("callf", "callfi") and gi.operands and gi.operands[0].kind == "const":
                    tgt = gi.operands[0].val
                    if 0x100 <= tgt < ramstart:
                        candidates.add(tgt)

        decoded_cache: Dict[int, List[GlulxInstruction]] = {}
        for fn in candidates:
            sub_i = self.disassemble_routine(fn, max_instructions=25)
            if not sub_i:
                continue
            decoded_cache[fn] = sub_i

            has_nl = any(
                si.name == "streamchar" and si.operands and si.operands[0].kind == "const" and si.operands[0].val == 10
                for si in sub_i
            )
            has_str = any(si.name == "streamstr" for si in sub_i)
            has_call = any(si.name in ("call", "callf", "callfi", "callfii", "callfiii") for si in sub_i)

            # Track bitor(ram:X, const:K, ram:X), bitand(ram:X, const:K, ...), copy(const:0, ram:X), jz(ram:X)
            bitor_bits: Dict[int, Set[int]] = {}
            bitand_bits: Dict[int, Set[int]] = {}
            bitand_save: List[Tuple[int, int]] = []
            zero_writes: Set[int] = set()
            jz_rams: Set[int] = set()

            for si in sub_i:
                ops = si.operands
                if si.name == "bitor" and len(ops) >= 3 and ops[0].kind == "ram" and ops[1].kind == "const" and ops[2].kind == "ram" and ops[0].val == ops[2].val:
                    bitor_bits.setdefault(ops[0].val, set()).add(ops[1].val)
                elif si.name == "bitand" and len(ops) >= 3 and ops[0].kind == "ram" and ops[1].kind == "const":
                    bitand_bits.setdefault(ops[0].val, set()).add(ops[1].val)
                    if ops[1].val == 1 and ops[2].kind == "ram" and ops[2].val != ops[0].val:
                        bitand_save.append((ops[0].val, ops[2].val))
                elif si.name == "copy" and len(ops) >= 2 and ops[0].kind == "const" and ops[0].val == 0 and ops[1].kind == "ram":
                    zero_writes.add(ops[1].val)
                elif si.name == "jz" and len(ops) >= 1 and ops[0].kind == "ram":
                    jz_rams.add(ops[0].val)

            # DivideParagraphPoint: streamchar 10 + jz say__p + copy 0->say__p + bitor say__pc (1, 16) + bitand say__pc (2, 4)
            if has_nl and not has_str and not has_call:
                for pc_addr, bits in bitor_bits.items():
                    if {1, 16}.issubset(bits) and {2, 4}.issubset(bitand_bits.get(pc_addr, set())):
                        p_cands = (jz_rams & zero_writes) - {pc_addr}
                        if p_cands:
                            p_addr = next(iter(p_cands))
                            self.divide_paragraph_addr = fn
                            self.say_p_addr = p_addr
                            self.say_pc_addr = pc_addr
                            self.internal_para_ram_addrs.update({p_addr, pc_addr})
                            for src_pc, save_r in bitand_save:
                                if src_pc == pc_addr:
                                    self.say_pc_save_addr = save_r
                                    self.internal_para_ram_addrs.add(save_r)
                            break

            # RunParagraphOn: short, no stream/calls, copy 0->say__p, bitor say__pc (2, 4)
            if not has_nl and not has_str and not has_call and len(sub_i) <= 14:
                for pc_addr, bits in bitor_bits.items():
                    if {2, 4}.issubset(bits):
                        p_cands = zero_writes - {pc_addr}
                        if p_cands:
                            p_addr = next(iter(p_cands))
                            self.run_paragraph_on_addr = fn
                            if self.say_p_addr is None:
                                self.say_p_addr = p_addr
                            if self.say_pc_addr is None:
                                self.say_pc_addr = pc_addr
                            self.internal_para_ram_addrs.update({p_addr, pc_addr})
                            break

        # Pass 2: Tiny paragraphing bookkeeping helpers (ParaContent, AdjustParagraphPoint, SpecialLookSpacingBreak)
        if self.internal_para_ram_addrs:
            for fn, sub_i in decoded_cache.items():
                if fn in (self.divide_paragraph_addr, self.run_paragraph_on_addr) or len(sub_i) > 14:
                    continue
                if any(si.name in ("streamstr", "call", "callf", "callfi", "callfii", "callfiii") for si in sub_i):
                    continue
                ram_writes: Set[int] = set()
                for si in sub_i:
                    if si.name in ("copy", "bitor", "bitand", "add", "sub") and si.operands:
                        dst = si.operands[-1]
                        if dst.kind == "ram":
                            ram_writes.add(dst.val)
                if ram_writes and ram_writes.issubset(self.internal_para_ram_addrs):
                    self.para_noop_addrs.add(fn)

    def discover_printing_veneers(self, extra_candidates: Optional[Set[int]] = None) -> None:
        """Structurally fingerprint Glulx DefArt, CDefArt, InDefArt, CInDefArt, and PrintShortName."""
        if self.print_short_name_addr is not None:
            self.article_printer_addrs[self.print_short_name_addr] = "bare"

        candidates: Set[int] = set(extra_candidates or ())
        for rw in list(getattr(self.story, "rule_routines", {}).values()):
            for ins in self.disassemble_routine(rw, max_instructions=90):
                if ins.name in ("callfi", "callfii", "callfiii", "call") and ins.operands and ins.operands[0].kind == "const":
                    fn_c = ins.operands[0].val
                    if 0x100 <= fn_c < self.ramstart:
                        candidates.add(fn_c)

        excluded = {
            getattr(self, "db_rule_addr", None),
            getattr(self, "text_ty_say_addr", None),
            getattr(self, "text_ty_copy_addr", None),
            getattr(self, "move_object_addr", None),
            getattr(self, "wear_object_addr", None),
            getattr(self, "make_part_addr", None),
            getattr(self, "remove_from_play_addr", None),
            getattr(self, "change_player_addr", None),
            getattr(self, "of_class_addr", None),
            getattr(self, "table_sort_addr", None),
            getattr(self, "table_lookup_addr", None),
            getattr(self, "table_rows_addr", None),
            getattr(self, "table_row_corr_addr", None),
            getattr(self, "table_blank_row_addr", None),
            getattr(self, "table_blank_out_row_addr", None),
            getattr(self, "exists_table_lookup_corr_addr", None),
            getattr(self, "list_sort_addr", None),
            getattr(self, "list_insert_addr", None),
            getattr(self, "list_remove_value_addr", None),
            getattr(self, "list_get_length_addr", None),
            getattr(self, "list_get_item_addr", None),
            getattr(self, "blk_value_copy_addr", None),
            getattr(self, "da_truthstate_addr", None),
            getattr(self, "divide_paragraph_addr", None),
            getattr(self, "run_paragraph_on_addr", None),
        } | set(getattr(self, "para_noop_addrs", ())) | set(getattr(self, "adj_helpers", {}).keys()) | set(getattr(self, "test_attr_helpers", {}).keys())

        preface_callers: Dict[int, List[Tuple[int, int, int]]] = {}
        for fn_c in candidates:
            if fn_c in excluded:
                continue
            sub_i = self.disassemble_routine(fn_c, max_instructions=20)
            if not sub_i:
                continue
            for si in sub_i:
                if si.name in ("callfii", "callfiii") and len(si.operands) >= 4 and si.operands[0].kind == "const" and si.operands[-1].mode == 0:
                    tgt = si.operands[0].val
                    a0 = si.operands[1]
                    a1 = si.operands[2]
                    if (
                        0x100 <= tgt < self.ramstart
                        and tgt != fn_c
                        and a0.kind == "local" and a0.val == 0
                        and a1.kind == "const" and a1.val in (0, 1, 2)
                    ):
                        cap = si.operands[3].val if (si.name == "callfiii" and len(si.operands) >= 5 and si.operands[3].kind == "const") else 0
                        preface_callers.setdefault(tgt, []).append((fn_c, a1.val, cap))
                        break

        for tgt, callers in preface_callers.items():
            acodes = {ac for _, ac, _ in callers}
            if len(acodes) >= 2:
                self.preface_by_article_addr = tgt
                for fn_c, ac, cap in callers:
                    mode = "The" if ac == 0 else ("the" if ac == 1 else ("A" if cap == 1 else "a"))
                    self.article_printer_addrs[fn_c] = mode
                    self.def_art_addrs.add(fn_c)

    def disassemble_routine(self, start_pc: int, max_instructions: int = 150, strict_return: bool = True) -> List[GlulxInstruction]:
        """Disassemble a Glulx routine into a sequence of GlulxInstruction objects."""
        if start_pc < 0 or start_pc >= len(self.data):
            return []

        fn_type = self.data[start_pc]
        if fn_type not in (0xc0, 0xc1):
            return []

        pc = start_pc + 1
        # Skip locals descriptor: byte pairs until (0, 0)
        while pc + 1 < len(self.data):
            t, c = self.data[pc], self.data[pc+1]
            pc += 2
            if t == 0 and c == 0:
                break

        instructions: List[GlulxInstruction] = []
        count = 0
        max_target = 0
        BRANCH_OPS = {"jump", "jz", "jnz", "jeq", "jne", "jlt", "jge", "jgt", "jle", "jltu", "jgeu", "jgtu", "jleu"}

        while pc < len(self.data) and count < max_instructions:
            if pc >= max_target and pc + 4 < len(self.data) and self.data[pc] in (0xc0, 0xc1) and self.data[pc+1] in (1, 2, 4):
                break
            inst_addr = pc
            b0 = self.data[pc]
            pc += 1

            if b0 < 0x80:
                op = b0
            elif b0 < 0xc0:
                if pc >= len(self.data):
                    break
                op = ((b0 - 0x80) << 8) | self.data[pc]
                pc += 1
            else:
                if pc + 2 >= len(self.data):
                    break
                op = ((b0 - 0xc0) << 24) | (self.data[pc] << 16) | (self.data[pc+1] << 8) | self.data[pc+2]
                pc += 3

            if op not in GLULX_OPCODES:
                break

            name, num_operands = GLULX_OPCODES[op]
            num_mode_bytes = (num_operands + 1) // 2
            if pc + num_mode_bytes > len(self.data):
                break

            mode_bytes = self.data[pc:pc+num_mode_bytes]
            pc += num_mode_bytes

            modes: List[int] = []
            for mb in mode_bytes:
                modes.append(mb & 0x0f)
                if len(modes) < num_operands:
                    modes.append((mb >> 4) & 0x0f)

            operands: List[GlulxOperand] = []
            for m in modes:
                if m == 0:
                    operands.append(GlulxOperand(mode=0, kind="const", val=0))
                elif m == 1:
                    if pc >= len(self.data):
                        break
                    v = struct.unpack(">b", self.data[pc:pc+1])[0]
                    pc += 1
                    operands.append(GlulxOperand(mode=1, kind="const", val=v))
                elif m == 2:
                    if pc + 2 > len(self.data):
                        break
                    v = struct.unpack(">h", self.data[pc:pc+2])[0]
                    pc += 2
                    operands.append(GlulxOperand(mode=2, kind="const", val=v))
                elif m == 3:
                    if pc + 4 > len(self.data):
                        break
                    v = struct.unpack(">i", self.data[pc:pc+4])[0]
                    pc += 4
                    operands.append(GlulxOperand(mode=3, kind="const", val=v))
                elif m in (5, 9, 13):
                    if pc >= len(self.data):
                        break
                    v = self.data[pc]
                    pc += 1
                    kind = "local" if m == 9 else "ram"
                    operands.append(GlulxOperand(mode=m, kind=kind, val=v if m == 9 else self.ramstart + v))
                elif m in (6, 10, 14):
                    if pc + 2 > len(self.data):
                        break
                    v = struct.unpack(">H", self.data[pc:pc+2])[0]
                    pc += 2
                    kind = "local" if m == 10 else "ram"
                    operands.append(GlulxOperand(mode=m, kind=kind, val=v if m == 10 else self.ramstart + v))
                elif m in (7, 11, 15):
                    if pc + 4 > len(self.data):
                        break
                    v = struct.unpack(">I", self.data[pc:pc+4])[0]
                    pc += 4
                    kind = "local" if m == 11 else "ram"
                    operands.append(GlulxOperand(mode=m, kind=kind, val=v if m == 11 else self.ramstart + v))
                elif m == 8:
                    operands.append(GlulxOperand(mode=8, kind="stack", val=0))

            instructions.append(GlulxInstruction(addr=inst_addr, opcode=op, name=name, operands=operands))
            count += 1

            if name in BRANCH_OPS and operands:
                offset = operands[-1].val
                if offset > 1:
                    max_target = max(max_target, pc + offset - 2)

            if name == "return" and (pc >= max_target if strict_return else pc > max_target):
                break

        return instructions

    def resolve_object_name(self, op: GlulxOperand, rule_heading: str = "") -> Optional[str]:
        """Resolve an operand to an Inform 7 object reference name."""
        # 1. Player check
        if op.kind == "ram" and self.var_player_addr and op.val == self.var_player_addr:
            return "the player"
        if op.kind == "ram" and ((self.var_location_addr and op.val == self.var_location_addr) or (self.var_player_addr and op.val == self.var_player_addr + 4)):
            return "the location"
        if op.kind == "const":
            if op.val in self.story.objects_by_addr:
                obj = self.story.objects_by_addr[op.val]
                name = obj.short_name or obj.hardware_name
                if name.lower() in ("player", "yourself", "selfobj"):
                    return "the player"

                clean_name = name.rstrip(".").replace("(", "").replace(")", "").strip()
                clean_name = " ".join(clean_name.split())

                if self.model:
                    if clean_name in self.model.rooms:
                        return self.model.rooms[clean_name].name
                    for r_name, r_room in self.model.rooms.items():
                        if r_name.lower() == clean_name.lower():
                            return r_name
                        if r_room.printed_name and r_room.printed_name.lower() == clean_name.lower():
                            return r_name

                    norm_r = clean_name.replace(",", " -").replace(" and ", "-and-")
                    norm_r = " ".join(norm_r.split())
                    if norm_r in self.model.rooms:
                        return self.model.rooms[norm_r].name
                    for r_name in self.model.rooms:
                        if r_name.lower() == norm_r.lower():
                            return r_name

                    if clean_name in self.model.things:
                        t_obj = self.model.things[clean_name]
                        if t_obj.is_proper_named:
                            return t_obj.name
                        return f"the {t_obj.name.lower()}"
                    for t_name, t_obj in self.model.things.items():
                        if t_name.lower() == clean_name.lower() or (t_obj.printed_name and t_obj.printed_name.lower() == clean_name.lower()):
                            if t_obj.is_proper_named:
                                return t_obj.name
                            return f"the {t_obj.name.lower()}"

                    norm_t = clean_name.replace(",", " -").replace(" and ", "-and-")
                    norm_t = " ".join(norm_t.split())
                    if norm_t in self.model.things:
                        t_obj = self.model.things[norm_t]
                        if t_obj.is_proper_named:
                            return t_obj.name
                        return f"the {t_obj.name.lower()}"
                    for t_name, t_obj in self.model.things.items():
                        if t_name.lower() == norm_t.lower():
                            if t_obj.is_proper_named:
                                return t_obj.name
                            return f"the {t_obj.name.lower()}"

                if "proper" in obj.attribute_names:
                    return clean_name
                return f"the {clean_name.lower()}"
            if self.var_player_addr and op.val == self.var_player_addr:
                return "the player"

        # 2. Variable or local reference
        if self.var_second_addr and op.kind == "ram" and op.val == self.var_second_addr:
            return "the second noun"

        if self.var_noun_addr and op.kind == "ram" and op.val == self.var_noun_addr:
            return "the noun"

        if op.kind == "local":
            m_called = re.search(r"\bcalled\s+([a-zA-Z0-9_\-\s]+?)\s*\)", rule_heading, re.IGNORECASE)
            if not m_called:
                m_called = re.search(r"\bcalled\s+(?:the\s+)?([a-zA-Z0-9_\-]+)", rule_heading, re.IGNORECASE)
            if m_called:
                val = m_called.group(1).strip()
                return val if val.lower().startswith(("the ", "this ")) else f"the {val}"
            return None
        return None

    def _find_body_start_index(self, instructions: List[GlulxInstruction]) -> int:
        """Find the index where rule procedural body instructions begin."""
        # Find DB_Rule call: callfii with 3 const operands (routine_addr, rule_number, 0)
        # In Inform 7, DB_Rule is placed right before the first statement of the rule body.
        for i, inst in enumerate(instructions):
            if inst.name == "callfii" and len(inst.operands) >= 3:
                if inst.operands[1].kind == "const" and inst.operands[2].kind == "const":
                    if i > 0 and instructions[i-1].name == "jz":
                        return i + 1

        # Fallback if DB_Rule was omitted
        body_start = 0
        for i, inst in enumerate(instructions):
            if inst.name in ("jne", "jeq"):
                body_start = i + 1
            elif inst.name == "jz" and inst.operands[0].kind in ("ram", "stack"):
                body_start = i + 1
            elif inst.name == "copy" and inst.operands[1].kind == "ram":
                body_start = i + 1
            elif inst.name in ("streamstr", "call", "add", "sub", "aload", "astore"):
                break
        return body_start

    def _lift_instruction_sequence(
        self, body_insts: List[GlulxInstruction], heading: str
    ) -> Tuple[List[str], List[str], bool, Optional[int]]:
        """Lift a linear sequence of Glulx instructions into statements, printed strings, end_story flag, and last return value."""
        statements: List[str] = []
        body_texts: List[str] = []
        end_story = False
        simulated_stack: List[GlulxOperand] = []
        last_return_val: Optional[int] = None
        same_say_line = False

        i = 0
        while i < len(body_insts):
            inst = body_insts[i]

            if inst.name == "streamchar" and inst.operands and inst.operands[0].kind == "const" and inst.operands[0].val == 10:
                if body_texts and same_say_line:
                    body_texts[-1] = body_texts[-1].strip()
                same_say_line = False
                i += 1
                continue

            if heading.startswith("Does the player mean"):
                for op in inst.operands:
                    if op.kind == "const" and op.val in getattr(self.story, "all_strings", {}):
                        s_cand = self.story.all_strings[op.val].strip()
                        if s_cand in ("it is very likely", "it is likely", "it is possible", "it is unlikely", "it is very unlikely"):
                            if s_cand not in statements:
                                statements.append(s_cand)


            # 1. Table variable increment/decrement:
            # i: aload tbl, off, stack
            # i+1: add stack, const:N, stack (or sub)
            # i+2: astore tbl, off, stack
            if i + 2 < len(body_insts) and inst.name == "aload":
                next1 = body_insts[i + 1]
                next2 = body_insts[i + 2]
                if (
                    next1.name in ("add", "sub")
                    and next2.name == "astore"
                    and inst.operands[0].kind == "const"
                    and inst.operands[1].kind == "const"
                    and next2.operands[0].kind == "const"
                    and next2.operands[1].kind == "const"
                    and inst.operands[0].val == next2.operands[0].val
                    and inst.operands[1].val == next2.operands[1].val
                ):
                    tbl_val = inst.operands[0].val
                    off_val = inst.operands[1].val
                    vname = self.table_to_var.get((tbl_val, off_val))
                    if vname:
                        delta = next1.operands[1].val if (len(next1.operands) >= 2 and next1.operands[1].kind == "const") else 1
                        op_word = "increase" if next1.name == "add" else "decrease"
                        stmt = f"{op_word} {vname} by {delta}"
                        if stmt not in statements:
                            statements.append(stmt)
                        i += 3
                        continue

            # 2. Direct astore: table variable assignment or current quip
            if inst.name == "astore" and len(inst.operands) >= 3:
                tbl_val = inst.operands[0].val
                off_val = inst.operands[1].val
                val_op = inst.operands[2]
                vname = self.table_to_var.get((tbl_val, off_val))
                if vname:
                    vtype = self.var_types.get(vname, "")
                    if "truth state" in vtype:
                        val_str = "true" if val_op.val != 0 else "false"
                    else:
                        val_str = str(val_op.val)
                    stmt = f"now {vname} is {val_str}"
                    if stmt not in statements:
                        statements.append(stmt)
                elif tbl_val == self.var_table_base and off_val == self.quip_current_offset:
                    if val_op.val in self.quip_to_name:
                        qname = self.quip_to_name[val_op.val]
                        stmt = f"now the current quip is {qname}"
                        if stmt not in statements:
                            statements.append(stmt)
                i += 1
                continue

            # 3. Copy instruction
            if inst.name == "copy":
                src, dst = inst.operands[0], inst.operands[1]
                if dst.kind == "stack":
                    simulated_stack.append(src)
                elif dst.kind == "ram":
                    if self.deadflag_addr and dst.val == self.deadflag_addr:
                        end_story = True
                        es_text: Optional[str] = None
                        if src.kind == "const" and self.ramstart <= src.val < len(self.data) - 8:
                            tag = struct.unpack(">I", self.data[src.val:src.val+4])[0]
                            if tag in (0x23, 0x24, 0x61):
                                s_ptr = struct.unpack(">I", self.data[src.val+4:src.val+8])[0]
                                es_text = self.story.all_strings.get(s_ptr)
                        elif src.kind == "const" and src.val in self.story.all_strings:
                            es_text = self.story.all_strings.get(src.val)
                        is_fin = False
                        for la_idx in range(i + 1, min(i + 4, len(body_insts))):
                            la = body_insts[la_idx]
                            if (
                                la.name == "copy"
                                and len(la.operands) >= 2
                                and la.operands[1].kind == "ram"
                                and la.operands[1].val == self.deadflag_addr + 4
                                and la.operands[0].kind == "const"
                            ):
                                is_fin = (la.operands[0].val == 1)
                                break
                        if es_text:
                            clean_es = _safe_i7_string(es_text.strip())
                            end_stmt = f'end the story {"finally " if is_fin else ""}saying "{clean_es}"'
                            if end_stmt not in statements:
                                statements.append(end_stmt)
                        elif is_fin and "end the story finally" not in statements:
                            statements.append("end the story finally")
                    elif dst.val in self.ram_to_var:
                        vname = self.ram_to_var[dst.val]
                        vtype = self.var_types.get(vname, "")
                        if "truth state" in vtype:
                            val_str = "true" if src.val != 0 else "false"
                        elif src.kind == "const":
                            val_str = str(src.val)
                        elif src.kind == "ram" and src.val in self.ram_to_var:
                            val_str = self.ram_to_var[src.val]
                        else:
                            val_str = str(src.val)
                        stmt = f"now {vname} is {val_str}"
                        if stmt not in statements:
                            statements.append(stmt)
                elif src.kind == "const" and self.ramstart <= src.val < len(self.data) - 8:
                    tag = struct.unpack(">I", self.data[src.val:src.val+4])[0]
                    if tag in (0x23, 0x24, 0x61):
                        s_ptr = struct.unpack(">I", self.data[src.val+4:src.val+8])[0]
                        if s_ptr in self.story.all_strings:
                            clean_s = self.story.all_strings[s_ptr].strip().replace('"', "'")
                            body_texts.append(clean_s)
                            end_story = True

            # 4. Streamstr instruction
            elif inst.name == "streamstr":
                str_ptr = inst.operands[0].val
                if str_ptr in self.story.all_strings:
                    raw_s = self.story.all_strings[str_ptr]
                    s = raw_s.strip()
                    if s and len(s) >= 1 and not s.startswith(("[", "Instead", "After", "Before", "Check", "Rule")):
                        clean_s = raw_s.replace('"', "'") if same_say_line or raw_s.endswith(" ") or raw_s.startswith(" ") else s.replace('"', "'")
                        if same_say_line and body_texts:
                            body_texts[-1] = body_texts[-1] + clean_s.lstrip() if clean_s in (".", "!", "?", ",") else body_texts[-1] + clean_s
                        else:
                            body_texts.append(clean_s)
                        same_say_line = True

            # 5. Calls: callfi and call
            elif inst.name in ("callfi", "call"):
                fn_addr = inst.operands[0].val

                # Quip dispatcher call
                if inst.name == "callfi" and len(inst.operands) >= 2 and (fn_addr == self.quip_dispatcher_addr or inst.operands[1].val in self.quip_to_name):
                    qname = self.quip_to_name.get(inst.operands[1].val)
                    if qname:
                        stmt = f"now the current quip is {qname}"
                        if stmt not in statements:
                            statements.append(stmt)

                # TryAction called with stack arguments (5 arguments)
                elif (
                    self.try_action_addr
                    and fn_addr == self.try_action_addr
                    and len(inst.operands) >= 2
                    and inst.operands[1].val == 5
                    and len(simulated_stack) >= 5
                ):
                    args = simulated_stack[-5:]
                    silent_op = args[4]
                    actor_op = args[3]
                    act_op = args[2]
                    noun_op = args[1]
                    second_op = args[0]
                    is_silent = (silent_op.kind == "const" and silent_op.val != 0)
                    act_name = self.action_names.get(act_op.val) if act_op.kind == "const" else None
                    noun_name = self.resolve_object_name(noun_op, heading) if (noun_op.kind != "const" or noun_op.val != 0) else None
                    second_name = self.resolve_object_name(second_op, heading) if (second_op.kind != "const" or second_op.val != 0) else None
                    if act_name:
                        arity = self.action_arities.get(act_op.val)
                        prep = self.action_prepositions.get(act_op.val)
                        prefix = "try silently " if is_silent else "try "

                        if act_name == "looking" and noun_name:
                            act_name = "examining"
                        if act_name in ("asking", "telling", "consulting", "answering"):
                            arity = "two things"
                            if not second_name:
                                second_name = "the topic understood"
                            if not prep:
                                prep = "that" if act_name == "answering" else "about"

                        verb = act_name.split(" it ")[0] if " it " in act_name else act_name

                        if arity in ("two things", "one topic and one thing") or (not arity and noun_name and second_name):
                            if not prep:
                                prep = self._get_action_preposition(verb)
                            if noun_name and second_name:
                                action_stmt = f"{prefix}{verb} {noun_name} {prep} {second_name}"
                            else:
                                action_stmt = None
                        elif arity in ("one thing", "one topic") or (not arity and noun_name):
                            if " it " not in act_name and noun_name:
                                action_stmt = f"{prefix}{act_name} {noun_name}"
                            else:
                                action_stmt = None
                        elif arity == "nothing" or act_name in ZERO_ARG_ACTIONS:
                            action_stmt = f"{prefix}{act_name}"
                        else:
                            action_stmt = None

                        if action_stmt and action_stmt not in statements:
                            statements.append(action_stmt)
                    simulated_stack.clear()

                # MoveObject called with stack arguments
                elif fn_addr == self.move_object_addr:
                    if len(simulated_stack) >= 2:
                        obj_op = simulated_stack[-1]
                        dest_op = simulated_stack[-2]
                        move_str = self._format_move_action(obj_op, dest_op, heading)
                        if move_str and move_str not in statements:
                            statements.append(move_str)
                    simulated_stack.clear()

                # WriteGProperty called with stack arguments (4 arguments)
                elif self.write_gproperty_addr and fn_addr == self.write_gproperty_addr and len(simulated_stack) >= 4:
                    args = simulated_stack[-4:]
                    kov_op, obj_op, prop_op, val_op = args[3], args[2], args[1], args[0]
                    obj_name = self.resolve_object_name(obj_op, heading)
                    raw_prop = self.story.indiv_props.get(prop_op.val) or self.story.common_props.get(prop_op.val)
                    if raw_prop:
                        clean_prop = re.sub(r"^p\d+_", "", raw_prop).replace("_", " ")
                        if getattr(val_op, "kind", "") == "prop_expr":
                            val_str = str(val_op.val)
                        elif val_op.kind in ("const", "ram") and val_op.val in getattr(self.story, "objects_by_addr", {}):
                            val_str = self.story.objects_by_addr[val_op.val].short_name
                        elif val_op.kind == "ram" and val_op.val in self.ram_to_var:
                            val_str = self.ram_to_var[val_op.val]
                        elif val_op.kind == "const":
                            val_str = str(val_op.val)
                        else:
                            val_str = "0"
                        if obj_name and clean_prop:
                            if self.model:
                                if obj_name == "the player":
                                    if clean_prop not in self.model.player_properties and clean_prop not in self.model.thing_properties:
                                        self.model.player_properties.append(clean_prop)
                                else:
                                    if clean_prop not in self.model.thing_properties:
                                        self.model.thing_properties.append(clean_prop)
                            stmt = f"now the {clean_prop} of {obj_name} is {val_str}"
                            if stmt not in statements:
                                statements.append(stmt)
                    simulated_stack.clear()

                # String printing call
                elif len(inst.operands) >= 2 and inst.operands[1].kind == "const":
                    arg_val = inst.operands[1].val
                    if arg_val in self.story.all_strings:
                        s = self.story.all_strings[arg_val].strip()
                        if s and len(s) >= 1 and not s.startswith(("[", "Instead", "After", "Before", "Check", "Rule")):
                            clean_s = s.replace('"', "'")
                            body_texts.append(clean_s)

                elif fn_addr in self.def_art_addrs and len(inst.operands) >= 2:
                    o_art = self.resolve_object_name(inst.operands[1], heading)
                    if o_art:
                        tok_art = f"[{o_art}]"
                        if same_say_line and body_texts:
                            body_texts[-1] = body_texts[-1] + tok_art
                        else:
                            body_texts.append(tok_art)
                        same_say_line = True

                # Adjective helper call
                dest_op = inst.operands[-1] if inst.operands else None
                if fn_addr in self.adj_helpers and len(inst.operands) >= 2 and (dest_op and dest_op.mode == 0):
                    attr_id, is_negated = self.adj_helpers[fn_addr]
                    obj_op = inst.operands[1]
                    obj_name = self.resolve_object_name(obj_op, heading)
                    if obj_name:
                        action_str = self._format_attribute_action(obj_name, attr_id, is_negated)
                        if action_str and action_str not in statements:
                            statements.append(action_str)
                elif self.change_player_addr and fn_addr == self.change_player_addr and len(inst.operands) >= 2:
                    t_op = inst.operands[1]
                    t_obj = self.story.objects_by_addr.get(t_op.val) if t_op.kind == "const" else None
                    raw_nm = ((t_obj.short_name or t_obj.hardware_name) if t_obj else "").lower()
                    if raw_nm in ("yourself", "selfobj", "player"):
                        stmt = "now the player is yourself"
                    else:
                        obj_name = self.resolve_object_name(t_op, heading)
                        if obj_name:
                            stmt = f"now the player is {'yourself' if obj_name in ('the player', 'yourself', 'the yourself') else obj_name}"
                        else:
                            stmt = None
                    if stmt and stmt not in statements:
                        statements.append(stmt)
                elif self.remove_from_play_addr and fn_addr == self.remove_from_play_addr and len(inst.operands) >= 2:
                    obj_name = self.resolve_object_name(inst.operands[1], heading)
                    if obj_name:
                        stmt = f"remove {obj_name} from play"
                        if stmt not in statements:
                            statements.append(stmt)


            # 6. Callfii: MoveObject, SetEitherOrProperty, or quip availability
            elif inst.name == "callfii":
                fn_addr = inst.operands[0].val
                arg1 = inst.operands[1]
                arg2 = inst.operands[2]
                dest_op = inst.operands[3] if len(inst.operands) >= 4 else None

                # PlaceInScope(obj)
                if (fn_addr in (32946, 32921) or "deciding the scope" in heading.lower()) and arg1.val >= self.ramstart:
                    obj_name = self.resolve_object_name(arg1, heading)
                    if obj_name:
                        stmt = f"place {obj_name} in scope"
                        if stmt not in statements:
                            statements.append(stmt)

                # Quip availability call
                elif fn_addr == self.quip_avail_addr or (arg1.val in self.quip_to_name and arg2.val >= self.ramstart):
                    qname = self.quip_to_name.get(arg1.val)
                    if qname:
                        stmt = f"now {qname} is available"
                        if stmt not in statements:
                            statements.append(stmt)

                # WearObject(obj, actor)
                elif self.wear_object_addr and fn_addr == self.wear_object_addr:
                    o_w = self.resolve_object_name(arg1, heading)
                    a_w = self.resolve_object_name(arg2, heading) or "the player"
                    if o_w:
                        stmt = f"now {o_w} is worn by {a_w}"
                        if stmt not in statements:
                            statements.append(stmt)

                # MoveObject(obj, dest)
                elif fn_addr == self.move_object_addr:
                    move_str = self._format_move_action(arg1, arg2, heading)
                    if move_str and move_str not in statements:
                        statements.append(move_str)

                # MakePart(part, whole)
                elif self.make_part_addr and fn_addr == self.make_part_addr:
                    part_n = self.resolve_object_name(arg1, heading)
                    whole_n = self.resolve_object_name(arg2, heading)
                    if part_n and whole_n:
                        stmt = f"now {part_n} is part of {whole_n}"
                        if stmt not in statements:
                            statements.append(stmt)

                # SetEitherOrProperty(obj, attr_id)
                elif fn_addr == self.set_either_or_addr and (dest_op and dest_op.mode == 0):
                    obj_name = self.resolve_object_name(arg1, heading)
                    if obj_name and arg2.kind == "const":
                        action_str = self._format_attribute_action(obj_name, arg2.val, False)
                        if action_str and action_str not in statements:
                            statements.append(action_str)

            # 7. Callfiii: SetEitherOrProperty or ReadGProperty
            elif inst.name == "callfiii":
                fn_addr = inst.operands[0].val
                arg1 = inst.operands[1]
                arg2 = inst.operands[2]
                arg3 = inst.operands[3]
                dest_op = inst.operands[4] if len(inst.operands) >= 5 else None

                # ReadGProperty: push result expression to simulated stack
                if self.read_gproperty_addr and fn_addr == self.read_gproperty_addr:
                    kov_op, obj_op, prop_op = arg1, arg2, arg3
                    read_obj = self.resolve_object_name(obj_op, heading)
                    raw_prop = self.story.indiv_props.get(prop_op.val) or self.story.common_props.get(prop_op.val)
                    if raw_prop and read_obj:
                        clean_prop = re.sub(r"^p\d+_", "", raw_prop).replace("_", " ")
                        simulated_stack.append(GlulxOperand(mode=3, kind="prop_expr", val=f"the {clean_prop} of {read_obj}"))

                elif fn_addr == self.set_either_or_addr and (dest_op and dest_op.mode == 0):
                    obj_name = self.resolve_object_name(arg1, heading)
                    if obj_name and arg2.kind == "const":
                        is_neg = (arg3.kind == "const" and arg3.val != 0)
                        action_str = self._format_attribute_action(obj_name, arg2.val, is_neg)
                        if action_str and action_str not in statements:
                            statements.append(action_str)

                elif self.set_timed_event_addr and fn_addr == self.set_timed_event_addr and arg1.kind == "const" and arg2.kind == "const":
                    n_turns = max(0, arg2.val - 1)
                    stmt = f"event_{arg1.val:x} triggers in {n_turns} turns from now"
                    if stmt not in statements:
                        statements.append(stmt)

            # 8. Add and Sub: score variable or RAM variables
            elif inst.name in ("add", "sub"):
                # Score variable
                if self.var_score_addr and len(inst.operands) >= 3 and (inst.operands[0].val == self.var_score_addr or inst.operands[2].val == self.var_score_addr):
                    val_op = inst.operands[1]
                    if val_op.kind == "const" and val_op.val > 0:
                        op_word = "increase" if inst.name == "add" else "decrease"
                        stmt = f"{op_word} the score by {val_op.val}"
                        if stmt not in statements:
                            statements.append(stmt)
                # Other mapped RAM variables
                elif len(inst.operands) >= 3 and inst.operands[2].kind == "ram" and inst.operands[2].val in self.ram_to_var:
                    vname = self.ram_to_var[inst.operands[2].val]
                    val_op = inst.operands[1]
                    if val_op.kind == "const" and val_op.val > 0:
                        op_word = "increase" if inst.name == "add" else "decrease"
                        stmt = f"{op_word} {vname} by {val_op.val}"
                        if stmt not in statements:
                            statements.append(stmt)

            # 8b. Glk multimedia calls (glk selector, num_args, dst)
            elif inst.name == "glk" and len(inst.operands) >= 2 and inst.operands[0].kind == "const":
                sel = inst.operands[0].val
                n_args = inst.operands[1].val if inst.operands[1].kind == "const" else 0
                # Glulx pushes glk arguments onto stack in reverse order (top of stack = arg 0)
                glk_args = []
                for _ in range(min(n_args, len(simulated_stack))):
                    glk_args.append(simulated_stack.pop())
                if sel in (0x00E1, 0x00E2) and len(glk_args) >= 2:  # glk_image_draw / glk_image_draw_scaled
                    img_op = glk_args[1]
                    img_s = str(img_op.val) if img_op.kind == "const" else "the figure"
                    stmt = f"display the Figure of Figure {img_s}"
                    if stmt not in statements:
                        statements.append(stmt)
                elif sel == 0x00F8 and len(glk_args) >= 2:  # glk_schannel_play(chan, snd)
                    snd_op = glk_args[1]
                    snd_s = str(snd_op.val) if snd_op.kind == "const" else "the sound"
                    stmt = f"play the sound of Sound {snd_s}"
                    if stmt not in statements:
                        statements.append(stmt)
                elif sel == 0x00F9 and len(glk_args) >= 2:  # glk_schannel_play_ext(chan, snd, repeats, notify)
                    snd_op = glk_args[1]
                    snd_s = str(snd_op.val) if snd_op.kind == "const" else "the sound"
                    rep_op = glk_args[2] if len(glk_args) >= 3 else None
                    if rep_op and rep_op.kind == "const" and rep_op.val == 0xFFFFFFFF:
                        stmt = f"play the sound of Sound {snd_s} in a loop"
                    elif rep_op and rep_op.kind == "const" and rep_op.val > 1:
                        stmt = f"play the sound of Sound {snd_s} repeating {rep_op.val} times"
                    else:
                        stmt = f"play the sound of Sound {snd_s}"
                    if stmt not in statements:
                        statements.append(stmt)
                elif sel == 0x00FA:  # glk_schannel_stop(chan)
                    if "stop sound playback" not in statements:
                        statements.append("stop sound playback")
                elif sel == 0x00FC and len(glk_args) >= 2:  # glk_schannel_set_volume(chan, vol)
                    vol_op = glk_args[1]
                    if vol_op.kind == "const":
                        statements.append(f"set sound volume to {vol_op.val}")
                elif sel == 0x002A:  # glk_window_clear(win)
                    if "clear the screen" not in statements:
                        statements.append("clear the screen")
                elif sel == 0x002B and len(glk_args) >= 3:  # glk_window_move_cursor(win, xpos, ypos)
                    x_s = str(glk_args[1].val) if glk_args[1].kind == "const" else "x"
                    y_s = str(glk_args[2].val) if glk_args[2].kind == "const" else "y"
                    statements.append(f"move the cursor to column {x_s}, row {y_s}")
                elif sel == 0x0023:  # glk_window_open
                    statements.append("open a screen window")
                elif sel == 0x0024:  # glk_window_close
                    statements.append("close the screen window")
                elif sel == 0x002F:  # glk_set_window
                    statements.append("select the screen window")
                elif sel == 0x0086 and len(glk_args) >= 1:  # glk_set_style(styl)
                    st_map = {0: "[roman type]", 1: "[italic type]", 3: "[bold type]", 4: "[bold type]", 5: "[fixed letter spacing]"}
                    if glk_args[0].kind == "const" and glk_args[0].val in st_map:
                        statements.append(f'say "{st_map[glk_args[0].val]}"')
                elif sel == 0x00D2:  # glk_request_char_event(win)
                    if "wait for any key" not in statements:
                        statements.append("wait for any key")
                elif sel == 0x0001:  # glk_exit
                    if "stop game abruptly" not in statements:
                        statements.append("stop game abruptly")

            # 9. Return instruction
            elif inst.name == "return":
                last_return_val = inst.operands[0].val if inst.operands else 0
                if (statements or body_texts or end_story) and i + 1 < len(body_insts):
                    break

            i += 1

        return statements, body_texts, end_story, last_return_val

    def lift_rule(self, heading: str, routine_addr: int, visited: Optional[Set[int]] = None) -> LiftedRule:
        """Lift a Glulx rule routine into high-level Inform 7 statements."""
        routine_addr = self._unwrap_kernel_routine(routine_addr)
        instructions = self.disassemble_routine(routine_addr)
        if not instructions:
            return LiftedRule(heading=heading)

        is_text_prop = heading.endswith(("_p10", "_p14", "_p21"))
        body_start_idx = 0 if is_text_prop else self._find_body_start_index(instructions)
        body_insts = instructions[body_start_idx:]
        if not body_insts:
            return LiftedRule(heading=heading)

        # General basic-block CFG & post-dominator + natural-loop pass for Glulx routines
        g_cfg: Optional[List[str]] = None
        try:
            from uninform.glulx_cfg import lift_glulx_routine_via_cfg
            from uninform.zcode_cfg import fold_inline_say
            g_cfg = lift_glulx_routine_via_cfg(self, heading, body_insts)
            has_ctrl = g_cfg and any(l.lstrip().startswith(("while ", "repeat:", "otherwise:", "if ")) for l in g_cfg)
            has_gv_op = bool(
                getattr(self, "gv_base", None)
                and any(op.kind == "const" and op.val == self.gv_base for ins in body_insts for op in ins.operands)
            )
            has_route_op = bool(
                getattr(self, "map_route_to_addr", None)
                and any(ins.name == "call" and ins.operands and ins.operands[0].val == self.map_route_to_addr for ins in body_insts)
            )
            batch6_fns = {
                a for a in (self.print_time_of_day_addr, self.write_gproperty_addr) if a
            } | set(self.read_gproperty_addrs) | set(self.kov_printer_map.keys()) | set(self.kov_unit_map.keys())
            batch6_rams = {a for a in (self.var_score_addr, self.turns_ram_addr, self.time_ram_addr) if a}
            if getattr(self, "mstvo_addr", None):
                batch6_fns.add(self.mstvo_addr)
            if getattr(self, "real_say_addr", None):
                batch6_fns.add(self.real_say_addr)
            if getattr(self, "real_cmp_addr", None):
                batch6_fns.add(self.real_cmp_addr)
            batch6_fns.update(getattr(self, "real_binop_addrs", {}).keys())
            has_batch6_op = (
                "supplying a missing" in heading.lower()
                or heading.lower().startswith("setting action variables")
                or any(
                    (op.kind == "const" and op.val in batch6_fns) or (op.kind == "ram" and op.val in batch6_rams)
                    for ins in body_insts for op in ins.operands
                )
            )
            _VALID_DTPM = ("it is very likely", "it is likely", "it is possible", "it is unlikely", "it is very unlikely")
            has_phrase_or_math = bool(
                g_cfg and any(
                    tok in l for l in g_cfg for tok in (
                        "phrase_", "fn_", "remainder after dividing", "random ", "[one of]",
                        "repeat with ", "number of ", "every ",
                        "persuasion succeeds", "persuasion fails",
                        "it is very likely", "it is likely", "it is possible", "it is unlikely", "it is very unlikely",
                        "reject the player's command", "place ", "try ", "can see ", "[the number understood]", "[the topic understood]",
                        "sort ", "choose ", "blank out", "repeat through", "add ", "remove ", "replace ", "cut ",
                        "matches the ", "includes ", "[the player's command]", "text matching ", "in upper case", "in lower case",
                        "number of characters", "number of words", "word number ", "there is a", "there is an",
                        "story viewpoint", "story tense", "particular possession", "carry out the ", "clear the screen", "clear only the ", "wait for any key", "[unicode ", "[bold type]", "[italic type]", "[fixed letter spacing]", "[bracket]", "left hand status line", "right hand status line", "abide by the ", "follow the ", "display the Figure of ", "play the sound of ", "switch the story transcript ",
                        "[We]", "[we]", "[our]", "[Our]", "[us]", "[Us]", "[They]", "[they]", "[regarding ", "[are]", "[have]", "[look]", "[see]", "rule fails",
                    )
                )
            )
            has_unresolved = g_cfg and any(
                "ram_" in l or "__" in l or "local_" in l or ("it is" in l and l.strip() not in _VALID_DTPM)
                for l in g_cfg
            )
            if (has_ctrl or has_gv_op or has_route_op or has_batch6_op or has_phrase_or_math) and not has_unresolved:
                is_pure_say = all(l.lstrip().startswith(('say "', "if ", "otherwise:")) for l in g_cfg)
                has_quoted_if = any(l.lstrip().startswith("if ") and ('"' in l or ", case insensitively" in l) for l in g_cfg)
                if is_text_prop or (is_pure_say and not has_quoted_if and not any(" and " in l for l in g_cfg) and not any(re.search(r"\d+:\d+", l) for l in g_cfg)):
                    folded = fold_inline_say(g_cfg)
                    if folded:
                        return LiftedRule(heading=heading, body_text=folded)
                if not any(l.lstrip().startswith(("while ", "repeat:", "listed in ")) or "is part of" in l or "remove " in l or "listed in " in l or "is before " in l or "is after " in l or " of the " in l for l in g_cfg):
                    cond_pre = self._lift_conditional_rule(heading, body_insts)
                    if cond_pre and cond_pre.multiline_body and any(" and " in l or " or " in l for l in cond_pre.multiline_body):
                        return cond_pre
                out_g = [
                    l if l.rstrip().endswith((":", ";", ".")) else (f"{l}." if idx_g == len(g_cfg) - 1 else f"{l};")
                    for idx_g, l in enumerate(g_cfg)
                ]
                return LiftedRule(heading=heading, multiline_body=out_g)
        except Exception:
            pass

        # Check for control flow (if the player consents)
        for i, inst in enumerate(body_insts):
            if inst.name == "callf" and len(inst.operands) >= 2 and inst.operands[1].kind == "stack":
                target_fn = inst.operands[0].val
                if target_fn == self.yes_or_no_addr:
                    if i + 1 < len(body_insts) and body_insts[i+1].name == "jz":
                        lifted = self._lift_consents_rule(heading, body_insts, i)
                        if lifted.multiline_body:
                            return lifted

        # Check for general conditional control flow (if <condition>: ... otherwise: ...)
        cond_lifted = self._lift_conditional_rule(heading, body_insts)
        if cond_lifted and cond_lifted.multiline_body:
            return cond_lifted

        # Sequential statement lifting
        statements, body_texts, end_story, last_return_val = self._lift_instruction_sequence(body_insts, heading)

        if not statements and not body_texts and not end_story and g_cfg:
            return LiftedRule(heading=heading, multiline_body=g_cfg)

        # Check for wrapper trampoline delegation if no statements or text were found
        if not statements and not body_texts and not end_story:
            if visited is None:
                visited = set()
            visited.add(routine_addr)
            if len(instructions) <= 12:
                candidate_calls = [
                    inst.operands[0].val for inst in instructions
                    if inst.name in ("callf", "callfi", "callfii")
                    and inst.operands[0].kind == "const"
                    and inst.operands[0].val not in (
                        self.db_rule_addr, 444190, 444232, 444258,
                        255836, 196769, 205114, 219266, 32921, 32946,
                        self.yes_or_no_addr, self.try_action_addr, self.move_object_addr,
                        self.set_either_or_addr, self.read_gproperty_addr, self.write_gproperty_addr,
                        self.quip_dispatcher_addr, self.quip_avail_addr
                    )
                    and inst.operands[0].val not in visited
                    and inst.operands[0].val < self.ramstart
                ]
                for target_fn in candidate_calls:
                    if target_fn < len(self.data) - 4 and self.data[target_fn] in (0xc0, 0xc1):
                        sub_res = self.lift_rule(heading, target_fn, visited=visited)
                        if sub_res and (sub_res.body_text or sub_res.code_actions or sub_res.multiline_body):
                            return sub_res

        if (statements or body_texts) and last_return_val in (1, 2):
            if heading.startswith(("Before", "Check")) and "stop the action" not in statements:
                statements.append("stop the action")
        elif (statements or body_texts) and last_return_val == 0 and heading.startswith("Instead") and "continue the action" not in statements:
            statements.append("continue the action")
        elif not statements and not body_texts:
            if heading.startswith("Does the player mean"):
                if last_return_val in (1, 2):
                    statements.append("it is likely")
                elif last_return_val == 0:
                    statements.append("it is unlikely")
            elif last_return_val in (1, 2) and not heading.startswith(("Instead", "Every turn")):
                statements.append("rule succeeds")
            elif last_return_val == 0 and heading.startswith("Check"):
                statements.append("rule fails")

        main_body_text = body_texts[0] if body_texts else None
        for extra_txt in body_texts[1:]:
            statements.append(f'say "{_safe_i7_string(extra_txt)}"')

        end_story_saying: Optional[str] = None
        end_story_finally = False
        rem_stmts: List[str] = []
        for s_item in statements:
            m_end = re.match(r'^end the story(?:\s+(finally))?\s+saying\s+"(.*)"$', s_item)
            if m_end and end_story_saying is None:
                end_story = True
                end_story_finally = bool(m_end.group(1))
                end_story_saying = m_end.group(2)
            elif s_item == "end the story finally":
                end_story = True
                end_story_finally = True
            else:
                rem_stmts.append(s_item)
        statements = rem_stmts

        return LiftedRule(
            heading=heading,
            body_text=main_body_text,
            code_actions=statements,
            end_story=end_story,
            end_story_saying=end_story_saying,
            end_story_finally=end_story_finally,
        )

    def _lift_consents_rule(self, heading: str, body_insts: List[GlulxInstruction], consents_idx: int) -> LiftedRule:
        """Lift a branching rule that asks for player consent (if the player consents)."""
        pre_strings: List[str] = []
        then_strings: List[str] = []
        else_strings: List[str] = []
        then_actions: List[str] = []
        else_actions: List[str] = []

        else_target_addr = None
        jz_inst = body_insts[consents_idx + 1]
        if jz_inst.name == "jz" and len(jz_inst.operands) >= 2:
            target_offset = jz_inst.operands[1].val
            else_target_addr = jz_inst.addr + 4 + target_offset

        in_else = False
        sim_stack: List[GlulxOperand] = []

        for i, inst in enumerate(body_insts):
            if else_target_addr and inst.addr >= else_target_addr:
                in_else = True

            if inst.name == "copy":
                src, dst = inst.operands[0], inst.operands[1]
                if dst.kind == "stack":
                    sim_stack.append(src)

            elif inst.name == "streamstr":
                str_ptr = inst.operands[0].val
                if str_ptr in self.story.all_strings:
                    s = self.story.all_strings[str_ptr].strip()
                    if s and len(s) > 1 and not s.startswith(("[", "Instead", "After", "Before", "Check", "Rule")):
                        clean_s = s.replace('"', "'")
                        if i < consents_idx:
                            pre_strings.append(clean_s)
                        elif not in_else:
                            then_strings.append(clean_s)
                        else:
                            else_strings.append(clean_s)

            elif inst.name in ("callfi", "call") and len(inst.operands) >= 2 and inst.operands[1].kind == "const" and inst.operands[1].val in self.story.all_strings:
                str_ptr = inst.operands[1].val
                s = self.story.all_strings[str_ptr].strip()
                if s and len(s) > 1 and not s.startswith(("[", "Instead", "After", "Before", "Check", "Rule")):
                    clean_s = s.replace('"', "'")
                    if i < consents_idx:
                        pre_strings.append(clean_s)
                    elif not in_else:
                        then_strings.append(clean_s)
                    else:
                        else_strings.append(clean_s)

            elif inst.name in ("callfi", "call", "callfii", "callfiii"):
                fn_addr = inst.operands[0].val
                if fn_addr in self.adj_helpers and len(inst.operands) >= 2:
                    attr_id, is_neg = self.adj_helpers[fn_addr]
                    obj_op = inst.operands[1]
                    obj_name = self.resolve_object_name(obj_op, heading)
                    if obj_name:
                        action_str = self._format_attribute_action(obj_name, attr_id, is_neg)
                        if action_str:
                            if not in_else:
                                then_actions.append(action_str)
                            else:
                                else_actions.append(action_str)

                elif fn_addr == self.move_object_addr:
                    if len(sim_stack) >= 2:
                        obj_op = sim_stack[-1]
                        dest_op = sim_stack[-2]
                        move_str = self._format_move_action(obj_op, dest_op, heading)
                        if move_str:
                            if not in_else:
                                then_actions.append(move_str)
                            else:
                                else_actions.append(move_str)
                    sim_stack.clear()

        if not then_strings and not then_actions:
            return LiftedRule(heading=heading)

        lines: List[str] = []
        for s in pre_strings:
            lines.append(f'say "{_safe_i7_string(s)}";')
        lines.append("if the player consents:")
        for s in then_strings:
            lines.append(f'\tsay "{_safe_i7_string(s)}";')
        for a in then_actions:
            lines.append(f"\t{a};")
        if else_strings or else_actions:
            lines.append("otherwise:")
            for s in else_strings:
                lines.append(f'\tsay "{_safe_i7_string(s)}";')
            for a in else_actions:
                lines.append(f"\t{a};")

        return LiftedRule(
            heading=heading,
            multiline_body=lines
        )

    def _lift_conditional_rule(self, heading: str, body_insts: List[GlulxInstruction]) -> Optional[LiftedRule]:
        """Lift a branching rule with if/otherwise control flow."""
        preamble_end_idx = 0
        for i, inst in enumerate(body_insts):
            if inst.name == "callfii" and inst.operands[0].val == self.db_rule_addr:
                preamble_end_idx = i + 1
                break

        working_insts = body_insts[preamble_end_idx:]
        conditions: List[str] = []
        target_addr = None
        first_cond_idx = -1
        last_cond_idx = -1
        i = 0

        while i < len(working_insts) - 1:
            inst1 = working_insts[i]
            inst2 = working_insts[i + 1]
            c_str = None
            c_target = None

            # Case A: parent call followed by jne/jeq
            if inst1.name in ("callfi", "call") and len(inst1.operands) >= 3 and inst1.operands[-1].kind == "stack":
                item_op = inst1.operands[1]
                if inst2.name in ("jne", "jeq") and len(inst2.operands) >= 3 and inst2.operands[1].kind == "stack":
                    holder_op = inst2.operands[0]
                    offset = inst2.operands[2].val
                    c_target = inst2.addr + 4 + offset

                    item_name = self.resolve_object_name(item_op, heading)
                    holder_name = self.resolve_object_name(holder_op, heading)
                    if item_name and holder_name:
                        if holder_name == "the player":
                            if inst2.name == "jne":
                                c_str = f"the player carries {item_name}"
                            else:
                                c_str = f"the player does not carry {item_name}"
                        else:
                            prep = "in"
                            if self.model and holder_name in self.model.things:
                                if self.model.things[holder_name].kind == "supporter":
                                    prep = "on"
                            if inst2.name == "jne":
                                c_str = f"{item_name} is {prep} {holder_name}"
                            else:
                                c_str = f"{item_name} is not {prep} {holder_name}"

            # Case B: attribute helper call followed by jz/jnz
            elif inst1.name in ("callfi", "call") and len(inst1.operands) >= 3 and inst1.operands[-1].kind == "stack":
                helper_addr = inst1.operands[0].val
                obj_op = inst1.operands[1]
                if inst2.name in ("jz", "jnz") and len(inst2.operands) >= 2 and inst2.operands[0].kind == "stack":
                    offset = inst2.operands[1].val
                    c_target = inst2.addr + 4 + offset

                    obj_name = self.resolve_object_name(obj_op, heading)
                    attr_id = self.test_attr_helpers.get(helper_addr)
                    if obj_name and attr_id is not None:
                        attr_name = self.attr_id_to_name.get(attr_id, "")
                        if attr_name:
                            if inst2.name == "jz":
                                c_str = f"{obj_name} is {attr_name}"
                            else:
                                neg = "closed" if attr_name == "open" else "unlocked" if attr_name == "locked" else "switched off" if attr_name == "switched on" else "unlit" if attr_name == "lit" else f"not {attr_name}"
                                c_str = f"{obj_name} is {neg}"

            if c_str and c_target:
                if target_addr is None:
                    target_addr = c_target
                    first_cond_idx = preamble_end_idx + i
                    last_cond_idx = preamble_end_idx + i + 1
                    conditions.append(c_str)
                    i += 2
                    continue
                elif c_target == target_addr:
                    last_cond_idx = preamble_end_idx + i + 1
                    conditions.append(c_str)
                    i += 2
                    continue
                else:
                    break
            elif conditions:
                break
            else:
                i += 1

        if not conditions or first_cond_idx == -1 or last_cond_idx == -1 or not target_addr:
            return None

        cond_str = " and ".join(conditions)

        # Pre instructions, then instructions, else instructions
        pre_insts = body_insts[preamble_end_idx : first_cond_idx]
        post_cond_insts = body_insts[last_cond_idx + 1 :]

        else_start_idx = -1
        jump_over_target = None
        for idx, inst in enumerate(post_cond_insts):
            if inst.addr >= target_addr:
                else_start_idx = idx
                break

        if else_start_idx != -1:
            prev_inst = post_cond_insts[else_start_idx - 1] if else_start_idx > 0 else None
            if prev_inst and prev_inst.name == "jump":
                then_insts = post_cond_insts[: else_start_idx - 1]
                jump_over_offset = prev_inst.operands[0].val
                jump_over_target = prev_inst.addr + 4 + jump_over_offset
                else_insts = [inst for inst in post_cond_insts[else_start_idx:] if inst.addr < jump_over_target]
            else:
                then_insts = post_cond_insts[:else_start_idx]
                else_insts = post_cond_insts[else_start_idx:]
        else:
            then_insts = post_cond_insts
            else_insts = []

        def lift_sub_block(inst_list: List[GlulxInstruction]) -> List[str]:
            stmts, btexts, end_st, _ = self._lift_instruction_sequence(inst_list, heading)
            res = list(stmts)
            for txt in btexts:
                res.append(f'say "{_safe_i7_string(txt)}"')
            if end_st and not any("end the story" in s for s in res):
                res.append("end the story")
            return res

        then_stmts = lift_sub_block(then_insts)
        else_stmts = lift_sub_block(else_insts)
        pre_stmts = lift_sub_block(pre_insts)

        if not then_stmts and not else_stmts:
            return None

        def invert_condition(c: str) -> str:
            parts = c.split(" and ")
            inv_parts = []
            for p in parts:
                if " does not carry " in p:
                    inv_parts.append(p.replace(" does not carry ", " carries "))
                elif " carries " in p:
                    inv_parts.append(p.replace(" carries ", " does not carry "))
                elif " is not " in p:
                    inv_parts.append(p.replace(" is not ", " is "))
                elif " is open" in p:
                    inv_parts.append(p.replace(" is open", " is closed"))
                elif " is closed" in p:
                    inv_parts.append(p.replace(" is closed", " is open"))
                elif " is locked" in p:
                    inv_parts.append(p.replace(" is locked", " is unlocked"))
                elif " is unlocked" in p:
                    inv_parts.append(p.replace(" is unlocked", " is locked"))
                elif " is " in p:
                    inv_parts.append(p.replace(" is ", " is not "))
                else:
                    inv_parts.append(f"not ({p})")
            return " or ".join(inv_parts)

        if not then_stmts and else_stmts:
            cond_str = invert_condition(cond_str)
            then_stmts = else_stmts
            else_stmts = []

        if not then_stmts:
            then_stmts = ["do nothing"]

        lines: List[str] = []
        for s in pre_stmts:
            lines.append(f"{s};")
        lines.append(f"if {cond_str}:")
        for s in then_stmts:
            lines.append(f"\t{s};")
        if else_stmts:
            lines.append("otherwise:")
            for s in else_stmts:
                lines.append(f"\t{s};")

        return LiftedRule(heading=heading, multiline_body=lines)

    def _format_move_action(self, obj_op: GlulxOperand, dest_op: GlulxOperand, heading: str) -> Optional[str]:
        """Format an object movement into an Inform 7 phrase."""
        obj_name = self.resolve_object_name(obj_op, heading)
        dest_name = self.resolve_object_name(dest_op, heading)

        if not obj_name or not dest_name:
            return None

        target_obj = f"({obj_name})" if " to " in obj_name else obj_name
        if dest_name == "the player":
            return f"now the player carries {obj_name}"
        if dest_name == "the location":
            return f"move {target_obj} to the location"
        if obj_name == "the player":
            return f"move the player to {dest_name}"
        return f"move {target_obj} to {dest_name}"

    def _format_attribute_action(self, obj_name: str, attr_id: int, is_negated: bool) -> Optional[str]:
        """Format an attribute modification into an Inform 7 phrase."""
        attr_map = {
            2: ("wearable", "not wearable"),
            3: ("undescribed", "described"),
            6: ("edible", "inedible"),
            7: ("enterable", "not enterable"),
            8: ("lit", "unlit"),
            9: ("lockable", "not lockable"),
            10: ("locked", "unlocked"),
            11: ("handled", "not handled"),
            12: ("switched on", "switched off"),
            13: ("open", "closed"),
            14: ("openable", "not openable"),
            15: ("scenery", "not scenery"),
            16: ("fixed in place", "portable"),
            18: ("switchable", "not switchable"),
            20: ("transparent", "opaque"),
            22: ("worn", "not worn"),
            32: ("pushable between rooms", "not pushable between rooms"),
        }

        if attr_id == 8:
            is_rm = obj_name == "the location" or (
                self.model and any(r.lower() == obj_name.lower().removeprefix("the ") for r in getattr(self.model, "rooms", {}))
            )
            if is_rm:
                return f"now {obj_name} is dark" if is_negated else f"now {obj_name} is lighted"
            return f"now {obj_name} is unlit" if is_negated else f"now {obj_name} is lit"

        if attr_id in attr_map:
            pos_term, neg_term = attr_map[attr_id]
            chosen = neg_term if is_negated else pos_term
            return f"now {obj_name} is {chosen}"

        attr_name = None
        if attr_id in self.story.custom_attributes:
            attr_name = self.story.custom_attributes[attr_id]
        elif 0 <= attr_id < len(self.story.attribute_names):
            cand = self.story.attribute_names[attr_id]
            if cand and not cand.startswith("attr_") and cand not in ("absent", "workflag", "workflag2", "mentioned"):
                attr_name = cand

        if attr_name:
            attr_name = attr_name.replace("_", " ")
            if attr_name in ("ambigpluralname", "ambiguously plural"):
                return f"now {obj_name} is not ambiguously plural" if is_negated else f"now {obj_name} is ambiguously plural"
            if attr_name == "concealed":
                return f"now {obj_name} is described" if is_negated else f"now {obj_name} is undescribed"
            if attr_name == "clothing":
                return f"now {obj_name} is not wearable" if is_negated else f"now {obj_name} is wearable"
            if attr_name == "static":
                return f"now {obj_name} is portable" if is_negated else f"now {obj_name} is fixed in place"
            if attr_name == "moved":
                return f"now {obj_name} is not handled" if is_negated else f"now {obj_name} is handled"
            if attr_name == "on":
                return f"now {obj_name} is switched off" if is_negated else f"now {obj_name} is switched on"
            if attr_name == "light":
                is_rm = obj_name == "the location" or (
                    self.model and any(r.lower() == obj_name.lower().removeprefix("the ") for r in getattr(self.model, "rooms", {}))
                )
                if is_rm:
                    return f"now {obj_name} is dark" if is_negated else f"now {obj_name} is lighted"
                return f"now {obj_name} is unlit" if is_negated else f"now {obj_name} is lit"
            if is_negated:
                return f"now {obj_name} is not {attr_name}"
            return f"now {obj_name} is {attr_name}"

        return None
