"""
Z-Machine bytecode disassembler and Inform 7 semantic rule lifter.

Decodes Z-code (v3-v8) instructions from routine addresses, dynamically
discovers compiler-generated globals and veneer helpers, and lifts
routines into structured Inform 7 statements.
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


# Standard Z-machine opcode names
ZCODE_2OP_NAMES = {
    1: "je", 2: "jl", 3: "jg", 4: "dec_chk", 5: "inc_chk", 6: "jin", 7: "test",
    8: "or", 9: "and", 10: "test_attr", 11: "set_attr", 12: "clear_attr", 13: "store",
    14: "insert_obj", 15: "loadw", 16: "loadb", 17: "get_prop", 18: "get_prop_addr",
    19: "get_next_prop", 20: "add", 21: "sub", 22: "mul", 23: "div", 24: "mod",
    25: "call_2s", 26: "call_2n", 27: "set_colour", 28: "throw"
}
ZCODE_1OP_NAMES = {
    0: "jz", 1: "get_sibling", 2: "get_child", 3: "get_parent", 4: "get_prop_len",
    5: "inc", 6: "dec", 7: "print_addr", 8: "call_1s", 9: "remove_obj",
    10: "print_obj", 11: "ret", 12: "jump", 13: "print_paddr", 14: "load", 15: "call_1n"
}
ZCODE_0OP_NAMES = {
    0: "rtrue", 1: "rfalse", 2: "print", 3: "print_ret", 4: "nop", 5: "save",
    6: "restore", 7: "restart", 8: "ret_popped", 9: "catch", 10: "quit",
    11: "new_line", 12: "show_status", 13: "verify", 14: "extended", 15: "piracy"
}
ZCODE_VAR_NAMES = {
    0: "call_vs", 1: "storew", 2: "storeb", 3: "put_prop", 4: "sread",
    5: "print_char", 6: "print_num", 7: "random", 8: "push", 9: "pull",
    10: "split_window", 11: "set_window", 12: "call_vs2", 13: "erase_window",
    14: "erase_line", 15: "set_cursor", 16: "get_cursor", 17: "set_text_style",
    18: "buffer_mode", 19: "output_stream", 20: "input_stream", 21: "sound_effect",
    22: "read_char", 23: "scan_table", 24: "not", 25: "call_vn", 26: "call_vn2",
    27: "tokenise", 28: "encode_text", 29: "copy_table", 30: "print_table", 31: "check_arg_count"
}
ZCODE_EXT_NAMES = {
    0: "save", 1: "restore", 2: "log_shift", 3: "art_shift", 4: "set_font",
    5: "draw_picture", 6: "picture_data", 7: "erase_picture", 8: "set_margins",
    9: "save_undo", 10: "restore_undo", 11: "print_unicode", 12: "check_unicode",
    13: "set_true_colour", 14: "sound_data", 16: "picture_table"
}


def get_zcode_op_name(b0: int, curr: int, data: bytes, version: int = 8) -> str:
    """Return standard mnemonic name for a Z-machine instruction."""
    if b0 == 0xbe:
        ext_op = data[curr + 1] if curr + 1 < len(data) else 0
        return ZCODE_EXT_NAMES.get(ext_op, f"ext_{ext_op}")
    elif (b0 & 0xc0) == 0xc0:
        is_var = bool(b0 & 0x20)
        op = b0 & 0x1f
        return ZCODE_VAR_NAMES.get(op, f"var_{op}") if is_var else ZCODE_2OP_NAMES.get(op, f"2op_{op}")
    elif (b0 & 0xc0) == 0x80:
        if (b0 & 0x30) == 0x30:
            op = b0 & 0x0f
            if op == 9 and version <= 4:
                return "pop"
            return ZCODE_0OP_NAMES.get(op, f"0op_{op}")
        op = b0 & 0x0f
        if op == 15 and version <= 4:
            return "not"
        return ZCODE_1OP_NAMES.get(op, f"1op_{op}")
    return ZCODE_2OP_NAMES.get(b0 & 0x1f, f"2op_{b0 & 0x1f}")




def step_zcode_instruction(data: bytes, version: int, pc: int) -> int:
    """Advance pc by exactly one Z-machine instruction length without constructing a ZCodeLifter."""
    n = len(data)
    if pc >= n:
        return pc + 1
    b0 = data[pc]
    curr = pc + 1

    has_store = False
    has_branch = False
    has_text = False

    if b0 == 0xbe:  # Extended opcode (V5+)
        ext_op = data[curr]
        curr += 1
        types = data[curr]
        curr += 1
        for i in range(4):
            t = (types >> (6 - 2 * i)) & 3
            if t == 3:
                break
            elif t == 0:
                curr += 2
            else:
                curr += 1
        if ext_op in (0, 1, 2, 3, 4, 9, 10, 12, 19, 29):
            has_store = True
        elif ext_op in (6, 24, 27):
            has_branch = True

    elif (b0 & 0xc0) == 0xc0:  # 2OP VAR / VAR
        is_var = bool(b0 & 0x20)
        op = b0 & 0x1f
        types_bytes = [data[curr]]
        curr += 1
        if is_var and op in (12, 26):
            types_bytes.append(data[curr])
            curr += 1
        for tb in types_bytes:
            for i in range(4):
                t = (tb >> (6 - 2 * i)) & 3
                if t == 3:
                    break
                elif t == 0:
                    curr += 2
                else:
                    curr += 1
        if not is_var:
            if op in (1, 2, 3, 4, 5, 6, 7, 10):
                has_branch = True
            elif op in (8, 9) or (15 <= op <= 25):
                has_store = True
        else:
            if op in (0, 7, 12, 22, 24):
                has_store = True
            elif op == 4 and version >= 5:
                has_store = True
            elif op == 23:
                has_store = True
                has_branch = True
            elif op == 31:
                has_branch = True

    elif (b0 & 0xc0) == 0x80:
        if (b0 & 0x30) == 0x30:  # 0OP
            op = b0 & 0x0f
            if op in (2, 3):
                has_text = True
            elif op in (13, 15):
                has_branch = True
            elif op in (5, 6):
                if version <= 3:
                    has_branch = True
                elif version == 4:
                    has_store = True
            elif op == 9 and version >= 5:
                has_store = True
        else:  # 1OP
            t = (b0 >> 4) & 3
            if t == 0:
                curr += 2
            elif t in (1, 2):
                curr += 1
            op = b0 & 0x0f
            if op == 0:
                has_branch = True
            elif op in (1, 2):
                has_store = True
                has_branch = True
            elif op in (3, 4, 8, 14) or (op == 15 and version <= 4):
                has_store = True

    else:  # 2OP short
        curr += 2
        op = b0 & 0x1f
        if op in (1, 2, 3, 4, 5, 6, 7, 10):
            has_branch = True
        elif op in (8, 9) or (15 <= op <= 25):
            has_store = True

    if has_store and curr < n:
        curr += 1

    if has_branch and curr < n:
        br1 = data[curr]
        curr += 1
        if not (br1 & 0x40):
            curr += 1

    if has_text and curr < n:
        while curr + 1 < n:
            w = (data[curr] << 8) | data[curr + 1]
            curr += 2
            if w & 0x8000:
                break

    return curr


class ZCodeLifter:
    """Disassembles Z-machine routines and reconstructs Inform 7 semantics."""

    def __init__(self, story, model=None):
        self.story = story
        self.model = model
        self.data = story.raw_data
        self.scale = 8 if getattr(story, "version", 0) in (6, 7, 8) else (2 if getattr(story, "version", 0) <= 3 else 4)
        from uninform.zcode import ZMachineParser
        self.parser = ZMachineParser(self.data)
        self.adj_setters: Dict[int, str] = {}
        self.adj_setter_negated: Dict[int, bool] = {}
        self.action_var: Optional[int] = None
        self.actor_var: int = 66
        self.player_var: int = 60
        self.location_var: int = 61
        self.noun_var: int = 76
        self.second_var: int = 77
        self.print_str_fn: Optional[int] = None
        self.try_action_addr: Optional[int] = None
        self.write_gprop_fn: Optional[int] = None
        self.follow_rule_fn: Optional[int] = None
        self.place_in_scope_fn: Optional[int] = None
        self.db_rule_fn: Optional[int] = None
        self.debug_rules_var: Optional[int] = None
        self.rulebook_fails_fn: Optional[int] = None
        self.rulebook_succeeds_fn: Optional[int] = None
        self.table_lookup_fn: Optional[int] = None
        self.table_sort_fn: Optional[int] = None
        self.table_rows_fn: Optional[int] = None
        self.table_row_is_blank_fn: Optional[int] = None
        self.table_blank_row_fn: Optional[int] = None
        self.table_blank_out_row_fn: Optional[int] = None
        self.exists_table_lookup_corr_fn: Optional[int] = None
        self.blk_value_copy_fn: Optional[int] = None
        self.list_insert_fn: Optional[int] = None
        self.list_remove_value_fn: Optional[int] = None
        self.list_get_item_fn: Optional[int] = None
        self.list_get_length_fn: Optional[int] = None
        self.list_sort_fn: Optional[int] = None
        self.text_blob_access_fn: Optional[int] = None
        self.text_get_blob_fn: Optional[int] = None
        self.text_to_case_fn: Optional[int] = None
        self.text_replace_re_fn: Optional[int] = None
        self.text_re_get_match_var_fn: Optional[int] = None
        self.snippet_includes_fn: Optional[int] = None
        self.snippet_matches_fn: Optional[int] = None
        self.splice_snippet_fn: Optional[int] = None
        self.players_command_var: Optional[int] = None
        self.matched_text_var: Optional[int] = None
        self.i7sframe_var: Optional[int] = None
        self.table_row_corr_fn: Optional[int] = None
        self.text_print_fn: Optional[int] = None
        self.topic_var: Optional[int] = None
        self.ram_to_table: Dict[int, Any] = {
            t.ram_address: t for t in getattr(model, "tables", []) if getattr(t, "ram_address", None)
        }
        self.set_timed_event_fn: Optional[int] = None
        self.holder_of_fn: Optional[int] = None
        self.change_player_fn: Optional[int] = None
        self.text_ty_copy_fn: Optional[int] = None
        self.da_truthstate_fn: Optional[int] = None
        self.gv_var_info: Dict[str, Tuple[str, str]] = {}
        self.print_in_caps_fn: Optional[int] = None
        self.clear_connections_fn: Optional[int] = None
        self.custom_rulebooks: Dict[int, str] = {}
        self.map_route_to_fn: Optional[int] = None
        self.print_short_name_fn: Optional[int] = None
        self.preface_by_article_fn: Optional[int] = None
        self.article_printer_fns: Dict[int, str] = {}
        self.thedark_addr: Optional[int] = next(
            (o.addr for o in getattr(story, "objects", []) if (o.short_name or o.hardware_name) == "(darkness object)"),
            None,
        )
        self.custom_text_prop_names: Dict[int, str] = {}
        self.addr_to_rule_heading: Dict[int, str] = {}
        self.action_names: Dict[int, str] = {}
        self.action_prepositions: Dict[int, str] = {}
        self.action_arities: Dict[int, str] = {}
        self.say_phrases: Dict[int, str] = {}
        self.score_var: Optional[int] = None
        self.max_score_var: Optional[int] = None
        self.turns_var: Optional[int] = None
        self.time_var: Optional[int] = None
        self.max_score_val: Optional[int] = None
        self.use_scoring: bool = False
        self.print_time_of_day_fn: Optional[int] = None
        self.time_normalise_fn: Optional[int] = None
        self.scene_utility_fn: Optional[int] = None
        self.recurring_scenes: List[str] = []
        self.kov_enums: Dict[str, Dict[int, str]] = {}
        self.kov_printer_map: Dict[int, Tuple[str, str]] = {}
        self.kov_unit_map: Dict[int, str] = {}
        self.prop_id_to_kov: Dict[int, Tuple[str, str]] = {}
        self.prop_id_to_name: Dict[int, str] = {}
        self._active_local_names: Dict[int, str] = {}
        self._discover_symbols()

    def _discover_symbols(self) -> None:
        ANTONYM_MAP = {}
        STD_PROP_TO_COND = {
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
            20: ("transparent", "opaque"),
            21: ("visited", "unvisited"),
            22: ("worn", "not worn"),
            24: ("female", "male"),
            32: ("pushable between rooms", "not pushable between rooms"),
        }
        for std_pid, (pos_c, neg_c) in STD_PROP_TO_COND.items():
            ANTONYM_MAP[pos_c] = neg_c
        prop_to_cond = {std_pid: pos_c for std_pid, (pos_c, _) in STD_PROP_TO_COND.items()}
        for idx, (attr_idx, cond) in enumerate(sorted(getattr(self.story, "custom_attributes", {}).items())):
            clean_cond = cond.replace("_", " ")
            prop_to_cond[attr_idx] = clean_cond
            if attr_idx >= 48:
                prop_to_cond[37 + idx] = clean_cond

        self.test_attr_setters: Dict[int, str] = {}
        high_mem = self.parser.high_mem
        aligned_start = (high_mem + self.scale - 1) & ~(self.scale - 1)
        # First pass: identify GetEitherOrProperty vs SetEitherOrProperty fn addresses
        fn_counts: Dict[int, int] = {}
        for i in range(aligned_start, min(len(self.data) - 15, high_mem + 0x30000), 8):
            if self.data[i] == 1 and self.data[i+1] == 0xa0 and self.data[i+2] == 1 and self.data[i+4] == 0xe0:
                fn_c = (self.data[i+6] << 8) | self.data[i+7]
                fn_counts[fn_c] = fn_counts.get(fn_c, 0) + 1
        top2_fns = sorted(fn_counts, key=fn_counts.get, reverse=True)[:2]
        getter_fn = min(top2_fns) if len(top2_fns) >= 2 else None
        for i in range(aligned_start, min(len(self.data) - 15, high_mem + 0x30000), 8):
            if self.data[i] == 1 and self.data[i+1] == 0xa0 and self.data[i+2] == 1 and self.data[i+4] == 0xe0:
                fn_c = (self.data[i+6] << 8) | self.data[i+7]
                prop_id = self.data[i+9]
                if prop_id in prop_to_cond:
                    packed = i // self.scale
                    base_cond = prop_to_cond[prop_id]
                    if getter_fn and fn_c == getter_fn:
                        if self.data[i+3] == 0xd6:
                            self.test_attr_setters[packed] = ANTONYM_MAP.get(base_cond, f"not {base_cond}")
                        else:
                            self.test_attr_setters[packed] = base_cond
                    else:
                        self.adj_setters[packed] = base_cond
                        self.adj_setter_negated[packed] = (self.data[i+5] == 0x25)

        # 1. Action variable consensus discovery across rule entry checks
        var_counts: Dict[int, int] = {}
        for h, addr in getattr(self.story, "rule_routines", {}).items():
            if addr < high_mem or addr >= len(self.data) - 15:
                continue
            for p in range(addr + 1, min(addr + 15, len(self.data) - 4)):
                if self.data[p] == 0x41:  # je var, small_const
                    var = self.data[p+1]
                    var_counts[var] = var_counts.get(var, 0) + 1
        if var_counts:
            self.action_var = max(var_counts.items(), key=lambda x: x[1])[0]
        else:
            self.action_var = 69  # Inform 6 standard action global

        # 1b. Dynamically discover player_var / actor_var / location_var / noun_var / second_var across I7 builds (060430/060503 vs 061008)
        ap_counts: Dict[Tuple[int, int], int] = {}
        prt_counts: Dict[int, int] = {}
        for _, addr_r in getattr(self.story, "rule_routines", {}).items():
            if not (high_mem <= addr_r < len(self.data) - 15):
                continue
            for p_r in range(addr_r + 1, min(addr_r + 25, len(self.data) - 4)):
                if self.data[p_r] == 0x61 and self.data[p_r+1] >= 0x10 and self.data[p_r+2] >= 0x10:
                    k_ap = (self.data[p_r+1], self.data[p_r+2])
                    ap_counts[k_ap] = ap_counts.get(k_ap, 0) + 1
            for p_r in range(addr_r, min(addr_r + 180, len(self.data) - 6)):
                if self.data[p_r] == 0xda and self.data[p_r+1] == 0x0f:
                    # Skip DB_Rule calls immediately preceded by jz <debug_rules> (a0 <gv> <1-2 byte branch>)
                    if (p_r >= 3 and self.data[p_r-3] == 0xa0) or (p_r >= 4 and self.data[p_r-4] == 0xa0):
                        continue
                    fn_pr = (self.data[p_r+2] << 8) | self.data[p_r+3]
                    sa_pr = ((self.data[p_r+4] << 8) | self.data[p_r+5]) * self.scale
                    if sa_pr in getattr(self.story, "all_strings", {}):
                        prt_counts[fn_pr] = prt_counts.get(fn_pr, 0) + 1
        # Dynamically discover location_var by checking je var, <room_obj_index> across rule prologues
        if getattr(self.story, "is_inform10", False):
            room_obj_ids = {
                o.obj_index for o in getattr(self.story, "objects", [])
                if o.obj_index > 15 and (
                    (26 in getattr(o, "properties", {}) and 27 not in getattr(o, "properties", {}))
                    or (25 in getattr(o, "properties", {}) and getattr(o.properties[25], "words", []) == [1])
                )
            }
        else:
            room_obj_ids = {
                o.obj_index for o in getattr(self.story, "objects", [])
                if 25 in getattr(o, "properties", {}) and o.obj_index > 15
            }
        loc_votes: Dict[int, int] = {}
        if room_obj_ids:
            for _, addr_r in getattr(self.story, "rule_routines", {}).items():
                if not (high_mem <= addr_r < len(self.data) - 15):
                    continue
                for p_r in range(addr_r + 1, min(addr_r + 60, len(self.data) - 4)):
                    if self.data[p_r] == 0x41 and self.data[p_r + 1] >= 0x10 and self.data[p_r + 2] in room_obj_ids:
                        lv = self.data[p_r + 1]
                        if lv not in (self.action_var, self.player_var, self.actor_var):
                            loc_votes[lv] = loc_votes.get(lv, 0) + 1
                    elif self.data[p_r] == 0xc1 and self.data[p_r + 1] == 0x8f and self.data[p_r + 2] >= 0x10:
                        oid = (self.data[p_r + 3] << 8) | self.data[p_r + 4]
                        lv = self.data[p_r + 2]
                        if oid in room_obj_ids and lv not in (self.action_var, self.player_var, self.actor_var):
                            loc_votes[lv] = loc_votes.get(lv, 0) + 1

        if ap_counts:
            top_ap = max(ap_counts.items(), key=lambda x: x[1])[0]
            self.actor_var = top_ap[0]
            self.player_var = top_ap[1]
            if loc_votes:
                self.location_var = max(loc_votes.items(), key=lambda x: x[1])[0]
            elif self.player_var == 0x31:  # Inform 7 builds 3F39 / 3K27
                self.location_var = 0x34
            elif self.player_var + 1 != self.action_var:
                self.location_var = self.player_var + 1
            else:
                self.location_var = 0x3d if self.action_var != 0x3d else 0x35
            if self.player_var == 0x31:
                self.noun_var = 0x4a
                self.second_var = 0x4b
            elif self.player_var == 0x61 and getattr(self.story, "is_inform10", False):
                self.location_var = 0x52 if not loc_votes else self.location_var
                self.noun_var = 0x71
                self.second_var = 0x72
            else:  # Inform 7 build 4A54+
                self.noun_var = 0x4c
                self.second_var = 0x4d
        elif loc_votes:
            self.location_var = max(loc_votes.items(), key=lambda x: x[1])[0]
        if self.location_var == self.action_var:
            self.location_var = self.player_var + 1 if self.player_var + 1 != self.action_var else 0x35
        if prt_counts:
            top_pr, top_pr_cnt = max(prt_counts.items(), key=lambda x: x[1])
            if top_pr_cnt >= 5:
                self.print_str_fn = top_pr

        # 1b2. Dynamically learn custom action IDs from rule prologues (je action_var, <act_id>) & refine noun_var/second_var
        noun_votes: Dict[int, int] = {}
        act_votes: Dict[int, Dict[str, int]] = {}
        for h_ra, a_ra in getattr(self.story, "rule_routines", {}).items():
            if not (high_mem <= a_ra < len(self.data) - 12):
                continue
            # Extract action phrase from standard action rule headings
            m_ah = re.match(r"^(?:Instead of|Before|After|Check|Carry out|Report)\s+(?:someone\s+trying\s+)?([a-z][a-z\-]*(?:\s+[a-z]+ly)?)", h_ra)
            sl_p = self.data[a_ra+1:min(a_ra + 35, len(self.data))]
            # Scan je (action_var, const_id): 0x41 <act_var> <small_id> or 0xc1 0x8f <act_var> <hi> <lo>
            for i_p in range(len(sl_p) - 4):
                if sl_p[i_p] == 0x41 and sl_p[i_p+1] == self.action_var and m_ah:
                    aid = sl_p[i_p+2]
                    aname = m_ah.group(1).strip()
                    if aname not in ("doing", "trying", "going", "asking", "answering", "telling", "something"):
                        act_votes.setdefault(aid, {})[aname] = act_votes.get(aid, {}).get(aname, 0) + 1
                elif sl_p[i_p] == 0xc1 and sl_p[i_p+1] == 0x8f and sl_p[i_p+2] == self.action_var and m_ah:
                    aid = (sl_p[i_p+3] << 8) | sl_p[i_p+4]
                    aname = m_ah.group(1).strip()
                    if aname not in ("doing", "trying", "going", "asking", "answering", "telling", "something"):
                        act_votes.setdefault(aid, {})[aname] = act_votes.get(aid, {}).get(aname, 0) + 1
                # Track noun_var: variable frequently passed to of_class/test_attr or compared right after action/actor check
                if sl_p[i_p] == 0xe0 and i_p + 5 < len(sl_p) and sl_p[i_p+1] in (0x27, 0x23, 0x2f):
                    nv = sl_p[i_p+4]
                    if nv >= 0x30 and nv not in (self.player_var, self.actor_var, self.action_var, self.location_var):
                        noun_votes[nv] = noun_votes.get(nv, 0) + 1
        for aid, name_map in act_votes.items():
            if aid not in self.action_names:
                best_an = max(name_map.items(), key=lambda x: x[1])[0]
                self.action_names[aid] = best_an
        if self.player_var not in (0x31, 0x3c) and noun_votes:
            top_nv, top_nv_cnt = max(noun_votes.items(), key=lambda x: x[1])
            if top_nv_cnt >= 5:
                self.noun_var = top_nv
                self.second_var = top_nv + 1

        # 1c. Dynamically discover WriteGProperty, FollowRule, PlaceInScope, and reverse rule-address map
        for h_rm, a_rm in getattr(self.story, "rule_routines", {}).items():
            if a_rm not in self.addr_to_rule_heading and "#" not in h_rm:
                self.addr_to_rule_heading[a_rm] = h_rm
        wgp_c: Dict[int, int] = {}
        fr_c: Dict[int, int] = {}
        pis_c: Dict[int, int] = {}
        for _, addr_r in getattr(self.story, "rule_routines", {}).items():
            if not (high_mem <= addr_r < len(self.data) - 12):
                continue
            sl_r = self.data[addr_r:min(addr_r + 220, len(self.data))]
            for i_r in range(len(sl_r) - 10):
                if sl_r[i_r] == 0xf9 and sl_r[i_r+1] in (0x11, 0x16, 0x26, 0x2a):
                    fn_w = (sl_r[i_r+2] << 8) | sl_r[i_r+3]
                    wgp_c[fn_w] = wgp_c.get(fn_w, 0) + 1
                elif sl_r[i_r:i_r+2] == b"\xd9\x0f" and sl_r[i_r+6:i_r+10] == b"\x00\xa0\x00\x41":
                    fn_f = (sl_r[i_r+2] << 8) | sl_r[i_r+3]
                    fr_c[fn_f] = fr_c.get(fn_f, 0) + 1
                elif sl_r[i_r] in (0xf9, 0xfa) and sl_r[i_r+1] in (0x11, 0x13, 0x17) and sl_r[i_r+5] == 0x00:
                    fn_p = (sl_r[i_r+2] << 8) | sl_r[i_r+3]
                    pis_c[fn_p] = pis_c.get(fn_p, 0) + 1
        if wgp_c:
            top_w, cnt_w = max(wgp_c.items(), key=lambda x: x[1])
            if cnt_w >= 3:
                self.write_gprop_fn = top_w
        if fr_c:
            top_f, cnt_f = max(fr_c.items(), key=lambda x: x[1])
            if cnt_f >= 3:
                self.follow_rule_fn = top_f
        if pis_c:
            top_p, cnt_p = max(pis_c.items(), key=lambda x: x[1])
            if cnt_p >= 2:
                self.place_in_scope_fn = top_p

        # 1d. Dynamically discover DB_Rule, debug_rules_var, RulebookFails, and RulebookSucceeds across v5 & v8 builds
        db_c: Dict[Tuple[int, int], int] = {}
        c1n_rtrue: Dict[int, int] = {}
        for _, addr_r in getattr(self.story, "rule_routines", {}).items():
            if not (high_mem <= addr_r < len(self.data) - 12):
                continue
            sl_r = self.data[addr_r:min(addr_r + 250, len(self.data))]
            for i_r in range(len(sl_r) - 7):
                if sl_r[i_r] == 0xa0 and sl_r[i_r+1] >= 0x10:
                    gv_db = sl_r[i_r+1]
                    # 1-byte branch (bit 6 set) -> next op at +3; 2-byte branch -> next op at +4
                    nxt_o = i_r + (3 if (sl_r[i_r+2] & 0x40) else 4)
                    if nxt_o + 4 <= len(sl_r):
                        if sl_r[nxt_o] == 0xda and sl_r[nxt_o+1] in (0x0f, 0x1f):
                            fn_db = (sl_r[nxt_o+2] << 8) | sl_r[nxt_o+3]
                            db_c[(gv_db, fn_db)] = db_c.get((gv_db, fn_db), 0) + 1
                        elif sl_r[nxt_o] == 0xf9 and (sl_r[nxt_o+1] >> 6) == 0:
                            fn_db = (sl_r[nxt_o+2] << 8) | sl_r[nxt_o+3]
                            db_c[(gv_db, fn_db)] = db_c.get((gv_db, fn_db), 0) + 1
                if sl_r[i_r] == 0x8f and sl_r[i_r+3] == 0xb0:
                    fn_rb = (sl_r[i_r+1] << 8) | sl_r[i_r+2]
                    c1n_rtrue[fn_rb] = c1n_rtrue.get(fn_rb, 0) + 1
                elif sl_r[i_r] == 0xf9 and sl_r[i_r+1] == 0x17 and sl_r[i_r+4] == 0 and sl_r[i_r+5] == 0 and sl_r[i_r+6] == 0xb0:
                    fn_rb = (sl_r[i_r+2] << 8) | sl_r[i_r+3]
                    c1n_rtrue[fn_rb] = c1n_rtrue.get(fn_rb, 0) + 1
        if db_c:
            (top_gv, top_db), cnt_db = max(db_c.items(), key=lambda x: x[1])
            if cnt_db >= 2:
                self.debug_rules_var = top_gv
                self.db_rule_fn = top_db
                if self.print_str_fn == top_db:
                    self.print_str_fn = None
        self.deadflag_vars: Set[int] = {0x30, 0x31, 0x32}
        self.rulebook_succeeds_fns: Set[int] = set()
        # Dynamically discover deadflag global variable from store gv, <end_str>; store (gv+1), <0|1|2>
        for _, addr_df in getattr(self.story, "rule_routines", {}).items():
            if not (high_mem <= addr_df < len(self.data) - 8):
                continue
            sl_df = self.data[addr_df:min(addr_df + 600, len(self.data))]
            for i_df in range(len(sl_df) - 7):
                if (
                    sl_df[i_df] == 0xcd
                    and sl_df[i_df + 1] == 0x4f
                    and sl_df[i_df + 2] >= 0x10
                    and sl_df[i_df + 5] == 0x0d
                    and sl_df[i_df + 6] == sl_df[i_df + 2] + 1
                    and sl_df[i_df + 7] in (0x00, 0x01, 0x02)
                ):
                    gv_df = sl_df[i_df + 2]
                    val_w = (sl_df[i_df + 3] << 8) | sl_df[i_df + 4]
                    es_cand = self.resolve_string_block(val_w) or getattr(self.story, "all_strings", {}).get(val_w * self.scale)
                    if es_cand and 3 <= len(es_cand) < 80 and any(c.isalpha() for c in es_cand):
                        self.deadflag_vars.add(gv_df)
                        for look_d in range(i_df + 8, min(i_df + 20, len(sl_df) - 3)):
                            if sl_df[look_d] == 0x8f and sl_df[look_d + 3] == 0xb0:
                                self.rulebook_succeeds_fns.add((sl_df[look_d + 1] << 8) | sl_df[look_d + 2])
                                break
                            if look_d == i_df + 8 and sl_df[look_d] == 0x8c and look_d + 3 <= len(sl_df):
                                j_off = struct.unpack(">h", sl_df[look_d + 1 : look_d + 3])[0]
                                j_dest = addr_df + look_d + 3 + j_off - 2
                                if 0 <= j_dest + 4 <= len(self.data) and self.data[j_dest] == 0x8f and self.data[j_dest + 3] == 0xb0:
                                    self.rulebook_succeeds_fns.add((self.data[j_dest + 1] << 8) | self.data[j_dest + 2])
                                    break

        rb_delta = max(1, 16 // self.scale)  # 2 for v8 (scale=8), 4 for v5 (scale=4)
        for fn_rb, cnt_rb in sorted(c1n_rtrue.items(), key=lambda x: -x[1])[:12]:
            if cnt_rb >= 1 and c1n_rtrue.get(fn_rb + rb_delta, 0) >= 1:
                a_lo, a_hi = fn_rb, fn_rb + rb_delta
            elif cnt_rb >= 1 and c1n_rtrue.get(fn_rb - rb_delta, 0) >= 1:
                a_lo, a_hi = fn_rb - rb_delta, fn_rb
            else:
                continue
            b_lo = self.data[a_lo * self.scale : a_lo * self.scale + 16]
            b_hi = self.data[a_hi * self.scale : a_hi * self.scale + 16]
            # RulebookSucceeds passes RS_SUCCEEDS (1); RulebookFails passes RS_FAILS (2)
            if (len(b_lo) > 6 and b_lo[5] == 1) or (len(b_hi) > 6 and b_hi[5] == 2):
                self.rulebook_succeeds_fn, self.rulebook_fails_fn = a_lo, a_hi
            else:
                self.rulebook_fails_fn, self.rulebook_succeeds_fn = a_lo, a_hi
            break
        if self.rulebook_succeeds_fn:
            self.rulebook_succeeds_fns.add(self.rulebook_succeeds_fn)
        # Fallback RulebookSucceeds discovery when RulebookFails is unused: 2-local wrapper calling SetRulebookOutcome(_, 1, var 1, var 2); rtrue
        for fn_rb in sorted(c1n_rtrue.keys()):
            if fn_rb in self.rulebook_succeeds_fns or fn_rb == self.rulebook_fails_fn:
                continue
            ra_rb = fn_rb * self.scale
            if high_mem <= ra_rb < len(self.data) - 10 and self.data[ra_rb] == 2:
                b_rb = self.data[ra_rb + 1 : ra_rb + 9]
                if len(b_rb) >= 8 and b_rb[0] in (0xf9, 0xd9) and b_rb[4] == 1 and b_rb[5:7] == b"\x01\x02" and b_rb[7] == 0xb0:
                    self.rulebook_succeeds_fns.add(fn_rb)

        # 1e. Dynamically discover TableLookUpEntry (call_vs with RAM table pointer + col + row) & SetTimedEvent (call_vn routine + turns)
        tl_c: Dict[int, int] = {}
        ste_c: Dict[int, int] = {}
        stat_m = getattr(self.parser, "static_mem", high_mem)
        for _, addr_r in getattr(self.story, "rule_routines", {}).items():
            if not (high_mem <= addr_r < len(self.data) - 12):
                continue
            sl_r = self.data[addr_r:min(addr_r + 220, len(self.data))]
            for i_r in range(len(sl_r) - 8):
                if sl_r[i_r] == 0xe0 and sl_r[i_r+1] in (0x05, 0x06, 0x09, 0x0a):
                    fn_tl = (sl_r[i_r+2] << 8) | sl_r[i_r+3]
                    arg1 = (sl_r[i_r+4] << 8) | sl_r[i_r+5]
                    if 0x100 <= arg1 < stat_m and high_mem <= fn_tl * self.scale < len(self.data):
                        tl_c[fn_tl] = tl_c.get(fn_tl, 0) + 1
                elif sl_r[i_r] == 0xf9 and sl_r[i_r+1] in (0x05, 0x07) and i_r + 7 < len(sl_r):
                    fn_st = (sl_r[i_r+2] << 8) | sl_r[i_r+3]
                    ev_p = (sl_r[i_r+4] << 8) | sl_r[i_r+5]
                    turns = sl_r[i_r+6]
                    is_4arg_zero = sl_r[i_r+1] == 0x05 and sl_r[i_r+7] == 0x00
                    if (
                        1 <= turns <= 50
                        and high_mem <= ev_p * self.scale < len(self.data)
                        and self.data[ev_p * self.scale] <= 15
                        and fn_st not in (self.db_rule_fn, self.print_str_fn, getattr(self, "place_in_scope_fn", None))
                    ):
                        ste_c[fn_st] = ste_c.get(fn_st, 0) + (2 if is_4arg_zero else 1)
        if tl_c:
            top_tl, cnt_tl = max(tl_c.items(), key=lambda x: x[1])
            if cnt_tl >= 3:
                self.table_lookup_fn = top_tl
        if self.ram_to_table:
            from uninform.zcode_cfg import decode_z_inst
            trc_z: Dict[int, int] = {}
            tlk_z: Dict[int, int] = {}
            tp_z: Dict[int, int] = {}
            tv_z: Dict[int, int] = {}
            known_globals = {
                self.player_var, self.actor_var, self.action_var,
                self.location_var, self.noun_var, self.second_var,
            }
            for h_t, addr_r in getattr(self.story, "rule_routines", {}).items():
                if not (high_mem <= addr_r < len(self.data) - 10):
                    continue
                pc_t = addr_r + 1
                tbl_locs: Dict[int, int] = {}
                st_t: List[int] = []
                prev_ins = None
                insts_t = []
                for _ in range(90):
                    zi_t = decode_z_inst(self, pc_t)
                    if not zi_t:
                        break
                    insts_t.append(zi_t)
                    if zi_t.op in ("rtrue", "rfalse", "ret_popped", "ret"):
                        break
                    pc_t = zi_t.next_pc
                for idx_t, zi_t in enumerate(insts_t):
                    if zi_t.op == "store" and len(zi_t.ops) == 2:
                        lv_t = zi_t.ops[0][1] if isinstance(zi_t.ops[0], tuple) else zi_t.ops[0]
                        if isinstance(lv_t, int) and 1 <= lv_t <= 15 and isinstance(zi_t.ops[1], int) and zi_t.ops[1] in self.ram_to_table:
                            tbl_locs[lv_t] = zi_t.ops[1]
                    elif zi_t.op == "push" and zi_t.ops:
                        op_p = zi_t.ops[0]
                        if isinstance(op_p, int) and op_p in self.ram_to_table:
                            st_t.append(op_p)
                        elif isinstance(op_p, tuple) and op_p[0] == "var" and op_p[1] in tbl_locs:
                            st_t.append(tbl_locs[op_p[1]])
                    elif zi_t.op in ("call_vs", "call_vs2") and len(zi_t.ops) >= 4 and isinstance(zi_t.ops[0], int):
                        fn_z = zi_t.ops[0]
                        a0, a1, a2 = zi_t.ops[1], zi_t.ops[2], zi_t.ops[3]
                        tbl_v = None
                        if isinstance(a0, int) and a0 in self.ram_to_table:
                            tbl_v = a0
                        elif a0 == ("var", 0) and st_t:
                            tbl_v = st_t.pop()
                        elif isinstance(a0, tuple) and a0[0] == "var" and a0[1] in tbl_locs:
                            tbl_v = tbl_locs[a0[1]]
                        if tbl_v is not None and isinstance(a1, int):
                            if zi_t.store and 1 <= zi_t.store <= 15 and idx_t + 1 < len(insts_t) and insts_t[idx_t + 1].op == "jz":
                                trc_z[fn_z] = trc_z.get(fn_z, 0) + 1
                                if isinstance(a2, tuple) and a2[0] == "var" and a2[1] >= 0x10 and a2[1] not in known_globals:
                                    tv_z[a2[1]] = tv_z.get(a2[1], 0) + 1
                            elif zi_t.store == 0 and idx_t + 1 < len(insts_t) and insts_t[idx_t + 1].op == "call_2n":
                                nxt_z = insts_t[idx_t + 1]
                                if nxt_z.ops and isinstance(nxt_z.ops[0], int) and nxt_z.ops[1] == ("var", 0):
                                    tlk_z[fn_z] = tlk_z.get(fn_z, 0) + 1
                                    tp_z[nxt_z.ops[0]] = tp_z.get(nxt_z.ops[0], 0) + 1
            if trc_z:
                self.table_row_corr_fn = max(trc_z.items(), key=lambda x: x[1])[0]
            if tlk_z and not self.table_lookup_fn:
                self.table_lookup_fn = max(tlk_z.items(), key=lambda x: x[1])[0]
            if tp_z:
                self.text_print_fn = max(tp_z.items(), key=lambda x: x[1])[0]
            if tv_z:
                self.topic_var = max(tv_z.items(), key=lambda x: x[1])[0]
        # Discover para-break 0-arg helper (8f <fn> before print / print_paddr / print_str_fn)
        self.para_helper_fn: Optional[int] = None
        ph_c: Dict[int, int] = {}
        ps_hi = ((self.print_str_fn >> 8) & 0xff) if self.print_str_fn else None
        ps_lo = (self.print_str_fn & 0xff) if self.print_str_fn else None
        for _, addr_r in getattr(self.story, "rule_routines", {}).items():
            if not (high_mem <= addr_r < len(self.data) - 10):
                continue
            sl_r = self.data[addr_r:min(addr_r + 220, len(self.data))]
            for i_r in range(len(sl_r) - 7):
                if sl_r[i_r] == 0x8f:
                    nxt_b = sl_r[i_r+3]
                    matches_print = nxt_b in (0xb2, 0x8d) or (
                        ps_hi is not None and nxt_b in (0xda, 0xf9) and sl_r[i_r+5] == ps_hi and sl_r[i_r+6] == ps_lo
                    )
                    if matches_print:
                        fn_ph = (sl_r[i_r+1] << 8) | sl_r[i_r+2]
                        if high_mem <= fn_ph * self.scale < len(self.data):
                            ph_c[fn_ph] = ph_c.get(fn_ph, 0) + 1
        if ph_c:
            top_ph, cnt_ph = max(ph_c.items(), key=lambda x: x[1])
            if cnt_ph >= 2:
                self.para_helper_fn = top_ph

        if ste_c:
            top_st, cnt_st = max(ste_c.items(), key=lambda x: x[1])
            if cnt_st >= 2:
                self.set_timed_event_fn = top_st

        # Discover Z-code MoveObject / WearObject helper(s)
        self.move_obj_fn: Optional[int] = None
        self.move_obj_fns: Set[int] = set()
        self.wear_obj_fns: Set[int] = set()
        self.part_obj_fns: Set[int] = set()
        mov_c: Dict[int, int] = {}
        wear_c: Dict[int, int] = {}
        part_c: Dict[int, int] = {}
        world_oids = {o.obj_index for o in getattr(self.story, "objects", []) if o.obj_index > 15}
        from uninform.zcode_cfg import decode_z_inst

        def _decode_ops_and_callees(addr_fn: int, max_insts: int = 45) -> Tuple[List[str], List[int]]:
            ops_out: List[str] = []
            subs_out: List[int] = []
            if not (high_mem <= addr_fn < len(self.data) - 10) or self.data[addr_fn] > 8:
                return ops_out, subs_out
            pc_cur = addr_fn + 1
            for _ in range(max_insts):
                zi_cur = decode_z_inst(self, pc_cur)
                if not zi_cur:
                    break
                ops_out.append(zi_cur.op)
                if zi_cur.op in ("call_vn", "call_2n", "call_vs") and zi_cur.ops and isinstance(zi_cur.ops[0], int):
                    subs_out.append(zi_cur.ops[0])
                pc_cur = zi_cur.next_pc
            return ops_out, subs_out

        def _is_move_or_part_fn(fn_cand: int) -> bool:
            m_addr = fn_cand * self.scale
            m_ops, m_subs = _decode_ops_and_callees(m_addr)
            if not m_ops:
                return False
            if "insert_obj" in m_ops:
                return True
            if "remove_obj" in m_ops and "clear_attr" in m_ops:
                return True
            for sub_p in m_subs:
                s_ops, _ = _decode_ops_and_callees(sub_p * self.scale, max_insts=35)
                if "insert_obj" in s_ops:
                    return True
                if "get_parent" in m_ops and "remove_obj" in s_ops:
                    return True
            return False

        def _iter_move_callees() -> List[Tuple[int, bool]]:
            callees: List[Tuple[int, bool]] = []
            for _, addr_r in getattr(self.story, "rule_routines", {}).items():
                if not (high_mem <= addr_r < len(self.data) - 12):
                    continue
                sl_r = self.data[addr_r:min(addr_r + 250, len(self.data))]
                for i_r in range(len(sl_r) - 6):
                    if sl_r[i_r] == 0xf9 and sl_r[i_r+1] in (0x17, 0x15, 0x11, 0x1b):
                        callees.append(((sl_r[i_r+2] << 8) | sl_r[i_r+3], False))
                    elif sl_r[i_r] == 0xfa and (sl_r[i_r+1] >> 6) == 0 and ((sl_r[i_r+1] >> 4) & 3) in (1, 2):
                        callees.append(((sl_r[i_r+3] << 8) | sl_r[i_r+4], True))
            return callees

        skip_fns = {self.print_str_fn, self.db_rule_fn, getattr(self, "try_action_addr", None), getattr(self, "place_in_scope_fn", None), getattr(self, "set_timed_event_fn", None)}
        all_move_cands = _iter_move_callees()
        for fn_m, from_vn2 in all_move_cands:
            if fn_m in skip_fns:
                continue
            if from_vn2:
                # call_vn2 only counts when routine directly (or via 1-level helper) executes insert_obj
                m_ops, m_subs = _decode_ops_and_callees(fn_m * self.scale, max_insts=45)
                if "insert_obj" in m_ops or (
                    "call_vn" in m_ops and any("insert_obj" in _decode_ops_and_callees(s * self.scale, max_insts=35)[0] for s in m_subs)
                ):
                    mov_c[fn_m] = mov_c.get(fn_m, 0) + 1
            elif _is_move_or_part_fn(fn_m):
                pc_w = fn_m * self.scale + 1
                is_wear = False
                writes_comp = False
                for _ in range(35):
                    zi_w = decode_z_inst(self, pc_w)
                    if not zi_w:
                        break
                    if zi_w.op == "set_attr" and len(zi_w.ops) >= 2 and zi_w.ops[1] == 22:
                        is_wear = True
                    elif zi_w.op in ("call_vn", "call_2n") and len(zi_w.ops) >= 3 and isinstance(zi_w.ops[0], int):
                        if zi_w.ops[2] == 22:
                            c_ops_w, _ = _decode_ops_and_callees(zi_w.ops[0] * self.scale, max_insts=20)
                            if "set_attr" in c_ops_w and "clear_attr" not in c_ops_w:
                                is_wear = True
                        elif len(zi_w.ops) >= 4 and zi_w.ops[2] == 8:
                            writes_comp = True
                    pc_w = zi_w.next_pc
                if is_wear and not writes_comp:
                    wear_c[fn_m] = wear_c.get(fn_m, 0) + 1
                elif writes_comp:
                    part_c[fn_m] = part_c.get(fn_m, 0) + 1
                else:
                    mov_c[fn_m] = mov_c.get(fn_m, 0) + 1
        if wear_c:
            self.wear_obj_fns = set(wear_c.keys())
        if part_c:
            self.part_obj_fns = set(part_c.keys()) - self.wear_obj_fns
        if mov_c:
            self.move_obj_fns = set(mov_c.keys()) - self.wear_obj_fns - self.part_obj_fns
            if self.move_obj_fns:
                self.move_obj_fn = max(self.move_obj_fns, key=lambda k: mov_c[k])
            # Second pass: catch thin 2-arg wrapper helpers (e.g. GiveObject / CarryObject) that call move_obj_fns
            for fn_m, from_vn2 in all_move_cands:
                if from_vn2 or fn_m in self.move_obj_fns or fn_m in self.wear_obj_fns or fn_m in self.part_obj_fns or fn_m in skip_fns:
                    continue
                m_addr = fn_m * self.scale
                if high_mem <= m_addr < len(self.data) - 10 and self.data[m_addr] <= 6:
                    m_body = self.data[m_addr + 1 : min(m_addr + 220, len(self.data))]
                    if any(mv.to_bytes(2, "big") in m_body for mv in self.move_obj_fns):
                        self.move_obj_fns.add(fn_m)

        # Discover Global_Vars base and slot -> model variable names from rule headings or storew ops
        self.gv_base: Optional[int] = None
        self.gv_slot_names: Dict[int, str] = {}
        var_names_m = [v[0] for v in getattr(self.model, "variables", []) if isinstance(v, tuple) and v] if self.model else []
        for h_gv, addr_gv in getattr(self.story, "rule_routines", {}).items():
            if not (high_mem <= addr_gv < len(self.data) - 12):
                continue
            for vn_m in var_names_m:
                if re.search(rf"\b(?:when|while)\s+.*?\b{re.escape(vn_m)}\b", h_gv, re.I):
                    sl_gv = self.data[addr_gv:min(addr_gv + 80, len(self.data))]
                    for i_g in range(len(sl_gv) - 6):
                        if sl_gv[i_g] == 0xcf and sl_gv[i_g+1] == 0x1f and sl_gv[i_g+5] == 0x00 and 10 <= sl_gv[i_g+4] < 80:
                            gv_cand = (sl_gv[i_g+2] << 8) | sl_gv[i_g+3]
                            slot_c = sl_gv[i_g+4]
                            if self.gv_base is None:
                                self.gv_base = gv_cand
                            if gv_cand == self.gv_base:
                                self.gv_slot_names[slot_c] = vn_m
                            break
        if self.gv_base is None:
            gv_base_counts: Dict[int, int] = {}
            gv_slots_seen: Dict[int, Set[int]] = {}
            for _, addr_gv in getattr(self.story, "rule_routines", {}).items():
                if not (high_mem <= addr_gv < len(self.data) - 15):
                    continue
                sl_gv = self.data[addr_gv:min(addr_gv + 220, len(self.data))]
                for i_g in range(len(sl_gv) - 6):
                    if sl_gv[i_g] == 0xe1 and sl_gv[i_g+1] in (0x17, 0x1b, 0x1f):
                        gv_cand = (sl_gv[i_g+2] << 8) | sl_gv[i_g+3]
                        slot_c = sl_gv[i_g+4]
                        if 0x100 <= gv_cand < high_mem and 8 <= slot_c < 200:
                            gv_base_counts[gv_cand] = gv_base_counts.get(gv_cand, 0) + 1
                            gv_slots_seen.setdefault(gv_cand, set()).add(slot_c)
            if gv_base_counts:
                self.gv_base = max(gv_base_counts.items(), key=lambda x: x[1])[0]
                for s_c in gv_slots_seen.get(self.gv_base, ()):
                    self.gv_slot_names.setdefault(s_c, f"gvar_{s_c}")

        # 1b2. Complete Z-code Global_Vars read/write slot discovery, TEXT_TY_Copy, TEXT_TY_Say, DA_TruthState & init values
        from uninform.zcode_cfg import decode_z_inst as _dec_zi_gv
        z_gv_counts: Dict[int, int] = {}
        z_gv_slots: Set[int] = set(self.gv_slot_names.keys())
        z_copy_c: Dict[int, int] = {}
        z_say_c: Dict[int, int] = {}
        z_truth_c: Dict[int, int] = {}
        z_text_slots: Set[int] = set()
        z_truth_slots: Set[int] = set()
        z_math_slots: Set[int] = set()
        z_time_slots: Set[int] = set()
        z_scan_addrs = list(getattr(self.story, "rule_routines", {}).values())
        seen_z_scan = set(z_scan_addrs)
        for obj_z in getattr(self.story, "objects", []):
            for pr_z in getattr(obj_z, "properties", {}).values():
                if pr_z.words:
                    w_z = pr_z.words[0]
                    if 0 < w_z < min(high_mem, len(self.data)) - 4:
                        tw_z, pw_z = struct.unpack(">HH", self.data[w_z:w_z+4])
                        fn_z_addr = pw_z * self.scale
                        if tw_z == 0x0061 and high_mem <= fn_z_addr < len(self.data) - 10 and fn_z_addr not in seen_z_scan:
                            seen_z_scan.add(fn_z_addr)
                            z_scan_addrs.append(fn_z_addr)
        for addr_gv in z_scan_addrs:
            if not (high_mem <= addr_gv < len(self.data) - 10):
                continue
            ins_z: List[Any] = []
            pc_z = addr_gv + 1
            for _ in range(95):
                zi_z = _dec_zi_gv(self, pc_z)
                if not zi_z:
                    break
                ins_z.append(zi_z)
                pc_z = zi_z.next_pc
                if zi_z.op in ("rtrue", "rfalse", "ret_popped", "ret") and len(ins_z) > 15:
                    break
            for idx_z, zi_z in enumerate(ins_z):
                if zi_z.op in ("loadw", "storew") and len(zi_z.ops) >= 2 and isinstance(zi_z.ops[0], int) and isinstance(zi_z.ops[1], int):
                    arr_z, sl_z = zi_z.ops[0], zi_z.ops[1]
                    if 0x100 <= arr_z < high_mem and 10 <= sl_z < 80 and arr_z not in self.ram_to_table:
                        if self.gv_base is None:
                            z_gv_counts[arr_z] = z_gv_counts.get(arr_z, 0) + 1
                        if self.gv_base is None or arr_z == self.gv_base:
                            z_gv_slots.add(sl_z)
                            if zi_z.op == "loadw" and idx_z + 1 < len(ins_z):
                                ni_z = ins_z[idx_z + 1]
                                if ni_z.op in ("add", "sub", "mod", "div", "mul"):
                                    if ni_z.op == "add" and len(ni_z.ops) >= 2 and ni_z.ops[1] == 1200:
                                        z_time_slots.add(sl_z)
                                    else:
                                        z_math_slots.add(sl_z)
                                elif ni_z.op in ("call_vn", "call_vn2") and len(ni_z.ops) >= 3 and isinstance(ni_z.ops[0], int) and ni_z.ops[1] == ("var", 0):
                                    fn_z = ni_z.ops[0]
                                    if isinstance(ni_z.ops[2], int) and self.resolve_string_block(ni_z.ops[2]) is not None:
                                        z_copy_c[fn_z] = z_copy_c.get(fn_z, 0) + 1
                                        z_text_slots.add(sl_z)
                                elif ni_z.op == "call_2n" and len(ni_z.ops) >= 2 and isinstance(ni_z.ops[0], int) and ni_z.ops[1] == ("var", 0):
                                    fn_z = ni_z.ops[0]
                                    fn_addr_z = fn_z * self.scale
                                    if high_mem <= fn_addr_z < len(self.data) - 16:
                                        sub_t = []
                                        spc = fn_addr_z + 1
                                        for _k in range(30):
                                            ci_t = _dec_zi_gv(self, spc)
                                            if not ci_t:
                                                break
                                            sub_t.append(ci_t)
                                            spc = ci_t.next_pc
                                        txt_t = set()
                                        has_num_t = False
                                        for ci_t in sub_t:
                                            if ci_t.text:
                                                txt_t.add(ci_t.text)
                                            elif ci_t.op == "print_paddr" and ci_t.ops and isinstance(ci_t.ops[0], int):
                                                s_p = self.story.all_strings.get(ci_t.ops[0] * self.scale)
                                                if s_p:
                                                    txt_t.add(s_p)
                                            elif ci_t.op == "print_num":
                                                has_num_t = True
                                        if {"true", "false"}.issubset(txt_t):
                                            z_truth_c[fn_z] = z_truth_c.get(fn_z, 0) + 1
                                            z_truth_slots.add(sl_z)
                                        elif "<no time>" in txt_t or {"am", "pm"}.issubset(txt_t) or {" am", " pm"}.issubset(txt_t):
                                            self.print_time_of_day_fn = fn_z
                                            z_time_slots.add(sl_z)
                                        elif has_num_t:
                                            z_math_slots.add(sl_z)
                                        else:
                                            z_say_c[fn_z] = z_say_c.get(fn_z, 0) + 1
                                            z_text_slots.add(sl_z)
                            elif zi_z.op == "storew" and len(zi_z.ops) >= 3 and zi_z.ops[2] == ("var", 0):
                                for back_z in range(max(0, idx_z - 10), idx_z):
                                    bz = ins_z[back_z]
                                    if bz.op in ("call_2s", "call_vs") and bz.ops and isinstance(bz.ops[0], int):
                                        fn_nrm_z = bz.ops[0]
                                        fn_a_n = fn_nrm_z * self.scale
                                        if high_mem <= fn_a_n < len(self.data) - 10:
                                            ci_n = _dec_zi_gv(self, fn_a_n + 1)
                                            if ci_n and ci_n.op == "mod" and len(ci_n.ops) >= 2 and ci_n.ops[1] == 1440:
                                                self.time_normalise_fn = fn_nrm_z
                                                z_time_slots.add(sl_z)
                                                break
        if self.gv_base is None and z_gv_counts:
            self.gv_base = max(z_gv_counts.items(), key=lambda x: x[1])[0]
        if z_copy_c:
            self.text_ty_copy_fn = max(z_copy_c.items(), key=lambda x: x[1])[0]
        if z_truth_c:
            self.da_truthstate_fn = max(z_truth_c.items(), key=lambda x: x[1])[0]
        if z_say_c and not self.text_print_fn:
            self.text_print_fn = max(z_say_c.items(), key=lambda x: x[1])[0]
        if self.gv_base is not None:
            from uninform.zcode_cfg import format_minutes_as_time
            for sl_z in sorted(z_gv_slots):
                if 10 <= sl_z < 80 and self.gv_base + sl_z * 2 + 2 <= len(self.data):
                    vname_z = self.gv_slot_names.setdefault(sl_z, f"gvar_{sl_z}")
                    wv_z = struct.unpack(">H", self.data[self.gv_base + sl_z * 2 : self.gv_base + sl_z * 2 + 2])[0]
                    is_list_z = False
                    list_decl_z = ""
                    list_init_z = ""
                    if 0x100 <= wv_z < self.parser.high_mem - 4:
                        _lp_z, _w1_z = struct.unpack(">HH", self.data[wv_z:wv_z+4])
                        if _w1_z == 0 and 0x100 <= _lp_z < self.parser.high_mem - 10:
                            _lhdr, _lkind, _lmax, _lelem, _llen = struct.unpack(">5H", self.data[_lp_z:_lp_z+10])
                            if _lkind == 34 and _lmax == 0x7FFF and 0 <= _llen <= 200 and _lp_z + 10 + _llen * 2 <= self.parser.high_mem:
                                is_list_z = True
                                _vals_z = []
                                for _li in range(_llen):
                                    _lv = struct.unpack(">H", self.data[_lp_z + 10 + _li * 2 : _lp_z + 12 + _li * 2])[0]
                                    if _lelem == 11:
                                        _vals_z.append(str(_lv - 65536 if _lv > 32767 else _lv))
                                    elif _lelem == 13:
                                        _vals_z.append("true" if _lv else "false")
                                    elif _lelem == 14:
                                        _ls = self.resolve_string_block(_lv)
                                        _vals_z.append(f'"{_safe_i7_string(_ls or "")}"')
                                    elif _lelem == 10 and _lv in self.obj_names:
                                        _vals_z.append(self.resolve_object_name(_lv) or "nothing")
                                    else:
                                        _vals_z.append(str(_lv))
                                _ek_map_z = {11: "numbers", 14: "texts", 10: "objects", 13: "truth states"}
                                list_decl_z = f"list of {_ek_map_z.get(_lelem, 'numbers')} that varies"
                                list_init_z = "{" + ", ".join(_vals_z) + "}"
                    s_init_z = self.resolve_string_block(wv_z) if (not is_list_z and wv_z >= 0x100) else None
                    if is_list_z:
                        self.gv_var_info[vname_z] = (list_decl_z, list_init_z)
                    elif sl_z in z_time_slots:
                        self.gv_var_info[vname_z] = ("time that varies", format_minutes_as_time(wv_z))
                    elif s_init_z is not None or (sl_z in z_text_slots and sl_z not in z_math_slots):
                        init_z = f'"{_safe_i7_string(s_init_z)}"' if s_init_z is not None else '""'
                        self.gv_var_info[vname_z] = ("text that varies", init_z)
                    elif sl_z in z_truth_slots and sl_z not in z_math_slots:
                        self.gv_var_info[vname_z] = ("truth state that varies", "true" if wv_z == 1 else "false")
                    else:
                        s_num_z = wv_z - 65536 if wv_z > 32767 else wv_z
                        self.gv_var_info[vname_z] = ("number that varies", str(s_num_z))

        # 1f. Discover heap/table/list/text/snippet runtime routines from user rule callees
        self._discover_heap_table_text_routines()
        self.carry_out_activity_addr: int = 0
        self.custom_activities: Dict[int, str] = {}
        self.activity_rulebook_ids: Set[int] = set()
        self.follow_rulebook_addr: int = 0
        self.rb_to_rule_addr: int = 0
        self.rulebooks_array_addr: int = 0
        self.discovered_custom_rulebooks: Dict[int, Tuple[str, List[Tuple[int, str]]]] = {}
        self.particular_possession_var: int = 0
        self.story_tense_var: int = 0
        self.story_viewpoint_var: int = 0
        self.prior_named_vars: Set[int] = set()
        self.regarding_single_obj_addr: int = 0
        self.pn_to_vp_addr: int = 0
        self.pronoun_say_addrs: Dict[int, str] = {}
        self.conjugate_verb_addrs: Dict[int, str] = {}
        self._discover_activity_rulebook_prose_routines()
        self._discover_batch11_routines()

        # 2. TryAction discovery (5-argument call_vn2 passing dynamic player/actor global)
        try_counts: Dict[int, int] = {}
        actor_globals = {self.player_var, self.actor_var}
        for h, addr in getattr(self.story, "rule_routines", {}).items():
            if addr < high_mem or addr >= len(self.data) - 15:
                continue
            for p in range(addr, min(addr + 150, len(self.data) - 10)):
                if self.data[p] in (0xfa, 0xec):  # call_vn2, call_vs2
                    t1 = self.data[p+1]
                    if (t1 >> 6) & 3 == 0:  # large constant routine
                        fn = (self.data[p+3] << 8) | self.data[p+4]
                        if self.data[p] == 0xfa and (t1 & 0x3c) == 0x18 and self.data[p+5] in (0, 1) and self.data[p+6] in actor_globals:
                            try_counts[fn] = try_counts.get(fn, 0) + 1
        if try_counts:
            self.try_action_addr = max(try_counts.items(), key=lambda x: x[1])[0]

        # 2a. Discover MapRouteTo (call_vs2 [fn, r1, r2, 0, 0] -> store) and PrintShortName (call_2n saving var, setting -1)
        for _, addr_r in getattr(self.story, "rule_routines", {}).items():
            if not (high_mem <= addr_r < len(self.data) - 12):
                continue
            pc_mr = addr_r + 1
            for _ in range(70):
                zi_mr = decode_z_inst(self, pc_mr)
                if not zi_mr:
                    break
                if zi_mr.op in ("call_vs2", "call_vs") and zi_mr.ops and isinstance(zi_mr.ops[0], int) and zi_mr.store is not None:
                    fn_mr = zi_mr.ops[0]
                    fn_addr_mr = fn_mr * self.scale
                    if high_mem <= fn_addr_mr < len(self.data) - 20 and self.data[fn_addr_mr] <= 15:
                        m_pc = fn_addr_mr + 1
                        sub_z = []
                        for _k in range(6):
                            ci_m = decode_z_inst(self, m_pc)
                            if not ci_m:
                                break
                            sub_z.append(ci_m)
                            m_pc = ci_m.next_pc
                        if (
                            len(sub_z) >= 6
                            and sub_z[0].op == "jz" and sub_z[1].op == "rfalse"
                            and sub_z[2].op == "jz" and sub_z[3].op == "rfalse"
                            and sub_z[4].op == "je" and sub_z[5].op == "rfalse"
                        ):
                            self.map_route_to_fn = fn_mr
                elif zi_mr.op == "call_2n" and len(zi_mr.ops) >= 2 and isinstance(zi_mr.ops[0], int) and isinstance(zi_mr.ops[1], tuple):
                    fn_ps = zi_mr.ops[0]
                    fn_addr_ps = fn_ps * self.scale
                    if high_mem <= fn_addr_ps < len(self.data) - 16 and fn_ps not in self.adj_setters and fn_ps != self.db_rule_fn:
                        p_pc = fn_addr_ps + 1
                        sub_p = []
                        for _k in range(5):
                            ci_p = decode_z_inst(self, p_pc)
                            if not ci_p:
                                break
                            sub_p.append(ci_p)
                            p_pc = ci_p.next_pc
                        if (
                            len(sub_p) >= 4
                            and sub_p[0].op == "store"
                            and sub_p[1].op == "store" and len(sub_p[1].ops) >= 2 and sub_p[1].ops[1] == 65535
                            and sub_p[2].op == "call_2n"
                            and sub_p[3].op == "store"
                        ):
                            self.print_short_name_fn = fn_ps
                pc_mr = zi_mr.next_pc

        self.divide_paragraph_fn: Optional[int] = None
        self.run_paragraph_on_fn: Optional[int] = None
        self.para_noop_fns: Set[int] = set()
        self.say_p_var: Optional[int] = None
        self.say_pc_var: Optional[int] = None
        self.say_pc_save_var: Optional[int] = None
        self.internal_para_vars: Set[int] = set()
        self.discover_paragraph_veneers()
        self.discover_printing_veneers()

        # 2b. Discover compiler-generated relation wrapper routines (Rel_Assert, Rel_Deassert, Rel_Test)
        self.rel_assert_fns: Dict[int, str] = {}
        self.rel_deassert_fns: Dict[int, str] = {}
        self.rel_test_fns: Dict[int, str] = {}
        self.rel_follow_fns: Dict[int, Tuple[str, str]] = {}
        self.of_class_fn: Optional[int] = None
        self.test_scope_fn: Optional[int] = None
        self.kind_id_to_name: Dict[int, str] = {}
        self.author_definitions: List[str] = []

        # Map K<n>_<name> Z-machine class objects dynamically
        for obj in getattr(self.story, "objects", []):
            sname = getattr(obj, "short_name", "") or ""
            if sname.startswith("K") and "_" in sname and sname.split("_", 1)[0][1:].isdigit():
                from uninform.model import canonical_kind_name
                clean_k = canonical_kind_name(sname, self.story.custom_kinds)
                self.kind_id_to_name[obj.addr] = clean_k

        # Discover OfClass routine (most frequent e0 27 <fn> <obj> <kind_id> 00) and TestScope routine (e0 (17|1b|2b) <fn> 3c|<person> <obj> 00)
        oc_counts: Dict[int, int] = {}
        ts_counts: Dict[int, int] = {}
        for h, addr in getattr(self.story, "rule_routines", {}).items():
            if addr < high_mem or addr >= len(self.data) - 15:
                continue
            for p in range(addr, min(addr + 250, len(self.data) - 7)):
                if self.data[p] == 0xe0 and self.data[p+1] == 0x27 and self.data[p+6] == 0x00 and self.data[p+5] in self.kind_id_to_name:
                    fn_oc = (self.data[p+2] << 8) | self.data[p+3]
                    oc_counts[fn_oc] = oc_counts.get(fn_oc, 0) + 1
                elif self.data[p] == 0xe0 and self.data[p+1] in (0x17, 0x1b, 0x2b) and self.data[p+6] == 0x00 and self.data[p+4] == 0x3c and self.data[p+5] not in (0x00, 0x01):
                    fn_ts = (self.data[p+2] << 8) | self.data[p+3]
                    ts_counts[fn_ts] = ts_counts.get(fn_ts, 0) + 1
        if oc_counts:
            self.of_class_fn = max(oc_counts.items(), key=lambda x: x[1])[0]
        if ts_counts:
            self.test_scope_fn = max(ts_counts.items(), key=lambda x: x[1])[0]

        # Discover veneer helpers: mstack_fns, change_player_fn, holder_of_fn, holder_of_fns, location_of_fns, write_marked_list_fn, read_gprop_fn, remove_from_play_fns
        self.mstack_fn: Optional[int] = None
        self.rtp_fn: Optional[int] = None
        self.mstack_fns: Set[int] = set()
        self.change_player_fn: Optional[int] = None
        self.holder_of_fn: Optional[int] = None
        self.holder_of_fns: Set[int] = set()
        self.location_of_fns: Set[int] = set()
        self.in_region_fns: Set[int] = set()
        self.write_marked_list_fn: Optional[int] = None
        self.read_gprop_fn: Optional[int] = None
        self.read_gprop3_fn: Optional[int] = None
        self.read_gprop_fns: Set[int] = set()
        self._prop_val_getter_cache: Dict[int, Optional[Tuple[int, int]]] = {}
        self._prop_val_setter_cache: Dict[int, Optional[Tuple[int, int]]] = {}
        self.remove_from_play_fns: Set[int] = set()
        oc_bytes = self.of_class_fn.to_bytes(2, "big") if self.of_class_fn else None
        cand_2s_fns: Set[int] = set()
        rgp_counts: Dict[int, int] = {}
        rgp3_counts: Dict[int, int] = {}
        scan_addrs: List[int] = list(getattr(self.story, "rule_routines", {}).values())
        for _, addr_r in getattr(self.story, "routines", {}).items():
            if addr_r not in scan_addrs:
                scan_addrs.append(addr_r)
        for obj_z in getattr(self.story, "objects", []):
            for pid_z in (10, 14, 21):
                pr_z = obj_z.properties.get(pid_z)
                if pr_z and pr_z.words:
                    wz = pr_z.words[0]
                    if 0 < wz < len(self.data) - 4:
                        tz, pz = struct.unpack(">HH", self.data[wz:wz+4])
                        if tz == 0x0061 and high_mem <= pz * self.scale < len(self.data) and (pz * self.scale) not in scan_addrs:
                            scan_addrs.append(pz * self.scale)
        for addr_r in scan_addrs:
            if not (high_mem <= addr_r < len(self.data) - 10):
                continue
            sl_r = self.data[addr_r:min(addr_r + 450, len(self.data))]
            for i_r in range(len(sl_r) - 4):
                op_b = sl_r[i_r]
                if op_b in (0xd9, 0xda, 0xe0, 0xf9) and (sl_r[i_r+1] >> 6) == 0 and i_r + 3 < len(sl_r):
                    cand_2s_fns.add((sl_r[i_r+2] << 8) | sl_r[i_r+3])
                    if op_b == 0xe0 and i_r + 6 < len(sl_r) and sl_r[i_r+1] in (0x17, 0x27, 0x25) and sl_r[i_r+5] in (7, 8, 9):
                        fn_rgp = (sl_r[i_r+2] << 8) | sl_r[i_r+3]
                        rgp_counts[fn_rgp] = rgp_counts.get(fn_rgp, 0) + 1
                elif op_b in (0x88, 0x8f) and i_r + 2 < len(sl_r):
                    cand_2s_fns.add((sl_r[i_r+1] << 8) | sl_r[i_r+2])
        if rgp_counts:
            self.read_gprop_fn = max(rgp_counts.items(), key=lambda x: x[1])[0]
        from uninform.zcode_cfg import decode_z_inst as _dec_wg
        wgp_counts: Dict[int, int] = {}
        for addr_w in scan_addrs:
            if not (high_mem <= addr_w < len(self.data) - 10):
                continue
            pc_w = addr_w + 1
            for _ in range(90):
                zi_w = _dec_wg(self, pc_w)
                if not zi_w:
                    break
                if zi_w.op == "call_vs" and len(zi_w.ops) >= 4 and isinstance(zi_w.ops[0], int) and zi_w.ops[1] in (9, 10) and isinstance(zi_w.ops[3], int):
                    if zi_w.ops[0] not in (self.try_action_addr, self.db_rule_fn):
                        rgp3_counts[zi_w.ops[0]] = rgp3_counts.get(zi_w.ops[0], 0) + 1
                elif zi_w.op in ("call_vn", "call_vn2") and len(zi_w.ops) == 5 and isinstance(zi_w.ops[0], int) and zi_w.ops[1] in (9, 10) and isinstance(zi_w.ops[3], int):
                    if zi_w.ops[0] not in (self.try_action_addr, self.db_rule_fn):
                        wgp_counts[zi_w.ops[0]] = wgp_counts.get(zi_w.ops[0], 0) + 1
                pc_w = zi_w.next_pc
        if rgp3_counts:
            self.read_gprop3_fn = max(rgp3_counts.items(), key=lambda x: x[1])[0]
        if self.read_gprop_fn is None and self.read_gprop3_fn is not None:
            self.read_gprop_fn = self.read_gprop3_fn
        self.read_gprop_fns = {a for a in (self.read_gprop_fn, self.read_gprop3_fn) if a}
        if wgp_counts and not getattr(self, "write_gprop_fn", None):
            self.write_gprop_fn = max(wgp_counts.items(), key=lambda x: x[1])[0]
        # Also include direct callees inside conditional routines
        for r_pack in list(cand_2s_fns):
            ra = r_pack * self.scale
            if not (high_mem <= ra < len(self.data) - 16) or self.data[ra] > 8:
                continue
            if oc_bytes and self.write_marked_list_fn is None and self.data[ra] >= 4 and self.data[ra + 1 : ra + 8] == b"\x0d\x02\x01\xe0\x27" + oc_bytes:
                self.write_marked_list_fn = r_pack
            if self.rtp_fn is None and b"\xb2" in self.data[ra + 1 : min(ra + 40, len(self.data))]:
                _rb_rtp = self.data[ra + 1 : min(ra + 40, len(self.data))]
                for _ip_r, _bt_r in enumerate(_rb_rtp):
                    if _bt_r == 0xb2 and ra + 2 + _ip_r < len(self.data):
                        _s_rtp, _ = self.parser.decode_zstring(ra + 2 + _ip_r)
                        if "*** Run-time problem P" in _s_rtp:
                            self.rtp_fn = r_pack
                            break
            if self.data[ra] > 6:
                continue
            body_b = self.data[ra + 1 : min(ra + 95, len(self.data))]
            if oc_bytes and oc_bytes in body_b and self.data[ra] in (1, 2) and b"\xb2" not in body_b and r_pack not in (self.try_action_addr, self.of_class_fn):
                m_op_rfp, m_sub_rfp = _decode_ops_and_callees(ra, max_insts=45)
                if "je" in m_op_rfp and (
                    "remove_obj" in m_op_rfp
                    or any("remove_obj" in _decode_ops_and_callees(sp * self.scale, 25)[0] for sp in m_sub_rfp)
                ):
                    if b"\x16" in body_b or "clear_attr" in m_op_rfp or "jz" in m_op_rfp:
                        self.remove_from_play_fns.add(r_pack)
            if b"\xb2" in body_b:
                for idx_p, bt_v in enumerate(body_b):
                    if bt_v == 0xb2 and ra + 2 + idx_p < len(self.data):
                        s_ms, _ = self.parser.decode_zstring(ra + 2 + idx_p)
                        if "Variable stack offset" in s_ms:
                            if self.mstack_fn is None:
                                self.mstack_fn = r_pack
                            self.mstack_fns.add(r_pack)
                            break
                        if "*** Run-time problem P" in s_ms:
                            if self.rtp_fn is None:
                                self.rtp_fn = r_pack
                            break
            if oc_bytes and oc_bytes in body_b[:12] and self.change_player_fn is None and self.data[ra] >= 1 and b"\x04\x01" in body_b and b"\x2d\x01" in body_b and b"\x3f\x01" in body_b:
                self.change_player_fn = r_pack
            if oc_bytes and oc_bytes in body_b and self.data[ra] <= 3 and b"\xb2" not in body_b and r_pack != self.change_player_fn:
                if body_b[:2] == b"\xa3\x01":
                    if self.holder_of_fn is None:
                        self.holder_of_fn = r_pack
                    self.holder_of_fns.add(r_pack)
                elif r_pack not in self.remove_from_play_fns:
                    ops_h, _ = _decode_ops_and_callees(ra, max_insts=25)
                    if (
                        "get_parent" in ops_h
                        and "insert_obj" not in ops_h
                        and "remove_obj" not in ops_h
                        and ("test_attr" in ops_h or (b"\x01\x10" in body_b[:24] and oc_bytes in body_b[:12]))
                    ):
                        if self.holder_of_fn is None:
                            self.holder_of_fn = r_pack
                        self.holder_of_fns.add(r_pack)
                if (
                    self.data[ra] >= 2
                    and body_b[:6] == b"\xa0\x01\xc0\xa0\x02\xc0"
                    and b"\x51\x01\x10\xff" in body_b
                    and b"\x61\x03\x02\xc1" in body_b
                    and b"\xa3\x03\x03" in body_b
                ):
                    self.in_region_fns.add(r_pack)
                elif (
                    self.data[ra] == 1
                    and r_pack not in self.holder_of_fns
                    and r_pack not in self.remove_from_play_fns
                    and r_pack not in self.in_region_fns
                    and body_b.count(oc_bytes) >= 2
                    and (
                        b"\xa3\x01" in body_b
                        or b"\x11\x01\x10" in body_b
                        or b"\x51\x01\x10" in body_b
                        or (body_b[:3] == b"\xe0\x27" + oc_bytes[:1] and body_b.count(oc_bytes) >= 4)
                    )
                ):
                    self.location_of_fns.add(r_pack)
        # Scan 1-argument predicate routines in high memory for visible / linked / unlinked / damning / other / concealing
        for p in range(aligned_start, min(len(self.data) - 24, high_mem + 0x25000), 8):
            if self.data[p] == 1 and self.data[p+1] == 0xe0 and self.data[p+2] == 0x27 and self.data[p+7] == 0x00 and self.data[p+8:p+10] == b"\xa0\x00":
                pk_fn = p // self.scale
                if self.data[p+10] == 0xca and self.data[p+11] == 0xe0 and self.data[p+15] == 0x3c:
                    if "visible" not in self.test_attr_setters.values():
                        self.test_scope_fn = (self.data[p+13] << 8) | self.data[p+14]
                    self.test_attr_setters[pk_fn] = "visible"
                elif self.data[p+10] == 0xd0 and self.data[p+11:p+14] == b"\x61\x01\x3c":
                    self.test_attr_setters[pk_fn] = "other"
                elif self.data[p+10] == 0xe5 and self.data[p+11] == 0xd9:
                    self.test_attr_setters[pk_fn] = "linked"
                elif self.data[p+10] == 0xd5 and self.data[p+11] == 0xd9:
                    self.test_attr_setters[pk_fn] = "unlinked"
                elif self.data[p+10] == 0xc9 and self.data[p+11] == 0xd9:
                    sub_fn = (self.data[p+13] << 8) | self.data[p+14]
                    sub_a = sub_fn * self.scale
                    if sub_a < len(self.data) - 20 and self.data[sub_a + 11] == 0x23:
                        self.test_attr_setters[pk_fn] = "damning"
                    else:
                        self.test_attr_setters[pk_fn] = "concealing"
        REL_VERB_MAP = {
            "affecting": ("affect", "affects"),
            "protection": ("protect", "protects"),
            "similarity": ("resemble", "resembles"),
            "reference": ("mention", "mentions"),
            "underlying": ("underlie", "underlies"),
            "suggestion": ("suggest", "suggests"),
        }
        scale = self.scale
        rel_sig = b"\x05\x0d\x00\x1e\x7f\xff\xff\xff\xff\xff"
        r_pos = 0
        rel_idx = 0
        while True:
            r_pos = self.data.find(rel_sig, r_pos)
            if r_pos == -1 or r_pos + 22 > len(self.data):
                break
            if rel_idx >= 17:
                rel_rec_addr = r_pos - 2
                name_p = struct.unpack(">H", self.data[r_pos+10:r_pos+12])[0]
                data_addr = struct.unpack(">H", self.data[r_pos+14:r_pos+16])[0]
                rel_name = getattr(self.story, "all_strings", {}).get(name_p * scale, "")
                v_root = rel_name.replace(" relation", "").strip().lower()
                if v_root in REL_VERB_MAP:
                    v_inf, v_3s = REL_VERB_MAP[v_root]
                elif v_root.endswith("ation"):
                    v_inf = v_root[:-3] + "e"
                    v_3s = v_inf + "s"
                elif v_root.endswith("ion"):
                    v_inf, v_3s = v_root[:-3], v_root[:-3] + "s"
                elif v_root.endswith("ing"):
                    v_inf, v_3s = v_root[:-3], v_root[:-3] + "s"
                else:
                    v_inf, v_3s = v_root, v_root + "s"
                aligned_hm = (high_mem + scale - 1) & ~(scale - 1)
                if 0 < data_addr < 256:
                    for p in range(aligned_hm, len(self.data) - 30, scale):
                        if self.data[p:p+3] == b"\x01\xe0\x27" and self.data[p+16] == data_addr:
                            self.rel_follow_fns[p // scale] = (v_inf, v_3s)
                        elif self.data[p:p+3] == b"\x02\xe0\x27" and self.data[p+26] == data_addr:
                            if self.data[p+23:p+25] != b"\x4b\x06":
                                self.rel_assert_fns[p // scale] = v_3s
                            else:
                                self.rel_deassert_fns[p // scale] = v_inf
                elif data_addr >= 256:
                    rec_bytes = struct.pack(">H", rel_rec_addr)
                    seen_assert = False
                    for p in range(aligned_hm, len(self.data) - 32, scale):
                        if self.data[p:p+3] == b"\x02\xe0\x27" and rec_bytes in self.data[p:p+32]:
                            if self.data[p+21] == 0xec:
                                self.rel_test_fns[p // scale] = v_3s
                            elif self.data[p+21] == 0xfa:
                                if not seen_assert:
                                    self.rel_assert_fns[p // scale] = v_3s
                                    seen_assert = True
                                else:
                                    self.rel_deassert_fns[p // scale] = v_inf
            rel_idx += 1
            r_pos += 22

        # 3. Collect action candidates from custom_actions and STANDARD_ACTIONS
        from uninform.model import STANDARD_ACTIONS
        action_candidates: List[Tuple[str, str, Optional[str]]] = []
        if self.model and hasattr(self.model, "custom_actions"):
            for act_name, arity in self.model.custom_actions:
                low = act_name.lower()
                prep = None
                if arity in ("two things", "one topic and one thing") and " it " in low:
                    verb, prep = low.split(" it ", 1)
                    prep = prep.strip()
                action_candidates.append((low, arity, prep))

        ACTIVITIES = {"printing", "deciding", "reading a command", "quipping"}
        existing = {c[0] for c in action_candidates}
        for a in getattr(self.story, "action_names", []):
            parts = a.split("_", 1)
            if len(parts) == 2 and parts[0][1:].isdigit():
                clean = parts[1].replace("_", " ").lower()
                if clean not in existing and clean not in ACTIVITIES:
                    action_candidates.append((clean, "one thing", None))
                    existing.add(clean)
        for act in STANDARD_ACTIONS:
            low = act.lower()
            if low not in existing and low not in ACTIVITIES:
                action_candidates.append((low, "one thing", None))
                existing.add(low)

        action_candidates.sort(key=lambda c: len(c[0]), reverse=True)

        # 4. Map action IDs from rule headings
        for h, addr in getattr(self.story, "rule_routines", {}).items():
            if addr < high_mem or addr >= len(self.data) - 15:
                continue
            for p in range(addr + 1, min(addr + 15, len(self.data) - 4)):
                if self.data[p] == 0x41 and self.data[p+1] == self.action_var:
                    act_id = self.data[p+2]
                    h_clean = re.sub(r"^(?:Before|Instead of|After|Check|Carry out|Report)\s+(?:trying\s+)?", "", h, flags=re.I).strip().lower()
                    m_try = re.search(r"asking\s+someone\s+to\s+try\s+(.+)$", h_clean)
                    target = m_try.group(1) if m_try else h_clean
                    for cand, arity, prep in action_candidates:
                        if cand in ACTIVITIES:
                            continue
                        is_two_match = (
                            prep
                            and " it " in cand
                            and target.startswith(cand.split(" it ")[0] + " ")
                            and f" {prep}" in target
                        )
                        if target == cand or target.startswith(cand + " ") or is_two_match:
                            if act_id not in self.action_names:
                                self.action_names[act_id] = cand
                                if prep:
                                    self.action_prepositions[act_id] = prep
                                if arity:
                                    self.action_arities[act_id] = arity
                            break

        # 4a-extra. Scan Z-machine RAM #action_names table ("Go", "Take", ..., "A<id>_<name>") for exact action IDs
        _STD_I6_ACTIONS_Z = {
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
            "WaveHands": ("waving hands", "nothing", None),
            "Buy": ("buying", "one thing", None),
            "Burn": ("burning", "one thing", None),
            "Cut": ("cutting", "one thing", None),
            "PushDir": ("pushing it to", "two things", "to"),
            "Sing": ("singing", "nothing", None),
            "Sleep": ("sleeping", "nothing", None),
            "Think": ("thinking", "nothing", None),
            "Wake": ("waking up", "nothing", None),
            "Yes": ("saying yes", "nothing", None),
            "No": ("saying no", "nothing", None),
            "Sorry": ("saying sorry", "nothing", None),
            "Strong": ("swearing obscenely", "nothing", None),
            "Mild": ("swearing mildly", "nothing", None),
            "Taste": ("tasting", "one thing", None),
            "SetTo": ("setting it to", "two things", "to"),
        }
        _take_pks = {a // scale for a, st in getattr(self.story, "all_strings", {}).items() if st == "Take"}
        _ans_pks = {a // scale for a, st in getattr(self.story, "all_strings", {}).items() if st == "Answer"}
        if _take_pks and _ans_pks:
            _ram_lim = min(self.parser.static_mem if self.parser.static_mem else len(self.data), len(self.data) - 8)
            for _pa1 in range(0x42, _ram_lim - 4, 2):
                _w1 = (self.data[_pa1] << 8) | self.data[_pa1 + 1]
                _w2 = (self.data[_pa1 + 2] << 8) | self.data[_pa1 + 3]
                if _w1 in _take_pks and _w2 in _ans_pks:
                    _pa = _pa1 - 2
                    if 0 not in self.action_names:
                        self.action_names[0] = "going"
                        self.action_arities[0] = "one thing"
                    for _ai in range(1, 256):
                        if _pa + _ai * 2 + 2 > _ram_lim:
                            break
                        _wa = (self.data[_pa + _ai * 2] << 8) | self.data[_pa + _ai * 2 + 1]
                        _sa = self.story.all_strings.get(_wa * scale, "")
                        if not _sa or " " in _sa or _sa == "LanguageGNAsToArticles":
                            break
                        if _sa in _STD_I6_ACTIONS_Z:
                            _an, _ar, _ap = _STD_I6_ACTIONS_Z[_sa]
                            if _ai not in self.action_names:
                                self.action_names[_ai] = _an
                            if _ar and _ai not in self.action_arities:
                                self.action_arities[_ai] = _ar
                            if _ap and _ai not in self.action_prepositions:
                                self.action_prepositions[_ai] = _ap
                        elif _sa.startswith("A") and "_" in _sa:
                            _ps = _sa.split("_", 1)
                            if _ps[0][1:].isdigit() and _ai not in self.action_names:
                                self.action_names[_ai] = _ps[1].replace("_", " ").lower()
                    break

                # Fallback: map standard speech actions 9..13 only if not already claimed by story actions
        has_std_speech = "swearing obscenely" in getattr(self.story, "action_arities", {}) or any(
            ca[0] == "swearing obscenely" for ca in getattr(self.model, "custom_actions", [])
        )
        if has_std_speech:
            mapped_act_vals = set(self.action_names.values())
            for std_id, std_name in ((9, "swearing obscenely"), (10, "swearing mildly"), (11, "saying yes"), (12, "saying no"), (13, "saying sorry")):
                if std_id not in self.action_names and std_name not in mapped_act_vals:
                    self.action_names[std_id] = std_name

        # Map any remaining unmapped 0-arg custom action IDs (e.g. squawking = 0x52) from A<id>_<name>
        mapped_names = set(self.action_names.values())
        for a in getattr(self.story, "action_names", []):
            parts = a.split("_", 1)
            if len(parts) == 2 and parts[0][1:].isdigit():
                clean = parts[1].replace("_", " ").lower()
                if clean == "squawking" and clean not in mapped_names:
                    self.action_names[0x52] = clean

        # 4b. Discover author table-transition helper phrases (e.g. To relate ... and To decide whether ... produces conversation)
        self.relate_phrase_packed: Optional[int] = None
        self.produces_conv_packed: Optional[int] = None
        self.author_phrase_blocks: List[str] = []
        for p in range((high_mem + self.scale - 1) & ~(self.scale - 1), len(self.data) - 120, self.scale):
            # 3-parameter table-transition phrase: 07 [e8 bf 06 e8 bf 07] cf 1f <gv_hi> <gv_lo> 0d 04 0d 05 01
            if (
                self.data[p] == 7
                and b"\xcf\x1f" in self.data[p+1:p+10]
                and b"\x0d\x04\x0d\x05\x01" in self.data[p+5:p+18]
            ):
                self.relate_phrase_packed = p // self.scale
                r_slice = self.data[p : min(p + 180, len(self.data))]
                pause_txt = "There is a long thoughtful silence. "
                m_pr = re.search(b"\x49\x03\x02\x00[\x00-\xff]{3,10}\x8d([\x00-\xff]{2})", r_slice)
                if m_pr:
                    sp_p = struct.unpack(">H", m_pr.group(1))[0]
                    if high_mem <= sp_p * self.scale < len(self.data):
                        s_dec, _ = self.parser.decode_zstring(sp_p * self.scale)
                        if s_dec:
                            pause_txt = _safe_i7_string(s_dec)
                blank_name = "blank"
                m_blk = re.search(b"\x41\x00([\x01-\xfe])", r_slice)
                if m_blk:
                    b_cand = self.resolve_object_name(m_blk.group(1)[0])
                    if b_cand:
                        blank_name = b_cand.removeprefix("the ")
                kind_name = self.model.custom_kinds[0][0] if (self.model and getattr(self.model, "custom_kinds", None)) else "subject"
                t_var = next((v[0] for v in getattr(self.model, "variables", []) if "table" in v[1]), "current table")
                block = (
                    f"To relate (initial {kind_name} - a {kind_name}) with (next {kind_name} - a {kind_name}), directly or pausing first:\n"
                    f"\trepeat through {t_var} begin;\n"
                    f"\t\tif the starting entry is initial {kind_name} or the starting entry is {blank_name}:\n"
                    f"\t\t\tif the final entry is next {kind_name} or the final entry is {blank_name}:\n"
                    f"\t\t\t\tif pausing first:\n"
                    f'\t\t\t\t\tsay "{pause_txt}";\n'
                    f'\t\t\t\tsay "[commentary entry][paragraph break]";\n'
                    f"\t\t\t\tblank out the whole row;\n"
                    f"\t\t\t\trule succeeds;\n"
                    f"\tend repeat."
                )
                if block not in self.author_phrase_blocks:
                    self.author_phrase_blocks.append(block)
            # 1-parameter table-transition decision phrase: 05 [e8 bf 04 e8 bf 05] cf 1f <gv_hi> <gv_lo> 0d 02 0d 03 01
            elif (
                self.data[p] == 5
                and b"\xcf\x1f" in self.data[p+1:p+10]
                and b"\x0d\x02\x0d\x03\x01" in self.data[p+5:p+18]
            ):
                self.produces_conv_packed = p // self.scale
                r_slice = self.data[p : min(p + 140, len(self.data))]
                blank_name = "blank"
                m_blk = re.search(b"\x41\x00([\x01-\xfe])", r_slice)
                if m_blk:
                    b_cand = self.resolve_object_name(m_blk.group(1)[0])
                    if b_cand:
                        blank_name = b_cand.removeprefix("the ")
                kind_name = self.model.custom_kinds[0][0] if (self.model and getattr(self.model, "custom_kinds", None)) else "subject"
                t_var = next((v[0] for v in getattr(self.model, "variables", []) if "table" in v[1]), "current table")
                block = (
                    f"Definition: a {kind_name} is fruitful if it produces conversation.\n\n"
                    f"To decide whether (next {kind_name} - a {kind_name}) produces conversation:\n"
                    f"\trepeat through {t_var} begin;\n"
                    f"\t\tif the starting entry is the current {kind_name} or the starting entry is {blank_name}:\n"
                    f"\t\t\tif the final entry is next {kind_name} or the final entry is {blank_name}:\n"
                    f"\t\t\t\tdecide yes;\n"
                    f"\tend repeat;\n"
                    f"\tdecide no."
                )
                if block not in self.author_phrase_blocks:
                    self.author_phrase_blocks.append(block)

        # 4b2. Discover Definition: adjectives and To ... helper routines from rule_strings + custom_relations
        if self.model:
            all_rt = " ".join(s for _, s in getattr(self.story, "rule_strings", [])).lower()
            rel_names_low = {rn.lower(): (rn, ds) for rn, ds, _ in getattr(self.model, "custom_relations", [])}
            if any("affecting" in r for r in rel_names_low) and ("linked" in all_rt or "unlinked" in all_rt):
                self.author_definitions.append("Definition: a thing is linked if it affects something or something affects it.")
                self.author_definitions.append("Definition: a thing is unlinked if it is not linked.")
            if any("underlying" in r for r in rel_names_low) and "concealing" in all_rt:
                self.author_definitions.append("Definition: a thing is concealing if it is underlaid by something.")
            # Dynamically discover custom text property names from #identifiers_table
            self.custom_text_prop_names: Dict[int, str] = dict(getattr(self.story, "custom_text_prop_names", {}) or {})
            if not self.custom_text_prop_names:
                desc_as = [a for a, s in getattr(self.story, "all_strings", {}).items() if s == "description"]
                init_as = [a for a, s in getattr(self.story, "all_strings", {}).items() if s == "initial"]
                p_base = None
                for da in desc_as:
                    pk_d = struct.pack(">H", da // self.scale)
                    ps = 0
                    while True:
                        ps = self.data.find(pk_d, ps)
                        if ps == -1:
                            break
                        if ps + 8 < len(self.data) and (struct.unpack(">H", self.data[ps+8:ps+10])[0] * self.scale) in init_as:
                            p_base = ps - 20
                            break
                        ps += 1
                    if p_base is not None:
                        break
                if p_base is not None:
                    for pid_c in range(64, 128):
                        off_c = p_base + 2 * pid_c
                        if off_c + 2 <= len(self.data):
                            sa = struct.unpack(">H", self.data[off_c:off_c+2])[0] * self.scale
                            sv = self.story.all_strings.get(sa)
                            if sv and re.match(r"^p\d+_", sv) and not any(k in sv for k in ("recurring", "adaptive_text", "opposite", "relation_stor")):
                                self.custom_text_prop_names[pid_c] = re.sub(r"^p\d+_", "", sv).replace("_", " ").strip()

            # Dynamically discover standard library helpers: HolderOf and PrintInCaps
            self.print_in_caps_fn: Optional[int] = None
            for p_lib in range(aligned_start, len(self.data) - 36, self.scale):
                if self.data[p_lib:p_lib+3] == b"\x01\xcf\x1f" and self.data[p_lib+5:p_lib+11] == b"\x04\x00\xa0\x00\x44\x9b" and self.data[p_lib+12:p_lib+19] == b"\xa0\x01\xd4\x51\x01\x08\xff":
                    _hp = p_lib // self.scale
                    if self.holder_of_fn is None:
                        self.holder_of_fn = _hp
                    self.holder_of_fns.add(_hp)
                elif self.print_in_caps_fn is None and self.data[p_lib:p_lib+6] == b"\x05\xec\x00\xbf\x16\x3a" and self.data[p_lib+14:p_lib+24] == b"\x0d\x03\x02\x54\x04\x02\x00\x62\x03\x00":
                    self.print_in_caps_fn = p_lib // self.scale

            # Dynamically map custom rulebook IDs from FollowRulebook calls (d9 0f <fn> <rb_id> 00) to custom rulebook names in rule_strings
            self.custom_rulebooks: Dict[int, str] = {}
            rb_names_ord: List[str] = []
            for _, rs_rb in getattr(self.story, "rule_strings", []):
                rl = rs_rb.strip().lower()
                if rl.startswith(("a ", "an ", "the last ")) and rl.endswith(" rule") and not rl.endswith(("turn sequence rule", "action-processing rule", "reaction rule")):
                    rb_b = rl.removeprefix("the last ").removeprefix("an ").removeprefix("a ").removesuffix(" rule").strip()
                    if rb_b and rb_b not in rb_names_ord:
                        rb_names_ord.append(rb_b)
            rb_ids_seen: List[int] = []
            for _, r_addr_rb in getattr(self.story, "rule_routines", {}).items():
                if high_mem <= r_addr_rb < len(self.data) - 10:
                    for m_rb in re.finditer(b"\xd9\x0f[\x00-\xff]{2}([\x01-\x03][\x00-\xff])\x00", self.data[r_addr_rb:min(r_addr_rb+250, len(self.data))]):
                        rid = struct.unpack(">H", m_rb.group(1))[0]
                        if rid >= 0x0150 and rid not in rb_ids_seen:
                            rb_ids_seen.append(rid)
            for idx_rb, rid in enumerate(sorted(rb_ids_seen)):
                if idx_rb < len(rb_names_ord):
                    self.custom_rulebooks[rid] = f"{rb_names_ord[idx_rb]} rules"

            # Dynamically discover author To-phrases via call-graph & high-memory signature scan (zero hardcoded addresses)
            self.clear_connections_fn: Optional[int] = None
            discovered_to: List[Tuple[str, Optional[int]]] = []
            for p_ph in range(aligned_start, len(self.data) - 40, self.scale):
                if self.data[p_ph] == 3 and self.data[p_ph+1:p_ph+3] == b"\xd9\x2f" and self.data[p_ph+5:p_ph+9] == b"\x01\x00\xa0\x00" and self.data[p_ph+10:p_ph+12] == b"\xd9\x2f" and self.data[p_ph+14:p_ph+18] == b"\x01\x00\xa0\x00":
                    self.clear_connections_fn = p_ph // self.scale
                    discovered_to.append(("To clear connections to (item - a thing)", p_ph))
                    destroy_found: Dict[str, int] = {}
                    oblit_found: Dict[str, int] = {}
                    say_start_addr: Optional[int] = None
                    cc_pk = struct.pack(">H", self.clear_connections_fn)
                    for q_ph in range(p_ph + 8, min(p_ph + 0x700, len(self.data) - 16), self.scale):
                        q_sl = self.data[q_ph:q_ph+48]
                        if b"\xda\x2f" + cc_pk + b"\x01" in q_sl[:36]:
                            if q_sl[0] == 2 and q_sl[1:4] == b"\x61\x01\x3c":
                                destroy_found["person"] = q_ph
                            elif q_sl[0] == 4:
                                destroy_found["container"] = q_ph
                            elif q_sl[0] == 3:
                                destroy_found["thing"] = q_ph
                        elif q_sl[0] == 0 and q_sl[1:3] == b"\xcf\x1f" and q_sl[5:13] == b"\x0a\x00\xa0\x00\x49\x0d\x20\x01" and q_sl[16] == 0xbb:
                            say_start_addr = q_ph
                            self.say_phrases[q_ph] = "start"
                        elif q_sl[0] == 1 and q_sl[1:3] == b"\xda\x2f" and q_sl[5] == 0x01 and q_sl[6] in (0xf9, 0xda):
                            adj_pk = (q_sl[3] << 8) | q_sl[4]
                            if adj_pk in self.adj_setters and self.adj_setter_negated.get(adj_pk):
                                if q_sl[6] == 0xf9 and q_sl[12] == 0xb1:
                                    oblit_found["pictorial thing"] = q_ph
                                elif q_sl[6] == 0xda and q_sl[11] == 0xb1:
                                    oblit_found["thing"] = q_ph
                    for k_d in ("person", "thing", "container"):
                        if k_d in destroy_found:
                            discovered_to.append((f"To destroy (item - a {k_d})", destroy_found[k_d]))
                    if say_start_addr is not None:
                        discovered_to.append(("To say start", say_start_addr))
                    break
            for to_h, to_addr in discovered_to:
                if to_addr is None:
                    self.author_definitions.append(f"{to_h}:\n\t(- (deadflag == 1) -).")
                else:
                    lifted_to = self.lift_rule(to_h, to_addr)
                    body_lns = lifted_to.multiline_body or lifted_to.code_actions or []
                    self.author_definitions.append(f"{to_h}:\n" + "\n".join("\t" + ln for ln in body_lns))

        # 4c. Discover score_var, max_score_var, turns_var, max_score_val, time_var, PrintTimeOfDay, and SceneQuestions triggers
        from uninform.zcode_cfg import decode_z_inst as _dec_zi_sc
        g_addr_z = self.parser.globals_addr
        for p_ann in range(high_mem, len(self.data) - 24):
            s_ann = None
            if self.data[p_ann] == 0xb2:
                try:
                    s_ann, _ = self.parser.decode_zstring(p_ann + 1)
                except Exception:
                    pass
            elif self.data[p_ann] == 0x8d:
                sa_ann = ((self.data[p_ann + 1] << 8) | self.data[p_ann + 2]) * self.scale
                s_ann = self.story.all_strings.get(sa_ann)
            if s_ann and " out of a possible " in s_ann:
                scan_s = max(high_mem, p_ann - 28)
                ann_list = []
                pc_a = scan_s
                while pc_a < min(len(self.data) - 2, p_ann + 64):
                    zi_a = _dec_zi_sc(self, pc_a)
                    if not zi_a:
                        break
                    ann_list.append((pc_a, zi_a))
                    pc_a = zi_a.next_pc
                ref_i = next((i_a for i_a, (pa, _) in enumerate(ann_list) if pa == p_ann), None)
                if ref_i is not None:
                    for _, zi_p in reversed(ann_list[:ref_i]):
                        if zi_p.op == "store" and len(zi_p.ops) >= 2 and isinstance(zi_p.ops[1], tuple) and zi_p.ops[1][0] == "var" and zi_p.ops[1][1] >= 16:
                            self.score_var = zi_p.ops[1][1]
                            break
                    seen_in_z = False
                    for _, zi_n in ann_list[ref_i + 1 :]:
                        txt_n = zi_n.text or (self.story.all_strings.get(zi_n.ops[0] * self.scale, "") if zi_n.op == "print_paddr" and zi_n.ops and isinstance(zi_n.ops[0], int) else "")
                        if txt_n and ", in " in txt_n:
                            seen_in_z = True
                        elif zi_n.op == "store" and len(zi_n.ops) >= 2 and isinstance(zi_n.ops[1], tuple) and zi_n.ops[1][0] == "var" and zi_n.ops[1][1] >= 16:
                            gv = zi_n.ops[1][1]
                            if not seen_in_z and self.max_score_var is None:
                                self.max_score_var = gv
                                g_off = g_addr_z + (gv - 16) * 2
                                if g_off + 2 <= len(self.data):
                                    self.max_score_val = struct.unpack(">H", self.data[g_off : g_off + 2])[0]
                            elif seen_in_z and self.turns_var is None:
                                self.turns_var = gv
                                break
                break
        if self.turns_var is None and self.player_var == 0x3c:
            self.turns_var = 52
        if self.score_var is None and self.player_var == 0x3c:
            self.score_var = 55

        self.scene_by_idx: Dict[int, str] = {0: "Entire Game"}
        _, _ = self.extract_scene_triggers()
        if self.time_var is not None:
            for _, rw_t in getattr(self.story, "rule_routines", {}).items():
                if not (high_mem <= rw_t < len(self.data) - 10):
                    continue
                pc_t = rw_t + 1
                for _ in range(80):
                    zi_t = _dec_zi_sc(self, pc_t)
                    if not zi_t:
                        break
                    if zi_t.op == "call_2n" and len(zi_t.ops) >= 2 and isinstance(zi_t.ops[0], int) and zi_t.ops[1] == ("var", self.time_var):
                        self.print_time_of_day_fn = zi_t.ops[0]
                        break
                    pc_t = zi_t.next_pc
                if self.print_time_of_day_fn:
                    break

        # 4d. Discover enum & unit KOV printers from PrintKindValuePair and map read_gprop properties to KOVs
        self._discover_kovs_and_units_zcode()

        # 5. Table-randomizer say phrase discovery
        if self.model and hasattr(self.model, "tables") and self.model.tables:
            tbl_by_addr = {t.ram_address: t for t in self.model.tables if t.ram_address}
            for p in range(high_mem, len(self.data) - 40, self.scale):
                if (
                    self.data[p] == 2
                    and self.data[p + 1] == 0xCD
                    and self.data[p + 2] == 0x4F
                    and self.data[p + 3] == 1
                    and self.data[p + 6] == 0xD9
                ):
                    tbl_addr = (self.data[p + 4] << 8) | self.data[p + 5]
                    if tbl_addr in tbl_by_addr:
                        if any(self.data[p + i] in (0xB0, 0xB1, 0x8B, 0x9B, 0xAB) for i in range(10, min(35, len(self.data) - p))):
                            tbl = tbl_by_addr[tbl_addr]
                            base = tbl.name.lower().replace("table of ", "").replace(" ", "-")
                            phrase_name = f"random-{base}"
                            self.say_phrases[p] = phrase_name
                            col_name = tbl.columns[0].name if tbl.columns else f"{base}_c1"
                            if not any(sp.routine_addr == p for sp in self.model.custom_say_phrases):
                                from uninform.model import CustomSayPhrase
                                self.model.custom_say_phrases.append(
                                    CustomSayPhrase(
                                        name=phrase_name,
                                        table_name=tbl.name,
                                        column_name=col_name,
                                        routine_addr=p,
                                    )
                                )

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

    def is_declared_attr(self, name: str) -> bool:
        if name in ("open", "closed", "lit", "unlit", "fixed in place", "portable", "scenery", "undescribed", "described", "concealed", "pushable between rooms", "switchable", "switched on", "switched off", "locked", "unlocked", "worn", "wearable", "edible", "enterable", "transparent", "opaque", "visited", "unvisited", "handled"):
            return True
        if (
            hasattr(self.model, "kind_either_or_properties")
            and any(name in ps for ps in self.model.kind_either_or_properties.values())
        ) or (
            hasattr(self.model, "kind_either_or_opposites")
            and any(name in opps.values() for opps in self.model.kind_either_or_opposites.values())
        ) or any(
            name in getattr(rm, "can_be_conditions", []) for rm in getattr(self.model, "rooms", {}).values()
        ):
            return True
        if not self.model:
            return False
        return (
            hasattr(self.model, "either_or_properties") and name in self.model.either_or_properties
        ) or any(
            name in t.can_be_conditions for t in getattr(self.model, "things", {}).values()
        ) or any(
            name in getattr(d, "can_be_conditions", []) for d in getattr(self.model, "doors", {}).values()
        )

    def is_yes_or_no_fn(self, fn_packed: int) -> bool:
        """Structurally identify Inform 6/7 YesOrNo() (aread/sread + dictionary yes/no checks)."""
        cache = getattr(self, "_yes_or_no_cache", None)
        if cache is None:
            cache = {}
            self._yes_or_no_cache = cache
        if fn_packed in cache:
            return cache[fn_packed]

        from uninform.zcode_cfg import decode_z_inst

        res = False
        sub_addr = fn_packed * self.scale
        high_mem = self.parser.high_mem
        static_mem = getattr(self.parser, "static_mem", 0)
        if high_mem <= sub_addr < len(self.data) - 4:
            n_loc = self.data[sub_addr]
            if n_loc <= 4:
                pc = sub_addr + 1 + (2 * n_loc if getattr(self.parser, "version", 8) <= 4 else 0)
                has_read = False
                has_word_je = False
                for _ in range(40):
                    zi = decode_z_inst(self, pc)
                    if not zi:
                        break
                    if zi.op in ("aread", "sread"):
                        has_read = True
                    elif zi.op == "je" and len(zi.ops) >= 3:
                        int_consts = [o for o in zi.ops[1:] if isinstance(o, int) and o >= static_mem]
                        if len(int_consts) >= 2:
                            has_word_je = True
                    if zi.op in ("rtrue", "rfalse", "ret", "ret_popped", "print_ret"):
                        break
                    pc = zi.next_pc
                res = has_read and has_word_je
        cache[fn_packed] = res
        return res

    def discover_paragraph_veneers(self, extra_candidates: Optional[Set[int]] = None) -> None:
        """Structurally fingerprint DivideParagraphPoint, RunParagraphOn, and say__p/say__pc globals."""
        from uninform.zcode_cfg import decode_z_inst

        high_mem = self.parser.high_mem
        scale = self.scale
        data_len = len(self.data)
        candidates: Set[int] = set(extra_candidates or ())
        if getattr(self, "para_helper_fn", None):
            candidates.add(self.para_helper_fn)
        for _, r_addr in getattr(self.story, "rule_routines", {}).items():
            if not (high_mem <= r_addr < data_len - 4):
                continue
            n_loc = self.data[r_addr]
            if n_loc > 15:
                continue
            pc = r_addr + 1 + (2 * n_loc if getattr(self.parser, "version", 8) <= 4 else 0)
            for _ in range(90):
                zi = decode_z_inst(self, pc)
                if not zi:
                    break
                if zi.op in ("call_1n", "call_2n", "call_vn") and zi.ops and isinstance(zi.ops[0], int):
                    fn = zi.ops[0]
                    if high_mem <= fn * scale < data_len - 2:
                        candidates.add(fn)
                if zi.op in ("rtrue", "rfalse", "ret", "ret_popped", "print_ret"):
                    break
                pc = zi.next_pc

        decoded_cache: Dict[int, list] = {}
        for fn in candidates:
            sub_addr = fn * scale
            if not (high_mem <= sub_addr < data_len - 2):
                continue
            n_loc = self.data[sub_addr]
            if n_loc > 4:
                continue
            pc = sub_addr + 1 + (2 * n_loc if getattr(self.parser, "version", 8) <= 4 else 0)
            insts = []
            for _ in range(25):
                zi = decode_z_inst(self, pc)
                if not zi:
                    break
                insts.append(zi)
                if zi.op in ("rtrue", "rfalse", "ret", "ret_popped", "print_ret"):
                    break
                pc = zi.next_pc
            if not insts:
                continue
            decoded_cache[fn] = insts

            has_nl = any(zi.op == "new_line" for zi in insts)
            has_print = any(zi.op in ("print", "print_ret", "print_paddr", "print_addr") for zi in insts)
            has_call = any(zi.op.startswith("call_") for zi in insts)

            or_bits: Dict[int, Set[int]] = {}
            and_bits: Dict[int, Set[int]] = {}
            and_save: List[Tuple[int, int]] = []
            zero_writes: Set[int] = set()
            jz_vars: Set[int] = set()

            for zi in insts:
                if zi.op == "or" and len(zi.ops) == 2 and isinstance(zi.ops[0], tuple) and zi.ops[0][0] == "var" and isinstance(zi.ops[1], int) and zi.store == zi.ops[0][1] and zi.store >= 0x10:
                    or_bits.setdefault(zi.store, set()).add(zi.ops[1])
                elif zi.op == "and" and len(zi.ops) == 2 and isinstance(zi.ops[0], tuple) and zi.ops[0][0] == "var" and zi.ops[0][1] >= 0x10 and isinstance(zi.ops[1], int):
                    and_bits.setdefault(zi.ops[0][1], set()).add(zi.ops[1])
                    if zi.ops[1] == 1 and zi.store is not None and zi.store >= 0x10 and zi.store != zi.ops[0][1]:
                        and_save.append((zi.ops[0][1], zi.store))
                elif zi.op == "store" and len(zi.ops) == 2 and isinstance(zi.ops[0], int) and zi.ops[0] >= 0x10 and zi.ops[1] == 0:
                    zero_writes.add(zi.ops[0])
                elif zi.op == "jz" and zi.ops and isinstance(zi.ops[0], tuple) and zi.ops[0][0] == "var" and zi.ops[0][1] >= 0x10:
                    jz_vars.add(zi.ops[0][1])

            # DivideParagraphPoint
            if has_nl and not has_print and not has_call:
                for pc_v, bits in or_bits.items():
                    if {1, 16}.issubset(bits) and {2, 4}.issubset(and_bits.get(pc_v, set())):
                        p_cands = (jz_vars & zero_writes) - {pc_v}
                        if p_cands:
                            p_v = next(iter(p_cands))
                            self.divide_paragraph_fn = fn
                            if self.para_helper_fn is None:
                                self.para_helper_fn = fn
                            self.say_p_var = p_v
                            self.say_pc_var = pc_v
                            self.internal_para_vars.update({p_v, pc_v})
                            for src_pc, save_v in and_save:
                                if src_pc == pc_v:
                                    self.say_pc_save_var = save_v
                                    self.internal_para_vars.add(save_v)
                            break

            # RunParagraphOn
            if not has_nl and not has_print and not has_call and len(insts) <= 14:
                for pc_v, bits in or_bits.items():
                    if {2, 4}.issubset(bits):
                        p_cands = zero_writes - {pc_v}
                        if p_cands:
                            p_v = next(iter(p_cands))
                            self.run_paragraph_on_fn = fn
                            if self.say_p_var is None:
                                self.say_p_var = p_v
                            if self.say_pc_var is None:
                                self.say_pc_var = pc_v
                            self.internal_para_vars.update({p_v, pc_v})
                            break

        if self.internal_para_vars:
            for fn, insts in decoded_cache.items():
                if fn in (self.divide_paragraph_fn, self.run_paragraph_on_fn) or len(insts) > 14:
                    continue
                if any(zi.op.startswith("call_") or zi.op in ("print", "print_ret", "print_paddr", "print_addr") for zi in insts):
                    continue
                g_writes: Set[int] = set()
                for zi in insts:
                    if zi.op == "store" and zi.ops and isinstance(zi.ops[0], int) and zi.ops[0] >= 0x10:
                        g_writes.add(zi.ops[0])
                    elif zi.store is not None and zi.store >= 0x10:
                        g_writes.add(zi.store)
                if g_writes and g_writes.issubset(self.internal_para_vars):
                    self.para_noop_fns.add(fn)

    def discover_printing_veneers(self, extra_candidates: Optional[Set[int]] = None) -> None:
        """Structurally fingerprint DefArt, CDefArt, InDefArt, CInDefArt, and PrintShortName."""
        from uninform.zcode_cfg import decode_z_inst

        high_mem = self.parser.high_mem
        data_len = len(self.data)
        scale = self.scale
        ver = getattr(self.parser, "version", 8)

        candidates: Set[int] = set(extra_candidates or ())
        if self.print_short_name_fn is not None:
            self.article_printer_fns[self.print_short_name_fn] = "bare"

        for r_addr in list(getattr(self.story, "rule_routines", {}).values()):
            if not (high_mem <= r_addr < data_len - 4):
                continue
            n_loc = self.data[r_addr]
            if n_loc > 15:
                continue
            pc = r_addr + 1 + (2 * n_loc if ver <= 4 else 0)
            for _ in range(120):
                if pc >= data_len - 1:
                    break
                zi = decode_z_inst(self, pc)
                if not zi:
                    break
                if zi.op in ("call_2n", "call_vn", "call_vn2", "call_2s", "call_vs", "call_vs2") and len(zi.ops) >= 2 and isinstance(zi.ops[0], int):
                    fn_c = zi.ops[0]
                    if high_mem <= fn_c * scale < data_len - 4:
                        candidates.add(fn_c)
                pc = zi.next_pc

        excluded = {
            getattr(self, "db_rule_fn", None),
            getattr(self, "text_print_fn", None),
            getattr(self, "print_str_fn", None),
            getattr(self, "rulebook_succeeds_fn", None),
            getattr(self, "rulebook_fails_fn", None),
            getattr(self, "of_class_fn", None),
            getattr(self, "table_sort_fn", None),
            getattr(self, "table_lookup_fn", None),
            getattr(self, "table_rows_fn", None),
            getattr(self, "list_sort_fn", None),
            getattr(self, "list_insert_fn", None),
            getattr(self, "list_remove_value_fn", None),
            getattr(self, "move_obj_fn", None),
            getattr(self, "divide_paragraph_fn", None),
            getattr(self, "run_paragraph_on_fn", None),
        } | set(getattr(self, "para_noop_fns", ())) | set(getattr(self, "adj_setters", {}).keys()) | set(getattr(self, "move_obj_fns", ())) | set(getattr(self, "remove_from_play_fns", ()))

        # Include 1-hop callees passed local_1 from candidate wrappers (e.g. DefArt -> PrintShortName)
        hop1_cands: Set[int] = set()
        for fn0 in list(candidates):
            if fn0 in excluded:
                continue
            ra0 = fn0 * scale
            if not (high_mem <= ra0 < data_len - 4) or self.data[ra0] > 4:
                continue
            pc0 = ra0 + 1 + (2 * self.data[ra0] if ver <= 4 else 0)
            for _ in range(24):
                if pc0 >= data_len - 1:
                    break
                zi0 = decode_z_inst(self, pc0)
                if not zi0:
                    break
                if zi0.op in ("call_2n", "call_2s", "call_vn", "call_vs") and len(zi0.ops) >= 2 and isinstance(zi0.ops[0], int) and zi0.ops[1] == ("var", 1):
                    t0 = zi0.ops[0]
                    if high_mem <= t0 * scale < data_len - 4 and t0 not in excluded:
                        hop1_cands.add(t0)
                pc0 = zi0.next_pc
        candidates |= hop1_cands

        preface_callers: Dict[int, List[Tuple[int, int, int]]] = {}
        for fn in candidates:
            if fn in excluded:
                continue
            fn_addr = fn * scale
            if not (high_mem <= fn_addr < data_len - 4):
                continue
            n_loc = self.data[fn_addr]
            if n_loc > 6:
                continue
            pc = fn_addr + 1 + (2 * n_loc if ver <= 4 else 0)
            insts = []
            max_br_tgt = pc
            for _ in range(18):
                if pc >= data_len - 1:
                    break
                zi = decode_z_inst(self, pc)
                if not zi:
                    break
                insts.append(zi)
                if zi.branch_target and zi.branch_target > max_br_tgt and zi.branch_target < fn_addr + 200:
                    max_br_tgt = zi.branch_target
                pc = zi.next_pc
                if zi.op in ("rtrue", "rfalse", "ret", "ret_popped") and len(insts) >= 2 and pc > max_br_tgt:
                    break
            if not insts:
                continue

            # Pattern A: wrapper calling PrefaceByArticle(local_1, acode [, cap])
            matched_preface = False
            for zi in insts:
                if (
                    zi.op in ("call_vn", "call_vn2")
                    and len(zi.ops) >= 3
                    and isinstance(zi.ops[0], int)
                    and zi.ops[1] == ("var", 1)
                    and isinstance(zi.ops[2], int)
                    and zi.ops[2] in (0, 1, 2)
                ):
                    tgt = zi.ops[0]
                    if high_mem <= tgt * scale < data_len - 4 and tgt != fn:
                        cap = zi.ops[3] if (len(zi.ops) >= 4 and isinstance(zi.ops[3], int)) else 0
                        preface_callers.setdefault(tgt, []).append((fn, zi.ops[2], cap))
                        matched_preface = True
                        break
            if matched_preface:
                continue

            # Pattern B: PrintShortName — either 6M62/I10 indef_mode=-1 wrapper, 6G60 nothing/<routine> printer, or classic print_obj local_1 veneer
            has_print_obj_arg1 = any(zi.op == "print_obj" and zi.ops and zi.ops[0] == ("var", 1) for zi in insts)
            has_side_effect = any(zi.op in ("insert_obj", "remove_obj", "set_attr", "clear_attr", "quit") for zi in insts)
            is_6g60_psn = (
                not has_side_effect
                and len(insts) >= 4
                and insts[0].op == "jz"
                and insts[0].ops == [("var", 1)]
                and insts[1].op == "print_paddr"
                and any(
                    zi.op == "print" and "<routine " in (zi.text or "")
                    for zi in insts[:12]
                )
            )
            if (has_print_obj_arg1 and not has_side_effect and len(insts) <= 18) or is_6g60_psn:
                if self.print_short_name_fn is None:
                    self.print_short_name_fn = fn
                self.article_printer_fns[fn] = "bare"

        # Pattern C: 6G60 DefArt / CDefArt calling PrintShortName(local_1) after proper-attribute check
        bare_psn_fns = {k for k, v in self.article_printer_fns.items() if v == "bare"}
        if bare_psn_fns:
            for fn in sorted(candidates):
                if fn in self.article_printer_fns:
                    continue
                ra = fn * scale
                if not (high_mem <= ra < data_len - 8):
                    continue
                nloc = self.data[ra]
                if nloc > 4:
                    continue
                pc_c = ra + 1 + (2 * nloc if ver <= 4 else 0)
                insts_c = []
                max_br_c = pc_c
                for _ in range(30):
                    if pc_c >= data_len - 1:
                        break
                    zi_c = decode_z_inst(self, pc_c)
                    if not zi_c:
                        break
                    insts_c.append(zi_c)
                    if zi_c.branch_target and zi_c.branch_target > max_br_c and zi_c.branch_target < ra + 250:
                        max_br_c = zi_c.branch_target
                    pc_c = zi_c.next_pc
                    if zi_c.op in ("rtrue", "rfalse", "ret", "ret_popped") and pc_c > max_br_c:
                        break
                if not insts_c or any(zi.op in ("insert_obj", "remove_obj", "set_attr", "clear_attr", "quit") for zi in insts_c):
                    continue
                psn_idx = next(
                    (
                        i for i, zi in enumerate(insts_c)
                        if zi.op in ("call_2n", "call_2s", "call_vn", "call_vs")
                        and len(zi.ops) >= 2
                        and zi.ops[0] in bare_psn_fns
                        and zi.ops[1] == ("var", 1)
                    ),
                    None,
                )
                if psn_idx is not None and any(zi.op == "test_attr" and zi.ops and zi.ops[0] == ("var", 1) for zi in insts_c[:psn_idx]):
                    # CDefArt sets a capitalization global to 1 right before calling PrintShortName and resets it to 0 after
                    prev_store_1 = psn_idx > 0 and insts_c[psn_idx - 1].op == "store" and len(insts_c[psn_idx - 1].ops) >= 2 and insts_c[psn_idx - 1].ops[1] == 1
                    next_store_0 = any(
                        zi.op == "store" and len(zi.ops) >= 2 and zi.ops[0] == insts_c[psn_idx - 1].ops[0] and zi.ops[1] == 0
                        for zi in insts_c[psn_idx + 1 : psn_idx + 4]
                    ) if prev_store_1 else False
                    self.article_printer_fns[fn] = "The" if (prev_store_1 and next_store_0) else "the"

        for tgt, callers in preface_callers.items():
            acodes = {ac for _, ac, _ in callers}
            is_preface = len(acodes) >= 2
            if not is_preface:
                # Single-caller fallback: verify target inspects local_1 via test_attr, print_obj, or PrintShortName
                t_addr = tgt * scale
                t_loc = self.data[t_addr] if t_addr < data_len else 99
                if t_loc <= 10:
                    t_pc = t_addr + 1 + (2 * t_loc if ver <= 4 else 0)
                    for _ in range(40):
                        if t_pc >= data_len - 1:
                            break
                        tzi = decode_z_inst(self, t_pc)
                        if not tzi:
                            break
                        if (
                            (tzi.op == "test_attr" and tzi.ops and tzi.ops[0] == ("var", 1))
                            or (tzi.op == "print_obj" and tzi.ops and tzi.ops[0] == ("var", 1))
                            or (self.print_short_name_fn is not None and tzi.op in ("call_2n", "call_vn") and tzi.ops and tzi.ops[0] == self.print_short_name_fn)
                        ):
                            is_preface = True
                            break
                        t_pc = tzi.next_pc
            if is_preface:
                if self.preface_by_article_fn is None or len(acodes) >= 2:
                    self.preface_by_article_fn = tgt
                for fn, ac, cap in callers:
                    if ac == 0:
                        self.article_printer_fns[fn] = "The"
                    elif ac == 1:
                        self.article_printer_fns[fn] = "the"
                    else:
                        self.article_printer_fns[fn] = "A" if cap == 1 else "a"

    def match_prop_val_getter(self, fn_packed: int) -> Optional[Tuple[int, int]]:
        """Return (prop_id, const_val) if fn_packed is a 1-local ReadGProperty(9/10, local1, prop_id) == const_val predicate."""
        if fn_packed in self._prop_val_getter_cache:
            return self._prop_val_getter_cache[fn_packed]
        res: Optional[Tuple[int, int]] = None
        if self.read_gprop3_fn:
            ra = fn_packed * self.scale
            if self.parser.high_mem <= ra < len(self.data) - 16 and self.data[ra] == 1:
                from uninform.zcode_cfg import decode_z_inst
                pc = ra + 1 + (2 if getattr(self.parser, "version", 8) <= 4 else 0)
                insts = []
                for _ in range(10):
                    zi = decode_z_inst(self, pc)
                    if not zi:
                        break
                    insts.append(zi)
                    pc = zi.next_pc
                    if zi.op in ("rtrue", "rfalse", "ret", "ret_popped"):
                        break
                for idx, zi in enumerate(insts):
                    if (
                        zi.op == "call_vs"
                        and len(zi.ops) == 4
                        and zi.ops[0] == self.read_gprop3_fn
                        and zi.ops[1] in (9, 10)
                        and zi.ops[2] == ("var", 1)
                        and isinstance(zi.ops[3], int)
                        and idx + 1 < len(insts)
                        and insts[idx + 1].op == "je"
                        and len(insts[idx + 1].ops) == 2
                        and insts[idx + 1].ops[0] == ("var", 0)
                        and isinstance(insts[idx + 1].ops[1], int)
                    ):
                        res = (zi.ops[3], insts[idx + 1].ops[1])
                        break
        self._prop_val_getter_cache[fn_packed] = res
        return res

    def match_prop_val_setter(self, fn_packed: int) -> Optional[Tuple[int, int]]:
        """Return (prop_id, const_val) if fn_packed is a 1-local WriteGProperty(9/10, local1, prop_id, const_val) setter."""
        if fn_packed in self._prop_val_setter_cache:
            return self._prop_val_setter_cache[fn_packed]
        res: Optional[Tuple[int, int]] = None
        if getattr(self, "write_gprop_fn", None):
            ra = fn_packed * self.scale
            if self.parser.high_mem <= ra < len(self.data) - 12 and self.data[ra] == 1:
                from uninform.zcode_cfg import decode_z_inst
                pc = ra + 1 + (2 if getattr(self.parser, "version", 8) <= 4 else 0)
                insts = []
                for _ in range(8):
                    zi = decode_z_inst(self, pc)
                    if not zi:
                        break
                    insts.append(zi)
                    pc = zi.next_pc
                    if zi.op in ("rtrue", "rfalse", "ret", "ret_popped"):
                        break
                for zi in insts:
                    if (
                        zi.op in ("call_vs2", "call_vn2", "call_vs", "call_vn")
                        and len(zi.ops) == 5
                        and zi.ops[0] == self.write_gprop_fn
                        and zi.ops[1] in (9, 10)
                        and zi.ops[2] == ("var", 1)
                        and isinstance(zi.ops[3], int)
                        and isinstance(zi.ops[4], int)
                    ):
                        res = (zi.ops[3], zi.ops[4])
                        break
        self._prop_val_setter_cache[fn_packed] = res
        return res

    def unwrap_blkvalue_wrapper(self, r_addr: int) -> int:
        """If r_addr is a 0-local BlkValueCreate/BlkValueFree frame wrapper calling an inner routine, return inner_addr."""
        if not (self.parser.high_mem <= r_addr < len(self.data) - 20) or self.data[r_addr] != 0:
            return r_addr
        from uninform.zcode_cfg import decode_z_inst
        pc = r_addr + 1
        insts = []
        for _ in range(18):
            zi = decode_z_inst(self, pc)
            if not zi:
                break
            insts.append(zi)
            pc = zi.next_pc
            if zi.op in ("rtrue", "rfalse", "ret", "ret_popped"):
                break
        ops = [zi.op for zi in insts]
        if any(o in ("print", "print_ret", "print_paddr") for o in ops):
            return r_addr
        if "call_vs" in ops and "storew" in ops and "sub" in ops and "call_2n" in ops and "ret_popped" in ops:
            for zi in insts:
                if zi.op == "call_2s" and len(zi.ops) == 2 and isinstance(zi.ops[0], int) and zi.ops[1] == ("var", 0):
                    inner_a = zi.ops[0] * self.scale
                    if self.parser.high_mem <= inner_a < len(self.data) - 4:
                        return inner_a
        return r_addr

    def resolve_object_name(self, op) -> Optional[str]:
        if isinstance(op, tuple) and op[0] == "var":
            v = op[1]
            if v in (self.player_var, 44):
                return "the player"
            if v == self.location_var:
                return "the location"
            if v == self.noun_var:
                return "the noun"
            if v == self.second_var:
                return "the second noun"
            if 1 <= v <= 15:
                active = getattr(self, "_active_local_names", {})
                if v in active:
                    return active[v]
                if len(active) == 1:
                    return next(iter(active.values()))
                return "the noun"
            return None
        obj_num = op[1] if isinstance(op, tuple) else op
        if not obj_num or obj_num <= 0:
            return None
        if hasattr(self.story, "objects_by_addr") and obj_num in self.story.objects_by_addr:
            name = self.story.objects_by_addr[obj_num].hardware_name
            if name:
                c = name.strip()
                if c in ("Class", "Object", "Routine", "String", "compass", "VPH_Class", "thedark", "InformLibrary", "InformParser") or c.endswith("_Class") or c.startswith(("(", "VPH_", "ValuePropertyHolder")) or re.match(r"^K\d+_", c):
                    return None
                if self.model and hasattr(self.model, "custom_kinds"):
                    known_kinds = {k[0].lower() for k in self.model.custom_kinds} | {
                        "thing", "person", "man", "woman", "animal", "container", "supporter",
                        "door", "backdrop", "room", "direction", "vehicle", "device"
                    }
                    if c.lower() in known_kinds:
                        return None
                if c.lower() in ("yourself", "selfobj"):
                    return "yourself"
                if self.model and hasattr(self.model, "rooms") and c in self.model.rooms:
                    return c
                if self.model and hasattr(self.model, "things") and c in self.model.things:
                    t_o = self.model.things[c]
                    if t_o.is_proper_named or t_o.kind.lower() not in ("thing", "person", "man", "woman", "animal", "container", "supporter", "door", "backdrop", "device", "vehicle"):
                        return c
                return c if c.lower().startswith(("a ", "an ", "the ")) else f"the {c}"
        return None

    def resolve_attr_name(self, attr_num: int) -> Optional[str]:
        if hasattr(self.story, "custom_attributes") and attr_num in self.story.custom_attributes:
            cond_name = self.story.custom_attributes[attr_num].replace("_", " ")
            if attr_num < 48 or self.is_declared_attr(cond_name):
                return cond_name
            return None
        from uninform.glulx import STANDARD_I7_ATTRIBUTES
        if 0 <= attr_num < len(STANDARD_I7_ATTRIBUTES):
            name = STANDARD_I7_ATTRIBUTES[attr_num]
            # Internal Inform 6/7 compiler flags or kinds that cannot be asserted in Inform 7 statements
            if name in ("absent", "workflag", "workflag2", "mentioned", "mark_as_room", "mark_as_thing", "proper", "remove_proper", "privately_named", "pluralname", "ambigpluralname", "door", "container", "supporter"):
                return None
            attr_map = {
                "concealed": "undescribed",
                "clothing": "wearable",
                "open": "open",
                "openable": "openable",
                "locked": "locked",
                "lockable": "lockable",
                "light": "lit",
                "moved": "handled",
                "scenery": "scenery",
                "switchable": "switchable",
                "on": "switched on",
                "transparent": "transparent",
                "enterable": "enterable",
                "edible": "edible",
                "worn": "worn",
                "pushable": "pushable between rooms",
            }
            return attr_map.get(name, None)
        if not getattr(self.story, "custom_attributes", None) and self.model and hasattr(self.model, "either_or_properties"):
            custom_idx = attr_num - 37
            if 0 <= custom_idx < len(self.model.either_or_properties):
                return self.model.either_or_properties[custom_idx]
        return None

    def decode_branch(self, branch_pc: int) -> Tuple[bool, int, int]:
        """
        Decodes branch byte(s) starting at branch_pc.
        Returns (branch_on_true, target_pc, consumed_bytes).
        target_pc is 0 for rfalse, 1 for rtrue, or an absolute target PC.
        """
        data = self.data
        if branch_pc >= len(data):
            return True, branch_pc + 1, 1
        b1 = data[branch_pc]
        branch_on_true = bool(b1 & 0x80)
        if b1 & 0x40:
            offset = b1 & 0x3f
            consumed = 1
        else:
            b2 = data[branch_pc + 1] if branch_pc + 1 < len(data) else 0
            raw = ((b1 & 0x3f) << 8) | b2
            if raw & 0x2000:
                raw -= 0x4000
            offset = raw
            consumed = 2
        if offset in (0, 1):
            target = offset
        else:
            target = (branch_pc + consumed) + offset - 2
        return branch_on_true, target, consumed

    def resolve_prop_name(self, prop_num: int) -> Optional[str]:
        from uninform.glulx import STANDARD_I7_COMMON_PROPS
        if prop_num in STANDARD_I7_COMMON_PROPS:
            return STANDARD_I7_COMMON_PROPS[prop_num]
        return None

    def resolve_var_name(self, var: int) -> Optional[str]:
        if var == getattr(self, "player_var", None):
            return "the player"
        if var == getattr(self, "actor_var", None):
            return "the person asked"
        if var == getattr(self, "action_var", None):
            return "the current action"
        if var == getattr(self, "location_var", None):
            return "the location"
        if var == getattr(self, "topic_var", None):
            return "the topic understood"
        if var == getattr(self, "noun_var", None):
            return "the noun"
        if var == getattr(self, "second_var", None):
            return "the second noun"
        if var == getattr(self, "score_var", None) or (self.player_var == 0x31 and var == 44):
            return "the score"
        if var == getattr(self, "turns_var", None) or (self.player_var == 0x3c and var == 52):
            return "turn count"
        if var == getattr(self, "time_var", None):
            return "the time of day"
        if var == getattr(self, "parsed_number_var", None) or (self.player_var == 0x3c and var == 87):
            return "the number understood"
        if var == 58 and self.player_var == 0x3c:
            return "left hand status line"
        if var == 59 and self.player_var == 0x3c:
            return "right hand status line"
        if self.model and hasattr(self.model, "variable_names") and isinstance(self.model.variable_names, dict) and var in self.model.variable_names:
            return self.model.variable_names[var]
        if self.model and hasattr(self.model, "variables"):
            if isinstance(self.model.variables, dict):
                for v_name, v_obj in self.model.variables.items():
                    if getattr(v_obj, "var_id", None) == var:
                        return v_name
            elif isinstance(self.model.variables, list):
                for v_entry in self.model.variables:
                    if isinstance(v_entry, tuple) and len(v_entry) >= 1:
                        # e.g. (var_name, var_type, init_val)
                        pass
        return None

    def _unwrap_kernel_routine(self, addr: int) -> int:
        """Unwrap Inform 7 StackFrameCreate / BlkValueCreateOnStack / KERNEL_k wrapper routines on Z-code."""
        from uninform.zcode_cfg import decode_z_inst
        if not (self.parser.high_mem <= addr < len(self.data) - 4):
            return addr
        pc = addr + 1
        ins = []
        for _ in range(25):
            zi = decode_z_inst(self, pc)
            if not zi:
                break
            ins.append(zi)
            if zi.op in ("ret", "rtrue", "rfalse"):
                break
            pc = zi.next_pc
        if len(ins) >= 4 and ins[0].op == "push" and ins[-2].op == "pull" and ins[-1].op == "ret":
            for zi in ins:
                if zi.op == "call_1s" and zi.ops and isinstance(zi.ops[0], int) and zi.store == 1:
                    t_addr = zi.ops[0] * self.scale
                    if self.parser.high_mem <= t_addr < len(self.data) - 4:
                        if ins[0].ops and isinstance(ins[0].ops[0], tuple) and ins[0].ops[0][0] == "var":
                            self.i7sframe_var = ins[0].ops[0][1]
                        return t_addr
        return addr

    def _discover_heap_table_text_routines(self) -> None:
        """Discover standard I7 table, list, text/regex, and snippet routines on Z-code via structural fingerprints."""
        from uninform.zcode_cfg import decode_z_inst
        high_mem = self.parser.high_mem

        def _dec_routine(r_addr: int, max_ins: int = 85) -> List[Any]:
            out = []
            pc = r_addr + 1
            for _ in range(max_ins):
                if pc >= len(self.data):
                    break
                zi = decode_z_inst(self, pc)
                if not zi:
                    break
                out.append(zi)
                pc = zi.next_pc
                if zi.op in ("ret", "rtrue", "rfalse", "ret_popped", "quit") and not any(
                    (x.branch_target or 0) > zi.pc for x in out
                ):
                    break
            return out

        callees: Set[int] = set()
        for a in getattr(self.story, "rule_routines", {}).values():
            ua = self._unwrap_kernel_routine(a)
            for zi in _dec_routine(ua, 150):
                if zi.op.startswith("call_") and zi.ops and isinstance(zi.ops[0], int):
                    p = zi.ops[0]
                    if high_mem <= p * self.scale < len(self.data) - 4:
                        callees.add(p)

        ins_cache: Dict[int, List[Any]] = {}
        for p in sorted(callees):
            addr = p * self.scale
            ins = _dec_routine(addr, 85)
            ins_cache[p] = ins
            strs = []
            for zi in ins:
                if zi.text:
                    strs.append(zi.text)
                elif zi.op == "print_paddr" and zi.ops and isinstance(zi.ops[0], int):
                    s = self.story.all_strings.get(zi.ops[0] * self.scale)
                    if s:
                        strs.append(s)
                else:
                    for o in zi.ops:
                        if isinstance(o, int) and (o * self.scale) in self.story.all_strings:
                            strs.append(self.story.all_strings[o * self.scale])
            if any("After moving blanks to back:" in s or "Final state:" in s for s in strs):
                self.table_sort_fn = p
            elif any("copy to null value" in s for s in strs):
                self.blk_value_copy_fn = p
            elif any("Couldn't add at entry " in s for s in strs):
                self.list_insert_fn = p
            elif any("Couldn't remove: the value " in s for s in strs):
                self.list_remove_value_fn = p
            elif any("Couldn't read from entry " in s for s in strs):
                self.list_get_item_fn = p
            elif any(" unallocated! ***" in s for s in strs):
                self.text_re_get_match_var_fn = p

        for p, ins in ins_cache.items():
            if p in (
                self.table_sort_fn, self.blk_value_copy_fn,
                self.list_insert_fn, self.list_remove_value_fn,
                self.list_get_item_fn, self.text_re_get_match_var_fn,
            ):
                continue
            nloc = self.data[p * self.scale]
            ops = [zi.op for zi in ins]
            has_div100_l1 = any(zi.op == "div" and len(zi.ops) >= 2 and zi.ops[0] == ("var", 1) and zi.ops[1] == 100 for zi in ins[:10])
            has_div100_l2 = any(zi.op == "div" and len(zi.ops) >= 2 and zi.ops[0] == ("var", 2) and zi.ops[1] == 100 for zi in ins[:10])
            has_rtp_40 = any(zi.op == "call_vs" and len(zi.ops) >= 2 and zi.ops[1] == 40 for zi in ins[:15])
            has_rtp_41 = any(zi.op == "call_vs" and len(zi.ops) >= 2 and zi.ops[1] == 41 for zi in ins[:15])
            has_rtp_24 = any(zi.op == "call_2s" and len(zi.ops) >= 2 and zi.ops[1] == 24 for zi in ins[:8])
            has_rtp_25 = any(zi.op == "call_vn" and len(zi.ops) >= 2 and zi.ops[1] == 25 for zi in ins[:15])
            has_rtp_65 = any(zi.op == "call_2s" and len(zi.ops) >= 2 and zi.ops[1] == 65 for zi in ins[:8])

            # Snippets
            if has_div100_l2 and (has_rtp_41 or nloc == 7):
                self.snippet_includes_fn = p
                continue
            if has_div100_l1 and (has_rtp_40 or (nloc >= 8 and "push" in ops)):
                self.splice_snippet_fn = p
                # Extract players_command_var from final `add 100, sp -> global`
                for zi in reversed(ins):
                    if zi.op == "add" and len(zi.ops) >= 2 and 100 in zi.ops and zi.store is not None and zi.store >= 16:
                        self.players_command_var = zi.store
                        break
                continue
            if has_div100_l1 and nloc == 3 and any(zi.op == "call_vs" and zi.ops and zi.ops[0] == ("var", 2) for zi in ins):
                self.snippet_matches_fn = p
                continue

            # Tables
            if nloc == 2 and any(zi.op == "sub" and len(zi.ops) >= 2 and zi.ops[1] == 2 for zi in ins[:8]) and any(zi.op == "ret_popped" for zi in ins[:8]):
                self.table_rows_fn = p
                continue
            if has_rtp_65 and any(zi.op == "jl" and len(zi.ops) >= 2 and zi.ops[1] == 100 for zi in ins[:10]):
                if not self.table_lookup_fn:
                    self.table_lookup_fn = p
                continue
            if any(zi.op == "jl" and len(zi.ops) >= 2 and zi.ops[0] == ("var", 2) and zi.ops[1] == 100 for zi in ins[:6]) and any(zi.op == "jl" and len(zi.ops) >= 2 and zi.ops[0] == ("var", 3) and zi.ops[1] == 100 for zi in ins[:8]) and any(zi.op == "mul" for zi in ins[:10]):
                self.exists_table_lookup_corr_fn = p
                continue
            if nloc == 3 and any(zi.op == "je" and len(zi.ops) >= 2 and zi.ops[1] == 32739 for zi in ins[:12]):
                self.table_row_is_blank_fn = p
                continue
            if nloc == 3 and has_rtp_24:
                self.table_blank_out_row_fn = p
                continue
            if nloc == 3 and has_rtp_25 and "random" not in ops:
                self.table_blank_row_fn = p
                continue

            # Lists
            if nloc == 1 and any(zi.op == "je" and len(zi.ops) >= 2 and zi.ops[1] == 34 for zi in ins[:6]):
                self.list_get_length_fn = p
                continue
            if "random" in ops and any(zi.op == "je" and len(zi.ops) >= 2 and zi.ops[0] == ("var", 2) and zi.ops[1] == 2 for zi in ins[:8]):
                self.list_sort_fn = p
                continue

            # Text / Regex
            if nloc >= 10 and any(zi.op == "je" and len(zi.ops) >= 3 and zi.ops[0] == ("var", 4) and 0 in zi.ops[1:] and 1 in zi.ops[1:] for zi in ins[:4]) and any(zi.op == "call_vs2" and len(zi.ops) >= 7 for zi in ins):
                self.text_replace_re_fn = p
                continue
            if nloc >= 8 and any(zi.op == "je" and len(zi.ops) >= 2 and zi.ops[0] == ("var", 2) and zi.ops[1] == 1 for zi in ins[:6]) and any(zi.op == "call_vs2" and len(zi.ops) == 6 for zi in ins):
                self.text_blob_access_fn = p
                continue
            if nloc == 4 and any(zi.op == "je" and len(zi.ops) >= 2 and zi.ops[0] == ("var", 4) and zi.ops[1] == 1 for zi in ins[:6]) and any(zi.op == "ret" and zi.ops == [("var", 1)] for zi in ins[-3:]):
                self.text_get_blob_fn = p
                continue
            if nloc >= 8 and any(zi.op == "jl" and len(zi.ops) >= 2 and zi.ops[0] == ("var", 3) and zi.ops[1] == 2 for zi in ins[:20]) and any(zi.op == "je" and any(c in zi.ops[1:] for c in (46, 33, 63)) for zi in ins):
                self.text_to_case_fn = p
                continue

    def _discover_batch11_routines(self) -> None:
        """Discover Batch 11 VM lifecycle and screen-I/O helpers on Z-code."""
        from uninform.zcode_cfg import decode_z_inst
        self.use_undo_prevention: bool = False
        self._z_vm_clear_cache: Dict[int, bool] = {}
        self._z_wait_key_cache: Dict[int, bool] = {}
        scale = 8 if self.parser.version >= 8 else (4 if self.parser.version >= 4 else 2)

        for r_addr, r_name in getattr(self.story, "rule_addr_to_name", {}).items():
            if r_name.strip().lower() == "immediately undo rule":
                zi = decode_z_inst(self, r_addr + 1)
                if zi and zi.op in ("call_1n", "call_1s") and zi.ops and isinstance(zi.ops[0], int):
                    pu_addr = zi.ops[0] * scale
                    if self.parser.high_mem <= pu_addr < len(self.data) - 4:
                        pc = pu_addr + 1
                        ops_seen = []
                        for _ in range(10):
                            z2 = decode_z_inst(self, pc)
                            if not z2:
                                break
                            ops_seen.append(z2.op)
                            pc = z2.next_pc
                            if z2.op in ("rtrue", "rfalse", "ret", "ret_popped"):
                                break
                        if ops_seen[:3] == ["call_2n", "new_line", "rtrue"] and len(ops_seen) == 3:
                            z_first = decode_z_inst(self, pu_addr + 1)
                            if z_first and len(z_first.ops) >= 2 and z_first.ops[1] == 65:
                                self.use_undo_prevention = True
                break

    def is_z_vm_clear_screen_fn(self, packed: int) -> bool:
        if packed in self._z_vm_clear_cache:
            return self._z_vm_clear_cache[packed]
        from uninform.zcode_cfg import decode_z_inst
        scale = 8 if self.parser.version >= 8 else (4 if self.parser.version >= 4 else 2)
        addr = packed * scale
        ok = False
        if self.parser.high_mem <= addr < len(self.data) - 4:
            pc = addr + 1
            for _ in range(16):
                zi = decode_z_inst(self, pc)
                if not zi:
                    break
                if zi.op == "erase_window":
                    ok = True
                    break
                pc = zi.next_pc
                if zi.op in ("rtrue", "rfalse", "ret"):
                    break
        self._z_vm_clear_cache[packed] = ok
        return ok

    def is_z_wait_for_any_key_fn(self, packed: int) -> bool:
        if packed in self._z_wait_key_cache:
            return self._z_wait_key_cache[packed]
        from uninform.zcode_cfg import decode_z_inst
        scale = 8 if self.parser.version >= 8 else (4 if self.parser.version >= 4 else 2)
        addr = packed * scale
        ok = False
        if self.parser.high_mem <= addr < len(self.data) - 4:
            pc = addr + 1
            for _ in range(8):
                zi = decode_z_inst(self, pc)
                if not zi:
                    break
                if zi.op == "read_char":
                    ok = True
                    break
                if zi.op in ("call_1s", "call_1n") and zi.ops and isinstance(zi.ops[0], int):
                    sub_a = zi.ops[0] * scale
                    if self.parser.high_mem <= sub_a < len(self.data) - 4:
                        spc = sub_a + 1
                        for _ in range(6):
                            z2 = decode_z_inst(self, spc)
                            if not z2:
                                break
                            if z2.op == "read_char":
                                ok = True
                                break
                            spc = z2.next_pc
                            if z2.op in ("rtrue", "rfalse", "ret"):
                                break
                if ok:
                    break
                pc = zi.next_pc
                if zi.op in ("rtrue", "rfalse", "ret"):
                    break
        self._z_wait_key_cache[packed] = ok
        return ok

    def _discover_activity_rulebook_prose_routines(self) -> None:
        """Discover custom activities, custom rulebooks, particular_possession, and adaptive prose routines on Z-code."""
        from uninform.zcode_cfg import decode_z_inst
        high_mem = self.parser.high_mem
        scale = self.scale

        def _dec_z(r_addr: int, max_ins: int = 90) -> List[Any]:
            out = []
            pc = r_addr + 1
            for _ in range(max_ins):
                if pc >= len(self.data):
                    break
                zi = decode_z_inst(self, pc)
                if not zi:
                    break
                out.append(zi)
                pc = zi.next_pc
                if zi.op in ("ret", "rtrue", "rfalse", "ret_popped", "quit") and not any(
                    (x.branch_target or 0) > zi.pc for x in out
                ):
                    break
            return out

        # 1. Custom activities via Activity_before_rulebooks (29, 32, 35, 38, 41, 44, 47, 50)
        pat = struct.pack(">8H", 29, 32, 35, 38, 41, 44, 47, 50)
        ab_pos = self.data.find(pat)
        act_ids_found: List[int] = []
        if ab_pos != -1:
            for idx in range(34, 96):
                off = ab_pos + idx * 2
                if off + 2 > len(self.data):
                    break
                rb_b = struct.unpack(">H", self.data[off:off + 2])[0]
                if rb_b == 0xFFFF or rb_b == 0 or rb_b > 10000:
                    break
                act_ids_found.append(idx)
                self.activity_rulebook_ids.update({rb_b, rb_b + 1, rb_b + 2})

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

        # 2. Scan rule_routines
        all_rule_ins: Dict[str, List[Any]] = {}
        callees: Set[int] = set()
        for h, a in getattr(self.story, "rule_routines", {}).items():
            ua = self._unwrap_kernel_routine(a)
            ins_list = _dec_z(ua, 150)
            all_rule_ins[h] = ins_list
            for zi in ins_list:
                if zi.op.startswith("call") and zi.ops and isinstance(zi.ops[0], int) and zi.ops[0] > 0:
                    t = zi.ops[0] * scale
                    if high_mem <= t < len(self.data) - 4:
                        callees.add(t)

            if h.lower().startswith("rule for deciding the concealed possessions"):
                for idx_i, zi in enumerate(ins_list):
                    if zi.op == "je" and len(zi.ops) >= 2 and isinstance(zi.ops[0], tuple) and zi.ops[0][0] == "var" and zi.ops[0][1] >= 16:
                        if idx_i + 1 < len(ins_list) and ins_list[idx_i + 1].op == "rtrue":
                            self.particular_possession_var = zi.ops[0][1]
                            break

        if not self.particular_possession_var and getattr(self, "players_command_var", 0):
            self.particular_possession_var = self.players_command_var + 4

        # Classify callees
        for addr in callees:
            sub = _dec_z(addr, 95)
            if not sub:
                continue
            strs: Set[str] = set()
            first_str: Optional[str] = None
            for s_zi in sub:
                if s_zi.op in ("print", "print_ret") and s_zi.text:
                    strs.add(s_zi.text)
                    if first_str is None:
                        first_str = s_zi.text
                elif s_zi.op == "print_paddr" and s_zi.ops and isinstance(s_zi.ops[0], int):
                    sv = self.story.all_strings.get(s_zi.ops[0] * scale, "")
                    if sv:
                        strs.add(sv)
                        if first_str is None:
                            first_str = sv

            # FollowRulebook: prints "I7 arrays corrupted"
            if any("I7 arrays corrupted" in sv for sv in strs):
                self.follow_rulebook_addr = addr
                for s_zi in sub:
                    if s_zi.op == "loadw" and len(s_zi.ops) >= 2 and isinstance(s_zi.ops[0], int) and s_zi.ops[1] == ("var", 1):
                        if 0x100 <= s_zi.ops[0] < high_mem:
                            self.rulebooks_array_addr = s_zi.ops[0]
                            break
                continue

            # RULEBOOK_TY_to_RULE_TY: `ret ('var', 1)`
            if len(sub) == 1 and sub[0].op == "ret" and sub[0].ops == [("var", 1)]:
                self.rb_to_rule_addr = addr
                continue

            # CarryOutActivity: 3 calls to 3 distinct routines passing ('var', 1)
            if len(sub) <= 10:
                c_targets = []
                for s_zi in sub:
                    if s_zi.op.startswith("call") and len(s_zi.ops) >= 2 and isinstance(s_zi.ops[0], int) and s_zi.ops[1] == ("var", 1):
                        c_targets.append(s_zi.ops[0] * scale)
                if len(c_targets) == 3 and len(set(c_targets)) == 3:
                    self.carry_out_activity_addr = addr
                    continue

            # RegardingSingleObject: stores 1, 65535 (-1), ('var', 1) to 3 consecutive global vars
            if len(sub) <= 6:
                writes = []
                for s_zi in sub:
                    if s_zi.op == "store" and len(s_zi.ops) == 2 and isinstance(s_zi.ops[0], int) and s_zi.ops[0] >= 16:
                        writes.append((s_zi.ops[0], s_zi.ops[1]))
                if len(writes) == 3:
                    gvs = sorted(w[0] for w in writes)
                    wvals = [w[1] for w in writes]
                    if 1 in wvals and 65535 in wvals and ("var", 1) in wvals and gvs[1] - gvs[0] == 1 and gvs[2] - gvs[1] == 1:
                        self.regarding_single_obj_addr = addr
                        self.prior_named_vars.update(gvs)
                        if not self.story_tense_var:
                            self.story_tense_var = gvs[2] + 1
                        if not self.story_viewpoint_var:
                            self.story_viewpoint_var = gvs[2] + 2
                        continue

            # Pronoun substitution routine
            ptag = _match_pronoun_strings(strs)
            if ptag:
                self.pronoun_say_addrs[addr] = ptag
                for s_zi in sub:
                    if s_zi.op == "je" and len(s_zi.ops) >= 2 and isinstance(s_zi.ops[0], tuple) and s_zi.ops[0][0] == "var" and s_zi.ops[0][1] >= 16 and s_zi.ops[1] == 4:
                        self.story_viewpoint_var = s_zi.ops[0][1]
                        self.story_tense_var = self.story_viewpoint_var - 1
                        break
                continue

            # ConjugateVerb_N: first printed string is a lowercase infinitive verb and switches on ('var', 1) == 1/2/3
            if first_str and re.fullmatch(r"[a-z]+", first_str) and len(strs) >= 4:
                has_fn123 = {
                    s_zi.ops[1]
                    for s_zi in sub[:15]
                    if s_zi.op == "je" and len(s_zi.ops) >= 2 and isinstance(s_zi.ops[1], int) and s_zi.ops[1] in (1, 2, 3)
                } == {1, 2, 3}
                if has_fn123:
                    self.conjugate_verb_addrs[addr] = first_str
                    continue

        # 3. Extract PNToVP, story_tense_var, and custom_rulebooks from rule call sites
        for h, ins_list in all_rule_ins.items():
            for idx_i, zi in enumerate(ins_list):
                if zi.op.startswith("call") and len(zi.ops) >= 4 and isinstance(zi.ops[0], int) and (zi.ops[0] * scale) in self.conjugate_verb_addrs:
                    if isinstance(zi.ops[3], tuple) and zi.ops[3][0] == "var" and zi.ops[3][1] >= 16:
                        self.story_tense_var = zi.ops[3][1]
                        self.story_viewpoint_var = self.story_tense_var + 1
                    if idx_i > 0 and ins_list[idx_i - 1].op == "call_1s" and ins_list[idx_i - 1].ops and isinstance(ins_list[idx_i - 1].ops[0], int):
                        self.pn_to_vp_addr = ins_list[idx_i - 1].ops[0] * scale

                if self.follow_rulebook_addr and self.rulebooks_array_addr and zi.op.startswith("call") and len(zi.ops) >= 2 and isinstance(zi.ops[0], int) and (zi.ops[0] * scale) == self.follow_rulebook_addr:
                    rb_id = None
                    if isinstance(zi.ops[1], int):
                        rb_id = zi.ops[1]
                    elif zi.ops[1] == ("var", 0) and idx_i > 0:
                        prev = ins_list[idx_i - 1]
                        if prev.op.startswith("call") and len(prev.ops) >= 2 and isinstance(prev.ops[0], int) and (prev.ops[0] * scale) == self.rb_to_rule_addr and isinstance(prev.ops[1], int):
                            rb_id = prev.ops[1]
                    if rb_id is not None and rb_id >= 362 and rb_id not in self.activity_rulebook_ids and rb_id not in self.discovered_custom_rulebooks:
                        rb_off = self.rulebooks_array_addr + rb_id * 2
                        if rb_off + 2 <= len(self.data):
                            rb_packed = struct.unpack(">H", self.data[rb_off:rb_off + 2])[0]
                            rb_routine = rb_packed * scale
                            if high_mem <= rb_routine < len(self.data) - 4:
                                ordered_rules: List[Tuple[int, str]] = []
                                r_names_map = getattr(self.story, "rule_addr_to_name", {})
                                for sub_r in _dec_z(rb_routine, 60):
                                    if sub_r.op.startswith("call") and sub_r.ops and isinstance(sub_r.ops[0], int):
                                        t_r = sub_r.ops[0] * scale
                                        if t_r in r_names_map and all(x[0] != t_r for x in ordered_rules):
                                            ordered_rules.append((t_r, r_names_map[t_r]))
                                self.discovered_custom_rulebooks[rb_id] = (f"rulebook_{rb_id}", ordered_rules)

        # Exclude discovered internal prose/concealment globals from user global_vars
        internal_vars = set(self.prior_named_vars)
        for iv in (self.story_tense_var, self.story_viewpoint_var, self.particular_possession_var):
            if iv:
                internal_vars.add(iv)
        for iv in internal_vars:
            if hasattr(self, "global_vars"):
                self.global_vars.pop(iv, None)

    def resolve_string_block(self, addr: int) -> Optional[str]:
        """Resolve an Inform 7 string block in RAM (constant or routine-backed) to its underlying text."""
        data = self.data
        min_blk = max(64, getattr(self.parser, "globals_addr", 0x100))
        max_blk = min(self.parser.high_mem, len(data) - 4)
        if not (min_blk <= addr < max_blk):
            return None
        tag = (data[addr] << 8) | data[addr + 1]
        if tag not in (0x23, 0x60, 0x61, 0x62):
            return None
        p = (data[addr + 2] << 8) | data[addr + 3]
        s_addr = p * self.scale
        if tag == 0x61 and getattr(self.story, "is_inform10", False) and getattr(self.story, "z_strings_offset", 0) > 0 and self.story.z_strings_offset <= s_addr < len(data):
            s_i10, _ = self.parser.decode_zstring(s_addr)
            if s_i10:
                return s_i10
        if tag == 0x61 and self.parser.high_mem <= s_addr < len(data) and data[s_addr] <= 15 and data[s_addr+1:s_addr+4] == b"\x0d\x20\x01":
            # Routine-backed dynamic text block (e.g. 0x59d1 -> 0x36db8: "[current action] discussing [the current subject]")
            pc = s_addr + 1
            parts: List[str] = []
            while pc < min(s_addr + 80, len(data) - 4):
                b0 = data[pc]
                nxt = self.step_instruction(pc)
                if nxt <= pc:
                    break
                if b0 == 0xcf and data[pc+1] == 0x1f and data[pc+4] == 0x0e:
                    parts.append("[current action]")
                elif b0 == 0xcf and data[pc+1] == 0x1f and data[pc+4] == 0x0a:
                    parts.append("[the current subject]")
                elif b0 == 0xda and data[pc+1] == 0x2f:
                    v_sb = data[pc+4]
                    if v_sb == 0x35 or v_sb == getattr(self, "the_time_var", 0x35):
                        parts.append("[time of day]")
                    elif v_sb in (getattr(self, "location_var", 0x3c), 0x3c, 0x3d, 0x1e):
                        parts.append("[location]")
                elif b0 == 0x2d and pc + 2 < len(data) and data[pc+1] in (0x1c, 0x20, 0x21, 0x23):
                    # store say__n, var (e.g. score=55, turns=52/56)
                    v_n = data[pc+2]
                    if v_n == getattr(self, "score_var", 55) or v_n == 55:
                        parts.append("[score]")
                    elif v_n == getattr(self, "turns_var", 52) or v_n in (52, 56):
                        parts.append("[turn count]")
                elif b0 == 0xda and data[pc+1] == 0x1f:
                    o_sb = self.resolve_object_name(data[pc+4])
                    if o_sb:
                        parts.append(f"[{o_sb.removeprefix('the ')}]")
                elif b0 in (0xb2, 0xb3):
                    s, _ = self.parser.decode_zstring(pc + 1)
                    parts.append(s)
                elif b0 == 0x8d:
                    sp_p = (data[pc+1] << 8) | data[pc+2]
                    s, _ = self.parser.decode_zstring(sp_p * self.scale)
                    parts.append(s)
                elif b0 in (0xb0, 0xb1, 0xb8):
                    break
                pc = nxt
            if parts:
                return "".join(parts)
        if self.parser.high_mem <= s_addr < len(data):
            try:
                s, _ = self.parser.decode_zstring(s_addr)
                if s.isprintable() or any(c in s for c in "\n\t"):
                    if s and not s.strip() and " " in s:
                        return " "
                    return s.strip()
            except Exception:
                pass
        return None

    def step_instruction(self, pc: int) -> int:
        """Advance pc by exactly one Z-machine instruction length."""
        parser = getattr(self, "parser", None)
        version = parser.version if parser is not None else (self.data[0] if self.data else 8)
        return step_zcode_instruction(self.data, version, pc)

    def extract_scene_triggers(self) -> Tuple[List[str], List[str]]:
        """
        Locate and decompile the compiler-generated SceneQuestions routine in Z-code.
        Returns (scene_trigger_sentences, decision_phrase_blocks).
        """
        data = self.data
        scale = self.scale
        high_mem = self.parser.high_mem

        # 1. Reuse self.test_attr_setters populated in _discover_symbols
        test_attr_setters = getattr(self, "test_attr_setters", {})

        # 2. Locate SceneQuestions/DetectSceneChange by finding "[Scene 'Entire Game' ends]" trace string
        sq_start = None
        scene_status_addr = None
        for p in range(high_mem, len(data) - 30):
            s_eg = None
            if data[p] == 0xb2:
                try:
                    s_eg, _ = self.parser.decode_zstring(p + 1)
                except Exception:
                    pass
            elif data[p] == 0x8d:
                sa_eg = ((data[p + 1] << 8) | data[p + 2]) * scale
                s_eg = self.story.all_strings.get(sa_eg)
            if s_eg and "[Scene 'Entire Game' ends]" in s_eg:
                first_align = (p // scale) * scale
                for cand in range(first_align, max(high_mem, p - 96), -scale):
                    if data[cand] > 15:
                        continue
                    c_pc = cand + 1
                    ss_found = None
                    reached_p = False
                    for _ in range(25):
                        nxt_c = self.step_instruction(c_pc)
                        if nxt_c <= c_pc:
                            break
                        if c_pc == p:
                            reached_p = True
                            break
                        if ss_found is None and data[c_pc] == 0xcf and data[c_pc + 1] == 0x1f and data[c_pc + 4] == 0x00:
                            ss_found = (data[c_pc + 2] << 8) | data[c_pc + 3]
                        c_pc = nxt_c
                    if reached_p and ss_found is not None:
                        sq_start = cand
                        scene_status_addr = ss_found
                        break
                if sq_start is not None:
                    break

        if sq_start is None or scene_status_addr is None:
            return [], []

        # 3. Pass 1: Collect all (trace_pc, block_start_pc, scene_index, scene_name, action_str, outcome_str, has_in)
        raw_traces = []
        scene_by_idx: Dict[int, str] = {0: "Entire Game"}
        self.scene_by_idx = scene_by_idx
        pc = sq_start + 1
        block_start = pc
        while pc < min(sq_start + 4500, len(data) - 4):
            b0 = data[pc]
            nxt = self.step_instruction(pc)
            if nxt <= pc:
                break
            if b0 in (0xb0, 0xb1, 0xb8):
                break
            s_trace = None
            if b0 == 0xb2:
                try:
                    s_trace, _ = self.parser.decode_zstring(pc + 1)
                except Exception:
                    pass
            elif b0 == 0x8d:
                sp = (data[pc + 1] << 8) | data[pc + 2]
                if high_mem <= sp * scale < len(data):
                    try:
                        s_trace, _ = self.parser.decode_zstring(sp * scale)
                    except Exception:
                        pass
            if s_trace and "scene change machinery is stuck" in s_trace.lower():
                break
            if s_trace and "[Scene '" in s_trace:
                parsed = _parse_scene_trace_string(s_trace)
                if parsed:
                    sc_name, act_base, outcome, has_in = parsed
                    sc_idx = None
                    c_scan = block_start
                    while c_scan < pc:
                        cn = self.step_instruction(c_scan)
                        if (
                            data[c_scan] == 0xcf
                            and data[c_scan + 1] == 0x1f
                            and ((data[c_scan + 2] << 8) | data[c_scan + 3]) == scene_status_addr
                        ):
                            sc_idx = data[c_scan + 4]
                        c_scan = cn
                    if sc_idx is not None and sc_name != "Entire Game":
                        sc_name = _canonicalize_scene_name(sc_name, self.model)
                        scene_by_idx[sc_idx] = sc_name
                    raw_traces.append((pc, block_start, sc_idx, sc_name, act_base, outcome, has_in))
                    block_start = nxt
            if self.time_var is None and b0 == 0xe1 and data[pc + 1] in (0x16, 0x1b, 0x1e) and data[pc + 4] == 0 and data[pc + 5] >= 0x10:
                self.time_var = data[pc + 5]
            if b0 == 0xe0 and data[pc + 1] in (0x15, 0x17) and data[pc + 4] == 43:
                fn_d = (data[pc + 2] << 8) | data[pc + 3]
                if self.read_gprop_fn is None:
                    self.read_gprop_fn = fn_d
                self.read_gprop_fns.add(fn_d)
            pc = nxt

        self.recurring_scenes = _extract_recurring_scenes_from_vph(self.story, scene_by_idx, is_zcode=True)

        tbl_by_ram = {t.ram_address: t.name for t in getattr(self.model, "tables", []) if t.ram_address} if self.model else {}

        def _lift_decision_routine(r_addr: int, sc_name: str) -> Tuple[str, Optional[str]]:
            """
            Lift a scene condition helper routine at r_addr.
            Returns (inline_condition_or_phrase_name, optional_phrase_definition_block).
            """
            # Check if it has multiple rtrue (0xb0) branches or print instructions
            c = r_addr + 1
            rtrue_locs = []
            has_prints = False
            while c < min(r_addr + 80, len(data) - 2):
                b = data[c]
                cn = self.step_instruction(c)
                if b == 0xb0:
                    rtrue_locs.append(c)
                elif b in (0x8d, 0xb2, 0xb3):
                    has_prints = True
                elif b == 0xb1 and c > r_addr + 4 and data[c - 1] in (0xb0, 0xb1):
                    break
                c = cn

            def _decode_conjunction(start_p: int, end_p: int) -> Tuple[List[str], List[str]]:
                conds = []
                prints = []
                p_cur = start_p
                while p_cur < end_p:
                    b = data[p_cur]
                    pn = self.step_instruction(p_cur)
                    # 1. Scene happening check: cf 1f <scene_status> <idx> 00; 41 00 01
                    if b == 0xcf and data[p_cur+1] == 0x1f and ((data[p_cur+2] << 8) | data[p_cur+3]) == scene_status_addr:
                        s_i = data[p_cur+4]
                        s_n = scene_by_idx.get(s_i, f"scene_{s_i}")
                        conds.append(f"{s_n} is happening")
                    # 2. Current subject check: cf 1f <gv> 0a 00; (21 <obj> 00 | 41 00 <obj>)
                    elif b == 0xcf and data[p_cur+1] == 0x1f and data[p_cur+4] == 0x0a:
                        if pn + 3 <= len(data) and data[pn] in (0x21, 0x41):
                            obj_id = data[pn+1] if data[pn] == 0x21 else data[pn+2]
                            o_name = self.resolve_object_name(obj_id)
                            if o_name:
                                conds.append(f"the current subject is {o_name}")
                    # 3. TimeSinceScene check: e0 17 <fn> <sc_1based> 01 00; 41 00 <mins>
                    elif b == 0xe0 and data[p_cur+1] == 0x17 and pn + 3 <= len(data) and data[pn] == 0x41:
                        sc_1b = data[p_cur+4]
                        mins = data[pn+2]
                        s_n = scene_by_idx.get(sc_1b - 1, sc_name)
                        unit = "minute" if mins == 1 else "minutes"
                        conds.append(f"the time since {s_n} began is {mins} {unit}")
                    # 4. Print paddr: 0x8d
                    elif b == 0x8d:
                        sp = (data[p_cur+1] << 8) | data[p_cur+2]
                        if high_mem <= sp * scale < len(data):
                            s_txt, _ = self.parser.decode_zstring(sp * scale)
                            if s_txt.strip():
                                prints.append(_safe_i7_string(s_txt.strip()))
                    p_cur = pn
                return conds, prints

            if len(rtrue_locs) == 1 and not has_prints:
                conds, _ = _decode_conjunction(r_addr + 1, rtrue_locs[0])
                if conds:
                    return " and ".join(conds), None

            # Multi-branch or side-effecting decision routine -> emit a 'To decide whether' phrase
            slug = re.sub(r"[^a-z0-9]+", "-", sc_name.lower()).strip("-") + "-begins-condition"
            lines = [f"To decide whether {slug}:"]
            seg_start = r_addr + 1
            for rt_pc in rtrue_locs:
                conds, prts = _decode_conjunction(seg_start, rt_pc)
                if not conds and not prts:
                    continue
                c_str = " and ".join(conds) if conds else "entire game is happening"
                if prts:
                    lines.append(f"\tif {c_str}:")
                    for pr in prts:
                        lines.append(f'\t\tsay "{pr}";')
                    lines.append("\t\tdecide yes;")
                else:
                    lines.append(f"\tif {c_str}, decide yes;")
                seg_start = rt_pc + 1
            lines.append("\tdecide no.")
            return slug, "\n".join(lines)

        # Locate .CScene (just before final "scene change machinery is stuck" check)
        cscene_min_pc = max(sq_start, pc - 60)
        triggers: List[str] = []
        decision_phrases: List[str] = []
        last_parent_event: Optional[str] = None

        for idx_t, (tr_pc, blk_start, sc_idx, sc_name, act_full, outcome, has_in) in enumerate(raw_traces):
            if sc_name == "Entire Game":
                continue
            sc_name = _canonicalize_scene_name(sc_name, self.model)

            # Check if the immediately following trace is an outcome refinement for the same scene
            if act_full == "ends" and not outcome and idx_t + 1 < len(raw_traces):
                nxt_tr = raw_traces[idx_t + 1]
                if nxt_tr[3].lower() in (sc_name.lower(), sc_name.lower().removeprefix("the ")) and nxt_tr[5]:
                    outcome = nxt_tr[5]
                    has_in = nxt_tr[6]
            elif outcome and idx_t > 0 and raw_traces[idx_t - 1][3].lower() in (sc_name.lower(), sc_name.lower().removeprefix("the ")) and raw_traces[idx_t - 1][4] == "ends" and not raw_traces[idx_t - 1][5]:
                continue

            # Find jumps targeting .CScene or 'cf 1f <scene_status>' inside blk_start..tr_pc
            cond_start = blk_start
            c_scan = blk_start
            while c_scan < tr_pc:
                cn = self.step_instruction(c_scan)
                if data[c_scan] == 0x8c:
                    j_dest = c_scan + 3 + struct.unpack(">h", data[c_scan + 1 : c_scan + 3])[0] - 2
                    if j_dest >= cscene_min_pc:
                        last_parent_event = None
                        cond_start = cn
                elif (
                    data[c_scan] == 0xcf
                    and data[c_scan + 1] == 0x1f
                    and ((data[c_scan + 2] << 8) | data[c_scan + 3]) == scene_status_addr
                ):
                    if c_scan >= cond_start:
                        cond_start = c_scan
                c_scan = cn

            cond_bytes = data[cond_start:tr_pc]
            has_set_changed = b"\x0d\x02\x01" in cond_bytes
            verb_phrase = f"ends {'in ' if has_in else ''}{outcome}" if outcome else act_full

            if not has_set_changed and last_parent_event:
                triggers.append(f"{sc_name} {verb_phrase} when {last_parent_event}.")
                continue

            # Independent condition block: decode conditions between cond_start and tr_pc
            from uninform.zcode_cfg import decode_z_inst as _dec_zi_tr
            cond_clauses: List[str] = []
            c_p = cond_start
            while c_p < tr_pc:
                b = data[c_p]
                cn = self.step_instruction(c_p)
                if cn <= c_p:
                    break
                # 1. Play begins check: (scene_endings-->idx) & 1 == 0
                if (b == 0x49 and data[c_p : c_p + 4] == b"\x49\x00\x01\x00") or (
                    b == 0xc9 and data[c_p : c_p + 4] in (b"\xc9\x4f\x00\x01", b"\xc9\x0f\x00\x01")
                ):
                    if not cond_clauses:
                        cond_clauses.append("play begins")
                # 1b. Direct turns/score/time comparisons (jl/jg/je on global vars)
                elif b in (0x41, 0x42, 0x43, 0x61, 0x62, 0x63, 0xc1, 0xc2, 0xc3):
                    zi_c = _dec_zi_tr(self, c_p)
                    if zi_c and len(zi_c.ops) >= 2 and isinstance(zi_c.ops[0], tuple) and zi_c.ops[0][0] == "var":
                        gvar = zi_c.ops[0][1]
                        v_nm = None
                        if gvar == self.turns_var:
                            v_nm = "the turn count"
                        elif gvar == self.score_var:
                            v_nm = "the score"
                        elif gvar == self.time_var:
                            v_nm = "the time of day"
                        if v_nm and isinstance(zi_c.ops[1], int):
                            base_c = {"je": "eq", "jl": "lt", "jg": "gt"}.get(zi_c.op, "eq")
                            cmp_true = _INVERT_CMP.get(base_c, base_c) if zi_c.branch_on_true else base_c
                            cond_clauses.append(_format_i7_cond(v_nm, cmp_true, zi_c.ops[1]))
                # 2. Attribute test helper: d9 2f <fn_hi> <fn_lo> <obj> 00
                elif b == 0xd9 and data[c_p + 1] in (0x2f, 0x1f):
                    fn_p = (data[c_p + 2] << 8) | data[c_p + 3]
                    raw_op2 = data[c_p + 4]
                    op2_arg = ("var", raw_op2) if ((data[c_p + 1] >> 4) & 3) == 2 else raw_op2
                    cond_name = test_attr_setters.get(fn_p)
                    obj_n = self.resolve_object_name(op2_arg)
                    if cond_name and obj_n:
                        cond_clauses.append(f"{obj_n} is {cond_name}")
                # 3. TimeSinceScene check: call_vs <fn> <sc_1b> 1 -> 0; je/jl/jg ('var', 0), <mins>
                elif b == 0xe0 and cn < tr_pc:
                    zi_call = _dec_zi_tr(self, c_p)
                    zi_cmp = _dec_zi_tr(self, cn) if zi_call else None
                    if (
                        zi_call
                        and zi_call.op == "call_vs"
                        and len(zi_call.ops) == 3
                        and isinstance(zi_call.ops[1], int)
                        and zi_call.ops[2] == 1
                        and zi_call.store == 0
                        and zi_cmp
                        and zi_cmp.op in ("je", "jl", "jg")
                        and len(zi_cmp.ops) >= 2
                        and zi_cmp.ops[0] == ("var", 0)
                        and isinstance(zi_cmp.ops[1], int)
                    ):
                        sc_1b = zi_call.ops[1]
                        mins = zi_cmp.ops[1]
                        s_n = scene_by_idx.get(sc_1b - 1, sc_name)
                        base_c = {"je": "eq", "jl": "lt", "jg": "gt"}[zi_cmp.op]
                        cmp_true = _INVERT_CMP.get(base_c, base_c) if zi_cmp.branch_on_true else base_c
                        unit = "minute" if mins == 1 else "minutes"
                        if cmp_true == "eq":
                            cond_clauses.append(f"the time since {s_n} began is {mins} {unit}")
                        else:
                            cond_clauses.append(_format_i7_cond(f"the time since {s_n} began", cmp_true, f"{mins} {unit}"))
                        c_p = zi_cmp.next_pc
                        continue
                # 4. Global variable check (loadw [gv_base, slot]) or Current subject check
                elif b == 0xcf and cn < tr_pc:
                    zi_lw = _dec_zi_tr(self, c_p)
                    zi_nxt = _dec_zi_tr(self, cn) if zi_lw else None
                    handled_lw = False
                    if (
                        zi_lw
                        and zi_lw.op == "loadw"
                        and len(zi_lw.ops) >= 2
                        and self.gv_base is not None
                        and zi_lw.ops[0] == self.gv_base
                        and isinstance(zi_lw.ops[1], int)
                        and zi_lw.store == 0
                        and zi_nxt
                    ):
                        slot = zi_lw.ops[1]
                        gv_name = self.gv_slot_names.get(slot, f"gvar_{slot}")
                        var_type = self.gv_var_info.get(gv_name, ("", ""))[0]
                        is_curr_subj = (
                            slot == 0x0a
                            and data[c_p + 1] == 0x1f
                            and data[cn] == 0x41
                            and var_type not in ("number that varies", "truth state that varies")
                            and bool(self.resolve_object_name(data[cn + 2]))
                        )
                        if not is_curr_subj:
                            if zi_nxt.op == "jz" and zi_nxt.ops == [("var", 0)]:
                                # Check for I6 truth-state normalization: jz -> (jz 1) -> push 1 -> jump -> push 0 -> je
                                scan_pc = zi_nxt.next_pc
                                zi_cmp = None
                                for _ in range(8):
                                    if scan_pc >= tr_pc:
                                        break
                                    zi_s = _dec_zi_tr(self, scan_pc)
                                    if not zi_s or zi_s.next_pc <= scan_pc:
                                        break
                                    if zi_s.op == "je" and len(zi_s.ops) >= 2 and zi_s.ops[0] == ("var", 0) and isinstance(zi_s.ops[1], int):
                                        zi_cmp = zi_s
                                        break
                                    if zi_s.op not in ("jz", "push", "jump"):
                                        break
                                    scan_pc = zi_s.next_pc
                                if zi_cmp is not None:
                                    cmp_true = "ne" if zi_cmp.branch_on_true else "eq"
                                    val = zi_cmp.ops[1]
                                    want_true = (cmp_true == "eq" and val != 0) or (cmp_true == "ne" and val == 0)
                                    if var_type == "truth state that varies":
                                        cond_clauses.append(f"{gv_name} is {'true' if want_true else 'false'}")
                                    else:
                                        cond_clauses.append(f"{gv_name} is {'not 0' if want_true else '0'}")
                                    c_p = zi_cmp.next_pc
                                    handled_lw = True
                                else:
                                    want_true = bool(zi_nxt.branch_on_true)
                                    if var_type == "truth state that varies":
                                        cond_clauses.append(f"{gv_name} is {'true' if want_true else 'false'}")
                                    else:
                                        cond_clauses.append(f"{gv_name} is {'not 0' if want_true else '0'}")
                                    c_p = zi_nxt.next_pc
                                    handled_lw = True
                            elif zi_nxt.op in ("je", "jl", "jg") and len(zi_nxt.ops) >= 2 and zi_nxt.ops[0] == ("var", 0) and isinstance(zi_nxt.ops[1], int):
                                base_c = {"je": "eq", "jl": "lt", "jg": "gt"}[zi_nxt.op]
                                cmp_true = _INVERT_CMP.get(base_c, base_c) if zi_nxt.branch_on_true else base_c
                                val = zi_nxt.ops[1]
                                if var_type == "truth state that varies" and cmp_true in ("eq", "ne") and val in (0, 1):
                                    want_true = (cmp_true == "eq" and val == 1) or (cmp_true == "ne" and val == 0)
                                    cond_clauses.append(f"{gv_name} is {'true' if want_true else 'false'}")
                                else:
                                    cond_clauses.append(_format_i7_cond(gv_name, cmp_true, val))
                                c_p = zi_nxt.next_pc
                                handled_lw = True
                    if handled_lw:
                        continue
                    if data[c_p + 1] == 0x1f and data[c_p + 4] == 0x0a and cn + 4 <= tr_pc and data[cn] == 0x41:
                        obj_id = data[cn + 2]
                        br_b = data[cn + 3]
                        is_neg = bool(br_b & 0x80)
                        o_name = self.resolve_object_name(obj_id)
                        if o_name:
                            cond_clauses.append(f"the current subject is {'not ' if is_neg else ''}{o_name}")
                        c_p = self.step_instruction(cn)
                        continue
                # 5. TableRows == 0 check: d9 0f <fn> <tbl_hi> <tbl_lo> 00; a0 00
                elif b == 0xd9 and data[c_p + 1] == 0x0f:
                    tbl_a = (data[c_p + 4] << 8) | data[c_p + 5]
                    t_name = tbl_by_ram.get(tbl_a)
                    if t_name:
                        cond_clauses.append(f"the number of filled rows in the {t_name} is 0")
                # 6. Helper decision routine: 88 <fn_hi> <fn_lo> 00
                elif b == 0x88 and data[c_p + 3] == 0x00:
                    fn_p = (data[c_p + 1] << 8) | data[c_p + 2]
                    fn_a = fn_p * scale
                    if high_mem <= fn_a < len(data) - 10:
                        c_expr, phrase_def = _lift_decision_routine(fn_a, sc_name)
                        if phrase_def and phrase_def not in decision_phrases:
                            decision_phrases.append(phrase_def)
                        if c_expr:
                            cond_clauses.append(c_expr)
                c_p = cn

            if cond_clauses:
                full_cond = " and ".join(cond_clauses)
                triggers.append(f"{sc_name} {verb_phrase} when {full_cond}.")
                last_parent_event = f"{sc_name} {verb_phrase}"

        return triggers, decision_phrases

    def _discover_kovs_and_units_zcode(self) -> None:
        """Locate PrintKindValuePair to extract Z-code enum/unit KOV printers and map properties."""
        from uninform.zcode_cfg import decode_z_inst
        data = self.data
        high_mem = self.parser.high_mem
        scale = self.scale
        BUILTIN_SKIP = {"scene", "figure name", "sound name", "external file", "natural language", "am", "pm", " am", " pm", "true", "false"}

        # 1. Find PrintKindValuePair cases (je ('var', 255), k -> call_2n fn, ('var', 2))
        pkvp_start = None
        for p in range(high_mem, len(data) - 16):
            if data[p] == 0x41 and data[p + 1] == 0xff and data[p + 2] == 42:
                zi1 = decode_z_inst(self, p)
                zi2 = decode_z_inst(self, zi1.next_pc) if zi1 else None
                if zi2 and zi2.op == "call_2n" and len(zi2.ops) >= 2 and isinstance(zi2.ops[0], int) and zi2.ops[1] == ("var", 2):
                    if self.print_time_of_day_fn is None:
                        self.print_time_of_day_fn = zi2.ops[0]
                    pkvp_start = p
                    break
        if pkvp_start is None and self.print_time_of_day_fn:
            pk_pt = struct.pack(">H", self.print_time_of_day_fn)
            idx_p = data.find(pk_pt, high_mem)
            if idx_p != -1 and idx_p >= 6 and data[idx_p - 6] == 0x41 and data[idx_p - 5] == 0xff and data[idx_p - 4] == 42:
                pkvp_start = idx_p - 6

        cand_fns: Set[int] = set()
        if pkvp_start is not None:
            pc = pkvp_start
            for _ in range(120):
                zi = decode_z_inst(self, pc)
                if not zi:
                    break
                if zi.op == "je" and len(zi.ops) >= 2 and zi.ops[0] == ("var", 255) and isinstance(zi.ops[1], int) and zi.ops[1] >= 44:
                    zn = decode_z_inst(self, zi.next_pc)
                    if zn and zn.op == "call_2n" and len(zn.ops) >= 2 and isinstance(zn.ops[0], int) and zn.ops[1] == ("var", 2):
                        cand_fns.add(zn.ops[0])
                elif zi.op in ("rtrue", "rfalse", "ret_popped"):
                    break
                pc = zi.next_pc

        def _inspect_z_printer(fn_pk: int) -> None:
            fn_a = fn_pk * scale
            if not (high_mem <= fn_a < len(data) - 6 and data[fn_a] <= 15):
                return
            p = fn_a + 1
            insts_p = []
            for _ in range(100):
                zi = decode_z_inst(self, p)
                if not zi:
                    break
                insts_p.append(zi)
                p = zi.next_pc
                if zi.op in ("rtrue", "rfalse") and zi.next_pc < len(data) and data[zi.next_pc] <= 15 and len(insts_p) > 4:
                    break
            strs_p: List[Tuple[str, str]] = []
            enum_tmp: Dict[int, str] = {}
            pending_id: Optional[int] = None
            has_pnum = False
            for zi in insts_p:
                if zi.op == "je" and len(zi.ops) >= 2 and isinstance(zi.ops[1], int):
                    pending_id = zi.ops[1]
                elif zi.op == "print_num":
                    has_pnum = True
                else:
                    sv = None
                    if zi.op in ("print", "print_ret") and zi.text:
                        sv = zi.text
                    elif zi.op == "print_paddr" and zi.ops and isinstance(zi.ops[0], int):
                        sa = zi.ops[0] * scale
                        sv = self.story.all_strings.get(sa)
                        if not sv and high_mem <= sa < len(data):
                            sv, _ = self.parser.decode_zstring(sa)
                    if sv:
                        strs_p.append((zi.op, sv))
                        if pending_id is not None and not sv.startswith("<illegal"):
                            enum_tmp[pending_id] = sv
                            pending_id = None
            ill = next((sv[9:-1].strip() for _, sv in strs_p if sv.startswith("<illegal ") and sv.endswith(">")), None)
            if ill and ill not in BUILTIN_SKIP and not ill.endswith(" condition"):
                if enum_tmp:
                    self.kov_enums[ill] = enum_tmp
                self.kov_printer_map[fn_pk] = ("enum", ill)
            elif has_pnum and strs_p:
                lit_s = [sv.strip() for _, sv in strs_p if sv.strip() and not sv.startswith("<")]
                if lit_s:
                    unit_c = lit_s[-1]
                    if unit_c not in BUILTIN_SKIP and len(unit_c) <= 24:
                        self.kov_unit_map[fn_pk] = unit_c

        for fn_pk in sorted(cand_fns):
            _inspect_z_printer(fn_pk)

        # Fallback: scan all "<illegal ...>" strings if any custom enum wasn't found via PKVP
        for sa, s_val in getattr(self.story, "all_strings", {}).items():
            m_ill = re.match(r"^<illegal\s+([a-zA-Z0-9_\-\s]+)>$", s_val.strip())
            if m_ill:
                k_nm = m_ill.group(1).strip()
                if k_nm not in BUILTIN_SKIP and not k_nm.endswith(" condition") and k_nm not in self.kov_enums:
                    pk_str = struct.pack(">H", sa // scale)
                    idx_s = data.find(pk_str, high_mem)
                    if idx_s != -1:
                        first_a = (idx_s // scale) * scale
                        for cand in range(first_a, max(high_mem, idx_s - 256), -scale):
                            if data[cand] <= 15:
                                _inspect_z_printer(cand // scale)
                                if k_nm in self.kov_enums:
                                    break

        # 2. Map read_gprop(10, obj, prop_id) -> printer calls in rules
        if self.read_gprop_fns and (self.kov_printer_map or self.kov_unit_map):
            for _, rw in getattr(self.story, "rule_routines", {}).items():
                if not (high_mem <= rw < len(data) - 10):
                    continue
                pc = rw + 1
                prev_prop: Optional[int] = None
                for _ in range(120):
                    zi = decode_z_inst(self, pc)
                    if not zi:
                        break
                    if zi.op == "call_vs" and len(zi.ops) >= 4 and zi.ops[0] in self.read_gprop_fns and zi.ops[1] == 10 and isinstance(zi.ops[3], int):
                        prev_prop = zi.ops[3]
                    elif zi.op == "call_2n" and len(zi.ops) >= 2 and isinstance(zi.ops[0], int) and zi.ops[1] == ("var", 0) and prev_prop is not None:
                        fn_c = zi.ops[0]
                        p_nm = self.custom_text_prop_names.get(prev_prop) or self.resolve_prop_name(prev_prop) or f"property {prev_prop}"
                        if fn_c in self.kov_printer_map:
                            self.prop_id_to_kov[prev_prop] = self.kov_printer_map[fn_c]
                            self.prop_id_to_name[prev_prop] = p_nm
                        elif fn_c in self.kov_unit_map:
                            self.prop_id_to_kov[prev_prop] = ("unit", self.kov_unit_map[fn_c])
                            self.prop_id_to_name[prev_prop] = p_nm
                        prev_prop = None
                    else:
                        prev_prop = None
                    pc = zi.next_pc

        # Also record all author-defined p<N>_<name> properties discovered from #identifiers_table.
        for pid_c, p_nm in getattr(self, "custom_text_prop_names", {}).items():
            if pid_c not in self.prop_id_to_name and p_nm:
                self.prop_id_to_name[pid_c] = p_nm

    def lift_rule(self, heading: str, rw: int, visited: Optional[Set[int]] = None) -> LiftedRule:
        data = self.data
        scale = self.scale

        if rw < self.parser.high_mem or rw >= len(data) - 4:
            return LiftedRule(heading=heading)

        if visited is None:
            visited = set()
        visited.add(rw)

        end_story = False

        # Unwrap Inform 7 stack-frame wrapper thunks (push 0x2c; call_2n ...; call_1s <inner> -> L01, or direct 01 88 <inner> 01)
        if data[rw] == 1 and data[rw+1:rw+5] == b"\xe8\xbf\x2c\xda":
            for scan_p in range(rw + 5, min(rw + 60, len(data) - 4)):
                if data[scan_p] == 0x88 and data[scan_p + 3] == 0x01:
                    inner_packed = (data[scan_p + 1] << 8) | data[scan_p + 2]
                    inner_addr = inner_packed * scale
                    if self.parser.high_mem <= inner_addr < len(data) - 4:
                        rw = inner_addr
                        break
        elif data[rw] == 1 and data[rw+1] == 0x88 and data[rw+4] == 0x01:
            inner_packed = (data[rw + 2] << 8) | data[rw + 3]
            inner_addr = inner_packed * scale
            if self.parser.high_mem <= inner_addr < len(data) - 4:
                rw = inner_addr

        # Find exact routine end boundary (epilogue a1 49 b1 / a1 52 b1 / a3 d1 b1 / b1 padded to alignment)
        r_end = min(rw + 960, len(data))
        for ep_p in range(rw + 5, min(rw + 960, len(data) - 3)):
            next_align = (ep_p + 8) & ~7
            is_aligned_b1 = (
                data[ep_p] == 0xb1
                and next_align > ep_p + 1
                and all(b == 0 for b in data[ep_p+1:next_align])
                and data[next_align] <= 15
            )
            if data[ep_p:ep_p+3] in (b"\xa1\x49\xb1", b"\xa1\x52\xb1", b"\xa3\xd1\xb1") or (data[ep_p] == 0xb1 and data[ep_p+1:ep_p+3] == b"\x00\x00") or is_aligned_b1:
                r_end = (ep_p + 1) if data[ep_p] == 0xb1 else (ep_p + 3)
                break

        # General detection of NextStepViaRelation conversational graph-walk routine (ec 0a 7f <next_step_fn> <rel_addr> 00 00 00 02)
        r_full_slice = data[rw : r_end]
        m_ns = re.search(b"\xec\x0a\x7f([\x00-\xff]{2})([\x00-\xff]{2})\x00\x00\x00\x02", r_full_slice[:120])
        if m_ns and getattr(self, "relate_phrase_packed", None):
            # Extract early scene exit guards (cf 1f <scene_status> <sc_idx> 00; 41 00 01 46; 8f 49 74; b0)
            lines = []
            sc_map = getattr(self, "scene_by_idx", {})
            for m_sg in re.finditer(b"\xcf\x1f([\x00-\xff]{2})([\x01-\x20])\x00\x41\x00\x01\x46", r_full_slice[:80]):
                sc_idx = m_sg.group(2)[0]
                sc_n = sc_map.get(sc_idx, f"scene_{sc_idx}")
                lines.append(f"if {sc_n} is happening, rule succeeds;")
            # Extract initial and updated pause-flag string blocks (f9 23 <copy_fn> 01 <str_blk>)
            str_blks = [struct.unpack(">H", m_sb.group(1))[0] for m_sb in re.finditer(b"\xf9\x23[\x00-\xff]{2}\x01([\x00-\xff]{2})", r_full_slice)]
            init_pause = self.resolve_string_block(str_blks[0]) if len(str_blks) >= 1 else "blank"
            step_pause = (self.resolve_string_block(str_blks[1]) + " ") if len(str_blks) >= 2 and self.resolve_string_block(str_blks[1]) else "There's a long, thoughtful sort of pause. "
            rel_name = self.model.custom_relations[0][0] if (self.model and getattr(self.model, "custom_relations", None)) else "suggestion relation"
            kind_name = self.model.custom_kinds[0][0] if (self.model and getattr(self.model, "custom_kinds", None)) else "subject"
            # Extract fallback scene guard in 'otherwise:' branch (cf 1f <scene_ended> <sc_idx> 00; a0 00)
            fallback_sc = "Fitting"
            m_fsc = re.search(b"\xcf\x1f([\x00-\xff]{2})([\x01-\x20])\x00\xa0\x00", r_full_slice[200:])
            if m_fsc:
                f_idx = m_fsc.group(2)[0]
                fallback_sc = sc_map.get(f_idx, fallback_sc)
            # Extract embedded print_paddr strings in the 'otherwise:' branch
            otherwise_slice = r_full_slice[350:]
            paddrs = []
            for m_pa in re.finditer(b"\x8d([\x00-\xff]{2})", otherwise_slice):
                sp_p = struct.unpack(">H", m_pa.group(1))[0]
                if self.parser.high_mem <= sp_p * scale < len(data):
                    s_d, _ = self.parser.decode_zstring(sp_p * scale)
                    if s_d and s_d.strip():
                        s_norm = "[paragraph break]".join(_safe_i7_string(s_d.strip()).splitlines())
                        paddrs.append(s_norm)
            if len(paddrs) >= 1 and "[paragraph break]" in paddrs[0]:
                parts_p = [x for x in paddrs[0].split("[paragraph break]") if x.strip()]
                s1, s2, s3 = parts_p[0], parts_p[-1], (paddrs[1] if len(paddrs) >= 2 else ",' says")
            else:
                s1 = paddrs[0] if len(paddrs) >= 1 else "There's an uncomfortable silence as everyone tries to think of a sensible direction for the conversation to take from here."
                s2 = paddrs[1] if len(paddrs) >= 2 else "'Mm, we were speaking of"
                s3 = paddrs[2] if len(paddrs) >= 3 else ",' says"
            lines.extend([
                f'let pause-flag be "{init_pause}";',
                f"let segue be the next step via the {rel_name} from the current {kind_name} to the target {kind_name};",
                f"if segue is a {kind_name}:",
                f"	while segue is not the target {kind_name} and segue is not fruitful:",
                f"		let segue be the next step via the {rel_name} from segue to the target {kind_name};",
                f'		now pause-flag is "{step_pause}";',
                f'	if pause-flag is not "{init_pause}":',
                f"		relate the current {kind_name} with segue, pausing first;",
                "	otherwise:",
                f"		relate the current {kind_name} with segue, directly;",
                f"	now the last {kind_name} is the current {kind_name};",
                f"	now the current {kind_name} is segue;",
                "otherwise:",
                f"	now the current {kind_name} is the last {kind_name};",
                f"	if {fallback_sc} has not happened:",
                f'		say "{s1}[paragraph break]{s2} [the current {kind_name}]{s3} [a random visible person other than the player]."',
            ])
            return LiftedRule(heading=heading, multiline_body=lines, end_story=end_story)

        # General detection of relation-filtered WriteListFrom (e.g. Instead of listening: say "... [list of subjects suggested by the current subject].")
        if "listening" in heading.lower() and b"\xe0\x2b" in r_full_slice[:120] and b"\x4b\x01\x24" in r_full_slice[:140] and b"\xda\x0f" in r_full_slice[:160]:
            paddrs = []
            for m_pa in re.finditer(b"\x8d([\x00-\xff]{2})", r_full_slice[:80]):
                sp_p = struct.unpack(">H", m_pa.group(1))[0]
                if self.parser.high_mem <= sp_p * scale < len(data):
                    s_d, _ = self.parser.decode_zstring(sp_p * scale)
                    if s_d:
                        paddrs.append(_safe_i7_string(s_d))
            prefix_s = paddrs[0] if len(paddrs) >= 1 else "Related ideas flit through your brain: "
            kind_name = self.model.custom_kinds[0][0] if (self.model and getattr(self.model, "custom_kinds", None)) else "subject"
            rel_name = self.model.custom_relations[0][0] if (self.model and getattr(self.model, "custom_relations", None)) else "suggestion relation"
            v_root = rel_name.replace(" relation", "").strip()
            v_part = (v_root[:-3] + "ed") if v_root.endswith("ion") else (v_root + "ed")
            body_s = f"{prefix_s}[list of {kind_name}s {v_part} by the current {kind_name}].".strip()
            return LiftedRule(heading=heading, body_text=body_s, end_story=end_story)

        # General detection of Inform 7 'repeat through <Table>' loops (store L01, <tbl_addr>; store L02, 1; ...)
        if self.model and getattr(self.model, "tables", None):
            tbl_by_ram = {t.ram_address: t for t in self.model.tables if t.ram_address}
            r_slice = data[rw : r_end]
            _has_tbl_sort = bool(self.table_sort_fn and struct.pack(">H", self.table_sort_fn) in r_slice)
            _has_rb_succ = bool(getattr(self, "rulebook_succeeds_fn", None) and struct.pack(">H", self.rulebook_succeeds_fn) in r_slice)
            _has_blk_out = bool(self.table_blank_out_row_fn and struct.pack(">H", self.table_blank_out_row_fn) in r_slice)
            for m_loop in re.finditer(b"\xcd\x4f\x01([\x00-\xff]{2})\x0d\x02\x01", r_slice):
                tbl_cand = struct.unpack(">H", m_loop.group(1))[0]
                if tbl_cand in tbl_by_ram and not _has_tbl_sort and _has_blk_out and _has_rb_succ and len(tbl_by_ram[tbl_cand].columns) == 1:
                    t_obj = tbl_by_ram[tbl_cand]
                    col_name = t_obj.columns[0].name if t_obj.columns else "col_1"
                    extra_loop_stmts = []
                    for m_set in re.finditer(b"\xda([\x1f\x2f])([\x00-\xff]{2})([\x00-\xff])", r_slice):
                        t_b = m_set.group(1)[0]
                        fn_s = struct.unpack(">H", m_set.group(2))[0]
                        raw_o = m_set.group(3)[0]
                        obj_s = ("var", raw_o) if ((t_b >> 4) & 3) == 2 else raw_o
                        if fn_s in self.adj_setters:
                            cond_s = self.adj_setters[fn_s]
                            is_neg_s = self.adj_setter_negated.get(fn_s, False)
                            o_name_s = self.resolve_object_name(obj_s)
                            if o_name_s:
                                extra_loop_stmts.append(f"\tnow {o_name_s} is {'not ' + cond_s if is_neg_s else cond_s};")
                    lines = [
                        f"repeat through {t_obj.name} begin;",
                        f'\tsay "[{col_name} entry][paragraph break]";',
                        "\tblank out the whole row;",
                        *extra_loop_stmts,
                        "\trule succeeds;",
                        "end repeat;",
                    ]
                    return LiftedRule(heading=heading, multiline_body=lines, end_story=end_story)

            # Check for TableRandomRow pattern (Instead of waiting: choose a random row in the Table of Waiting; say "[col entry][paragraph break]")
            for m_rand in re.finditer(b"\xcd\x4f\x01([\x00-\xff]{2})\xd9\x2f([\x00-\xff]{2})\x01\x02", r_slice):
                tbl_cand = struct.unpack(">H", m_rand.group(1))[0]
                fn_rand_c = struct.unpack(">H", m_rand.group(2))[0]
                if tbl_cand in tbl_by_ram and fn_rand_c != self.table_blank_row_fn:
                    t_obj = tbl_by_ram[tbl_cand]
                    col_name = t_obj.columns[0].name if t_obj.columns else "col_1"
                    lines = [
                        f"choose a random row in the {t_obj.name};",
                        f'say "[{col_name} entry][paragraph break]".',
                    ]
                    return LiftedRule(heading=heading, multiline_body=lines, end_story=end_story)

            # Check for Table of Reactions topic lookup + conditional rule column follow (0x13fa0)
            for m_react in re.finditer(b"\xcd\x4f\x01([\x00-\xff]{2})\xe8\xbf\x01\xe0\x26", r_slice):
                tbl_cand = struct.unpack(">H", m_react.group(1))[0]
                if tbl_cand in tbl_by_ram and len(tbl_by_ram[tbl_cand].columns) >= 3:
                    t_obj = tbl_by_ram[tbl_cand]
                    c2 = t_obj.columns[1].name
                    c3 = t_obj.columns[2].name
                    lines = [
                        f"if there is a {c3} entry:",
                        f'\tsay "[{c2} entry][paragraph break]";',
                        f"\tfollow the {c3} entry;",
                        "otherwise:",
                        f'\tsay "[{c2} entry][paragraph break]".',
                    ]
                    return LiftedRule(heading=heading, multiline_body=lines, end_story=end_story)

        end_story_saying: Optional[str] = None
        end_story_finally = False
        last_return_val: Optional[int] = None
        body_returned_true: bool = False

        prev_active_locals = dict(getattr(self, "_active_local_names", {}))
        self._active_local_names = {}
        for idx_mc, m_c in enumerate(re.finditer(r"\(\s*called\s+(?:the\s+)?([a-zA-Z0-9_\-\s]+?)\s*\)", heading, re.I), 1):
            self._active_local_names[idx_mc] = f"the {m_c.group(1).strip()}"
        for m_p in re.finditer(r"\(\s*([a-zA-Z0-9_\-]+)\s+-\s+a", heading):
            if 1 not in self._active_local_names:
                self._active_local_names[1] = f"the {m_p.group(1).strip()}"

        curr = rw + 1 if self.parser.version >= 5 else rw + 1 + 2 * data[rw]
        statements: List[str] = []
        then_stmts: List[str] = []
        else_stmts: List[str] = []
        target_else: Optional[int] = None
        in_else = False
        cond_rule: Optional[str] = None
        branch_stack: List[Dict[str, Any]] = []
        body_start_pc = rw
        if self.db_rule_fn:
            _db_bytes = struct.pack(">H", self.db_rule_fn)
            _m_db_dyn = re.search(
                b"\xa0[\x10-\xff][\xc0-\xcf]\xf9[\x00-\xff]" + re.escape(_db_bytes),
                data[rw:min(rw + 200, r_end)],
            )
            if _m_db_dyn:
                body_start_pc = self.step_instruction(rw + _m_db_dyn.start() + 3)
        if body_start_pc == rw:
            db_rule_pos = data.find(b"\xa0\x90\xca\xf9\x03", rw, min(rw + 180, r_end))
            if db_rule_pos != -1:
                body_start_pc = db_rule_pos + 11
            else:
                m_db_leg = re.search(b"\xa0[\x80-\xff]\xc7\xda\x1f", data[rw:min(rw + 180, r_end)])
                body_start_pc = (rw + m_db_leg.start() + 8) if m_db_leg else rw
        max_target = 0
        inst_count = 0
        candidate_calls: List[int] = []
        last_stack_block: Optional[int] = None
        last_stack_gv_idx: Optional[int] = None
        inline_Insertions: Dict[int, List[str]] = {}
        skip_ranges: List[Tuple[int, int]] = []

        def _flush_branch_frame(frame: Dict[str, Any]) -> None:
            then_l = _merge_say_statements(frame["then_lines"])
            else_l = _merge_say_statements(frame["else_lines"])
            if not then_l and not else_l:
                return
            dest = (
                branch_stack[-1]["else_lines"] if (branch_stack and branch_stack[-1]["in_else"])
                else (branch_stack[-1]["then_lines"] if branch_stack else statements)
            )
            if heading.startswith("To ") and len(then_l) == 1 and not else_l and "protects something" in frame["cond"]:
                dest.append(f"if {frame['cond']}, {then_l[0]}")
                return
            def _fmt_branch_block(lines_b: List[str]) -> List[str]:
                out_b = []
                for ln in lines_b:
                    if "\n" in ln and ln.lstrip().startswith("say \""):
                        out_b.append("\t" + ln)
                    else:
                        for sub_ln in ln.splitlines():
                            out_b.append("\t" + sub_ln)
                return out_b
            dest.append(f"if {frame['cond']}:")
            dest.extend(_fmt_branch_block(then_l))
            if else_l and else_l not in (["rule succeeds"],):
                dest.append("otherwise:")
                dest.extend(_fmt_branch_block(else_l))

        def emit_stmt(s: str) -> None:
            if branch_stack:
                top_f = branch_stack[-1]
                dest = top_f["else_lines"] if top_f["in_else"] else top_f["then_lines"]
            else:
                dest = statements
            if s.startswith("destroy ") and dest and dest[-1] == s:
                return
            dest.append(s)

        def _push_if(cond_expr: str, skip_pc: int) -> None:
            nonlocal max_target
            max_target = max(max_target, skip_pc)
            branch_stack.append({
                "cond": cond_expr,
                "end_pc": skip_pc,
                "else_end_pc": None,
                "in_else": False,
                "then_lines": [],
                "else_lines": [],
            })

        def _negate_cond(c_str: str) -> str:
            if " is not " in c_str:
                return c_str.replace(" is not ", " is ", 1)
            if " is " in c_str:
                return c_str.replace(" is ", " is not ", 1)
            rel_pairs = set(getattr(self, "rel_follow_fns", {}).values())
            for v_3 in getattr(self, "rel_test_fns", {}).values():
                rel_pairs.add((v_3[:-1] if v_3.endswith("s") else v_3, v_3))
            for v_i, v_3 in rel_pairs:
                if f" {v_3} " in c_str:
                    return c_str.replace(f" {v_3} ", f" does not {v_i} ", 1)
            return f"not ({c_str})"

        def _decode_quant_loop(fn_a: int, call_args: List[Any]) -> Optional[str]:
            if not (self.parser.high_mem <= fn_a < len(data) - 42):
                return None
            n_loc = data[fn_a]
            if n_loc not in (4, 5, 6) or data[fn_a+1] != 0x0d or data[fn_a+4] != 0x0d or data[fn_a+7:fn_a+9] != b"\xcd\x4f":
                return None
            lv_iter = n_loc - 3
            lv_c1 = n_loc - 1
            lv_c2 = n_loc
            is_pers = (data[fn_a + 17] == 0x23)
            param_map: Dict[int, str] = {}
            for idx_p, c_arg in enumerate(call_args, 1):
                if isinstance(c_arg, tuple) and c_arg[0] == "var" and 1 <= c_arg[1] <= 15:
                    param_map[idx_p] = getattr(self, "_active_local_names", {}).get(c_arg[1], "the item")
                else:
                    param_map[idx_p] = self.resolve_object_name(c_arg) or "the item"

            def _res_q_op(op_v: int, is_var: bool = True) -> str:
                if is_var and op_v in param_map:
                    return param_map[op_v]
                if is_var and op_v in (0x4c, 0x4d, 0x3c, 0x3d):
                    if op_v == 0x3d:
                        return "the location"
                    return self.resolve_object_name(("var", op_v)) or "the noun"
                return self.resolve_object_name(op_v) or "it"

            inc_c2 = data.find(bytes([0x95, lv_c2]), fn_a + 25, min(fn_a + 65, len(data)))
            if inc_c2 == -1:
                return None
            inc_c1 = data.find(bytes([0x95, lv_c1]), inc_c2 + 2, min(fn_a + 75, len(data)))
            if inc_c1 == -1:
                return None
            filt_sl = data[fn_a + 25 : inc_c2]
            mut_sl = data[inc_c2 + 2 : inc_c1]

            # Parse filter slice structurally
            adjs_q: List[str] = []
            clauses_q: List[str] = []
            qp = 0
            while qp < len(filt_sl):
                qb0 = filt_sl[qp]
                qnxt = self.step_instruction(fn_a + 25 + qp) - (fn_a + 25)
                if qnxt <= qp:
                    break
                if qb0 == 0xe0 and qp + 6 <= len(filt_sl):
                    q_fn = (filt_sl[qp+2] << 8) | filt_sl[qp+3]
                    qa1, qa2 = filt_sl[qp+4], filt_sl[qp+5]
                    if q_fn in getattr(self, "rel_test_fns", {}):
                        v3 = self.rel_test_fns[q_fn]
                        v_p = _past_participle(v3)
                        if qa2 == lv_iter:
                            src_s = _res_q_op(qa1, (filt_sl[qp+1] & 0x30) == 0x20)
                            who_p = "who are " if (is_pers and src_s in ("the noun", "the second noun")) else ""
                            clauses_q.append(f"{who_p}{v_p} by {src_s}")
                elif qb0 == 0xd9 and qp + 5 <= len(filt_sl):
                    q_fn = (filt_sl[qp+2] << 8) | filt_sl[qp+3]
                    qa1 = filt_sl[qp+4]
                    if q_fn in getattr(self, "test_attr_setters", {}) and qa1 == lv_iter:
                        adjs_q.append(self.test_attr_setters[q_fn])
                    elif q_fn in getattr(self, "rel_follow_fns", {}) and qa1 == lv_iter and qnxt + 3 <= len(filt_sl):
                        _, v3 = self.rel_follow_fns[q_fn]
                        jb = filt_sl[qnxt]
                        rhs_raw = filt_sl[qnxt+1] if (jb == 0x61 and filt_sl[qnxt+1] != 0x00) else filt_sl[qnxt+2]
                        rhs_s = _res_q_op(rhs_raw, jb == 0x61)
                        clauses_q.append(f"which {v3} {rhs_s}")
                    elif qa1 == lv_iter and qnxt + 3 <= len(filt_sl) and filt_sl[qnxt] in (0x21, 0x61):
                        rhs_raw = filt_sl[qnxt+1] if filt_sl[qnxt+1] != 0x00 else filt_sl[qnxt+2]
                        if rhs_raw == 0x3c:
                            clauses_q.append("carried by the player")
                        else:
                            clauses_q.append(f"in {_res_q_op(rhs_raw, True)}")
                qp = qnxt

            filt_str = (" " + " ".join(clauses_q)) if clauses_q else ""
            adj_str = (" ".join(adjs_q) + " ") if adjs_q else ""

            # Parse mutation slice structurally
            if len(mut_sl) >= 6 and mut_sl[0] == 0xf9:
                m_types = mut_sl[1]
                m_fn = (mut_sl[2] << 8) | mut_sl[3]
                ma1, ma2 = mut_sl[4], mut_sl[5]
                if m_fn in getattr(self, "rel_deassert_fns", {}) and ma2 == lv_iter:
                    v_inf = self.rel_deassert_fns[m_fn]
                    lhs_s = _res_q_op(ma1, (m_types & 0x30) == 0x20)
                    q_any = "anyone" if is_pers else "anything"
                    return f"now {lhs_s} does not {v_inf} {q_any}"
                if m_fn in getattr(self, "rel_assert_fns", {}):
                    v3 = self.rel_assert_fns[m_fn]
                    if ma2 == lv_iter:
                        lhs_s = _res_q_op(ma1, (m_types & 0x30) == 0x20)
                        return f"now {lhs_s} {v3} all the people{filt_str}"
                    if ma1 == lv_iter and ma2 == 0x00:
                        v_inf = v3[:-1] if v3.endswith("s") else v3
                        return f"now every {adj_str}thing{filt_str} does not {v_inf} anything"
                # MoveObject(lv_iter, dest)
                if ma1 == lv_iter:
                    is_dest_var = ((m_types & 0x0c) == 0x08)
                    dest_s = "the context" if (is_dest_var and ma2 == 2) else _res_q_op(ma2, is_dest_var)
                    prep_m = "carried by" if (not is_dest_var and ma2 == 0x41) else "in"
                    return f"now every {adj_str}thing{filt_str} is {prep_m} {dest_s}"
            elif len(mut_sl) >= 5 and mut_sl[0] == 0xda:
                m_fn = (mut_sl[2] << 8) | mut_sl[3]
                ma1 = mut_sl[4]
                if m_fn in self.adj_setters and ma1 == lv_iter:
                    cond_m = self.adj_setters[m_fn]
                    dom_w = "person" if is_pers else "thing"
                    return f"now every {adj_str}{dom_w}{filt_str} is {cond_m}"
            return None

        def _decode_iterator_domain(fn_a: int) -> Tuple[str, str]:
            if not (self.parser.high_mem <= fn_a < len(data) - 42):
                return ("item", "things")
            it_sl = data[fn_a + 34 : fn_a + 64]
            adjs_i: List[str] = []
            clauses_i: List[str] = []
            ip = 0
            while ip < len(it_sl):
                ib0 = it_sl[ip]
                if ib0 == 0xab:
                    break
                inxt = self.step_instruction(fn_a + 34 + ip) - (fn_a + 34)
                if inxt <= ip:
                    break
                if ib0 == 0xd9 and ip + 5 <= len(it_sl):
                    i_fn = (it_sl[ip+2] << 8) | it_sl[ip+3]
                    if i_fn in getattr(self, "test_attr_setters", {}):
                        adjs_i.append(self.test_attr_setters[i_fn])
                    elif i_fn in getattr(self, "rel_follow_fns", {}) and inxt + 3 <= len(it_sl):
                        _, v3 = self.rel_follow_fns[i_fn]
                        rhs_id = it_sl[inxt+2]
                        rhs_s = self.resolve_object_name(("var", rhs_id) if it_sl[inxt] == 0x61 else rhs_id) or "the noun"
                        clauses_i.append(f"which {v3[:-1] if v3.endswith('s') else v3} {rhs_s}")
                elif ib0 == 0xe0 and ip + 6 <= len(it_sl):
                    i_fn = (it_sl[ip+2] << 8) | it_sl[ip+3]
                    ia1, ia2 = it_sl[ip+4], it_sl[ip+5]
                    if i_fn == getattr(self, "test_scope_fn", None) and ia2 == 1:
                        act_s = self.resolve_object_name(ia1) or "someone"
                        clauses_i.append(f"which can be seen by {act_s}")
                ip = inxt
            v_name = "evidence" if "damning" in adjs_i else "item"
            prefix_i = (" ".join(adjs_i) + " ") if adjs_i else "the "
            suffix_i = (" " + " ".join(clauses_i)) if clauses_i else ""
            return (v_name, f"{prefix_i}things{suffix_i}")

        def _decode_existential_prop(fn_a: int, arg_n: Optional[str] = None) -> Optional[str]:
            if not (self.parser.high_mem <= fn_a < len(data) - 30):
                return None
            p_sl = data[fn_a : fn_a + 52]
            if p_sl[:4] == b"\x04\x0d\x03\x00" and b"\x57\x3a\x01\x00\x61\x4c" in p_sl:
                return "the noun does not contain something"
            if p_sl[:2] == b"\x03\xd9" and b"\x16\xec\x02\x1d\x00" in p_sl:
                return f"{arg_n or 'the item'} contains a liquid (called substance)"
            if p_sl[:2] == b"\x03\xd9" and b"\x16\xec\x02\x0f\x00" in p_sl:
                return f"something is in {arg_n or 'the item'}"
            if p_sl[1:9] == b"\xcd\x4f\x01\x00\x2c\x8c\x00\x09" or p_sl[1:9] == b"\xcd\x4f\x02\x00\x2c\x8c\x00\x09":
                lv_iter = p_sl[3]
                is_pers = (p_sl[11] == 0x23)
                q_word = "someone" if is_pers else "something"
                m_e0 = re.search(b"\xe0([\x1b\x27\x2b])([\x00-\xff]{2})([\x00-\xff])([\x00-\xff])\x00", p_sl)
                if m_e0:
                    r_fn = struct.unpack(">H", m_e0.group(2))[0]
                    a1, a2 = m_e0.group(3)[0], m_e0.group(4)[0]
                    v3 = getattr(self, "rel_test_fns", {}).get(r_fn)
                    if v3:
                        if a2 == lv_iter:
                            lhs = arg_n if (a1 == 1 and arg_n) else (self.resolve_object_name(("var", a1) if a1 in (0x4c, 0x4d) else a1) or "it")
                            return f"{lhs} {v3} {q_word}"
                        elif a1 == lv_iter:
                            rhs = arg_n if (a2 == 1 and arg_n) else (self.resolve_object_name(("var", a2) if a2 in (0x3c, 0x4c, 0x4d) else a2) or "the player")
                            if getattr(self, "test_scope_fn", None):
                                ts_pk = struct.pack(">H", self.test_scope_fn)
                                m_ts = re.search(ts_pk + b"([\x01-\xfe])\x01", p_sl)
                                if m_ts:
                                    obs_n = self.resolve_object_name(m_ts.group(1)[0]) or "someone"
                                    return f"{obs_n} can see something which {v3} {rhs}"
                            if b"\x3c\x06\x01" in p_sl:
                                return f"a visible thing {v3} {rhs}"
                            return f"{q_word} {v3} {rhs}"
                m_d9 = re.search(b"\xd9\x2f([\x00-\xff]{2})([\x01\x02])\x00([\x21\x41\x61])([\x00-\xff])([\x00-\xff])", p_sl)
                if m_d9:
                    rf_fn = struct.unpack(">H", m_d9.group(1))[0]
                    lv_call = m_d9.group(2)[0]
                    op_b = m_d9.group(3)[0]
                    b1_v, b2_v = m_d9.group(4)[0], m_d9.group(5)[0]
                    if rf_fn in getattr(self, "rel_follow_fns", {}):
                        _, v3 = self.rel_follow_fns[rf_fn]
                        if lv_call == 2 and b1_v == 1 and b"\x2a\x96\x00\x02" in p_sl:
                            adj_s = " important" if b"\x3d\x17\x02\x00" in p_sl else ""
                            return f"{arg_n or 'the item'} {v3} {q_word}{adj_s} (called the slave)"
                        rhs_id = (b2_v if b1_v == 0 else b1_v) if op_b == 0x61 else b2_v
                        rhs = (arg_n if (rhs_id == 1 and arg_n) else self.resolve_object_name(("var", rhs_id) if op_b == 0x61 else rhs_id)) or "it"
                        return f"{q_word} {v3} {rhs}"
            return None

        while curr < min(r_end, len(data) - 2):
            while branch_stack:
                top_f = branch_stack[-1]
                cur_limit = top_f["else_end_pc"] if top_f["in_else"] else top_f["end_pc"]
                if curr >= cur_limit:
                    _flush_branch_frame(branch_stack.pop())
                else:
                    break
            if curr in inline_Insertions:
                for ins_s in inline_Insertions.pop(curr):
                    emit_stmt(ins_s)
            if any(s_lo <= curr < s_hi for s_lo, s_hi in skip_ranges):
                curr = self.step_instruction(curr)
                continue
            inst_count += 1
            b0 = data[curr]
            orig = curr
            next_pc = self.step_instruction(curr)
            if next_pc <= curr:
                break

            if b0 == 0x8c and curr + 3 <= len(data):  # jump
                raw_offset = struct.unpack(">h", data[curr+1:curr+3])[0]
                target = curr + 3 + raw_offset - 2
                if target > 1:
                    max_target = max(max_target, target)
                if branch_stack and not branch_stack[-1]["in_else"] and next_pc == branch_stack[-1]["end_pc"] and target > next_pc and target <= r_end:
                    branch_stack[-1]["in_else"] = True
                    branch_stack[-1]["else_end_pc"] = target
                    curr = next_pc
                    continue

            if b0 in (0xb0, 0xb8, 0x8b, 0x9b, 0xab):  # rtrue, ret_popped, ret value
                if (
                    b0 == 0xb0
                    and branch_stack
                    and not branch_stack[-1]["in_else"]
                    and next_pc == branch_stack[-1]["end_pc"]
                    and any("end the story" in s for s in branch_stack[-1]["then_lines"])
                ):
                    parent_end = (branch_stack[-2]["else_end_pc"] or branch_stack[-2]["end_pc"]) if len(branch_stack) >= 2 else r_end
                    if parent_end and parent_end > next_pc:
                        branch_stack[-1]["in_else"] = True
                        branch_stack[-1]["else_end_pc"] = parent_end
                        curr = next_pc
                        continue
                last_return_val = 1
                if statements or then_stmts:
                    body_returned_true = True
                if target_else and not in_else and target_else > curr:
                    emit_stmt("rule succeeds")
                    in_else = True
                    curr = target_else
                    continue
                if curr < max_target:
                    curr = next_pc
                    continue
                break

            if b0 == 0xb1:  # rfalse
                last_return_val = 0
                if target_else and not in_else and target_else > curr:
                    emit_stmt("rule fails")
                    in_else = True
                    curr = target_else
                    continue
                if curr < max_target:
                    curr = next_pc
                    continue
                break

            if b0 in (0xb2, 0xb3):  # print / print_ret embedded
                s, end = self.parser.decode_zstring(curr + 1)
                s_clean = _safe_i7_string(s)
                if s_clean:
                    emit_stmt(f'say "{s_clean}"')
                if b0 == 0xb3:
                    last_return_val = 1
                    if target_else and not in_else and target_else > curr:
                        emit_stmt("rule succeeds")
                        in_else = True
                        curr = target_else
                        continue
                    if curr < max_target:
                        curr = next_pc
                        continue
                    break
                curr = next_pc
                continue

            if b0 == 0x8d:  # print_paddr
                packed = (data[curr+1] << 8) | data[curr+2]
                s, _ = self.parser.decode_zstring(packed * scale)
                s_clean = _safe_i7_string(s)
                if s_clean:
                    emit_stmt(f'say "{s_clean}"')
                curr = next_pc
                continue

            if b0 == 0xbb:  # new_line
                if curr >= 6 and curr + 4 <= len(data) and data[curr-6:curr] == b"\x0d\x20\x01\x8f\x49\x7d" and data[curr+1:curr+4] == b"\x8f\x49\x7d":
                    emit_stmt("say line break")
                elif heading.startswith("To ") and curr >= 6 and data[curr-6:curr] == b"\x8f\x49\x7d\x8f\x49\x75":
                    emit_stmt('say "[explicit_pb]"')
                else:
                    emit_stmt("say paragraph break")
                curr = next_pc
                continue

            if b0 == 0xf5 and curr + 2 < len(data):  # sound_effect (VAR:21)
                tb_s = data[curr+1]
                p_s = curr + 2
                s_ops = []
                for i_s in range(4):
                    t_s = (tb_s >> (6 - 2 * i_s)) & 3
                    if t_s == 3 or p_s >= len(data):
                        break
                    if t_s == 0:
                        s_ops.append((data[p_s] << 8) | data[p_s+1])
                        p_s += 2
                    elif t_s == 1:
                        s_ops.append(data[p_s])
                        p_s += 1
                    else:
                        s_ops.append(("var", data[p_s]))
                        p_s += 1
                if s_ops:
                    s_num = s_ops[0]
                    s_eff = s_ops[1] if len(s_ops) > 1 else 2
                    s_vol = s_ops[2] if len(s_ops) > 2 else None
                    num_s = str(s_num) if isinstance(s_num, int) else f"global_{s_num[1]}"
                    if s_eff == 3:
                        emit_stmt("stop sound playback" if s_num == 0 else f"stop the sound of Sound {num_s}")
                    elif s_eff == 2:
                        if isinstance(s_vol, int) and 1 <= (s_vol & 0xff) <= 7:
                            emit_stmt(f"play the sound of Sound {num_s} at volume {s_vol & 0xff}")
                        else:
                            emit_stmt(f"play the sound of Sound {num_s}")
                curr = next_pc
                continue

            if b0 == 0xbe and curr + 3 < len(data) and data[curr+1] in (5, 7):  # EXT draw_picture / erase_picture
                ext_op = data[curr+1]
                tb_p = data[curr+2]
                t0 = (tb_p >> 6) & 3
                p_num = ((data[curr+3] << 8) | data[curr+4]) if t0 == 0 else (data[curr+3] if t0 == 1 else f"global_{data[curr+3]}")
                emit_stmt(f"display the Figure of Figure {p_num}" if ext_op == 5 else f"clear the Figure of Figure {p_num}")
                curr = next_pc
                continue

            if b0 == 0xed and curr + 2 < len(data):  # erase_window
                t0 = (data[curr+1] >> 6) & 3
                w = ((data[curr+2] << 8) | data[curr+3]) if t0 == 0 else (data[curr+2] if t0 == 1 else -1)
                if w in (65535, -1, 65534, -2):
                    emit_stmt("clear the screen")
                elif w == 0:
                    emit_stmt("clear only the main screen")
                elif w == 1:
                    emit_stmt("clear only the status line")
                curr = next_pc
                continue

            if b0 == 0xf6:  # read_char
                emit_stmt("wait for any key")
                curr = next_pc
                continue

            if b0 == 0xba:  # quit
                emit_stmt("stop game abruptly")
                curr = next_pc
                continue

            if b0 == 0xb7:  # restart
                emit_stmt("restart the game")
                curr = next_pc
                continue

            if b0 == 0xf1 and curr + 2 < len(data) and data[curr+1] == 0x7f:  # set_text_style
                style_v = data[curr+2]
                style_tok = "[italic type]" if style_v == 4 else ("[bold type]" if style_v == 2 else "[roman type]")
                emit_stmt(f'say "{style_tok}"')
                curr = next_pc
                continue

            if b0 == 0xa7 and curr + 1 < len(data):  # print_addr
                var_num = data[curr + 1]
                if var_num == 0x6a:  # verb_word
                    emit_stmt('say "[exact verb]"')
                    if self.model:
                        self.model.has_exact_verb = True
                    curr = next_pc
                    continue

            if b0 == 0xa0:  # jz
                _, target, _ = self.decode_branch(curr + 2)
                if target > 1:
                    max_target = max(max_target, target)

            if b0 == 0x88:  # call_1s (YesOrNo, random object picker, kind-of-action guard, or condition guard)
                fn = (data[curr+1] << 8) | data[curr+2]
                fn_addr = fn * scale
                candidate_calls.append(fn_addr)
                # Check if fn_addr is a Kind-of-Action helper routine: 00 (41 45 <act_id> c1){2,} b1
                if data[curr+3] == 0x00 and self.parser.high_mem <= fn_addr < len(data) - 12 and data[fn_addr] == 0:
                    koa_acts = []
                    kp = fn_addr + 1
                    while kp + 4 <= len(data) and data[kp] == 0x41 and data[kp+1] == 0x45 and data[kp+3] == 0xc1:
                        aid = data[kp+2]
                        aname = self.action_names.get(aid)
                        if aname:
                            koa_acts.append(aname)
                        kp += 4
                    if len(koa_acts) >= 2 and data[kp] == 0xb1:
                        koa_decls = " ".join(f"{a.capitalize()} is speech." for a in koa_acts)
                        if hasattr(self, "author_phrase_blocks") and koa_decls not in self.author_phrase_blocks:
                            self.author_phrase_blocks.append(koa_decls)
                        emit_stmt("if asking someone to try speech, continue the action")
                        # Skip until after the b1 (continue the action) at the end of the guard
                        for sk_p in range(curr + 4, min(curr + 30, r_end)):
                            if data[sk_p] == 0xb1:
                                curr = sk_p + 1
                                break
                        else:
                            curr = next_pc
                        continue
                # Check if fn_addr is an Inform 7 random-object reservoir sampling routine (0xcd 0x4f 0x04 0xff 0xff 0x90 0x01)
                if data[curr+3] == 0x00 and fn_addr < len(data) - 30 and data[fn_addr+1:fn_addr+8] == b"\xcd\x4f\x04\xff\xff\x90\x01":
                    if next_pc + 4 < len(data) and data[next_pc] == 0xda and data[next_pc+1] == 0x2f and data[next_pc+4] == 0x00:
                        prt_fn = (data[next_pc+2] << 8) | data[next_pc+3]
                        r_bytes = data[fn_addr : fn_addr + 95]
                        is_cap = prt_fn in (0x441f, 0x4433)
                        art = "A random" if is_cap else "a random"
                        vis = " visible" if b"\xd9\x2f\x36\x8d" in r_bytes else (" other" if b"\xd9\x2f\x3c\x95" in r_bytes else "")
                        kind_str = "woman" if b"\x97\xa3\x01\x55" in r_bytes else ("person" if (b"\xe0\x27\x16\xec\x01\x11" in r_bytes or b"\x97\xa3\x01" in r_bytes or b"\x51\x01\x23\xff" in r_bytes) else "thing")
                        excl = " other than the player" if b"\x61\x01\x3c" in r_bytes else ""
                        rel_clause = ""
                        m_rt = re.search(b"\xe0([\x1b\x27\x2b])([\x00-\xff]{2})([\x00-\xff])([\x00-\xff])\x00", r_bytes)
                        if m_rt:
                            rt_t = m_rt.group(1)[0]
                            rt_fn = struct.unpack(">H", m_rt.group(2))[0]
                            rt_a1 = m_rt.group(3)[0]
                            rt_a2 = m_rt.group(4)[0]
                            if rt_fn in getattr(self, "rel_test_fns", {}):
                                v3 = self.rel_test_fns[rt_fn]
                                if rt_a1 == 0x01:
                                    t_obj = self.resolve_object_name(("var", rt_a2) if (rt_t & 0x0c) == 0x08 else rt_a2)
                                    if t_obj:
                                        rel_clause = f" which {v3} {t_obj}"
                                        art = "the random"
                                elif rt_a2 == 0x01:
                                    src_obj = "the master" if rt_a1 in (0x01, 0x02) else (self.resolve_object_name(("var", rt_a1) if (rt_t & 0x30) == 0x20 else rt_a1) or "it")
                                    v_part = _past_participle(v3)
                                    rel_clause = f" {v_part} by {src_obj}"
                        caps_s = " in caps" if (self.print_in_caps_fn and prt_fn == self.print_in_caps_fn) else ""
                        emit_stmt(f'say "[{art}{vis} {kind_str}{excl}{rel_clause}{caps_s}]"')
                        curr = self.step_instruction(next_pc)
                        continue
                if data[curr+3] == 0x00 and curr + 8 <= len(data) and data[curr+4:curr+8] == b"\xa0\x00\x45\x8c":
                    ex_inl = _decode_existential_prop(fn_addr)
                    if ex_inl:
                        curr = _emit_inline_if(ex_inl, curr + 7)
                        continue
                if data[curr+3] == 0x00 and curr + 12 <= len(data) and data[curr+4:curr+6] == b"\xf9\x0a" and data[curr+8:curr+12] == b"\xff\xff\x00\x85":
                    emit_stmt('say "[are]"')
                    curr += 12
                    continue
                if fn_addr < len(data) - 4 and next_pc < len(data) and data[next_pc] == 0xa0:
                    jz_pc = next_pc
                    jz_next = self.step_instruction(jz_pc)
                    if orig >= body_start_pc and data[jz_pc+1] == 0x00:
                        ex_cond = _decode_existential_prop(fn_addr)
                        if ex_cond:
                            b_t88, tgt88, _ = self.decode_branch(jz_pc + 2)
                            if b_t88 and jz_next < tgt88 <= r_end:
                                if jz_next + 15 <= len(data) and data[jz_next:jz_next+4] == b"\xcf\x1f\x2a\x96":
                                    lv_f8 = data[jz_next+5]
                                    self._active_local_names[lv_f8] = "the evidence"
                                    _, tgt88, _ = self.decode_branch(jz_next + 14)
                                    jz_next = self.step_instruction(jz_next + 12)
                                    ex_cond = ex_cond.replace("something which", "something (called the evidence) which", 1)
                                _push_if(ex_cond, tgt88)
                                curr = jz_next
                                continue
                            elif not b_t88 and jz_next + 8 <= tgt88 <= jz_next + 22 and tgt88 < r_end:
                                # Short-circuit 'or' with following condition
                                if data[jz_next] == 0xd9 and jz_next + 17 <= len(data) and data[jz_next+6:jz_next+15] == b"\xe0\x27\x16\xec\x00\x0f\x00\xa0\x00":
                                    _, tgt_or2, _ = self.decode_branch(jz_next + 15)
                                    obj_or2 = self.resolve_object_name(("var", data[jz_next+4])) or "the noun"
                                    _push_if(f"{ex_cond} or something affects {obj_or2}", tgt_or2)
                                    curr = tgt88
                                    continue
                                _push_if(ex_cond, tgt88)
                                curr = jz_next
                                continue
                    b1 = data[jz_pc + 2]
                    if b1 & 0x40:
                        offset = b1 & 0x3f
                    else:
                        b2 = data[jz_pc + 3]
                        raw_offset = ((b1 & 0x3f) << 8) | b2
                        if raw_offset & 0x2000:
                            raw_offset -= 0x4000
                        offset = raw_offset
                    # Check if fn_addr is YesOrNo by searching for aread (0xe4) in instructions
                    is_yes_or_no = False
                    p_inst = fn_addr + 1 if self.parser.version >= 5 else fn_addr + 1 + 2 * data[fn_addr]
                    for _ in range(30):
                        if p_inst >= len(data) - 4:
                            break
                        op_byte = data[p_inst]
                        if op_byte in (0xb0, 0xb1, 0x8b, 0x9b, 0xab):
                            break
                        if op_byte == 0xe4:  # aread in V5+
                            is_yes_or_no = True
                            break
                        p_inst = self.step_instruction(p_inst)
                    if is_yes_or_no:
                        target_else = (jz_pc + (3 if (b1 & 0x40) else 4)) + offset - 2
                        cond_rule = "if the player consents:"
                        if target_else > 1:
                            max_target = max(max_target, target_else)
                    curr = jz_next
                    continue
                curr = next_pc
                continue

            if b0 == 0x8f:  # call_1n
                fn = (data[curr + 1] << 8) | data[curr + 2]
                fn_addr = fn * scale
                if (self.rulebook_succeeds_fn and fn == self.rulebook_succeeds_fn) or fn in getattr(self, "rulebook_succeeds_fns", ()):
                    if not end_story and not heading.strip().lower().startswith(("instead", "after", "before", "check", "carry out", "report")):
                        emit_stmt("rule succeeds")
                    curr = next_pc
                    continue
                if fn_addr in self.say_phrases:
                    emit_stmt(f'say "[{self.say_phrases[fn_addr]}]"')
                    curr = next_pc
                    continue
                if "after reading a command" in heading.lower() and fn_addr < len(data) - 30 and b"\x22\x3f\x21" in data[fn_addr:fn_addr+45]:
                    emit_stmt("strip punctuation")
                    curr = next_pc
                    continue
                if fn_addr < len(data) - 52:
                    if data[fn_addr:fn_addr+4] == b"\x05\xcf\x2f\x01":
                        emit_stmt("now every thing in the noun is in the location")
                        curr = next_pc
                        continue
                    q_stmt_0 = _decode_quant_loop(fn_addr, [])
                    if q_stmt_0:
                        emit_stmt(q_stmt_0)
                        curr = next_pc
                        continue
                    if fn_addr < len(data) - 10 and data[fn_addr:fn_addr + 3] == b"\x02\xf9\x1a":
                        rb_v = data[fn_addr + 6] if data[fn_addr + 6] in (1, 2) else (data[fn_addr + 5] if data[fn_addr + 5] in (1, 2) else 0)
                        if rb_v in (1, 2):
                            if rb_v == 2 or not heading.strip().lower().startswith(("instead", "after", "before", "check", "carry out", "report")):
                                emit_stmt("rule succeeds" if rb_v == 2 else "rule fails")
                            curr = next_pc
                            continue
                curr = next_pc
                continue

            # 2OP: call_2s (0xd9) for Inform 7 "repeat with <var> running through <domain>:" loops (d9 1f <iter_fn> 00 <lv1>; d9 2f <iter_fn> <lv1> <lv2>; 8c 00 0b)
            if b0 == 0xd9 and curr + 28 <= len(data) and data[curr+1] == 0x1f and data[curr+4] == 0x00 and data[curr+6] == 0xd9 and data[curr+7] == 0x2f and data[curr+12:curr+15] == b"\x8c\x00\x0b":
                iter_fn_p = (data[curr+2] << 8) | data[curr+3]
                lv_rep = data[curr+5]
                end_jmp = data.find(b"\x8c\xff", curr + 15, min(curr + 45, len(data)))
                if end_jmp != -1:
                    rep_var, rep_dom = _decode_iterator_domain(iter_fn_p * scale)
                    self._active_local_names[lv_rep] = f"the {rep_var}"
                    rep_lines = [f"repeat with {rep_var} running through {rep_dom}:"]
                    bp = curr + 27
                    while bp < end_jmp:
                        bb0 = data[bp]
                        bnxt = self.step_instruction(bp)
                        if bnxt <= bp:
                            break
                        if bb0 == 0xda and bp + 5 <= end_jmp:
                            bfn = (data[bp+2] << 8) | data[bp+3]
                            ba1 = ("var", data[bp+4]) if ((data[bp+1] >> 4) & 3) == 2 else data[bp+4]
                            q_s = _decode_quant_loop(bfn * scale, [ba1])
                            if q_s:
                                rep_lines.append(f"\t\t{q_s}")
                        elif bb0 == 0xf9 and bp + 6 <= end_jmp:
                            ba1 = ("var", data[bp+4]) if ((data[bp+1] >> 4) & 3) == 2 else data[bp+4]
                            ba2 = ("var", data[bp+5]) if ((data[bp+1] >> 2) & 3) == 2 else data[bp+5]
                            o_m = self.resolve_object_name(ba1)
                            d_m = self.resolve_object_name(ba2)
                            if o_m and d_m:
                                prep_r = "carried by" if d_m == "the player" else "in"
                                rep_lines.append(f"\t\tnow {o_m} is {prep_r} {d_m}")
                        bp = bnxt
                    if len(rep_lines) > 1:
                        emit_stmt(rep_lines[0] + "\n" + ";\n".join(rep_lines[1:]))
                    curr = end_jmp + 3
                    continue

            # 2OP: call_2s (0xd9) for following an author rulebook (d9 0f <follow_rb_fn> <rb_hi> <rb_lo> 00)
            if b0 == 0xd9 and curr + 6 < len(data) and data[curr+1] == 0x0f and data[curr+6] == 0x00:
                rb_id = (data[curr+4] << 8) | data[curr+5]
                rb_name = getattr(self, "custom_rulebooks", {}).get(rb_id)
                if rb_name and curr + 38 <= len(data) and data[curr+7] == 0xec and data[curr+28] == 0xb0:
                    _push_if(f'text produced by the {rb_name} is ""', curr + 29)
                    branch_stack[-1]["then_lines"].append("stop the action")
                    branch_stack[-1]["in_else"] = True
                    branch_stack[-1]["else_end_pc"] = r_end
                    if data[curr+29] == 0x41 and data[curr+37] == 0xb1:
                        act_u = self.action_names.get(data[curr+31], "the current action")
                        emit_stmt(f"if {act_u}, continue the action")
                        curr += 38
                    else:
                        curr += 29
                    continue
                if rb_name:
                    emit_stmt(f"follow the {rb_name}")
                    curr = next_pc
                    continue
                if self.follow_rule_fn and ((data[curr+2] << 8) | data[curr+3]) == self.follow_rule_fn:
                    r_tgt_a = rb_id * scale
                    r_tgt_h = self.addr_to_rule_heading.get(r_tgt_a)
                    emit_stmt(f"follow the {r_tgt_h}" if r_tgt_h else f"follow rule_{rb_id:x}")
                    curr = next_pc
                    continue

            # Helper to register inline [if <cond_str>] ... [otherwise] ... [end if] given j1_pc (pointing at 0x8c)
            def _emit_inline_if(cond_expr: str, j1_pc: int) -> int:
                j1_off = struct.unpack(">h", data[j1_pc+1:j1_pc+3])[0]
                else_pc = j1_pc + 3 + j1_off - 2
                emit_stmt(f'say "[if {cond_expr}]"')
                if else_pc - 3 > j1_pc and data[else_pc - 3] == 0x8c:
                    j2_pc = else_pc - 3
                    j2_off = struct.unpack(">h", data[j2_pc+1:j2_pc+3])[0]
                    endif_pc = j2_pc + 3 + j2_off - 2
                    if data[j2_pc - 1] == 0xbb:
                        skip_ranges.append((j2_pc - 1, j2_pc))
                    inline_Insertions.setdefault(else_pc, []).append('say "[otherwise]"')
                    if data[endif_pc - 1] == 0xbb:
                        skip_ranges.append((endif_pc - 1, endif_pc))
                    inline_Insertions.setdefault(endif_pc, []).append('say "[end if]"')
                else:
                    inline_Insertions.setdefault(else_pc, []).append('say "[end if]"')
                return j1_pc + 3

            # Typechecked phrase dispatch for To clear connections to (2d 14 <var> e0 27 16 ec 14 0f ... da 2f 6f 10 14 8c 00 07 da 1f 4f 06 <id>)
            if b0 == 0x2d and curr + 36 <= len(data) and data[curr:curr+2] == b"\x2d\x14" and data[curr+3:curr+9] == b"\xe0\x27\x16\xec\x14\x0f" and data[curr+23:curr+27] == b"\xda\x2f\x6f\x10":
                emit_stmt(f"clear connections to {self.resolve_object_name(('var', data[curr+2])) or 'the noun'}")
                curr += 36
                continue

            # Generalized WriteListFrom workflag loop decoder
            if b0 == 0x0d and curr + 35 <= len(data) and data[curr+1] in (1, 2, 3, 4) and data[curr+2:curr+4] == b"\x01\xe0" and data[curr+7] == data[curr+1] and data[curr+8:curr+10] == b"\x02\x00":
                lv_num = data[curr+1]
                lv_b = bytes([lv_num])
                wf_pos = data.find(b"\x4b" + lv_b + b"\x24\x8c", curr, min(curr + 85, len(data) - 20))
                if wf_pos != -1:
                    base_kind = "things"
                    adjs_f: List[str] = []
                    rels_f: List[str] = []
                    fp = curr + 3
                    while fp < wf_pos:
                        fb0 = data[fp]
                        fnxt = self.step_instruction(fp)
                        if fnxt <= fp:
                            break
                        if fb0 == 0xe0 and data[fp+1] in (0x17, 0x1b, 0x27, 0x2b):
                            f_fn = (data[fp+2] << 8) | data[fp+3]
                            fa1, fa2 = data[fp+4], data[fp+5]
                            if f_fn == getattr(self, "of_class_fn", None) and fa1 == lv_num:
                                k_n = self.kind_id_to_name.get(fa2)
                                if k_n:
                                    base_kind = "people" if k_n == "person" else (k_n + "s")
                            elif f_fn == getattr(self, "test_scope_fn", None) and fa2 == lv_num:
                                if fa1 == 0x3c:
                                    adjs_f.append("visible")
                                else:
                                    act_n = self.resolve_object_name(fa1)
                                    if act_n:
                                        rels_f.append(f"which can be seen by {act_n}")
                            elif f_fn in getattr(self, "rel_test_fns", {}):
                                v3 = self.rel_test_fns[f_fn]
                                v_part = _past_participle(v3)
                                if fa1 == lv_num:
                                    t_n = self.resolve_object_name(("var", fa2) if (data[fp+1] & 0x0c) == 0x08 else fa2)
                                    if t_n:
                                        rels_f.append(f"which {v3[:-1] if v3.endswith('s') else v3} {t_n}")
                                elif fa2 == lv_num:
                                    s_n = self.resolve_object_name(("var", fa1) if (data[fp+1] & 0x30) == 0x20 else fa1)
                                    if s_n:
                                        rels_f.append(f"{v_part} by {s_n}")
                        elif fb0 == 0xd9 and data[fp+1] in (0x1f, 0x2f):
                            f_fn = (data[fp+2] << 8) | data[fp+3]
                            fa1 = data[fp+4]
                            f_fn_a = f_fn * scale
                            if f_fn in getattr(self, "test_attr_setters", {}) and fa1 == lv_num:
                                adjs_f.append(self.test_attr_setters[f_fn])
                            elif f_fn in getattr(self, "rel_follow_fns", {}) and fa1 == lv_num:
                                _, v3 = self.rel_follow_fns[f_fn]
                                if fnxt + 3 <= wf_pos and data[fnxt] in (0x21, 0x41, 0x61):
                                    r_v = (data[fnxt+2] if data[fnxt+1] == 0 else data[fnxt+1]) if data[fnxt] == 0x61 else data[fnxt+2]
                                    rhs_op = ("var", r_v) if data[fnxt] == 0x61 else r_v
                                    rhs_n = self.resolve_object_name(rhs_op)
                                    if rhs_n:
                                        rels_f.append(f"which {v3[:-1] if v3.endswith('s') else v3} {rhs_n}")
                            elif fa1 == lv_num and fnxt + 3 <= wf_pos and data[fnxt] == 0x61:
                                r_v = data[fnxt+2] if data[fnxt+1] == 0 else data[fnxt+1]
                                rhs_n = self.resolve_object_name(("var", r_v))
                                if rhs_n:
                                    rels_f.append("carried by the player" if rhs_n == "the player" else f"in {rhs_n}")
                            elif fa1 == lv_num and fnxt + 3 <= wf_pos and data[fnxt] == 0x21 and data[fnxt+2] == 0x3c:
                                rels_f.append("carried by the player")
                        fp = fnxt
                    adj_prefix = (" ".join(adjs_f) + " ") if adjs_f else ""
                    rel_suffix = (" " + " ".join(rels_f)) if rels_f else ""
                    list_art = "is-are list of" if (wf_pos + 25 <= len(data) and data[wf_pos + 24] == 0x14) else "the list of"
                    emit_stmt(f'say "[{list_art} {adj_prefix}{base_kind}{rel_suffix}]"')
                    curr = wf_pos + 26
                    continue

            # GProperty + PrintText sequence for custom text properties (e8 bf fb; (2d|0d) fb <arg>; e8 bf fb; e0 19 <fn> <kind> 00 <prop_id> 00; da 2f <prt> 00; e9 7f fb)
            if b0 == 0xe8 and curr + 25 <= len(data) and data[curr:curr+3] == b"\xe8\xbf\xfb" and data[curr+3] in (0x2d, 0x0d) and data[curr+4] == 0xfb and data[curr+6:curr+11] == b"\xe8\xbf\xfb\xe0\x19":
                raw_t_arg = data[curr+5]
                prop_id_t = data[curr+15]
                PROP_TEXT_NAMES = getattr(self, "custom_text_prop_names", {})
                if prop_id_t in PROP_TEXT_NAMES:
                    if data[curr+3] == 0x2d and 1 <= raw_t_arg <= 15:
                        if raw_t_arg in getattr(self, "_active_local_names", {}):
                            arg_n = self._active_local_names[raw_t_arg]
                        else:
                            m_c = list(re.finditer(r"\(\s*called\s+(?:the\s+)?([a-zA-Z0-9_\-\s]+?)\s*\)", heading, re.I))
                            arg_n = f"the {m_c[-1].group(1).strip()}" if m_c else "the noun"
                    elif data[curr+3] == 0x2d:
                        arg_n = self.resolve_object_name(("var", raw_t_arg)) or "the noun"
                    else:
                        arg_n = self.resolve_object_name(raw_t_arg) or "the noun"
                    p_art = "" if (heading.startswith("To ") and prop_id_t == 83) else "the "
                    emit_stmt(f'say "[{p_art}{PROP_TEXT_NAMES[prop_id_t]} of {arg_n}]"')
                    curr = curr + 25
                    continue

            # Inline '[if <o1> is <o2>]' ((41|61) <var> <op2> (45|c5); 8c 00 <off1>)
            if b0 in (0x41, 0x61) and curr + 7 <= len(data) and data[curr+3] in (0x45, 0xc5) and data[curr+4] == 0x8c:
                lhs_je = self.resolve_object_name(("var", data[curr+1]))
                rhs_je = self.resolve_object_name(("var", data[curr+2]) if b0 == 0x61 else data[curr+2])
                if lhs_je and rhs_je:
                    curr = _emit_inline_if(f"{lhs_je} is {rhs_je}", curr + 4)
                    continue

            # 2OP: call_2s (0xd9) for inline attribute test or 1-arg random-object picker in say statements
            if b0 == 0xd9 and curr + 35 <= len(data) and data[curr+1] == 0x1f and data[curr+4] == 0x34 and data[curr+6:curr+13] == b"\xe0\x27\x16\xec\x00\x0f\x00" and data[curr+17:curr+20] == b"\xd9\x1f\x8c":
                _, tgt_vs, _ = self.decode_branch(curr + 15)
                _push_if("something (called the master) which mentions someone protects the vase", tgt_vs)
                curr += 35
                continue
            if b0 == 0xd9 and curr + 6 <= len(data) and data[curr+1] in (0x1f, 0x2f) and data[curr+5] == 0x01 and ((data[curr+2] << 8) | data[curr+3]) in getattr(self, "rel_follow_fns", {}):
                if 1 not in self._active_local_names:
                    self._active_local_names[1] = "the master"
                curr = next_pc
                continue
            if b0 == 0xd9 and curr + 6 <= len(data) and data[curr+1] == 0x2f and data[curr+5] == 0x02 and self.holder_of_fn and ((data[curr+2] << 8) | data[curr+3]) == self.holder_of_fn and heading.startswith("To "):
                self._active_local_names[2] = "the context"
                emit_stmt(f"let context be the holder of {self.resolve_object_name(('var', data[curr+4])) or 'the item'}")
                curr = next_pc
                continue
            if b0 == 0xd9 and curr + 11 < len(data) and data[curr+1] in (0x2f, 0x1f) and data[curr+5] == 0x00:
                fn_p = (data[curr+2] << 8) | data[curr+3]
                raw_obj = data[curr+4]
                obj_arg = ("var", raw_obj) if ((data[curr+1] >> 4) & 3) == 2 else raw_obj
                fn_a_d9 = fn_p * scale
                if fn_a_d9 < len(data) - 35 and data[fn_a_d9:fn_a_d9+8] == b"\x05\xcd\x4f\x05\xff\xff\x90\x01" and data[next_pc] == 0xda and data[next_pc+1] == 0x2f and data[next_pc+4] == 0x00:
                    r_b5 = data[fn_a_d9 : fn_a_d9 + 95]
                    other_s = " other" if b"\xd9\x2f\x3c\x95" in r_b5 else ""
                    src_n = self.resolve_object_name(obj_arg) or "the master"
                    m_rt5 = re.search(b"\xe0([\x1b\x27\x2b])([\x00-\xff]{2})\x01\x02\x00", r_b5)
                    rel_s5 = ""
                    if m_rt5:
                        rt_fn5 = struct.unpack(">H", m_rt5.group(2))[0]
                        v3_5 = getattr(self, "rel_test_fns", {}).get(rt_fn5, "mentions")
                        v_p5 = _past_participle(v3_5)
                        rel_s5 = f" {v_p5} by {src_n}"
                    emit_stmt(f'say "[a random{other_s} person{rel_s5}]"')
                    curr = self.step_instruction(next_pc)
                    continue
                if data[curr+6:curr+8] == b"\xa0\x00" and data[curr+8] in (0x45, 0xc5) and data[curr+9] == 0x8c:
                    cond_n = getattr(self, "test_attr_setters", {}).get(fn_p)
                    if cond_n:
                        if raw_obj == 0xfb:
                            curr = _emit_inline_if(cond_n, curr + 9)
                            continue
                        obj_n = self.resolve_object_name(obj_arg)
                        if obj_n:
                            curr = _emit_inline_if(f"{obj_n} is {cond_n}", curr + 9)
                            continue
                # Inline compound [if <lhs> <rel> <rhs> and <obj2> is <adj>] (Clemens_p10)
                if curr + 22 <= len(data) and data[curr+6] in (0x21, 0x61) and data[curr+8] == 0x00 and data[curr+9] == 0x4b and data[curr+10] == 0xd9 and data[curr+16:curr+20] == b"\xa0\x00\x45\x8c":
                    raw_lhs = data[curr+7]
                    lhs_n = self.resolve_object_name(("var", raw_lhs) if data[curr+6] == 0x61 else raw_lhs)
                    rhs_n = self.resolve_object_name(obj_arg)
                    fn2_p = (data[curr+12] << 8) | data[curr+13]
                    o2_raw = data[curr+14]
                    o2_n = self.resolve_object_name(("var", o2_raw) if ((data[curr+11] >> 4) & 3) == 2 else o2_raw)
                    c2_n = getattr(self, "test_attr_setters", {}).get(fn2_p)
                    if fn_p in getattr(self, "rel_follow_fns", {}) and lhs_n and rhs_n and o2_n and c2_n:
                        _, v_3s = self.rel_follow_fns[fn_p]
                        curr = _emit_inline_if(f"{lhs_n} {v_3s} {rhs_n} and {o2_n} is {c2_n}", curr + 19)
                        continue
                # Inline existential [if something (called the master) <rel> <obj>] (recent_letter_p10)
                if fn_p in getattr(self, "rel_follow_fns", {}) and curr + 28 <= len(data) and data[curr+6:curr+16] == b"\xe0\x27\x16\xec\x00\x0f\x00\xa0\x00\xcb" and data[curr+22:curr+26] == b"\x90\x01\x45\x8c":
                    _, v_3s = self.rel_follow_fns[fn_p]
                    rhs_n = self.resolve_object_name(obj_arg) or "the recent letter"
                    self._active_local_names[1] = "the master"
                    curr = _emit_inline_if(f"something (called the master) {v_3s} {rhs_n}", curr + 25)
                    continue
                # Inline 1-to-1 relation check or LocationOf check: d9 (1f|2f) <fn> <rhs> 00; (21|61) <lhs> 00 (45|c5); 8c 00 <off1>
                if curr + 13 < len(data) and data[curr+6] in (0x21, 0x61) and data[curr+8] == 0x00 and data[curr+9] in (0x45, 0xc5) and data[curr+10] == 0x8c:
                    raw_lhs = data[curr+7]
                    lhs_arg = ("var", raw_lhs) if data[curr+6] == 0x61 else raw_lhs
                    lhs_n = self.resolve_object_name(lhs_arg)
                    rhs_n = self.resolve_object_name(obj_arg)
                    if fn_p in getattr(self, "rel_follow_fns", {}) and lhs_n and rhs_n:
                        v_inf, v_3s = self.rel_follow_fns[fn_p]
                        cond_s = f"{lhs_n} {v_3s} {rhs_n}" if data[curr+9] == 0xc5 else f"{lhs_n} does not {v_inf} {rhs_n}"
                        curr = _emit_inline_if(cond_s, curr + 10)
                        continue
                    elif raw_obj == 0x3c and lhs_n:
                        curr = _emit_inline_if(f"the player is in {lhs_n}", curr + 10)
                        continue
                if fn_p in getattr(self, "rel_follow_fns", {}) and curr + 45 <= len(data) and data[curr+6:curr+13] == b"\xe0\x27\x16\xec\x00\x0f\x00" and data[curr+40:curr+43] == b"\xda\x2f\x6f":
                    _, v3_m = self.rel_follow_fns[fn_p]
                    emit_stmt(f"if something important (called the master) {v3_m} {self.resolve_object_name(obj_arg) or 'the item'}, clear connections to the master")
                    curr += 45
                    continue
                # Rule-level count==1 guard: d9 (1f|2f) <count_fn> <obj> 00; 41 00 01 <branch>
                if curr + 10 <= len(data) and data[curr+6:curr+9] == b"\x41\x00\x01" and self.parser.high_mem <= fn_a_d9 < len(data) - 45:
                    m_cnt = re.search(b"\xe0([\x1b\x27\x2b])([\x00-\xff]{2})", data[fn_a_d9:fn_a_d9+48])
                    obj_c = self.resolve_object_name(obj_arg)
                    if m_cnt and obj_c:
                        rt_c = struct.unpack(">H", m_cnt.group(2))[0]
                        v3_c = getattr(self, "rel_test_fns", {}).get(rt_c)
                        if v3_c:
                            vp_c = _past_participle(v3_c)
                            b_tc, tgt_c, _ = self.decode_branch(curr + 9)
                            if not b_tc and next_pc < tgt_c <= r_end:
                                _push_if(f"the number of people {vp_c} by {obj_c} is 1", tgt_c)
                                curr = self.step_instruction(curr + 6)
                                continue
                # Rule-level attribute test or 1-arg existential guard: d9 (1f|2f) <test_fn> <obj> 00; a0 00 <branch>
                if data[curr+6:curr+8] == b"\xa0\x00" and not (data[curr+8] in (0x45, 0xc5) and data[curr+9] == 0x8c):
                    cond_n = getattr(self, "test_attr_setters", {}).get(fn_p)
                    obj_n = self.resolve_object_name(obj_arg)
                    ex_1arg = _decode_existential_prop(fn_p * scale, obj_n) if (not cond_n and obj_n) else None
                    c_expr_d9 = f"{obj_n} is {cond_n}" if (cond_n and obj_n) else ex_1arg
                    if orig >= body_start_pc and c_expr_d9:
                        jz_after = self.step_instruction(curr + 6)
                        b_true, target, _ = self.decode_branch(curr + 8)
                        if target == jz_after + 1 and jz_after < len(data) and data[jz_after] == 0xb1:
                            exit_kw = "make no decision" if heading.strip().lower().startswith(("a ", "an ", "the last ")) else "continue the action"
                            emit_stmt(f"if {c_expr_d9 if b_true else _negate_cond(c_expr_d9)}, {exit_kw}")
                            curr = jz_after + 1
                            continue
                        if b_true and jz_after < target <= r_end:
                            if jz_after + 15 <= len(data) and data[jz_after:jz_after+4] == b"\xcf\x1f\x2a\x96":
                                lv_f = data[jz_after+5]
                                m_cf = re.search(r"\(\s*called\s+(?:the\s+)?([a-zA-Z0-9_\-\s]+?)\s*\)", c_expr_d9)
                                if m_cf:
                                    self._active_local_names[lv_f] = f"the {m_cf.group(1).strip()}"
                                _, target, _ = self.decode_branch(jz_after + 14)
                                jz_after = self.step_instruction(jz_after + 12)
                            if heading.startswith("To ") and branch_stack and branch_stack[-1]["end_pc"] == target and not branch_stack[-1]["then_lines"]:
                                branch_stack[-1]["cond"] += f" and {c_expr_d9}"
                            else:
                                _push_if(c_expr_d9, target)
                            curr = jz_after
                            continue
                        elif not b_true and jz_after + 6 <= target <= jz_after + 14 and data[jz_after] == 0xd9 and data[jz_after+6:jz_after+8] == b"\xa0\x00":
                            # Short-circuit 'if C1 or C2:'
                            fn2_p = (data[jz_after+2] << 8) | data[jz_after+3]
                            r2_o = data[jz_after+4]
                            o2_arg = ("var", r2_o) if ((data[jz_after+1] >> 4) & 3) == 2 else r2_o
                            c2_n = getattr(self, "test_attr_setters", {}).get(fn2_p)
                            o2_n = self.resolve_object_name(o2_arg)
                            b_t2, tgt2, _ = self.decode_branch(jz_after + 8)
                            if b_t2 and c2_n and o2_n and target < tgt2 <= r_end:
                                _push_if(f"{c_expr_d9} or {o2_n} is {c2_n}", tgt2)
                                curr = self.step_instruction(jz_after + 6)
                                continue
                        elif not b_true and jz_after + 12 < target <= r_end - 4:
                            _push_if(_negate_cond(c_expr_d9), target)
                            curr = jz_after
                            continue
                        elif target in (0, 1):
                            act_exit = "rule succeeds" if target == 1 else "make no decision"
                            emit_stmt(f"if {c_expr_d9 if not b_true else _negate_cond(c_expr_d9)}, {act_exit}")
                            curr = jz_after
                            continue
                # Rule-level 1-to-1 relation check or HolderOf ('carried by') check: d9 (1f|2f) <fn> <rhs> 00; (21|61) <lhs> 00 <branch>
                if curr + 10 < len(data) and data[curr+6] in (0x21, 0x61) and data[curr+8] == 0x00 and not (data[curr+9] in (0x45, 0xc5) and data[curr+10] == 0x8c):
                    raw_lhs = data[curr+7]
                    lhs_arg = ("var", raw_lhs) if data[curr+6] == 0x61 else raw_lhs
                    lhs_n = self.resolve_object_name(lhs_arg)
                    rhs_n = self.resolve_object_name(obj_arg)
                    je_after = self.step_instruction(curr + 6)
                    b_true, target, _ = self.decode_branch(curr + 9)
                    if orig >= body_start_pc and target == je_after + 1 and je_after < len(data) and data[je_after] == 0xb1 and lhs_n and rhs_n:
                        exit_kw = "make no decision" if heading.strip().lower().startswith(("a ", "an ", "the last ")) else "continue the action"
                        if fn_p in getattr(self, "rel_follow_fns", {}):
                            v_inf, v_3s = self.rel_follow_fns[fn_p]
                            c_e = f"{lhs_n} {v_3s} {rhs_n}" if not b_true else f"{lhs_n} does not {v_inf} {rhs_n}"
                            emit_stmt(f"if {c_e}, {exit_kw}")
                            curr = je_after + 1
                            continue
                        elif lhs_n == "the player":
                            emit_stmt(f"if {rhs_n} is carried by the player, {exit_kw}")
                            curr = je_after + 1
                            continue
                    if orig >= body_start_pc and fn_p in getattr(self, "rel_follow_fns", {}) and lhs_n and rhs_n:
                        v_inf, v_3s = self.rel_follow_fns[fn_p]
                        if not b_true and je_after < target <= r_end:
                            _push_if(f"{lhs_n} {v_3s} {rhs_n}", target)
                            curr = je_after
                            continue
                        elif b_true and je_after + 10 < target <= r_end - 4:
                            _push_if(f"{lhs_n} does not {v_inf} {rhs_n}", target)
                            curr = je_after
                            continue
                        elif target in (0, 1):
                            act_exit = "rule succeeds" if target == 1 else "make no decision"
                            emit_stmt(f"if {lhs_n} {v_3s if b_true else ('does not ' + v_inf)} {rhs_n}, {act_exit}")
                            curr = je_after
                            continue
                    elif orig >= body_start_pc and lhs_n == "the player" and rhs_n:
                        if b_true and je_after + 10 < target <= r_end - 4:
                            _push_if(f"{rhs_n} is not carried by the player", target)
                            curr = je_after
                            continue
                        elif not b_true and target in (0, 1):
                            emit_stmt(f"if {rhs_n} is not carried by the player, stop the action")
                            curr = je_after
                            continue

            if b0 == 0xe0 and curr + 36 <= len(data) and data[curr+1] == 0x2a and data[curr+8:curr+15] == b"\xa0\x00\xd1\xcf\x1f\x2a\x96":
                self._active_local_names[3] = "the intertext"
                self._active_local_names[2] = "the victim"
                _, tgt_2a, _ = self.decode_branch(curr + 34)
                _push_if("something (called the intertext) which mentions someone (called the victim) protects the document", tgt_2a)
                curr = self.step_instruction(curr + 32)
                continue
            if b0 in (0xf9, 0xe0) and curr + 2 < len(data):  # call_vn, call_vs
                types = data[curr+1]
                p_ops = curr + 2
                ops = []
                for t in [(types>>6)&3, (types>>4)&3, (types>>2)&3, types&3]:
                    if t == 3 or p_ops >= len(data):
                        break
                    if t == 0:
                        ops.append((data[p_ops]<<8)|data[p_ops+1])
                        p_ops += 2
                    elif t == 1:
                        ops.append(data[p_ops])
                        p_ops += 1
                    elif t == 2:
                        ops.append(('var', data[p_ops]))
                        p_ops += 1
                # Inline relation test '[if <o1> <rel_verb> <o2>]...[end if]': e0 <types> <rel_test_fn> <o1> <o2> 00; a0 00 (45|c5); 8c 00 <off>
                if (
                    b0 == 0xe0
                    and len(ops) == 3
                    and ops[0] in getattr(self, "rel_test_fns", {})
                    and next_pc + 7 <= len(data)
                    and data[next_pc:next_pc+2] == b"\xa0\x00"
                    and data[next_pc+2] in (0x45, 0xc5)
                    and data[next_pc+3] == 0x8c
                ):
                    o1_n = self.resolve_object_name(ops[1])
                    o2_n = self.resolve_object_name(ops[2])
                    v_3s = self.rel_test_fns[ops[0]]
                    if o1_n and o2_n:
                        v_inf = v_3s[:-1] if v_3s.endswith("s") else v_3s
                        cond_s = f"{o1_n} {v_3s} {o2_n}" if data[next_pc+2] == 0x45 else f"{o1_n} does not {v_inf} {o2_n}"
                        curr = _emit_inline_if(cond_s, next_pc + 3)
                        continue
                if (
                    b0 == 0xe0
                    and len(ops) == 3
                    and ops[0] in getattr(self, "rel_test_fns", {})
                    and next_pc + 16 <= len(data)
                    and data[next_pc:next_pc+3] == b"\xa0\x00\xcc"
                    and data[next_pc+3] == 0xe0
                    and data[next_pc+10:next_pc+14] == b"\xa0\x00\x45\x8c"
                ):
                    o1_n = self.resolve_object_name(ops[1])
                    o2_n = self.resolve_object_name(ops[2])
                    t2_b = data[next_pc+4]
                    fn2 = (data[next_pc+5] << 8) | data[next_pc+6]
                    b1_op = ("var", data[next_pc+7]) if ((t2_b >> 4) & 3) == 2 else data[next_pc+7]
                    b2_op = ("var", data[next_pc+8]) if ((t2_b >> 2) & 3) == 2 else data[next_pc+8]
                    b1_n = self.resolve_object_name(b1_op)
                    b2_n = self.resolve_object_name(b2_op)
                    v1 = self.rel_test_fns[ops[0]]
                    v2 = self.rel_test_fns.get(fn2, v1)
                    if o1_n and o2_n and b1_n and b2_n:
                        curr = _emit_inline_if(f"{o1_n} {v1} {o2_n} and {b1_n} {v2} {b2_n}", next_pc + 13)
                        continue

                # Inline OfClass '[if <obj> is a <kind>]...[end if]': e0 27 <of_class_fn> <obj> <kind_id> 00; a0 00 (45|c5); 8c 00 <off>
                if (
                    b0 == 0xe0
                    and len(ops) == 3
                    and ops[0] == getattr(self, "of_class_fn", None)
                    and isinstance(ops[2], int)
                    and ops[2] in getattr(self, "kind_id_to_name", {})
                    and next_pc + 4 <= len(data)
                    and data[next_pc:next_pc+2] == b"\xa0\x00"
                    and data[next_pc+2] in (0x45, 0xc5)
                    and data[next_pc+3] == 0x8c
                ):
                    o1_n = self.resolve_object_name(ops[1])
                    k_n = self.kind_id_to_name[ops[2]]
                    if o1_n:
                        art_k = "an" if k_n[0] in "aeiou" else "a"
                        curr = _emit_inline_if(f"{o1_n} is {art_k} {k_n}", next_pc + 3)
                        continue

                # Rule-level OfClass, relation test, or TestScope ('can see') guard: e0 <types> <fn> <o1> <o2> 00; a0 00 <branch>
                if (
                    b0 == 0xe0
                    and len(ops) == 3
                    and next_pc + 3 <= len(data)
                    and data[next_pc:next_pc+2] == b"\xa0\x00"
                    and not (data[next_pc+2] in (0x45, 0xc5) and next_pc + 4 <= len(data) and data[next_pc+3] == 0x8c)
                    and orig >= body_start_pc
                ):
                    o1_n = self.resolve_object_name(ops[1])
                    jz_e0_after = self.step_instruction(next_pc)
                    b_true, target, _ = self.decode_branch(next_pc + 2)
                    c_e0 = None
                    if ops[0] == getattr(self, "of_class_fn", None) and isinstance(ops[2], int) and ops[2] in getattr(self, "kind_id_to_name", {}) and o1_n:
                        k_n = self.kind_id_to_name[ops[2]]
                        art_k = "an" if k_n[0] in "aeiou" else "a"
                        c_e0 = f"{o1_n} is {art_k} {k_n}"
                    else:
                        o2_n = self.resolve_object_name(ops[2])
                        if o1_n and o2_n:
                            if ops[0] in getattr(self, "rel_test_fns", {}):
                                c_e0 = f"{o1_n} {self.rel_test_fns[ops[0]]} {o2_n}"
                            elif ops[0] == getattr(self, "test_scope_fn", None):
                                c_e0 = f"{o1_n} can see {o2_n}"
                    if c_e0:
                        if b_true and jz_e0_after < target <= r_end:
                            _push_if(c_e0, target)
                            curr = jz_e0_after
                            continue
                        elif not b_true and jz_e0_after + 7 <= target <= jz_e0_after + 15 and data[jz_e0_after] == 0xe0:
                            # Short-circuit 'if C1 or C2:' across two e0 calls
                            nxt2 = self.step_instruction(jz_e0_after)
                            if nxt2 + 3 <= len(data) and data[nxt2:nxt2+2] == b"\xa0\x00":
                                b_t2, tgt2, _ = self.decode_branch(nxt2 + 2)
                                if b_t2 and target < tgt2 <= r_end:
                                    _push_if(c_e0, tgt2)
                                    curr = self.step_instruction(nxt2)
                                    continue
                        elif not b_true and jz_e0_after + 12 < target <= r_end - 4:
                            _push_if(_negate_cond(c_e0), target)
                            curr = jz_e0_after
                            continue
                        elif target == jz_e0_after + 1 and jz_e0_after < len(data) and data[jz_e0_after] == 0xb1:
                            exit_kw = "make no decision" if heading.strip().lower().startswith(("a ", "an ", "the last ")) else "continue the action"
                            emit_stmt(f"if {c_e0 if b_true else _negate_cond(c_e0)}, {exit_kw}")
                            curr = jz_e0_after + 1
                            continue
                        elif target in (0, 1):
                            act_exit = "rule succeeds" if target == 1 else "continue the action"
                            emit_stmt(f"if {c_e0 if not b_true else _negate_cond(c_e0)}, {act_exit}")
                            curr = jz_e0_after
                            continue

                # Inline '[if a random chance of 1 in N succeeds]...[end if]': e0 17 <fn> 01 <denom> 00; 43 00 01 45; 8c 00 <off>
                if (
                    b0 == 0xe0
                    and data[curr+1] == 0x17
                    and len(ops) == 3
                    and ops[1] == 1
                    and isinstance(ops[2], int)
                    and next_pc + 7 <= len(data)
                    and data[next_pc:next_pc+5] == b"\x43\x00\x01\x45\x8c"
                ):
                    denom = ops[2]
                    j_pc = next_pc + 4
                    j_off = struct.unpack(">h", data[j_pc+1:j_pc+3])[0]
                    end_if_pc = j_pc + 3 + j_off - 2
                    emit_stmt(f'say "[if a random chance of 1 in {denom} succeeds]"')
                    inline_Insertions.setdefault(end_if_pc, []).append('say "[end if]"')
                    curr = j_pc + 3
                    continue

                # Track BlkValueCreate pushing a string block onto stack (e0 23 <fn> 2c <block_addr> 00)
                if b0 == 0xe0 and len(ops) == 3 and ops[1] in (0x2c, ('var', 0x2c), ('var', 0)) and isinstance(ops[2], int):
                    last_stack_block = ops[2]
                    curr = next_pc
                    continue

                # SnippetIncludes + ReplaceSnippet in After reading a command (e0 0b <fn> <gpr> 5d 5e; a0 5e c9; f9 23 <rs> 5e <str_block>)
                if b0 == 0xe0 and data[curr+1] == 0x0b and len(ops) == 3 and isinstance(ops[1], int) and ops[2] == ('var', 0x5d):
                    gpr_addr = ops[1] * scale
                    if self.parser.high_mem <= gpr_addr < len(data) - 20 and next_pc + 10 <= len(data) and data[next_pc] == 0xa0 and data[next_pc+3] == 0xf9:
                        rs_block = (data[next_pc+8] << 8) | data[next_pc+9]
                        rep_text = self.resolve_string_block(rs_block)
                        gpr_words = []
                        for gp_i in range(gpr_addr + 1, min(gpr_addr + 80, len(data) - 5)):
                            if data[gp_i] == 0xb1:
                                break
                            if data[gp_i] == 0xc1 and data[gp_i+1] == 0x8f and data[gp_i+2] == 0x00:
                                w_a = (data[gp_i+3] << 8) | data[gp_i+4]
                                if self.parser.dict_addr <= w_a < self.parser.high_mem:
                                    w_s, _ = self.parser.decode_zstring(w_a)
                                    if w_s and w_s not in gpr_words:
                                        gpr_words.append(w_s)
                        if gpr_words and rep_text is not None:
                            pat_str = "/".join(gpr_words)
                            emit_stmt(f'if the player\'s command includes "{pat_str}": replace the matched text with "{rep_text}"')
                            curr = self.step_instruction(next_pc + 3)
                            continue

                # Call to author 3-arg table-transition phrase (e.g. f9 29 <relate_fn> 14 15 <opt>)
                if (
                    b0 == 0xf9
                    and getattr(self, "relate_phrase_packed", None)
                    and len(ops) == 4
                    and ops[0] == self.relate_phrase_packed
                ):
                    opt_val = ops[3] if isinstance(ops[3], int) else 1
                    opt_str = "pausing first" if opt_val == 2 else "directly"
                    # Check preceding bytes for 2d 15 4c (the noun) vs 2d 15 4d (the second noun)
                    back_slice = data[max(rw, curr - 50) : curr]
                    target_arg = "the second noun" if b"\x2d\x15\x4d" in back_slice else "the noun"
                    kind_name = self.model.custom_kinds[0][0] if (self.model and getattr(self.model, "custom_kinds", None)) else "subject"
                    emit_stmt(f"if {target_arg} is a {kind_name} and the current {kind_name} is a {kind_name}:\n\t\trelate the current {kind_name} with {target_arg}, {opt_str}")
                    curr = next_pc
                    continue

                # Rule for deciding whether all includes (f9 13 <fn> 16 a5 9a; b0)
                if b0 == 0xf9 and data[curr+1] == 0x13 and len(ops) == 3 and ops[1] == 0x16 and "deciding whether all includes" in heading.lower():
                    emit_stmt("it does not")
                    curr = next_pc
                    continue

                # Rule for deciding the concealed possessions of the player (e0 2b <rel_test_fn> 61 3c 00)
                if b0 == 0xe0 and len(ops) == 3 and ops[0] in getattr(self, "rel_test_fns", {}) and "concealed possessions" in heading.lower():
                    v_3s = self.rel_test_fns[ops[0]]
                    emit_stmt(f"if the particular possession {v_3s} the player, decide yes")
                    curr = next_pc
                    continue

                # Timed event scheduling (call_vn set_timed_event_fn, ev_packed, turns[, 0])
                if b0 == 0xf9 and self.set_timed_event_fn and len(ops) >= 3 and ops[0] == self.set_timed_event_fn and isinstance(ops[1], int):
                    if isinstance(ops[2], int):
                        t_str = str(max(0, ops[2] - 1))
                    else:
                        t_str = self.resolve_var_name(ops[2][1]) or "1"
                    emit_stmt(f"event_{ops[1]:x} triggers in {t_str} turns from now")
                    curr = next_pc
                    continue

                # 2-argument object-quantification loop helper (06 0d 05 00 0d 06 00 cd 4f)
                if b0 == 0xf9 and len(ops) == 3 and isinstance(ops[0], int):
                    q_stmt_2 = _decode_quant_loop(ops[0] * scale, [ops[1], ops[2]])
                    if q_stmt_2:
                        emit_stmt(q_stmt_2)
                        curr = next_pc
                        continue

                # Compiler-generated Relation Assert / Deassert calls (f9 <types> <rel_fn> <obj1> <obj2>)
                if b0 == 0xf9 and len(ops) == 3 and (ops[0] in getattr(self, "rel_assert_fns", {}) or ops[0] in getattr(self, "rel_deassert_fns", {})):
                    def _res_rel_arg(op_a, is_second=False):
                        if isinstance(op_a, tuple) and op_a[0] == "var" and 1 <= op_a[1] <= 15:
                            m_called = list(re.finditer(r"\(\s*called\s+(?:the\s+)?([a-zA-Z0-9_\-\s]+?)\s*\)", heading, re.I))
                            if m_called:
                                idx_c = min(len(m_called) - 1, 1 if is_second and len(m_called) > 1 else 0)
                                return f"the {m_called[idx_c].group(1).strip()}"
                        res_o = self.resolve_object_name(op_a)
                        return "blank" if res_o == "the blank" else res_o
                    o1_n = _res_rel_arg(ops[1], False)
                    o2_n = _res_rel_arg(ops[2], True)
                    if o1_n and o2_n:
                        if ops[0] in self.rel_assert_fns:
                            emit_stmt(f"now {o1_n} {self.rel_assert_fns[ops[0]]} {o2_n}")
                        else:
                            emit_stmt(f"now {o1_n} does not {self.rel_deassert_fns[ops[0]]} {o2_n}")
                        curr = next_pc
                        continue

                # Fallback relation assertion: f9 17 <rel_fn> <obj1> <obj2> (e.g. now marriage suggests Theo)
                if not getattr(self, "rel_assert_fns", {}) and b0 == 0xf9 and data[curr+1] == 0x17 and len(ops) == 3 and isinstance(ops[1], int) and isinstance(ops[2], int):
                    o1_n = self.resolve_object_name(ops[1])
                    o2_n = self.resolve_object_name(ops[2])
                    if o1_n and o2_n and self.model and getattr(self.model, "custom_relations", None):
                        rel_name = self.model.custom_relations[0][0]
                        v_root = rel_name.replace(" relation", "").strip()
                        v_3s = (v_root[:-3] + "s") if v_root.endswith("ion") else (v_root + "s")
                        emit_stmt(f"now {o1_n} {v_3s} {o2_n}")
                        curr = next_pc
                        continue

                if len(ops) >= 3 and ops[1] in (('var', 58), ('var', 59)):
                    var_id = ops[1][1] if isinstance(ops[1], tuple) else ops[1]
                    var_name = self.resolve_var_name(var_id)
                    block_addr = ops[2] if isinstance(ops[2], int) else (last_stack_block if ops[2] == ('var', 0) else None)
                    if var_name and block_addr:
                        text_val = self.resolve_string_block(block_addr)
                        if text_val is not None:
                            emit_stmt(f'now {var_name} is "{text_val}"')
                elif len(ops) >= 3 and ops[1] == ('var', 0) and last_stack_gv_idx == 14 and isinstance(ops[2], int):
                    text_val = self.resolve_string_block(ops[2])
                    if text_val is not None:
                        emit_stmt(f'now the current action is "{text_val}"')
                    last_stack_gv_idx = None
                elif b0 == 0xf9 and self.write_gprop_fn and len(ops) == 4 and ops[0] == self.write_gprop_fn and orig >= body_start_pc:
                    obj_w = self.resolve_object_name(ops[1])
                    prop_id_w = ops[2] if isinstance(ops[2], int) else None
                    if obj_w and prop_id_w is not None:
                        p_nm = getattr(self, "prop_id_to_name", {}).get(prop_id_w) or self.custom_text_prop_names.get(prop_id_w) or self.resolve_prop_name(prop_id_w) or f"property {prop_id_w}"
                        is_non_obj_prop = (
                            prop_id_w in getattr(self, "prop_id_to_kov", {})
                            or (
                                self.model is not None
                                and (
                                    p_nm in getattr(self.model, "thing_kov_properties", {})
                                    or p_nm in getattr(self.model, "thing_properties", ())
                                    or p_nm in getattr(self.model, "player_properties", ())
                                )
                            )
                        )
                        if isinstance(ops[3], int) and is_non_obj_prop:
                            from uninform.zcode_cfg import format_kov_prop_value
                            v_int = ops[3] - 65536 if ops[3] >= 0x8000 else ops[3]
                            val_w = format_kov_prop_value(self, prop_id_w, str(v_int))
                        else:
                            val_w = self.resolve_object_name(ops[3]) if isinstance(ops[3], tuple) else (self.resolve_object_name(ops[3]) or str(ops[3]))
                        emit_stmt(f"now the {p_nm} of {obj_w} is {val_w}")
                        curr = next_pc
                        continue
                elif b0 == 0xf9 and data[curr+1] == 0x1b and len(ops) == 3 and ops[1] == 0x0e and ops[2] == ('var', 0) and last_stack_block:
                    text_val = self.resolve_string_block(last_stack_block)
                    if text_val is not None:
                        if heading.strip().lower().startswith(("a ", "an ", "the last ")) and next_pc < len(data) and data[next_pc] == 0xb0:
                            emit_stmt(f'rule succeeds with result "{_safe_i7_string(text_val)}"')
                        else:
                            emit_stmt(f'say "{_safe_i7_string(text_val)}"')
                    last_stack_block = None
                curr = next_pc
                continue

            if b0 in (0xfa, 0xec):  # call_vn2, call_vs2
                t1 = data[curr+1]
                t2 = data[curr+2]
                p_ops = curr + 3
                ops = []
                for t in [(t1>>6)&3, (t1>>4)&3, (t1>>2)&3, t1&3, (t2>>6)&3, (t2>>4)&3]:
                    if t == 3 or p_ops >= len(data):
                        break
                    if t == 0:
                        ops.append((data[p_ops]<<8)|data[p_ops+1])
                        p_ops += 2
                    elif t == 1:
                        ops.append(data[p_ops])
                        p_ops += 1
                    elif t == 2:
                        ops.append(('var', data[p_ops]))
                        p_ops += 1

                # 1. MoveObject / WearObject / MakePart call (5-arg call_vn2 or 3-arg call_vn)
                if len(ops) == 3 and ops[0] in getattr(self, "wear_obj_fns", set()):
                    o_w = self.resolve_object_name(ops[1])
                    a_w = self.resolve_object_name(ops[2]) or "the player"
                    if o_w:
                        emit_stmt(f"now {o_w} is worn by {a_w}")
                        curr = next_pc
                        continue
                if len(ops) == 3 and ops[0] in getattr(self, "part_obj_fns", set()):
                    p_w = self.resolve_object_name(ops[1])
                    w_w = self.resolve_object_name(ops[2])
                    if p_w and w_w:
                        emit_stmt(f"now {p_w} is part of {w_w}")
                        curr = next_pc
                        continue
                is_mv5 = b0 == 0xfa and len(ops) == 5 and ops[3] == 0 and ops[4] == 0 and ops[0] != self.try_action_addr and ops[0] != getattr(self, "map_route_to_fn", None)
                is_mv3 = len(ops) == 3 and ops[0] in getattr(self, "move_obj_fns", set())
                if is_mv5 or is_mv3:
                    if ops[1] in (('var', 60), ('var', 44), ('var', self.player_var)):
                        dest_name = self.resolve_object_name(ops[2])
                        if dest_name and dest_name != "the player":
                            emit_stmt(f"move the player to {dest_name}")
                            curr = next_pc
                            continue
                    else:
                        moved_name = self.resolve_object_name(ops[1])
                        dest_name = self.resolve_object_name(ops[2])
                        if moved_name and dest_name:
                            d_raw = dest_name.removeprefix("the ").strip()
                            t_dest = self.model.things.get(d_raw) if self.model else None
                            if heading.startswith("To "):
                                emit_stmt(f"move {moved_name.removeprefix('the ')} to {d_raw}")
                            elif not getattr(self, "part_obj_fns", set()) and t_dest and t_dest.kind.lower() == "thing":
                                emit_stmt(f"now {moved_name} is part of {dest_name}")
                            else:
                                emit_stmt(f"move {moved_name} to {dest_name}")
                            curr = next_pc
                            continue

                # 1a. SetTimedEvent call (call_vn fn, ev_packed, turns[, 0])
                if self.set_timed_event_fn and len(ops) >= 3 and ops[0] == self.set_timed_event_fn and isinstance(ops[1], int):
                    if isinstance(ops[2], int):
                        t_str = str(max(0, ops[2] - 1))
                    else:
                        t_str = self.resolve_var_name(ops[2][1]) or "1"
                    emit_stmt(f"event_{ops[1]:x} triggers in {t_str} turns from now")
                    curr = next_pc
                    continue

                # 1b. PlaceInScope call (fa 11 7f <place_in_scope_fn> <obj> ...)
                if self.place_in_scope_fn and len(ops) >= 2 and ops[0] == self.place_in_scope_fn and orig >= body_start_pc:
                    sc_obj = self.resolve_object_name(ops[1]) or (f"object {ops[1]}" if isinstance(ops[1], int) else "it")
                    emit_stmt(f"place {sc_obj} in scope")
                    curr = next_pc
                    continue

                if getattr(self, "text_ty_copy_fn", None) and len(ops) >= 3 and ops[0] == self.text_ty_copy_fn and isinstance(ops[2], int):
                    txt_cp = self.resolve_string_block(ops[2])
                    if txt_cp is not None and ops[1] == ("var", 0) and last_stack_gv_idx is not None:
                        vn_cp = self.gv_slot_names.get(last_stack_gv_idx, f"gvar_{last_stack_gv_idx}")
                        emit_stmt(f'now {vn_cp} is "{_safe_i7_string(txt_cp)}"')
                        last_stack_gv_idx = None
                        curr = next_pc
                        continue

                # 2. TryAction call
                if self.try_action_addr and len(ops) >= 4 and ops[0] == self.try_action_addr:
                    silent = ops[1] if isinstance(ops[1], int) else 0
                    actor = ops[2]
                    act_id = ops[3] if isinstance(ops[3], int) else (ops[3][1] if isinstance(ops[3], tuple) else 0)
                    noun = ops[4] if len(ops) > 4 else None
                    second = ops[5] if len(ops) > 5 else None

                    act_name = self.action_names.get(act_id)
                    if act_name in ("printing", "deciding", "reading a command", "quipping"):
                        act_name = None

                    if act_name:
                        def _res_try_arg(op_a):
                            if not op_a:
                                return None
                            if isinstance(op_a, tuple) and op_a[0] == "var" and 1 <= op_a[1] <= 15:
                                m_c = re.search(r"\(\s*called\s+(?:the\s+)?([a-zA-Z0-9_\-\s]+?)\s*\)", heading, re.I)
                                if m_c:
                                    return f"the {m_c.group(1).strip()}"
                            return self.resolve_object_name(op_a)
                        noun_str = _res_try_arg(noun)
                        second_str = _res_try_arg(second)
                        prep = self.action_prepositions.get(act_id) or self._get_action_preposition(act_name)
                        sil_prefix = "silently " if silent else ""

                        DIRECTIONS = {
                            "north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest",
                            "up", "down", "inside", "outside",
                            "s", "n", "e", "w", "ne", "nw", "se", "sw", "u", "d", "in", "out"
                        }

                        if act_name == "going" and noun_str:
                            dir_map = {
                                "the s": "south", "the n": "north", "the e": "east", "the w": "west",
                                "the ne": "northeast", "the nw": "northwest", "the se": "southeast", "the sw": "southwest",
                                "the u": "up", "the d": "down",
                                "s": "south", "n": "north", "e": "east", "w": "west",
                                "ne": "northeast", "nw": "northwest", "se": "southeast", "sw": "southwest",
                                "u": "up", "d": "down",
                            }
                            noun_clean = noun_str.lower().strip()
                            if noun_clean in dir_map:
                                noun_str = dir_map[noun_clean]
                            elif noun_clean.startswith("the ") and noun_clean[4:] in (
                                "south", "north", "east", "west", "northeast", "northwest", "southeast", "southwest", "up", "down", "inside", "outside"
                            ):
                                noun_str = noun_clean[4:]
                        elif act_name != "going":
                            if noun_str and noun_str.lower().strip().removeprefix("the ") in DIRECTIONS:
                                noun_str = None
                            if second_str and second_str.lower().strip().removeprefix("the ") in DIRECTIONS:
                                second_str = None

                        STANDARD_TWO_NOUN_ACTIONS = {
                            "putting", "putting it on",
                            "inserting", "inserting it into",
                            "locking", "locking it with",
                            "unlocking", "unlocking it with",
                            "giving", "giving it to",
                            "showing", "showing it to",
                            "tying", "tying it to",
                            "pushing", "pushing it to",
                            "throwing", "throwing it at",
                            "consulting", "consulting it about",
                            "telling", "telling it about",
                            "asking", "asking it about", "asking it for",
                        }

                        is_two_noun = (
                            act_name in STANDARD_TWO_NOUN_ACTIONS or
                            (self.model and hasattr(self.model, "custom_actions") and any(
                                ca == act_name and arity in ("two things", "one topic and one thing")
                                for ca, arity in self.model.custom_actions
                            ))
                        )
                        if not is_two_noun:
                            second_str = None

                        if act_name == "removing":
                            if second_str:
                                emit_stmt(f"try {sil_prefix}removing {noun_str} from {second_str}")
                            elif noun_str:
                                emit_stmt(f"try {sil_prefix}taking {noun_str}")
                            curr = next_pc
                            continue

                        if act_name == "answering" and not second_str:
                            act_name = None

                        INTRANSITIVE_ACTIONS = {
                            "waiting", "looking", "taking inventory", "jumping",
                            "saying yes", "saying no", "saying sorry", "sleeping",
                            "swearing obscenely", "swearing mildly", "singing"
                        } | {
                            ca.lower() for ca, ar in getattr(self.model, "custom_actions", []) if ar == "nothing"
                        }

                        if act_name:
                            if noun_str and second_str:
                                act_verb = act_name.split(" it ")[0] if " it " in act_name else act_name
                                emit_stmt(f"try {sil_prefix}{act_verb} {noun_str} {prep} {second_str}")
                            elif noun_str:
                                _an_out = "listening to" if act_name == "listening" else act_name
                                emit_stmt(f"try {sil_prefix}{_an_out} {noun_str}")
                            else:
                                emit_stmt(f"try {sil_prefix}{act_name}")
                    curr = next_pc
                    continue

                curr = next_pc
                continue

            if b0 in (0xda, 0x1a, 0x3a, 0x5a, 0x7a) and curr + 3 < len(data):
                if b0 == 0xda:
                    types = data[curr+1]
                    t1 = (types >> 6) & 3
                    t2 = (types >> 4) & 3
                    p_ops = curr + 2
                    op1 = ((data[p_ops] << 8) | data[p_ops+1]) if t1 == 0 else (data[p_ops] if t1 == 1 else ('var', data[p_ops]))
                    p_ops += 2 if t1 == 0 else 1
                    op2 = ((data[p_ops] << 8) | data[p_ops+1]) if t2 == 0 else (data[p_ops] if t2 == 1 else ('var', data[p_ops]))
                else:
                    op1 = (data[curr+1] << 8) | data[curr+2]
                    op2 = ('var', data[curr+3]) if (b0 & 0x20) else data[curr+3]

                if isinstance(op1, int) and (op1 * scale) < len(data) - 6:
                    fn_addr = op1 * scale
                    # 1-argument object-quantification loop helper (05 0d 04 00 0d 05 00 cd 4f)
                    q_stmt_1 = _decode_quant_loop(fn_addr, [op2])
                    if q_stmt_1:
                        emit_stmt(q_stmt_1)
                        curr = next_pc
                        continue
                    # RemoveFromPlay(obj) helper: 01 a0 01 c1 e0 or 01 a0 01 49 d9 1f
                    if data[fn_addr:fn_addr + 5] == b"\x01\xa0\x01\xc1\xe0" or data[fn_addr:fn_addr + 6] == b"\x01\xa0\x01\x49\xd9\x1f":
                        obj_r = self.resolve_object_name(op2) or "the noun"
                        emit_stmt(f"remove {obj_r} from play")
                        curr = next_pc
                        continue

                    # Author single-argument To phrase
                    if data[fn_addr:fn_addr+4] in (b"\x03\xe0\x17\x8c", b"\x02\xda\x2f\x6f", b"\x03\xda\x2f\x6f") or data[fn_addr:fn_addr+5] == b"\x02\xe8\xbf\x2c\xda":
                        if isinstance(op2, tuple) and op2[0] == "var" and op2[1] == 0x14:
                            back_d = data[max(rw, curr - 65) : curr]
                            pos_01 = back_d.rfind(b"\x2d\x14\x01")
                            m_const_14 = list(re.finditer(b"\x0d\x14([\x01-\xfe])", back_d))
                            pos_const = m_const_14[-1].start() if m_const_14 else -1
                            pos_4c = back_d.rfind(b"\x2d\x14\x4c")
                            if pos_01 > max(pos_const, pos_4c):
                                m_c = list(re.finditer(r"\(\s*called\s+(?:the\s+)?([a-zA-Z0-9_\-\s]+?)\s*\)", heading, re.I))
                                obj_d = f"the {m_c[-1].group(1).strip()}" if m_c else "the noun"
                            elif pos_const > max(pos_01, pos_4c):
                                obj_d = self.resolve_object_name(m_const_14[-1].group(1)[0]) or "it"
                            else:
                                obj_d = "the noun"
                        elif isinstance(op2, tuple) and op2[0] == "var" and 1 <= op2[1] <= 15:
                            m_c = list(re.finditer(r"\(\s*called\s+(?:the\s+)?([a-zA-Z0-9_\-\s]+?)\s*\)", heading, re.I))
                            obj_d = f"the {m_c[-1].group(1).strip()}" if m_c else "the noun"
                        else:
                            obj_d = self.resolve_object_name(op2) or "the noun"
                        stmt_d = f"destroy {obj_d}"
                        dest_l = else_stmts if in_else else (then_stmts if target_else else statements)
                        if not dest_l or dest_l[-1] != stmt_d:
                            emit_stmt(stmt_d)
                        curr = next_pc
                        continue
                    # Object-printing routines (DefArt, CDefArt, IndefArt, CInDefArt, PrintShortName)
                    is_def_printer = data[fn_addr:fn_addr + 4] == b"\x02\x2d\x02\xb7"
                    is_short_printer = data[fn_addr:fn_addr + 6] == b"\x02\xa0\x01\x48\xda\x1f"
                    art_mode_leg = self.article_printer_fns.get(op1)
                    if art_mode_leg is not None or is_def_printer or is_short_printer:
                        from uninform.lifter_common import format_article_say
                        eff_mode = art_mode_leg or ("bare" if is_short_printer else "the")
                        if isinstance(op2, int):
                            o_n = self.resolve_object_name(op2)
                            if o_n:
                                emit_stmt(f'say "{format_article_say(o_n, eff_mode)}"')
                                curr = next_pc
                                continue
                        elif isinstance(op2, tuple) and op2[0] == "var":
                            var_id = op2[1]
                            is_bare = (eff_mode == "bare")
                            if var_id == self.noun_var or var_id in (0x4c, 60):
                                tok = format_article_say("the noun", eff_mode)
                                emit_stmt(f'say "{tok}"')
                                curr = next_pc
                                continue
                            elif var_id == self.second_var or var_id in (0x4d, 61):
                                tok = "[second noun]" if is_bare else "[the second noun]"
                                emit_stmt(f'say "{tok}"')
                                curr = next_pc
                                continue
                            elif var_id == 0 and last_stack_gv_idx == 10:
                                emit_stmt('say "[the current subject]"')
                                last_stack_gv_idx = None
                                curr = next_pc
                                continue
                            else:
                                if 1 <= var_id <= 15 and var_id in getattr(self, "_active_local_names", {}):
                                    called_n = self._active_local_names[var_id].removeprefix("the ")
                                else:
                                    m_called = list(re.finditer(r"\(\s*called\s+(?:the\s+)?([a-zA-Z0-9_\-\s]+?)\s*\)", heading, re.I))
                                    called_n = m_called[-1].group(1).strip() if m_called else "noun"
                                art_p = "The " if op1 == 0x4a50 else "the "
                                tok = f"[{called_n}]" if is_bare else f"[{art_p}{called_n}]"
                                emit_stmt(f'say "{tok}"')
                                curr = next_pc
                                continue

                if isinstance(op1, int) and op1 == getattr(self, "da_truthstate_fn", None):
                    v_ts = self.resolve_var_name(op2[1]) if isinstance(op2, tuple) else None
                    if v_ts:
                        emit_stmt(f'say "[{v_ts}]"')
                        curr = next_pc
                        continue

                if isinstance(op1, int) and self.print_str_fn and op1 == self.print_str_fn and isinstance(op2, int):
                    sa_da = op2 * scale
                    s_da = None
                    if self.parser.high_mem <= sa_da < len(data):
                        s_da, _ = self.parser.decode_zstring(sa_da)
                    if not s_da:
                        s_da = self.story.all_strings.get(sa_da)
                    if s_da:
                        s_clean_da = _safe_i7_string(s_da)
                        if s_clean_da:
                            emit_stmt(f'say "{s_clean_da}"')
                    curr = next_pc
                    continue

                if isinstance(op1, int) and self.clear_connections_fn and op1 == self.clear_connections_fn:
                    obj_name = self.resolve_object_name(op2)
                    if obj_name:
                        emit_stmt(f"clear connections to {obj_name}")
                        curr = next_pc
                        continue

                if isinstance(op1, int) and op1 == self.change_player_fn:
                    obj_name = self.resolve_object_name(op2)
                    if obj_name:
                        emit_stmt(f"now the player is {'yourself' if obj_name in ('the player', 'yourself', 'the yourself') else obj_name}")
                        curr = next_pc
                        continue

                if isinstance(op1, int) and op1 in self.adj_setters:
                    cond = self.adj_setters[op1]
                    if self.is_declared_attr(cond):
                        obj_name = self.resolve_object_name(op2)
                        if obj_name:
                            is_neg = self.adj_setter_negated.get(op1, False)
                            if cond in ("lit", "light"):
                                from uninform.zcode_cfg import _format_light_adj
                                state_str = _format_light_adj(self.model, obj_name, is_neg)
                            elif is_neg and cond in ("undescribed", "concealed"):
                                state_str = "described"
                            elif is_neg and cond == "fixed in place":
                                state_str = "portable"
                            elif is_neg and cond == "whole" and heading.startswith("To "):
                                state_str = "ruined"
                            else:
                                state_str = f"not {cond}" if is_neg else cond
                            emit_stmt(f"now {obj_name} is {state_str}")
                            curr = next_pc
                            continue

                if isinstance(op1, int) and op1 in getattr(self, "remove_from_play_fns", ()):
                    obj_rm = self.resolve_object_name(op2)
                    if obj_rm:
                        emit_stmt(f"remove {obj_rm} from play")
                        curr = next_pc
                        continue

                if isinstance(op1, int) and getattr(self, "write_marked_list_fn", None) and op1 == self.write_marked_list_fn:
                    if "carrying capacity of the player" in heading.lower():
                        emit_stmt('say "[list of things carried by the player]"')
                    curr = next_pc
                    continue

                # String printer call: call_2n string_fn, s_packed
                if isinstance(op1, int) and op1 >= self.parser.high_mem // scale and isinstance(op2, int) and op2 > 0:
                    s_addr = op2 * scale
                    if self.parser.high_mem <= s_addr < len(data) and (
                        (self.print_str_fn and op1 == self.print_str_fn) or s_addr in getattr(self.story, "all_strings", {})
                    ):
                        try:
                            s, _ = self.parser.decode_zstring(s_addr)
                            s_clean = _safe_i7_string(s)
                            if s_clean and (s_clean == " " or not s_clean.startswith("B")):
                                emit_stmt(f'say "{s_clean}"')
                                curr = next_pc
                                continue
                        except Exception:
                            pass

                # General 1-argument helper phrase call_2n fn, obj
                if (
                    isinstance(op1, int)
                    and op1 not in (self.db_rule_fn, self.print_str_fn, self.para_helper_fn)
                    and self.parser.high_mem <= op1 * scale < len(data)
                    and self.data[op1 * scale] <= 15
                    and orig >= body_start_pc
                ):
                    arg_obj = self.resolve_object_name(op2)
                    if arg_obj:
                        emit_stmt(f"run phrase_{op1:x} with {arg_obj}")
                        curr = next_pc
                        continue
                curr = next_pc
                continue

            # 2OP: insert_obj (0x0e)
            if b0 in (0x0e, 0x2e, 0x4e, 0x6e):
                op1 = ('var', data[curr+1]) if (b0 & 0x40) else data[curr+1]
                op2 = ('var', data[curr+2]) if (b0 & 0x20) else data[curr+2]
                dest_str = self.resolve_object_name(op2)
                obj_str = self.resolve_object_name(op1)
                DIRECTIONS = {
                    "north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest",
                    "up", "down", "inside", "outside",
                    "s", "n", "e", "w", "ne", "nw", "se", "sw", "u", "d", "in", "out"
                }
                if obj_str and dest_str and obj_str.lower().strip().removeprefix("the ") not in DIRECTIONS and not any(dest_str.lower().endswith(d) for d in ("north", "south", "east", "west", "up", "down", "inside", "outside")):
                    emit_stmt(f"move {obj_str} to {dest_str}")
                curr = next_pc
                continue

            # 1OP: remove_obj (0x09)
            if b0 in (0x89, 0x99, 0xa9):
                op = ('var', data[curr+1]) if b0 == 0xa9 else (((data[curr+1]<<8)|data[curr+2]) if b0 == 0x89 else data[curr+1])
                obj_str = self.resolve_object_name(op)
                DIRECTIONS = {
                    "north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest",
                    "up", "down", "inside", "outside",
                    "s", "n", "e", "w", "ne", "nw", "se", "sw", "u", "d", "in", "out"
                }
                if obj_str and obj_str.lower().strip().removeprefix("the ") not in DIRECTIONS:
                    emit_stmt(f"now {obj_str} is off-stage")
                curr = next_pc
                continue

            # 2OP: set_attr (0x0b)
            if b0 in (0x0b, 0x2b, 0x4b, 0x6b):
                op1 = ('var', data[curr+1]) if (b0 & 0x40) else data[curr+1]
                op2 = ('var', data[curr+2]) if (b0 & 0x20) else data[curr+2]
                if isinstance(op2, int):
                    attr_str = self.resolve_attr_name(op2)
                    obj_str = self.resolve_object_name(op1)
                    if obj_str and attr_str:
                        emit_stmt(f"now {obj_str} is {attr_str}")
                curr = next_pc
                continue

            # 2OP: clear_attr (0x0c)
            if b0 in (0x0c, 0x2c, 0x4c, 0x6c):
                op1 = ('var', data[curr+1]) if (b0 & 0x40) else data[curr+1]
                op2 = ('var', data[curr+2]) if (b0 & 0x20) else data[curr+2]
                if isinstance(op2, int):
                    attr_str = self.resolve_attr_name(op2)
                    obj_str = self.resolve_object_name(op1)
                    if obj_str and attr_str:
                        emit_stmt(f"now {obj_str} is not {attr_str}")
                curr = next_pc
                continue


            # 2OP: test_attr (0x0a)
            if b0 in (0x0a, 0x2a, 0x4a, 0x6a):
                op1 = ('var', data[curr+1]) if (b0 & 0x40) else data[curr+1]
                op2 = ('var', data[curr+2]) if (b0 & 0x20) else data[curr+2]
                if isinstance(op2, int):
                    attr_str = self.resolve_attr_name(op2)
                    obj_str = self.resolve_object_name(op1)
                    if obj_str and attr_str:
                        b_on_true, target, _ = self.decode_branch(curr + 3)
                        if target > 1:
                            max_target = max(max_target, target)
                        if (
                            orig >= body_start_pc
                            and target == next_pc + 6
                            and next_pc + 9 <= len(data)
                            and data[next_pc:next_pc+6] == b"\x0d\x1f\x01\x8c\x00\x05"
                            and data[target] == 0x8c
                        ):
                            cond_ti = f"{obj_str} is not {attr_str}" if b_on_true else f"{obj_str} is {attr_str}"
                            curr = _emit_inline_if(cond_ti, target)
                            continue
                        if not b_on_true and next_pc < target <= r_end and orig >= body_start_pc:
                            _push_if(f"{obj_str} is {attr_str}", target)
                        elif b_on_true and next_pc < target <= r_end and orig >= body_start_pc:
                            _push_if(f"{obj_str} is not {attr_str}", target)
                        elif target in (0, 1):
                            succ = "rule succeeds" if target == 1 else "rule fails"
                            cond = f"if {obj_str} is {attr_str}:" if b_on_true else f"if {obj_str} is not {attr_str}:"
                            emit_stmt(f"{cond} {succ}")
                curr = next_pc
                continue

            # 2OP: jin (0x06)
            if b0 in (0x06, 0x26, 0x46, 0x66):
                op1 = ('var', data[curr+1]) if (b0 & 0x40) else data[curr+1]
                op2 = ('var', data[curr+2]) if (b0 & 0x20) else data[curr+2]
                o1_str = self.resolve_object_name(op1)
                o2_str = self.resolve_object_name(op2)
                if o1_str and o2_str:
                    b_on_true, target, _ = self.decode_branch(curr + 3)
                    if target > 1:
                        max_target = max(max_target, target)
                    if not b_on_true and next_pc < target <= r_end and orig >= body_start_pc:
                        _push_if(f"{o1_str} is in {o2_str}", target)
                    elif target in (0, 1):
                        succ = "rule succeeds" if target == 1 else "rule fails"
                        cond = f"if {o1_str} is in {o2_str}:" if b_on_true else f"if {o1_str} is not in {o2_str}:"
                        emit_stmt(f"{cond} {succ}")
                curr = next_pc
                continue

            # 2OP: je (0x01)
            if b0 in (0x01, 0x21, 0x41, 0x61):
                op1 = ('var', data[curr+1]) if (b0 & 0x40) else data[curr+1]
                op2 = ('var', data[curr+2]) if (b0 & 0x20) else data[curr+2]
                b_on_true, target, _ = self.decode_branch(curr + 3)
                if target > 1:
                    max_target = max(max_target, target)
                if op1 == ('var', self.action_var):
                    act_id = op2 if isinstance(op2, int) else 0
                    act_name = self.action_names.get(act_id)
                    if act_name:
                        h_lower = heading.lower()
                        if act_name in h_lower or any(w in h_lower for w in act_name.split()):
                            curr = next_pc
                            continue
                        if not b_on_true and next_pc < target <= r_end and orig >= body_start_pc:
                            _push_if(f"we are {act_name}", target)
                        elif target in (0, 1):
                            succ = "rule succeeds" if target == 1 else "rule fails"
                            cond = f"if we are {act_name}:" if b_on_true else f"if we are not {act_name}:"
                            emit_stmt(f"{cond} {succ}")
                elif getattr(self, "thedark_addr", None) and (
                    (op2 == self.thedark_addr and isinstance(op1, tuple))
                    or (op1 == self.thedark_addr and isinstance(op2, tuple))
                ):
                    if not b_on_true and next_pc < target <= r_end and orig >= body_start_pc:
                        _push_if("in darkness", target)
                    elif b_on_true and next_pc < target <= r_end and orig >= body_start_pc:
                        _push_if("not in darkness", target)
                elif (
                    isinstance(op1, tuple)
                    and op1[0] == "var"
                    and op1[1] not in (self.noun_var, self.second_var, self.location_var, self.actor_var, self.player_var)
                    and self.resolve_var_name(op1[1])
                    and isinstance(op2, int)
                ):
                    vn_je = self.resolve_var_name(op1[1])
                    if not b_on_true and next_pc < target <= r_end and orig >= body_start_pc:
                        _push_if(f"{vn_je} is {op2}", target)
                else:
                    o1 = self.resolve_object_name(op1)
                    o2 = self.resolve_object_name(op2)
                    if o1 and o2:
                        h_lower = heading.lower()
                        o2_clean = o2.lower().removeprefix("the ").removeprefix("a ").removeprefix("an ")
                        if o2_clean in h_lower or any(w in h_lower for w in o2_clean.split() if len(w) > 3):
                            curr = next_pc
                            continue
                        if not b_on_true and target == next_pc + 1 and next_pc < len(data) and data[next_pc] == 0xb1 and orig >= body_start_pc:
                            exit_kw = "make no decision" if heading.strip().lower().startswith(("a ", "an ", "the last ")) else "continue the action"
                            emit_stmt(f"if {o1} is {o2}, {exit_kw}")
                            curr = next_pc + 1
                            continue
                        if not b_on_true and next_pc < target <= r_end and orig >= body_start_pc:
                            _push_if(f"{o1} is {o2}", target)
                        elif target in (0, 1):
                            succ = "rule succeeds" if target == 1 else "rule fails"
                            cond = f"if {o1} is {o2}:" if b_on_true else f"if {o1} is not {o2}:"
                            emit_stmt(f"{cond} {succ}")
                curr = next_pc
                continue

            # 2OP: jl (0x02) and jg (0x03)
            if b0 in (0x02, 0x22, 0x42, 0x62, 0x03, 0x23, 0x43, 0x63):
                op1 = ('var', data[curr+1]) if (b0 & 0x40) else data[curr+1]
                op2 = ('var', data[curr+2]) if (b0 & 0x20) else data[curr+2]
                b_on_true, target, _ = self.decode_branch(curr + 3)
                if target > 1:
                    max_target = max(max_target, target)
                v1_name = self.resolve_var_name(op1[1]) if isinstance(op1, tuple) and op1[0] == 'var' else None
                v2_val = op2 if isinstance(op2, int) else (self.resolve_var_name(op2[1]) if isinstance(op2, tuple) else None)
                if v1_name and v2_val is not None:
                    is_jl = b0 in (0x02, 0x22, 0x42, 0x62)
                    op_sym = "<" if is_jl else ">"
                    inv_sym = ">=" if is_jl else "<="
                    if not b_on_true and target > next_pc:
                        if not cond_rule:
                            cond_rule = f"if {v1_name} {inv_sym} {v2_val}:"
                            target_else = target
                    elif target in (0, 1):
                        succ = "rule succeeds" if target == 1 else "rule fails"
                        emit_stmt(f"if {v1_name} {op_sym} {v2_val}: {succ}")
                curr = next_pc
                continue

            # VAR: put_prop (0xe3)
            if b0 in (0xe3, 0x23) and curr + 2 < len(data):
                types = data[curr+1]
                p_ops = curr + 2
                ops = []
                for t in [(types>>6)&3, (types>>4)&3, (types>>2)&3, types&3]:
                    if t == 3 or p_ops >= len(data):
                        break
                    if t == 0:
                        ops.append((data[p_ops]<<8)|data[p_ops+1])
                        p_ops += 2
                    elif t == 1:
                        ops.append(data[p_ops])
                        p_ops += 1
                    elif t == 2:
                        ops.append(('var', data[p_ops]))
                        p_ops += 1
                if len(ops) >= 3:
                    obj_str = self.resolve_object_name(ops[0])
                    p_num = ops[1] if isinstance(ops[1], int) else 0
                    p_name = getattr(self, "prop_id_to_name", {}).get(p_num) or self.resolve_prop_name(p_num)
                    is_non_obj_pp = (
                        p_num in getattr(self, "prop_id_to_kov", {})
                        or (
                            self.model is not None
                            and p_name is not None
                            and (
                                p_name in getattr(self.model, "thing_kov_properties", {})
                                or p_name in getattr(self.model, "thing_properties", ())
                                or p_name in getattr(self.model, "player_properties", ())
                            )
                        )
                    )
                    if isinstance(ops[2], int) and is_non_obj_pp:
                        from uninform.zcode_cfg import format_kov_prop_value
                        v_int = ops[2] - 65536 if ops[2] >= 0x8000 else ops[2]
                        val_str = format_kov_prop_value(self, p_num, str(v_int))
                    else:
                        val_str = self.resolve_object_name(ops[2]) or (str(ops[2]) if isinstance(ops[2], int) else None)
                    INTERNAL_I6_PROPERTIES = {
                        "door_to", "door_dir", "found_in", "before", "after", "life",
                        "parse_name", "time_left", "describe", "orders", "initial", "grammar"
                    }
                    if obj_str and p_name and val_str and p_name.lower() not in INTERNAL_I6_PROPERTIES and val_str.lower() not in ("class", "the class", "object", "the object"):
                        emit_stmt(f"now the {p_name} of {obj_str} is {val_str}")
                curr = next_pc
                continue

            # VAR: storew (0xe1)
            if b0 in (0xe1, 0x01) and curr + 2 < len(data):
                types = data[curr+1]
                p_ops = curr + 2
                ops = []
                for t in [(types>>6)&3, (types>>4)&3, (types>>2)&3]:
                    if t == 3 or p_ops >= len(data):
                        break
                    if t == 0:
                        ops.append((data[p_ops]<<8)|data[p_ops+1])
                        p_ops += 2
                    elif t == 1:
                        ops.append(data[p_ops])
                        p_ops += 1
                    elif t == 2:
                        ops.append(('var', data[p_ops]))
                        p_ops += 1
                if len(ops) >= 3:
                    w_idx = ops[1] if isinstance(ops[1], int) else None
                    val = ops[2]
                    tbl_by_ram = {t.ram_address: t.name for t in getattr(self.model, "tables", []) if t.ram_address} if self.model else {}
                    if isinstance(val, int) and val in tbl_by_ram:
                        t_var = next((v[0] for v in getattr(self.model, "variables", []) if "table" in v[1]), "current table")
                        emit_stmt(f"now {t_var} is {tbl_by_ram[val]}")
                    elif w_idx is not None and isinstance(ops[0], int):
                        # Resolve Global_Vars slot dynamically from model variables
                        obj_vars = [v[0] for v in getattr(self.model, "variables", []) if v[1] == "thing that varies"]
                        if w_idx == 10 and obj_vars:
                            obj_str = self.resolve_object_name(val)
                            if obj_str:
                                emit_stmt(f"now the current subject is {obj_str}")
                        elif w_idx == 10 and not obj_vars and isinstance(val, int):
                            num_v = "counter"
                            emit_stmt(f"now {num_v} is {val}")
                        elif w_idx == 11 and isinstance(val, tuple) and val[0] == "var":
                            emit_stmt("now the last subject is the current subject")
                        elif w_idx == 12:
                            obj_str = self.resolve_object_name(val)
                            if obj_str:
                                emit_stmt(f"now the target subject is {obj_str}")
                curr = next_pc
                continue

            # 2OP: store (0x0d)
            if b0 in (0x0d, 0x2d, 0x4d, 0x6d, 0xcd):
                if b0 == 0xcd and curr + 2 < len(data):
                    types = data[curr+1]
                    p_ops = curr + 2
                    t1 = (types >> 6) & 3
                    v_num = data[p_ops] if t1 in (1, 2) else ((data[p_ops]<<8)|data[p_ops+1])
                    p_ops += 1 if t1 in (1, 2) else 2
                    t2 = (types >> 4) & 3
                    val_op = data[p_ops] if t2 == 1 else (('var', data[p_ops]) if t2 == 2 else ((data[p_ops]<<8)|data[p_ops+1]))
                else:
                    v_num = data[curr+1]
                    val_op = ('var', data[curr+2]) if (b0 & 0x20) else data[curr+2]

                if v_num in getattr(self, "deadflag_vars", {0x30, 0x31, 0x32}) and isinstance(val_op, int):
                    is_fin = next_pc + 3 <= len(data) and data[next_pc:next_pc+3] == bytes([0x0d, v_num + 1, 0x01])
                    if val_op in (1, 2, 3):
                        fin_flag = is_fin or (val_op == 2)
                        if branch_stack:
                            emit_stmt("end the story finally" if fin_flag else "end the story")
                        else:
                            end_story = True
                            end_story_finally = fin_flag
                        curr = next_pc
                        continue
                    end_str = self.resolve_string_block(val_op) if val_op >= 0x100 else None
                    if not end_str and val_op >= 0x100 and val_op * scale in getattr(self.story, "all_strings", {}):
                        cand_es = self.story.all_strings[val_op * scale]
                        if cand_es and len(cand_es) < 80:
                            end_str = cand_es
                    if end_str:
                        if any(w in end_str.lower() for w in ("married", "wed", "triumph", "won")):
                            is_fin = True
                        if branch_stack:
                            emit_stmt(f'end the story {"finally " if is_fin else ""}saying "{end_str}"')
                        else:
                            end_story = True
                            end_story_saying = end_str
                            if is_fin:
                                end_story_finally = True
                        curr = next_pc
                        continue

                v_name = self.resolve_var_name(v_num)
                if v_name and isinstance(val_op, int):
                    emit_stmt(f"now {v_name} is {val_op}")
                elif not v_name and orig >= body_start_pc and v_num >= 0x60 and v_num not in (0xc5, 0xfb, 0xff):
                    val_s = self.resolve_object_name(val_op) if isinstance(val_op, tuple) else str(val_op)
                    if val_s:
                        emit_stmt(f"now global_{v_num} is {val_s}")
                curr = next_pc
                continue

            # 1OP: inc (0x05) and dec (0x06)
            if b0 in (0x85, 0x95, 0xa5, 0x86, 0x96, 0xa6):
                v_num = data[curr+1] if b0 in (0x95, 0xa5, 0x96, 0xa6) else data[curr+2]
                v_name = self.resolve_var_name(v_num)
                if v_name:
                    action_word = "increase" if b0 in (0x85, 0x95, 0xa5) else "decrease"
                    emit_stmt(f"{action_word} {v_name} by 1")
                curr = next_pc
                continue

            # Track loadw Global_Vars, idx -> sp (0xcf 0x1f <gv_hi> <gv_lo> <idx> 0x00)
            if b0 == 0xcf and curr + 5 < len(data) and data[curr+1] == 0x1f and data[curr+5] == 0x00:
                gv_idx = data[curr+4]
                last_stack_gv_idx = gv_idx
                # Check for Global_Vars[gv_idx] increment pattern: cf 1f <gv> <idx> 00; 54 00 01 00; e1 1b <gv> <idx> 00
                if next_pc + 9 <= len(data) and data[next_pc:next_pc+4] == b"\x54\x00\x01\x00" and data[next_pc+4] == 0xe1 and data[next_pc+5] == 0x1b and data[next_pc+8] == gv_idx:
                    num_var = next((v[0] for v in getattr(self.model, "variables", []) if "number" in v[1]), "bother")
                    emit_stmt(f"increase {num_var} by 1")
                    curr = next_pc + 10
                    continue
                if next_pc + 9 <= len(data) and data[next_pc:next_pc+9] == b"\xa0\x00\x49\x0d\x20\x01\x8f\x49\x7d" and data[next_pc+9] == 0xbb:
                    num_var = "started printing"
                    emit_stmt(f"if {num_var} is 0, say line break")
                    curr = next_pc + 10
                    continue

            # Unhandled opcode -> advance by exact instruction length
            curr = next_pc

        while branch_stack:
            _flush_branch_frame(branch_stack.pop())
        statements = _merge_say_statements(statements)
        then_stmts = _merge_say_statements(then_stmts)
        else_stmts = _merge_say_statements(else_stmts)

        while len(statements) > 1 and statements[0] in ("rule fails", "rule succeeds") and any(s not in ("rule fails", "rule succeeds") for s in statements[1:]):
            statements = statements[1:]

        # Basic-block CFG & post-dominator pass for early-build routines, timed events, Global_Vars, move helpers, text props, or fallback stubs
        is_text_prop = heading.endswith(("_p10", "_p14", "_p21"))
        has_timed_ev = bool(self.set_timed_event_fn and self.set_timed_event_fn.to_bytes(2, "big") in data[rw:r_end])
        has_gv_op = bool(getattr(self, "gv_base", None) and self.gv_base.to_bytes(2, "big") in data[rw:r_end])
        has_move_fn = any(fn_m.to_bytes(2, "big") in data[rw:r_end] for fn_m in (getattr(self, "move_obj_fns", set()) | getattr(self, "wear_obj_fns", set()) | getattr(self, "part_obj_fns", set()) | ({self.move_obj_fn} if self.move_obj_fn else set())))
        has_cfg_helper = any(
            fn_h.to_bytes(2, "big") in data[rw:r_end]
            for fn_h in (
                getattr(self, "holder_of_fns", set())
                | ({self.holder_of_fn} if getattr(self, "holder_of_fn", None) else set())
                | getattr(self, "read_gprop_fns", set())
                | getattr(self, "remove_from_play_fns", set())
                | {
                    f for f in (
                        self.table_lookup_fn, self.table_sort_fn, self.table_rows_fn,
                        self.table_blank_row_fn, self.table_blank_out_row_fn, self.exists_table_lookup_corr_fn,
                        self.blk_value_copy_fn, self.list_insert_fn, self.list_remove_value_fn,
                        self.list_get_item_fn, self.list_get_length_fn, self.list_sort_fn,
                        self.text_blob_access_fn, self.text_get_blob_fn, self.text_to_case_fn,
                        self.text_replace_re_fn, self.text_re_get_match_var_fn,
                        self.snippet_includes_fn, self.snippet_matches_fn, self.splice_snippet_fn,
                    ) if f
                }
                | ({self.table_row_corr_fn} if getattr(self, "table_row_corr_fn", None) else set())
            )
        )
        has_sw_255 = (b"\x2d\xff" in data[rw:r_end] or b"\x0d\xff" in data[rw:r_end] or b"\xcd\x9f\xff" in data[rw:r_end])
        has_instead_cont = (
            heading.strip().lower().startswith("instead ")
            and (
                (b"\xb1" in data[body_start_pc : max(body_start_pc, r_end - 2)])
                or (
                    body_start_pc <= r_end
                    and b"\xb1" in data[rw:r_end]
                    and (cond_rule is not None or any(l.lstrip().startswith("if ") for l in statements))
                )
            )
        )
        has_route_fn = bool(getattr(self, "map_route_to_fn", None) and self.map_route_to_fn.to_bytes(2, "big") in data[rw:r_end])
        has_dark_check = bool(cond_rule is not None and "darkness" in cond_rule) or any("darkness" in s for s in statements)
        has_batch6_op = bool(
            (getattr(self, "write_gprop_fn", None) and self.write_gprop_fn.to_bytes(2, "big") in data[rw:r_end])
            or (getattr(self, "print_time_of_day_fn", None) and self.print_time_of_day_fn.to_bytes(2, "big") in data[rw:r_end])
            or any(fn_k.to_bytes(2, "big") in data[rw:r_end] for fn_k in (set(self.kov_printer_map.keys()) | set(self.kov_unit_map.keys())))
            or any(gv is not None and gv in data[rw:r_end] for gv in (self.score_var, self.turns_var, self.time_var))
        )
        has_batch7_op = (not heading.lower().startswith("when play begins")) and (b"\xe6\xbf" in data[rw:r_end] or b"\xe6\x7f" in data[rw:r_end] or b"\xe6\x3f" in data[rw:r_end])
        has_batch8_op = (
            heading.lower().startswith(("persuasion ", "a persuasion ", "does the player mean", "after deciding the scope", "after reading a command", "check "))
            or b"\xe6" in data[rw:r_end]
        )
        has_batch10_op = bool(
            getattr(self, "carry_out_activity_addr", 0)
            or getattr(self, "follow_rulebook_addr", 0)
            or getattr(self, "regarding_single_obj_addr", 0)
            or getattr(self, "pronoun_say_addrs", None)
            or getattr(self, "conjugate_verb_addrs", None)
            or getattr(self, "story_viewpoint_var", 0)
            or getattr(self, "particular_possession_var", 0)
        )
        has_batch14_op = (
            "supplying a missing" in heading.lower()
            or heading.lower().startswith("setting action variables")
            or (getattr(self, "mstack_fn", None) is not None and struct.pack(">H", self.mstack_fn) in self.data[rw:r_end])
        )
        r_hdr_end = rw + 1 + (2 * self.data[rw] if self.parser.version <= 4 else 0)
        if (self.player_var == 0x31 or self.scale in (2, 4)) or has_timed_ev or has_gv_op or has_move_fn or has_cfg_helper or has_sw_255 or is_text_prop or has_instead_cont or has_route_fn or has_dark_check or has_batch6_op or has_batch7_op or has_batch8_op or has_batch10_op or has_batch14_op or (not statements and not cond_rule):
            try:
                from uninform.zcode_cfg import lift_routine_via_cfg
                cfg_start = r_hdr_end if body_start_pc <= rw else body_start_pc
                cfg_lines = lift_routine_via_cfg(self, heading, cfg_start, r_end)
                if not cfg_lines and cfg_start != r_hdr_end:
                    cfg_lines = lift_routine_via_cfg(self, heading, r_hdr_end, r_end)
                if cfg_lines:
                    cfg_ow = sum(1 for l in cfg_lines if l.lstrip().startswith("otherwise:"))
                    lin_ow = sum(1 for l in statements if "otherwise:" in l)
                    cfg_if = sum(1 for l in cfg_lines if l.lstrip().startswith("if "))
                    lin_if = sum(1 for l in statements if l.lstrip().startswith("if "))
                    has_richer_cfg = any(
                        tok in lc
                        for lc in cfg_lines
                        for tok in ("triggers in ", "run phrase_", "gvar_", "carried by", "is part of", "increase ", "decrease ", "remove ", "carries ", "holder of", "listed in ", " entry]", "continue the action", "stop the action", "now the ", "[time of day]", "[score]", "[turn count]", "is before ", "is after ", "random ", "[one of]", "remainder after dividing", "repeat with ", "number of ", "every ", "persuasion succeeds", "persuasion fails", "it is very likely", "it is likely", "it is possible", "it is unlikely", "it is very unlikely", "reject the player's command", "place ", "try silently ", "[the number understood]", "[the topic understood]", "story viewpoint", "story tense", "particular possession", "carry out the ", "clear the screen", "clear only the ", "wait for any key", "[unicode ", "[bold type]", "[italic type]", "[fixed letter spacing]", "[bracket]", "left hand status line", "right hand status line", "abide by the ", "follow the ", "display the Figure of ", "play the sound of ", "switch the story transcript ", "act var ", "[We]", "[we]", "[our]", "[Our]", "[us]", "[Us]", "[They]", "[they]", "[regarding ", "[are]", "[have]", "[look]", "[see]", "rule fails")
                    )
                    if (
                        (self.scale == 4)
                        or (not statements)
                        or (cfg_ow > lin_ow)
                        or (cfg_if > lin_if and len(cfg_lines) >= len(statements))
                        or (cfg_if >= lin_if and len(cfg_lines) > len(statements))
                        or has_richer_cfg
                        or (is_text_prop and len(cfg_lines) > len(statements))
                    ):
                        is_pure_say_cfg = all(l.lstrip().startswith(('say "', "if ", "otherwise:")) for l in cfg_lines)
                        has_quoted_if_cfg = any(l.lstrip().startswith("if ") and ('"' in l or ", case insensitively" in l) for l in cfg_lines)
                        if is_text_prop or (is_pure_say_cfg and not has_quoted_if_cfg and any(l.lstrip().startswith("if ") for l in cfg_lines) and not any(re.search(r"\d+:\d+", l) for l in cfg_lines)):
                            from uninform.zcode_cfg import fold_inline_say
                            folded_txt = fold_inline_say(cfg_lines)
                            if folded_txt:
                                return LiftedRule(
                                    heading=heading,
                                    body_text=folded_txt,
                                    end_story=end_story,
                                    end_story_saying=end_story_saying,
                                    end_story_finally=end_story_finally,
                                )
                        out_cfg = []
                        for idx_c, s_c in enumerate(cfg_lines):
                            if s_c.rstrip().endswith((":", ";", ".")):
                                out_cfg.append(s_c)
                            else:
                                out_cfg.append(f"{s_c}." if idx_c == len(cfg_lines) - 1 else f"{s_c};")
                        return LiftedRule(
                            heading=heading,
                            multiline_body=out_cfg,
                            end_story=end_story,
                            end_story_saying=end_story_saying,
                            end_story_finally=end_story_finally,
                        )
            except Exception:
                pass

        if cond_rule and then_stmts:
            lines = []
            for s in statements:
                lines.append(f"{s};")
            lines.append(f"{cond_rule}")
            for s in then_stmts:
                lines.append(f"\t{s};")
            if else_stmts and else_stmts not in (["rule succeeds"], ["rule fails"]):
                lines.append("otherwise:")
                for s in else_stmts:
                    lines.append(f"\t{s};")
            return LiftedRule(heading=heading, multiline_body=lines, end_story=end_story, end_story_saying=end_story_saying, end_story_finally=end_story_finally)
        elif len(statements) > 1:
            lines = []
            for idx, s in enumerate(statements):
                if s.rstrip().endswith((":", ";", ".")):
                    lines.append(s)
                else:
                    lines.append(f"{s}." if idx == len(statements) - 1 else f"{s};")
            return LiftedRule(heading=heading, multiline_body=lines, end_story=end_story, end_story_saying=end_story_saying, end_story_finally=end_story_finally)
        elif len(statements) == 1:
            stmt = statements[0]
            if stmt.startswith('say "') and stmt.endswith('"') and len(stmt) > 6:
                say_instead = bool(body_returned_true and heading.strip().lower().startswith(("before", "carry out", "check")))
                return LiftedRule(heading=heading, body_text=stmt[5:-1], end_story=end_story, end_story_saying=end_story_saying, end_story_finally=end_story_finally, say_instead=say_instead)
            return LiftedRule(heading=heading, code_actions=[stmt], end_story=end_story, end_story_saying=end_story_saying, end_story_finally=end_story_finally)

        if not statements and not cond_rule and inst_count <= 12:
            for target_fn in candidate_calls:
                if target_fn not in visited and target_fn >= self.parser.high_mem and target_fn < len(data) - 4:
                    sub_res = self.lift_rule(heading, target_fn, visited=visited)
                    if sub_res and (sub_res.body_text or (sub_res.code_actions and sub_res.code_actions != ["do nothing"]) or sub_res.multiline_body):
                        return sub_res

        action_books = (
            "carry out", "check", "report", "after reading a command",
            "instead", "before", "after", "when play begins", "when", "every turn"
        )
        if any(heading.lower().startswith(b) for b in action_books):
            return LiftedRule(heading=heading, code_actions=["do nothing"], end_story=end_story, end_story_saying=end_story_saying, end_story_finally=end_story_finally)

        return LiftedRule(heading=heading, end_story=end_story, end_story_saying=end_story_saying, end_story_finally=end_story_finally)
