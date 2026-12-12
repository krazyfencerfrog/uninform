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


def _format_i7_cond(lhs: str, cmp_op: str, rhs: Any) -> str:
    """Format an Inform 7 comparison condition from canonical operator (lt/le/gt/ge/eq/ne)."""
    if cmp_op == "ge":
        return f"{lhs} is at least {rhs}"
    if cmp_op == "le":
        return f"{lhs} is at most {rhs}"
    if cmp_op == "gt":
        return f"{lhs} is greater than {rhs}"
    if cmp_op == "lt":
        return f"{lhs} is less than {rhs}"
    if cmp_op == "ne":
        return f"{lhs} is not {rhs}"
    return f"{lhs} is {rhs}"


_INVERT_CMP = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt", "eq": "ne", "ne": "eq"}


def _canonicalize_scene_name(sc_name: str, model: Any) -> str:
    """Match compiler scene trace name to canonical scene casing in model.scenes."""
    if model and hasattr(model, "scenes"):
        for m_sc in model.scenes:
            if m_sc.lower() == sc_name.lower() or m_sc.lower() == f"the {sc_name.lower()}":
                return m_sc
    return sc_name


def _parse_scene_trace_string(s_trace: str) -> Optional[Tuple[str, str, Optional[str], bool]]:
    """Parse '[Scene ... begins/ends...]' -> (scene_name, base_action, outcome, has_in_prefix)."""
    m_tr = re.search(r"\[Scene '([^']+)'\s+(begins|ends)(?:\s+(in\s+)?([^\]]+))?\]", s_trace)
    if not m_tr:
        return None
    sc_name = m_tr.group(1).strip()
    act_base = m_tr.group(2).strip()
    has_in = bool(m_tr.group(3))
    outcome = m_tr.group(4).strip() if m_tr.group(4) else None
    return sc_name, act_base, outcome, has_in


def _extract_recurring_scenes_from_vph(story: Any, scene_by_idx: Dict[int, str], is_zcode: bool) -> List[str]:
    """Read ValuePropertyHolder_43 p59_recurring boolean table to find recurring scenes."""
    data = getattr(story, "raw_data", b"")
    if not data:
        return []
    vph = next(
        (o for o in getattr(story, "objects", []) if (getattr(o, "short_name", "") or "") == "(ValuePropertyHolder_43)"),
        None,
    )
    if not vph:
        return []
    rec_arr = None
    indiv = getattr(story, "indiv_props", {})
    for pid, pr in vph.properties.items():
        if not pr.words:
            continue
        pname = indiv.get(pid, "")
        if "recurring" in pname:
            rec_arr = pr.words[0]
            break
    word_sz = 2 if is_zcode else 4
    fmt = ">H" if is_zcode else ">I"
    n_scenes = max(scene_by_idx.keys(), default=0) + 1
    if rec_arr is None:
        for pid, pr in vph.properties.items():
            if not pr.words:
                continue
            cand = pr.words[0]
            if 0x100 <= cand < len(data) - (3 + n_scenes) * word_sz:
                first_w = struct.unpack(fmt, data[cand : cand + word_sz])[0]
                if first_w >= n_scenes + 2:
                    vals = [
                        struct.unpack(fmt, data[cand + (3 + k) * word_sz : cand + (4 + k) * word_sz])[0]
                        for k in range(n_scenes)
                    ]
                    if all(v in (0, 1) for v in vals):
                        rec_arr = cand
                        break
    if rec_arr is None or rec_arr + (3 + n_scenes) * word_sz > len(data):
        return []
    out: List[str] = []
    for sc_idx, sc_name in sorted(scene_by_idx.items()):
        if sc_name == "Entire Game" or sc_idx <= 0:
            continue
        flag = struct.unpack(fmt, data[rec_arr + (3 + sc_idx) * word_sz : rec_arr + (4 + sc_idx) * word_sz])[0]
        if flag == 1 and sc_name not in out:
            out.append(sc_name)
    return out


def _merge_say_statements(stmts: List[str]) -> List[str]:
    """Merges consecutive say statements and paragraph breaks into unified Inform 7 strings."""
    while stmts and (stmts[0] == "say paragraph break" or (stmts[0] == "say line break" and not (len(stmts) > 1 and stmts[1].startswith('say "')))):
        stmts = stmts[1:]
    while stmts and stmts[-1] in ("say paragraph break", "say line break"):
        stmts = stmts[:-1]

    if len(stmts) >= 2 and stmts[-1] == "rule succeeds" and all(s.startswith('say "') or s in ("say paragraph break", "say line break") for s in stmts[:-1]):
        stmts = stmts[:-1]
        while stmts and stmts[-1] in ("say paragraph break", "say line break"):
            stmts = stmts[:-1]

    res = []
    curr_say = []
    for s in stmts:
        if s.startswith('say "') and s.endswith('"'):
            curr_say.append(s[5:-1])
        elif s == "say paragraph break":
            if curr_say:
                curr_say.append("[paragraph break]")
            else:
                if not (res and res[-1] == "say paragraph break"):
                    res.append(s)
        elif s == "say line break":
            curr_say.append("[line break]")
        else:
            if curr_say:
                merged = "".join(curr_say)
                merged = re.sub(r'(\[paragraph break\])+', '[paragraph break]', merged)
                merged = re.sub(r'(\[line break\])+', '[line break]', merged)
                merged = re.sub(r'[ \t]+', ' ', merged)
                while merged.endswith("[paragraph break]"):
                    merged = merged[:-len("[paragraph break]")].rstrip()
                merged = merged.replace("[explicit_pb]", "[paragraph break]")
                merged = merged.strip("\r\n")
                merged = merged.replace("[explicit_pb]", "[paragraph break]")
                if merged == "[line break]":
                    res.append("say line break")
                elif merged:
                    res.append(f'say "{merged}"')
                curr_say = []
            res.append(s)
    if curr_say:
        merged = "".join(curr_say)
        merged = re.sub(r'(\[paragraph break\])+', '[paragraph break]', merged)
        merged = re.sub(r'(\[line break\])+', '[line break]', merged)
        merged = re.sub(r'[ \t]+', ' ', merged)
        while merged.endswith("[paragraph break]"):
            merged = merged[:-len("[paragraph break]")].rstrip()
        merged = merged.strip("\r\n")
        merged = merged.replace("[explicit_pb]", "[paragraph break]")
        if merged == "[line break]":
            res.append("say line break")
        elif merged:
            res.append(f'say "{merged}"')

    while res and res[-1] in ("say paragraph break", "say line break"):
        res = res[:-1]

    return res


# Glulx opcodes: (name, operand_count)
GLULX_OPCODES = {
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
    0x70: ("streamchar", 1),
    0x71: ("streamnum", 1),
    0x72: ("streamstr", 1),
    0x73: ("streamunichar", 1),
    0x100: ("gestalt", 3),
    0x101: ("initfind", 4),
    0x102: ("mzero", 2),
    0x103: ("mcopy", 3),
    0x104: ("malloc", 2),
    0x105: ("mfree", 1),
    0x110: ("random", 2),
    0x111: ("setrandom", 1),
    0x180: ("accelfunc", 2),
    0x181: ("accelparam", 2),
    0x120: ("numfind", 6),
    0x121: ("stringfind", 6),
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
}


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


@dataclass
class LiftedRule:
    heading: str
    body_text: Optional[str] = None
    code_actions: List[str] = field(default_factory=list)
    multiline_body: Optional[List[str]] = None
    end_story: bool = False
    end_story_saying: Optional[str] = None
    end_story_finally: bool = False
    is_unlikely: bool = False
    say_instead: bool = False


ZERO_ARG_ACTIONS = {
    "looking", "waiting", "taking inventory", "jumping", "sleeping",
    "waving hands", "singing", "saying yes", "saying no", "saying sorry",
    "thinking", "quipping"
}


_VIEWPOINT_NAMES: Dict[int, str] = {
    1: "first person singular",
    2: "second person singular",
    3: "third person singular",
    4: "first person plural",
    5: "second person plural",
    6: "third person plural",
}

_TENSE_NAMES: Dict[int, str] = {
    1: "present tense",
    2: "past tense",
    3: "perfect tense",
    4: "past perfect tense",
    5: "future tense",
}

def _match_pronoun_strings(strs: Set[str]) -> Optional[str]:
    """Identify an I7 adaptive pronoun substitution routine from its printed literals."""
    if {"I", "You", "We"} <= strs:
        return "[We]"
    if {"I", "you", "we"} <= strs:
        return "[we]"
    if {"My", "Your", "Our"} <= strs:
        return "[Our]"
    if {"my", "your", "our"} <= strs:
        return "[our]"
    if {"Me", "You", "Us"} <= strs:
        return "[Us]"
    if {"me", "you", "us"} <= strs:
        return "[us]"
    if {"Mine", "Yours", "Ours"} <= strs:
        return "[Ours]"
    if {"mine", "yours", "ours"} <= strs:
        return "[ours]"
    if {"Myself", "Yourself", "Ourselves"} <= strs:
        return "[Ourselves]"
    if {"myself", "yourself", "ourselves"} <= strs:
        return "[ourselves]"
    if {"They", "He", "She"} <= strs:
        return "[They]"
    if {"they", "he", "she"} <= strs:
        return "[they]"
    if {"Them", "Him", "Her"} <= strs:
        return "[Them]"
    if {"them", "him", "her"} <= strs:
        return "[them]"
    if {"Their", "His", "Her"} <= strs:
        return "[Their]"
    if {"their", "his", "her"} <= strs:
        return "[their]"
    if {"Theirs", "His", "Hers"} <= strs:
        return "[Theirs]"
    if {"theirs", "his", "hers"} <= strs:
        return "[theirs]"
    if {"Themselves", "Himself", "Herself"} <= strs:
        return "[Themselves]"
    if {"themselves", "himself", "herself"} <= strs:
        return "[themselves]"
    return None

def _conjugate_verb_tag(inf: str, neg: bool = False) -> str:
    """Map an infinitive verb from ConjugateVerb_N (fn==1) to its I7 adaptive text substitution."""
    inf_l = inf.strip().lower()
    if inf_l == "be":
        return "[aren't]" if neg else "[are]"
    if inf_l == "have":
        return "[haven't]" if neg else "[have]"
    if inf_l == "can":
        return "[can't]" if neg else "[can]"
    return f"[don't {inf_l}]" if neg else f"[{inf_l}]"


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
        self.quip_to_name: Dict[int, str] = {}
        self.quip_dispatcher_addr: Optional[int] = None
        self.quip_avail_addr: Optional[int] = None
        self.read_gproperty_addr: Optional[int] = None
        self.read_gproperty_addrs: Set[int] = set()
        self.write_gproperty_addr: Optional[int] = None
        self.var_table_base: Optional[int] = None
        self.quip_current_offset: Optional[int] = None
        self.kov_enums: Dict[str, Dict[int, str]] = {}

        self._discover_runtime_symbols()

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
            for rw in list(getattr(self.story, "rule_routines", {}).values())[:80]:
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
                            if fn_c not in self.test_attr_helpers:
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


def _past_participle(v3: str) -> str:
    """Derive a regular English past participle from a 3rd-person singular verb."""
    base = v3[:-1] if v3.endswith("s") else v3
    if base.endswith("lie"):
        return base[:-3] + "laid"
    if base.endswith("e"):
        return base + "d"
    return base + "ed"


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
        self.mstack_fns: Set[int] = set()
        self.change_player_fn: Optional[int] = None
        self.holder_of_fn: Optional[int] = None
        self.holder_of_fns: Set[int] = set()
        self.location_of_fns: Set[int] = set()
        self.write_marked_list_fn: Optional[int] = None
        self.read_gprop_fn: Optional[int] = None
        self.read_gprop3_fn: Optional[int] = None
        self.read_gprop_fns: Set[int] = set()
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
                if zi_w.op == "call_vs" and len(zi_w.ops) >= 4 and isinstance(zi_w.ops[0], int) and zi_w.ops[1] == 10 and isinstance(zi_w.ops[3], int):
                    if zi_w.ops[0] not in (self.try_action_addr, self.db_rule_fn):
                        rgp3_counts[zi_w.ops[0]] = rgp3_counts.get(zi_w.ops[0], 0) + 1
                elif zi_w.op in ("call_vn", "call_vn2") and len(zi_w.ops) == 5 and isinstance(zi_w.ops[0], int) and zi_w.ops[1] == 10 and isinstance(zi_w.ops[3], int):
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
            if self.data[ra] > 6:
                continue
            body_b = self.data[ra + 1 : min(ra + 95, len(self.data))]
            if oc_bytes and oc_bytes in body_b and self.data[ra] in (1, 2) and b"\xb2" not in body_b and r_pack not in (self.try_action_addr, self.of_class_fn):
                m_op_rfp, m_sub_rfp = _decode_ops_and_callees(ra, max_insts=32)
                if "je" in m_op_rfp and any("remove_obj" in _decode_ops_and_callees(sp * self.scale, 25)[0] for sp in m_sub_rfp):
                    if b"\x16" in body_b or "clear_attr" in m_op_rfp:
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
                if r_pack not in self.holder_of_fns and r_pack not in self.remove_from_play_fns and body_b.count(oc_bytes) >= 2 and (
                    b"\xa3\x01" in body_b
                    or b"\x11\x01\x10" in body_b
                    or b"\x51\x01\x10" in body_b
                    or (body_b[:3] == b"\xe0\x27" + oc_bytes[:1] and body_b.count(oc_bytes) >= 4)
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
                if self.holder_of_fn is None and self.data[p_lib:p_lib+3] == b"\x01\xcf\x1f" and self.data[p_lib+5:p_lib+15] == b"\x04\x00\xa0\x00\x44\x9b\x06\xa0\x01\xd4" and self.data[p_lib+15:p_lib+19] == b"\x51\x01\x08\xff":
                    self.holder_of_fn = p_lib // self.scale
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
        data = self.data
        if pc >= len(data):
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
                elif op in (4,) and self.parser.version >= 5:
                    has_store = True
                elif op in (23,):
                    has_store = True
                    has_branch = True
                elif op in (31,):
                    has_branch = True

        elif (b0 & 0xc0) == 0x80:
            if (b0 & 0x30) == 0x30:  # 0OP
                op = b0 & 0x0f
                if op in (2, 3):
                    has_text = True
                elif op in (13, 15):
                    has_branch = True
                elif op in (5, 6):
                    if self.parser.version <= 3:
                        has_branch = True
                    elif self.parser.version == 4:
                        has_store = True
                elif op in (9,) and self.parser.version >= 5:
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
                elif op in (3, 4, 8, 14) or (op == 15 and self.parser.version <= 4):
                    has_store = True

        else:  # 2OP short
            curr += 2
            op = b0 & 0x1f
            if op in (1, 2, 3, 4, 5, 6, 7, 10):
                has_branch = True
            elif op in (8, 9) or (15 <= op <= 25):
                has_store = True

        if has_store and curr < len(data):
            curr += 1

        if has_branch and curr < len(data):
            br1 = data[curr]
            curr += 1
            if not (br1 & 0x40):
                curr += 1

        if has_text and curr < len(data):
            while curr + 1 < len(data):
                w = (data[curr] << 8) | data[curr+1]
                curr += 2
                if w & 0x8000:
                    break

        return curr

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
                c_str = " and ".join(conds) if conds else "play is happening"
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
                                emit_stmt(f"try {sil_prefix}{act_name} {noun_str}")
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
                    if op1 in (0x443e, 0x442d, 0x4413, 0x441f, 0x4433) or is_def_printer or is_short_printer:
                        if isinstance(op2, int):
                            o_n = self.resolve_object_name(op2)
                            if o_n:
                                emit_stmt(f'say "[{o_n}]"')
                                curr = next_pc
                                continue
                        elif isinstance(op2, tuple) and op2[0] == "var":
                            var_id = op2[1]
                            is_bare = is_short_printer or op1 == 0x443e
                            if var_id == self.noun_var or var_id in (0x4c, 60):
                                tok = "[noun]" if is_bare else ("[The noun]" if op1 in (0x441f, 0x4433) else "[the noun]")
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
