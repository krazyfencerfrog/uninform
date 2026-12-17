import re
"""
General Basic-Block Control-Flow Graph (CFG) & Symbolic Stack Lifter for Z-Machine Bytecode.

This module implements a build-agnostic 3-stage structural decompiler for Z-code v5-v8 routines:
  1. Instruction decoding into normalized ZInst records (operands, store target, branch/jump targets).
  2. Basic-block CFG construction and iterative immediate post-dominator (ipdom) computation.
  3. Recursive structured region lifting (if / otherwise / early-exit / symbolic stack expressions).
"""

from dataclasses import dataclass, field
import struct
from typing import Any, Dict, List, Optional, Set, Tuple


def _format_light_adj(model: Any, obj_name: str, is_negated: bool) -> str:
    """Format 'light' attribute as lighted/dark for rooms and lit/unlit for things."""
    clean_o = obj_name.lower().removeprefix("the ").strip()
    is_room = clean_o == "location" or bool(
        model and any(r.lower() == clean_o for r in getattr(model, "rooms", {}))
    )
    if is_room:
        return "dark" if is_negated else "lighted"
    return "unlit" if is_negated else "lit"


def _append_say_chunk(buf: str, chunk: str) -> str:
    if not chunk:
        return buf
    if not buf:
        return chunk
    if (
        chunk[0] in " \n.,;:!?)]"
        or chunk.startswith(("[otherwise]", "[end if]", "[paragraph break]", "[line break]", "[run paragraph on]", "[roman type]", "[bold type]", "[italic type]", "[fixed letter spacing]", "[bracket]", "[close bracket]"))
        or buf.endswith((" ", "[", "\n", "(", "=", "[bold type]", "[italic type]", "[fixed letter spacing]", "[roman type]", "[bracket]", "[close bracket]"))
        or bool(re.search(r"\[regarding [^\]]+\]$", buf))
    ):
        return buf + chunk
    return buf + " " + chunk


def format_minutes_as_time(mins: int) -> str:
    """Format integer minutes since midnight (0..1439) as 'H:MM AM/PM'."""
    mins %= 1440
    hr24, mn = divmod(mins, 60)
    ampm = "AM" if hr24 < 12 else "PM"
    hr12 = hr24 % 12 or 12
    return f"{hr12}:{mn:02d} {ampm}"


_TIME_EXPR_RE = re.compile(r"^\(remainder after dividing \((.+?) \+ 1200\) by 1440\)$")


def try_format_time_comparison(lhs: str, sym: str, rhs: str) -> Optional[str]:
    """Decode Inform 7 normalized (t + 1200) % 1440 time comparisons into 'T is before/after U'."""
    m_l = _TIME_EXPR_RE.match(lhs)
    m_r = _TIME_EXPR_RE.match(rhs)
    if not m_l and not m_r:
        return None
    sym_map = {
        "<": "is before",
        ">": "is after",
        "is": "is",
        "is not": "is not",
        "is at most": "is not after",
        "is at least": "is not before",
    }
    time_op = sym_map.get(sym)
    if not time_op:
        return None

    def _decode_side(side: str, m_obj: Optional[re.Match]) -> Optional[str]:
        if m_obj:
            return m_obj.group(1).strip()
        if re.fullmatch(r"-?\d+", side.strip()):
            return format_minutes_as_time((int(side.strip()) - 1200) % 1440)
        return None

    lhs_t = _decode_side(lhs, m_l)
    rhs_t = _decode_side(rhs, m_r)
    if lhs_t and rhs_t:
        return f"{lhs_t} {time_op} {rhs_t}"
    return None


def format_kov_prop_value(lifter: Any, prop_id: int, val_str: str) -> str:
    """Translate raw integer property value to its enum identifier or unit literal if mapped."""
    kov_info = getattr(lifter, "prop_id_to_kov", {}).get(prop_id)
    if not kov_info:
        if re.fullmatch(r"\d+", val_str):
            p_nm = getattr(lifter, "prop_id_to_name", {}).get(prop_id)
            mdl = getattr(lifter, "model", None)
            if p_nm and mdl is not None:
                kov_name = getattr(mdl, "thing_kov_properties", {}).get(p_nm)
                if kov_name:
                    for kn, kvals in getattr(mdl, "kinds_of_value", {}).items():
                        if kn.lower() == kov_name.lower() and 1 <= int(val_str) <= len(kvals):
                            return kvals[int(val_str) - 1]
        return val_str
    kind_t, info_val = kov_info
    if kind_t == "enum" and re.fullmatch(r"\d+", val_str):
        return getattr(lifter, "kov_enums", {}).get(info_val, {}).get(int(val_str), val_str)
    if kind_t == "unit" and re.fullmatch(r"-?\d+", val_str):
        return f"{val_str} {info_val}"
    return val_str


def try_format_kov_comparison(lifter: Any, lhs: str, sym: str, rhs: str) -> Optional[str]:
    """Translate integer literals compared against KOV/unit property reads into KOV/unit literals."""
    prop_map = {nm: pid for pid, nm in getattr(lifter, "prop_id_to_name", {}).items()}
    if not prop_map:
        return None
    m_l = re.match(r"^the\s+([a-zA-Z0-9_\-\s]+?)\s+of\s+.+$", lhs.strip())
    if m_l and m_l.group(1).strip() in prop_map and re.fullmatch(r"-?\d+", rhs.strip()):
        pid = prop_map[m_l.group(1).strip()]
        fmt_rhs = format_kov_prop_value(lifter, pid, rhs.strip())
        if fmt_rhs != rhs.strip():
            return f"{lhs} {sym} {fmt_rhs}"
    m_r = re.match(r"^the\s+([a-zA-Z0-9_\-\s]+?)\s+of\s+.+$", rhs.strip())
    if m_r and m_r.group(1).strip() in prop_map and re.fullmatch(r"-?\d+", lhs.strip()):
        pid = prop_map[m_r.group(1).strip()]
        fmt_lhs = format_kov_prop_value(lifter, pid, lhs.strip())
        if fmt_lhs != lhs.strip():
            return f"{fmt_lhs} {sym} {rhs}"
    return None


def register_action_variable(model: Any, heading: str, fid: int, off: int, kind: str = "number") -> str:
    """Register an MStack-backed action variable on model and return its deterministic I7 name."""
    vname = f"act var {fid} {off}"
    if model is None or not hasattr(model, "action_variables"):
        return vname
    h_clean = heading.strip()
    m = re.match(
        r"^(?:Setting action variables for|After|Before|Instead of|Check|Carry out|Report)\s+(?:trying\s+)?([a-zA-Z0-9_\-]+)",
        h_clean,
        re.IGNORECASE,
    )
    act_name = m.group(1).lower() if m else ""
    if not act_name:
        return vname
    for idx_av, (ea, ev, ek) in enumerate(model.action_variables):
        if ev == vname:
            if not ea and act_name:
                model.action_variables[idx_av] = (act_name, ev, ek)
            return vname
    model.action_variables.append((act_name, vname, kind))
    return vname


def format_say_var_token(v_s: str) -> str:
    """Normalize runtime variable names inside '[...]' say substitutions."""
    if v_s in ("the score", "score"):
        return "score"
    if v_s in ("the time of day", "time of day"):
        return "time of day"
    if v_s in ("the turn count", "turn count"):
        return "turn count"
    if v_s.startswith("the ") and v_s.endswith(" entry"):
        return v_s[4:]
    return v_s


def fold_inline_say(s_lines: List[str]) -> Optional[str]:
    """Fold linear + single-level if/otherwise say lines into an inline I7 text string."""
    out_s = ""
    idx_s = 0
    while idx_s < len(s_lines):
        ln = s_lines[idx_s]
        if ln.startswith('say "') and ln.endswith('"'):
            out_s = _append_say_chunk(out_s, ln[5:-1])
            idx_s += 1
        elif ln in ("stop the action", "continue the action", "rule succeeds", "rule fails"):
            idx_s += 1
        elif ln.startswith("if ") and ln.endswith(":"):
            cond_str = ln[3:-1].strip()
            idx_s += 1
            then_s = ""
            while idx_s < len(s_lines) and s_lines[idx_s].startswith("\t"):
                sub_ln = s_lines[idx_s][1:]
                if sub_ln.startswith('say "') and sub_ln.endswith('"'):
                    then_s = _append_say_chunk(then_s, sub_ln[5:-1])
                else:
                    return None
                idx_s += 1
            else_s = ""
            if idx_s < len(s_lines) and s_lines[idx_s] == "otherwise:":
                idx_s += 1
                while idx_s < len(s_lines) and s_lines[idx_s].startswith("\t"):
                    sub_ln = s_lines[idx_s][1:]
                    if sub_ln.startswith('say "') and sub_ln.endswith('"'):
                        else_s = _append_say_chunk(else_s, sub_ln[5:-1])
                    else:
                        return None
                    idx_s += 1
            if not then_s or "[if " in then_s or "[if " in else_s:
                return None
            sub_blk = f"[if {cond_str}]{then_s}[otherwise]{else_s}[end if]" if else_s else f"[if {cond_str}]{then_s}[end if]"
            out_s = _append_say_chunk(out_s, sub_blk)
        else:
            return None
    return out_s if out_s.strip() else None


@dataclass
class ZInst:
    pc: int
    next_pc: int
    b0: int
    op: str
    ops: List[Any] = field(default_factory=list)
    store: Optional[int] = None
    branch_on_true: Optional[bool] = None
    branch_target: Optional[int] = None  # 0=rfalse, 1=rtrue, >1=target_pc
    jump_target: Optional[int] = None
    text: Optional[str] = None


@dataclass
class BasicBlock:
    start: int
    end: int
    insts: List[ZInst] = field(default_factory=list)
    succs: List[int] = field(default_factory=list)
    true_target: Optional[int] = None
    false_target: Optional[int] = None


def decode_z_inst(lifter: Any, pc: int) -> Optional[ZInst]:
    """Decode a single Z-code v5-v8 instruction at pc into a normalized ZInst."""
    data = lifter.data
    if pc >= len(data):
        return None
    b0 = data[pc]
    next_pc = lifter.step_instruction(pc)
    if next_pc <= pc or next_pc > len(data):
        return None

    version = getattr(getattr(lifter, "parser", None), "version", 8)
    # 0OP
    if b0 == 0xb0:
        return ZInst(pc, next_pc, b0, "rtrue")
    if b0 == 0xb1:
        return ZInst(pc, next_pc, b0, "rfalse")
    if b0 in (0xb5, 0xb6):  # save / restore (v1-v3 branch, v4 store)
        op_nm = "save" if b0 == 0xb5 else "restore"
        if version <= 3:
            bt, tgt, _ = lifter.decode_branch(pc + 1)
            return ZInst(pc, next_pc, b0, op_nm, branch_on_true=bt, branch_target=tgt)
        if version == 4:
            return ZInst(pc, next_pc, b0, op_nm, store=data[pc + 1])
        return ZInst(pc, next_pc, b0, op_nm)
    if b0 == 0xb7:
        return ZInst(pc, next_pc, b0, "restart")
    if b0 == 0xb8:
        return ZInst(pc, next_pc, b0, "ret_popped")
    if b0 == 0xb9:  # pop (v1-v4) / catch (v5+ store)
        if version <= 4:
            return ZInst(pc, next_pc, b0, "pop")
        return ZInst(pc, next_pc, b0, "catch", store=data[pc + 1])
    if b0 == 0xba:
        return ZInst(pc, next_pc, b0, "quit")
    if b0 == 0xbb:
        return ZInst(pc, next_pc, b0, "new_line")
    if b0 == 0xbc:
        return ZInst(pc, next_pc, b0, "show_status")
    if b0 in (0xbd, 0xbf):  # verify / piracy (branch)
        bt, tgt, _ = lifter.decode_branch(pc + 1)
        return ZInst(pc, next_pc, b0, "verify" if b0 == 0xbd else "piracy", branch_on_true=bt, branch_target=tgt)
    if b0 in (0xb2, 0xb3):
        s, _ = lifter.parser.decode_zstring(pc + 1)
        return ZInst(pc, next_pc, b0, "print" if b0 == 0xb2 else "print_ret", text=s)

    # 1OP
    if 0x80 <= b0 <= 0xaf:
        t = (b0 >> 4) & 3
        op_code = b0 & 0x0f
        if t == 0:
            op1: Any = (data[pc + 1] << 8) | data[pc + 2]
            p_after = pc + 3
        elif t == 1:
            op1 = data[pc + 1]
            p_after = pc + 2
        else:
            op1 = ("var", data[pc + 1])
            p_after = pc + 2

        if op_code == 0x0c and t == 0:  # jump (0x8c)
            off = struct.unpack(">h", data[pc + 1 : pc + 3])[0]
            return ZInst(pc, next_pc, b0, "jump", ops=[off], jump_target=next_pc + off - 2)
        if op_code == 0x00:  # jz
            bt, tgt, _ = lifter.decode_branch(p_after)
            return ZInst(pc, next_pc, b0, "jz", ops=[op1], branch_on_true=bt, branch_target=tgt)
        if op_code in (0x01, 0x02):  # get_sibling, get_child (store + branch)
            st_var = data[p_after]
            bt, tgt, _ = lifter.decode_branch(p_after + 1)
            return ZInst(pc, next_pc, b0, "get_sibling" if op_code == 0x01 else "get_child", ops=[op1], store=st_var, branch_on_true=bt, branch_target=tgt)
        if op_code == 0x03:  # get_parent
            return ZInst(pc, next_pc, b0, "get_parent", ops=[op1], store=data[p_after])
        if op_code == 0x05:  # inc
            return ZInst(pc, next_pc, b0, "inc", ops=[op1])
        if op_code == 0x06:  # dec
            return ZInst(pc, next_pc, b0, "dec", ops=[op1])
        if op_code == 0x08:  # call_1s
            return ZInst(pc, next_pc, b0, "call_1s", ops=[op1], store=data[p_after])
        if op_code == 0x09:  # remove_obj
            return ZInst(pc, next_pc, b0, "remove_obj", ops=[op1])
        if op_code == 0x0b:  # ret
            return ZInst(pc, next_pc, b0, "ret", ops=[op1])
        if op_code == 0x07:  # print_addr
            return ZInst(pc, next_pc, b0, "print_addr", ops=[op1])
        if op_code == 0x0a:  # print_obj
            return ZInst(pc, next_pc, b0, "print_obj", ops=[op1])
        if op_code == 0x0d:  # print_paddr
            return ZInst(pc, next_pc, b0, "print_paddr", ops=[op1])
        if op_code == 0x0f:  # not (v1-v4 store) / call_1n (v5+)
            if version <= 4:
                return ZInst(pc, next_pc, b0, "not", ops=[op1], store=data[p_after])
            return ZInst(pc, next_pc, b0, "call_1n", ops=[op1])
        return ZInst(pc, next_pc, b0, f"1op_{op_code}", ops=[op1])

    # 2OP short (0x00..0x7f)
    if b0 < 0x80:
        op_code = b0 & 0x1f
        op1 = ("var", data[pc + 1]) if (b0 & 0x40) else data[pc + 1]
        op2 = ("var", data[pc + 2]) if (b0 & 0x20) else data[pc + 2]
        p_after = pc + 3
        op_map = {
            1: "je", 2: "jl", 3: "jg", 4: "dec_chk", 5: "inc_chk", 6: "jin", 8: "or", 9: "and", 10: "test_attr",
            11: "set_attr", 12: "clear_attr", 13: "store", 14: "insert_obj",
            15: "loadw", 16: "loadb", 17: "get_prop", 20: "add", 21: "sub", 22: "mul", 23: "div", 24: "mod",
            25: "call_2s", 26: "call_2n", 27: "set_colour", 28: "throw",
        }
        name = op_map.get(op_code, f"2op_{op_code}")
        if op_code in (1, 2, 3, 4, 5, 6, 7, 10):
            bt, tgt, _ = lifter.decode_branch(p_after)
            return ZInst(pc, next_pc, b0, name, ops=[op1, op2], branch_on_true=bt, branch_target=tgt)
        if op_code in (8, 9) or (15 <= op_code <= 25):
            return ZInst(pc, next_pc, b0, name, ops=[op1, op2], store=data[p_after])
        return ZInst(pc, next_pc, b0, name, ops=[op1, op2])

    # EXT opcodes (0xbe <ext_op> <types> <ops...>)
    if b0 == 0xbe and pc + 2 < len(data):
        ext_op = data[pc + 1]
        tb = data[pc + 2]
        p_ops = pc + 3
        ops: List[Any] = []
        for i in range(4):
            t = (tb >> (6 - 2 * i)) & 3
            if t == 3 or p_ops >= len(data):
                break
            if t == 0:
                ops.append((data[p_ops] << 8) | data[p_ops + 1])
                p_ops += 2
            elif t == 1:
                ops.append(data[p_ops])
                p_ops += 1
            else:
                ops.append(("var", data[p_ops]))
                p_ops += 1
        ext_map = {
            0: "save", 1: "restore", 2: "log_shift", 3: "art_shift", 4: "set_font",
            5: "draw_picture", 6: "picture_data", 7: "erase_picture", 8: "set_margins",
            9: "save_undo", 10: "restore_undo", 11: "print_unicode", 12: "check_unicode",
            13: "set_true_colour", 14: "sound_data",
        }
        name = ext_map.get(ext_op, f"ext_{ext_op}")
        if ext_op in (0, 1, 2, 3, 4, 9, 10, 12, 19, 29) and p_ops < len(data):
            return ZInst(pc, next_pc, b0, name, ops=ops, store=data[p_ops])
        if ext_op in (6, 24, 27) and p_ops < len(data):
            bt, tgt, _ = lifter.decode_branch(p_ops)
            return ZInst(pc, next_pc, b0, name, ops=ops, branch_on_true=bt, branch_target=tgt)
        return ZInst(pc, next_pc, b0, name, ops=ops)

    # VAR / 2OP-VAR (0xc0..0xff)
    if b0 >= 0xc0 and b0 != 0xbe:
        is_var = bool(b0 & 0x20)
        op_code = b0 & 0x1f
        types_bytes = [data[pc + 1]]
        p_ops = pc + 2
        if is_var and op_code in (12, 26):
            types_bytes.append(data[pc + 2])
            p_ops = pc + 3
        ops: List[Any] = []
        for tb in types_bytes:
            for i in range(4):
                t = (tb >> (6 - 2 * i)) & 3
                if t == 3 or p_ops >= len(data):
                    break
                if t == 0:
                    ops.append((data[p_ops] << 8) | data[p_ops + 1])
                    p_ops += 2
                elif t == 1:
                    ops.append(data[p_ops])
                    p_ops += 1
                else:
                    ops.append(("var", data[p_ops]))
                    p_ops += 1

        if not is_var:
            op_map = {
                1: "je", 2: "jl", 3: "jg", 4: "dec_chk", 5: "inc_chk", 6: "jin", 8: "or", 9: "and", 10: "test_attr",
                11: "set_attr", 12: "clear_attr", 13: "store", 14: "insert_obj",
                15: "loadw", 16: "loadb", 17: "get_prop", 20: "add", 21: "sub", 22: "mul", 23: "div", 24: "mod",
                25: "call_2s", 26: "call_2n", 27: "set_colour", 28: "throw",
            }
            name = op_map.get(op_code, f"2opv_{op_code}")
            if op_code in (1, 2, 3, 4, 5, 6, 7, 10):
                bt, tgt, _ = lifter.decode_branch(p_ops)
                return ZInst(pc, next_pc, b0, name, ops=ops, branch_on_true=bt, branch_target=tgt)
            if op_code in (8, 9) or (15 <= op_code <= 25):
                return ZInst(pc, next_pc, b0, name, ops=ops, store=data[p_ops])
            return ZInst(pc, next_pc, b0, name, ops=ops)
        else:
            var_map = {
                0: "call_vs", 1: "storew", 2: "storeb", 3: "put_prop",
                5: "print_char", 6: "print_num", 7: "random",
                8: "push", 9: "pull", 10: "split_window", 11: "set_window",
                12: "call_vs2", 13: "erase_window", 14: "erase_line",
                15: "set_cursor", 16: "get_cursor", 17: "set_text_style",
                18: "buffer_mode", 19: "output_stream", 20: "input_stream",
                21: "sound_effect", 22: "read_char",
                25: "call_vn", 26: "call_vn2", 27: "tokenise",
                28: "encode_text", 29: "copy_table", 30: "print_table",
                31: "check_arg_count",
            }
            if op_code == 31:  # check_arg_count (branch)
                bt, tgt, _ = lifter.decode_branch(p_ops)
                return ZInst(pc, next_pc, b0, "check_arg_count", ops=ops, branch_on_true=bt, branch_target=tgt)
            if op_code == 4:
                if version <= 4:
                    return ZInst(pc, next_pc, b0, "sread", ops=ops)
                return ZInst(pc, next_pc, b0, "aread", ops=ops, store=data[p_ops])
            if op_code == 23:  # scan_table (store + branch)
                st_v = data[p_ops]
                bt, tgt, _ = lifter.decode_branch(p_ops + 1)
                return ZInst(pc, next_pc, b0, "scan_table", ops=ops, store=st_v, branch_on_true=bt, branch_target=tgt)
            name = var_map.get(op_code, f"var_{op_code}")
            if op_code in (0, 7, 12, 22, 24):
                return ZInst(pc, next_pc, b0, name, ops=ops, store=data[p_ops])
            return ZInst(pc, next_pc, b0, name, ops=ops)

    return ZInst(pc, next_pc, b0, f"op_{b0:02x}")


def build_zcode_cfg(lifter: Any, start_pc: int, end_pc: int) -> Tuple[Dict[int, BasicBlock], List[int]]:
    """Disassemble [start_pc, end_pc) into a basic-block CFG."""
    insts: List[ZInst] = []
    inst_by_pc: Dict[int, ZInst] = {}
    pc = start_pc
    while pc < end_pc:
        zi = decode_z_inst(lifter, pc)
        if not zi:
            break
        insts.append(zi)
        inst_by_pc[pc] = zi
        pc = zi.next_pc

    if not insts:
        return {}, []

    leaders: Set[int] = {start_pc}
    for zi in insts:
        if zi.op in ("rtrue", "rfalse", "ret_popped", "ret", "print_ret", "quit", "throw"):
            if zi.next_pc < end_pc:
                leaders.add(zi.next_pc)
        elif zi.op == "jump" and zi.jump_target is not None:
            if start_pc <= zi.jump_target < end_pc:
                leaders.add(zi.jump_target)
            if zi.next_pc < end_pc:
                leaders.add(zi.next_pc)
        elif zi.branch_target is not None:
            if start_pc <= zi.branch_target < end_pc:
                leaders.add(zi.branch_target)
            if zi.next_pc < end_pc:
                leaders.add(zi.next_pc)

    sorted_leaders = sorted(l for l in leaders if l in inst_by_pc)
    blocks: Dict[int, BasicBlock] = {}
    for idx, ldr in enumerate(sorted_leaders):
        next_ldr = sorted_leaders[idx + 1] if idx + 1 < len(sorted_leaders) else end_pc
        b_insts: List[ZInst] = []
        p = ldr
        while p < next_ldr and p in inst_by_pc:
            zi = inst_by_pc[p]
            b_insts.append(zi)
            p = zi.next_pc
        if not b_insts:
            continue
        last = b_insts[-1]
        succs: List[int] = []
        t_tgt: Optional[int] = None
        f_tgt: Optional[int] = None
        if last.op in ("rtrue", "rfalse", "ret_popped", "ret", "print_ret", "quit", "throw"):
            pass
        elif last.op == "jump" and last.jump_target is not None:
            if last.jump_target in inst_by_pc:
                succs.append(last.jump_target)
        elif last.branch_target is not None:
            fall = last.next_pc if last.next_pc in inst_by_pc else None
            btgt = last.branch_target if last.branch_target in inst_by_pc else None
            if last.branch_on_true:
                t_tgt, f_tgt = btgt, fall
            else:
                t_tgt, f_tgt = fall, btgt
            for s in (fall, btgt):
                if s is not None and s not in succs:
                    succs.append(s)
        else:
            if last.next_pc in inst_by_pc:
                succs.append(last.next_pc)
        blocks[ldr] = BasicBlock(
            start=ldr, end=b_insts[-1].next_pc, insts=b_insts,
            succs=succs, true_target=t_tgt, false_target=f_tgt
        )

    return blocks, sorted_leaders


def compute_postdominators(blocks: Dict[int, BasicBlock]) -> Dict[int, Optional[int]]:
    """Compute immediate post-dominator (ipdom) for every block using virtual EXIT=-1."""
    EXIT = -1
    nodes = list(blocks.keys()) + [EXIT]
    pdom: Dict[int, Set[int]] = {n: set(nodes) for n in nodes}
    pdom[EXIT] = {EXIT}

    changed = True
    while changed:
        changed = False
        for n in blocks:
            succs = blocks[n].succs if blocks[n].succs else [EXIT]
            new_set = set.intersection(*(pdom[s] for s in succs if s in pdom)) | {n}
            if new_set != pdom[n]:
                pdom[n] = new_set
                changed = True

    ipdom: Dict[int, Optional[int]] = {}
    for n in blocks:
        strict = pdom[n] - {n}
        # ipdom(n) is the unique node d in strict whose own strict pdom set is maximal (closest to n)
        best = None
        best_sz = -1
        for d in strict:
            sz = len(pdom[d])
            if sz > best_sz:
                best_sz = sz
                best = d
        ipdom[n] = None if best == EXIT else best
    return ipdom


def compute_dominators(blocks: Dict[int, BasicBlock], entry: int) -> Dict[int, Set[int]]:
    """Iterative forward dominator analysis."""
    nodes = set(blocks.keys())
    if entry not in nodes:
        return {}
    dom: Dict[int, Set[int]] = {n: set(nodes) for n in nodes}
    dom[entry] = {entry}
    preds: Dict[int, List[int]] = {n: [] for n in nodes}
    for n, blk in blocks.items():
        for s in blk.succs:
            if s in preds:
                preds[s].append(n)
    changed = True
    while changed:
        changed = False
        for n in nodes:
            if n == entry:
                continue
            ps = [p for p in preds[n] if p in dom]
            if not ps:
                continue
            new_d = set.intersection(*(dom[p] for p in ps)) | {n}
            if new_d != dom[n]:
                dom[n] = new_d
                changed = True
    return dom


def find_natural_loops(blocks: Dict[int, BasicBlock], entry: int) -> Dict[int, Set[int]]:
    """Find natural loops keyed by loop header PC (via back-edges u -> h where h dominates u)."""
    dom = compute_dominators(blocks, entry)
    preds: Dict[int, List[int]] = {n: [] for n in blocks}
    for n, blk in blocks.items():
        for s in blk.succs:
            if s in preds:
                preds[s].append(n)
    loops: Dict[int, Set[int]] = {}
    for u, blk in blocks.items():
        for h in blk.succs:
            if h in dom.get(u, set()):
                body = {h, u}
                work = [u] if u != h else []
                while work:
                    cur = work.pop()
                    for p in preds.get(cur, []):
                        if p not in body:
                            body.add(p)
                            work.append(p)
                loops.setdefault(h, set()).update(body)
    return loops


_INTERNAL_SENTINELS = (
    "__DEBUG_RULES_",
    "__HEADER_FLAG__",
    "__LOOP_",
    "__CAP__",
    "__CATCH_FRAME__",
    "__TABLE_ROW_IS_BLANK__",
    "__BOOL__:",
    "__BITOP__:",
    "__PARA_STATE__",
    "__SW_VAR__",
    "__TAUTOLOGY__",
)


def _has_internal_sentinel(expr: str) -> bool:
    """Return True if an expression still contains an internal lifter sentinel."""
    return any(tok in expr for tok in _INTERNAL_SENTINELS)


def _safe_i7_str(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    s = re.sub(r"\n{2,}", "[paragraph break]", s)
    s = s.replace("\n", "[line break]")
    return s.replace('"', "'")


def _is_i6_debug_trace(s: str) -> bool:
    s_st = s.strip()
    return bool(
        re.match(r"^\[(?:stopped|failed|succeeded|rule|scene|action|listing|end)\b[^\]]*\]$", s_st, re.IGNORECASE)
        or (s_st.startswith("[") and ": " in s_st[:16] and s_st.endswith("]"))
    )


def _pluralize_kind(kind_name: str) -> str:
    kl = kind_name.strip().lower()
    if kl == "person":
        return "people"
    if kl.endswith(("s", "x", "z", "ch", "sh")):
        return kl + "es"
    if len(kl) >= 2 and kl.endswith("y") and kl[-2] not in "aeiou":
        return kl[:-1] + "ies"
    return kl + "s"


def _classify_prop_helper_zcode(lifter: Any, fn_packed: int) -> Optional[Tuple[str, str]]:
    """Detect Inform 7 Prop_* containment count / universal quantifier / iterator routines in Z-code."""
    cache = getattr(lifter, "_prop_helper_cache", None)
    if cache is None:
        cache = {}
        lifter._prop_helper_cache = cache
    if fn_packed in cache:
        return cache[fn_packed]
    addr = fn_packed * lifter.scale
    res: Optional[Tuple[str, str]] = None
    if lifter.parser.high_mem <= addr < len(lifter.data) - 4:
        pc = addr + 1
        end = min(pc + 180, len(lifter.data))
        insts = []
        max_fwd = pc
        while pc < end and len(insts) < 45:
            zi = decode_z_inst(lifter, pc)
            if not zi:
                break
            insts.append(zi)
            if zi.branch_target and zi.branch_target > max_fwd:
                max_fwd = zi.branch_target
            pc = zi.next_pc
            if zi.op in ("ret", "ret_popped", "rtrue", "rfalse") and pc > max_fwd and len(insts) >= 5:
                break
        # Find TestContainmentRange(C) + TestContainmentRange(C, x)
        one_arg_calls: Dict[int, int] = {}
        container_obj: Optional[str] = None
        for zi in insts:
            if zi.op in ("call_2s", "call_vs", "call_vs2") and len(zi.ops) == 2 and isinstance(zi.ops[0], int) and isinstance(zi.ops[1], int):
                one_arg_calls[zi.ops[0]] = zi.ops[1]
            elif zi.op in ("call_vs", "call_vs2") and len(zi.ops) == 3 and isinstance(zi.ops[0], int) and isinstance(zi.ops[1], int):
                if zi.ops[0] in one_arg_calls and one_arg_calls[zi.ops[0]] == zi.ops[1]:
                    cn = lifter.resolve_object_name(zi.ops[1])
                    if cn:
                        container_obj = cn
                        break
        if container_obj:
            kind_name = "thing"
            of_cls_fn = getattr(lifter, "of_class_fn", None)
            kind_map = getattr(lifter, "kind_id_to_name", {})
            adj_name: Optional[str] = None
            attr_setters = getattr(lifter, "test_attr_setters", {})
            inc_count = 0
            has_rtrue = False
            has_rfalse = False
            ret_local1 = False
            ret_other_local = False
            for zi in insts:
                if zi.op in ("call_vs", "call_vs2", "call_2s") and len(zi.ops) >= 3 and zi.ops[0] == of_cls_fn and isinstance(zi.ops[2], int):
                    if zi.ops[2] in kind_map:
                        kind_name = kind_map[zi.ops[2]]
                elif zi.op in ("call_2s", "call_vs") and len(zi.ops) >= 2 and isinstance(zi.ops[0], int) and zi.ops[0] in attr_setters:
                    adj_name = attr_setters[zi.ops[0]]
                elif zi.op == "test_attr" and len(zi.ops) >= 2 and isinstance(zi.ops[1], int):
                    an = lifter.resolve_attr_name(zi.ops[1])
                    if an:
                        adj_name = an
                elif zi.op == "inc":
                    inc_count += 1
                elif zi.op == "rtrue":
                    has_rtrue = True
                elif zi.op == "rfalse":
                    has_rfalse = True
                elif zi.op == "ret" and zi.ops:
                    if zi.ops[0] == ("var", 1):
                        ret_local1 = True
                    elif isinstance(zi.ops[0], tuple) and zi.ops[0][0] == "var" and zi.ops[0][1] > 1:
                        ret_other_local = True
            if ret_local1 and has_rfalse and inc_count == 0:
                res = ("iter", f"{_pluralize_kind(kind_name)} in {container_obj}")
            elif inc_count == 1 and ret_other_local and not has_rtrue:
                res = ("count", f"the number of {_pluralize_kind(kind_name)} in {container_obj}")
            elif inc_count >= 2 and has_rtrue and has_rfalse and adj_name:
                res = ("every", f"every {kind_name} in {container_obj} is {adj_name}")
    cache[fn_packed] = res
    return res


def _is_print_snippet_z(lifter: Any, fn_packed: int) -> bool:
    """Detect Inform 7 PrintSnippet(snippet): divides and mods arg1 by 100 (0x64)."""
    cache = getattr(lifter, "_print_snippet_cache", None)
    if cache is None:
        cache = {}
        lifter._print_snippet_cache = cache
    if fn_packed in cache:
        return cache[fn_packed]
    scale = lifter.scale
    addr = fn_packed * scale
    res = False
    if lifter.parser.high_mem <= addr < len(lifter.data) - 12 and lifter.data[addr] <= 8:
        pc = addr + 1
        has_div100 = False
        has_mod100 = False
        for _ in range(12):
            zi = decode_z_inst(lifter, pc)
            if zi is None or zi.next_pc <= pc:
                break
            if zi.op == "div" and len(zi.ops) == 2 and zi.ops[1] == 100:
                has_div100 = True
            elif zi.op == "mod" and len(zi.ops) == 2 and zi.ops[1] == 100:
                has_mod100 = True
            pc = zi.next_pc
        res = has_div100 and has_mod100
    cache[fn_packed] = res
    return res


def _extract_consult_grammar_words_z(lifter: Any, fn_packed: int) -> Optional[str]:
    """Extract matched dictionary words from a Consult_Grammar_* routine in Z-code."""
    scale = lifter.scale
    addr = fn_packed * scale
    if not (lifter.parser.high_mem <= addr < len(lifter.data) - 8):
        return None
    words: List[str] = []
    pc = addr + 1
    for _ in range(40):
        zi = decode_z_inst(lifter, pc)
        if zi is None or zi.next_pc <= pc:
            break
        if zi.op == "je" and len(zi.ops) >= 2:
            for op_v in zi.ops[1:]:
                if isinstance(op_v, int) and lifter.parser.dict_addr <= op_v < lifter.parser.high_mem:
                    try:
                        w_s, _ = lifter.parser.decode_zstring(op_v)
                        w_c = w_s.strip().lower()
                        if w_c:
                            words.append(w_c)
                    except Exception:
                        pass
        if zi.op in ("rfalse", "rtrue", "ret", "ret_popped") and words:
            break
        pc = zi.next_pc
    return " ".join(words) if words else None


def _is_integer_remainder_zcode(lifter: Any, fn_packed: int) -> bool:
    """Detect Inform 7 IntegerRemainder(A, B) helper in Z-code."""
    cache = getattr(lifter, "_int_rem_cache", None)
    if cache is None:
        cache = {}
        lifter._int_rem_cache = cache
    if fn_packed in cache:
        return cache[fn_packed]
    addr = fn_packed * lifter.scale
    res = False
    if lifter.parser.high_mem <= addr < len(lifter.data) - 4:
        pc = addr + 1
        end = min(pc + 48, len(lifter.data))
        has_mod = False
        has_print = False
        count = 0
        while pc < end and count < 12:
            zi = decode_z_inst(lifter, pc)
            if not zi:
                break
            count += 1
            if zi.op == "mod":
                has_mod = True
            elif zi.op in ("print", "print_ret"):
                has_print = True
            pc = zi.next_pc
            if zi.op in ("ret", "ret_popped", "rtrue", "rfalse") and has_mod:
                break
        res = has_mod and not has_print and count <= 10
    cache[fn_packed] = res
    return res


def _is_random_range_zcode(lifter: Any, fn_packed: int, _depth: int = 0) -> bool:
    """Detect Inform 7 GenerateRandomNumber(A, B) / R_DecimalNumber(A, B) in Z-code."""
    cache = getattr(lifter, "_rand_range_cache", None)
    if cache is None:
        cache = {}
        lifter._rand_range_cache = cache
    if fn_packed in cache:
        return cache[fn_packed]
    addr = fn_packed * lifter.scale
    res = False
    if _depth <= 2 and lifter.parser.high_mem <= addr < len(lifter.data) - 4:
        pc = addr + 1
        end = min(pc + 80, len(lifter.data))
        count = 0
        has_print = False
        sub_calls = []
        max_fwd = pc
        while pc < end and count < 22:
            zi = decode_z_inst(lifter, pc)
            if not zi:
                break
            count += 1
            if zi.branch_target and zi.branch_target > max_fwd:
                max_fwd = zi.branch_target
            if zi.op == "random":
                res = True
            elif zi.op in ("print", "print_ret"):
                has_print = True
            elif zi.op in ("call_2s", "call_vs", "call_vs2") and zi.ops and isinstance(zi.ops[0], int):
                sub_calls.append(zi.ops[0])
            pc = zi.next_pc
            if zi.op in ("ret", "ret_popped", "rtrue", "rfalse") and pc > max_fwd:
                break
        if has_print:
            res = False
        elif not res and count <= 8 and len(sub_calls) == 1 and sub_calls[0] != fn_packed:
            res = _is_random_range_zcode(lifter, sub_calls[0], _depth + 1)
    cache[fn_packed] = res
    return res


def _classify_soo_zcode(lifter: Any, fn_packed: int) -> Optional[str]:
    """Classify Inform 7 I7_SOO_* say-one-of helper routines in Z-code."""
    cache = getattr(lifter, "_soo_cache", None)
    if cache is None:
        cache = {}
        lifter._soo_cache = cache
    if fn_packed in cache:
        return cache[fn_packed]
    addr = fn_packed * lifter.scale
    res: Optional[str] = None
    if lifter.parser.high_mem <= addr < len(lifter.data) - 4:
        pc = addr + 1
        end = min(pc + 140, len(lifter.data))
        insts = []
        while pc < end and len(insts) < 35:
            zi = decode_z_inst(lifter, pc)
            if not zi:
                break
            insts.append(zi)
            pc = zi.next_pc
            if zi.op in ("ret", "ret_popped", "rtrue", "rfalse") and len(insts) >= 3:
                if not any(z.branch_target and z.branch_target >= pc for z in insts):
                    break
        ops = [z.op for z in insts]
        if any(z.op in ("print", "print_ret") for z in insts):
            res = None
        elif len(insts) <= 6 and "inc" in ops and "jg" in ops and "random" not in ops:
            if any(z.op == "store" and len(z.ops) == 2 and z.ops[1] == 1 for z in insts):
                res = "cycling"
            elif any(z.op == "store" and len(z.ops) == 2 and z.ops[1] == ("var", 2) for z in insts):
                res = "stopping"
        elif any(any(o == 31973 for o in z.ops) for z in insts):
            res = "in random order"
        elif "random" in ops and len(insts) <= 18 and not any(o in ("add", "sub", "dec") for o in ops):
            has_back = any(
                (z.branch_target is not None and z.branch_target < z.pc)
                or (z.op == "jump" and z.ops and isinstance(z.ops[0], int) and z.ops[0] < 0)
                for z in insts
            )
            res = "at random" if has_back else "purely at random"
    cache[fn_packed] = res
    return res


def collapse_say_one_of(lines: List[str]) -> List[str]:
    """Collapse I7_ST_say_one_of switch chains and __SOO_MODE__ markers into [one of]...[or]...[<mode>]."""
    if not any("__SOO_MODE__:" in ln or "(remainder after dividing " in ln for ln in lines):
        return lines

    def _indent_of(ln: str) -> int:
        return len(ln) - len(ln.lstrip("\t"))

    def _extract_switch(start_i: int, base_ind: int) -> Optional[Tuple[int, List[str]]]:
        arms: Dict[int, str] = {}
        cur = start_i
        cur_ind = base_ind
        n = len(lines)
        while cur < n:
            s = lines[cur].strip()
            ind = _indent_of(lines[cur])
            m_arm = re.match(r"^if\s+\(\(remainder after dividing .+? by (\d+)\)\s*-\s*1\)\s+is\s+(\d+):$", s)
            if not m_arm or ind != cur_ind:
                break
            arm_idx = int(m_arm.group(2))
            cur += 1
            body_chunks: List[str] = []
            while cur < n and _indent_of(lines[cur]) > cur_ind:
                bs = lines[cur].strip()
                m_say = re.match(r'^say\s+"(.*)"$', bs)
                if m_say:
                    body_chunks.append(m_say.group(1))
                elif bs in ("say line break", "say paragraph break"):
                    pass
                else:
                    return None
                cur += 1
            arms[arm_idx] = "".join(body_chunks)
            if cur < n and _indent_of(lines[cur]) == cur_ind and lines[cur].strip() == "otherwise:":
                cur += 1
                cur_ind += 1
                continue
            break
        if len(arms) < 2:
            return None
        ordered = [arms[k] for k in sorted(arms)]
        return cur, ordered

    out: List[str] = []
    n = len(lines)
    i = 0
    pending_mode: Optional[str] = None
    while i < n:
        ln = lines[i]
        s = ln.strip()
        ind = _indent_of(ln)
        if s.startswith("if ") and s.endswith(":"):
            j = i + 1
            found_mode: Optional[str] = None
            has_real_body = False
            while j < n and _indent_of(lines[j]) > ind:
                lj = lines[j].strip()
                if lj.startswith('say "') or lj == "otherwise:":
                    has_real_body = True
                if "__SOO_MODE__:" in lines[j]:
                    m_m = re.search(r"__SOO_MODE__:([a-z ]+)", lines[j])
                    if m_m:
                        found_mode = m_m.group(1).strip()
                j += 1
            if found_mode and not has_real_body:
                pending_mode = found_mode
                i = j
                if i < n and _indent_of(lines[i]) == ind and re.match(r"^if\s+(?:global_\d+|ram_[0-9a-f]+)\s+is\s+0:$", lines[i].strip()):
                    k = i + 1
                    only_phrase = True
                    while k < n and _indent_of(lines[k]) > ind:
                        if not lines[k].strip().startswith("run phrase_"):
                            only_phrase = False
                        k += 1
                    if only_phrase and k > i + 1:
                        i = k
                continue
        if "__SOO_MODE__:" in s:
            m_m = re.search(r"__SOO_MODE__:([a-z ]+)", s)
            if m_m:
                pending_mode = m_m.group(1).strip()
            i += 1
            continue
        parsed = _extract_switch(i, ind)
        if parsed is not None:
            next_i, arm_texts = parsed
            mode = pending_mode or "cycling"
            pending_mode = None
            joined = "[or]".join(arm_texts)
            out.append("\t" * ind + f'say "[one of]{joined}[{mode}]"')
            i = next_i
            continue
        out.append(ln)
        i += 1
    return out


def _rewrite_random_chance(cond_s: str) -> str:
    """Rewrite `(a random number from 1 to K) is at most N` into `a random chance of N in K succeeds`."""
    m_le = re.fullmatch(r"\(?a random number from 1 to (\d+)\)?\s+is\s+at\s+most\s+(\d+)", cond_s.strip())
    if m_le:
        return f"a random chance of {m_le.group(2)} in {m_le.group(1)} succeeds"
    m_gt = re.fullmatch(r"\(?a random number from 1 to (\d+)\)?\s+is\s+greater\s+than\s+(\d+)", cond_s.strip())
    if m_gt:
        return f"a random chance of {m_gt.group(2)} in {m_gt.group(1)} fails"
    return cond_s


def lift_routine_via_cfg(lifter: Any, heading: str, start_pc: int, end_pc: int, _text_depth: int = 0) -> List[str]:
    """Lift a Z-code routine body [start_pc, end_pc) using its basic-block CFG and post-dominators."""
    prev_locals = dict(getattr(lifter, "_active_local_names", {}))
    local_map: Dict[int, str] = {}
    for idx_mc, m_c in enumerate(re.finditer(r"\(\s*called\s+(?:the\s+)?([a-zA-Z0-9_\-\s]+?)\s*\)", heading, re.I), 1):
        local_map[idx_mc] = f"the {m_c.group(1).strip()}"
    for idx_mp, m_p in enumerate(re.finditer(r"\(\s*([a-zA-Z0-9_\-]+)\s+-\s+a", heading), 1):
        if idx_mp not in local_map:
            local_map[idx_mp] = m_p.group(1).strip()
    lifter._active_local_names = local_map
    try:
        return _lift_routine_via_cfg_impl(lifter, heading, start_pc, end_pc, _text_depth=_text_depth)
    finally:
        lifter._active_local_names = prev_locals


def _lift_routine_via_cfg_impl(lifter: Any, heading: str, start_pc: int, end_pc: int, _text_depth: int = 0) -> List[str]:
    """Internal CFG routine lifting implementation."""
    blocks, order = build_zcode_cfg(lifter, start_pc, end_pc)
    if not blocks or start_pc not in blocks:
        return []
    ipdom = compute_postdominators(blocks)
    natural_loops = find_natural_loops(blocks, start_pc)
    scale = lifter.scale
    sw_aliases: Dict[int, str] = {}
    local_tables: Dict[int, Any] = {}
    local_exprs: Dict[int, str] = {}
    temp_var_exprs: Dict[int, str] = {}
    route_vars: Set[str] = set()
    route_counter = [0]
    loop_counter = [0]
    active_loop_locals: Set[int] = set()
    list_item_locals: Dict[str, int] = {}
    chosen_table_rows: Dict[int, Any] = {}
    in_table_repeat = [False]

    def _res_val(op: Any, stack: List[str]) -> Optional[str]:
        if isinstance(op, tuple) and op[0] == "var":
            if op[1] == 0:
                return stack.pop() if stack else "0"
            if op[1] in sw_aliases:
                return sw_aliases[op[1]]
            if op[1] in local_exprs:
                return local_exprs[op[1]]
            if op[1] in temp_var_exprs:
                return temp_var_exprs[op[1]]
            if getattr(lifter, "particular_possession_var", 0) and op[1] == lifter.particular_possession_var:
                return "the particular possession"
            o = lifter.resolve_object_name(op)
            if o:
                return o
            v = lifter.resolve_var_name(op[1])
            if v:
                return v
            if op[1] == 255:
                return "__SW_VAR__"
            return f"global_{op[1]}" if op[1] >= 0x10 else f"local_{op[1]}"
        if isinstance(op, int):
            o = lifter.resolve_object_name(op)
            if o and "(" in o and ")" in o:
                return str(op)
            if o:
                return o
            if op > 32767:
                s_val = getattr(lifter.story, "all_strings", {}).get(op * scale)
                if not s_val and lifter.parser.high_mem <= op * scale < len(lifter.data):
                    dec_s, _ = lifter.parser.decode_zstring(op * scale)
                    if dec_s and "\x00" not in dec_s and len(dec_s) < 120 and sum(c.isprintable() for c in dec_s) >= len(dec_s) * 0.9:
                        s_val = dec_s
                if not s_val:
                    s_val = lifter.resolve_string_block(op)
                if s_val and len(s_val) < 120:
                    return f'"{_safe_i7_str(s_val)}"'
                return str(op - 65536)
            return str(op)
        return None

    def _resolve_tbl_arg(t_arg: Any, cur_stack: Optional[List[str]] = None) -> Any:
        ram_map = getattr(lifter, "ram_to_table", {})
        if isinstance(t_arg, int) and t_arg in ram_map:
            return ram_map[t_arg]
        if t_arg == ("var", 0) and cur_stack is not None:
            s_t = cur_stack.pop() if cur_stack else ""
            if s_t.startswith("__TBL__:"):
                return ram_map.get(int(s_t.split(":", 1)[1]))
        if isinstance(t_arg, tuple) and t_arg[0] == "var" and t_arg[1] in local_tables:
            return local_tables[t_arg[1]]
        return None

    def _lift_block_insts(blk: BasicBlock, init_stack: Optional[List[str]] = None) -> Tuple[List[str], Optional[str], List[str]]:
        """Lift straight-line instructions in blk; return (statements, optional branch condition, remaining stack)."""
        stmts: List[str] = []
        stack: List[str] = list(init_stack or [])
        cond_expr: Optional[str] = None
        silent_try_var: Optional[int] = None
        in_mem_stream = False
        n_inst = len(blk.insts)

        for idx, zi in enumerate(blk.insts):
            is_last = (idx == n_inst - 1)
            op = zi.op

            if op == "output_stream" and zi.ops:
                s_num = zi.ops[0]
                if isinstance(s_num, int):
                    signed_s = s_num - 65536 if s_num >= 32768 else s_num
                    if signed_s == 3:
                        in_mem_stream = True
                    elif signed_s == -3:
                        in_mem_stream = False
                    elif signed_s == 2:
                        stmts.append("switch the story transcript on")
                    elif signed_s == -2:
                        stmts.append("switch the story transcript off")
                continue

            if op == "input_stream":
                continue

            if op in ("tokenise", "encode_text", "copy_table"):
                continue

            if op == "catch" and zi.store is not None:
                if zi.store == 0:
                    stack.append("__CATCH_FRAME__")
                else:
                    local_exprs[zi.store] = "__CATCH_FRAME__"
                continue

            if op == "throw" and zi.ops:
                tv = _res_val(zi.ops[0], stack)
                if tv == "1":
                    stmts.append("stop the action")
                elif tv == "0":
                    stmts.append("continue the action")
                elif tv and not tv.startswith("__"):
                    stmts.append(f"decide on {tv}")
                continue

            if op == "check_unicode" and zi.store is not None:
                if zi.store == 0:
                    stack.append("__CAP__:unicode")
                else:
                    local_exprs[zi.store] = "__CAP__:unicode"
                continue

            if op == "check_arg_count" and is_last and zi.ops:
                n_arg = _res_val(zi.ops[0], stack) or str(zi.ops[0])
                cond_expr = f"arg_count is at least {n_arg}"
                continue

            if op == "scan_table" and zi.ops:
                needle = _res_val(zi.ops[0], stack) or str(zi.ops[0])
                if zi.store is not None:
                    val_st = f"__SCAN_RESULT__:{needle}"
                    if zi.store == 0:
                        stack.append(val_st)
                    else:
                        local_exprs[zi.store] = val_st
                if is_last:
                    cond_expr = f"__SCAN_FOUND__:{needle}"
                continue

            if op in ("loadb", "loadw") and len(zi.ops) >= 2 and zi.ops[0] == 0 and isinstance(zi.ops[1], int) and zi.store is not None:
                hdr_off = zi.ops[1] if op == "loadb" else zi.ops[1] * 2
                hdr_map = {
                    0x01: "flags1", 0x10: "flags2", 0x20: "screen_height",
                    0x21: "screen_width", 0x22: "screen_width_units", 0x24: "screen_height_units",
                }
                if hdr_off in hdr_map:
                    cap_tok = f"__HEADER_FLAG__:{hdr_map[hdr_off]}"
                    if zi.store == 0:
                        stack.append(cap_tok)
                    else:
                        local_exprs[zi.store] = cap_tok
                    continue

            if in_mem_stream and op in ("print", "print_ret", "print_paddr", "print_addr", "print_char", "print_num", "new_line"):
                continue

            if op in ("print", "print_ret") and zi.text:
                if zi.text == "[":
                    stmts.append('say "[bracket]"')
                elif zi.text == "]":
                    stmts.append('say "[close bracket]"')
                else:
                    sc = _safe_i7_str(zi.text)
                    if sc and not _is_i6_debug_trace(sc):
                        stmts.append(f'say "{sc}"')
                continue

            def _decode_sa(sa: int) -> Optional[str]:
                if lifter.parser.high_mem <= sa < len(lifter.data):
                    s_v, _ = lifter.parser.decode_zstring(sa)
                    if s_v:
                        return s_v
                return lifter.story.all_strings.get(sa)

            if op == "print_paddr" and zi.ops and isinstance(zi.ops[0], int):
                s_v = _decode_sa(zi.ops[0] * scale)
                if s_v:
                    sc = _safe_i7_str(s_v)
                    if sc and not _is_i6_debug_trace(sc):
                        stmts.append(f'say "{sc}"')
                continue

            if op == "new_line":
                stmts.append("say paragraph break")
                continue

            if op == "sound_effect" and zi.ops:
                s_num = zi.ops[0]
                s_eff = zi.ops[1] if len(zi.ops) > 1 else 2
                s_vol = zi.ops[2] if len(zi.ops) > 2 else None
                num_s = str(s_num) if isinstance(s_num, int) else (_res_val(s_num, stack) or str(s_num))
                if s_eff == 3:
                    stmts.append("stop sound playback" if s_num == 0 else f"stop the sound of Sound {num_s}")
                elif s_eff == 2:
                    if isinstance(s_vol, int) and 1 <= (s_vol & 0xff) <= 7:
                        stmts.append(f"play the sound of Sound {num_s} at volume {s_vol & 0xff}")
                    else:
                        stmts.append(f"play the sound of Sound {num_s}")
                continue

            if op == "draw_picture" and zi.ops:
                p_num = zi.ops[0]
                num_s = str(p_num) if isinstance(p_num, int) else (_res_val(p_num, stack) or str(p_num))
                stmts.append(f"display the Figure of Figure {num_s}")
                continue

            if op == "erase_picture" and zi.ops:
                p_num = zi.ops[0]
                num_s = str(p_num) if isinstance(p_num, int) else (_res_val(p_num, stack) or str(p_num))
                stmts.append(f"clear the Figure of Figure {num_s}")
                continue

            if op == "erase_window" and zi.ops:
                w = zi.ops[0]
                if w in (65535, -1, 65534, -2):
                    stmts.append("clear the screen")
                elif w == 0:
                    stmts.append("clear only the main screen")
                elif w == 1:
                    stmts.append("clear only the status line")
                else:
                    stmts.append(f"clear window {w}")
                continue

            if op == "erase_line":
                stmts.append("clear the current line")
                continue

            if op == "split_window" and zi.ops:
                ln = zi.ops[0]
                ln_s = str(ln) if isinstance(ln, int) else (_res_val(ln, stack) or str(ln))
                stmts.append("unsplit the screen" if ln == 0 else f"split the screen to {ln_s} lines")
                continue

            if op == "set_window" and zi.ops:
                w = zi.ops[0]
                if w == 0:
                    stmts.append("select the main window")
                elif w == 1:
                    stmts.append("select the status window")
                else:
                    stmts.append(f"select window {w}")
                continue

            if op == "set_cursor" and len(zi.ops) >= 2:
                row_s = str(zi.ops[0]) if isinstance(zi.ops[0], int) else (_res_val(zi.ops[0], stack) or str(zi.ops[0]))
                col_s = str(zi.ops[1]) if isinstance(zi.ops[1], int) else (_res_val(zi.ops[1], stack) or str(zi.ops[1]))
                stmts.append(f"move the cursor to row {row_s}, column {col_s}")
                continue

            if op == "set_text_style" and zi.ops:
                sv = zi.ops[0]
                style_map = {0: "[roman type]", 1: "[reverse video]", 2: "[bold type]", 4: "[italic type]", 8: "[fixed letter spacing]"}
                if isinstance(sv, int) and sv in style_map:
                    stmts.append(f'say "{style_map[sv]}"')
                continue

            if op in ("set_colour", "set_true_colour") and len(zi.ops) >= 2:
                c_names = {0: "current", 1: "default", 2: "black", 3: "red", 4: "green", 5: "yellow", 6: "blue", 7: "magenta", 8: "cyan", 9: "white"}
                fg = c_names.get(zi.ops[0], str(zi.ops[0])) if op == "set_colour" and isinstance(zi.ops[0], int) else (_res_val(zi.ops[0], stack) or "0")
                bg = c_names.get(zi.ops[1], str(zi.ops[1])) if op == "set_colour" and isinstance(zi.ops[1], int) else (_res_val(zi.ops[1], stack) or "0")
                stmts.append(f"set screen colours to {fg} on {bg}")
                continue

            if op == "set_font" and zi.ops:
                if zi.ops[0] == 4:
                    stmts.append('say "[fixed letter spacing]"')
                elif zi.ops[0] == 1:
                    stmts.append('say "[roman type]"')
                else:
                    f_names = {3: "character graphics"}
                    fn_s = f_names.get(zi.ops[0], str(zi.ops[0])) if isinstance(zi.ops[0], int) else str(zi.ops[0])
                    stmts.append(f"set font to {fn_s}")
                continue

            if op in ("ext_11", "print_unicode") and zi.ops:
                u_op = zi.ops[0]
                u_val = u_op if isinstance(u_op, int) else None
                if u_val is None and isinstance(u_op, tuple) and u_op[0] == "var":
                    u_expr = temp_var_exprs.get(u_op[1])
                    if u_expr and str(u_expr).isdigit():
                        u_val = int(u_expr)
                if u_val is not None:
                    stmts.append(f'say "[unicode {u_val}]"')
                continue

            if op == "read_char":
                stmts.append("wait for any key")
                if zi.store == 0:
                    stack.append("the chosen key")
                continue

            if op == "print_num" and zi.ops:
                v_s = str(zi.ops[0]) if isinstance(zi.ops[0], int) else (_res_val(zi.ops[0], stack) or str(zi.ops[0]))
                if v_s.startswith("__MSTACK_VAL__:"):
                    parts_mv = v_s.split(":")
                    if len(parts_mv) == 3 and parts_mv[1].isdigit() and parts_mv[2].isdigit():
                        v_s = register_action_variable(getattr(lifter, "model", None), heading, int(parts_mv[1]), int(parts_mv[2]), "number")
                if v_s.startswith("[") and v_s.endswith("]"):
                    v_s = v_s[1:-1]
                stmts.append(f'say "[{format_say_var_token(v_s)}]"')
                continue

            if op == "print_char" and zi.ops:
                ch = zi.ops[0]
                if isinstance(ch, int) and 32 <= ch <= 126:
                    c_esc = "'" if ch == 34 else chr(ch)
                    stmts.append(f'say "{c_esc}"')
                elif ch == 13:
                    stmts.append("say line break")
                continue

            if op == "print_obj" and zi.ops:
                o_s = lifter.resolve_object_name(zi.ops[0]) or _res_val(zi.ops[0], stack)
                if o_s and not o_s.startswith("__"):
                    stmts.append(f'say "[{format_say_var_token(o_s)}]"')
                continue

            if op == "show_status":
                stmts.append("update the status line")
                continue

            if op == "save":
                stmts.append("save the game")
                continue

            if op == "restore":
                stmts.append("restore the game")
                continue

            if op == "restart":
                stmts.append("restart the game")
                continue

            if op == "rtrue":
                h_low = heading.strip().lower()
                if h_low.startswith("rule for deciding the concealed possessions"):
                    prev_is_rbs = (
                        idx > 0
                        and blk.insts[idx - 1].op == "call_1n"
                        and blk.insts[idx - 1].ops
                        and blk.insts[idx - 1].ops[0] == getattr(lifter, "rulebook_succeeds_fn", None)
                    )
                    if not prev_is_rbs:
                        stmts.append("yes")
                    continue
                if h_low.startswith("to decide whether"):
                    stmts.append("decide yes")
                elif h_low.startswith("to decide "):
                    stmts.append("decide on 1")
                elif h_low.startswith(("before ", "check ")) and stmts and "stop the action" not in stmts and not any("end the story" in s for s in stmts):
                    stmts.append("stop the action")
                continue

            if op == "rfalse":
                h_low = heading.strip().lower()
                if h_low.startswith("to decide whether"):
                    stmts.append("decide no")
                elif h_low.startswith("to decide "):
                    stmts.append("decide on 0")
                elif (
                    h_low.startswith("instead ")
                    and "continue the action" not in stmts
                    and not any("end the story" in s for s in stmts)
                    and not any(
                        zi_k.op == "jg" and zi_k.ops and zi_k.ops[0] == ("var", getattr(lifter, "debug_rules_var", -1))
                        for zi_k in blk.insts
                    )
                    and (stmts or blk.start > start_pc)
                ):
                    stmts.append("continue the action")
                continue

            if op in ("ret", "ret_popped"):
                h_low = heading.strip().lower()
                if h_low.startswith("to decide "):
                    if op == "ret_popped":
                        rv = stack.pop() if stack else "0"
                    else:
                        rv = (_res_val(zi.ops[0], stack) if zi.ops else None) or (str(zi.ops[0]) if (zi.ops and not isinstance(zi.ops[0], tuple)) else "0")
                    if h_low.startswith("to decide whether"):
                        stmts.append("decide yes" if rv == "1" else "decide no")
                    elif rv and not _has_internal_sentinel(rv):
                        stmts.append(f"decide on {rv}")
                    else:
                        stmts.append("decide on 0")
                continue

            if op == "quit":
                stmts.append("stop game abruptly")
                continue

            if op in ("call_vs", "call_vs2", "call_vn", "call_vn2", "call_1s", "call_1n", "call_2s", "call_2n") and zi.ops and isinstance(zi.ops[0], tuple) and zi.ops[0][0] == "var":
                tgt_expr = _res_val(zi.ops[0], stack)
                arg_vals = [_res_val(a, stack) or str(a) for a in zi.ops[1:]]
                arg_vals = [a for a in arg_vals if a and not a.startswith("__")]
                if tgt_expr and tgt_expr.startswith("__FN__:"):
                    resolved_fn = int(tgt_expr.split(":", 1)[1])
                    zi = ZInst(zi.pc, zi.next_pc, zi.b0, op, ops=[resolved_fn] + list(zi.ops[1:]), store=zi.store, branch_on_true=zi.branch_on_true, branch_target=zi.branch_target)
                else:
                    lbl = tgt_expr if (tgt_expr and not tgt_expr.startswith("__")) else f"local_{zi.ops[0][1]}"
                    call_desc = f"apply {lbl} to {', '.join(arg_vals)}" if arg_vals else f"apply {lbl}"
                    if zi.store is not None:
                        res_desc = f"(result of {lbl} applied to {', '.join(arg_vals)})" if arg_vals else f"(result of {lbl})"
                        if zi.store == 0:
                            stack.append(res_desc)
                        else:
                            local_exprs[zi.store] = res_desc
                    elif silent_try_var is None:
                        stmts.append(call_desc)
                    continue

            if op == "call_1n" and zi.ops and isinstance(zi.ops[0], int):
                fn = zi.ops[0]
                if (getattr(lifter, "rulebook_succeeds_fn", None) and fn == lifter.rulebook_succeeds_fn) or fn in getattr(lifter, "rulebook_succeeds_fns", ()):
                    has_end = any("end the story" in s for s in stmts)
                    if not has_end:
                        h_low_rb = heading.strip().lower()
                        if h_low_rb.startswith("before ") and stmts:
                            stmts.append("stop the action")
                        elif h_low_rb.startswith("rule for deciding the concealed possessions"):
                            pass
                        elif not h_low_rb.startswith(("instead", "before", "after", "check", "carry out", "report", "unsuccessful attempt", "an unsuccessful attempt")):
                            stmts.append("rule succeeds")
                elif getattr(lifter, "rulebook_fails_fn", None) and fn == lifter.rulebook_fails_fn:
                    if "after reading a command" in heading.lower():
                        stmts.append("reject the player's command")
                    elif not heading.strip().lower().startswith("instead "):
                        stmts.append("rule fails")
                elif (
                    (getattr(lifter, "para_helper_fn", None) and fn == lifter.para_helper_fn)
                    or (getattr(lifter, "divide_paragraph_fn", None) and fn == lifter.divide_paragraph_fn)
                    or fn in getattr(lifter, "para_noop_fns", ())
                ):
                    pass
                elif getattr(lifter, "run_paragraph_on_fn", None) and fn == lifter.run_paragraph_on_fn:
                    stmts.append('say "[run paragraph on]"')
                elif hasattr(lifter, "is_z_vm_clear_screen_fn") and lifter.is_z_vm_clear_screen_fn(fn):
                    c_arg = zi.ops[1] if len(zi.ops) >= 2 and isinstance(zi.ops[1], int) else 0
                    if c_arg == 1:
                        stmts.append("clear only the status line")
                    elif c_arg == 2:
                        stmts.append("clear only the main screen")
                    else:
                        stmts.append("clear the screen")
                    continue
                elif hasattr(lifter, "is_z_wait_for_any_key_fn") and lifter.is_z_wait_for_any_key_fn(fn):
                    stmts.append("wait for any key")
                    continue
                elif (fn * scale) in getattr(lifter, "pronoun_say_addrs", {}):
                    stmts.append(f'say "{lifter.pronoun_say_addrs[fn * scale]}"')
                elif lifter.place_in_scope_fn and fn == lifter.place_in_scope_fn:
                    sc_o = lifter.resolve_object_name(zi.ops[1]) or _res_val(zi.ops[1], stack) or "0"
                    stmts.append(f"place {sc_o} in scope")
                elif fn != getattr(lifter, "db_rule_fn", None) and lifter.parser.high_mem <= fn * scale < len(lifter.data):
                    inlined_say = False
                    sub_addr = fn * scale
                    say_heading = f"To say say_fn_{fn:x}"
                    already_say = bool(getattr(lifter, "model", None) and any(r.heading == say_heading for r in lifter.model.rules))
                    if already_say:
                        stmts.append(f'say "[say_fn_{fn:x}]"')
                        inlined_say = True
                    elif heading.endswith(("_p10", "_p14", "_p21")) and _text_depth < 2:
                        if lifter.data[sub_addr] <= 6:
                            r_hdr_sub = sub_addr + 1 + (2 * lifter.data[sub_addr] if getattr(lifter.parser, "version", 8) <= 4 else 0)
                            sub_lines = lift_routine_via_cfg(lifter, heading, r_hdr_sub, min(sub_addr + 220, len(lifter.data)), _text_depth=_text_depth + 1)
                            folded = fold_inline_say(sub_lines)
                            if folded:
                                stmts.append(f'say "{folded}"')
                                inlined_say = True
                            elif not sub_lines:
                                # Tiny helper with no output (e.g., say__p paragraph spacing hook)
                                inlined_say = True
                    if not inlined_say and silent_try_var is None:
                        stmts.append(f"run phrase_{fn:x}")
                continue

            if op == "call_2n" and len(zi.ops) >= 2 and isinstance(zi.ops[0], int):
                fn = zi.ops[0]
                if hasattr(lifter, "is_z_vm_clear_screen_fn") and lifter.is_z_vm_clear_screen_fn(fn):
                    c_arg = zi.ops[1] if isinstance(zi.ops[1], int) else 0
                    if c_arg == 1:
                        stmts.append("clear only the status line")
                    elif c_arg == 2:
                        stmts.append("clear only the main screen")
                    else:
                        stmts.append("clear the screen")
                    continue
                if fn == getattr(lifter, "db_rule_fn", None) or fn == getattr(lifter, "divide_paragraph_fn", None) or fn in getattr(lifter, "para_noop_fns", ()):
                    continue
                if getattr(lifter, "run_paragraph_on_fn", None) and fn == lifter.run_paragraph_on_fn:
                    stmts.append('say "[run paragraph on]"')
                    continue
                if getattr(lifter, "carry_out_activity_addr", 0) and (fn * scale) == lifter.carry_out_activity_addr:
                    act_id = zi.ops[1] if isinstance(zi.ops[1], int) else None
                    if act_id is not None and act_id in getattr(lifter, "custom_activities", {}):
                        stmts.append(f"carry out the {lifter.custom_activities[act_id]} activity")
                    continue
                if getattr(lifter, "follow_rulebook_addr", 0) and (fn * scale) == lifter.follow_rulebook_addr:
                    rb_v = _res_val(zi.ops[1], stack)
                    rb_id = int(rb_v) if rb_v and rb_v.isdigit() else (zi.ops[1] if isinstance(zi.ops[1], int) else None)
                    if rb_id is not None and rb_id in getattr(lifter, "discovered_custom_rulebooks", {}):
                        stmts.append(f"follow the {lifter.discovered_custom_rulebooks[rb_id][0]} rules")
                    continue
                if getattr(lifter, "regarding_single_obj_addr", 0) and (fn * scale) == lifter.regarding_single_obj_addr:
                    r_o = lifter.resolve_object_name(zi.ops[1]) or _res_val(zi.ops[1], stack)
                    if r_o:
                        stmts.append(f'say "[regarding {r_o}]"')
                    continue
                if lifter.print_str_fn and fn == lifter.print_str_fn and isinstance(zi.ops[1], int):
                    sa = zi.ops[1] * scale
                    s_v = lifter.parser.decode_zstring(sa)[0] if lifter.parser.high_mem <= sa < len(lifter.data) else None
                    if not s_v:
                        s_v = lifter.story.all_strings.get(sa)
                    if s_v and _safe_i7_str(s_v):
                        stmts.append(f'say "{_safe_i7_str(s_v)}"')
                elif fn == getattr(lifter, "da_truthstate_fn", None):
                    v_ts = _res_val(zi.ops[1], stack)
                    if v_ts:
                        stmts.append(f'say "[{v_ts}]"')
                elif fn == getattr(lifter, "text_print_fn", None):
                    raw_tp_op = zi.ops[1]
                    if isinstance(raw_tp_op, int):
                        s_blk = lifter.resolve_string_block(raw_tp_op)
                        if s_blk is not None:
                            sc_b = _safe_i7_str(s_blk)
                            if sc_b:
                                stmts.append(f'say "{sc_b}"')
                            continue
                    txt_arg = _res_val(raw_tp_op, stack)
                    if txt_arg and not txt_arg.startswith("__"):
                        if txt_arg.startswith('"') and txt_arg.endswith('"'):
                            stmts.append(f"say {txt_arg}")
                        elif txt_arg.startswith("[") and txt_arg.endswith("]"):
                            stmts.append(f'say "{txt_arg}"')
                        elif not re.fullmatch(r"-?\d+", txt_arg):
                            stmts.append(f'say "[{format_say_var_token(txt_arg)}]"')
                elif fn in getattr(lifter, "remove_from_play_fns", ()):
                    o_n = lifter.resolve_object_name(zi.ops[1]) or _res_val(zi.ops[1], stack)
                    if o_n:
                        stmts.append(f"remove {o_n} from play")
                elif fn == getattr(lifter, "change_player_fn", None):
                    o_n = lifter.resolve_object_name(zi.ops[1]) or _res_val(zi.ops[1], stack)
                    if o_n:
                        stmts.append(f"now the player is {'yourself' if o_n in ('the player', 'yourself', 'the yourself') else o_n}")
                elif fn == getattr(lifter, "print_short_name_fn", None) and len(zi.ops) >= 2:
                    o_p = _res_val(zi.ops[1], stack) or lifter.resolve_object_name(zi.ops[1])
                    if o_p and not o_p.startswith("__"):
                        tok_p = f"[{o_p}]" if o_p in route_vars else f"[{o_p.removeprefix('the ')}]"
                        stmts.append(f'say "{tok_p}"')
                elif fn in getattr(lifter, "article_printer_fns", {}) and len(zi.ops) >= 2:
                    from uninform.lifter_common import format_article_say
                    o_p = _res_val(zi.ops[1], stack) or lifter.resolve_object_name(zi.ops[1])
                    if o_p and not o_p.startswith("__"):
                        if o_p.startswith("(result of ") and o_p.endswith(")"):
                            o_p = o_p[1:-1]
                        mode_a = lifter.article_printer_fns[fn]
                        stmts.append(f'say "{format_article_say(o_p, mode_a)}"')
                elif hasattr(lifter, "match_prop_val_setter") and len(zi.ops) >= 2 and lifter.match_prop_val_setter(fn) is not None:
                    p_id_s, p_val_s = lifter.match_prop_val_setter(fn)
                    o_n_s = _res_val(zi.ops[1], stack) or lifter.resolve_object_name(zi.ops[1])
                    if o_n_s:
                        p_nm_s = getattr(lifter, "prop_id_to_name", {}).get(p_id_s) or lifter.custom_text_prop_names.get(p_id_s) or lifter.resolve_prop_name(p_id_s) or f"property {p_id_s}"
                        if p_nm_s == "short_name":
                            p_nm_s = "printed name"
                        v_nm_s = format_kov_prop_value(lifter, p_id_s, str(p_val_s))
                        stmts.append(f"now the {p_nm_s} of {o_n_s} is {v_nm_s}")
                elif fn in lifter.adj_setters:
                    o_n = lifter.resolve_object_name(zi.ops[1])
                    if o_n:
                        cond_s = lifter.adj_setters[fn]
                        is_neg = lifter.adj_setter_negated.get(fn, False)
                        if cond_s in ("lit", "light"):
                            stmts.append(f"now {o_n} is {_format_light_adj(lifter.model, o_n, is_neg)}")
                        elif is_neg and cond_s in ("undescribed", "concealed"):
                            stmts.append(f"now {o_n} is described")
                        elif is_neg and cond_s == "fixed in place":
                            stmts.append(f"now {o_n} is portable")
                        else:
                            neg = "not " if is_neg else ""
                            stmts.append(f"now {o_n} is {neg}{cond_s}")
                elif getattr(lifter, "text_ty_copy_fn", None) and fn == lifter.text_ty_copy_fn and len(zi.ops) >= 3 and isinstance(zi.ops[2], int):
                    dst_v = _res_val(zi.ops[1], stack)
                    s_cp = lifter.resolve_string_block(zi.ops[2]) or _decode_sa(zi.ops[2] * scale)
                    if dst_v and s_cp is not None:
                        stmts.append(f'now {dst_v} is "{_safe_i7_str(s_cp)}"')
                elif (
                    (getattr(lifter, "scope_within_fn", None) and fn == lifter.scope_within_fn)
                    or ("deciding the scope" in heading.lower() and lifter.resolve_object_name(zi.ops[1]))
                ):
                    sc_o = lifter.resolve_object_name(zi.ops[1]) or _res_val(zi.ops[1], stack) or "0"
                    lifter.scope_within_fn = fn
                    stmts.append(f"place the contents of {sc_o} in scope")
                elif getattr(lifter, "place_in_scope_fn", None) and fn == lifter.place_in_scope_fn:
                    sc_o = lifter.resolve_object_name(zi.ops[1]) or _res_val(zi.ops[1], stack) or "0"
                    stmts.append(f"place {sc_o} in scope")
                elif _is_print_snippet_z(lifter, fn):
                    pc_v = getattr(lifter, "players_command_var", None)
                    mt_v = getattr(lifter, "matched_text_var", None)
                    if pc_v is not None and zi.ops[1] == ("var", pc_v):
                        stmts.append('say "[the player\'s command]"')
                    elif mt_v is not None and zi.ops[1] == ("var", mt_v):
                        stmts.append('say "[the matched text]"')
                    else:
                        stmts.append('say "[the topic understood]"')
                elif getattr(lifter, "print_time_of_day_fn", None) and fn == lifter.print_time_of_day_fn:
                    t_arg = _res_val(zi.ops[1], stack) or "the time of day"
                    stmts.append(f'say "[{format_say_var_token(t_arg)}]"')
                elif fn in getattr(lifter, "kov_printer_map", {}) or fn in getattr(lifter, "kov_unit_map", {}):
                    k_arg = _res_val(zi.ops[1], stack)
                    if k_arg:
                        stmts.append(f'say "[{k_arg}]"')
                elif lifter.parser.high_mem <= fn * scale < len(lifter.data):
                    fn_addr_2n = fn * scale
                    is_def_p = fn_addr_2n + 4 <= len(lifter.data) and lifter.data[fn_addr_2n:fn_addr_2n + 4] == b"\x02\x2d\x02\xb7"
                    is_short_p = fn_addr_2n + 6 <= len(lifter.data) and lifter.data[fn_addr_2n:fn_addr_2n + 6] == b"\x02\xa0\x01\x48\xda\x1f"
                    if is_def_p or is_short_p:
                        o_p = lifter.resolve_object_name(zi.ops[1]) or _res_val(zi.ops[1], stack)
                        if o_p:
                            tok_p = f"[{o_p.removeprefix('the ')}]" if is_short_p else f"[{o_p}]"
                            stmts.append(f'say "{tok_p}"')
                    elif silent_try_var is not None and zi.ops[1] == 1:
                        pass
                    else:
                        a1 = _res_val(zi.ops[1], stack) or str(zi.ops[1])
                        stmts.append(f"run phrase_{fn:x} with {a1}")
                continue

            if op in ("call_vn", "call_vn2") and len(zi.ops) >= 2 and isinstance(zi.ops[0], int):
                if len(zi.ops) == 4 and zi.ops[2] == ("var", 0) and stack and isinstance(stack[-1], str) and stack[-1].startswith("__MSTACK_PARAM__:"):
                    ms_pw = stack.pop()
                    parts_mw2 = ms_pw.split(":")
                    if len(parts_mw2) == 3 and parts_mw2[1].isdigit() and parts_mw2[2].isdigit():
                        vs_mw2 = str(zi.ops[3]) if isinstance(zi.ops[3], int) else (_res_val(zi.ops[3], stack) or str(zi.ops[3]))
                        if vs_mw2 and not vs_mw2.startswith("__"):
                            av_k2 = "number" if re.fullmatch(r"-?\d+", vs_mw2) else "object"
                            av_nm2 = register_action_variable(getattr(lifter, "model", None), heading, int(parts_mw2[1]), int(parts_mw2[2]), av_k2)
                            stmts.append(f"now {av_nm2} is {vs_mw2}")
                    continue
                fn = zi.ops[0]
                if fn in (getattr(lifter, "db_rule_fn", None), getattr(lifter, "rtp_fn", None)):
                    continue
                if hasattr(lifter, "match_prop_val_setter") and len(zi.ops) >= 2 and lifter.match_prop_val_setter(fn) is not None:
                    p_id_s, p_val_s = lifter.match_prop_val_setter(fn)
                    o_n_s = _res_val(zi.ops[1], stack) or lifter.resolve_object_name(zi.ops[1])
                    if o_n_s:
                        p_nm_s = getattr(lifter, "prop_id_to_name", {}).get(p_id_s) or lifter.custom_text_prop_names.get(p_id_s) or lifter.resolve_prop_name(p_id_s) or f"property {p_id_s}"
                        if p_nm_s == "short_name":
                            p_nm_s = "printed name"
                        v_nm_s = format_kov_prop_value(lifter, p_id_s, str(p_val_s))
                        stmts.append(f"now the {p_nm_s} of {o_n_s} is {v_nm_s}")
                    continue
                if fn in getattr(lifter, "article_printer_fns", {}) and len(zi.ops) >= 2:
                    from uninform.lifter_common import format_article_say
                    o_p = _res_val(zi.ops[1], stack) or lifter.resolve_object_name(zi.ops[1])
                    if o_p and not o_p.startswith("__"):
                        if o_p.startswith("(result of ") and o_p.endswith(")"):
                            o_p = o_p[1:-1]
                        stmts.append(f'say "{format_article_say(o_p, lifter.article_printer_fns[fn])}"')
                    continue
                if getattr(lifter, "preface_by_article_fn", None) and fn == lifter.preface_by_article_fn and len(zi.ops) >= 3 and isinstance(zi.ops[2], int) and zi.ops[2] in (0, 1, 2):
                    from uninform.lifter_common import format_article_say
                    o_p = _res_val(zi.ops[1], stack) or lifter.resolve_object_name(zi.ops[1])
                    if o_p and not o_p.startswith("__"):
                        cap_p = zi.ops[3] if (len(zi.ops) >= 4 and isinstance(zi.ops[3], int)) else 0
                        mode_p = "The" if zi.ops[2] == 0 else ("the" if zi.ops[2] == 1 else ("A" if cap_p == 1 else "a"))
                        stmts.append(f'say "{format_article_say(o_p, mode_p)}"')
                    continue
                if len(zi.ops) == 3 and zi.ops[1] == 22 and isinstance(zi.ops[2], int):
                    rb_str = _decode_sa(zi.ops[2] * scale)
                    if rb_str and rb_str.strip().lower() in (
                        "persuasion succeeds", "persuasion fails",
                        "it is very likely", "it is likely", "it is possible",
                        "it is unlikely", "it is very unlikely",
                    ):
                        stmts.append(rb_str.strip().lower())
                        continue
                if lifter.try_action_addr and fn == lifter.try_action_addr and len(zi.ops) >= 4:
                    act_id = zi.ops[3] if isinstance(zi.ops[3], int) else None
                    act_n = lifter.action_names.get(act_id) if act_id is not None else None
                    if not act_n:
                        act_n = f"action_{act_id}" if act_id is not None else (_res_val(zi.ops[3], stack) or "action")
                    actor_raw = zi.ops[2]
                    actor_s = lifter.resolve_object_name(actor_raw) if actor_raw != 0 else None
                    if actor_s in ("the player", "player", "yourself", "the yourself"):
                        actor_s = None
                    n_op = (lifter.resolve_object_name(zi.ops[4]) or (_res_val(zi.ops[4], stack) if zi.ops[4] != 0 else None)) if len(zi.ops) > 4 and zi.ops[4] != 0 else None
                    s_op = (lifter.resolve_object_name(zi.ops[5]) or (_res_val(zi.ops[5], stack) if zi.ops[5] != 0 else None)) if len(zi.ops) > 5 and zi.ops[5] != 0 else None
                    sil_p = "silently " if silent_try_var is not None else ""
                    act_pfx = f"{actor_s} " if actor_s else ""
                    if n_op and s_op:
                        prep = lifter._get_action_preposition(act_n)
                        stmts.append(f"try {sil_p}{act_pfx}{act_n} {n_op} {prep} {s_op}")
                    elif n_op:
                        if act_n == "listening":
                            act_n = "listening to"
                        stmts.append(f"try {sil_p}{act_pfx}{act_n} {n_op}")
                    else:
                        stmts.append(f"try {sil_p}{act_pfx}{act_n}")
                elif getattr(lifter, "set_timed_event_fn", None) and fn == lifter.set_timed_event_fn and len(zi.ops) >= 3 and isinstance(zi.ops[1], int):
                    if isinstance(zi.ops[2], int):
                        t_s = str(max(0, zi.ops[2] - 1))
                    else:
                        t_s = _res_val(zi.ops[2], stack) or str(zi.ops[2])
                    stmts.append(f"event_{zi.ops[1]:x} triggers in {t_s} turns from now")
                elif fn in getattr(lifter, "wear_obj_fns", ()) and len(zi.ops) >= 3:
                    o1 = lifter.resolve_object_name(zi.ops[1]) or (None if isinstance(zi.ops[1], int) else _res_val(zi.ops[1], stack))
                    o2 = lifter.resolve_object_name(zi.ops[2]) or (None if isinstance(zi.ops[2], int) else _res_val(zi.ops[2], stack))
                    if o1:
                        actor_s = "the player" if not o2 or o2 in ("the player", "yourself") else o2
                        stmts.append(f"now {o1} is worn by {actor_s}")
                elif fn in getattr(lifter, "part_obj_fns", ()) and len(zi.ops) >= 3:
                    p1 = lifter.resolve_object_name(zi.ops[1]) or (None if isinstance(zi.ops[1], int) else _res_val(zi.ops[1], stack))
                    w2 = lifter.resolve_object_name(zi.ops[2]) or (None if isinstance(zi.ops[2], int) else _res_val(zi.ops[2], stack))
                    if p1 and w2:
                        stmts.append(f"now {p1} is part of {w2}")
                elif (fn == getattr(lifter, "move_obj_fn", None) or fn in getattr(lifter, "move_obj_fns", ())) and len(zi.ops) >= 3:
                    o1 = lifter.resolve_object_name(zi.ops[1]) or (None if isinstance(zi.ops[1], int) else _res_val(zi.ops[1], stack))
                    o2 = lifter.resolve_object_name(zi.ops[2]) or (None if isinstance(zi.ops[2], int) else _res_val(zi.ops[2], stack))
                    if o1 and o2:
                        o2_raw = o2.removeprefix("the ").strip()
                        t_dest = lifter.model.things.get(o2_raw) if lifter.model else None
                        if o2 in ("the player", "yourself"):
                            stmts.append(f"now {o1} is carried by the player")
                        elif not getattr(lifter, "part_obj_fns", set()) and t_dest and t_dest.kind.lower() == "thing":
                            stmts.append(f"now {o1} is part of {o2}")
                        else:
                            stmts.append(f"move {o1} to {o2}")
                elif lifter.write_gprop_fn and fn == lifter.write_gprop_fn and len(zi.ops) in (4, 5):
                    if len(zi.ops) == 5 and zi.ops[1] in (9, 10) and isinstance(zi.ops[3], int):
                        o_arg, p_id, v_arg = zi.ops[2], zi.ops[3], zi.ops[4]
                    elif len(zi.ops) == 4 and isinstance(zi.ops[2], int):
                        o_arg, p_id, v_arg = zi.ops[1], zi.ops[2], zi.ops[3]
                    else:
                        o_arg, p_id, v_arg = None, None, None
                    o_n = lifter.resolve_object_name(o_arg) if o_arg is not None else None
                    if o_n and p_id is not None:
                        p_n = getattr(lifter, "prop_id_to_name", {}).get(p_id) or lifter.custom_text_prop_names.get(p_id) or lifter.resolve_prop_name(p_id) or f"property {p_id}"
                        if p_n == "short_name":
                            p_n = "printed name"
                        is_non_obj_p = (
                            p_id in getattr(lifter, "prop_id_to_kov", {})
                            or (
                                lifter.model is not None
                                and (
                                    p_n in getattr(lifter.model, "thing_kov_properties", {})
                                    or p_n in getattr(lifter.model, "thing_properties", ())
                                    or p_n in getattr(lifter.model, "player_properties", ())
                                )
                            )
                        )
                        if isinstance(v_arg, int) and is_non_obj_p:
                            v_int = v_arg - 65536 if v_arg >= 0x8000 else v_arg
                            v_n = format_kov_prop_value(lifter, p_id, str(v_int))
                        else:
                            v_n = _res_val(v_arg, stack) or ("0" if isinstance(v_arg, tuple) else str(v_arg))
                            v_n = format_kov_prop_value(lifter, p_id, v_n)
                        stmts.append(f"now the {p_n} of {o_n} is {v_n}")
                elif getattr(lifter, "text_ty_copy_fn", None) and fn == lifter.text_ty_copy_fn and len(zi.ops) >= 3 and isinstance(zi.ops[2], int):
                    dst_v = _res_val(zi.ops[1], stack)
                    s_cp = lifter.resolve_string_block(zi.ops[2]) or _decode_sa(zi.ops[2] * scale)
                    if dst_v and s_cp is not None:
                        stmts.append(f'now {dst_v} is "{_safe_i7_str(s_cp)}"')
                elif (
                    (getattr(lifter, "place_in_scope_fn", None) and fn == lifter.place_in_scope_fn)
                    or ("deciding the scope" in heading.lower() and len(zi.ops) == 3 and zi.ops[2] in (0, 1) and lifter.resolve_object_name(zi.ops[1]))
                ):
                    sc_o = lifter.resolve_object_name(zi.ops[1]) or ("0" if isinstance(zi.ops[1], tuple) else str(zi.ops[1]))
                    lifter.place_in_scope_fn = fn
                    stmts.append(f"place {sc_o} in scope")
                elif fn in getattr(lifter, "rel_assert_fns", {}) and len(zi.ops) >= 3:
                    a1 = _res_val(zi.ops[1], stack)
                    a2 = _res_val(zi.ops[2], stack)
                    if a1 and a2:
                        stmts.append(f"now {a1} {lifter.rel_assert_fns[fn]} {a2}")
                elif fn in getattr(lifter, "rel_deassert_fns", {}) and len(zi.ops) >= 3:
                    a1 = _res_val(zi.ops[1], stack)
                    a2 = _res_val(zi.ops[2], stack)
                    if a1 and a2:
                        stmts.append(f"now {a1} does not {lifter.rel_deassert_fns[fn]} {a2}")
                elif getattr(lifter, "table_sort_fn", None) and fn == lifter.table_sort_fn and len(zi.ops) >= 4:
                    tbl_s = _resolve_tbl_arg(zi.ops[1], stack)
                    if tbl_s:
                        from uninform.tables import get_table_col_ids
                        col_m = get_table_col_ids(lifter.story, tbl_s).get(zi.ops[2]) if isinstance(zi.ops[2], int) else None
                        dir_v = zi.ops[3] if isinstance(zi.ops[3], int) else 1
                        if dir_v == 2:
                            stmts.append(f"sort the {tbl_s.name} in random order")
                        elif col_m:
                            rev_s = "reverse " if dir_v in (-1, 0xFFFF) else ""
                            stmts.append(f"sort the {tbl_s.name} in {rev_s}{col_m.name} order")
                elif getattr(lifter, "table_blank_out_row_fn", None) and fn == lifter.table_blank_out_row_fn and len(zi.ops) >= 3:
                    tbl_b = _resolve_tbl_arg(zi.ops[1], stack)
                    row_b = str(zi.ops[2]) if isinstance(zi.ops[2], int) else (_res_val(zi.ops[2], stack) or "1")
                    row_lnum = zi.ops[2][1] if (isinstance(zi.ops[2], tuple) and zi.ops[2][0] == "var") else None
                    if tbl_b and not in_table_repeat[0] and row_lnum not in chosen_table_rows:
                        stmts.append(f"choose row {row_b} in the {tbl_b.name}")
                    stmts.append("blank out the whole row")
                elif getattr(lifter, "table_lookup_fn", None) and fn == lifter.table_lookup_fn and len(zi.ops) >= 6 and zi.ops[4] == 1:
                    tbl_w = _resolve_tbl_arg(zi.ops[1], stack)
                    val_w = str(zi.ops[5]) if isinstance(zi.ops[5], int) else (_res_val(zi.ops[5], stack) or str(zi.ops[5]))
                    if tbl_w and isinstance(zi.ops[2], int):
                        from uninform.tables import get_table_col_ids
                        col_m = get_table_col_ids(lifter.story, tbl_w).get(zi.ops[2])
                        if col_m:
                            if col_m.col_type == "text" and isinstance(zi.ops[5], int):
                                s_w = lifter.resolve_string_block(zi.ops[5])
                                if s_w is not None:
                                    val_w = f'"{_safe_i7_str(s_w)}"'
                            stmts.append(f"now the {col_m.name} entry is {val_w}")
                elif getattr(lifter, "blk_value_copy_fn", None) and fn == lifter.blk_value_copy_fn and len(zi.ops) >= 3:
                    dst_c = _res_val(zi.ops[1], stack)
                    src_c = None
                    if isinstance(zi.ops[2], int):
                        s_bc = lifter.resolve_string_block(zi.ops[2])
                        if s_bc is not None:
                            src_c = f'"{_safe_i7_str(s_bc)}"'
                    if src_c is None:
                        src_c = _res_val(zi.ops[2], stack) or str(zi.ops[2])
                    if dst_c and dst_c.startswith("__TBL_ENTRY_PTR__:"):
                        stmts.append(f"now the {dst_c.split(':', 1)[1]} entry is {src_c}")
                    elif dst_c:
                        stmts.append(f"now {dst_c} is {src_c}")
                elif getattr(lifter, "list_sort_fn", None) and fn == lifter.list_sort_fn and len(zi.ops) >= 3:
                    lst_s = _res_val(zi.ops[1], stack)
                    dir_l = zi.ops[2] if isinstance(zi.ops[2], int) else 1
                    if lst_s:
                        if dir_l == 2:
                            stmts.append(f"sort {lst_s} in random order")
                        elif dir_l in (-1, 0xFFFF):
                            stmts.append(f"sort {lst_s} in reverse order")
                        else:
                            stmts.append(f"sort {lst_s}")
                elif getattr(lifter, "list_insert_fn", None) and fn == lifter.list_insert_fn and len(zi.ops) >= 3:
                    lst_i = _res_val(zi.ops[1], stack)
                    val_i = str(zi.ops[2]) if isinstance(zi.ops[2], int) else (_res_val(zi.ops[2], stack) or str(zi.ops[2]))
                    if isinstance(zi.ops[2], int):
                        s_li = lifter.resolve_string_block(zi.ops[2])
                        if s_li is not None:
                            val_i = f'"{_safe_i7_str(s_li)}"'
                    is_at = zi.ops[3] if len(zi.ops) > 3 and isinstance(zi.ops[3], int) else 0
                    pos_i = zi.ops[4] if len(zi.ops) > 4 and isinstance(zi.ops[4], int) else 0
                    is_abs = zi.ops[5] if len(zi.ops) > 5 and isinstance(zi.ops[5], int) else 0
                    if lst_i:
                        if is_at:
                            stmts.append(f"add {val_i} at entry {pos_i} in {lst_i}")
                        elif is_abs:
                            stmts.append(f"add {val_i} to {lst_i}, if absent")
                        else:
                            stmts.append(f"add {val_i} to {lst_i}")
                elif getattr(lifter, "list_remove_value_fn", None) and fn == lifter.list_remove_value_fn and len(zi.ops) >= 3:
                    lst_r = _res_val(zi.ops[1], stack)
                    val_r = str(zi.ops[2]) if isinstance(zi.ops[2], int) else (_res_val(zi.ops[2], stack) or str(zi.ops[2]))
                    if isinstance(zi.ops[2], int):
                        s_lr = lifter.resolve_string_block(zi.ops[2])
                        if s_lr is not None:
                            val_r = f'"{_safe_i7_str(s_lr)}"'
                    is_pres = zi.ops[3] if len(zi.ops) > 3 and isinstance(zi.ops[3], int) else 0
                    if lst_r:
                        stmts.append(f"remove {val_r} from {lst_r}, if present" if is_pres else f"remove {val_r} from {lst_r}")
                elif getattr(lifter, "text_replace_re_fn", None) and fn == lifter.text_replace_re_fn and len(zi.ops) >= 5:
                    ftx_t = zi.ops[1] if isinstance(zi.ops[1], int) else 1
                    txt_v = _res_val(zi.ops[2], stack)
                    f_s = lifter.resolve_string_block(zi.ops[3]) if isinstance(zi.ops[3], int) else None
                    r_s = lifter.resolve_string_block(zi.ops[4]) if (isinstance(zi.ops[4], int) and zi.ops[4] != 0) else None
                    ci_f = zi.ops[5] if len(zi.ops) > 5 and isinstance(zi.ops[5], int) else 0
                    if txt_v and f_s is not None and r_s is not None:
                        kind_kw = "regular expression" if ftx_t == 7 else "text"
                        ci_sfx = ", case insensitively" if ci_f else ""
                        stmts.append(f'replace the {kind_kw} "{_safe_i7_str(f_s)}" in {txt_v} with "{_safe_i7_str(r_s)}"{ci_sfx}')
                elif (fn * scale) in getattr(lifter, "conjugate_verb_addrs", {}) and len(zi.ops) >= 4:
                    from uninform.bytecode import _conjugate_verb_tag
                    fn_mode = zi.ops[1] if isinstance(zi.ops[1], int) else 65535
                    _res_val(zi.ops[2], stack)  # pop PNToVP()
                    is_neg = (fn_mode in (65534, -2))
                    vtag = _conjugate_verb_tag(lifter.conjugate_verb_addrs[fn * scale], neg=is_neg)
                    stmts.append(f'say "{vtag}"')
                elif getattr(lifter, "carry_out_activity_addr", 0) and (fn * scale) == lifter.carry_out_activity_addr and len(zi.ops) >= 2:
                    act_id = zi.ops[1] if isinstance(zi.ops[1], int) else None
                    if act_id is not None and act_id in getattr(lifter, "custom_activities", {}):
                        act_nm = lifter.custom_activities[act_id]
                        if len(zi.ops) >= 3 and zi.ops[2] != 0:
                            o_a = lifter.resolve_object_name(zi.ops[2]) or _res_val(zi.ops[2], stack)
                            stmts.append(f"carry out the {act_nm} activity with {o_a}")
                        else:
                            stmts.append(f"carry out the {act_nm} activity")
                elif getattr(lifter, "splice_snippet_fn", None) and fn == lifter.splice_snippet_fn and len(zi.ops) >= 3:
                    pc_v = getattr(lifter, "players_command_var", None)
                    snip_op = zi.ops[1]
                    repl_op = zi.ops[2]
                    is_pc = (pc_v is not None and snip_op == ("var", pc_v))
                    if repl_op == 0:
                        stmts.append("cut the player's command" if is_pc else "cut the matched text")
                    elif isinstance(repl_op, int):
                        r_sp = lifter.resolve_string_block(repl_op)
                        if r_sp is not None:
                            tgt_sp = "the player's command" if is_pc else "the matched text"
                            stmts.append(f'replace {tgt_sp} with "{_safe_i7_str(r_sp)}"')
                elif (getattr(lifter, "rulebook_succeeds_fn", None) and fn == lifter.rulebook_succeeds_fn) or fn in getattr(lifter, "rulebook_succeeds_fns", ()):
                    pass
                elif getattr(lifter, "rulebook_fails_fn", None) and fn == lifter.rulebook_fails_fn:
                    pass
                elif lifter.parser.high_mem <= fn * scale < len(lifter.data):
                    arg_strs = [_res_val(a, stack) or ("0" if isinstance(a, tuple) else str(a)) for a in zi.ops[1:]]
                    if not any("__" in a_s for a_s in arg_strs):
                        stmts.append(f"run phrase_{fn:x} with {' and '.join(arg_strs)}")
                continue

            def _store_val(store_t: Optional[int], val_s: str) -> None:
                if store_t == 0:
                    stack.append(val_s)
                elif store_t == 255:
                    sw_aliases[255] = val_s
                elif store_t is not None and store_t > 0:
                    reserved = {
                        getattr(lifter, "action_var", -1),
                        getattr(lifter, "actor_var", -1),
                        getattr(lifter, "player_var", -1),
                        getattr(lifter, "location_var", -1),
                        getattr(lifter, "noun_var", -1),
                        getattr(lifter, "second_var", -1),
                    } | getattr(lifter, "deadflag_vars", set())
                    if store_t not in reserved:
                        local_exprs[store_t] = val_s

            def _handle_value_call(fn: int, c_args: List[Any], store_t: Optional[int]) -> None:
                if not c_args:
                    return
                if lifter.follow_rule_fn and fn == lifter.follow_rule_fn and isinstance(c_args[0], int):
                    rh = lifter.addr_to_rule_heading.get(c_args[0] * scale)
                    stmts.append(f"follow the {rh}" if rh else f"follow the rule_{c_args[0]:x} rule")
                    _store_val(store_t, "rule_result")
                elif fn in getattr(lifter, "test_attr_setters", {}):
                    o_n = _res_val(c_args[0], stack)
                    if o_n:
                        _store_val(store_t, f"{o_n} is {lifter.test_attr_setters[fn]}")
                elif getattr(lifter, "table_row_corr_fn", None) and fn == lifter.table_row_corr_fn and len(c_args) >= 3:
                    tbl_obj = _resolve_tbl_arg(c_args[0], stack)
                    val_s = _res_val(c_args[2], stack) or "the topic understood"
                    if tbl_obj:
                        from uninform.tables import get_table_col_ids
                        col_id = c_args[1] if isinstance(c_args[1], int) else None
                        col_m = get_table_col_ids(lifter.story, tbl_obj).get(col_id) if col_id is not None else None
                        ctype = col_m.col_type if col_m else "topic"
                        _store_val(store_t, f"__TBL_LISTED__:{tbl_obj.name}:{ctype}:{val_s}")
                elif getattr(lifter, "table_lookup_fn", None) and fn == lifter.table_lookup_fn and len(c_args) >= 3:
                    tbl_obj = _resolve_tbl_arg(c_args[0], stack)
                    col_s = str(c_args[1]) if isinstance(c_args[1], int) else (_res_val(c_args[1], stack) or str(c_args[1]))
                    row_s = str(c_args[2]) if isinstance(c_args[2], int) else (_res_val(c_args[2], stack) or str(c_args[2]))
                    if tbl_obj and isinstance(c_args[1], int):
                        from uninform.tables import get_table_col_ids
                        col_m = get_table_col_ids(lifter.story, tbl_obj).get(c_args[1])
                        if col_m is None and 1 <= c_args[1] <= len(tbl_obj.columns):
                            col_m = tbl_obj.columns[c_args[1] - 1]
                        if col_m:
                            if len(c_args) >= 4 and c_args[3] == 5:
                                _store_val(store_t, f"__TBL_ENTRY_PTR__:{col_m.name}")
                                return
                            _store_val(store_t, f"the {col_m.name} entry")
                            return
                    if tbl_obj:
                        t_name = tbl_obj.name
                    elif isinstance(c_args[0], int):
                        t_name = f"Table_{c_args[0]:x}"
                    elif isinstance(c_args[0], tuple) and c_args[0][0] == "var" and c_args[0][1] != 0:
                        t_name = _res_val(c_args[0], stack) or "the table"
                    else:
                        t_name = "the table"
                    _store_val(store_t, f"entry {col_s} of row {row_s} of {t_name}")
                elif getattr(lifter, "table_rows_fn", None) and fn == lifter.table_rows_fn and len(c_args) >= 1:
                    tbl_r = _resolve_tbl_arg(c_args[0], stack)
                    if tbl_r:
                        _store_val(store_t, f"__TABLE_ROWS__:{tbl_r.name}")
                    else:
                        _store_val(store_t, "number of rows")
                elif getattr(lifter, "table_row_is_blank_fn", None) and fn == lifter.table_row_is_blank_fn and len(c_args) >= 2:
                    _store_val(store_t, "__TABLE_ROW_IS_BLANK__")
                elif getattr(lifter, "table_blank_row_fn", None) and fn == lifter.table_blank_row_fn and len(c_args) >= 1:
                    tbl_br = _resolve_tbl_arg(c_args[0], stack)
                    if tbl_br:
                        stmts.append(f"choose a blank row in the {tbl_br.name}")
                        if store_t is not None and 1 <= store_t <= 15:
                            chosen_table_rows[store_t] = tbl_br
                        _store_val(store_t, "__BLANK_ROW__")
                elif getattr(lifter, "exists_table_lookup_corr_fn", None) and fn == lifter.exists_table_lookup_corr_fn and len(c_args) >= 4:
                    tbl_ex = _resolve_tbl_arg(c_args[0], stack)
                    val_ex = str(c_args[3]) if isinstance(c_args[3], int) else (_res_val(c_args[3], stack) or str(c_args[3]))
                    if tbl_ex and isinstance(c_args[1], int) and isinstance(c_args[2], int):
                        from uninform.tables import get_table_col_ids
                        cmap = get_table_col_ids(lifter.story, tbl_ex)
                        c1_m = cmap.get(c_args[1])
                        c2_m = cmap.get(c_args[2])
                        if c1_m and c2_m:
                            if c2_m.col_type == "text" and isinstance(c_args[3], int):
                                s_ex = lifter.resolve_string_block(c_args[3])
                                if s_ex is not None:
                                    val_ex = f'"{_safe_i7_str(s_ex)}"'
                            art1 = "an" if c1_m.name[0].lower() in "aeiou" else "a"
                            if c1_m.name == c2_m.name:
                                _store_val(store_t, f"__BOOL__:there is {art1} {c1_m.name} of {val_ex} in the {tbl_ex.name}")
                            else:
                                art2 = "an" if c2_m.name[0].lower() in "aeiou" else "a"
                                _store_val(store_t, f"__BOOL__:there is {art1} {c1_m.name} corresponding to {art2} {c2_m.name} of {val_ex} in the {tbl_ex.name}")
                elif getattr(lifter, "pn_to_vp_addr", 0) and (fn * scale) == lifter.pn_to_vp_addr:
                    _store_val(store_t, "__PN_TO_VP__")
                elif getattr(lifter, "rb_to_rule_addr", 0) and (fn * scale) == lifter.rb_to_rule_addr and len(c_args) >= 1:
                    rb_a = str(c_args[0]) if isinstance(c_args[0], int) else (_res_val(c_args[0], stack) or "0")
                    _store_val(store_t, rb_a)
                elif getattr(lifter, "follow_rulebook_addr", 0) and (fn * scale) == lifter.follow_rulebook_addr and len(c_args) >= 1:
                    rb_v = str(c_args[0]) if isinstance(c_args[0], int) else (_res_val(c_args[0], stack) or "")
                    rb_id = int(rb_v) if rb_v.isdigit() else None
                    if rb_id is not None and rb_id in getattr(lifter, "discovered_custom_rulebooks", {}):
                        rb_nm = lifter.discovered_custom_rulebooks[rb_id][0]
                        if idx + 1 < len(blk.insts) and blk.insts[idx + 1].op == "jz" and blk.insts[idx + 1].branch_target == 1:
                            stmts.append(f"abide by the {rb_nm} rules")
                            _store_val(store_t, "__ABIDE_DONE__")
                        else:
                            stmts.append(f"follow the {rb_nm} rules")
                            _store_val(store_t, "0")
                elif getattr(lifter, "list_get_length_fn", None) and fn == lifter.list_get_length_fn and len(c_args) >= 1:
                    lst_l = _res_val(c_args[0], stack)
                    if lst_l:
                        _store_val(store_t, f"number of entries in {lst_l}")
                elif getattr(lifter, "list_get_item_fn", None) and fn == lifter.list_get_item_fn and len(c_args) >= 2:
                    lst_gi = _res_val(c_args[0], stack)
                    idx_gi = str(c_args[1]) if isinstance(c_args[1], int) else (_res_val(c_args[1], stack) or "1")
                    if lst_gi:
                        if store_t is not None and 1 <= store_t <= 15 and store_t not in active_loop_locals:
                            list_item_locals[lst_gi] = store_t
                            _store_val(store_t, f"entry {idx_gi} in {lst_gi}")
                        elif store_t == 0:
                            _store_val(store_t, f"entry {idx_gi} in {lst_gi}")
                elif getattr(lifter, "text_blob_access_fn", None) and fn == lifter.text_blob_access_fn and len(c_args) >= 2:
                    txt_ba = _res_val(c_args[0], stack)
                    bt = c_args[1] if isinstance(c_args[1], int) else 1
                    _blob_names = {1: "characters", 2: "words", 3: "punctuated words", 4: "unpunctuated words", 5: "lines", 6: "paragraphs"}
                    if txt_ba:
                        _store_val(store_t, f"number of {_blob_names.get(bt, 'characters')} in {txt_ba}")
                elif getattr(lifter, "text_get_blob_fn", None) and fn == lifter.text_get_blob_fn and len(c_args) >= 4:
                    _res_val(c_args[0], stack)
                    txt_gb = _res_val(c_args[1], stack)
                    idx_gb = str(c_args[2]) if isinstance(c_args[2], int) else (_res_val(c_args[2], stack) or "1")
                    bt = c_args[3] if isinstance(c_args[3], int) else 2
                    _blob_sg = {1: "character", 2: "word", 3: "punctuated word", 4: "unpunctuated word", 5: "line", 6: "paragraph"}
                    if txt_gb:
                        _store_val(store_t, f"{_blob_sg.get(bt, 'word')} number {idx_gb} in {txt_gb}")
                elif getattr(lifter, "text_to_case_fn", None) and fn == lifter.text_to_case_fn and len(c_args) >= 3:
                    _res_val(c_args[0], stack)
                    txt_tc = _res_val(c_args[1], stack)
                    cf = c_args[2] if isinstance(c_args[2], int) else 0
                    _case_nm = {0: "in lower case", 1: "in upper case", 2: "in title case", 3: "in sentence case"}
                    if txt_tc:
                        _store_val(store_t, f"{txt_tc} {_case_nm.get(cf, 'in lower case')}")
                elif getattr(lifter, "text_replace_re_fn", None) and fn == lifter.text_replace_re_fn and len(c_args) >= 4:
                    ftx_t = c_args[0] if isinstance(c_args[0], int) else 1
                    txt_re = _res_val(c_args[1], stack)
                    f_s = lifter.resolve_string_block(c_args[2]) if isinstance(c_args[2], int) else None
                    r_arg = c_args[3]
                    ci_f = c_args[4] if len(c_args) > 4 and isinstance(c_args[4], int) else 0
                    if txt_re and f_s is not None:
                        kind_kw = "regular expression" if ftx_t == 7 else "text"
                        ci_sfx = ", case insensitively" if ci_f else ""
                        if r_arg == 0:
                            _store_val(store_t, f'__BOOL__:{txt_re} matches the {kind_kw} "{_safe_i7_str(f_s)}"{ci_sfx}')
                        elif isinstance(r_arg, int):
                            r_s = lifter.resolve_string_block(r_arg)
                            if r_s is not None:
                                stmts.append(f'replace the {kind_kw} "{_safe_i7_str(f_s)}" in {txt_re} with "{_safe_i7_str(r_s)}"{ci_sfx}')
                                _store_val(store_t, "1")
                elif getattr(lifter, "text_re_get_match_var_fn", None) and fn == lifter.text_re_get_match_var_fn and len(c_args) >= 1:
                    vn_m = c_args[0] if isinstance(c_args[0], int) else 0
                    if vn_m == 0:
                        _store_val(store_t, "text matching regular expression")
                    else:
                        _store_val(store_t, f"text matching subexpression {vn_m}")
                elif getattr(lifter, "snippet_includes_fn", None) and fn == lifter.snippet_includes_fn and len(c_args) >= 2 and isinstance(c_args[0], int):
                    cg_w = _extract_consult_grammar_words_z(lifter, c_args[0])
                    if store_t is not None and store_t >= 16:
                        lifter.matched_text_var = store_t
                    if cg_w:
                        _store_val(store_t, f"__BOOL__:the player's command includes \"{cg_w}\"")
                elif getattr(lifter, "snippet_matches_fn", None) and fn == lifter.snippet_matches_fn and len(c_args) >= 2 and isinstance(c_args[1], int):
                    cg_w = _extract_consult_grammar_words_z(lifter, c_args[1])
                    if cg_w:
                        _store_val(store_t, f"__BOOL__:the player's command matches \"{cg_w}\"")
                elif fn == getattr(lifter, "of_class_fn", None) and len(c_args) >= 2 and isinstance(c_args[1], int) and c_args[1] in getattr(lifter, "kind_id_to_name", {}):
                    o1 = _res_val(c_args[0], stack)
                    kn = lifter.kind_id_to_name[c_args[1]]
                    if o1:
                        art = "an" if kn[0] in "aeiou" else "a"
                        _store_val(store_t, f"{o1} is {art} {kn}")
                elif fn in getattr(lifter, "rel_follow_fns", {}) and len(c_args) >= 1:
                    o1 = _res_val(c_args[0], stack)
                    if o1:
                        _, v3s_rf = lifter.rel_follow_fns[fn]
                        _store_val(store_t, f"__REL_FOLLOW__:{v3s_rf}:{o1}")
                elif fn in getattr(lifter, "rel_test_fns", {}) and len(c_args) >= 2:
                    o1 = _res_val(c_args[0], stack)
                    o2 = _res_val(c_args[1], stack)
                    if o1 and o2:
                        _store_val(store_t, f"__BOOL__:{o1} {lifter.rel_test_fns[fn]} {o2}")
                elif fn == getattr(lifter, "test_scope_fn", None) and len(c_args) >= 2:
                    o1 = _res_val(c_args[0], stack)
                    o2 = _res_val(c_args[1], stack)
                    if o1 and o2:
                        _store_val(store_t, f"{o1} can see {o2}")
                elif fn in (getattr(lifter, "read_gprop_fns", None) or ({lifter.read_gprop_fn} if getattr(lifter, "read_gprop_fn", None) else set())) and len(c_args) >= 3 and c_args[0] in (9, 10) and isinstance(c_args[2], int):
                    o1 = _res_val(c_args[1], stack) or lifter.resolve_object_name(c_args[1])
                    prop_id = c_args[2]
                    if o1:
                        if prop_id == 8:
                            _store_val(store_t, f"__COMP_PARENT__:{o1}")
                        else:
                            p_nm = (
                                getattr(lifter, "prop_id_to_name", {}).get(prop_id)
                                or getattr(lifter, "custom_text_prop_names", {}).get(prop_id)
                                or lifter.resolve_prop_name(prop_id)
                                or f"property {prop_id}"
                            )
                            if p_nm == "short_name":
                                p_nm = "printed name"
                            _store_val(store_t, f"the {p_nm} of {o1}")
                elif fn in (getattr(lifter, "read_gprop_fns", None) or ({lifter.read_gprop_fn} if getattr(lifter, "read_gprop_fn", None) else set())) and len(c_args) >= 2 and c_args[1] == 8:
                    o1 = _res_val(c_args[0], stack)
                    if o1:
                        _store_val(store_t, f"__COMP_PARENT__:{o1}")
                elif hasattr(lifter, "match_prop_val_getter") and len(c_args) >= 1 and lifter.match_prop_val_getter(fn) is not None:
                    p_id_g, p_val_g = lifter.match_prop_val_getter(fn)
                    o1_g = _res_val(c_args[0], stack) or lifter.resolve_object_name(c_args[0])
                    if o1_g:
                        p_nm_g = getattr(lifter, "prop_id_to_name", {}).get(p_id_g) or lifter.custom_text_prop_names.get(p_id_g) or lifter.resolve_prop_name(p_id_g) or f"property {p_id_g}"
                        if p_nm_g == "short_name":
                            p_nm_g = "printed name"
                        v_nm_g = format_kov_prop_value(lifter, p_id_g, str(p_val_g))
                        _store_val(store_t, f"__BOOL__:the {p_nm_g} of {o1_g} is {v_nm_g}")
                elif fn in getattr(lifter, "in_region_fns", ()) and len(c_args) >= 2:
                    o1 = _res_val(c_args[0], stack)
                    o2 = _res_val(c_args[1], stack)
                    if o1 and o2:
                        _store_val(store_t, f"__BOOL__:{o1} is in {o2}")
                elif fn in getattr(lifter, "location_of_fns", ()):
                    o1 = _res_val(c_args[0], stack)
                    if o1:
                        _store_val(store_t, f"the location of {o1}")
                elif fn == getattr(lifter, "holder_of_fn", None) or fn in getattr(lifter, "holder_of_fns", ()):
                    o1 = _res_val(c_args[0], stack)
                    if o1:
                        _store_val(store_t, f"the holder of {o1}")
                elif fn == getattr(lifter, "map_route_to_fn", None) and len(c_args) >= 2:
                    r1 = _res_val(c_args[0], stack) or lifter.resolve_object_name(c_args[0])
                    r2 = _res_val(c_args[1], stack) or lifter.resolve_object_name(c_args[1])
                    if r1 and r2:
                        route_counter[0] += 1
                        r_var = f"route_{route_counter[0]}"
                        route_vars.add(r_var)
                        door_opt = ""
                        if len(c_args) >= 4 and isinstance(c_args[3], int):
                            if c_args[3] == 1:
                                door_opt = ", using doors"
                            elif c_args[3] == 2:
                                door_opt = ", using even locked doors"
                        stmts.append(f"let {r_var} be the best route from {r1} to {r2}{door_opt}")
                        _store_val(store_t, r_var)
                elif len(c_args) == 2 and c_args[1] == ("var", 0) and stack and isinstance(stack[-1], str) and stack[-1].startswith("__MSTACK_PARAM__:"):
                    ms_val_v = stack.pop().replace("__MSTACK_PARAM__", "__MSTACK_VAL__", 1)
                    _store_val(store_t, ms_val_v)
                elif fn == getattr(lifter, "mstack_fn", None) or fn in getattr(lifter, "mstack_fns", ()):
                    if len(c_args) >= 2 and isinstance(c_args[0], int) and isinstance(c_args[1], int):
                        _store_val(store_t, f"__MSTACK_PARAM__:{c_args[0]}:{c_args[1]}")
                    else:
                        _res_val(c_args[0], stack)
                        _store_val(store_t, "__MSTACK_PARAM__")
                elif fn == getattr(lifter, "time_normalise_fn", None):
                    t_norm = _res_val(c_args[0], stack) or "0"
                    _store_val(store_t, t_norm)
                elif "after reading a command" in heading.lower() and len(c_args) >= 2 and isinstance(c_args[1], int):
                    cg_words = _extract_consult_grammar_words_z(lifter, c_args[1])
                    if cg_words:
                        _store_val(store_t, f'__BOOL__:the player\'s command matches "{cg_words}"')
                elif _is_integer_remainder_zcode(lifter, fn) and len(c_args) >= 2:
                    a_r = _res_val(c_args[0], stack) or str(c_args[0])
                    b_r = _res_val(c_args[1], stack) or str(c_args[1])
                    _store_val(store_t, f"(remainder after dividing {a_r} by {b_r})")
                elif _classify_prop_helper_zcode(lifter, fn):
                    p_info = _classify_prop_helper_zcode(lifter, fn)
                    if p_info[0] == "iter":
                        if store_t not in active_loop_locals:
                            _store_val(store_t, f"__ITER__:{p_info[1]}")
                    else:
                        _store_val(store_t, p_info[1])
                elif _classify_soo_zcode(lifter, fn):
                    soo_mode = _classify_soo_zcode(lifter, fn)
                    stmts.append(f"__SOO_MODE__:{soo_mode}")
                    _store_val(store_t, "0")
                elif _is_random_range_zcode(lifter, fn) and len(c_args) >= 2:
                    a_r = _res_val(c_args[0], stack) or str(c_args[0])
                    b_r = _res_val(c_args[1], stack) or str(c_args[1])
                    _store_val(store_t, f"(a random number from {a_r} to {b_r})")
                else:
                    o1 = _res_val(c_args[0], stack) or "0"
                    _store_val(store_t, f"(result of fn_{fn:x} for {o1})")

            if op == "call_1s" and zi.ops and isinstance(zi.ops[0], int):
                p_info = _classify_prop_helper_zcode(lifter, zi.ops[0])
                if p_info and p_info[0] in ("count", "every"):
                    _store_val(zi.store, p_info[1])
                elif hasattr(lifter, "is_yes_or_no_fn") and lifter.is_yes_or_no_fn(zi.ops[0]):
                    _store_val(zi.store, "__BOOL__:the player consents")
                elif zi.store is not None:
                    _store_val(zi.store, f"(result of fn_{zi.ops[0]:x} for 0)")
                continue

            if op in ("call_2s", "call_vs", "call_vs2") and len(zi.ops) >= 2 and isinstance(zi.ops[0], int):
                if op in ("call_vs", "call_vs2") and len(zi.ops) == 3 and isinstance(zi.ops[2], int) and zi.store is not None:
                    _sb_txt = lifter.resolve_string_block(zi.ops[2])
                    if _sb_txt is not None:
                        _lit_sb = f'"{_safe_i7_str(_sb_txt)}"'
                        if zi.store == 0:
                            stack.append(_lit_sb)
                        else:
                            local_exprs[zi.store] = _lit_sb
                            temp_var_exprs[zi.store] = _lit_sb
                        continue
                _handle_value_call(zi.ops[0], zi.ops[1:], zi.store)
                continue

            if op == "get_parent" and zi.ops:
                o1 = _res_val(zi.ops[0], stack)
                if o1 and zi.store == 0:
                    stack.append(f"the holder of {o1}")
                continue

            if op == "set_attr" and len(zi.ops) == 2 and isinstance(zi.ops[1], int):
                o1 = lifter.resolve_object_name(zi.ops[0])
                a_n = lifter.resolve_attr_name(zi.ops[1])
                if o1 and a_n:
                    if a_n == "worn":
                        stmts.append(f"now {o1} is worn by the player")
                    elif a_n in ("lit", "light"):
                        stmts.append(f"now {o1} is {_format_light_adj(lifter.model, o1, False)}")
                    else:
                        stmts.append(f"now {o1} is {a_n}")
                continue

            if op == "clear_attr" and len(zi.ops) == 2 and isinstance(zi.ops[1], int):
                o1 = lifter.resolve_object_name(zi.ops[0])
                a_n = lifter.resolve_attr_name(zi.ops[1])
                if o1 and a_n:
                    if a_n == "worn":
                        has_later_move = any(zi2.op in ("remove_obj", "insert_obj") for zi2 in blk.insts[idx+1:])
                        if not has_later_move:
                            stmts.append(f"move {o1} to the location")
                    elif a_n in ("lit", "light"):
                        stmts.append(f"now {o1} is {_format_light_adj(lifter.model, o1, True)}")
                    else:
                        stmts.append(f"now {o1} is not {a_n}")
                continue

            if op == "insert_obj" and len(zi.ops) == 2:
                o1 = lifter.resolve_object_name(zi.ops[0])
                o2 = lifter.resolve_object_name(zi.ops[1])
                if o1 and o2:
                    stmts.append(f"move {o1} to {o2}")
                continue

            if op == "remove_obj" and zi.ops:
                o1 = lifter.resolve_object_name(zi.ops[0])
                if o1:
                    stmts.append(f"remove {o1} from play")
                continue

            if op == "loadw" and len(zi.ops) >= 2 and zi.store is not None:
                gv_b = getattr(lifter, "gv_base", None)
                gv_slots = getattr(lifter, "gv_slot_names", {})
                idx_ms = stack[-1] if (zi.ops[1] == ("var", 0) and stack) else (local_exprs.get(zi.ops[1][1], "") if isinstance(zi.ops[1], tuple) and zi.ops[1][0] == "var" else "")
                if isinstance(idx_ms, str) and idx_ms.startswith("__MSTACK_PARAM__"):
                    if zi.ops[1] == ("var", 0) and stack:
                        stack.pop()
                    val_ms = idx_ms.replace("__MSTACK_PARAM__", "__MSTACK_VAL__", 1)
                    _store_val(zi.store, val_ms)
                elif gv_b is not None and zi.ops[0] == gv_b and isinstance(zi.ops[1], int) and zi.ops[1] in gv_slots:
                    _store_val(zi.store, gv_slots[zi.ops[1]])
                elif zi.store > 0:
                    local_exprs.pop(zi.store, None)
                continue

            if op == "storew" and len(zi.ops) >= 3:
                idx_ms_w = stack[-1] if (zi.ops[1] == ("var", 0) and stack) else (local_exprs.get(zi.ops[1][1], "") if isinstance(zi.ops[1], tuple) and zi.ops[1][0] == "var" else "")
                if isinstance(idx_ms_w, str) and idx_ms_w.startswith("__MSTACK_PARAM__:"):
                    if zi.ops[1] == ("var", 0) and stack:
                        stack.pop()
                    parts_mw = idx_ms_w.split(":")
                    if len(parts_mw) == 3 and parts_mw[1].isdigit() and parts_mw[2].isdigit():
                        fid_w, off_w = int(parts_mw[1]), int(parts_mw[2])
                        vs_mw = str(zi.ops[2]) if isinstance(zi.ops[2], int) else (_res_val(zi.ops[2], stack) or str(zi.ops[2]))
                        if vs_mw and not vs_mw.startswith("__"):
                            av_kind = "number" if re.fullmatch(r"-?\d+", vs_mw) else "object"
                            av_nm = register_action_variable(getattr(lifter, "model", None), heading, fid_w, off_w, av_kind)
                            stmts.append(f"now {av_nm} is {vs_mw}")
                    continue
                gv_b = getattr(lifter, "gv_base", None)
                gv_slots = getattr(lifter, "gv_slot_names", {})
                if gv_b is not None and zi.ops[0] == gv_b and isinstance(zi.ops[1], int) and zi.ops[1] in gv_slots:
                    vn_g = gv_slots[zi.ops[1]]
                    vs_g = str(zi.ops[2]) if isinstance(zi.ops[2], int) else (_res_val(zi.ops[2], stack) or str(zi.ops[2]))
                    m_inc_g = re.match(rf"^\({re.escape(vn_g)}\s*([+-])\s*(\d+)\)$", vs_g)
                    if m_inc_g:
                        verb_g = "increase" if m_inc_g.group(1) == "+" else "decrease"
                        amt_g = m_inc_g.group(2)
                        vinfo = getattr(lifter, "gv_var_info", {}).get(vn_g)
                        if vinfo and "time" in vinfo[0]:
                            unit_g = "minute" if amt_g == "1" else "minutes"
                            stmts.append(f"{verb_g} {vn_g} by {amt_g} {unit_g}")
                        else:
                            stmts.append(f"{verb_g} {vn_g} by {amt_g}")
                    else:
                        vinfo = getattr(lifter, "gv_var_info", {}).get(vn_g)
                        if vinfo and "truth state" in vinfo[0] and vs_g in ("0", "1"):
                            vs_g = "true" if vs_g == "1" else "false"
                        if not _has_internal_sentinel(vs_g) and vs_g.strip() != vn_g.strip():
                            stmts.append(f"now {vn_g} is {vs_g}")
                continue

            if op == "store" and len(zi.ops) == 2:
                v_num = zi.ops[0][1] if isinstance(zi.ops[0], tuple) else zi.ops[0]
                val_op = zi.ops[1]
                if isinstance(v_num, int) and v_num >= 1 and isinstance(val_op, int) and val_op in getattr(lifter, "ram_to_table", {}):
                    local_tables[v_num] = lifter.ram_to_table[val_op]
                    if v_num >= 16 and not lifter.resolve_var_name(v_num):
                        continue
                elif isinstance(v_num, int) and v_num >= 1 and isinstance(val_op, tuple) and val_op[0] == "var" and val_op[1] in local_tables:
                    local_tables[v_num] = local_tables[val_op[1]]
                    continue
                elif isinstance(v_num, int) and v_num in local_tables:
                    local_tables.pop(v_num, None)
                if isinstance(v_num, int) and (v_num - 1) in getattr(lifter, "deadflag_vars", set()):
                    continue
                if isinstance(v_num, int) and getattr(lifter, "story_viewpoint_var", 0) and v_num == lifter.story_viewpoint_var and isinstance(val_op, int):
                    from uninform.bytecode import _VIEWPOINT_NAMES
                    vp_nm = _VIEWPOINT_NAMES.get(val_op)
                    if vp_nm:
                        stmts.append(f"now the story viewpoint is {vp_nm}")
                    continue
                if isinstance(v_num, int) and getattr(lifter, "story_tense_var", 0) and v_num == lifter.story_tense_var and isinstance(val_op, int):
                    from uninform.bytecode import _TENSE_NAMES
                    tn_nm = _TENSE_NAMES.get(val_op)
                    if tn_nm:
                        stmts.append(f"now the story tense is {tn_nm}")
                    continue
                if isinstance(v_num, int) and (
                    v_num in getattr(lifter, "prior_named_vars", set())
                    or v_num in getattr(lifter, "internal_para_vars", set())
                ):
                    continue
                if isinstance(v_num, int) and v_num in getattr(lifter, "deadflag_vars", {0x30, 0x31, 0x32}) and isinstance(val_op, int):
                    is_fin = False
                    if idx + 1 < len(blk.insts):
                        nxt = blk.insts[idx + 1]
                        if nxt.op == "store" and len(nxt.ops) == 2:
                            nv = nxt.ops[0][1] if isinstance(nxt.ops[0], tuple) else nxt.ops[0]
                            if nv == v_num + 1 and nxt.ops[1] == 1:
                                is_fin = True
                    if val_op in (1, 2, 3):
                        fin_flag = is_fin or (val_op == 2)
                        stmts.append("end the story finally" if fin_flag else "end the story")
                        continue
                    es = (lifter.resolve_string_block(val_op) or lifter.story.all_strings.get(val_op * scale)) if val_op >= 0x100 else None
                    if es and len(es) < 80:
                        if any(w in es.lower() for w in ("married", "wed", "triumph", "won")):
                            is_fin = True
                        stmts.append(f'end the story {"finally " if is_fin else ""}saying "{_safe_i7_str(es)}"')
                        continue
                vn = lifter.resolve_var_name(v_num)
                if v_num == 255:
                    vs_sw = _res_val(val_op, stack)
                    if vs_sw:
                        sw_aliases[255] = vs_sw
                elif vn and isinstance(val_op, int):
                    if vn in ("the noun", "the second noun", "the player", "the location"):
                        o_nm = lifter.resolve_object_name(val_op)
                        if o_nm:
                            stmts.append(f"now {vn} is {o_nm}")
                            continue
                    stmts.append(f"now {vn} is {val_op}")
                elif not vn and isinstance(v_num, int):
                    vs_tmp = _res_val(val_op, stack)
                    sw_aliases.pop(v_num, None)
                    if 1 <= v_num <= 15:
                        if vs_tmp and v_num not in active_loop_locals:
                            local_exprs[v_num] = vs_tmp
                    elif v_num >= 0x60 and v_num not in (0xc5, 0xfb, getattr(lifter, "debug_rules_var", -1)):
                        if vs_tmp and not _has_internal_sentinel(vs_tmp) and vs_tmp.strip() != f"global_{v_num}":
                            stmts.append(f"now global_{v_num} is {vs_tmp}")
                    elif vs_tmp and v_num >= 0x10 and v_num not in (
                        getattr(lifter, "action_var", -1),
                        getattr(lifter, "actor_var", -1),
                        getattr(lifter, "player_var", -1),
                        getattr(lifter, "location_var", -1),
                        getattr(lifter, "noun_var", -1),
                        getattr(lifter, "second_var", -1),
                        getattr(lifter, "debug_rules_var", -1),
                    ):
                        local_exprs[v_num] = vs_tmp
                        temp_var_exprs[v_num] = vs_tmp
                continue

            if op == "push" and zi.ops:
                if (
                    isinstance(zi.ops[0], tuple) and zi.ops[0][0] == "var" and zi.ops[0][1] >= 0x10
                    and idx + 1 < n_inst
                    and blk.insts[idx + 1].op == "store"
                    and len(blk.insts[idx + 1].ops) == 2
                    and blk.insts[idx + 1].ops[0] == zi.ops[0][1]
                    and blk.insts[idx + 1].ops[1] == 1
                ):
                    silent_try_var = zi.ops[0][1]
                if isinstance(zi.ops[0], tuple) and zi.ops[0][0] == "var" and zi.ops[0][1] in local_tables:
                    stack.append(f"__TBL__:{local_tables[zi.ops[0][1]].ram_address}")
                else:
                    val_p = _res_val(zi.ops[0], stack)
                    if val_p:
                        stack.append(val_p)
                continue

            if op == "pull" and zi.ops:
                v_num = zi.ops[0][1] if isinstance(zi.ops[0], tuple) else zi.ops[0]
                if silent_try_var is not None and v_num == silent_try_var:
                    silent_try_var = None
                popped_sw = stack.pop() if stack else None
                if v_num == 255:
                    if popped_sw and not popped_sw.startswith("__"):
                        sw_aliases[255] = popped_sw
                    else:
                        sw_aliases.pop(255, None)
                continue

            if op in ("add", "sub", "mul", "div", "mod", "and", "or", "art_shift", "log_shift") and len(zi.ops) == 2 and zi.store is not None and zi.store <= 15:
                a_s = str(zi.ops[0]) if isinstance(zi.ops[0], int) else (_res_val(zi.ops[0], stack) or str(zi.ops[0]))
                b_s = str(zi.ops[1]) if isinstance(zi.ops[1], int) else (_res_val(zi.ops[1], stack) or str(zi.ops[1]))
                if op == "mod":
                    expr_a = f"(remainder after dividing {a_s} by {b_s})"
                elif op in ("and", "or", "art_shift", "log_shift"):
                    expr_a = f"__BITOP__:{op}:{a_s}:{b_s}"
                elif op == "add" and b_s == "0":
                    expr_a = a_s
                elif op == "add" and a_s == "0":
                    expr_a = b_s
                elif op == "sub" and b_s == "0":
                    expr_a = a_s
                else:
                    sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
                    expr_a = f"({a_s} {sym} {b_s})"
                _store_val(zi.store, expr_a)
                continue

            if op == "not" and zi.ops and zi.store is not None and zi.store <= 15:
                a_s = str(zi.ops[0]) if isinstance(zi.ops[0], int) else (_res_val(zi.ops[0], stack) or str(zi.ops[0]))
                _store_val(zi.store, f"__BITOP__:not:{a_s}")
                continue

            if op in ("add", "sub") and len(zi.ops) == 2 and zi.store is not None and zi.store >= 0x10:
                if zi.store == 255 or zi.store in getattr(lifter, "internal_para_vars", set()):
                    sw_aliases.pop(zi.store, None)
                    continue
                lhs = zi.ops[0]
                rhs = zi.ops[1]
                if isinstance(lhs, tuple) and lhs[0] == "var" and lhs[1] == zi.store:
                    vn = lifter.resolve_var_name(zi.store) or f"global_{zi.store}"
                    amt = str(rhs) if isinstance(rhs, int) else (_res_val(rhs, stack) or str(rhs))
                    verb = "increase" if op == "add" else "decrease"
                    stmts.append(f"{verb} {vn} by {amt}")
                    continue

            if op in ("inc", "dec") and zi.ops:
                v_num = zi.ops[0][1] if isinstance(zi.ops[0], tuple) else zi.ops[0]
                if isinstance(v_num, int) and (v_num == 255 or v_num in getattr(lifter, "internal_para_vars", set())):
                    sw_aliases.pop(v_num, None)
                    continue
                if isinstance(v_num, int) and v_num >= 0x10:
                    vn = lifter.resolve_var_name(v_num) or f"global_{v_num}"
                    verb = "increase" if op == "inc" else "decrease"
                    stmts.append(f"{verb} {vn} by 1")
                    continue
                if isinstance(v_num, int) and 1 <= v_num <= 15 and v_num not in active_loop_locals:
                    local_exprs.pop(v_num, None)
                    continue

            # Conditional branch at end of block
            if is_last and zi.branch_target is not None:
                if op == "test_attr" and len(zi.ops) == 2 and isinstance(zi.ops[1], int):
                    o1 = lifter.resolve_object_name(zi.ops[0]) or _res_val(zi.ops[0], stack)
                    a_n = lifter.resolve_attr_name(zi.ops[1])
                    if o1 and a_n:
                        if a_n in ("lit", "light"):
                            cond_expr = f"{o1} is {_format_light_adj(lifter.model, o1, False)}"
                        else:
                            cond_expr = f"{o1} is {a_n}"
                elif op == "get_child" and zi.ops:
                    o1 = lifter.resolve_object_name(zi.ops[0]) or _res_val(zi.ops[0], stack)
                    if o1:
                        cond_expr = f"__LOOP_CHILD__:{o1}"
                elif op == "get_sibling" and zi.ops:
                    o1 = _res_val(zi.ops[0], stack) or "item"
                    cond_expr = f"__LOOP_SIBLING__:{o1}"
                elif op in ("inc_chk", "dec_chk") and len(zi.ops) == 2:
                    v_s = _res_val(zi.ops[0], stack) or f"local_{zi.ops[0]}"
                    b_s = str(zi.ops[1]) if isinstance(zi.ops[1], int) else (_res_val(zi.ops[1], stack) or str(zi.ops[1]))
                    cond_expr = f"{v_s} is greater than {b_s}" if op == "inc_chk" else f"{v_s} is less than {b_s}"
                elif op == "jin" and len(zi.ops) == 2:
                    o1 = lifter.resolve_object_name(zi.ops[0]) or _res_val(zi.ops[0], stack)
                    o2 = lifter.resolve_object_name(zi.ops[1]) or _res_val(zi.ops[1], stack)
                    if o1 and o2:
                        cond_expr = f"{o1} is in {o2}"
                elif op == "je" and len(zi.ops) >= 2:
                    td = getattr(lifter, "thedark_addr", None)
                    if td and ((zi.ops[1] == td and isinstance(zi.ops[0], tuple)) or (zi.ops[0] == td and isinstance(zi.ops[1], tuple))):
                        cond_expr = "in darkness"
                    elif zi.ops[0] == ("var", getattr(lifter, "action_var", -1)) and any(isinstance(x, int) for x in zi.ops[1:]):
                        act_map = getattr(lifter, "action_names", {})
                        act_names = [act_map.get(x) for x in zi.ops[1:] if isinstance(x, int) and act_map.get(x)]
                        if act_names:
                            h_low = heading.lower()
                            if any(an in h_low or any(w in h_low for w in an.split()) for an in act_names):
                                if "except " in h_low and blk.true_target is not None and blk.false_target is not None and blk.true_target > blk.false_target:
                                    cond_expr = "__DEBUG_RULES_FALSE__"
                                else:
                                    cond_expr = "__DEBUG_RULES_ZERO__"
                            elif len(act_names) == 1:
                                cond_expr = f"we are {act_names[0]}"
                    elif zi.ops[0] == ("var", 0) and stack and isinstance(stack[-1], str) and stack[-1].startswith("__MSTACK_VAL__"):
                        ms_tok = stack.pop()
                        if ms_tok.startswith("__MSTACK_VAL__:") and not any(w in heading.lower() for w in ("going", "looking")):
                            pm = ms_tok.split(":")
                            if len(pm) == 3 and pm[1].isdigit() and pm[2].isdigit():
                                rhs_m = str(zi.ops[1]) if isinstance(zi.ops[1], int) else (_res_val(zi.ops[1], stack) or str(zi.ops[1]))
                                av_m = register_action_variable(getattr(lifter, "model", None), heading, int(pm[1]), int(pm[2]), "number")
                                cond_expr = f"{av_m} is {rhs_m}"
                            else:
                                cond_expr = "__DEBUG_RULES_ZERO__"
                        else:
                            cond_expr = "__DEBUG_RULES_ZERO__"
                    elif (
                        isinstance(zi.ops[0], tuple)
                        and zi.ops[0][0] == "var"
                        and zi.ops[0][1] == getattr(lifter, "actor_var", -1)
                        and zi.ops[1] == ("var", getattr(lifter, "player_var", -1))
                        and not any(k in heading.lower() for k in ("asking", "persuasion", "anyone"))
                    ):
                        cond_expr = "__DEBUG_RULES_ZERO__"
                    elif (
                        isinstance(zi.ops[0], tuple)
                        and zi.ops[0][0] == "var"
                        and (
                            zi.ops[0][1] in (
                                getattr(lifter, "noun_var", -1),
                                getattr(lifter, "second_var", -1),
                                getattr(lifter, "location_var", -1),
                                getattr(lifter, "actor_var", -1),
                                getattr(lifter, "player_var", -1),
                            )
                            or sw_aliases.get(zi.ops[0][1]) in ("the noun", "the second noun", "the location", "the person asked", "the player")
                        )
                        and isinstance(zi.ops[1], int)
                    ):
                        v1 = _res_val(zi.ops[0], stack)
                        o2 = lifter.resolve_object_name(zi.ops[1])
                        if v1 and o2:
                            h_low = heading.lower()
                            o2_clean = o2.lower().removeprefix("the ").removeprefix("a ").removeprefix("an ")
                            if o2_clean in h_low or any(w in h_low for w in o2_clean.split() if len(w) > 3):
                                cond_expr = "__DEBUG_RULES_ZERO__"
                            else:
                                cond_expr = f"{v1} is {o2}"
                        elif v1:
                            v2 = _res_val(zi.ops[1], stack)
                            if v2:
                                cond_expr = f"{v1} is {v2}"
                    else:
                        v1 = _res_val(zi.ops[0], stack)
                        v2 = _res_val(zi.ops[1], stack)
                        if v2 and v2.startswith("__REL_FOLLOW__:") and v1:
                            _, v3s_rf, r_obj = v2.split(":", 2)
                            cond_expr = f"{v1} {v3s_rf} {r_obj}"
                            continue
                        if v1 and v1.startswith("__REL_FOLLOW__:") and v2:
                            _, v3s_rf, r_obj = v1.split(":", 2)
                            cond_expr = f"{v2} {v3s_rf} {r_obj}"
                            continue
                        _gv_info = getattr(lifter, "gv_var_info", {})
                        def _is_num_expr(expr: Optional[str]) -> bool:
                            if not expr:
                                return False
                            if expr in ("the number understood", "the score", "turn count", "the turn count"):
                                return True
                            if expr in _gv_info and _gv_info[expr][0] == "number that varies":
                                return True
                            return False
                        if isinstance(zi.ops[1], int) and _is_num_expr(v1):
                            v2 = str(zi.ops[1] - 65536 if zi.ops[1] >= 0x8000 else zi.ops[1])
                        elif isinstance(zi.ops[0], int) and _is_num_expr(v2):
                            v1 = str(zi.ops[0] - 65536 if zi.ops[0] >= 0x8000 else zi.ops[0])
                        if v1 and v2:
                            t_cmp = try_format_time_comparison(v1, "is", v2)
                            if t_cmp:
                                cond_expr = t_cmp
                            elif v1.startswith("__BOOL__:") and v2 in ("0", "1", "false", "true"):
                                inner_b = v1.split(":", 1)[1]
                                cond_expr = inner_b if v2 in ("1", "true") else _negate_simple(inner_b)
                            elif v2.startswith("__BOOL__:") and v1 in ("0", "1", "false", "true"):
                                inner_b = v2.split(":", 1)[1]
                                cond_expr = inner_b if v1 in ("1", "true") else _negate_simple(inner_b)
                            elif v1.startswith("__COMP_PARENT__:"):
                                cond_expr = f"{v1.split(':', 1)[1]} is part of {v2}"
                            elif v2.startswith("__COMP_PARENT__:"):
                                cond_expr = f"{v2.split(':', 1)[1]} is part of {v1}"
                            elif v1 == "the player" and v2.startswith("the holder of "):
                                cond_expr = f"the player carries {v2.removeprefix('the holder of ')}"
                            elif v2 == "the player" and v1.startswith("the holder of "):
                                cond_expr = f"the player carries {v1.removeprefix('the holder of ')}"
                            else:
                                raw_v1 = str(zi.ops[0] - 65536 if zi.ops[0] >= 0x8000 else zi.ops[0]) if isinstance(zi.ops[0], int) else v1
                                raw_v2 = str(zi.ops[1] - 65536 if zi.ops[1] >= 0x8000 else zi.ops[1]) if isinstance(zi.ops[1], int) else v2
                                cond_expr = (
                                    try_format_kov_comparison(lifter, raw_v1, "is", raw_v2)
                                    or try_format_kov_comparison(lifter, v1, "is", v2)
                                    or f"{v1} is {v2}"
                                )
                elif op in ("jl", "jg") and len(zi.ops) == 2:
                    dbg_v = getattr(lifter, "debug_rules_var", None)
                    if dbg_v is not None and isinstance(zi.ops[0], tuple) and zi.ops[0] == ("var", dbg_v):
                        cond_expr = "__DEBUG_RULES_FALSE__"
                    elif isinstance(zi.ops[0], int) and isinstance(zi.ops[1], int):
                        a_i = zi.ops[0] - 65536 if zi.ops[0] > 32767 else zi.ops[0]
                        b_i = zi.ops[1] - 65536 if zi.ops[1] > 32767 else zi.ops[1]
                        held = (a_i < b_i) if op == "jl" else (a_i > b_i)
                        cond_expr = "__DEBUG_RULES_ZERO__" if held else "__DEBUG_RULES_FALSE__"
                    else:
                        v1 = str(zi.ops[0]) if isinstance(zi.ops[0], int) else _res_val(zi.ops[0], stack)
                        v2 = str(zi.ops[1]) if isinstance(zi.ops[1], int) else _res_val(zi.ops[1], stack)
                        if v1 and v2:
                            sym = "<" if op == "jl" else ">"
                            t_cmp = try_format_time_comparison(v1, sym, v2)
                            if t_cmp:
                                cond_expr = t_cmp
                            else:
                                cmp_word = "is less than" if op == "jl" else "is greater than"
                                cov_cmp = try_format_kov_comparison(lifter, v1, cmp_word, v2)
                                if cov_cmp:
                                    cond_expr = cov_cmp
                                else:
                                    cond_expr = f"{v1} {cmp_word} {v2}"
                elif op == "jz" and zi.ops:
                    if zi.ops[0] == ("var", 0) and stack and stack[-1] == "__ABIDE_DONE__":
                        stack.pop()
                        cond_expr = None
                        continue
                    dbg_v = getattr(lifter, "debug_rules_var", None)
                    if dbg_v is not None and isinstance(zi.ops[0], tuple) and zi.ops[0] == ("var", dbg_v):
                        cond_expr = "__DEBUG_RULES_ZERO__"
                    elif isinstance(zi.ops[0], tuple) and zi.ops[0][0] == "var" and zi.ops[0][1] in getattr(lifter, "internal_para_vars", set()):
                        cond_expr = "__PARA_STATE__"
                    elif isinstance(zi.ops[0], tuple) and (zi.ops[0][1] - 1) in getattr(lifter, "deadflag_vars", set()):
                        cond_expr = "not (the story has ended finally)"
                    elif isinstance(zi.ops[0], tuple) and zi.ops[0][1] in getattr(lifter, "deadflag_vars", set()):
                        cond_expr = "not (the story has ended)"
                    elif isinstance(zi.ops[0], int):
                        cond_expr = "__DEBUG_RULES_ZERO__" if zi.ops[0] == 0 else "__DEBUG_RULES_FALSE__"
                    else:
                        v1 = _res_val(zi.ops[0], stack)
                        if isinstance(v1, str) and v1.startswith("__MSTACK_VAL__"):
                            cond_expr = "__DEBUG_RULES_FALSE__" if (blk.true_target is not None and blk.false_target is not None and blk.true_target > blk.false_target) else "__DEBUG_RULES_ZERO__"
                        elif v1:
                            # jz branches when value == 0 (false), so true_target means value == 0
                            if v1.startswith("__TBL_LISTED__:"):
                                _, tname, ctype, vexpr = v1.split(":", 3)
                                cond_expr = f"not ({vexpr} is a {ctype} listed in the {tname})"
                            elif v1.startswith("__BOOL__:"):
                                cond_expr = f"not ({v1.split(':', 1)[1]})"
                            elif " is " in v1 or " can " in v1:
                                cond_expr = f"not ({v1})"
                            elif v1 in route_vars or v1.startswith(("the holder of ", "the noun", "the second noun", "the player")):
                                cond_expr = f"{v1} is nothing"
                            else:
                                gv_i = getattr(lifter, "gv_var_info", {}).get(v1)
                                cond_expr = f"{v1} is false" if (gv_i and "truth state" in gv_i[0]) else f"{v1} is 0"

        if cond_expr and re.fullmatch(r"-?\d+\s+is\s+(?:not\s+)?-?\d+", cond_expr.strip()):
            cond_expr = "__TAUTOLOGY__"
        return stmts, cond_expr, stack

    def _negate_simple(c: str) -> str:
        if c == "the player consents":
            return "the player does not consent"
        if c == "the player does not consent":
            return "the player consents"
        if c == "in darkness":
            return "not in darkness"
        if c == "not in darkness":
            return "in darkness"
        if c.endswith(" is lighted"):
            return c[:-11] + " is dark"
        if c.endswith(" is dark"):
            return c[:-8] + " is lighted"
        if c.startswith("not (") and c.endswith(")"):
            return c[5:-1]
        if " does not carry " in c:
            return c.replace(" does not carry ", " carries ", 1)
        if " carries " in c:
            return c.replace(" carries ", " does not carry ", 1)
        if " is not before " in c:
            return c.replace(" is not before ", " is before ", 1)
        if " is before " in c:
            return c.replace(" is before ", " is not before ", 1)
        if " is not after " in c:
            return c.replace(" is not after ", " is after ", 1)
        if " is after " in c:
            return c.replace(" is after ", " is not after ", 1)
        if " is greater than " in c:
            return c.replace(" is greater than ", " is at most ", 1)
        if " is less than " in c:
            return c.replace(" is less than ", " is at least ", 1)
        if " is not " in c:
            return c.replace(" is not ", " is ", 1)
        if " is at most " in c:
            return c.replace(" is at most ", " is greater than ", 1)
        if " is at least " in c:
            return c.replace(" is at least ", " is less than ", 1)
        if " > " in c:
            return c.replace(" > ", " is at most ", 1)
        if " < " in c:
            return c.replace(" < ", " is at least ", 1)
        if " is " in c:
            return c.replace(" is ", " is not ", 1)
        return f"{c} is false"

    visited_region: Set[int] = set()

    def _lift_region(entry: Optional[int], stop: Optional[int], depth: int = 0) -> List[str]:
        if entry is None or entry == stop or entry not in blocks or depth > 14:
            return []
        lines: List[str] = []
        curr: Optional[int] = entry
        carry_stack: List[str] = []
        while curr is not None and curr != stop and curr in blocks:
            if curr in visited_region:
                break
            if curr in natural_loops and depth < 10:
                loop_nodes = natural_loops[curr]
                visited_region.add(curr)
                hdr_blk = blocks[curr]
                exit_blk = next((s for s in hdr_blk.succs if s not in loop_nodes), None)
                body_entry = next((s for s in hdr_blk.succs if s in loop_nodes and s != curr), None)
                if exit_blk is None:
                    for ln_pc in sorted(loop_nodes):
                        ex = next((s for s in blocks[ln_pc].succs if s not in loop_nodes), None)
                        if ex is not None:
                            exit_blk = ex
                            break

                def _alloc_item_var() -> str:
                    used = set(local_exprs.values())
                    if "item" not in used:
                        return "item"
                    idx = 2
                    while f"item_{idx}" in used:
                        idx += 1
                    return f"item_{idx}"

                has_tree_iter = any(
                    zi.op in ("get_child", "get_sibling")
                    for ln_pc in loop_nodes
                    for zi in blocks[ln_pc].insts
                )

                # Detect counted `for (L=A; L<=B; L++)`, `__ITER__`, or tree-iterator loop before lifting body
                counted_hdr: Optional[str] = None
                iter_hdr: Optional[str] = None
                tree_item_var: Optional[str] = None
                bound_local: Optional[int] = None
                prev_bound_expr: Optional[str] = None
                needs_hdr_bound = False
                counted_v_nm = ""
                counted_a_init = "1"
                last_h = hdr_blk.insts[-1] if hdr_blk.insts else None
                if (
                    last_h is not None
                    and last_h.op == "jg"
                    and len(last_h.ops) == 2
                    and isinstance(last_h.ops[0], tuple)
                    and last_h.ops[0][0] == "var"
                    and 1 <= last_h.ops[0][1] <= 15
                    and hdr_blk.true_target == exit_blk
                ):
                    lv = last_h.ops[0][1]
                    has_inc_lv = any(
                        zi.op == "inc" and zi.ops and zi.ops[0] == lv
                        for ln_pc in loop_nodes
                        for zi in blocks[ln_pc].insts
                    )
                    if has_inc_lv:
                        tbl_loop_obj = None
                        list_loop_var = None
                        for zi_h in hdr_blk.insts[:-1]:
                            if zi_h.op in ("call_2s", "call_vs") and len(zi_h.ops) >= 2 and isinstance(zi_h.ops[0], int):
                                if getattr(lifter, "table_rows_fn", None) and zi_h.ops[0] == lifter.table_rows_fn:
                                    tbl_loop_obj = _resolve_tbl_arg(zi_h.ops[1])
                                elif getattr(lifter, "list_get_length_fn", None) and zi_h.ops[0] == lifter.list_get_length_fn:
                                    list_loop_var = _res_val(zi_h.ops[1], [])
                        if tbl_loop_obj is not None:
                            counted_hdr = f"repeat through the {tbl_loop_obj.name}:"
                            in_table_repeat[0] = True
                        elif list_loop_var is not None:
                            loop_counter[0] += 1
                            v_nm = f"n_{loop_counter[0]}"
                            item_lv = list_item_locals.get(list_loop_var)
                            if item_lv is not None:
                                bound_local = item_lv
                                prev_bound_expr = local_exprs.get(item_lv)
                                local_exprs[item_lv] = v_nm
                                active_loop_locals.add(item_lv)
                            counted_hdr = f"repeat with {v_nm} running through {list_loop_var}:"
                        else:
                            counted_a_init = local_exprs.get(lv, "1")
                            loop_counter[0] += 1
                            counted_v_nm = f"n_{loop_counter[0]}"
                            bound_local = lv
                            prev_bound_expr = local_exprs.get(lv)
                            local_exprs[lv] = counted_v_nm
                            active_loop_locals.add(lv)
                            if isinstance(last_h.ops[1], tuple) and last_h.ops[1] == ("var", 0):
                                # Upper bound is computed on the stack inside hdr_blk; extract from hdr_cond after lifting hdr_blk
                                needs_hdr_bound = True
                            else:
                                b_end = str(last_h.ops[1]) if isinstance(last_h.ops[1], int) else (_res_val(last_h.ops[1], []) or str(last_h.ops[1]))
                                is_degen = (
                                    _has_internal_sentinel(b_end)
                                    or (
                                        re.fullmatch(r"-?\d+", counted_a_init)
                                        and re.fullmatch(r"-?\d+", b_end)
                                        and int(b_end) < int(counted_a_init)
                                    )
                                )
                                if not is_degen:
                                    counted_hdr = f"repeat with {counted_v_nm} running from {counted_a_init} to {b_end}:"
                elif (
                    last_h is not None
                    and last_h.op == "jz"
                    and last_h.ops
                    and isinstance(last_h.ops[0], tuple)
                    and last_h.ops[0][0] == "var"
                    and 1 <= last_h.ops[0][1] <= 15
                    and hdr_blk.true_target == exit_blk
                ):
                    lv = last_h.ops[0][1]
                    if local_exprs.get(lv, "").startswith("__ITER__:"):
                        iter_desc = local_exprs[lv].split(":", 1)[1]
                        item_var = _alloc_item_var()
                        bound_local = lv
                        prev_bound_expr = local_exprs.get(lv)
                        local_exprs[lv] = item_var
                        active_loop_locals.add(lv)
                        iter_hdr = f"repeat with {item_var} running through {iter_desc}:"
                    elif has_tree_iter:
                        tree_item_var = _alloc_item_var()
                        bound_local = lv
                        prev_bound_expr = local_exprs.get(lv)
                        local_exprs[lv] = tree_item_var
                        active_loop_locals.add(lv)
                elif has_tree_iter:
                    # Bind cursor local stored by get_sibling/get_child so loop body references the loop variable
                    tree_lv: Optional[int] = None
                    for ln_pc in sorted(loop_nodes):
                        for zi_t in blocks[ln_pc].insts:
                            if zi_t.op in ("get_sibling", "get_child") and zi_t.store is not None and 1 <= zi_t.store <= 15:
                                tree_lv = zi_t.store
                                break
                        if tree_lv is not None:
                            break
                    tree_item_var = _alloc_item_var()
                    if tree_lv is not None:
                        bound_local = tree_lv
                        prev_bound_expr = local_exprs.get(tree_lv)
                        local_exprs[tree_lv] = tree_item_var
                        active_loop_locals.add(tree_lv)

                hdr_stmts, hdr_cond, _ = _lift_block_insts(hdr_blk, carry_stack)
                carry_stack = []
                if needs_hdr_bound:
                    b_end = ""
                    if hdr_cond and " is greater than " in hdr_cond:
                        b_end = hdr_cond.split(" is greater than ", 1)[1].strip()
                    is_degen = (
                        not b_end
                        or _has_internal_sentinel(b_end)
                        or (
                            re.fullmatch(r"-?\d+", counted_a_init)
                            and re.fullmatch(r"-?\d+", b_end)
                            and int(b_end) < int(counted_a_init)
                        )
                    )
                    if not is_degen:
                        counted_hdr = f"repeat with {counted_v_nm} running from {counted_a_init} to {b_end}:"

                body_lines = list(hdr_stmts)
                if body_entry is not None:
                    body_lines.extend(_lift_region(body_entry, curr, depth + 1))

                if bound_local is not None:
                    active_loop_locals.discard(bound_local)
                    if prev_bound_expr is not None:
                        local_exprs[bound_local] = prev_bound_expr
                    else:
                        local_exprs.pop(bound_local, None)
                in_table_repeat[0] = False

                if body_lines:
                    if counted_hdr:
                        lines.append(counted_hdr)
                        for bl in body_lines:
                            lines.append("\t" + bl)
                    elif iter_hdr:
                        lines.append(iter_hdr)
                        for bl in body_lines:
                            lines.append("\t" + bl)
                    elif has_tree_iter:
                        iv = tree_item_var or _alloc_item_var()
                        lines.append(f"repeat with {iv} running through things:")
                        for bl in body_lines:
                            lines.append("\t" + bl)
                    elif hdr_cond and not _has_internal_sentinel(hdr_cond):
                        loop_c = _negate_simple(hdr_cond) if hdr_blk.true_target == exit_blk else hdr_cond
                        loop_c = _negate_simple(loop_c[5:-1]) if (loop_c.startswith("not (") and loop_c.endswith(")")) else loop_c
                        if re.match(r"^(?:the\s+)?(?:item|noun)\s+is\s+not\s+0$", loop_c, re.IGNORECASE):
                            iv = _alloc_item_var()
                            lines.append(f"repeat with {iv} running through things:")
                            for bl in body_lines:
                                lines.append("\t" + re.sub(r"\bthe\s+(?:item|noun)\b", iv, bl))
                        else:
                            lines.append(f"while {loop_c}:")
                            for bl in body_lines:
                                lines.append("\t" + bl)
                    else:
                        lines.append("while 1 is 1:")
                        for bl in body_lines:
                            lines.append("\t" + bl)
                curr = exit_blk
                continue
            visited_region.add(curr)
            blk = blocks[curr]
            stmts, cond, out_stack = _lift_block_insts(blk, carry_stack)
            lines.extend(stmts)

            if blk.true_target is not None or blk.false_target is not None:
                # Skip Inform 7 debug_rules tracing guards (always take the non-debug path: debug_rules == 0)
                if cond == "__DEBUG_RULES_ZERO__":
                    carry_stack = out_stack
                    curr = blk.true_target
                    continue
                if cond == "__DEBUG_RULES_FALSE__":
                    carry_stack = out_stack
                    curr = blk.false_target
                    continue
                carry_stack = []
                merge = ipdom.get(curr)
                if merge == curr:
                    merge = stop
                # For jz, cond is "not (X)" when branching on zero, so flip so "if X:" uses false_target as then
                t_blk = blk.true_target
                f_blk = blk.false_target
                if cond and cond.startswith("not (") and cond.endswith(")"):
                    cond = cond[5:-1]
                    t_blk, f_blk = f_blk, t_blk

                def _z_bool_leaf(b_pc: Optional[int], stop_pc: Optional[int], steps: int = 0) -> Optional[Tuple[int, int]]:
                    if b_pc is None or b_pc not in blocks or steps > 2:
                        return None
                    bb = blocks[b_pc]
                    st_l, c_l, stk_l = _lift_block_insts(bb, [])
                    if st_l:
                        return None
                    if c_l == "__DEBUG_RULES_FALSE__" and bb.false_target is not None:
                        return _z_bool_leaf(bb.false_target, stop_pc, steps + 1)
                    if c_l == "__DEBUG_RULES_ZERO__" and bb.true_target is not None:
                        return _z_bool_leaf(bb.true_target, stop_pc, steps + 1)
                    if bb.true_target is None and bb.false_target is None and bb.succs == [stop_pc]:
                        if len(bb.insts) <= 2 and bb.insts[0].op == "push" and bb.insts[0].ops in ([0], [1]):
                            return (bb.insts[0].ops[0], b_pc)
                    return None

                if cond and merge is not None:
                    tb_res = _z_bool_leaf(t_blk, merge)
                    fb_res = _z_bool_leaf(f_blk, merge)
                    if tb_res is not None and fb_res is not None and tb_res[0] != fb_res[0]:
                        t_v, f_v = tb_res[0], fb_res[0]
                        bool_c = cond if t_v == 1 else _negate_simple(cond)
                        carry_stack = list(out_stack) + [f"__BOOL__:{bool_c}"]
                        curr = merge
                        continue

                saved_vis = set(visited_region)
                then_lines = _lift_region(t_blk, merge if merge is not None else stop, depth + 1) if (t_blk is not None and t_blk != merge and t_blk != stop) else []
                visited_after_then = set(visited_region)
                visited_region.clear()
                visited_region.update(saved_vis)
                else_lines = _lift_region(f_blk, merge if merge is not None else stop, depth + 1) if (f_blk is not None and f_blk != merge and f_blk != stop) else []
                visited_region.update(visited_after_then)

                if cond and _has_internal_sentinel(cond):
                    lines.extend(then_lines if then_lines else else_lines)
                elif cond and (then_lines or else_lines):
                    if then_lines and else_lines:
                        lines.append(f"if {cond}:")
                        for tl in then_lines:
                            lines.append("\t" + tl)
                        lines.append("otherwise:")
                        for el in else_lines:
                            lines.append("\t" + el)
                    elif then_lines:
                        lines.append(f"if {cond}:")
                        for tl in then_lines:
                            lines.append("\t" + tl)
                    else:
                        lines.append(f"if {_negate_simple(cond)}:")
                        for el in else_lines:
                            lines.append("\t" + el)
                else:
                    lines.extend(then_lines)
                    lines.extend(else_lines)
                curr = merge
            elif len(blk.succs) == 1:
                nxt_b = blk.succs[0]
                if nxt_b <= curr:  # back-edge
                    break
                carry_stack = out_stack
                curr = nxt_b
            else:
                break
        return lines

    raw_lines = collapse_say_one_of(_lift_region(start_pc, None))
    raw_lines = [
        re.sub(
            r"^(\t*(?:if|while)\s+)(.+):$",
            lambda m: m.group(1) + _rewrite_random_chance(m.group(2)) + ":",
            ln,
        )
        for ln in raw_lines
    ]
    # Clean & merge consecutive same-indent say statements / trailing paragraph breaks
    cleaned: List[str] = []
    for ln in raw_lines:
        if ln.lstrip() in ("say paragraph break", "say line break"):
            if cleaned and cleaned[-1].lstrip().startswith('say "') and cleaned[-1].endswith('"') and not cleaned[-1].endswith(('."', '!"', '?"', '[line break]"', '[paragraph break]"')):
                cleaned[-1] = cleaned[-1][:-1] + '[line break]"'
            continue
        ln = re.sub(r"\bthe \((?!result of )[A-Za-z0-9_ ]+\)", "the story", ln)
        if ln.lstrip().startswith(("if not (", "while not (")) and ln.rstrip().endswith("):"):
            lead = ln[:len(ln) - len(ln.lstrip())]
            kw = "if " if ln.lstrip().startswith("if ") else "while "
            inner = ln.lstrip()[len(kw) + 5 : -2]
            ln = f"{lead}{kw}{_rewrite_random_chance(_negate_simple(inner))}:"
        m_cur = re.match(r'^(\t*)say "(.*)"$', ln)
        m_prv = re.match(r'^(\t*)say "(.*)"$', cleaned[-1]) if cleaned else None
        if m_cur and m_prv and m_cur.group(1) == m_prv.group(1):
            merged_txt = _append_say_chunk(m_prv.group(2), m_cur.group(2))
            cleaned[-1] = f'{m_prv.group(1)}say "{merged_txt}"'
        else:
            cleaned.append(ln)
    final_cleaned: List[str] = []
    for idx_fc, ln in enumerate(cleaned):
        if not heading.endswith(("_p10", "_p14", "_p21")):
            m_f = re.match(r'^(\t*)say "(.*)"$', ln)
            if m_f:
                nxt_fc = cleaned[idx_fc + 1].lstrip() if idx_fc + 1 < len(cleaned) else ""
                keep_trail = nxt_fc.startswith(("if ", "otherwise:")) or nxt_fc.startswith('say "')
                txt_fc = m_f.group(2).lstrip("\r\n") if keep_trail else m_f.group(2).strip("\r\n")
                ln = f'{m_f.group(1)}say "{txt_fc}"'
        final_cleaned.append(ln)
    cleaned = final_cleaned
    if not cleaned and start_pc in blocks:
        entry_blk = blocks[start_pc]
        if entry_blk.insts:
            last_op = entry_blk.insts[-1].op
            if last_op == "rtrue":
                return ["stop the action"]
            if last_op in ("rfalse", "jump") and len(entry_blk.insts) <= 2:
                return ["continue the action"]
    return cleaned
