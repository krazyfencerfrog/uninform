"""
General Basic-Block CFG, Dominator/Loop, and Post-Dominator Lifter for Glulx Bytecode.

Mirrors uninform/zcode_cfg.py for Glulx routines:
1. Splits disassembled GlulxInstruction streams into basic blocks using branch/jump targets.
2. Computes forward dominators (natural loops) and Cooper-Harvey-Kennedy immediate post-dominators (if / otherwise merge points).
3. Tracks a symbolic Glulx stack and lifts structured `if / otherwise:`, `while ...:`, text output, arithmetic, and Glk screen/multimedia calls.
"""

from dataclasses import dataclass, field
import re
import struct
from typing import Any, Dict, List, Optional, Set, Tuple


BRANCH_OPS = {"jz", "jnz", "jeq", "jne", "jlt", "jgt", "jle", "jge", "jltu", "jgeu", "jgtu", "jleu", "jfeq", "jfne", "jflt", "jfle", "jfgt", "jfge", "jisnan", "jisinf"}
TERM_OPS = {"return", "tailcall", "quit", "restart", "throw"}


@dataclass
class GlulxBasicBlock:
    start_addr: int
    insts: List[Any] = field(default_factory=list)
    succs: List[int] = field(default_factory=list)
    true_target: Optional[int] = None
    false_target: Optional[int] = None


def _branch_target_addr(inst: Any, next_addr: int) -> Optional[int]:
    """Compute Glulx relative branch target address (offset 0/1 = return false/true, else next_addr + offset - 2)."""
    if not inst.operands:
        return None
    off_op = inst.operands[-1]
    if getattr(off_op, "kind", None) != "const":
        return None
    off = off_op.val
    if off in (0, 1):
        return None  # Glulx branch-to-return-0/1
    if off >= 0x80000000:
        off -= 0x100000000
    return next_addr + off - 2


def build_glulx_cfg(instructions: List[Any]) -> Tuple[Dict[int, GlulxBasicBlock], List[int]]:
    """Build a basic-block CFG from a list of disassembled GlulxInstruction objects."""
    if not instructions:
        return {}, []
    addr_to_idx = {inst.addr: i for i, inst in enumerate(instructions)}
    leaders: Set[int] = {instructions[0].addr}

    for i, inst in enumerate(instructions):
        next_addr = instructions[i + 1].addr if i + 1 < len(instructions) else inst.addr + 4
        if inst.name in BRANCH_OPS:
            tgt = _branch_target_addr(inst, next_addr)
            if tgt is not None and tgt in addr_to_idx:
                leaders.add(tgt)
            if i + 1 < len(instructions):
                leaders.add(next_addr)
        elif inst.name == "jump":
            tgt = _branch_target_addr(inst, next_addr)
            if tgt is not None and tgt in addr_to_idx:
                leaders.add(tgt)
            if i + 1 < len(instructions):
                leaders.add(next_addr)
        elif inst.name in TERM_OPS:
            if i + 1 < len(instructions):
                leaders.add(next_addr)

    sorted_leaders = sorted(leaders)
    blocks: Dict[int, GlulxBasicBlock] = {a: GlulxBasicBlock(start_addr=a) for a in sorted_leaders}
    cur_leader = sorted_leaders[0]
    for inst in instructions:
        if inst.addr in blocks:
            cur_leader = inst.addr
        blocks[cur_leader].insts.append(inst)

    for idx_b, b_addr in enumerate(sorted_leaders):
        blk = blocks[b_addr]
        if not blk.insts:
            continue
        last = blk.insts[-1]
        next_b_addr = sorted_leaders[idx_b + 1] if idx_b + 1 < len(sorted_leaders) else last.addr + 4
        if last.name in TERM_OPS:
            continue
        elif last.name == "jump":
            tgt = _branch_target_addr(last, next_b_addr)
            if tgt is not None and tgt in blocks:
                blk.succs.append(tgt)
        elif last.name in BRANCH_OPS:
            tgt = _branch_target_addr(last, next_b_addr)
            if tgt is not None and tgt in blocks:
                blk.true_target = tgt
                blk.succs.append(tgt)
            if next_b_addr in blocks:
                blk.false_target = next_b_addr
                if next_b_addr not in blk.succs:
                    blk.succs.append(next_b_addr)
        else:
            if next_b_addr in blocks:
                blk.succs.append(next_b_addr)

    return blocks, sorted_leaders


def compute_glulx_postdominators(blocks: Dict[int, GlulxBasicBlock]) -> Dict[int, Optional[int]]:
    """Compute immediate post-dominators via iterative dataflow."""
    EXIT = -1
    nodes = set(blocks.keys()) | {EXIT}
    pdom: Dict[int, Set[int]] = {n: set(nodes) for n in nodes}
    pdom[EXIT] = {EXIT}

    changed = True
    while changed:
        changed = False
        for n in blocks:
            succs = blocks[n].succs if blocks[n].succs else [EXIT]
            valid = [pdom[s] for s in succs if s in pdom]
            new_set = (set.intersection(*valid) if valid else {EXIT}) | {n}
            if new_set != pdom[n]:
                pdom[n] = new_set
                changed = True

    ipdom: Dict[int, Optional[int]] = {}
    for n in blocks:
        strict = pdom[n] - {n}
        best = None
        best_sz = -1
        for d in strict:
            sz = len(pdom[d])
            if sz > best_sz:
                best_sz = sz
                best = d
        ipdom[n] = None if best == EXIT else best
    return ipdom


def find_glulx_natural_loops(blocks: Dict[int, GlulxBasicBlock], entry: int) -> Dict[int, Set[int]]:
    """Find natural loops keyed by loop header address."""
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


def _safe_str(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    s = re.sub(r"\n{2,}", "[paragraph break]", s)
    s = s.replace("\n", "[line break]")
    return s.replace('"', "'")



def _classify_containment_helper(lifter: Any, fn_addr: int) -> Optional[str]:
    """Identify Inform 7 WorldModel.i6t CarrierOf / WearerOf helpers in Glulx."""
    cache = getattr(lifter, "_containment_helper_cache", None)
    if cache is None:
        cache = {}
        lifter._containment_helper_cache = cache
    if fn_addr in cache:
        return cache[fn_addr]

    ramstart = getattr(lifter, "ramstart", 0)
    if fn_addr <= 0 or (ramstart and fn_addr >= ramstart):
        cache[fn_addr] = None
        return None

    if hasattr(lifter, "_is_holder_of_routine") and lifter._is_holder_of_routine(fn_addr):
        cache[fn_addr] = "__HOLDER__"
        return "__HOLDER__"

    of_class_addr = getattr(lifter, "of_class_addr", None)
    if not of_class_addr:
        cache[fn_addr] = None
        return None

    story_loc = getattr(lifter, "story", None)
    room_class_addrs = {
        o.addr for o in getattr(story_loc, "objects", [])
        if getattr(o, "short_name", "") == "K1_room"
    }
    if room_class_addrs:
        sub_loc = lifter.disassemble_routine(fn_addr, max_instructions=25)
        if sub_loc and len(sub_loc) <= 22 and not any(si.name in ("streamstr", "streamchar") for si in sub_loc):
            if any(
                si.name == "callfii"
                and len(si.operands) >= 3
                and si.operands[0].kind == "const"
                and si.operands[0].val == of_class_addr
                and si.operands[1].kind == "local"
                and si.operands[1].val == 0
                and si.operands[2].kind == "const"
                and si.operands[2].val in room_class_addrs
                for si in sub_loc
            ):
                cache[fn_addr] = "__LOCATION__"
                return "__LOCATION__"

    story = getattr(lifter, "story", None)
    person_class_addrs = {
        o.addr for o in getattr(story, "objects", [])
        if getattr(o, "short_name", "") == "K8_person"
    }
    if not person_class_addrs:
        cache[fn_addr] = None
        return None

    insts = lifter.disassemble_routine(fn_addr, max_instructions=35)
    has_parent_aload = False
    has_person_check = False
    worn_branch: Optional[str] = None
    for i, ins in enumerate(insts):
        if ins.name == "aload" and len(ins.operands) >= 2 and ins.operands[1].kind == "const" and ins.operands[1].val == 5:
            has_parent_aload = True
        elif (
            ins.name == "callfii"
            and len(ins.operands) >= 3
            and ins.operands[0].kind == "const"
            and ins.operands[0].val == of_class_addr
            and ins.operands[2].kind == "const"
            and ins.operands[2].val in person_class_addrs
        ):
            has_person_check = True
        elif ins.name == "aloadbit" and i + 1 < len(insts) and insts[i + 1].name in ("jnz", "jz"):
            worn_branch = insts[i + 1].name

    if has_parent_aload and has_person_check and worn_branch == "jnz":
        res = "__CARRIER__"
    elif has_parent_aload and has_person_check and worn_branch == "jz":
        res = "__WEARER__"
    else:
        res = None
    cache[fn_addr] = res
    return res


def _classify_rguard_glulx(lifter: Any, fn_addr: int) -> Optional[Tuple[str, str, str]]:
    """Classify Inform 7 RGuard_f0_* / RGuard_T_* / RGuard_MT_* / RGuard_MF_* routines in Glulx."""
    cache = getattr(lifter, "_rguard_cache", None)
    if cache is None:
        cache = {}
        lifter._rguard_cache = cache
    if fn_addr in cache:
        return cache[fn_addr]
    ram_s = getattr(lifter, "ramstart", 0)
    rel_props = getattr(lifter, "rel_prop_to_verb", {})
    rel_recs = getattr(lifter, "rel_rec_to_verb", {})
    res: Optional[Tuple[str, str, str]] = None
    if (rel_props or rel_recs) and 0x100 <= fn_addr < ram_s and hasattr(lifter, "disassemble_routine"):
        sub = lifter.disassemble_routine(fn_addr, max_instructions=25, strict_return=False)
        of_cls = getattr(lifter, "of_class_addr", None)
        has_of_class = any(si.name == "callfii" and si.operands and si.operands[0].kind == "const" and si.operands[0].val == of_cls for si in sub)
        if has_of_class:
            # 1. RGuard_f0_*: reads relation storage property ID
            for si in sub:
                if si.name == "callfii" and len(si.operands) >= 3 and si.operands[2].kind == "const" and si.operands[2].val in rel_props:
                    vi, v3 = rel_props[si.operands[2].val]
                    res = ("follow", vi, v3)
                    break
            # 2. RGuard_T_* / RGuard_MT_* / RGuard_MF_*: passes Rel_Record addr to Relation_*VtoV
            if res is None:
                found_rec: Optional[Tuple[str, str]] = None
                has_rtp = False
                inner_call: Optional[int] = None
                for si in sub:
                    if si.name == "copy" and len(si.operands) >= 2 and si.operands[0].kind == "const":
                        if si.operands[0].val in rel_recs:
                            found_rec = rel_recs[si.operands[0].val]
                        elif si.operands[0].val == 62:
                            has_rtp = True
                    elif si.name == "call" and len(si.operands) >= 3 and si.operands[0].kind == "const" and si.operands[1].kind == "const" and si.operands[1].val == 4:
                        if inner_call is None:
                            inner_call = si.operands[0].val
                if found_rec is not None:
                    vi, v3 = found_rec
                    if not has_rtp:
                        res = ("test", vi, v3)
                    elif inner_call is not None:
                        inner_sub = lifter.disassemble_routine(inner_call, max_instructions=60, strict_return=False)
                        has_bitor = any(ik.name == "bitor" for ik in inner_sub)
                        res = ("assert", vi, v3) if has_bitor else ("deassert", vi, v3)
    cache[fn_addr] = res
    return res


def _classify_prop_helper_glulx(lifter: Any, fn_addr: int) -> Optional[Tuple[str, str]]:
    """Detect Inform 7 Prop_* containment count / universal quantifier / iterator routines in Glulx."""
    cache = getattr(lifter, "_prop_helper_cache", None)
    if cache is None:
        cache = {}
        lifter._prop_helper_cache = cache
    if fn_addr in cache:
        return cache[fn_addr]
    ram_s = getattr(lifter, "ramstart", 0)
    res: Optional[Tuple[str, str]] = None
    if 0x100 <= fn_addr < ram_s and hasattr(lifter, "disassemble_routine"):
        sub = lifter.disassemble_routine(fn_addr, max_instructions=45, strict_return=False)
        objs_by_addr = getattr(lifter.story, "objects_by_addr", {})
        one_arg: Dict[int, int] = {}
        container_obj: Optional[str] = None
        for si in sub:
            if si.name == "callfi" and len(si.operands) >= 3 and si.operands[0].kind == "const" and si.operands[1].kind == "const":
                one_arg[si.operands[0].val] = si.operands[1].val
            elif si.name == "callfii" and len(si.operands) >= 4 and si.operands[0].kind == "const" and si.operands[1].kind == "const":
                if si.operands[0].val in one_arg and one_arg[si.operands[0].val] == si.operands[1].val:
                    c_addr = si.operands[1].val
                    if c_addr in objs_by_addr:
                        sn = (objs_by_addr[c_addr].short_name or "").strip()
                        if sn:
                            container_obj = f"the {sn.lower()}" if not sn.lower().startswith(("the ", "a ", "an ")) else sn.lower()
                            break
        if container_obj:
            from uninform.model import canonical_kind_name
            from uninform.zcode_cfg import _pluralize_kind
            kind_name = "thing"
            of_cls = getattr(lifter, "of_class_addr", None)
            adj_name: Optional[str] = None
            attr_helpers = getattr(lifter, "test_attr_helpers", {})
            inc_count = 0
            ret_const_1 = False
            ret_const_0 = False
            ret_loc0 = False
            ret_other_loc = False
            for si in sub:
                if si.name == "callfii" and len(si.operands) >= 3 and si.operands[0].kind == "const" and si.operands[0].val == of_cls and si.operands[2].kind == "const":
                    cls_obj = objs_by_addr.get(si.operands[2].val)
                    if cls_obj and cls_obj.short_name:
                        raw_k = re.sub(r"^K\d+_", "", cls_obj.short_name)
                        kind_name = canonical_kind_name(raw_k, getattr(lifter.model, "custom_kinds", ()) if getattr(lifter, "model", None) else ())
                elif si.name == "callfi" and len(si.operands) >= 2 and si.operands[0].kind == "const" and si.operands[0].val in attr_helpers:
                    aid = attr_helpers[si.operands[0].val]
                    an = getattr(lifter, "attr_id_to_name", {}).get(aid, "")
                    if an:
                        adj_name = an
                elif si.name == "add" and len(si.operands) >= 3 and si.operands[0].kind == "local" and si.operands[1].kind == "const" and si.operands[1].val == 1 and si.operands[2].kind == "local" and si.operands[2].val == si.operands[0].val:
                    inc_count += 1
                elif si.name == "return" and si.operands:
                    rop = si.operands[0]
                    if rop.kind == "const" and rop.val == 1:
                        ret_const_1 = True
                    elif rop.kind == "const" and rop.val == 0:
                        ret_const_0 = True
                    elif rop.kind == "local" and rop.val == 0:
                        ret_loc0 = True
                    elif rop.kind == "local" and rop.val > 0:
                        ret_other_loc = True
            if ret_loc0 and ret_const_0 and inc_count == 0:
                res = ("iter", f"{_pluralize_kind(kind_name)} in {container_obj}")
            elif inc_count == 1 and ret_other_loc and not ret_const_1:
                res = ("count", f"the number of {_pluralize_kind(kind_name)} in {container_obj}")
            elif inc_count >= 2 and ret_const_1 and ret_const_0 and adj_name:
                res = ("every", f"every {kind_name} in {container_obj} is {adj_name}")
    cache[fn_addr] = res
    return res


def _is_print_snippet_glulx(lifter: Any, fn_addr: int) -> bool:
    """Detect Inform 7 PrintSnippet(snippet): divides and mods local_0 by 100 (0x64)."""
    cache = getattr(lifter, "_print_snippet_cache", None)
    if cache is None:
        cache = {}
        lifter._print_snippet_cache = cache
    if fn_addr in cache:
        return cache[fn_addr]
    ram_s = getattr(lifter, "ramstart", 0)
    res = False
    if 0x100 <= fn_addr < ram_s and hasattr(lifter, "disassemble_routine"):
        sub = lifter.disassemble_routine(fn_addr, max_instructions=10, strict_return=False)
        has_div100 = any(si.name == "div" and len(si.operands) >= 2 and si.operands[1].kind == "const" and si.operands[1].val == 100 for si in sub)
        has_mod100 = any(si.name == "mod" and len(si.operands) >= 2 and si.operands[1].kind == "const" and si.operands[1].val == 100 for si in sub)
        res = has_div100 and has_mod100
    cache[fn_addr] = res
    return res


def _extract_consult_grammar_words_glulx(lifter: Any, fn_addr: int) -> Optional[str]:
    """Extract matched dictionary words from a Consult_Grammar_* routine in Glulx."""
    ram_s = getattr(lifter, "ramstart", 0)
    data = getattr(lifter, "data", b"")
    if not (0x100 <= fn_addr < ram_s) or not hasattr(lifter, "disassemble_routine"):
        return None
    sub = lifter.disassemble_routine(fn_addr, max_instructions=30, strict_return=False)
    words: List[str] = []
    for si in sub:
        if si.name in ("jeq", "jne") and len(si.operands) >= 2:
            for op_v in si.operands[:2]:
                if op_v.kind == "const" and ram_s <= op_v.val < len(data) - 10 and data[op_v.val] == 0x60:
                    w = data[op_v.val + 1 : op_v.val + 10].decode("latin1", errors="replace").rstrip("\x00").strip().lower()
                    if w:
                        words.append(w)
    return " ".join(words) if words else None


def _is_test_visibility_glulx(lifter: Any, fn_addr: int) -> bool:
    """Detect Inform 7 TestVisibility(actor, obj): checks aloadb 0x70 and ends with callfii(TestScope, local_4, local_0)."""
    cache = getattr(lifter, "_test_vis_cache", None)
    if cache is None:
        cache = {}
        lifter._test_vis_cache = cache
    if fn_addr in cache:
        return cache[fn_addr]
    ram_s = getattr(lifter, "ramstart", 0)
    res = False
    if 0x100 <= fn_addr < ram_s and hasattr(lifter, "disassemble_routine"):
        sub = lifter.disassemble_routine(fn_addr, max_instructions=25, strict_return=False)
        has_70 = any(
            si.name == "jne" and len(si.operands) >= 2 and si.operands[1].kind == "const" and si.operands[1].val == 0x70
            for si in sub
        )
        has_swap_call = any(
            si.name == "callfii" and len(si.operands) >= 4
            and si.operands[1].kind == "local" and si.operands[1].val == 4
            and si.operands[2].kind == "local" and si.operands[2].val == 0
            for si in sub
        )
        res = has_70 and has_swap_call
    cache[fn_addr] = res
    return res


def _is_integer_remainder_glulx(lifter: Any, fn_addr: int) -> bool:
    """Detect Inform 7 IntegerRemainder(A, B) helper in Glulx."""
    cache = getattr(lifter, "_int_rem_cache", None)
    if cache is None:
        cache = {}
        lifter._int_rem_cache = cache
    if fn_addr in cache:
        return cache[fn_addr]
    ram_s = getattr(lifter, "ramstart", 0)
    res = False
    if 0x100 <= fn_addr < ram_s and hasattr(lifter, "disassemble_routine"):
        sub = lifter.disassemble_routine(fn_addr, max_instructions=15, strict_return=False)
        has_mod = any(
            si.name == "mod" and not (len(si.operands) >= 2 and si.operands[1].kind == "const" and si.operands[1].val == 1440)
            for si in sub
        )
        has_str = any(si.name in ("streamstr", "streamchar") for si in sub)
        res = has_mod and not has_str and len(sub) <= 12
    cache[fn_addr] = res
    return res


def _is_glulx_user_phrase(lifter: Any, fn_addr: int) -> bool:
    """Return True if fn_addr looks like a user-defined To say / To phrase rather than kit/debug boilerplate."""
    cache = getattr(lifter, "_user_phrase_cache", None)
    if cache is None:
        cache = {}
        lifter._user_phrase_cache = cache
    if fn_addr in cache:
        return cache[fn_addr]
    ram_s = getattr(lifter, "ramstart", 0)
    res = False
    if 0x100 <= fn_addr < ram_s and hasattr(lifter, "disassemble_routine"):
        sub = lifter.disassemble_routine(fn_addr, max_instructions=25, strict_return=False)
        if sub:
            strs = [
                getattr(lifter.story, "all_strings", {}).get(si.operands[0].val, "")
                for si in sub
                if si.name == "streamstr" and si.operands and si.operands[0].kind == "const"
            ]
            is_debug_or_rtp = any(
                s.startswith(("[Rule ", "*** Run-time problem", "*** Fatal"))
                for s in strs
            )
            has_visible_effect = any(
                si.name in ("streamstr", "streamnum", "streamchar", "astore")
                for si in sub
            )
            res = has_visible_effect and not is_debug_or_rtp
    cache[fn_addr] = res
    return res


def _is_random_range_glulx(lifter: Any, fn_addr: int, _depth: int = 0) -> bool:
    """Detect Inform 7 GenerateRandomNumber(A, B) / R_DecimalNumber(A, B) in Glulx."""
    cache = getattr(lifter, "_rand_range_cache", None)
    if cache is None:
        cache = {}
        lifter._rand_range_cache = cache
    if fn_addr in cache:
        return cache[fn_addr]
    ram_s = getattr(lifter, "ramstart", 0)
    res = False
    if _depth <= 2 and 0x100 <= fn_addr < ram_s and hasattr(lifter, "disassemble_routine"):
        sub = lifter.disassemble_routine(fn_addr, max_instructions=22, strict_return=False)
        has_rand = any(si.name == "random" for si in sub)
        has_str = any(si.name in ("streamstr", "streamchar") for si in sub)
        if has_rand and not has_str:
            res = True
        elif not has_str and len(sub) <= 8:
            sub_calls = [
                si.operands[0].val for si in sub
                if si.name in ("callf", "callfi", "callfii", "callfiii")
                and si.operands and si.operands[0].kind == "const" and si.operands[0].val != fn_addr
            ]
            if len(sub_calls) == 1:
                res = _is_random_range_glulx(lifter, sub_calls[0], _depth + 1)
    cache[fn_addr] = res
    return res


def _classify_soo_glulx(lifter: Any, fn_addr: int) -> Optional[str]:
    """Classify Inform 7 I7_SOO_* say-one-of helper routines in Glulx."""
    cache = getattr(lifter, "_soo_cache", None)
    if cache is None:
        cache = {}
        lifter._soo_cache = cache
    if fn_addr in cache:
        return cache[fn_addr]
    ram_s = getattr(lifter, "ramstart", 0)
    res: Optional[str] = None
    if 0x100 <= fn_addr < ram_s and hasattr(lifter, "disassemble_routine"):
        sub = lifter.disassemble_routine(fn_addr, max_instructions=35, strict_return=False)
        ops = [si.name for si in sub]
        if any(si.name in ("streamstr", "streamchar") for si in sub):
            res = None
        elif len(sub) <= 8 and "add" in ops and ("jle" in ops or "jgt" in ops) and "random" not in ops:
            if any(si.name == "copy" and len(si.operands) >= 2 and si.operands[0].kind == "const" and si.operands[0].val == 1 and si.operands[1].kind == "local" and si.operands[1].val == 0 for si in sub):
                res = "cycling"
            elif any(si.name == "copy" and len(si.operands) >= 2 and si.operands[0].kind == "local" and si.operands[0].val == 4 and si.operands[1].kind == "local" and si.operands[1].val == 0 for si in sub):
                res = "stopping"
        elif any(any(o.kind == "const" and o.val == 31973 for o in si.operands) for si in sub):
            res = "in random order"
        elif "random" in ops and len(sub) <= 20 and not any(o in ("add", "sub") for o in ops):
            has_back = any(
                si.name in ("jeq", "jne", "jlt", "jgt", "jle", "jge", "jz", "jnz", "jump")
                and si.operands and si.operands[-1].kind == "const" and si.operands[-1].val < 0
                for si in sub
            )
            res = "at random" if has_back else "purely at random"
    cache[fn_addr] = res
    return res


def lift_glulx_routine_via_cfg(lifter: Any, heading: str, instructions: List[Any]) -> List[str]:
    """Lift a Glulx routine instruction sequence using basic-block CFG, post-dominators, and natural loops."""
    # Unwrap thin MStack/frame wrapper (e.g. When play begins allocating local text frames and calling inner body)
    if instructions and len(instructions) <= 12 and not any(i.name in ("streamstr", "streamnum", "streamchar", "streamunichar") for i in instructions):
        _inner_calls = [
            i.operands[0].val
            for i in instructions
            if i.name == "callf" and len(i.operands) == 2 and i.operands[0].kind == "const" and i.operands[1].kind == "local"
        ]
        if len(_inner_calls) == 1 and hasattr(lifter, "disassemble_routine"):
            _inner_insts = lifter.disassemble_routine(_inner_calls[0], max_instructions=250)
            if _inner_insts:
                instructions = _inner_insts
    blocks, order = build_glulx_cfg(instructions)
    if not blocks or not order:
        return []
    entry = order[0]
    ipdom = compute_glulx_postdominators(blocks)
    natural_loops = find_glulx_natural_loops(blocks, entry)
    local_tables: Dict[int, Any] = {}
    ram_tables: Dict[int, Any] = {}
    local_exprs: Dict[int, str] = {}
    temp_ram_exprs: Dict[int, str] = {}
    route_vars: Set[str] = set()
    route_counter = [0]
    loop_counter = [0]
    active_loop_locals: Set[int] = set()
    list_item_locals: Dict[str, int] = {}
    chosen_table_rows: Dict[int, Any] = {}
    in_table_repeat = [False]
    m_called_hdr = re.search(r"\(\s*called\s+(?:the\s+)?([a-zA-Z0-9_\-\s]+?)\s*\)", heading, re.I)
    called_var_name = f"the {m_called_hdr.group(1).strip()}" if m_called_hdr else None
    param_names: Dict[int, str] = {}
    for idx_mp, m_p in enumerate(re.finditer(r"\(\s*([a-zA-Z0-9_\-]+)\s+-\s+a", heading)):
        param_names[idx_mp * 4] = m_p.group(1).strip()

    def _res_obj(op: Any) -> Optional[str]:
        if isinstance(op, str):
            return op
        if hasattr(lifter, "resolve_object_name") and hasattr(lifter, "var_player_addr"):
            nm_o = lifter.resolve_object_name(op, heading)
            if nm_o:
                return nm_o
        if op.kind in ("const", "ram"):
            objs = getattr(lifter.story, "objects_by_addr", {})
            if op.val in objs:
                sn = objs[op.val].short_name or objs[op.val].hardware_name
                if sn and not sn.startswith("("):
                    return sn if sn in ("player", "yourself") else f"the {sn}"
        return None

    def _fmt_op(op: Any, stack: List[Any]) -> str:
        if isinstance(op, str):
            return op
        if op.kind == "stack":
            if stack:
                top = stack.pop()
                if isinstance(top, str):
                    return top
                return _fmt_op(top, stack)
            return "it"
        if op.kind == "ram":
            if getattr(lifter, "particular_possession_ram", 0) and op.val == lifter.particular_possession_ram:
                return "the particular possession"
            if op.val in temp_ram_exprs:
                return temp_ram_exprs[op.val]
            if op.val in getattr(lifter, "ram_to_var", {}):
                return lifter.ram_to_var[op.val]
            if op.val in getattr(lifter, "ram_to_obj", {}):
                return lifter.ram_to_obj[op.val]
        o_nm = _res_obj(op)
        if o_nm:
            return o_nm
        if op.kind == "ram":
            return f"ram_{op.val:x}"
        if op.kind == "local":
            if op.val in local_exprs:
                return local_exprs[op.val]
            if op.val in param_names:
                return param_names[op.val]
            return f"local_{op.val}"
        return str(op.val)

    def _lift_block(blk: GlulxBasicBlock, init_stack: Optional[List[Any]] = None) -> Tuple[List[str], Optional[str], List[Any]]:
        stmts: List[str] = []
        sim_stack: List[Any] = list(init_stack or [])
        cond: Optional[str] = None
        silent_ram_addr: Optional[int] = None
        n_inst = len(blk.insts)

        for idx, inst in enumerate(blk.insts):
            is_last = (idx == n_inst - 1)
            nm = inst.name

            if nm == "copy" and len(inst.operands) >= 2:
                src, dst = inst.operands[0], inst.operands[1]
                if dst.kind == "ram" and getattr(lifter, "story_viewpoint_ram", 0) and dst.val == lifter.story_viewpoint_ram and src.kind == "const":
                    from uninform.bytecode import _VIEWPOINT_NAMES
                    vp_nm = _VIEWPOINT_NAMES.get(src.val)
                    if vp_nm:
                        stmts.append(f"now the story viewpoint is {vp_nm}")
                    continue
                if dst.kind == "ram" and getattr(lifter, "story_tense_ram", 0) and dst.val == lifter.story_tense_ram and src.kind == "const":
                    from uninform.bytecode import _TENSE_NAMES
                    tn_nm = _TENSE_NAMES.get(src.val)
                    if tn_nm:
                        stmts.append(f"now the story tense is {tn_nm}")
                    continue
                if dst.kind == "ram" and (
                    dst.val in getattr(lifter, "prior_named_rams", set())
                    or dst.val in getattr(lifter, "internal_para_ram_addrs", set())
                ):
                    continue
                if (
                    src.kind == "ram" and dst.kind == "stack"
                    and idx + 1 < n_inst
                    and blk.insts[idx + 1].name == "copy"
                    and len(blk.insts[idx + 1].operands) >= 2
                    and blk.insts[idx + 1].operands[0].kind == "const"
                    and blk.insts[idx + 1].operands[0].val == 1
                    and blk.insts[idx + 1].operands[1].kind == "ram"
                    and blk.insts[idx + 1].operands[1].val == src.val
                ):
                    silent_ram_addr = src.val
                elif src.kind == "stack" and dst.kind == "ram" and silent_ram_addr is not None and dst.val == silent_ram_addr:
                    silent_ram_addr = None
                    if sim_stack:
                        sim_stack.pop()
                    continue
                ram_tbls = getattr(lifter, "ram_to_table", {})
                if src.kind == "const" and src.val in ram_tbls:
                    if dst.kind == "local":
                        local_tables[dst.val] = ram_tbls[src.val]
                        continue
                    if dst.kind == "ram":
                        ram_tables[dst.val] = ram_tbls[src.val]
                        if dst.val not in getattr(lifter, "global_names", {}):
                            continue
                    if dst.kind == "stack":
                        sim_stack.append(f"__TBL__:{src.val}")
                        continue
                elif src.kind == "local" and src.val in local_tables:
                    if dst.kind == "local":
                        local_tables[dst.val] = local_tables[src.val]
                        continue
                    if dst.kind == "ram":
                        ram_tables[dst.val] = local_tables[src.val]
                        continue
                    if dst.kind == "stack":
                        sim_stack.append(f"__TBL__:{local_tables[src.val].ram_address}")
                        continue
                elif src.kind == "ram" and src.val in ram_tables:
                    if dst.kind == "local":
                        local_tables[dst.val] = ram_tables[src.val]
                        continue
                    if dst.kind == "ram":
                        ram_tables[dst.val] = ram_tables[src.val]
                        continue
                    if dst.kind == "stack":
                        sim_stack.append(f"__TBL__:{ram_tables[src.val].ram_address}")
                        continue
                else:
                    if dst.kind == "local":
                        local_tables.pop(dst.val, None)
                    elif dst.kind == "ram":
                        ram_tables.pop(dst.val, None)
                if dst.kind == "stack":
                    if src.kind == "ram" and src.val in temp_ram_exprs:
                        sim_stack.append(temp_ram_exprs[src.val])
                    else:
                        sim_stack.append(src)
                elif dst.kind == "local":
                    val_loc = _fmt_op(src, sim_stack)
                    if dst.val == 0 and called_var_name and val_loc == "the noun":
                        val_loc = called_var_name
                    if dst.val not in active_loop_locals:
                        local_exprs[dst.val] = val_loc
                elif dst.kind == "ram":
                    df_addr = getattr(lifter, "deadflag_addr", None)
                    if df_addr and dst.val == df_addr + 4:
                        continue
                    if df_addr and dst.val == df_addr:
                        es_txt = None
                        raw_d = getattr(lifter, "data", b"")
                        ram_s = getattr(lifter, "ramstart", 0)
                        if src.kind == "const" and ram_s <= src.val < len(raw_d) - 8:
                            tag = int.from_bytes(raw_d[src.val:src.val+4], "big")
                            if tag in (0x23, 0x24, 0x61):
                                s_ptr = int.from_bytes(raw_d[src.val+4:src.val+8], "big")
                                es_txt = getattr(lifter.story, "all_strings", {}).get(s_ptr)
                        elif src.kind == "const":
                            es_txt = getattr(lifter.story, "all_strings", {}).get(src.val)
                        is_fin = False
                        for la_i in range(idx + 1, min(idx + 4, n_inst)):
                            la = blk.insts[la_i]
                            if la.name == "copy" and len(la.operands) >= 2 and la.operands[1].kind == "ram" and la.operands[1].val == df_addr + 4 and la.operands[0].kind == "const":
                                is_fin = (la.operands[0].val == 1)
                                break
                        if es_txt:
                            stmts.append(f'end the story {"finally " if is_fin else ""}saying "{es_txt.strip().replace(chr(34), chr(39))}"')
                        else:
                            stmts.append("end the story finally" if is_fin else "end the story")
                    elif dst.val == getattr(lifter, "var_noun_addr", -1):
                        v_o = _res_obj(src) or _fmt_op(src, sim_stack)
                        if v_o and not v_o.startswith(("ram_", "__")):
                            stmts.append(f"now the noun is {v_o}")
                    elif dst.val == getattr(lifter, "var_second_addr", -1):
                        v_o = _res_obj(src) or _fmt_op(src, sim_stack)
                        if v_o and not v_o.startswith(("ram_", "__")):
                            stmts.append(f"now the second noun is {v_o}")
                    elif dst.val in getattr(lifter, "ram_to_var", {}):
                        vname = lifter.ram_to_var[dst.val]
                        stmts.append(f"now {vname} is {_fmt_op(src, sim_stack)}")
                    elif not (df_addr and dst.val == df_addr) and not (df_addr and dst.val == df_addr + 4):
                        # Scratch/temp RAM slot (e.g. say__n) holding a named expression
                        src_s = _fmt_op(src, sim_stack)
                        if src.kind == "ram" and src.val in getattr(lifter, "ram_to_var", {}):
                            temp_ram_exprs[dst.val] = lifter.ram_to_var[src.val]
                        elif src.kind == "const" and src.val in getattr(lifter.story, "objects_by_addr", {}):
                            _ro_c = _res_obj(src)
                            if _ro_c:
                                temp_ram_exprs[dst.val] = _ro_c
                        elif src.kind == "const" and src.val not in getattr(lifter.story, "objects_by_addr", {}) and src.val < getattr(lifter, "ramstart", 0x10000):
                            temp_ram_exprs[dst.val] = str(src.val)
                        elif src_s and not re.fullmatch(r"-?\d+|ram_[0-9a-f]+", src_s):
                            temp_ram_exprs[dst.val] = src_s
                continue

            if nm == "streamstr" and inst.operands and inst.operands[0].kind == "const":
                s_ptr = inst.operands[0].val
                s_val = getattr(lifter.story, "all_strings", {}).get(s_ptr)
                if s_val == "\n":
                    if not (stmts and stmts[-1].startswith('say "')):
                        stmts.append("say line break")
                elif s_val == "[":
                    stmts.append('say "[bracket]"')
                elif s_val == "]":
                    stmts.append('say "[close bracket]"')
                elif s_val and _safe_str(s_val) and not s_val.startswith("["):
                    stmts.append(f'say "{_safe_str(s_val)}"')
                continue

            if nm == "streamunichar" and inst.operands:
                u_op = inst.operands[0]
                u_val = u_op.val if u_op.kind == "const" else None
                if u_val is None and u_op.kind == "ram":
                    u_expr = temp_ram_exprs.get(u_op.val)
                    if u_expr and str(u_expr).isdigit():
                        u_val = int(u_expr)
                if u_val is not None:
                    stmts.append(f'say "[unicode {u_val}]"')
                continue

            if nm == "streamnum" and inst.operands:
                from uninform.zcode_cfg import format_say_var_token, register_action_variable
                if inst.operands[0].kind == "ram" and inst.operands[0].val in temp_ram_exprs:
                    snum_v = temp_ram_exprs[inst.operands[0].val]
                else:
                    snum_v = _fmt_op(inst.operands[0], sim_stack)
                if snum_v.startswith("__MSTACK_VAL__:"):
                    pm_s = snum_v.split(":")
                    if len(pm_s) == 3 and pm_s[1].isdigit() and pm_s[2].isdigit():
                        snum_v = register_action_variable(getattr(lifter, "model", None), heading, int(pm_s[1]), int(pm_s[2]), "number")
                if snum_v.startswith("ram_"):
                    snum_v = "the number understood"
                if snum_v.startswith("[") and snum_v.endswith("]"):
                    snum_v = snum_v[1:-1]
                stmts.append(f'say "[{format_say_var_token(snum_v)}]"')
                continue

            if nm == "streamchar" and inst.operands and inst.operands[0].kind == "const":
                ch = inst.operands[0].val
                if ch == 10:
                    stmts.append("say line break")
                elif 32 <= ch <= 126:
                    stmts.append(f'say "{chr(ch) if ch != 34 else chr(39)}"')
                continue

            if nm in ("setiosys", "mcopy", "mzero", "linearsearch", "binarysearch", "linkedsearch"):
                continue

            if nm == "gestalt" and len(inst.operands) >= 3:
                sel_g = inst.operands[0].val if inst.operands[0].kind == "const" else 0
                dst_g = inst.operands[2]
                cap_tok = f"__CAP__:gestalt_{sel_g}"
                if dst_g.kind == "stack":
                    sim_stack.append(cap_tok)
                elif dst_g.kind == "local":
                    local_exprs[dst_g.val] = cap_tok
                elif dst_g.kind == "ram":
                    temp_ram_exprs[dst_g.val] = cap_tok
                continue

            if nm == "catch" and len(inst.operands) >= 1:
                dst_c = inst.operands[0]
                if dst_c.kind == "stack":
                    sim_stack.append("__CATCH_FRAME__")
                elif dst_c.kind == "local":
                    local_exprs[dst_c.val] = "__CATCH_FRAME__"
                continue

            if nm == "throw" and len(inst.operands) >= 1:
                tv_g = _fmt_op(inst.operands[0], sim_stack)
                if tv_g == "1":
                    stmts.append("stop the action")
                elif tv_g == "0":
                    stmts.append("continue the action")
                elif tv_g and not tv_g.startswith("__"):
                    stmts.append(f"decide on {tv_g}")
                continue

            if nm in ("callf", "callfi", "callfii", "callfiii", "call") and inst.operands and inst.operands[0].kind != "const":
                tgt_op = inst.operands[0]
                if nm == "call" and len(inst.operands) >= 3 and inst.operands[1].kind == "const":
                    n_c = inst.operands[1].val
                    ind_args = [sim_stack.pop() for _ in range(min(n_c, len(sim_stack)))]
                else:
                    ind_args = [_fmt_op(a, sim_stack) for a in (inst.operands[1:-1] if len(inst.operands) >= 2 else [])]
                dst_ind = inst.operands[-1]
                tgt_s = _fmt_op(tgt_op, sim_stack)
                ind_args = [str(a) for a in ind_args if a and not str(a).startswith("__")]
                if tgt_s and tgt_s.startswith("__FN__:"):
                    # Statically resolved routine pointer: rewrite fn_a and fall through
                    resolved_g_addr = int(tgt_s.split(":", 1)[1])
                    inst_fn_const = type(tgt_op)(kind="const", val=resolved_g_addr, mode=tgt_op.mode)
                    inst = type(inst)(addr=inst.addr, name=inst.name, operands=[inst_fn_const] + list(inst.operands[1:]))
                else:
                    lbl_g = tgt_s if (tgt_s and not tgt_s.startswith("__")) else f"{tgt_op.kind}_{tgt_op.val}"
                    if dst_ind.mode != 0:
                        res_g = f"(result of {lbl_g} applied to {', '.join(ind_args)})" if ind_args else f"(result of {lbl_g})"
                        if dst_ind.kind == "stack":
                            sim_stack.append(res_g)
                        elif dst_ind.kind == "local":
                            local_exprs[dst_ind.val] = res_g
                        elif dst_ind.kind == "ram":
                            temp_ram_exprs[dst_ind.val] = res_g
                    else:
                        stmts.append(f"apply {lbl_g} to {', '.join(ind_args)}" if ind_args else f"apply {lbl_g}")
                    continue

            if nm in ("callf", "callfi", "callfii", "callfiii", "call") and inst.operands:
                fn_a = inst.operands[0].val
                if nm == "call" and len(inst.operands) >= 3 and inst.operands[1].kind == "const":
                    n_c = inst.operands[1].val
                    args = [sim_stack.pop() for _ in range(min(n_c, len(sim_stack)))]
                else:
                    args = inst.operands[1:-1] if len(inst.operands) >= 2 else []
                dst_o = inst.operands[-1]
                if nm == "callf" and len(inst.operands) == 2 and dst_o.mode == 0 and (heading.endswith(("_p10", "_p14", "_p21")) or (getattr(lifter, "model", None) and any(r.heading == f"To say say_fn_{fn_a:x}" for r in lifter.model.rules))):
                    ram_s = getattr(lifter, "ramstart", 0)
                    if 0x100 <= fn_a < ram_s and hasattr(lifter, "disassemble_routine"):
                        sub_i = lifter.disassemble_routine(fn_a, max_instructions=60)
                        if sub_i and any(si.name in ("streamstr", "streamchar") for si in sub_i):
                            sub_g = lift_glulx_routine_via_cfg(lifter, f"To say say_fn_{fn_a:x}", sub_i)
                            if sub_g and not any("ram_" in sl or "local_" in sl or "it is" in sl for sl in sub_g):
                                if getattr(lifter, "model", None) and not any(r.heading == f"To say say_fn_{fn_a:x}" for r in lifter.model.rules):
                                    from uninform.model import Rule
                                    cleaned_g = [sl if sl.rstrip().endswith((":", ";", ".")) else (f"{sl}." if i_g == len(sub_g) - 1 else f"{sl};") for i_g, sl in enumerate(sub_g)]
                                    lifter.model.rules.append(Rule(heading=f"To say say_fn_{fn_a:x}", rule_type="To say", multiline_body=cleaned_g))
                                stmts.append(f'say "[say_fn_{fn_a:x}]"')
                                continue
                # Suppress ClearParagraphing(1) / DivideParagraphPoint() / AdjustParagraphPoint() during try silently
                if silent_ram_addr is not None and dst_o.mode == 0:
                    if nm == "callf" and not args:
                        continue
                    if nm == "callfi" and len(args) == 1 and args[0].kind == "const" and args[0].val == 1:
                        continue
                # RulebookSucceeds(22, RBNO_k) -> persuasion succeeds/fails, it is very likely/...
                if (
                    len(args) == 2
                    and getattr(args[0], "kind", None) == "const" and args[0].val == 22
                    and getattr(args[1], "kind", None) == "const"
                ):
                    rb_s_g = getattr(lifter.story, "all_strings", {}).get(args[1].val)
                    if rb_s_g and rb_s_g.strip().lower() in (
                        "persuasion succeeds", "persuasion fails",
                        "it is very likely", "it is likely", "it is possible",
                        "it is unlikely", "it is very unlikely",
                    ):
                        stmts.append(rb_s_g.strip().lower())
                        continue
                # TryAction(req, actor, action, noun, second)
                if fn_a == getattr(lifter, "try_action_addr", None) and len(args) >= 3:
                    req_op = args[0]
                    actor_op = args[1]
                    act_op = args[2]
                    noun_op = args[3] if len(args) > 3 else None
                    sec_op = args[4] if len(args) > 4 else None
                    act_id = act_op.val if getattr(act_op, "kind", None) == "const" else None
                    act_n = getattr(lifter, "action_names", {}).get(act_id) if act_id is not None else None
                    if not act_n and act_id is not None:
                        act_n = f"action_{act_id}"
                    actor_s = _res_obj(actor_op) if (getattr(actor_op, "kind", None) != "const" or actor_op.val != 0) else None
                    if actor_s in ("the player", "player", "yourself", "the yourself"):
                        actor_s = None
                    n_s = _res_obj(noun_op) if (noun_op is not None and (getattr(noun_op, "kind", None) != "const" or noun_op.val != 0)) else None
                    s_s = _res_obj(sec_op) if (sec_op is not None and (getattr(sec_op, "kind", None) != "const" or sec_op.val != 0)) else None
                    sil_p = "silently " if silent_ram_addr is not None else ""
                    act_pfx = f"{actor_s} " if actor_s else ""
                    if act_n:
                        if n_s and s_s:
                            prep = getattr(lifter, "action_prepositions", {}).get(act_id) or lifter._get_action_preposition(act_n)
                            verb = act_n.split(" it ")[0] if " it " in act_n else act_n
                            stmts.append(f"try {sil_p}{act_pfx}{verb} {n_s} {prep} {s_s}")
                        elif n_s:
                            stmts.append(f"try {sil_p}{act_pfx}{act_n} {n_s}")
                        else:
                            stmts.append(f"try {sil_p}{act_pfx}{act_n}")
                    continue
                rg_info = _classify_rguard_glulx(lifter, fn_a)
                if rg_info:
                    rg_kind, rg_vi, rg_v3 = rg_info
                    if rg_kind == "follow" and args:
                        a0 = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                        if a0:
                            rf_s = f"__REL_FOLLOW__:{rg_v3}:{a0}"
                            if dst_o.kind == "stack":
                                sim_stack.append(rf_s)
                            elif dst_o.kind == "local":
                                local_exprs[dst_o.val] = rf_s
                            elif dst_o.kind == "ram":
                                temp_ram_exprs[dst_o.val] = rf_s
                    elif rg_kind == "test" and len(args) >= 2:
                        a0 = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                        a1 = _res_obj(args[1]) or _fmt_op(args[1], sim_stack)
                        if a0 and a1:
                            rt_s = f"__BOOL__:{a0} {rg_v3} {a1}"
                            if dst_o.kind == "stack":
                                sim_stack.append(rt_s)
                            elif dst_o.kind == "local":
                                local_exprs[dst_o.val] = rt_s
                    elif rg_kind == "assert" and len(args) >= 2:
                        a0 = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                        a1 = _res_obj(args[1]) or _fmt_op(args[1], sim_stack)
                        if a0 and a1:
                            stmts.append(f"now {a0} {rg_v3} {a1}")
                    elif rg_kind == "deassert" and len(args) >= 2:
                        a0 = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                        a1 = _res_obj(args[1]) or _fmt_op(args[1], sim_stack)
                        if a0 and a1:
                            stmts.append(f"now {a0} does not {rg_vi} {a1}")
                    continue
                if fn_a in getattr(lifter, "test_attr_helpers", {}) and args and dst_o.mode != 0:
                    o_n = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                    aid = lifter.test_attr_helpers[fn_a]
                    aname = getattr(lifter, "attr_id_to_name", {}).get(aid, "")
                    if o_n and aname and dst_o.kind == "stack":
                        sim_stack.append(f"__BOOL__:{o_n} is {aname}")
                    continue
                if fn_a == getattr(lifter, "holder_of_addr", None) and args:
                    o_n = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                    if o_n and dst_o.kind == "stack":
                        sim_stack.append(f"__HOLDER__:{o_n}")
                    continue
                if len(args) == 1 and dst_o.kind == "stack":
                    c_tag = _classify_containment_helper(lifter, fn_a)
                    if c_tag:
                        o_n = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                        if o_n:
                            sim_stack.append(f"{c_tag}:{o_n}")
                        continue
                if getattr(lifter, "mstvo_addr", None) and fn_a == lifter.mstvo_addr and len(args) >= 2 and args[0].kind == "const" and args[1].kind == "const":
                    ms_tok = f"__MSTACK_PARAM__:{args[0].val}:{args[1].val}"
                    if dst_o.kind == "stack":
                        sim_stack.append(ms_tok)
                    elif dst_o.kind == "ram":
                        temp_ram_exprs[dst_o.val] = ms_tok
                    elif dst_o.kind == "local":
                        local_exprs[dst_o.val] = ms_tok
                    continue
                # RT__ChLDW(MStack, __MSTACK_PARAM__:fid:off) -> dst
                if len(args) == 2 and args[1].kind == "stack" and sim_stack and isinstance(sim_stack[-1], str) and sim_stack[-1].startswith("__MSTACK_PARAM__:"):
                    ms_val_tok = sim_stack.pop().replace("__MSTACK_PARAM__", "__MSTACK_VAL__", 1)
                    if dst_o.kind == "stack":
                        sim_stack.append(ms_val_tok)
                    elif dst_o.kind == "ram":
                        temp_ram_exprs[dst_o.val] = ms_val_tok
                    elif dst_o.kind == "local":
                        local_exprs[dst_o.val] = ms_val_tok
                    continue
                # RT__ChSTW(MStack, __MSTACK_PARAM__:fid:off, val)
                if len(args) == 3 and args[1].kind == "stack" and sim_stack and isinstance(sim_stack[-1], str) and sim_stack[-1].startswith("__MSTACK_PARAM__:"):
                    from uninform.zcode_cfg import register_action_variable
                    ms_p_tok = sim_stack.pop()
                    parts_gmw = ms_p_tok.split(":")
                    if len(parts_gmw) == 3 and parts_gmw[1].isdigit() and parts_gmw[2].isdigit():
                        vs_gmw = _res_obj(args[2]) or _fmt_op(args[2], sim_stack)
                        if vs_gmw and not vs_gmw.startswith(("__", "ram_")):
                            av_k = "number" if re.fullmatch(r"-?\d+", vs_gmw) else "object"
                            av_nm = register_action_variable(getattr(lifter, "model", None), heading, int(parts_gmw[1]), int(parts_gmw[2]), av_k)
                            stmts.append(f"now {av_nm} is {vs_gmw}")
                    continue
                read_gprops = getattr(lifter, "read_gproperty_addrs", None) or (
                    {lifter.read_gproperty_addr} if getattr(lifter, "read_gproperty_addr", None) else set()
                )
                if fn_a in read_gprops:
                    if len(args) == 2 and args[1].kind == "const" and args[1].val == 8:
                        o_n = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                        if o_n and dst_o.kind == "stack":
                            sim_stack.append(f"__COMP_PARENT__:{o_n}")
                        continue
                    if len(args) >= 3 and args[0].kind == "const" and args[0].val == 10 and args[2].kind == "const":
                        prop_id = args[2].val
                        o_n = _res_obj(args[1]) or _fmt_op(args[1], sim_stack)
                        if o_n and prop_id == 8:
                            if dst_o.kind == "stack":
                                sim_stack.append(f"__COMP_PARENT__:{o_n}")
                        elif o_n and dst_o.kind in ("stack", "local", "ram"):
                            p_nm = (
                                getattr(lifter, "prop_id_to_name", {}).get(prop_id)
                                or re.sub(r"^p\d+_", "", (getattr(lifter.story, "indiv_props", {}).get(prop_id) or getattr(lifter.story, "common_props", {}).get(prop_id) or f"property {prop_id}")).replace("_", " ").strip()
                            )
                            expr_p = f"the {p_nm} of {o_n}"
                            if dst_o.kind == "stack":
                                sim_stack.append(expr_p)
                            elif dst_o.kind == "ram":
                                temp_ram_exprs[dst_o.val] = expr_p
                            else:
                                local_exprs[dst_o.val] = expr_p
                        continue
                if fn_a == getattr(lifter, "write_gproperty_addr", None) and len(args) >= 4 and args[2].kind == "const":
                    from uninform.zcode_cfg import format_kov_prop_value
                    prop_id = args[2].val
                    o_n = _res_obj(args[1]) or _fmt_op(args[1], sim_stack)
                    val_s = _fmt_op(args[3], sim_stack)
                    val_s = format_kov_prop_value(lifter, prop_id, val_s)
                    p_nm = (
                        getattr(lifter, "prop_id_to_name", {}).get(prop_id)
                        or re.sub(r"^p\d+_", "", (getattr(lifter.story, "indiv_props", {}).get(prop_id) or getattr(lifter.story, "common_props", {}).get(prop_id) or f"property {prop_id}")).replace("_", " ").strip()
                    )
                    if o_n:
                        stmts.append(f"now the {p_nm} of {o_n} is {val_s}")
                    continue
                if fn_a in getattr(lifter, "adj_helpers", {}) and args and dst_o.mode == 0:
                    aid, is_neg = lifter.adj_helpers[fn_a]
                    o_n = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                    if o_n and hasattr(lifter, "_format_attribute_action"):
                        act_s = lifter._format_attribute_action(o_n, aid, is_neg)
                        if act_s:
                            stmts.append(act_s)
                    continue
                if fn_a == getattr(lifter, "set_either_or_addr", None) and len(args) >= 3:
                    o_n = _res_obj(args[0])
                    if o_n and args[1].kind == "const" and args[2].kind == "const" and hasattr(lifter, "_format_attribute_action"):
                        act_s = lifter._format_attribute_action(o_n, args[1].val, args[2].val == 0)
                        if act_s:
                            stmts.append(act_s)
                    continue
                if fn_a == getattr(lifter, "map_route_to_addr", None) and len(args) >= 2:
                    r1 = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                    r2 = _res_obj(args[1]) or _fmt_op(args[1], sim_stack)
                    if r1 and r2:
                        route_counter[0] += 1
                        r_var = f"route_{route_counter[0]}"
                        route_vars.add(r_var)
                        door_opt = ""
                        if len(args) >= 4 and hasattr(args[3], "kind") and args[3].kind == "const":
                            if args[3].val == 1:
                                door_opt = ", using doors"
                            elif args[3].val == 2:
                                door_opt = ", using even locked doors"
                        stmts.append(f"let {r_var} be the best route from {r1} to {r2}{door_opt}")
                        if dst_o.kind == "local":
                            local_exprs[dst_o.val] = r_var
                        elif dst_o.kind == "stack":
                            sim_stack.append(r_var)
                    continue
                if fn_a == getattr(lifter, "divide_paragraph_addr", None) or fn_a in getattr(lifter, "para_noop_addrs", ()):
                    continue
                if fn_a == getattr(lifter, "run_paragraph_on_addr", None):
                    stmts.append('say "[run paragraph on]"')
                    continue
                if fn_a == getattr(lifter, "print_short_name_addr", None) and args:
                    o_p = _fmt_op(args[0], sim_stack)
                    if o_p:
                        tok_p = f"[{o_p}]" if o_p in route_vars else f"[{o_p.removeprefix('the ')}]"
                        stmts.append(f'say "{tok_p}"')
                    continue
                if fn_a in getattr(lifter, "article_printer_addrs", {}) and args:
                    from uninform.lifter_common import format_article_say
                    o_n = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                    if o_n and not o_n.startswith("__"):
                        stmts.append(f'say "{format_article_say(o_n, lifter.article_printer_addrs[fn_a])}"')
                    continue
                if getattr(lifter, "preface_by_article_addr", None) and fn_a == lifter.preface_by_article_addr and len(args) >= 2:
                    from uninform.lifter_common import format_article_say
                    o_n = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                    ac_g = args[1].val if getattr(args[1], "kind", None) == "const" else None
                    if o_n and not o_n.startswith("__") and ac_g in (0, 1, 2):
                        cap_g = args[2].val if (len(args) >= 3 and getattr(args[2], "kind", None) == "const") else 0
                        mode_g = "The" if ac_g == 0 else ("the" if ac_g == 1 else ("A" if cap_g == 1 else "a"))
                        stmts.append(f'say "{format_article_say(o_n, mode_g)}"')
                    continue
                if fn_a in getattr(lifter, "def_art_addrs", ()) and args:
                    o_n = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                    if o_n:
                        stmts.append(f'say "[{o_n}]"')
                    continue
                if fn_a == getattr(lifter, "wear_object_addr", None) and len(args) >= 2:
                    o_w = _res_obj(args[0])
                    a_w = _res_obj(args[1]) or "the player"
                    if o_w:
                        stmts.append(f"now {o_w} is worn by {a_w}")
                    continue
                if fn_a == getattr(lifter, "move_object_addr", None) and len(args) >= 2 and hasattr(lifter, "_format_move_action"):
                    ms = lifter._format_move_action(args[0], args[1], heading)
                    if ms:
                        stmts.append(ms)
                    continue
                if fn_a == getattr(lifter, "make_part_addr", None) and len(args) >= 2:
                    p_n = _res_obj(args[0])
                    w_n = _res_obj(args[1])
                    if p_n and w_n:
                        stmts.append(f"now {p_n} is part of {w_n}")
                    continue
                if fn_a == getattr(lifter, "set_timed_event_addr", None) and len(args) >= 2 and args[0].kind == "const" and args[1].kind == "const":
                    n_turns = max(0, args[1].val - 1)
                    stmts.append(f"event_{args[0].val:x} triggers in {n_turns} turns from now")
                    continue
                if fn_a == getattr(lifter, "change_player_addr", None) and args:
                    t_op = args[0]
                    t_obj = lifter.story.objects_by_addr.get(t_op.val) if t_op.kind == "const" else None
                    raw_nm = ((t_obj.short_name or t_obj.hardware_name) if t_obj else "").lower()
                    if raw_nm in ("yourself", "selfobj", "player"):
                        stmts.append("now the player is yourself")
                    else:
                        r_n = _res_obj(t_op)
                        if r_n:
                            stmts.append(f"now the player is {'yourself' if r_n in ('the player', 'yourself', 'the yourself') else r_n}")
                    continue
                if fn_a == getattr(lifter, "remove_from_play_addr", None) and args:
                    r_n = _res_obj(args[0])
                    if r_n:
                        stmts.append(f"remove {r_n} from play")
                    continue
                if fn_a == getattr(lifter, "table_row_corr_addr", None) and len(args) >= 3:
                    ram_tbls = getattr(lifter, "ram_to_table", {})
                    t_arg = args[0]
                    tbl_obj = None
                    if t_arg.kind == "const":
                        tbl_obj = ram_tbls.get(t_arg.val)
                    elif t_arg.kind == "local" and t_arg.val in local_tables:
                        tbl_obj = local_tables[t_arg.val]
                    elif t_arg.kind == "ram" and t_arg.val in ram_tables:
                        tbl_obj = ram_tables[t_arg.val]
                    elif t_arg.kind == "stack" and sim_stack:
                        top_t = sim_stack.pop()
                        if isinstance(top_t, str) and top_t.startswith("__TBL__:"):
                            tbl_obj = ram_tbls.get(int(top_t.split(":", 1)[1]))
                        elif getattr(top_t, "kind", None) == "const":
                            tbl_obj = ram_tbls.get(top_t.val)
                    val_s = _fmt_op(args[2], sim_stack)
                    if tbl_obj:
                        from uninform.tables import get_table_col_ids
                        col_m = get_table_col_ids(lifter.story, tbl_obj).get(args[1].val) if args[1].kind == "const" else None
                        ctype = col_m.col_type if col_m else "topic"
                        res_s = f"__TBL_LISTED__:{tbl_obj.name}:{ctype}:{val_s}"
                        if dst_o.kind == "stack":
                            sim_stack.append(res_s)
                        elif dst_o.kind == "local":
                            local_exprs[dst_o.val] = res_s
                    continue
                def _g_int(a: Any) -> Optional[int]:
                    if isinstance(a, int):
                        return a
                    if getattr(a, "kind", None) == "const":
                        return a.val
                    if isinstance(a, str) and a.lstrip("-").isdigit():
                        return int(a)
                    return None

                def _g_str(a: Any) -> str:
                    if isinstance(a, str):
                        return a
                    return _fmt_op(a, sim_stack)

                def _g_tbl(a: Any) -> Any:
                    ram_tbls_l = getattr(lifter, "ram_to_table", {})
                    if isinstance(a, str):
                        if a.startswith("__TBL__:"):
                            return ram_tbls_l.get(int(a.split(":", 1)[1]))
                        if a.isdigit():
                            return ram_tbls_l.get(int(a))
                        return None
                    k_a = getattr(a, "kind", None)
                    if k_a == "const":
                        return ram_tbls_l.get(a.val)
                    if k_a == "local" and a.val in local_tables:
                        return local_tables[a.val]
                    if k_a == "ram" and a.val in ram_tables:
                        return ram_tables[a.val]
                    if k_a == "stack" and sim_stack:
                        top_t = sim_stack.pop()
                        if isinstance(top_t, str) and top_t.startswith("__TBL__:"):
                            return ram_tbls_l.get(int(top_t.split(":", 1)[1]))
                    return None

                def _g_put(val_s: str) -> None:
                    if dst_o.kind == "stack":
                        sim_stack.append(val_s)
                    elif dst_o.kind == "local" and dst_o.val not in active_loop_locals:
                        local_exprs[dst_o.val] = val_s
                    elif dst_o.kind == "ram":
                        temp_ram_exprs[dst_o.val] = val_s

                if fn_a == getattr(lifter, "table_lookup_addr", None) and len(args) >= 3:
                    tbl_obj = _g_tbl(args[0])
                    col_id_g = _g_int(args[1])
                    mode_g = _g_int(args[3]) if len(args) >= 4 else 0
                    if tbl_obj and col_id_g is not None:
                        from uninform.tables import get_table_col_ids
                        col_m = get_table_col_ids(lifter.story, tbl_obj).get(col_id_g)
                        if col_m is None and 1 <= col_id_g <= len(tbl_obj.columns):
                            col_m = tbl_obj.columns[col_id_g - 1]
                        if col_m:
                            if len(args) >= 5 and mode_g == 1:
                                v_w = _g_str(args[4])
                                v_wi = _g_int(args[4])
                                if col_m.col_type == "text" and v_wi is not None:
                                    s_w = lifter.resolve_string_block(v_wi)
                                    if s_w is not None:
                                        v_w = f'"{_safe_str(s_w)}"'
                                stmts.append(f"now the {col_m.name} entry is {v_w}")
                            elif len(args) >= 4 and mode_g == 5:
                                _g_put(f"__TBL_ENTRY_PTR__:{col_m.name}")
                            else:
                                _g_put(f"the {col_m.name} entry")
                            continue
                    if mode_g != 1:
                        col_sg = str(col_id_g) if col_id_g is not None else _g_str(args[1])
                        row_sg = _g_str(args[2])
                        if tbl_obj:
                            t_ng = tbl_obj.name
                        elif getattr(args[0], "kind", None) == "const":
                            t_ng = f"Table_{args[0].val:x}"
                        elif getattr(args[0], "kind", None) != "stack":
                            t_ng = _g_str(args[0]) or "the table"
                        else:
                            t_ng = "the table"
                        _g_put(f"entry {col_sg} of row {row_sg} of {t_ng}")
                    continue
                if fn_a == getattr(lifter, "table_sort_addr", None) and len(args) >= 3:
                    tbl_s = _g_tbl(args[0])
                    col_id_s = _g_int(args[1])
                    dir_s = _g_int(args[2]) or 1
                    if tbl_s:
                        from uninform.tables import get_table_col_ids
                        col_m = get_table_col_ids(lifter.story, tbl_s).get(col_id_s) if col_id_s is not None else None
                        if dir_s == 2:
                            stmts.append(f"sort the {tbl_s.name} in random order")
                        elif col_m:
                            rev_s = "reverse " if dir_s in (-1, 0xFFFFFFFF) else ""
                            stmts.append(f"sort the {tbl_s.name} in {rev_s}{col_m.name} order")
                    continue
                if fn_a == getattr(lifter, "table_rows_addr", None) and len(args) >= 1:
                    tbl_r = _g_tbl(args[0])
                    _g_put(f"__TABLE_ROWS__:{tbl_r.name}" if tbl_r else "number of rows")
                    continue
                if fn_a == getattr(lifter, "table_row_is_blank_addr", None) and len(args) >= 2:
                    _g_put("__TABLE_ROW_IS_BLANK__")
                    continue
                if fn_a == getattr(lifter, "table_blank_row_addr", None) and len(args) >= 1:
                    tbl_br = _g_tbl(args[0])
                    if tbl_br:
                        stmts.append(f"choose a blank row in the {tbl_br.name}")
                        if dst_o.kind == "local":
                            chosen_table_rows[dst_o.val] = tbl_br
                        _g_put("__BLANK_ROW__")
                    continue
                if fn_a == getattr(lifter, "table_blank_out_row_addr", None) and len(args) >= 2:
                    tbl_bo = _g_tbl(args[0])
                    row_bo = _g_str(args[1])
                    row_l = args[1].val if getattr(args[1], "kind", None) == "local" else None
                    if tbl_bo and not in_table_repeat[0] and row_l not in chosen_table_rows:
                        stmts.append(f"choose row {row_bo} in the {tbl_bo.name}")
                    stmts.append("blank out the whole row")
                    continue
                if fn_a == getattr(lifter, "exists_table_lookup_corr_addr", None) and len(args) >= 4:
                    tbl_ex = _g_tbl(args[0])
                    c1_id = _g_int(args[1])
                    c2_id = _g_int(args[2])
                    val_ex = _g_str(args[3])
                    val_ex_i = _g_int(args[3])
                    if tbl_ex and c1_id is not None and c2_id is not None:
                        from uninform.tables import get_table_col_ids
                        cmap = get_table_col_ids(lifter.story, tbl_ex)
                        c1_m, c2_m = cmap.get(c1_id), cmap.get(c2_id)
                        if c1_m and c2_m:
                            if c2_m.col_type == "text" and val_ex_i is not None:
                                s_ex = lifter.resolve_string_block(val_ex_i)
                                if s_ex is not None:
                                    val_ex = f'"{_safe_str(s_ex)}"'
                            art1 = "an" if c1_m.name[0].lower() in "aeiou" else "a"
                            if c1_m.name == c2_m.name:
                                _g_put(f"__BOOL__:there is {art1} {c1_m.name} of {val_ex} in the {tbl_ex.name}")
                            else:
                                art2 = "an" if c2_m.name[0].lower() in "aeiou" else "a"
                                _g_put(f"__BOOL__:there is {art1} {c1_m.name} corresponding to {art2} {c2_m.name} of {val_ex} in the {tbl_ex.name}")
                    continue
                if fn_a == getattr(lifter, "blk_value_copy_addr", None) and len(args) >= 2:
                    dst_c = _g_str(args[0])
                    src_ci = _g_int(args[1])
                    src_c = None
                    if src_ci is not None:
                        s_bc = lifter.resolve_string_block(src_ci)
                        if s_bc is not None:
                            src_c = f'"{_safe_str(s_bc)}"'
                    if src_c is None:
                        src_c = _g_str(args[1])
                    if isinstance(src_c, str) and src_c.startswith("__TXT_BLK__:"):
                        _ba = int(src_c.split(":", 1)[1])
                        _rd_b = getattr(lifter, "data", b"")
                        _rs_b = getattr(lifter, "ramstart", 0)
                        _resolved_b = None
                        if _rs_b <= _ba < len(_rd_b) - 8:
                            _tg_b, _pt_b = int.from_bytes(_rd_b[_ba:_ba+4], "big"), int.from_bytes(_rd_b[_ba+4:_ba+8], "big")
                            if _tg_b in (0x23, 0x24, 0x60) or (_tg_b == 0x61 and _pt_b in getattr(lifter.story, "all_strings", {})):
                                _resolved_b = getattr(lifter.story, "all_strings", {}).get(_pt_b)
                            elif _tg_b == 0x61 and 0x100 <= _pt_b < _rs_b and _rd_b[_pt_b] in (0xc0, 0xc1) and hasattr(lifter, "disassemble_routine"):
                                _si_b = lifter.disassemble_routine(_pt_b, max_instructions=60)
                                if _si_b:
                                    _sg_b = lift_glulx_routine_via_cfg(lifter, f"{heading}_p10", _si_b)
                                    from uninform.zcode_cfg import fold_inline_say
                                    _resolved_b = fold_inline_say(_sg_b)
                        if _resolved_b is not None:
                            src_c = f'"{_safe_str(_resolved_b)}"' 
                    if dst_c.startswith("__TBL_ENTRY_PTR__:"):
                        stmts.append(f"now the {dst_c.split(':', 1)[1]} entry is {src_c}")
                    elif dst_c:
                        stmts.append(f"now {dst_c} is {src_c}")
                    continue
                if fn_a == getattr(lifter, "list_sort_addr", None) and len(args) >= 2:
                    lst_s = _g_str(args[0])
                    dir_l = _g_int(args[1]) or 1
                    if lst_s:
                        if dir_l == 2:
                            stmts.append(f"sort {lst_s} in random order")
                        elif dir_l in (-1, 0xFFFFFFFF):
                            stmts.append(f"sort {lst_s} in reverse order")
                        else:
                            stmts.append(f"sort {lst_s}")
                    continue
                if fn_a == getattr(lifter, "list_insert_addr", None) and len(args) >= 2:
                    lst_i = _g_str(args[0])
                    val_i = _g_str(args[1])
                    val_ii = _g_int(args[1])
                    if val_ii is not None:
                        s_li = lifter.resolve_string_block(val_ii)
                        if s_li is not None:
                            val_i = f'"{_safe_str(s_li)}"'
                    is_at = (_g_int(args[2]) or 0) if len(args) > 2 else 0
                    pos_i = (_g_int(args[3]) or 0) if len(args) > 3 else 0
                    is_abs = (_g_int(args[4]) or 0) if len(args) > 4 else 0
                    if lst_i:
                        if is_at:
                            stmts.append(f"add {val_i} at entry {pos_i} in {lst_i}")
                        elif is_abs:
                            stmts.append(f"add {val_i} to {lst_i}, if absent")
                        else:
                            stmts.append(f"add {val_i} to {lst_i}")
                    continue
                if fn_a == getattr(lifter, "list_remove_value_addr", None) and len(args) >= 2:
                    lst_r = _g_str(args[0])
                    val_r = _g_str(args[1])
                    val_ri = _g_int(args[1])
                    if val_ri is not None:
                        s_lr = lifter.resolve_string_block(val_ri)
                        if s_lr is not None:
                            val_r = f'"{_safe_str(s_lr)}"'
                    is_pres = (_g_int(args[2]) or 0) if len(args) > 2 else 0
                    if lst_r:
                        stmts.append(f"remove {val_r} from {lst_r}, if present" if is_pres else f"remove {val_r} from {lst_r}")
                    continue
                if fn_a == getattr(lifter, "list_get_length_addr", None) and len(args) >= 1:
                    lst_l = _g_str(args[0])
                    if lst_l:
                        _g_put(f"number of entries in {lst_l}")
                    continue
                if fn_a == getattr(lifter, "list_get_item_addr", None) and len(args) >= 2:
                    lst_gi = _g_str(args[0])
                    idx_gi = _g_str(args[1])
                    if lst_gi:
                        if dst_o.kind == "local" and dst_o.val not in active_loop_locals:
                            list_item_locals[lst_gi] = dst_o.val
                        _g_put(f"entry {idx_gi} in {lst_gi}")
                    continue
                if fn_a == getattr(lifter, "text_blob_access_addr", None) and len(args) >= 2:
                    txt_ba = _g_str(args[0])
                    bt = _g_int(args[1]) or 1
                    _blob_names = {1: "characters", 2: "words", 3: "punctuated words", 4: "unpunctuated words", 5: "lines", 6: "paragraphs"}
                    if txt_ba:
                        _g_put(f"number of {_blob_names.get(bt, 'characters')} in {txt_ba}")
                    continue
                if fn_a == getattr(lifter, "text_get_blob_addr", None) and len(args) >= 4:
                    _g_str(args[0])
                    txt_gb = _g_str(args[1])
                    idx_gb = _g_str(args[2])
                    bt = _g_int(args[3]) or 2
                    _blob_sg = {1: "character", 2: "word", 3: "punctuated word", 4: "unpunctuated word", 5: "line", 6: "paragraph"}
                    if txt_gb:
                        _g_put(f"{_blob_sg.get(bt, 'word')} number {idx_gb} in {txt_gb}")
                    continue
                if fn_a == getattr(lifter, "text_to_case_addr", None) and len(args) >= 3:
                    _g_str(args[0])
                    txt_tc = _g_str(args[1])
                    cf = _g_int(args[2]) or 0
                    _case_nm = {0: "in lower case", 1: "in upper case", 2: "in title case", 3: "in sentence case"}
                    if txt_tc:
                        _g_put(f"{txt_tc} {_case_nm.get(cf, 'in lower case')}")
                    continue
                if fn_a == getattr(lifter, "text_replace_re_addr", None) and len(args) >= 4:
                    ftx_t = _g_int(args[0]) or 1
                    txt_re = _g_str(args[1])
                    f_i = _g_int(args[2])
                    f_s = lifter.resolve_string_block(f_i) if f_i is not None else None
                    r_i = _g_int(args[3])
                    ci_f = (_g_int(args[4]) or 0) if len(args) > 4 else 0
                    if txt_re and f_s is not None:
                        kind_kw = "regular expression" if ftx_t == 7 else "text"
                        ci_sfx = ", case insensitively" if ci_f else ""
                        if r_i == 0:
                            _g_put(f'__BOOL__:{txt_re} matches the {kind_kw} "{_safe_str(f_s)}"{ci_sfx}')
                        elif r_i is not None:
                            r_s = lifter.resolve_string_block(r_i)
                            if r_s is not None:
                                stmts.append(f'replace the {kind_kw} "{_safe_str(f_s)}" in {txt_re} with "{_safe_str(r_s)}"{ci_sfx}')
                                if dst_o.mode != 0:
                                    _g_put("1")
                    continue
                if fn_a == getattr(lifter, "text_re_get_match_var_addr", None) and len(args) >= 1:
                    vn_m = _g_int(args[0]) or 0
                    _g_put("text matching regular expression" if vn_m == 0 else f"text matching subexpression {vn_m}")
                    continue
                if fn_a == getattr(lifter, "snippet_includes_addr", None) and len(args) >= 2:
                    cg_a = _g_int(args[0])
                    if dst_o.kind == "ram":
                        lifter.matched_text_ram = dst_o.val
                    cg_w = _extract_consult_grammar_words_glulx(lifter, cg_a) if cg_a is not None else None
                    if cg_w:
                        _g_put(f"__BOOL__:the player's command includes \"{cg_w}\"")
                    continue
                if fn_a == getattr(lifter, "snippet_matches_addr", None) and len(args) >= 2:
                    cg_a = _g_int(args[1])
                    cg_w = _extract_consult_grammar_words_glulx(lifter, cg_a) if cg_a is not None else None
                    if cg_w:
                        _g_put(f"__BOOL__:the player's command matches \"{cg_w}\"")
                    continue
                if fn_a == getattr(lifter, "rulebook_fails_addr", 0) and dst_o.mode == 0:
                    if "after reading a command" in heading.lower():
                        stmts.append("reject the player's command")
                    elif not heading.strip().lower().startswith("instead "):
                        stmts.append("rule fails")
                    continue
                if fn_a == getattr(lifter, "rulebook_succeeds_addr", 0) and dst_o.mode == 0:
                    h_low_rb = heading.strip().lower()
                    if h_low_rb.startswith("rule for deciding the concealed possessions"):
                        pass
                    elif not h_low_rb.startswith(("instead", "before", "after", "check", "carry out", "report", "unsuccessful attempt", "an unsuccessful attempt")):
                        stmts.append("rule succeeds")
                    continue
                if fn_a == getattr(lifter, "pn_to_vp_addr", 0) and dst_o.mode != 0:
                    _g_put("__PN_TO_VP__")
                    continue
                if fn_a == getattr(lifter, "rb_to_rule_addr", 0) and len(args) >= 1 and dst_o.mode != 0:
                    rb_v = _g_int(args[0])
                    _g_put(str(rb_v) if rb_v is not None else _g_str(args[0]))
                    continue
                if fn_a == getattr(lifter, "follow_rulebook_addr", 0) and len(args) >= 1:
                    rb_s = _g_str(args[0])
                    rb_id = int(rb_s) if rb_s.isdigit() else _g_int(args[0])
                    if rb_id is not None and rb_id in getattr(lifter, "discovered_custom_rulebooks", {}):
                        rb_nm = lifter.discovered_custom_rulebooks[rb_id][0]
                        if (
                            dst_o.kind == "stack"
                            and idx + 1 < n_inst
                            and blk.insts[idx + 1].name == "jnz"
                            and len(blk.insts[idx + 1].operands) >= 2
                            and blk.insts[idx + 1].operands[1].val == 1
                        ):
                            stmts.append(f"abide by the {rb_nm} rules")
                            _g_put("__ABIDE_DONE__")
                        else:
                            stmts.append(f"follow the {rb_nm} rules")
                            if dst_o.mode != 0:
                                _g_put("0")
                        continue
                if fn_a == getattr(lifter, "carry_out_activity_addr", 0) and len(args) >= 1:
                    act_id = _g_int(args[0])
                    if act_id is not None and act_id in getattr(lifter, "custom_activities", {}):
                        act_nm = lifter.custom_activities[act_id]
                        if len(args) >= 2 and (_g_int(args[1]) or 0) != 0:
                            o_a = _res_obj(args[1]) or _g_str(args[1])
                            stmts.append(f"carry out the {act_nm} activity with {o_a}")
                        else:
                            stmts.append(f"carry out the {act_nm} activity")
                        continue
                if fn_a == getattr(lifter, "regarding_single_obj_addr", 0) and len(args) >= 1:
                    r_o = _res_obj(args[0]) or _g_str(args[0])
                    if r_o:
                        stmts.append(f'say "[regarding {r_o}]"')
                    continue
                if hasattr(lifter, "is_glk_dispatch_fn") and lifter.is_glk_dispatch_fn(fn_a) and len(args) >= 2 and args[0].kind == "const" and args[0].val == 0x86 and args[1].kind == "const":
                    _st_m = {0: "[roman type]", 1: "[italic type]", 2: "[fixed letter spacing]", 3: "[bold type]", 4: "[bold type]"}
                    if args[1].val in _st_m:
                        stmts.append(f'say "{_st_m[args[1].val]}"')
                    continue
                if hasattr(lifter, "is_vm_clear_screen_fn") and lifter.is_vm_clear_screen_fn(fn_a):
                    c_arg = args[0].val if args and args[0].kind == "const" else 0
                    if c_arg == 1:
                        stmts.append("clear only the status line")
                    elif c_arg == 2:
                        stmts.append("clear only the main screen")
                    else:
                        stmts.append("clear the screen")
                    continue
                if hasattr(lifter, "is_wait_for_any_key_fn") and lifter.is_wait_for_any_key_fn(fn_a):
                    stmts.append("wait for any key")
                    continue
                if (
                    hasattr(lifter, "is_array_load_veneer_fn")
                    and lifter.is_array_load_veneer_fn(fn_a)
                    and len(args) >= 2
                    and args[0].kind == "const"
                    and args[1].kind == "const"
                    and dst_o.kind == "stack"
                    and 0 <= args[1].val <= 1024
                    and 0x100 <= args[0].val + 4 * args[1].val <= len(lifter.data) - 4
                ):
                    st_v = struct.unpack(">I", lifter.data[args[0].val + 4 * args[1].val : args[0].val + 4 * args[1].val + 4])[0]
                    if 1 <= st_v <= 1000:
                        sim_stack.append(f"__STATIC_VAL__:{st_v}")
                        continue
                if hasattr(lifter, "is_display_figure_fn") and lifter.is_display_figure_fn(fn_a) and args:
                    a0_v = _fmt_op(args[0], sim_stack)
                    if a0_v.startswith("__STATIC_VAL__:"):
                        a0_v = a0_v.split(":", 1)[1]
                    if a0_v.isdigit():
                        one_time = (len(args) >= 2 and args[1].kind == "const" and args[1].val == 1)
                        suffix = " one time only" if one_time else ""
                        stmts.append(f"display the Figure of Figure {a0_v}{suffix}")
                        continue
                if hasattr(lifter, "is_vm_sound_effect_fn") and lifter.is_vm_sound_effect_fn(fn_a) and args:
                    a0_v = _fmt_op(args[0], sim_stack)
                    if a0_v.startswith("__STATIC_VAL__:"):
                        a0_v = a0_v.split(":", 1)[1]
                    if a0_v.isdigit():
                        stmts.append(f"play the sound of Sound {a0_v}")
                        continue
                # TEXT_TY_Subst(frame_buf, src_blk) -> push __TXT_BLK__:<addr> for downstream BlkValueCopy
                if nm == "callfii" and len(args) == 2 and args[1].kind == "const" and dst_o.kind == "stack":
                    _rd_s = getattr(lifter, "data", b"")
                    _rs_s = getattr(lifter, "ramstart", 0)
                    _sb_a = args[1].val
                    if _rs_s <= _sb_a < len(_rd_s) - 8:
                        _tg_s, _pt_s = int.from_bytes(_rd_s[_sb_a:_sb_a+4], "big"), int.from_bytes(_rd_s[_sb_a+4:_sb_a+8], "big")
                        if _tg_s in (0x23, 0x24, 0x60, 0x61) and (_pt_s in getattr(lifter.story, "all_strings", {}) or 0x100 <= _pt_s < _rs_s):
                            sim_stack.append(f"__TXT_BLK__:{_sb_a}")
                            continue
                if fn_a in getattr(lifter, "pronoun_say_addrs", {}):
                    stmts.append(f'say "{lifter.pronoun_say_addrs[fn_a]}"')
                    continue
                if fn_a in getattr(lifter, "conjugate_verb_addrs", {}) and len(args) >= 3:
                    from uninform.bytecode import _conjugate_verb_tag
                    fn_m = _g_int(args[0])
                    _g_str(args[1])  # pop PNToVP()
                    is_neg = (fn_m in (-2, 0xFFFFFFFE))
                    vtag = _conjugate_verb_tag(lifter.conjugate_verb_addrs[fn_a], neg=is_neg)
                    stmts.append(f'say "{vtag}"')
                    continue
                if fn_a == getattr(lifter, "splice_snippet_addr", None) and len(args) >= 2:
                    pc_r = getattr(lifter, "players_command_ram", None)
                    is_pc = (pc_r is not None and getattr(args[0], "kind", None) == "ram" and args[0].val == pc_r)
                    r_i = _g_int(args[1])
                    if r_i == 0:
                        stmts.append("cut the player's command" if is_pc else "cut the matched text")
                    elif r_i is not None:
                        r_sp = lifter.resolve_string_block(r_i)
                        if r_sp is not None:
                            tgt_sp = "the player's command" if is_pc else "the matched text"
                            stmts.append(f'replace {tgt_sp} with "{_safe_str(r_sp)}"')
                    continue
                if fn_a == getattr(lifter, "of_class_addr", None) and len(args) >= 2 and args[1].kind == "const" and args[1].val in getattr(lifter.story, "objects_by_addr", {}):
                    cls_obj = lifter.story.objects_by_addr[args[1].val]
                    sn_cls = cls_obj.short_name or ""
                    if sn_cls.startswith("K") and "_" in sn_cls:
                        from uninform.model import canonical_kind_name
                        kn = canonical_kind_name(sn_cls, lifter.story.custom_kinds)
                        o1_c = _fmt_op(args[0], sim_stack)
                        if o1_c and dst_o.kind == "stack":
                            art_c = "an" if kn[0] in "aeiou" else "a"
                            sim_stack.append(f"__BOOL__:{o1_c} is {art_c} {kn}")
                    continue
                if fn_a == getattr(lifter, "text_ty_copy_addr", None) and len(args) >= 2:
                    dst_t = _fmt_op(args[0], sim_stack)
                    src_op = args[1]
                    str_cp = None
                    blk_a_cp = None
                    if src_op.kind == "stack" and sim_stack:
                        sv_cp = sim_stack.pop()
                        if isinstance(sv_cp, str) and sv_cp.startswith("__TXT_BLK__:"):
                            blk_a_cp = int(sv_cp.split(":", 1)[1])
                    elif src_op.kind == "const":
                        blk_a_cp = src_op.val
                    if blk_a_cp is not None:
                        raw_d = getattr(lifter, "data", b"")
                        ram_s = getattr(lifter, "ramstart", 0)
                        if ram_s <= blk_a_cp < len(raw_d) - 8:
                            tag_t, sp_t = int.from_bytes(raw_d[blk_a_cp:blk_a_cp+4], "big"), int.from_bytes(raw_d[blk_a_cp+4:blk_a_cp+8], "big")
                            if tag_t in (0x23, 0x24, 0x60) or (tag_t == 0x61 and sp_t in getattr(lifter.story, "all_strings", {})):
                                str_cp = getattr(lifter.story, "all_strings", {}).get(sp_t)
                            elif tag_t == 0x61 and 0x100 <= sp_t < ram_s and raw_d[sp_t] in (0xc0, 0xc1) and hasattr(lifter, "disassemble_routine"):
                                sub_i_cp = lifter.disassemble_routine(sp_t, max_instructions=60)
                                if sub_i_cp:
                                    sub_g_cp = lift_glulx_routine_via_cfg(lifter, f"{heading}_p10", sub_i_cp)
                                    from uninform.zcode_cfg import fold_inline_say
                                    str_cp = fold_inline_say(sub_g_cp)
                        if str_cp is None:
                            str_cp = getattr(lifter.story, "all_strings", {}).get(blk_a_cp)
                    if dst_t and str_cp is not None:
                        stmts.append(f'now {dst_t} is "{_safe_str(str_cp)}"')
                    continue
                if nm == "callfi" and len(args) == 1 and dst_o.mode == 0 and args[0].kind == "ram":
                    _rv_g = getattr(lifter, "ram_to_var", {}).get(args[0].val)
                    if args[0].val == getattr(lifter, "location_addr", None) or _rv_g == "location":
                        stmts.append('say "[location]"')
                        continue
                    if _rv_g == "the time of day":
                        stmts.append('say "[time of day]"')
                        continue
                if fn_a == getattr(lifter, "print_time_of_day_addr", None) and args:
                    from uninform.zcode_cfg import format_say_var_token
                    t_v = _fmt_op(args[0], sim_stack) or "the time of day"
                    stmts.append(f'say "[{format_say_var_token(t_v)}]"')
                    continue
                if fn_a in getattr(lifter, "kov_printer_map", {}) or fn_a in getattr(lifter, "kov_unit_map", {}):
                    if args:
                        k_v = _fmt_op(args[0], sim_stack)
                        if k_v:
                            stmts.append(f'say "[{k_v}]"')
                    continue
                def _is_time_norm_g(fa: int) -> bool:
                    if fa == getattr(lifter, "time_normalise_addr", None):
                        return True
                    c_tn = getattr(lifter, "_time_norm_cache", None)
                    if c_tn is None:
                        c_tn = {}
                        lifter._time_norm_cache = c_tn
                    if fa in c_tn:
                        return c_tn[fa]
                    rs = getattr(lifter, "ramstart", 0)
                    ok = False
                    if 0x100 <= fa < rs and hasattr(lifter, "disassemble_routine"):
                        sub_tn = lifter.disassemble_routine(fa, max_instructions=15, strict_return=False)
                        ok = any(si.name == "mod" and len(si.operands) >= 2 and si.operands[1].kind == "const" and si.operands[1].val == 1440 for si in sub_tn)
                    c_tn[fa] = ok
                    return ok
                if _is_time_norm_g(fn_a) and args:
                    t_norm = _fmt_op(args[0], sim_stack)
                    if t_norm and dst_o.kind == "stack":
                        sim_stack.append(t_norm)
                    elif t_norm and dst_o.kind == "local":
                        local_exprs[dst_o.val] = t_norm
                    continue
                if fn_a == getattr(lifter, "da_truthstate_addr", None) and args:
                    ts_v = _fmt_op(args[0], sim_stack)
                    if ts_v:
                        stmts.append(f'say "[{ts_v}]"')
                    continue
                if fn_a == getattr(lifter, "real_say_addr", None) and args:
                    from uninform.glulx_lifter import format_ieee754_float
                    rv_s = format_ieee754_float(args[0].val) if args[0].kind == "const" else _fmt_op(args[0], sim_stack)
                    if rv_s:
                        if rv_s[0].isdigit() or rv_s[0] == "-":
                            stmts.append(f'say "{rv_s}"')
                        else:
                            stmts.append(f'say "[{rv_s}]"')
                    continue
                if fn_a in getattr(lifter, "real_binop_addrs", {}) and len(args) >= 2:
                    from uninform.glulx_lifter import format_ieee754_float
                    sym_rb = lifter.real_binop_addrs[fn_a]
                    ra0 = format_ieee754_float(args[0].val) if args[0].kind == "const" else (_fmt_op(args[0], sim_stack) or "0.0")
                    ra1 = format_ieee754_float(args[1].val) if args[1].kind == "const" else (_fmt_op(args[1], sim_stack) or "0.0")
                    r_expr = f"({ra0} {sym_rb} {ra1})"
                    if dst_o.kind == "stack":
                        sim_stack.append(r_expr)
                    elif dst_o.kind == "local" and dst_o.val not in active_loop_locals:
                        local_exprs[dst_o.val] = r_expr
                    elif dst_o.kind == "ram":
                        temp_ram_exprs[dst_o.val] = r_expr
                    continue
                if fn_a == getattr(lifter, "real_cmp_addr", None) and len(args) >= 2:
                    from uninform.glulx_lifter import format_ieee754_float
                    ca0 = format_ieee754_float(args[0].val) if args[0].kind == "const" else (_fmt_op(args[0], sim_stack) or "0.0")
                    ca1 = format_ieee754_float(args[1].val) if args[1].kind == "const" else (_fmt_op(args[1], sim_stack) or "0.0")
                    rc_tok = f"__REAL_CMP__:{ca0}|{ca1}"
                    if dst_o.kind == "stack":
                        sim_stack.append(rc_tok)
                    elif dst_o.kind == "local" and dst_o.val not in active_loop_locals:
                        local_exprs[dst_o.val] = rc_tok
                    continue
                if fn_a == getattr(lifter, "text_ty_say_addr", None) and args:
                    if getattr(args[0], "kind", None) == "const":
                        s_blkg = lifter.resolve_string_block(args[0].val) if hasattr(lifter, "resolve_string_block") else None
                        if s_blkg is not None:
                            sc_bg = _safe_str(s_blkg)
                            if sc_bg:
                                stmts.append(f'say "{sc_bg}"')
                            continue
                    txt_v = _fmt_op(args[0], sim_stack)
                    if txt_v and not txt_v.startswith("__"):
                        from uninform.zcode_cfg import format_say_var_token
                        if txt_v.startswith('"') and txt_v.endswith('"'):
                            stmts.append(f"say {txt_v}")
                        elif txt_v.startswith("[") and txt_v.endswith("]"):
                            stmts.append(f'say "{txt_v}"')
                        elif not re.fullmatch(r"-?\d+", txt_v):
                            stmts.append(f'say "[{format_say_var_token(txt_v)}]"')
                    continue
                p_info_g = _classify_prop_helper_glulx(lifter, fn_a)
                if p_info_g:
                    p_val = f"__ITER__:{p_info_g[1]}" if p_info_g[0] == "iter" else (f"__BOOL__:{p_info_g[1]}" if p_info_g[0] == "every" else p_info_g[1])
                    if dst_o.kind == "stack":
                        sim_stack.append(p_val)
                    elif dst_o.kind == "local":
                        if dst_o.val not in active_loop_locals:
                            local_exprs[dst_o.val] = p_val
                    elif dst_o.kind == "ram":
                        temp_ram_exprs[dst_o.val] = p_val
                    continue
                # PrintSnippet(arg) -> players_command / matched_text / topic understood
                if len(args) == 1 and dst_o.mode == 0 and _is_print_snippet_glulx(lifter, fn_a):
                    pc_r = getattr(lifter, "players_command_ram", None)
                    mt_r = getattr(lifter, "matched_text_ram", None)
                    a0_p = args[0]
                    if pc_r is not None and getattr(a0_p, "kind", None) == "ram" and a0_p.val == pc_r:
                        stmts.append('say "[the player\'s command]"')
                    elif mt_r is not None and getattr(a0_p, "kind", None) == "ram" and a0_p.val == mt_r:
                        stmts.append('say "[the matched text]"')
                    else:
                        stmts.append('say "[the topic understood]"')
                    continue
                # SnippetMatches(players_command, Consult_Grammar_*) inside After reading a command
                if "after reading a command" in heading.lower() and len(args) >= 2 and getattr(args[1], "kind", None) == "const":
                    cg_w = _extract_consult_grammar_words_glulx(lifter, args[1].val)
                    if cg_w:
                        expr_cg = f'__BOOL__:the player\'s command matches "{cg_w}"'
                        if dst_o.kind == "stack":
                            sim_stack.append(expr_cg)
                        elif dst_o.kind == "local":
                            local_exprs[dst_o.val] = expr_cg
                        continue
                # RulebookFails() inside After reading a command followed by return 1 -> reject the player's command
                if (
                    "after reading a command" in heading.lower()
                    and nm == "callf" and not args and dst_o.mode == 0
                    and idx + 1 < n_inst
                    and blk.insts[idx + 1].name == "return"
                    and blk.insts[idx + 1].operands
                    and blk.insts[idx + 1].operands[0].kind == "const"
                    and blk.insts[idx + 1].operands[0].val == 1
                ):
                    stmts.append("reject the player's command")
                    continue
                if _is_integer_remainder_glulx(lifter, fn_a) and len(args) >= 2:
                    a_r = _fmt_op(args[0], sim_stack)
                    b_r = _fmt_op(args[1], sim_stack)
                    rem_e = f"(remainder after dividing {a_r} by {b_r})"
                    if dst_o.kind == "stack":
                        sim_stack.append(rem_e)
                    elif dst_o.kind == "local":
                        local_exprs[dst_o.val] = rem_e
                    elif dst_o.kind == "ram":
                        temp_ram_exprs[dst_o.val] = rem_e
                    continue
                # PlaceInScope(obj, 0/1) and ScopeWithin(obj)
                if "deciding the scope" in heading.lower() and dst_o.mode == 0 and args:
                    sc_o = _res_obj(args[0])
                    if sc_o:
                        if len(args) == 2 and getattr(args[1], "kind", None) == "const" and args[1].val in (0, 1):
                            lifter.place_in_scope_addr = fn_a
                            stmts.append(f"place {sc_o} in scope")
                            continue
                        if len(args) == 1:
                            lifter.scope_within_addr = fn_a
                            stmts.append(f"place the contents of {sc_o} in scope")
                            continue
                if fn_a == getattr(lifter, "place_in_scope_addr", None) and args:
                    sc_o = _res_obj(args[0])
                    if sc_o:
                        stmts.append(f"place {sc_o} in scope")
                        continue
                if fn_a == getattr(lifter, "scope_within_addr", None) and args:
                    sc_o = _res_obj(args[0])
                    if sc_o:
                        stmts.append(f"place the contents of {sc_o} in scope")
                        continue
                # TestVisibility(actor, obj) -> <actor> can see <obj>
                if _is_test_visibility_glulx(lifter, fn_a) and len(args) >= 2:
                    a_vis = _res_obj(args[0]) or _fmt_op(args[0], sim_stack)
                    o_vis = _res_obj(args[1]) or _fmt_op(args[1], sim_stack)
                    if a_vis and o_vis:
                        v_expr = f"__BOOL__:{a_vis} can see {o_vis}"
                        if dst_o.kind == "stack":
                            sim_stack.append(v_expr)
                        elif dst_o.kind == "local":
                            local_exprs[dst_o.val] = v_expr
                        elif dst_o.kind == "ram":
                            temp_ram_exprs[dst_o.val] = v_expr
                        continue
                if _is_random_range_glulx(lifter, fn_a) and len(args) >= 2:
                    a_r = _fmt_op(args[0], sim_stack)
                    b_r = _fmt_op(args[1], sim_stack)
                    rnd_e = f"(a random number from {a_r} to {b_r})"
                    if dst_o.kind == "stack":
                        sim_stack.append(rnd_e)
                    elif dst_o.kind == "local":
                        local_exprs[dst_o.val] = rnd_e
                    elif dst_o.kind == "ram":
                        temp_ram_exprs[dst_o.val] = rnd_e
                    continue
                soo_m = _classify_soo_glulx(lifter, fn_a)
                if soo_m:
                    stmts.append(f"__SOO_MODE__:{soo_m}")
                    if dst_o.kind == "stack":
                        sim_stack.append("0")
                    continue
                ram_s_fb = getattr(lifter, "ramstart", 0)
                if 0x100 <= fn_a < ram_s_fb:
                    if dst_o.mode == 0:
                        if _is_glulx_user_phrase(lifter, fn_a):
                            arg_strs = [_fmt_op(a, sim_stack) for a in args]
                            if not any("__" in a_s or "ram_" in a_s for a_s in arg_strs):
                                if arg_strs:
                                    stmts.append(f"run phrase_{fn_a:x} with {' and '.join(arg_strs)}")
                                else:
                                    stmts.append(f"run phrase_{fn_a:x}")
                    elif args and not (args[0].kind == "const" and args[0].val >= ram_s_fb):
                        a0 = _fmt_op(args[0], sim_stack)
                        if a0 and "__" not in a0 and "ram_" not in a0:
                            fn_expr = f"(result of fn_{fn_a:x} for {a0})"
                            if dst_o.kind == "stack":
                                sim_stack.append(fn_expr)
                            elif dst_o.kind == "local":
                                local_exprs[dst_o.val] = fn_expr
                            elif dst_o.kind == "ram":
                                temp_ram_exprs[dst_o.val] = fn_expr
                continue

            if nm == "aload" and len(inst.operands) >= 3:
                b_op, s_op, d_op = inst.operands[0], inst.operands[1], inst.operands[2]
                if s_op.kind == "stack" and sim_stack and isinstance(sim_stack[-1], str) and sim_stack[-1].startswith("__MSTACK_PARAM__:"):
                    ms_val_tok = sim_stack.pop().replace("__MSTACK_PARAM__", "__MSTACK_VAL__", 1)
                    if d_op.kind == "stack":
                        sim_stack.append(ms_val_tok)
                    elif d_op.kind == "ram":
                        temp_ram_exprs[d_op.val] = ms_val_tok
                    elif d_op.kind == "local":
                        local_exprs[d_op.val] = ms_val_tok
                    continue
                tbl_map = getattr(lifter, "table_to_var", {})
                if (
                    b_op.kind == "const"
                    and s_op.kind == "const"
                    and (b_op.val, s_op.val) not in tbl_map
                    and b_op.val == getattr(lifter, "gv_base", None)
                    and 10 <= s_op.val < 80
                ):
                    tbl_map[(b_op.val, s_op.val)] = f"gvar_{s_op.val}"
                if b_op.kind == "const" and s_op.kind == "const" and (b_op.val, s_op.val) in tbl_map:
                    vn_a = tbl_map[(b_op.val, s_op.val)]
                    if d_op.kind == "stack":
                        sim_stack.append(vn_a)
                    elif d_op.kind == "local":
                        local_exprs[d_op.val] = vn_a
                    elif d_op.kind == "ram":
                        temp_ram_exprs[d_op.val] = vn_a
                elif d_op.kind == "ram":
                    temp_ram_exprs.pop(d_op.val, None)
                continue

            if nm == "astore" and len(inst.operands) >= 3:
                b_op, s_op, v_op = inst.operands[0], inst.operands[1], inst.operands[2]
                if s_op.kind == "stack" and sim_stack and isinstance(sim_stack[-1], str) and sim_stack[-1].startswith("__MSTACK_PARAM__:"):
                    from uninform.zcode_cfg import register_action_variable
                    ms_p_tok = sim_stack.pop()
                    parts_gmw = ms_p_tok.split(":")
                    if len(parts_gmw) == 3 and parts_gmw[1].isdigit() and parts_gmw[2].isdigit():
                        vs_gmw = _res_obj(v_op) or _fmt_op(v_op, sim_stack)
                        if vs_gmw and not vs_gmw.startswith(("__", "ram_")):
                            av_k = "number" if re.fullmatch(r"-?\d+", vs_gmw) else "object"
                            av_nm = register_action_variable(getattr(lifter, "model", None), heading, int(parts_gmw[1]), int(parts_gmw[2]), av_k)
                            stmts.append(f"now {av_nm} is {vs_gmw}")
                    continue
                if b_op.kind == "const" and s_op.kind == "const" and (b_op.val, s_op.val) in getattr(lifter, "table_to_var", {}):
                    vn_a = lifter.table_to_var[(b_op.val, s_op.val)]
                    vs_a = _fmt_op(v_op, sim_stack)
                    vinfo = getattr(lifter, "gv_var_info", {}).get(vn_a)
                    is_time_v = bool(vinfo and "time" in vinfo[0])
                    m_inc_g = re.match(rf"^\({re.escape(vn_a)}\s*([+-])\s*(\d+)\)$", vs_a)
                    if vs_a.startswith("__MATH__:add:") or vs_a.startswith("__MATH__:sub:"):
                        _, mop, mval = vs_a.split(":", 2)
                        verb_m = "increase" if mop == "add" else "decrease"
                        if is_time_v:
                            unit_m = "minute" if mval == "1" else "minutes"
                            stmts.append(f"{verb_m} {vn_a} by {mval} {unit_m}")
                        else:
                            stmts.append(f"{verb_m} {vn_a} by {mval}")
                    elif m_inc_g:
                        verb_m = "increase" if m_inc_g.group(1) == "+" else "decrease"
                        mval = m_inc_g.group(2)
                        if is_time_v:
                            unit_m = "minute" if mval == "1" else "minutes"
                            stmts.append(f"{verb_m} {vn_a} by {mval} {unit_m}")
                        else:
                            stmts.append(f"{verb_m} {vn_a} by {mval}")
                    else:
                        if vinfo and "truth state" in vinfo[0] and vs_a in ("0", "1"):
                            vs_a = "true" if vs_a == "1" else "false"
                        stmts.append(f"now {vn_a} is {vs_a}")
                continue

            if nm in ("add", "sub", "mul", "div", "mod") and len(inst.operands) >= 3:
                dst = inst.operands[2]
                v_lhs = _fmt_op(inst.operands[0], sim_stack)
                v_rhs = str(inst.operands[1].val) if inst.operands[1].kind == "const" else (_fmt_op(inst.operands[1], sim_stack) or str(inst.operands[1].val))
                if dst.kind == "stack":
                    if nm == "mod":
                        sim_stack.append(f"(remainder after dividing {v_lhs} by {v_rhs})")
                    else:
                        op_sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[nm]
                        sim_stack.append(f"({v_lhs} {op_sym} {v_rhs})")
                elif dst.kind == "local":
                    if dst.val not in active_loop_locals:
                        if nm == "mod":
                            local_exprs[dst.val] = f"(remainder after dividing {v_lhs} by {v_rhs})"
                        else:
                            op_sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[nm]
                            local_exprs[dst.val] = f"({v_lhs} {op_sym} {v_rhs})"
                elif dst.kind == "ram" and dst.val == getattr(lifter, "score_ram_addr", None) and inst.operands[1].kind == "const" and nm in ("add", "sub"):
                    verb = "increase" if nm == "add" else "decrease"
                    stmts.append(f"{verb} the score by {inst.operands[1].val}")
                elif dst.kind == "ram" and dst.val in getattr(lifter, "ram_to_var", {}) and inst.operands[1].kind == "const" and nm in ("add", "sub"):
                    verb = "increase" if nm == "add" else "decrease"
                    stmts.append(f"{verb} {lifter.ram_to_var[dst.val]} by {inst.operands[1].val}")
                continue

            if nm in ("fadd", "fsub", "fmul", "fdiv", "fmod", "pow", "atan2") and len(inst.operands) >= 3:
                from uninform.glulx_lifter import format_ieee754_float
                dst = inst.operands[2]
                v_lhs = format_ieee754_float(inst.operands[0].val) if inst.operands[0].kind == "const" else (_fmt_op(inst.operands[0], sim_stack) or "0.0")
                v_rhs = format_ieee754_float(inst.operands[1].val) if inst.operands[1].kind == "const" else (_fmt_op(inst.operands[1], sim_stack) or "0.0")
                if nm in ("fadd", "fsub", "fmul", "fdiv"):
                    f_sym = {"fadd": "+", "fsub": "-", "fmul": "*", "fdiv": "/"}[nm]
                    f_expr = f"({v_lhs} {f_sym} {v_rhs})"
                elif nm == "fmod":
                    f_expr = f"(remainder after dividing {v_lhs} by {v_rhs})"
                elif nm == "pow":
                    f_expr = f"({v_lhs} to the power {v_rhs})"
                else:
                    f_expr = f"({v_lhs})"
                if dst.kind == "stack":
                    sim_stack.append(f_expr)
                elif dst.kind == "local" and dst.val not in active_loop_locals:
                    local_exprs[dst.val] = f_expr
                elif dst.kind == "ram":
                    temp_ram_exprs[dst.val] = f_expr
                continue

            if nm in ("numtof", "ftonumz", "ftonumn", "ceil", "floor", "sqrt", "exp", "log", "sin", "cos", "tan", "asin", "acos", "atan") and len(inst.operands) >= 2:
                from uninform.glulx_lifter import format_ieee754_float
                dst = inst.operands[1]
                if nm == "numtof":
                    v_in = f"{inst.operands[0].val}.0" if inst.operands[0].kind == "const" else (_fmt_op(inst.operands[0], sim_stack) or "0.0")
                    u_expr = v_in
                else:
                    v_in = format_ieee754_float(inst.operands[0].val) if inst.operands[0].kind == "const" else (_fmt_op(inst.operands[0], sim_stack) or "0.0")
                    u_map = {
                        "ftonumz": f"({v_in} to the nearest whole number)",
                        "ftonumn": f"({v_in} to the nearest whole number)",
                        "ceil": f"(ceiling of {v_in})",
                        "floor": f"(floor of {v_in})",
                        "sqrt": f"(square root of {v_in})",
                        "exp": f"(exponential of {v_in})",
                        "log": f"(logarithm of {v_in})",
                        "sin": f"(sine of {v_in})",
                        "cos": f"(cosine of {v_in})",
                        "tan": f"(tangent of {v_in})",
                        "asin": f"(arcsine of {v_in})",
                        "acos": f"(arccosine of {v_in})",
                        "atan": f"(arctangent of {v_in})",
                    }
                    u_expr = u_map.get(nm, v_in)
                if dst.kind == "stack":
                    sim_stack.append(u_expr)
                elif dst.kind == "local" and dst.val not in active_loop_locals:
                    local_exprs[dst.val] = u_expr
                elif dst.kind == "ram":
                    temp_ram_exprs[dst.val] = u_expr
                continue

            if nm in ("neg", "bitnot", "copyb", "copys", "sexb", "sexs") and len(inst.operands) >= 2:
                dst = inst.operands[1]
                v0_u = str(inst.operands[0].val) if inst.operands[0].kind == "const" else (_fmt_op(inst.operands[0], sim_stack) or "0")
                u_val = f"(0 - {v0_u})" if nm == "neg" else v0_u
                if dst.kind == "stack":
                    sim_stack.append(u_val)
                elif dst.kind == "local" and dst.val not in active_loop_locals:
                    local_exprs[dst.val] = u_val
                continue

            if nm in ("bitand", "bitor", "bitxor", "shiftl", "sshiftr", "ushiftr") and len(inst.operands) >= 3:
                dst = inst.operands[2]
                v_l = str(inst.operands[0].val) if inst.operands[0].kind == "const" else (_fmt_op(inst.operands[0], sim_stack) or "0")
                v_r = str(inst.operands[1].val) if inst.operands[1].kind == "const" else (_fmt_op(inst.operands[1], sim_stack) or "0")
                if dst.kind == "stack":
                    sim_stack.append(v_l)
                elif dst.kind == "local" and dst.val not in active_loop_locals:
                    local_exprs[dst.val] = v_l
                continue

            if nm in ("aloadb", "aloads", "astoreb", "astores") and len(inst.operands) >= 3:
                if nm in ("aloadb", "aloads"):
                    dst = inst.operands[2]
                    if dst.kind == "stack":
                        sim_stack.append("0")
                continue

            if nm in ("quit", "restart", "save", "restore", "saveundo", "restoreundo", "verify", "nop", "stkswap", "stkcount", "stkpeek", "stkroll", "stkcopy", "tailcall"):
                if nm == "stkswap" and len(sim_stack) >= 2:
                    sim_stack[-1], sim_stack[-2] = sim_stack[-2], sim_stack[-1]
                elif nm == "stkpeek" and len(inst.operands) >= 2 and inst.operands[1].kind == "stack":
                    sim_stack.append(sim_stack[-1] if sim_stack else "0")
                elif nm in ("stkcount", "save", "restore", "saveundo", "restoreundo", "verify") and inst.operands and inst.operands[-1].kind == "stack":
                    sim_stack.append("0")
                continue

            if nm == "glk" and len(inst.operands) >= 2 and inst.operands[0].kind == "const":
                sel = inst.operands[0].val
                n_args = inst.operands[1].val if inst.operands[1].kind == "const" else 0
                glk_args = [sim_stack.pop() for _ in range(min(n_args, len(sim_stack)))]
                if sel in (0x00E1, 0x00E2) and len(glk_args) >= 2:
                    stmts.append(f"display the Figure of Figure {glk_args[1].val if hasattr(glk_args[1], 'val') else glk_args[1]}")
                elif sel == 0x00F8 and len(glk_args) >= 2:
                    stmts.append(f"play the sound of Sound {glk_args[1].val if hasattr(glk_args[1], 'val') else glk_args[1]}")
                elif sel == 0x00F9 and len(glk_args) >= 2:
                    rep = glk_args[2].val if len(glk_args) >= 3 and glk_args[2].kind == "const" else 1
                    if rep == 0xFFFFFFFF:
                        stmts.append(f"play the sound of Sound {glk_args[1].val} in a loop")
                    elif rep > 1:
                        stmts.append(f"play the sound of Sound {glk_args[1].val} repeating {rep} times")
                    else:
                        stmts.append(f"play the sound of Sound {glk_args[1].val if hasattr(glk_args[1], 'val') else glk_args[1]}")
                elif sel == 0x00FA:
                    stmts.append("stop sound playback")
                elif sel == 0x002A:
                    stmts.append("clear the screen")
                elif sel == 0x002B and len(glk_args) >= 3:
                    stmts.append(f"move the cursor to column {glk_args[1].val}, row {glk_args[2].val}")
                elif sel == 0x0086 and glk_args and glk_args[0].kind == "const":
                    st_map = {0: "[roman type]", 1: "[italic type]", 3: "[bold type]", 4: "[bold type]", 5: "[fixed letter spacing]"}
                    if glk_args[0].val in st_map:
                        stmts.append(f'say "{st_map[glk_args[0].val]}"')
                elif sel == 0x00D2:
                    stmts.append("wait for any key")
                elif sel in (0x0004, 0x0005):
                    if len(inst.operands) >= 3 and inst.operands[2].kind == "stack":
                        sim_stack.append("__CAP__:glk_gestalt")
                elif 0x0040 <= sel <= 0x0049:
                    pass  # Glk stream management (open_memory / close / set_current / get_current)
                elif sel == 0x0001:
                    stmts.append("stop game abruptly")
                continue

            if is_last and nm in BRANCH_OPS:
                df_addr = getattr(lifter, "deadflag_addr", None)
                if nm in ("jz", "jnz") and len(inst.operands) >= 2:
                    op0 = inst.operands[0]
                    if op0.kind == "stack" and sim_stack and sim_stack[-1] == "__ABIDE_DONE__":
                        sim_stack.pop()
                        cond = None
                        continue
                    if df_addr and op0.kind == "ram" and op0.val == df_addr + 4:
                        cond = "not (the story has ended finally)" if nm == "jz" else "the story has ended finally"
                    elif df_addr and op0.kind == "ram" and op0.val == df_addr:
                        cond = "not (the story has ended)" if nm == "jz" else "the story has ended"
                    elif op0.kind == "ram" and op0.val in getattr(lifter, "internal_para_ram_addrs", set()):
                        cond = "__PARA_STATE__"
                    else:
                        v0 = _fmt_op(op0, sim_stack)
                        if nm == "jz":
                            if v0.startswith("__BOOL__:"):
                                cond = f"not ({v0.split(':', 1)[1]})"
                            elif v0.startswith("__TBL_LISTED__:"):
                                _, tname, ctype, vexpr = v0.split(":", 3)
                                cond = f"not ({vexpr} is a {ctype} listed in the {tname})"
                            else:
                                gv_i = getattr(lifter, "gv_var_info", {}).get(v0)
                                if v0 in route_vars:
                                    cond = f"{v0} is nothing"
                                else:
                                    cond = f"{v0} is false" if (gv_i and "truth state" in gv_i[0]) else f"{v0} is 0"
                        else:
                            if v0.startswith("__BOOL__:"):
                                cond = v0.split(":", 1)[1]
                            elif v0.startswith("__TBL_LISTED__:"):
                                _, tname, ctype, vexpr = v0.split(":", 3)
                                cond = f"{vexpr} is a {ctype} listed in the {tname}"
                            elif v0 in route_vars:
                                cond = f"{v0} is not nothing"
                            else:
                                cond = f"{v0} is not 0"
                elif nm in ("jfeq", "jfne", "jflt", "jfle", "jfgt", "jfge") and len(inst.operands) >= 3:
                    from uninform.glulx_lifter import format_ieee754_float
                    f_lhs = format_ieee754_float(inst.operands[0].val) if inst.operands[0].kind == "const" else (_fmt_op(inst.operands[0], sim_stack) or "0.0")
                    f_rhs = format_ieee754_float(inst.operands[1].val) if inst.operands[1].kind == "const" else (_fmt_op(inst.operands[1], sim_stack) or "0.0")
                    f_sym = {
                        "jfeq": "is", "jfne": "is not",
                        "jflt": "is less than", "jfgt": "is greater than",
                        "jfle": "is at most", "jfge": "is at least",
                    }[nm]
                    cond = f"{f_lhs} {f_sym} {f_rhs}"
                elif nm in ("jisnan", "jisinf") and len(inst.operands) >= 2:
                    _ = _fmt_op(inst.operands[0], sim_stack)
                    cond = "__DEBUG_RULES_FALSE__"
                elif nm in ("jeq", "jne", "jlt", "jgt", "jle", "jge", "jltu", "jgeu", "jgtu", "jleu") and len(inst.operands) >= 3:
                    _va_addr = getattr(lifter, "var_action_addr", None)
                    if nm in ("jeq", "jne") and _va_addr and inst.operands[0].kind == "ram" and inst.operands[0].val == _va_addr and inst.operands[1].kind == "const":
                        cond = "__DEBUG_RULES_ZERO__" if nm == "jeq" else "__DEBUG_RULES_FALSE__"
                        continue
                    td_g = getattr(lifter, "thedark_addr", None)
                    if nm in ("jeq", "jne") and td_g and (
                        (inst.operands[0].kind == "const" and inst.operands[0].val == td_g)
                        or (inst.operands[1].kind == "const" and inst.operands[1].val == td_g)
                    ):
                        cond = "in darkness" if nm == "jeq" else "not in darkness"
                        continue
                    lhs = _fmt_op(inst.operands[0], sim_stack)
                    rhs = _fmt_op(inst.operands[1], sim_stack)
                    sym = {
                        "jeq": "is", "jne": "is not",
                        "jlt": "<", "jgt": ">", "jle": "is at most", "jge": "is at least",
                        "jltu": "<", "jgtu": ">", "jleu": "is at most", "jgeu": "is at least",
                    }[nm]
                    if isinstance(lhs, str) and lhs.startswith("__REAL_CMP__:") and rhs == "0":
                        _rc_a, _rc_b = lhs.split(":", 1)[1].split("|", 1)
                        _rc_sym = {
                            "jeq": "is", "jne": "is not",
                            "jlt": "is less than", "jgt": "is greater than",
                            "jle": "is at most", "jge": "is at least",
                        }.get(nm, "is")
                        cond = f"{_rc_a} {_rc_sym} {_rc_b}"
                        continue
                    from uninform.zcode_cfg import try_format_time_comparison
                    t_cmp = try_format_time_comparison(lhs, sym, rhs)
                    if t_cmp:
                        cond = t_cmp
                        continue
                    if nm in ("jeq", "jne"):
                        if lhs.startswith("__BOOL__:") and rhs in ("0", "1", "false", "true"):
                            inner_b = lhs.split(":", 1)[1]
                            is_truthy = (nm == "jeq") == (rhs in ("1", "true"))
                            cond = inner_b if is_truthy else _negate(inner_b)
                            continue
                        if rhs.startswith("__BOOL__:") and lhs in ("0", "1", "false", "true"):
                            inner_b = rhs.split(":", 1)[1]
                            is_truthy = (nm == "jeq") == (lhs in ("1", "true"))
                            cond = inner_b if is_truthy else _negate(inner_b)
                            continue
                        if lhs.startswith("__COMP_PARENT__:"):
                            part_o = lhs.split(":", 1)[1]
                            cond = f"{part_o} is {'part' if nm == 'jeq' else 'not part'} of {rhs}"
                            continue
                        if rhs.startswith("__COMP_PARENT__:"):
                            part_o = rhs.split(":", 1)[1]
                            cond = f"{part_o} is {'part' if nm == 'jeq' else 'not part'} of {lhs}"
                            continue
                        if lhs == "the player" and rhs.startswith("__HOLDER__:"):
                            held_o = rhs.split(":", 1)[1]
                            cond = f"the player {'carries' if nm == 'jeq' else 'does not carry'} {held_o}"
                            continue
                        if rhs == "the player" and lhs.startswith("__HOLDER__:"):
                            held_o = lhs.split(":", 1)[1]
                            cond = f"the player {'carries' if nm == 'jeq' else 'does not carry'} {held_o}"
                            continue
                        if lhs.startswith("__HOLDER__:"):
                            held_o = lhs.split(":", 1)[1]
                            cond = f"the holder of {held_o} is {'not ' if nm == 'jne' else ''}{rhs}"
                            continue
                        if rhs.startswith("__HOLDER__:"):
                            held_o = rhs.split(":", 1)[1]
                            cond = f"the holder of {held_o} is {'not ' if nm == 'jne' else ''}{lhs}"
                            continue
                        if lhs.startswith("__LOCATION__:") or rhs.startswith("__LOCATION__:"):
                            loc_o, target_o = (lhs.split(":", 1)[1], rhs) if lhs.startswith("__LOCATION__:") else (rhs.split(":", 1)[1], lhs)
                            model_rooms = {r.lower() for r in getattr(getattr(lifter, "model", None), "rooms", {})}
                            is_room_tgt = target_o.lower().removeprefix("the ") in model_rooms
                            if is_room_tgt:
                                cond = f"the location of {loc_o} is {'not ' if nm == 'jne' else ''}{target_o}"
                            else:
                                cond = f"{loc_o} is {'not ' if nm == 'jne' else ''}in {target_o}"
                            continue
                        matched_containment = False
                        for c_pref, pos_v, neg_v in (
                            ("__CARRIER__:", "carries", "does not carry"),
                            ("__WEARER__:", "wears", "does not wear"),
                        ):
                            if rhs.startswith(c_pref) and lhs not in ("0", "nothing"):
                                held_o = rhs.split(":", 1)[1]
                                cond = f"{lhs} {pos_v if nm == 'jeq' else neg_v} {held_o}"
                                matched_containment = True
                                break
                            if lhs.startswith(c_pref) and rhs not in ("0", "nothing"):
                                held_o = lhs.split(":", 1)[1]
                                cond = f"{rhs} {pos_v if nm == 'jeq' else neg_v} {held_o}"
                                matched_containment = True
                                break
                        if matched_containment:
                            continue
                    if nm in ("jeq", "jne"):
                        if rhs.startswith("__REL_FOLLOW__:"):
                            _, v3s_rf, r_obj = rhs.split(":", 2)
                            cond = f"{lhs} {v3s_rf} {r_obj}" if nm == "jeq" else f"not ({lhs} {v3s_rf} {r_obj})"
                            continue
                        if lhs.startswith("__REL_FOLLOW__:"):
                            _, v3s_rf, r_obj = lhs.split(":", 2)
                            cond = f"{rhs} {v3s_rf} {r_obj}" if nm == "jeq" else f"not ({rhs} {v3s_rf} {r_obj})"
                            continue
                    if sym in ("<", ">"):
                        sym = "is less than" if sym == "<" else "is greater than"
                    from uninform.zcode_cfg import try_format_kov_comparison
                    cond = try_format_kov_comparison(lifter, lhs, sym, rhs) or f"{lhs} {sym} {rhs}"
            elif nm == "return" and inst.operands:
                op_r = inst.operands[0]
                h_low = heading.strip().lower()
                if h_low.startswith("rule for deciding the concealed possessions") and op_r.kind == "const" and op_r.val == 1:
                    prev_is_rbs = (
                        idx > 0
                        and blk.insts[idx - 1].name == "callf"
                        and blk.insts[idx - 1].operands
                        and blk.insts[idx - 1].operands[0].val == getattr(lifter, "rulebook_succeeds_addr", None)
                    )
                    if not prev_is_rbs:
                        stmts.append("yes")
                    continue
                if h_low.startswith("to decide "):
                    rv = _fmt_op(op_r, sim_stack)
                    if h_low.startswith("to decide whether"):
                        stmts.append("decide yes" if rv == "1" else "decide no")
                    else:
                        stmts.append(f"decide on {rv}")
                    continue
                if (
                    op_r.kind == "const"
                    and op_r.val == 0
                    and heading.strip().lower().startswith("instead ")
                    and "continue the action" not in stmts
                    and not any("end the story" in s for s in stmts)
                    and not any(ik.name == "jle" for ik in blk.insts)
                    and (stmts or blk.start_addr > entry)
                ):
                    stmts.append("continue the action")
                elif (
                    op_r.kind == "const"
                    and op_r.val in (1, 2)
                    and heading.strip().lower().startswith(("before ", "check "))
                    and stmts
                    and "stop the action" not in stmts
                    and not any("end the story" in s for s in stmts)
                ):
                    stmts.append("stop the action")

        return stmts, cond, sim_stack

    def _negate(c: str) -> str:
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

    visited: Set[int] = set()

    def _lift_region(cur_entry: Optional[int], stop: Optional[int], depth: int = 0) -> List[str]:
        if cur_entry is None or cur_entry == stop or cur_entry not in blocks or depth > 12:
            return []
        out: List[str] = []
        curr = cur_entry
        carry_stack: List[Any] = []
        while curr is not None and curr != stop and curr in blocks:
            if curr in visited:
                break
            if curr in natural_loops and depth < 10:
                loop_nodes = natural_loops[curr]
                visited.add(curr)
                hblk = blocks[curr]
                exit_b = next((s for s in hblk.succs if s not in loop_nodes), None)
                body_b = next((s for s in hblk.succs if s in loop_nodes and s != curr), None)
                if exit_b is None:
                    for ln_a in sorted(loop_nodes):
                        ex = next((s for s in blocks[ln_a].succs if s not in loop_nodes), None)
                        if ex is not None:
                            exit_b = ex
                            break

                def _alloc_item_var_g() -> str:
                    used = set(local_exprs.values())
                    if "item" not in used:
                        return "item"
                    idx = 2
                    while f"item_{idx}" in used:
                        idx += 1
                    return f"item_{idx}"

                counted_hdr_g: Optional[str] = None
                iter_hdr_g: Optional[str] = None
                bound_loc_g: Optional[int] = None
                prev_bound_expr_g: Optional[str] = None
                needs_hdr_bound_g = False
                counted_v_nm_g = ""
                counted_a_init_g = "1"
                last_hg = hblk.insts[-1] if hblk.insts else None
                if (
                    last_hg is not None
                    and last_hg.name == "jgt"
                    and len(last_hg.operands) >= 2
                    and last_hg.operands[0].kind == "local"
                    and hblk.true_target == exit_b
                ):
                    lv = last_hg.operands[0].val
                    has_inc_lv = any(
                        ik.name == "add"
                        and len(ik.operands) >= 3
                        and ik.operands[0].kind == "local"
                        and ik.operands[0].val == lv
                        and ik.operands[1].kind == "const"
                        and ik.operands[1].val == 1
                        and ik.operands[2].kind == "local"
                        and ik.operands[2].val == lv
                        for ln_a in loop_nodes
                        for ik in blocks[ln_a].insts
                    )
                    if has_inc_lv:
                        tbl_loop_obj_g = None
                        list_loop_var_g = None
                        for ih_g in hblk.insts[:-1]:
                            if ih_g.name in ("callfi", "call") and ih_g.operands and ih_g.operands[0].kind == "const":
                                if getattr(lifter, "table_rows_addr", None) and ih_g.operands[0].val == lifter.table_rows_addr and len(ih_g.operands) >= 2:
                                    op_t = ih_g.operands[1]
                                    if op_t.kind == "const":
                                        tbl_loop_obj_g = getattr(lifter, "ram_to_table", {}).get(op_t.val)
                                    elif op_t.kind == "local" and op_t.val in local_tables:
                                        tbl_loop_obj_g = local_tables[op_t.val]
                                    elif op_t.kind == "ram" and op_t.val in ram_tables:
                                        tbl_loop_obj_g = ram_tables[op_t.val]
                                elif getattr(lifter, "list_get_length_addr", None) and ih_g.operands[0].val == lifter.list_get_length_addr and len(ih_g.operands) >= 2:
                                    list_loop_var_g = _fmt_op(ih_g.operands[1], [])
                        if tbl_loop_obj_g is not None:
                            counted_hdr_g = f"repeat through the {tbl_loop_obj_g.name}:"
                            in_table_repeat[0] = True
                        elif list_loop_var_g is not None:
                            loop_counter[0] += 1
                            v_nm = f"n_{loop_counter[0]}"
                            item_lv = list_item_locals.get(list_loop_var_g)
                            if item_lv is not None:
                                bound_loc_g = item_lv
                                prev_bound_expr_g = local_exprs.get(item_lv)
                                local_exprs[item_lv] = v_nm
                                active_loop_locals.add(item_lv)
                            counted_hdr_g = f"repeat with {v_nm} running through {list_loop_var_g}:"
                        else:
                            counted_a_init_g = local_exprs.get(lv, "1")
                            loop_counter[0] += 1
                            counted_v_nm_g = f"n_{loop_counter[0]}"
                            bound_loc_g = lv
                            prev_bound_expr_g = local_exprs.get(lv)
                            local_exprs[lv] = counted_v_nm_g
                            active_loop_locals.add(lv)
                            if last_hg.operands[1].kind == "stack":
                                needs_hdr_bound_g = True
                            else:
                                b_end = str(last_hg.operands[1].val) if last_hg.operands[1].kind == "const" else _fmt_op(last_hg.operands[1], [])
                                counted_hdr_g = f"repeat with {counted_v_nm_g} running from {counted_a_init_g} to {b_end}:"
                elif (
                    last_hg is not None
                    and last_hg.name == "jz"
                    and last_hg.operands
                    and last_hg.operands[0].kind == "local"
                    and hblk.true_target == exit_b
                ):
                    lv = last_hg.operands[0].val
                    if local_exprs.get(lv, "").startswith("__ITER__:"):
                        iter_desc = local_exprs[lv].split(":", 1)[1]
                        item_var_g = _alloc_item_var_g()
                        bound_loc_g = lv
                        prev_bound_expr_g = local_exprs.get(lv)
                        local_exprs[lv] = item_var_g
                        active_loop_locals.add(lv)
                        iter_hdr_g = f"repeat with {item_var_g} running through {iter_desc}:"

                hstmts, hcond, _ = _lift_block(hblk, carry_stack)
                carry_stack = []
                if needs_hdr_bound_g:
                    b_end = "0"
                    if hcond and " is greater than " in hcond:
                        b_end = hcond.split(" is greater than ", 1)[1].strip()
                    counted_hdr_g = f"repeat with {counted_v_nm_g} running from {counted_a_init_g} to {b_end}:"
                blines = list(hstmts)
                if body_b is not None:
                    blines.extend(_lift_region(body_b, curr, depth + 1))

                if bound_loc_g is not None:
                    active_loop_locals.discard(bound_loc_g)
                    if prev_bound_expr_g is not None:
                        local_exprs[bound_loc_g] = prev_bound_expr_g
                    else:
                        local_exprs.pop(bound_loc_g, None)
                in_table_repeat[0] = False

                if blines:
                    if counted_hdr_g:
                        out.append(counted_hdr_g)
                    elif iter_hdr_g:
                        out.append(iter_hdr_g)
                    elif hcond:
                        lc = _negate(hcond) if hblk.true_target == exit_b else hcond
                        out.append(f"while {lc}:")
                    else:
                        out.append("while 1 is 1:")
                    for bl in blines:
                        out.append("\t" + bl)
                curr = exit_b
                continue

            visited.add(curr)
            blk = blocks[curr]
            stmts, cond, out_stack = _lift_block(blk, carry_stack)
            carry_stack = []
            out.extend(stmts)

            if blk.true_target is not None or blk.false_target is not None:
                if cond == "__DEBUG_RULES_ZERO__":
                    carry_stack = out_stack
                    curr = blk.true_target
                    continue
                if cond == "__DEBUG_RULES_FALSE__":
                    carry_stack = out_stack
                    curr = blk.false_target
                    continue
                merge = ipdom.get(curr)
                if merge == curr:
                    merge = stop
                t_blk = blk.true_target
                f_blk = blk.false_target
                if (t_blk is None) != (f_blk is None) and merge in (t_blk, f_blk):
                    merge = stop

                def _g_bool_leaf(b_addr: Optional[int], stop_addr: Optional[int]) -> Optional[int]:
                    if b_addr is None or b_addr not in blocks:
                        return None
                    bb = blocks[b_addr]
                    if bb.true_target is not None or bb.false_target is not None or bb.succs != [stop_addr]:
                        return None
                    non_j = [ik for ik in bb.insts if ik.name != "jump"]
                    if len(non_j) == 1 and non_j[0].name == "copy" and len(non_j[0].operands) >= 2:
                        s_o, d_o = non_j[0].operands[0], non_j[0].operands[1]
                        if s_o.kind == "const" and s_o.val in (0, 1) and d_o.kind == "stack":
                            return s_o.val
                    return None

                if cond and merge is not None:
                    tb_v = _g_bool_leaf(t_blk, merge)
                    fb_v = _g_bool_leaf(f_blk, merge)
                    if tb_v is not None and fb_v is not None and tb_v != fb_v:
                        bool_c = cond if tb_v == 1 else _negate(cond)
                        carry_stack = list(out_stack) + [f"__BOOL__:{bool_c}"]
                        curr = merge
                        continue

                if cond and (
                    (cond.startswith("not (") and cond.endswith(")"))
                    or (
                        t_blk not in (None, merge, stop)
                        and f_blk not in (None, merge, stop)
                        and f_blk < t_blk
                        and (" does not carry " in cond or " is not " in cond or " is not part of " in cond)
                    )
                ):
                    cond = _negate(cond)
                    t_blk, f_blk = f_blk, t_blk
                saved_vis = set(visited)
                t_lines = _lift_region(t_blk, merge if merge is not None else stop, depth + 1) if t_blk not in (None, merge, stop) else []
                visited_after_t = set(visited)
                visited.clear()
                visited.update(saved_vis)
                f_lines = _lift_region(f_blk, merge if merge is not None else stop, depth + 1) if f_blk not in (None, merge, stop) else []
                visited.update(visited_after_t)
                if cond and ("__TABLE_ROW_IS_BLANK__" in cond or "__PARA_STATE__" in cond):
                    out.extend(t_lines if t_lines else f_lines)
                elif cond and (t_lines or f_lines):
                    if t_lines and f_lines:
                        out.append(f"if {cond}:")
                        out.extend("\t" + l for l in t_lines)
                        out.append("otherwise:")
                        out.extend("\t" + l for l in f_lines)
                    elif t_lines:
                        out.append(f"if {cond}:")
                        out.extend("\t" + l for l in t_lines)
                    else:
                        out.append(f"if {_negate(cond)}:")
                        out.extend("\t" + l for l in f_lines)
                else:
                    out.extend(t_lines)
                    out.extend(f_lines)
                curr = merge
            elif len(blk.succs) == 1:
                if blk.succs[0] <= curr:
                    break
                curr = blk.succs[0]
            else:
                break
        return out

    from uninform.zcode_cfg import collapse_say_one_of, _rewrite_random_chance
    raw_out = collapse_say_one_of(_lift_region(entry, None))
    raw_out = [
        re.sub(
            r"^(\t*(?:if|while)\s+)(.+):$",
            lambda m: m.group(1) + _rewrite_random_chance(m.group(2)) + ":",
            ln,
        )
        for ln in raw_out
    ]
    if any(ln != "say line break" and not ln.endswith("line break") for ln in raw_out):
        raw_out = [ln for ln in raw_out if ln.lstrip() != "say line break"]
    # Merge consecutive same-indent say chunks (so e.g. 'say "A="'; 'say "[gvar_10]"'; 'say "."' become one line)
    from uninform.zcode_cfg import _append_say_chunk
    merged_out: List[str] = []
    for ln in raw_out:
        m_cur = re.match(r'^(\t*)say "(.*)"$', ln)
        m_prv = re.match(r'^(\t*)say "(.*)"$', merged_out[-1]) if merged_out else None
        if m_cur and m_prv and m_cur.group(1) == m_prv.group(1):
            merged_txt = _append_say_chunk(m_prv.group(2), m_cur.group(2))
            merged_out[-1] = f'{m_prv.group(1)}say "{merged_txt}"'
        else:
            merged_out.append(ln)
    raw_out = merged_out
    # Clean trailing/leading spaces on standalone say lines (preserving inner spacing when folded)
    if any(not ln.lstrip().startswith(('say "', "if ", "otherwise:")) for ln in raw_out):
        raw_out = [
            re.sub(r'^(\t*)say "(.*)"$', lambda m: f'{m.group(1)}say "{m.group(2).strip(chr(13) + chr(10))}"', ln)
            for ln in raw_out
        ]
    return raw_out
