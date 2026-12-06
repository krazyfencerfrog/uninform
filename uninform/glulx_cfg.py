"""
General Basic-Block CFG, Dominator/Loop, and Post-Dominator Lifter for Glulx Bytecode.

Mirrors uninform/zcode_cfg.py for Glulx routines:
1. Splits disassembled GlulxInstruction streams into basic blocks using branch/jump targets.
2. Computes forward dominators (natural loops) and Cooper-Harvey-Kennedy immediate post-dominators (if / otherwise merge points).
3. Tracks a symbolic Glulx stack and lifts structured `if / otherwise:`, `while ...:`, text output, arithmetic, and Glk screen/multimedia calls.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


BRANCH_OPS = {"jz", "jnz", "jeq", "jne", "jlt", "jgt", "jle", "jge"}
TERM_OPS = {"return", "tailcall", "quit", "restart"}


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
    return s.replace('"', "'").strip()


def lift_glulx_routine_via_cfg(lifter: Any, heading: str, instructions: List[Any]) -> List[str]:
    """Lift a Glulx routine instruction sequence using basic-block CFG, post-dominators, and natural loops."""
    blocks, order = build_glulx_cfg(instructions)
    if not blocks or not order:
        return []
    entry = order[0]
    ipdom = compute_glulx_postdominators(blocks)
    natural_loops = find_glulx_natural_loops(blocks, entry)

    def _fmt_op(op: Any, stack: List[Any]) -> str:
        if op.kind == "stack":
            if stack:
                top = stack.pop()
                return str(top.val) if hasattr(top, "val") else str(top)
            return "it"
        if op.kind == "ram":
            if op.val in getattr(lifter, "ram_to_var", {}):
                return lifter.ram_to_var[op.val]
            if op.val in getattr(lifter, "ram_to_obj", {}):
                return lifter.ram_to_obj[op.val]
            return f"ram_{op.val:x}"
        if op.kind == "local":
            return f"local_{op.val}"
        return str(op.val)

    def _lift_block(blk: GlulxBasicBlock) -> Tuple[List[str], Optional[str]]:
        stmts: List[str] = []
        sim_stack: List[Any] = []
        cond: Optional[str] = None
        n_inst = len(blk.insts)

        for idx, inst in enumerate(blk.insts):
            is_last = (idx == n_inst - 1)
            nm = inst.name

            if nm == "copy" and len(inst.operands) >= 2:
                src, dst = inst.operands[0], inst.operands[1]
                if dst.kind == "stack":
                    sim_stack.append(src)
                elif dst.kind == "ram" and dst.val in getattr(lifter, "ram_to_var", {}):
                    vname = lifter.ram_to_var[dst.val]
                    stmts.append(f"now {vname} is {_fmt_op(src, sim_stack)}")
                continue

            if nm == "streamstr" and inst.operands and inst.operands[0].kind == "const":
                s_ptr = inst.operands[0].val
                s_val = getattr(lifter.story, "all_strings", {}).get(s_ptr)
                if s_val and _safe_str(s_val) and not s_val.startswith("["):
                    stmts.append(f'say "{_safe_str(s_val)}"')
                continue

            if nm == "streamnum" and inst.operands:
                stmts.append(f'say "[{_fmt_op(inst.operands[0], sim_stack)}]"')
                continue

            if nm == "streamchar" and inst.operands and inst.operands[0].kind == "const":
                ch = inst.operands[0].val
                if ch == 10:
                    stmts.append("say line break")
                elif 32 <= ch <= 126:
                    stmts.append(f'say "{chr(ch) if ch != 34 else chr(39)}"')
                continue

            if nm in ("add", "sub") and len(inst.operands) >= 3:
                dst = inst.operands[2]
                if dst.kind == "ram" and dst.val == getattr(lifter, "score_ram_addr", None) and inst.operands[1].kind == "const":
                    verb = "increase" if nm == "add" else "decrease"
                    stmts.append(f"{verb} the score by {inst.operands[1].val}")
                elif dst.kind == "ram" and dst.val in getattr(lifter, "ram_to_var", {}) and inst.operands[1].kind == "const":
                    verb = "increase" if nm == "add" else "decrease"
                    stmts.append(f"{verb} {lifter.ram_to_var[dst.val]} by {inst.operands[1].val}")
                continue

            if nm == "glk" and len(inst.operands) >= 2 and inst.operands[0].kind == "const":
                sel = inst.operands[0].val
                n_args = inst.operands[1].val if inst.operands[1].kind == "const" else 0
                glk_args = [sim_stack.pop() for _ in range(min(n_args, len(sim_stack)))]
                if sel in (0x00E1, 0x00E2) and len(glk_args) >= 2:
                    stmts.append(f"display the Figure of Figure {glk_args[1].val}")
                elif sel == 0x00F8 and len(glk_args) >= 2:
                    stmts.append(f"play the sound of Sound {glk_args[1].val}")
                elif sel == 0x00F9 and len(glk_args) >= 2:
                    rep = glk_args[2].val if len(glk_args) >= 3 and glk_args[2].kind == "const" else 1
                    if rep == 0xFFFFFFFF:
                        stmts.append(f"play the sound of Sound {glk_args[1].val} in a loop")
                    elif rep > 1:
                        stmts.append(f"play the sound of Sound {glk_args[1].val} repeating {rep} times")
                    else:
                        stmts.append(f"play the sound of Sound {glk_args[1].val}")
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
                elif sel == 0x0001:
                    stmts.append("stop game abruptly")
                continue

            if is_last and nm in BRANCH_OPS:
                if nm == "jz" and len(inst.operands) >= 2:
                    cond = f"{_fmt_op(inst.operands[0], sim_stack)} is 0"
                elif nm == "jnz" and len(inst.operands) >= 2:
                    cond = f"{_fmt_op(inst.operands[0], sim_stack)} is not 0"
                elif nm in ("jeq", "jne", "jlt", "jgt", "jle", "jge") and len(inst.operands) >= 3:
                    lhs = _fmt_op(inst.operands[0], sim_stack)
                    rhs = _fmt_op(inst.operands[1], sim_stack)
                    sym = {"jeq": "is", "jne": "is not", "jlt": "<", "jgt": ">", "jle": "is at most", "jge": "is at least"}[nm]
                    cond = f"{lhs} {sym} {rhs}"

        return stmts, cond

    def _negate(c: str) -> str:
        if " is not " in c:
            return c.replace(" is not ", " is ", 1)
        if " is at most " in c:
            return c.replace(" is at most ", " > ", 1)
        if " is at least " in c:
            return c.replace(" is at least ", " < ", 1)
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
        while curr is not None and curr != stop and curr in blocks:
            if curr in visited:
                break
            if curr in natural_loops and depth < 10:
                loop_nodes = natural_loops[curr]
                visited.add(curr)
                hblk = blocks[curr]
                hstmts, hcond = _lift_block(hblk)
                exit_b = next((s for s in hblk.succs if s not in loop_nodes), None)
                body_b = next((s for s in hblk.succs if s in loop_nodes and s != curr), None)
                blines = list(hstmts)
                if body_b is not None:
                    blines.extend(_lift_region(body_b, curr, depth + 1))
                if blines:
                    if hcond:
                        lc = _negate(hcond) if hblk.true_target == exit_b else hcond
                        out.append(f"while {lc}:")
                    else:
                        out.append("repeat:")
                    for bl in blines:
                        out.append("\t" + bl)
                curr = exit_b
                continue

            visited.add(curr)
            blk = blocks[curr]
            stmts, cond = _lift_block(blk)
            out.extend(stmts)

            if blk.true_target is not None or blk.false_target is not None:
                merge = ipdom.get(curr)
                if merge == curr:
                    merge = stop
                t_lines = _lift_region(blk.true_target, merge if merge is not None else stop, depth + 1) if blk.true_target not in (None, merge, stop) else []
                f_lines = _lift_region(blk.false_target, merge if merge is not None else stop, depth + 1) if blk.false_target not in (None, merge, stop) else []
                if cond and (t_lines or f_lines):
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

    return _lift_region(entry, None)
