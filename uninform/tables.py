"""
Inform 7 table array reconstruction from Glulx RAM.

Scans Glulx RAM for Inform 7 Table arrays and headers,
decoding rows and columns into Table models.
"""

import re
import struct
from typing import Dict, List, Optional, Set, Tuple
from uninform.model import Table, TableColumn
from uninform.glulx import GlulxStory


STANDARD_TABLES = {
    "Table of Final Question Options",
    "Table of Locale Priorities",
    "Table of Ordinary Status",
    "Table of Status",
    "Table of Alternative Status",
    "Table of Public Library Hints",
    "Table of Library Rules",
    "Table of Standard Actions",
    "Table of Shallow Menu Status",
    "Table of Deep Menu Status",
    "Table of Menu Commands",
}


def infer_col_kind_and_normalize(values: List[str]) -> Tuple[str, List[str]]:
    """Infer column kind (text vs number) and ensure homogenous cell formatting."""
    has_text = any(v != "--" and (v.startswith('"') or not v.lstrip("-").isdigit()) for v in values)
    if has_text:
        norm = []
        for v in values:
            if v == "--":
                norm.append("--")
            elif v.startswith('"') and v.endswith('"'):
                norm.append(v)
            else:
                norm.append(f'"{v}"')
        return "text", norm
    else:
        norm = []
        for v in values:
            if v == "--":
                norm.append("--")
            elif v.lstrip("-").isdigit():
                norm.append(v)
            else:
                norm.append("0")
        return "number", norm


def _normalize_table_column_names(table_name: str, columns: List[TableColumn]) -> None:
    """Apply canonical column names for built-in Inform 7 special tables (e.g., Table of Rankings)."""
    if table_name.lower() == "table of rankings" and len(columns) == 2:
        columns[0].name = "Score"
        columns[1].name = "Rank"


def extract_tables_from_glulx(story: GlulxStory) -> List[Table]:
    """
    Extract author-defined tables from Glulx RAM.
    """
    data = story.raw_data
    ramstart = story.ramstart
    endmem = story.endmem

    def read_u32(addr: int) -> int:
        if 0 <= addr <= len(data) - 4:
            return struct.unpack(">I", data[addr:addr + 4])[0]
        return 0

    from uninform.bytecode import GlulxLifter
    _disasm = GlulxLifter.__new__(GlulxLifter)
    _disasm.data = data
    _disasm.ramstart = ramstart

    def decode_glulx_gpr(r_addr: int) -> Optional[str]:
        if r_addr < 0x100 or r_addr >= ramstart - 12 or data[r_addr] not in (0xc0, 0xc1):
            return None
        try:
            insns = _disasm.disassemble_routine(r_addr, max_instructions=80)
        except Exception:
            return None
        if not insns:
            return None
        branches: List[Tuple[bool, List[str]]] = []
        cur_words: List[str] = []
        cur_has_wn_restore = False
        for ins in insns:
            mnem = ins.name
            if mnem == "copy" and len(ins.operands) >= 2 and ins.operands[0].kind == "local" and ins.operands[1].kind == "ram":
                if cur_words:
                    cur_has_wn_restore = True
            elif mnem in ("jeq", "jne"):
                for op in ins.operands:
                    if op.kind == "const" and ramstart <= op.val < len(data) - 4 and data[op.val] == 0x60:
                        end_w = data.find(b"\x00", op.val + 1, min(op.val + 32, len(data)))
                        if end_w > op.val + 1:
                            wb = data[op.val + 1:end_w]
                            try:
                                ws = wb.decode("ascii")
                            except UnicodeDecodeError:
                                continue
                            if ws.isprintable() and ws not in cur_words:
                                cur_words.append(ws)
            elif mnem == "return" and ins.operands:
                ret_op = ins.operands[0]
                if ret_op.kind == "const" and ret_op.val in (1, 0x400) and cur_words:
                    branches.append((cur_has_wn_restore, cur_words))
                    cur_words = []
                    cur_has_wn_restore = False
        if cur_words:
            branches.append((cur_has_wn_restore, cur_words))
        if not branches:
            return None
        phrases = [("/" if is_alt and len(bw) > 1 else " ").join(bw) for is_alt, bw in branches if bw]
        return '" or "'.join(phrases) if phrases else None

    def resolve_val(v: int) -> str:
        # Table sentinels: 0xdeadce11 ($deadce11), 0x7fe3 ($7fe3), 0xffffffff, -1
        if v in (0xdeadce11, 0xffffffff, 0x7fe3, -1):
            return "--"
        # Check if indirect text block: tag 0x23 followed by string address
        if 0 <= v < len(data) - 8:
            tag, s_ptr = struct.unpack(">II", data[v:v + 8])
            if tag in (0x23, 0x61) and s_ptr in story.all_strings:
                clean_s = story.all_strings[s_ptr].replace('"', "'")
                return f'"{clean_s}"'
        # Direct string
        if v >= 0x100 and v in story.all_strings:
            clean_s = story.all_strings[v].replace('"', "'")
            return f'"{clean_s}"'
        # Topic GPR routine in ROM
        if 0x100 <= v < ramstart - 12:
            gpr_text = decode_glulx_gpr(v)
            if gpr_text:
                return f'"{gpr_text}"'
        # Object reference
        if v in story.objects_by_addr:
            return story.objects_by_addr[v].short_name
        # Large negative numbers in 32-bit two's complement (e.g. 4294967288 -> -8)
        if v > 0x7fffffff:
            signed_v = v - 0x100000000
            if -100000 <= signed_v <= 0:
                return str(signed_v)
        # Number
        return str(v)

    tables: List[Table] = []

    for str_addr, table_name in story.all_strings.items():
        if not table_name.startswith("Table of "):
            continue
        if table_name in STANDARD_TABLES:
            continue

        needle = struct.pack(">I", str_addr)
        pos = 0
        table_ptr: Optional[int] = None

        while True:
            pos = data.find(needle, pos)
            if pos == -1:
                break
            # Search backwards within 24 bytes for a table pointer
            for offset in range(4, 24):
                cand_ptr = read_u32(pos - offset)
                if ramstart <= cand_ptr < endmem - 16:
                    num_cols = read_u32(cand_ptr)
                    if 1 <= num_cols <= 50:
                        col_ptrs = [read_u32(cand_ptr + 4 + c * 4) for c in range(num_cols)]
                        if all(ramstart <= cp < endmem for cp in col_ptrs):
                            table_ptr = cand_ptr
                            break
            if table_ptr is not None:
                break
            pos += 4

        if table_ptr is None:
            continue

        num_cols = read_u32(table_ptr)
        col_ptrs = [read_u32(table_ptr + 4 + c * 4) for c in range(num_cols)]

        clean_prefix = re.sub(
            r"[^a-zA-Z0-9]+", "_",
            table_name.lower().replace("table_of_", "").replace("table of ", "")
        ).strip("_")

        columns: List[TableColumn] = []
        for c_idx, c_ptr in enumerate(col_ptrs):
            count = read_u32(c_ptr)
            if count <= 2 or count > 10000:
                continue

            # In Inform 7 tables, COL_HSIZE is 2 (element 0 is flags, element 1 is column ID)
            # The actual data rows are at elements 2 .. count-1 (byte offset c_ptr + 12 + r * 4)
            num_rows = count - 2
            raw_vals = []
            has_gpr_topic = False
            for r in range(num_rows):
                val_addr = c_ptr + 12 + r * 4
                if val_addr + 4 <= len(data):
                    val = read_u32(val_addr)
                    if 0x100 <= val < ramstart - 12 and decode_glulx_gpr(val) is not None:
                        has_gpr_topic = True
                    raw_vals.append(resolve_val(val))
                else:
                    raw_vals.append("--")

            col_kind, norm_vals = infer_col_kind_and_normalize(raw_vals)
            if has_gpr_topic and col_kind == "text":
                col_kind = "topic"
            col_name = f"{clean_prefix}_c{c_idx + 1}"
            columns.append(TableColumn(name=col_name, col_type=col_kind, values=norm_vals))

        _normalize_table_column_names(table_name, columns)
        if columns and any(col.values for col in columns):
            tables.append(Table(name=table_name, columns=columns, ram_address=table_ptr))

    return tables


def get_table_col_ids(story: GlulxStory, tbl: Table) -> Dict[int, TableColumn]:
    """Map binary Inform 7 table column IDs (stored in column header word 1) to TableColumn objects."""
    col_map: Dict[int, TableColumn] = {}
    if not tbl.ram_address or not story.raw_data:
        return col_map
    data = story.raw_data
    is_z = getattr(story, "inform_version", "").startswith("Z-code")
    if is_z:
        if tbl.ram_address + 2 > len(data):
            return col_map
        n_cols = struct.unpack(">H", data[tbl.ram_address:tbl.ram_address+2])[0]
        for ci in range(min(n_cols, len(tbl.columns))):
            pt_off = tbl.ram_address + 2 + ci * 2
            if pt_off + 2 > len(data):
                break
            cp = struct.unpack(">H", data[pt_off:pt_off+2])[0]
            if cp + 4 <= len(data):
                cid = struct.unpack(">H", data[cp+2:cp+4])[0] & 0x01FF
                col_map[cid] = tbl.columns[ci]
    else:
        if tbl.ram_address + 4 > len(data):
            return col_map
        n_cols = struct.unpack(">I", data[tbl.ram_address:tbl.ram_address+4])[0]
        for ci in range(min(n_cols, len(tbl.columns))):
            pt_off = tbl.ram_address + 4 + ci * 4
            if pt_off + 4 > len(data):
                break
            cp = struct.unpack(">I", data[pt_off:pt_off+4])[0]
            if cp + 8 <= len(data):
                cid = struct.unpack(">I", data[cp+4:cp+8])[0] & 0x01FF
                col_map[cid] = tbl.columns[ci]
    return col_map


def extract_tables_from_zcode(story: GlulxStory) -> List[Table]:
    """
    Extract author-defined tables from Z-machine dynamic RAM.
    Decodes 16-bit word table structures, indirect tag 0x23 text blocks,
    direct strings, and table names from high-memory dispatchers and rule strings.
    """
    data = story.raw_data
    from uninform.zcode import ZMachineParser
    parser = ZMachineParser(data)
    scale = 8 if parser.version in (6, 7, 8) else (2 if parser.version <= 3 else 4)

    def read_u16(addr: int) -> int:
        if 0 <= addr <= len(data) - 2:
            return struct.unpack(">H", data[addr:addr + 2])[0]
        return 0

    table_names: Dict[int, str] = {}

    # 1. High memory table dispatcher routine:
    # je arg, table_addr; print_paddr s_packed; rtrue
    for p in range(parser.high_mem, len(data) - 10):
        if data[p + 4] == 0x8d and data[p + 7] == 0xb0:
            s_packed = (data[p + 5] << 8) | data[p + 6]
            s_addr = s_packed * scale
            if parser.high_mem <= s_addr < len(data):
                try:
                    s, _ = parser.decode_zstring(s_addr)
                    if s.startswith("Table of "):
                        for back in range(2, 10):
                            cand_addr = read_u16(p + 4 - back)
                            if 0 < cand_addr < parser.static_mem:
                                table_names[cand_addr] = s.strip()
                except Exception:
                    pass

    # 1b. Inform 7 PrintTableName compiler dispatch routine:
    # je sp, tbl_addr (c1 8f ff tbl_hi tbl_lo) ... print embedded (b2 ... Table of ...)
    for p in range(parser.high_mem, len(data) - 20):
        if data[p] == 0xc1 and data[p+1] == 0x8f and data[p+2] == 0xff:
            tbl_addr = (data[p+3] << 8) | data[p+4]
            if parser.globals_addr + 480 <= tbl_addr < parser.static_mem:
                for q in range(p + 5, min(p + 15, len(data) - 4)):
                    if data[q] == 0xb2:
                        try:
                            s, _ = parser.decode_zstring(q + 1)
                            if "table of" in s.lower():
                                idx = s.lower().find("table of")
                                t_name = s[idx:].strip()
                                t_name = re.split(r"[:;.\n]", t_name)[0].strip()
                                table_names[tbl_addr] = t_name
                                break
                        except Exception:
                            pass

    # 2. Rule heading references: '... listed in the Table of ...'
    for pos, s in getattr(story, "rule_strings", []):
        m = re.search(r"\b(?:listed\s+in|in)\s+(?:the\s+)?(Table\s+of\s+[a-zA-Z0-9_\-\s]+)", s, re.I)
        if m and s in getattr(story, "rule_routines", {}):
            t_name = m.group(1).strip()
            t_name = re.split(r"\b(?:to|about|for|from|with|at|when|while|if)\b|:|,|\.", t_name)[0].strip()
            r_addr = story.rule_routines[s]
            for p in range(r_addr, min(r_addr + 150, len(data) - 2)):
                w = read_u16(p)
                if parser.globals_addr + 480 <= w < parser.static_mem:
                    table_names[w] = t_name

    # Pre-scan table-randomizer say phrases (e.g. random-flattery, random-insults, random-awwkwardness)
    say_phrase_by_addr: Dict[int, str] = {}
    for p_sp in range(parser.high_mem, len(data) - 40, scale):
        if data[p_sp] == 2 and data[p_sp+1] == 0xcd and data[p_sp+2] == 0x4f and data[p_sp+3] == 1 and data[p_sp+6] == 0xd9:
            t_ram = (data[p_sp+4] << 8) | data[p_sp+5]
            say_phrase_by_addr[p_sp] = f"__TBL_RAND_{t_ram}__"

    # Reverse map of rule routine address -> rule name
    addr_to_rule_name: Dict[int, str] = {}
    for r_head, r_a in getattr(story, "rule_routines", {}).items():
        if "#" not in r_head and r_head.endswith(" rule"):
            addr_to_rule_name[r_a] = r_head

    from uninform.zcode_lifter import step_zcode_instruction
    z_ver = parser.version

    def _extract_prints_in_range(start_pc: int, end_pc: int) -> str:
        c_pc = start_pc
        segs: List[str] = []
        while c_pc < min(end_pc, len(data) - 2):
            b0 = data[c_pc]
            nxt = step_zcode_instruction(data, z_ver, c_pc)
            if nxt <= c_pc:
                break
            if b0 == 0x8d:
                p = (data[c_pc+1] << 8) | data[c_pc+2]
                s_addr = p * scale
                if parser.high_mem <= s_addr < len(data):
                    try:
                        s, _ = parser.decode_zstring(s_addr)
                        if s:
                            segs.append(s)
                    except Exception:
                        pass
            elif b0 in (0xb2, 0xb3):
                try:
                    s, _ = parser.decode_zstring(c_pc + 1)
                    if s:
                        segs.append(s)
                except Exception:
                    pass
                if b0 == 0xb3:
                    break
            elif b0 == 0x8f:
                fn_p = (data[c_pc+1] << 8) | data[c_pc+2]
                fn_a = fn_p * scale
                if fn_a in say_phrase_by_addr:
                    segs.append(f"[{say_phrase_by_addr[fn_a]}]")
            elif b0 in (0xb0, 0xb1, 0xb8, 0xba):
                break
            c_pc = nxt
        raw_txt = "".join(segs).strip()
        raw_txt = re.sub(r"\n\n+", " [paragraph break]", raw_txt)
        raw_txt = raw_txt.replace("\n", " ")
        return raw_txt.replace('"', "'")

    def decode_say_routine(r_addr: int) -> Optional[str]:
        if r_addr < parser.high_mem or r_addr >= len(data) - 10:
            return None
        # Check for conditional cell routine: 0d 20 01 41 45 <act_id> <br1> 61 42 3c <br2> 41 4c <obj_id> <br3> 90 01 <br4>
        if data[r_addr+1:r_addr+6] == b"\x0d\x20\x01\x41\x45" and data[r_addr+8:r_addr+11] == b"\x61\x42\x3c" and data[r_addr+12:r_addr+14] == b"\x41\x4c":
            obj_id = data[r_addr+14]
            obj_o = story.objects_by_addr.get(obj_id)
            obj_name = (obj_o.short_name or obj_o.hardware_name) if obj_o else "something"
            br_byte = data[r_addr+18]
            is_neg_cond = bool(br_byte & 0x80)
            # Find first jump 0x8c inside the conditional
            j1_pos = r_addr + 19
            if data[j1_pos] == 0x8c:
                j1_off = struct.unpack(">h", data[j1_pos+1:j1_pos+3])[0]
                branch2_start = j1_pos + 3 + j1_off - 2
                first_txt = _extract_prints_in_range(j1_pos + 3, branch2_start)
                # Check if there is a second jump at the end of branch 1 (before branch2_start)
                j2_pos = branch2_start - 3
                if data[j2_pos] == 0x8c:
                    j2_off = struct.unpack(">h", data[j2_pos+1:j2_pos+3])[0]
                    tail_start = j2_pos + 3 + j2_off - 2
                    second_txt = _extract_prints_in_range(branch2_start, tail_start)
                    tail_txt = _extract_prints_in_range(tail_start, r_addr + 120)
                else:
                    second_txt = ""
                    tail_txt = _extract_prints_in_range(branch2_start, r_addr + 120)
                cond_kw = f"if not mentioning {obj_name}" if is_neg_cond else f"if mentioning {obj_name}"
                if second_txt:
                    combined = f"[{cond_kw}]{first_txt}[otherwise]{second_txt}[end if]{(' ' + tail_txt) if tail_txt else ''}".strip()
                else:
                    combined = f"[{cond_kw}]{first_txt}[end if]{(' ' + tail_txt) if tail_txt else ''}".strip()
                return f'"{combined}"'

        clean_s = _extract_prints_in_range(r_addr + 1, r_addr + 250)
        if clean_s:
            return f'"{clean_s}"'
        return None

    def decode_gpr(r_addr: int) -> Optional[str]:
        if r_addr < parser.high_mem or r_addr >= len(data) - 10 or data[r_addr] > 15:
            return None
        end_gpr = data.find(b"\x8b\xff\xff", r_addr)
        if end_gpr == -1 or end_gpr > r_addr + 300:
            return None
        gpr_bytes = data[r_addr : end_gpr]
        # 1. Check if this topic GPR delegates to a sub-GPR token (e0 13 <parse_token> 06 <sub_gpr_hi> <sub_gpr_lo>)
        m_sub = re.search(b"\xe0\x13[\x00-\xff]{2}\x06([\x00-\xff]{2})", gpr_bytes)
        if m_sub:
            sub_p = struct.unpack(">H", m_sub.group(1))[0]
            sub_a = sub_p * scale
            if parser.high_mem <= sub_a < len(data) - 10:
                sub_end = data.find(b"\x8b\xff\xff", sub_a)
                if sub_end != -1 and sub_end <= sub_a + 200:
                    sub_words = []
                    for sp_i in range(sub_a, sub_end - 4):
                        if data[sp_i:sp_i+3] == b"\xc1\x8f\x00":
                            wa = (data[sp_i+3] << 8) | data[sp_i+4]
                            if parser.dict_addr <= wa < parser.high_mem:
                                ws, _ = parser.decode_zstring(wa)
                                if ws and ws not in sub_words:
                                    sub_words.append(ws)
                    if sub_words:
                        return "/".join(sub_words)
        # 2. Split by ab 06 (return match for each 'or' branch in the topic cell)
        STEM_FIX = {"earthquak": "earthquake"}
        branches = gpr_bytes.split(b"\xab\x06")
        branch_strs: List[str] = []
        for br in branches:
            # Slash-alternation words are preceded by 2d 68 04 (store wn, L04) and followed by 8c 00 05
            alt_words: List[str] = []
            seq_words: List[str] = []
            for bi in range(len(br) - 4):
                if br[bi:bi+3] == b"\xc1\x8f\x00":
                    wa = (br[bi+3] << 8) | br[bi+4]
                    if parser.dict_addr <= wa < parser.high_mem:
                        ws, _ = parser.decode_zstring(wa)
                        ws = STEM_FIX.get(ws, ws)
                        is_alt_w = (bi >= 7 and br[bi-7:bi-4] == b"\x2d\x68\x04") or (bi + 8 <= len(br) and br[bi+6:bi+9] == b"\x8c\x00\x05")
                        if is_alt_w:
                            if ws not in alt_words:
                                alt_words.append(ws)
                        else:
                            seq_words.append(ws)
            if alt_words and not seq_words:
                branch_strs.append("/".join(alt_words))
            elif seq_words and not alt_words:
                branch_strs.append(" ".join(seq_words))
            elif alt_words and seq_words:
                branch_strs.append("/".join(alt_words + [" ".join(seq_words)]))
        if branch_strs:
            # Prefer slash-list first when Inform 7 compiled multi-word 'or' alternatives first
            if len(branch_strs) == 2 and "/" in branch_strs[1] and "/" not in branch_strs[0]:
                branch_strs = [branch_strs[1], branch_strs[0]]
            return '" or "'.join(branch_strs)
        return None

    def resolve_val(v: int, kov_code: int = 0) -> str:
        if v in (0xffff, 0x7fe3):
            return "--"
        # Pure numeric column (kov_code == 68 / NUMBER_TY): keep integer values as numbers
        if kov_code == 68:
            return str(v)
        # Indirect block (tag 0x23 text or tag 0x61 routine)
        if 0 <= v < len(data) - 4:
            tag, packed = struct.unpack(">HH", data[v:v + 4])
            if tag == 0x23:
                s_addr = packed * scale
                if parser.high_mem <= s_addr < len(data):
                    try:
                        s, _ = parser.decode_zstring(s_addr)
                        clean_s = s.strip().replace('"', "'")
                        return f'"{clean_s}"'
                    except Exception:
                        pass
            elif tag == 0x61:
                s_addr = packed * scale
                if getattr(story, "is_inform10", False) and getattr(story, "z_strings_offset", 0) > 0 and story.z_strings_offset <= s_addr < len(data):
                    try:
                        s, _ = parser.decode_zstring(s_addr)
                        clean_s = s.strip().replace('"', "'")
                        return f'"{clean_s}"'
                    except Exception:
                        pass
                say_text = decode_say_routine(s_addr)
                if say_text:
                    return say_text

        # Routine reference: Check if v is a named rule, a General Parsing Routine (GPR) for topics, or a say routine
        if parser.high_mem <= v * scale < len(data):
            r_addr = v * scale
            if r_addr in addr_to_rule_name:
                return addr_to_rule_name[r_addr]
            if data[r_addr] <= 15:
                gpr_text = decode_gpr(r_addr)
                if gpr_text:
                    return f'"{gpr_text}"'
                say_text = decode_say_routine(r_addr)
                if say_text:
                    return say_text
                return "--"

        # Direct string
        if parser.high_mem <= v * scale < len(data):
            try:
                s, _ = parser.decode_zstring(v * scale)
                if s and len(s) > 1 and s.isprintable() and not any(ord(c) < 32 for c in s if c not in "\n\r\t"):
                    clean_s = s.strip().replace('"', "'")
                    return f'"{clean_s}"'
            except Exception:
                pass
        # Object reference: only resolve integer object IDs when column metadata indicates object/kind (kov_code == 8)
        # and never resolve internal compiler pseudo-objects (Class, Object, (Inform Parser), K0_kind, etc.)
        if kov_code == 8 and v in story.objects_by_addr:
            obj_entry = story.objects_by_addr[v]
            obj_nm = obj_entry.short_name or obj_entry.hardware_name
            if obj_entry.obj_index > 15 and obj_nm and not obj_nm.startswith("(") and not re.match(r"^K\d+_", obj_nm):
                return obj_nm
        return str(v)

    tables: List[Table] = []
    seen_addrs: Set[int] = set()
    ram_start = parser.globals_addr + 480

    cand_addrs: List[int] = []
    for cand_addr in range(ram_start, parser.static_mem - 8):
        num_cols = read_u16(cand_addr)
        if not (1 <= num_cols <= 15):
            continue
        col_ptrs = [read_u16(cand_addr + 2 + c * 2) for c in range(num_cols)]
        if not all(ram_start <= cp < parser.static_mem - 4 for cp in col_ptrs):
            continue
        counts = [read_u16(cp) for cp in col_ptrs]
        if len(set(counts)) != 1 or counts[0] < 3 or counts[0] > 1000:
            continue
        if num_cols == 1:
            num_rows = counts[0] - 2
            # Reject indirect 4-byte block arrays where alternating words are 0x23 tags
            if num_rows >= 4 and all(read_u16(col_ptrs[0] + 6 + r * 2) == 0x23 for r in range(1, min(num_rows, 8), 2)):
                continue
            cells_ok = True
            for r in range(num_rows):
                v = read_u16(col_ptrs[0] + 6 + r * 2)
                is_valid = False
                if v in (0xffff, 0x7fe3):
                    is_valid = True
                elif 0 <= v < len(data) - 4 and (data[v] << 8 | data[v + 1]) in (0x23, 0x61):
                    is_valid = True
                elif parser.high_mem <= v * scale < len(data):
                    is_valid = True
                elif v in story.objects_by_addr:
                    is_valid = True
                if not is_valid:
                    cells_ok = False
                    break
            if not cells_ok:
                continue
        cand_addrs.append(cand_addr)

    # 3. Resolve table names from Inform 7 T0_..Tn_ symbol strings and TableOfTables array in RAM
    t_sym_map: Dict[int, str] = {}
    full_table_strings = [s.strip() for s in getattr(story, "all_strings", {}).values() if s.strip().startswith("Table of ")]
    for s in getattr(story, "all_strings", {}).values():
        m_tsym = re.match(r"^T(\d+)_([a-zA-Z0-9_]+)$", s.strip())
        if m_tsym:
            t_idx = int(m_tsym.group(1))
            raw_slug = m_tsym.group(2).replace("_", " ")
            title_words = [w.capitalize() if w.lower() not in ("of", "the", "in", "on", "to", "for", "and") else w.lower() for w in raw_slug.split()]
            cand_title = "Table of " + " ".join(title_words)
            # Check if truncated at 31 chars and matches a full 'Table of ...' string in all_strings
            if len(s.strip()) >= 28:
                matches = [fts for fts in full_table_strings if fts.lower().startswith(cand_title.lower())]
                if len(matches) == 1:
                    cand_title = matches[0]
            t_sym_map[t_idx] = cand_title

    if t_sym_map and cand_addrs:
        # Locate TableOfTables array in RAM containing ordered table addresses
        for pos_tot in range(ram_start, parser.static_mem - len(cand_addrs) * 2):
            w0 = read_u16(pos_tot)
            if w0 in cand_addrs:
                seq = []
                cur_p = pos_tot
                while cur_p < parser.static_mem - 2:
                    wv = read_u16(cur_p)
                    if wv == 0:
                        break
                    seq.append(wv)
                    cur_p += 2
                if len(seq) >= len(cand_addrs) and all(ca in seq for ca in cand_addrs):
                    for idx_t, addr_t in enumerate(seq):
                        if idx_t in t_sym_map and addr_t not in table_names:
                            table_names[addr_t] = t_sym_map[idx_t]
                    break

    for cand_addr in cand_addrs:
        num_cols = read_u16(cand_addr)
        col_ptrs = [read_u16(cand_addr + 2 + c * 2) for c in range(num_cols)]
        counts = [read_u16(cp) for cp in col_ptrs]
        if cand_addr in seen_addrs:
            continue
        seen_addrs.add(cand_addr)

        name = table_names.get(cand_addr)
        if not name:
            name = f"Table of Data {hex(cand_addr)}"
        if name in STANDARD_TABLES or name == "Table of Final Question Options":
            continue

        clean_prefix = re.sub(r"[^a-zA-Z0-9]+", "_", name.lower().replace("table_of_", "").replace("table of ", "")).strip("_")
        num_rows = counts[0] - 2
        columns: List[TableColumn] = []
        obj_names_set = {(o.short_name or o.hardware_name) for o in story.objects if (o.short_name or o.hardware_name)}
        rule_names_set = set(addr_to_rule_name.values())
        is_shared_transition_tbl = (
            num_cols == 3
            and ((read_u16(col_ptrs[0] + 2) >> 8) & 0x7F) == 8
            and ((read_u16(col_ptrs[1] + 2) >> 8) & 0x7F) == 8
        )
        shared_transition_names = ("starting", "final", "commentary")
        for c_idx, cp in enumerate(col_ptrs):
            col_meta = read_u16(cp + 2)
            kov_code = (col_meta >> 8) & 0x7F
            raw_vals = [resolve_val(read_u16(cp + 6 + r * 2), kov_code=kov_code) for r in range(num_rows)]
            non_blank = [rv for rv in raw_vals if rv != "--"]
            if non_blank and all(rv in obj_names_set for rv in non_blank) and kov_code == 8:
                # Object/kind column (do not wrap object identifiers in quotes)
                col_kind = story.custom_kinds[0][0] if getattr(story, "custom_kinds", None) else "a thing"
                norm_vals = raw_vals
            elif non_blank and all(rv in rule_names_set for rv in non_blank):
                col_kind = "a rule"
                norm_vals = raw_vals
            elif kov_code == 32:
                _, norm_vals = infer_col_kind_and_normalize(raw_vals)
                col_kind = "topic"
            else:
                col_kind, norm_vals = infer_col_kind_and_normalize(raw_vals)
            if is_shared_transition_tbl and c_idx < 3:
                col_name = shared_transition_names[c_idx]
            else:
                col_name = f"{clean_prefix}_c{c_idx + 1}"
            columns.append(TableColumn(name=col_name, col_type=col_kind, values=norm_vals))

        _normalize_table_column_names(name, columns)
        # Filter standard final question options by row content
        if any(any("RESTART" in str(v) for v in col.values) for col in columns):
            continue

        if columns and any(col.values for col in columns):
            tables.append(Table(name=name, columns=columns, ram_address=cand_addr))

    # Replace any __TBL_RAND_<addr>__ placeholders with their resolved random-<table-slug> say phrase names
    ram_to_slug = {
        t.ram_address: "random-" + t.name.lower().replace("table of ", "").replace(" ", "-")
        for t in tables if t.ram_address
    }
    for t in tables:
        for col in t.columns:
            new_vals = []
            for v in col.values:
                for ram_a, slug in ram_to_slug.items():
                    v = v.replace(f"__TBL_RAND_{ram_a}__", slug)
                new_vals.append(v)
            col.values = new_vals

    return tables


def get_table_col_ids(story: GlulxStory, tbl: Table) -> Dict[int, TableColumn]:
    """Map binary Inform 7 table column IDs (stored in column header word 1) to TableColumn objects."""
    col_map: Dict[int, TableColumn] = {}
    if not tbl.ram_address or not story.raw_data:
        return col_map
    data = story.raw_data
    is_z = getattr(story, "inform_version", "").startswith("Z-code")
    if is_z:
        if tbl.ram_address + 2 > len(data):
            return col_map
        n_cols = struct.unpack(">H", data[tbl.ram_address:tbl.ram_address+2])[0]
        for ci in range(min(n_cols, len(tbl.columns))):
            pt_off = tbl.ram_address + 2 + ci * 2
            if pt_off + 2 > len(data):
                break
            cp = struct.unpack(">H", data[pt_off:pt_off+2])[0]
            if cp + 4 <= len(data):
                cid = struct.unpack(">H", data[cp+2:cp+4])[0] & 0x01FF
                col_map[cid] = tbl.columns[ci]
    else:
        if tbl.ram_address + 4 > len(data):
            return col_map
        n_cols = struct.unpack(">I", data[tbl.ram_address:tbl.ram_address+4])[0]
        for ci in range(min(n_cols, len(tbl.columns))):
            pt_off = tbl.ram_address + 4 + ci * 4
            if pt_off + 4 > len(data):
                break
            cp = struct.unpack(">I", data[pt_off:pt_off+4])[0]
            if cp + 8 <= len(data):
                cid = struct.unpack(">I", data[cp+4:cp+8])[0] & 0x01FF
                col_map[cid] = tbl.columns[ci]
    return col_map
