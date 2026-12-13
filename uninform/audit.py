"""
Binary Memory Auditor for Interactive Fiction Story Files.

Analyzes Z-Machine (v3-v8) and Glulx binaries, auditing byte coverage across
all recognized structural components (headers, object trees, property tables,
class inheritance chains, dynamic arrays, grammar tables, dictionaries,
disassembled routines, and decoded strings) and flagging unmapped memory intervals.
"""

from dataclasses import dataclass, field
import struct
import re
from typing import Dict, List, Optional, Set, Tuple, Any

from uninform.blorb import parse_blorb, is_blorb


@dataclass
class MemoryRegion:
    start: int
    end: int
    category: str
    description: str
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return max(0, self.end - self.start)


@dataclass
class AuditReport:
    story_format: str
    total_bytes: int
    mapped_bytes: int
    unmapped_bytes: int
    coverage_pct: float
    regions: List[MemoryRegion]
    unmapped_gaps: List[Tuple[int, int, int]]  # (start, end, size)
    category_summary: Dict[str, Tuple[int, float]]  # category -> (bytes, pct)
    data: bytes = field(repr=False, default=b"")

    def format_markdown(self, max_gaps: int = 15) -> str:
        """Format the audit report as a GitHub-flavored Markdown document."""
        lines = [
            f"# Binary Memory Audit Report: {self.story_format}",
            "",
            f"- **Total Story Size**: {self.total_bytes:,} bytes",
            f"- **Mapped Memory**: {self.mapped_bytes:,} bytes ({self.coverage_pct:.1f}%)",
            f"- **Unmapped Memory**: {self.unmapped_bytes:,} bytes ({100.0 - self.coverage_pct:.1f}%)",
            "",
            "## Category Breakdown",
            "",
            "| Category | Mapped Bytes | Coverage % |",
            "| :--- | :---: | :---: |"
        ]
        for cat, (b_count, pct) in sorted(self.category_summary.items(), key=lambda kv: kv[1][0], reverse=True):
            lines.append(f"| {cat} | {b_count:,} B | {pct:.1f}% |")

        lines.extend([
            "",
            "## Top Unmapped Memory Regions",
            "",
            "| Address Interval | Size | Byte Preview | Notes |",
            "| :--- | :---: | :--- | :--- |"
        ])

        top_gaps = sorted(self.unmapped_gaps, key=lambda g: g[2], reverse=True)[:max_gaps]
        if not top_gaps:
            lines.append("| *None* | 0 B | *Fully mapped* | Clean memory layout |")
        else:
            for start, end, sz in top_gaps:
                preview_bytes = list(self.data[start:min(end, start + 8)]) if self.data else []
                hex_str = " ".join(f"{b:02x}" for b in preview_bytes)
                if sz > 8:
                    hex_str += "..."
                note = _classify_gap(start, end, sz, self)
                lines.append(f"| `0x{start:05x} .. 0x{end:05x}` | {sz:,} B | `{hex_str}` | {note} |")

        return "\n".join(lines)

    def format_cli(self, max_gaps: int = 10) -> str:
        """Format the audit report as a concise CLI summary."""
        lines = [
            f"=== Binary Memory Audit: {self.story_format} ===",
            f"Total Story Size: {self.total_bytes:,} bytes",
            f"Mapped Memory:    {self.mapped_bytes:,} bytes ({self.coverage_pct:.1f}%)",
            f"Unmapped Memory:  {self.unmapped_bytes:,} bytes ({100.0 - self.coverage_pct:.1f}%)",
            "",
            "Category Breakdown:"
        ]
        for cat, (b_count, pct) in sorted(self.category_summary.items(), key=lambda kv: kv[1][0], reverse=True):
            lines.append(f"  {cat:30s}: {b_count:8,d} B ({pct:5.1f}%)")

        top_gaps = sorted(self.unmapped_gaps, key=lambda g: g[2], reverse=True)[:max_gaps]
        if top_gaps:
            lines.append("")
            lines.append("Top Unmapped Memory Gaps:")
            for start, end, sz in top_gaps:
                preview = " ".join(f"{b:02x}" for b in self.data[start:min(end, start+8)])
                note = _classify_gap(start, end, sz, self)
                lines.append(f"  0x{start:05x}..0x{end:05x} ({sz:5,d} B) [{preview}] {note}")

        return "\n".join(lines)


def _classify_gap(start: int, end: int, sz: int, report: AuditReport) -> str:
    """Heuristic note on the probable function of an unmapped memory interval."""
    if sz <= 4 and all(report.data[i] == 0 for i in range(start, end)):
        return "Word / pointer alignment padding"
    if "Z-code" in report.story_format:
        # Check Z-code specific boundaries
        if hasattr(report, "_z_high_mem") and start >= report._z_high_mem:
            return "High-memory padding / candidate subroutines / strings"
        if hasattr(report, "_z_static_mem") and start >= report._z_static_mem:
            return "Static memory / grammar / system tables"
        if hasattr(report, "_z_globals_end") and start >= report._z_globals_end:
            return "Dynamic arrays (rulebooks / tables / matrices)"
        return "Dynamic memory tables / object data"
    elif "Glulx" in report.story_format:
        if hasattr(report, "_glulx_ramstart") and start >= report._glulx_ramstart:
            return "Glulx RAM (variables / rulebooks / arrays)"
        return "ROM tables / candidate code"
    return "Unknown structure"


def audit_zcode(data: bytes) -> AuditReport:
    """Perform a comprehensive memory coverage audit on a Z-machine story file."""
    from uninform.zcode import ZMachineParser, parse_zcode_to_story
    from uninform.bytecode import ZCodeLifter

    total_len = len(data)
    parser = ZMachineParser(data)
    story = parse_zcode_to_story(data)
    lifter = ZCodeLifter(story)
    scale = 8 if parser.version in (6, 7, 8) else (2 if parser.version <= 3 else 4)

    regions: List[MemoryRegion] = []

    # 1. Header (0x00 .. 0x40 + header extensions)
    header_end = max(64, parser.abbrev_addr if parser.abbrev_addr else 64)
    regions.append(MemoryRegion(0, header_end, "Header & System Config", f"Z-machine standard header & extensions ({header_end} bytes)"))

    # 2. Abbreviations table & padding
    if parser.abbrev_addr and parser.abbrev_addr + 192 <= total_len:
        regions.append(MemoryRegion(
            parser.abbrev_addr, parser.abbrev_addr + 192,
            "Abbreviations Table", "96 abbreviation word pointers (192 bytes)"
        ))
        if parser.abbrev_addr + 192 < parser.obj_table_addr:
            regions.append(MemoryRegion(
                parser.abbrev_addr + 192, parser.obj_table_addr,
                "Alignment & Padding", f"Object table alignment padding ({parser.obj_table_addr - (parser.abbrev_addr + 192)} bytes)"
            ))

    # 3. Object tree & property defaults
    defaults_words = 31 if parser.version <= 3 else 63
    obj_tree_start = parser.obj_table_addr + defaults_words * 2
    raw_objects = parser.parse_objects()
    first_prop_addr = min((o.prop_table_addr for o in raw_objects if o.prop_table_addr > 0), default=total_len)

    regions.append(MemoryRegion(
        parser.obj_table_addr, obj_tree_start,
        "Object Property Defaults", f"{defaults_words} default property words"
    ))
    regions.append(MemoryRegion(
        obj_tree_start, first_prop_addr,
        "Object Tree Entries", f"{len(raw_objects)} object nodes ({first_prop_addr - obj_tree_start} bytes)"
    ))

    # 4. Property tables and class inheritance blocks
    all_prop_starts = sorted(o.prop_table_addr for o in raw_objects if o.prop_table_addr > 0)
    objs_by_num = {o.number: o for o in raw_objects}
    max_prop_end = 0

    for idx, obj in enumerate(raw_objects):
        prop_addr = obj.prop_table_addr
        if not prop_addr or prop_addr >= total_len:
            continue
        name_len_words = data[prop_addr]
        p_pos = prop_addr + 1 + name_len_words * 2
        while p_pos < total_len:
            b0 = data[p_pos]
            p_pos += 1
            if b0 == 0:
                break
            if parser.version >= 4:
                if b0 & 0x80:
                    b1 = data[p_pos] if p_pos < total_len else 0
                    p_pos += 1
                    plen = b1 & 0x3F
                    if plen == 0:
                        plen = 64
                else:
                    plen = 2 if (b0 & 0x40) else 1
            else:
                plen = (b0 >> 5) + 1
            p_pos += plen

        regions.append(MemoryRegion(
            prop_addr, p_pos,
            "Object Property Tables", f"Object #{obj.number} ('{obj.name}') property table"
        ))
        if p_pos > max_prop_end:
            max_prop_end = p_pos

        # Check for class definition & inheritance block
        p_idx = all_prop_starts.index(prop_addr)
        next_start = all_prop_starts[p_idx + 1] if p_idx + 1 < len(all_prop_starts) else (parser.globals_addr if parser.globals_addr else total_len)

        if p_pos < next_start:
            regions.append(MemoryRegion(
                p_pos, next_start,
                "Class Definition & Inheritance Tables",
                f"Class definition and inheritance data for {obj.name} ({next_start - p_pos} bytes)"
            ))

    # 5. Pre-globals dynamic tables (0x1450 .. globals_addr)
    if max_prop_end < parser.globals_addr:
        regions.append(MemoryRegion(
            max_prop_end, parser.globals_addr,
            "System Dynamic & Class Tables",
            f"Pre-globals runtime structures ({parser.globals_addr - max_prop_end} bytes)"
        ))

    # 6. Globals table
    globals_end = parser.globals_addr + 240 * 2  # 240 words = 480 bytes
    regions.append(MemoryRegion(
        parser.globals_addr, globals_end,
        "Globals Table", "240 global variable words (480 bytes)"
    ))

    # 7. Dynamic Arrays & Tables (globals_end .. static_mem)
    if globals_end < parser.static_mem:
        # Check UUID
        uuid_match = re.search(rb"-UUID://[A-Fa-f0-9\-]+//", data[globals_end:parser.static_mem])
        if uuid_match:
            u_start = globals_end + uuid_match.start()
            u_end = globals_end + uuid_match.end()
            regions.append(MemoryRegion(
                u_start, u_end,
                "Dynamic Arrays & Tables", "Story IFID UUID identifier"
            ))

        # Check Map_Storage
        if story.map_storage:
            num_rooms = len(story.map_storage)
            num_dirs = len(story.direction_names)
            stride = num_dirs * 2
            total_map_bytes = num_rooms * stride
            # Find Map_Storage in data
            map_flat = [w for row in story.map_storage for w in row]
            map_bytes = struct.pack(f">{len(map_flat)}H", *map_flat)
            pos_m = data.find(map_bytes, globals_end, parser.static_mem)
            if pos_m != -1:
                regions.append(MemoryRegion(
                    pos_m, pos_m + total_map_bytes,
                    "Dynamic Arrays & Tables", f"Map_Storage directional topology ({num_rooms} rooms x {num_dirs} exits)"
                ))

        # The rest of dynamic arrays
        regions.append(MemoryRegion(
            globals_end, parser.static_mem,
            "Dynamic Arrays & Tables", f"Dynamic arrays, table matrices & rulebook vectors ({parser.static_mem - globals_end} bytes)"
        ))

    # 8. Static Memory: Grammar Tables (static_mem .. dict_addr)
    if parser.static_mem < parser.dict_addr:
        regions.append(MemoryRegion(
            parser.static_mem, parser.dict_addr,
            "Static Grammar Tables", f"GV2 verb grammar lines & action pointers ({parser.dict_addr - parser.static_mem} bytes)"
        ))

    # 9. Dictionary (dict_addr .. high_mem)
    dict_end = parser.high_mem
    num_seps = data[parser.dict_addr]
    if parser.dict_addr + 4 + num_seps <= total_len:
        entry_len = data[parser.dict_addr + 1 + num_seps]
        num_entries = struct.unpack(">H", data[parser.dict_addr + 2 + num_seps : parser.dict_addr + 4 + num_seps])[0]
        actual_dict_end = parser.dict_addr + 4 + num_seps + entry_len * num_entries
        if actual_dict_end <= total_len:
            dict_end = actual_dict_end
    regions.append(MemoryRegion(
        parser.dict_addr, dict_end,
        "Dictionary", f"Standard dictionary ({num_entries} entries, {entry_len} bytes each)"
    ))
    if dict_end < parser.high_mem:
        regions.append(MemoryRegion(
            dict_end, parser.high_mem,
            "Alignment & Padding", f"High memory alignment padding ({parser.high_mem - dict_end} bytes)"
        ))

    # 10. High Memory: Disassembled Routines
    code_ptrs = set()
    for pos in range(0, parser.high_mem, 2):
        w = struct.unpack(">H", data[pos:pos+2])[0]
        byte_addr = w * scale
        if parser.high_mem <= byte_addr < total_len - 10:
            if data[byte_addr] <= 15:
                code_ptrs.add(byte_addr)

    for r_addr in sorted(code_ptrs):
        pc = r_addr + 1
        valid = True
        instr_count = 0
        while pc < total_len and instr_count < 2000:
            b0 = data[pc]
            next_pc = lifter.step_instruction(pc)
            if next_pc <= pc or next_pc > total_len:
                valid = False
                break
            instr_count += 1
            pc = next_pc
            if b0 in (0xb0, 0xb1, 0xb8, 0xba):
                break
        if valid and instr_count > 0:
            regions.append(MemoryRegion(
                r_addr, pc,
                "Bytecode Routines", f"Routine at 0x{r_addr:05x} ({instr_count} instructions)"
            ))

    # 11. High Memory: Decoded Strings
    for addr in range(parser.high_mem, total_len - 4, scale):
        try:
            s, end_pos = parser.decode_zstring(addr)
            if s and len(s) > 2:
                regions.append(MemoryRegion(
                    addr, end_pos,
                    "High-Memory Strings", f"Decoded Z-string ({end_pos - addr} bytes)"
                ))
        except Exception:
            pass

    # Build coverage map
    mapped_bytes_array = bytearray(total_len)
    for r in regions:
        for i in range(r.start, min(total_len, r.end)):
            mapped_bytes_array[i] = 1

    mapped_count = sum(mapped_bytes_array)
    unmapped_count = total_len - mapped_count
    coverage_pct = (mapped_count / total_len) * 100.0

    # Collect unmapped gaps
    unmapped_gaps: List[Tuple[int, int, int]] = []
    in_gap = False
    gap_start = 0
    for i in range(total_len):
        if not mapped_bytes_array[i]:
            if not in_gap:
                in_gap = True
                gap_start = i
        else:
            if in_gap:
                in_gap = False
                unmapped_gaps.append((gap_start, i, i - gap_start))
    if in_gap:
        unmapped_gaps.append((gap_start, total_len, total_len - gap_start))

    # Aggregate category summary
    cat_bytes: Dict[str, int] = {}
    for r in regions:
        # Avoid duplicate counting within category
        pass

    # Assign each mapped byte to its highest-priority category
    cat_byte_map = bytearray(total_len)
    cat_names = [
        "Unmapped",
        "Header & System Config",
        "Abbreviations Table",
        "Alignment & Padding",
        "Object Property Defaults",
        "Object Tree Entries",
        "Object Property Tables",
        "Class Inheritance Tables",
        "Class Definition & Inheritance Tables",
        "System Dynamic & Class Tables",
        "Globals Table",
        "Dynamic Arrays & Tables",
        "Static Grammar Tables",
        "Dictionary",
        "Bytecode Routines",
        "High-Memory Strings"
    ]
    cat_to_id = {name: i for i, name in enumerate(cat_names)}

    for r in regions:
        cid = cat_to_id.get(r.category, 0)
        for i in range(r.start, min(total_len, r.end)):
            # Higher ID takes precedence
            if cid > cat_byte_map[i]:
                cat_byte_map[i] = cid

    category_summary: Dict[str, Tuple[int, float]] = {}
    for cid, name in enumerate(cat_names):
        if cid == 0:
            continue
        cnt = sum(1 for b in cat_byte_map if b == cid)
        if cnt > 0:
            category_summary[name] = (cnt, (cnt / total_len) * 100.0)

    report = AuditReport(
        story_format=f"Z-Machine v{parser.version}",
        total_bytes=total_len,
        mapped_bytes=mapped_count,
        unmapped_bytes=unmapped_count,
        coverage_pct=coverage_pct,
        regions=regions,
        unmapped_gaps=unmapped_gaps,
        category_summary=category_summary,
        data=data
    )
    # Store boundaries for gap classification
    report._z_high_mem = parser.high_mem
    report._z_static_mem = parser.static_mem
    report._z_globals_end = globals_end

    return report


def audit_glulx(data: bytes) -> AuditReport:
    """Perform a comprehensive memory coverage audit on a Glulx story file."""
    from uninform.glulx import parse_glulx
    from uninform.bytecode import GlulxLifter

    total_len = len(data)
    story = parse_glulx(data)
    lifter = GlulxLifter(story)
    regions: List[MemoryRegion] = []

    # 1. Glulx Header (0x00 .. 0x24)
    regions.append(MemoryRegion(0, 36, "Header & System Config", "Glulx standard header (36 bytes)"))

    # 2. Inform Descriptor ("Info" chunk)
    if total_len > 36 and data[36:40] == b"Info":
        info_len = struct.unpack(">I", data[40:44])[0] if total_len >= 44 else 16
        regions.append(MemoryRegion(36, min(total_len, 36 + info_len), "Inform System Descriptor", "Inform 'Info' chunk descriptor"))

    # 3. Disassembled Routines / Bytecode
    fn_ptrs = set()
    for pos in range(0, min(total_len - 4, story.ramstart), 4):
        w = struct.unpack(">I", data[pos:pos+4])[0]
        if 36 <= w < story.ramstart:
            if data[w] in (0xc0, 0xc1) and w + 1 < total_len and data[w+1] in (0, 1, 2, 4):
                fn_ptrs.add(w)

    for addr in sorted(fn_ptrs):
        try:
            insts = lifter.disassemble_routine(addr, max_instructions=500)
            if insts:
                end = insts[-1].addr + 4
                regions.append(MemoryRegion(
                    addr, min(total_len, end),
                    "Bytecode Routines", f"Glulx routine at 0x{addr:06x} ({len(insts)} instructions)"
                ))
        except Exception:
            pass

    # 4. String table / Huffman decode table
    if story.stringtable and story.stringtable < total_len:
        regions.append(MemoryRegion(
            story.stringtable, min(story.ramstart, total_len),
            "Huffman String Decoding Table", "Glulx compressed string table"
        ))

    # 5. Object tree & property tables
    for obj in story.objects:
        if obj.addr:
            regions.append(MemoryRegion(
                obj.addr, obj.addr + 28,
                "Object Tree Entries", f"Glulx object #{obj.obj_index} ('{obj.hardware_name}')"
            ))

    # 6. Dynamic RAM
    if story.ramstart < total_len:
        regions.append(MemoryRegion(
            story.ramstart, min(story.extstart or total_len, total_len),
            "Dynamic RAM (Variables & Arrays)", "Glulx dynamic workspace and global arrays"
        ))

    # 7. Strings
    for addr, s in story.all_strings.items():
        if addr < total_len:
            regions.append(MemoryRegion(
                addr, min(total_len, addr + len(s)),
                "High-Memory Strings", f"Glulx string: '{s[:20]}...'"
            ))

    # Build coverage map
    mapped_bytes_array = bytearray(total_len)
    for r in regions:
        for i in range(r.start, min(total_len, r.end)):
            mapped_bytes_array[i] = 1

    mapped_count = sum(mapped_bytes_array)
    unmapped_count = total_len - mapped_count
    coverage_pct = (mapped_count / total_len) * 100.0

    # Collect gaps
    unmapped_gaps: List[Tuple[int, int, int]] = []
    in_gap = False
    gap_start = 0
    for i in range(total_len):
        if not mapped_bytes_array[i]:
            if not in_gap:
                in_gap = True
                gap_start = i
        else:
            if in_gap:
                in_gap = False
                unmapped_gaps.append((gap_start, i, i - gap_start))
    if in_gap:
        unmapped_gaps.append((gap_start, total_len, total_len - gap_start))

    cat_names = [
        "Unmapped",
        "Header & System Config",
        "Inform System Descriptor",
        "Huffman String Decoding Table",
        "Object Tree Entries",
        "Bytecode Routines",
        "High-Memory Strings",
        "Dynamic RAM (Variables & Arrays)"
    ]
    cat_to_id = {name: i for i, name in enumerate(cat_names)}
    cat_byte_map = bytearray(total_len)
    for r in regions:
        cid = cat_to_id.get(r.category, 0)
        for i in range(r.start, min(total_len, r.end)):
            if cid > cat_byte_map[i]:
                cat_byte_map[i] = cid

    category_summary: Dict[str, Tuple[int, float]] = {}
    for cid, name in enumerate(cat_names):
        if cid == 0:
            continue
        cnt = sum(1 for b in cat_byte_map if b == cid)
        if cnt > 0:
            category_summary[name] = (cnt, (cnt / total_len) * 100.0)

    report = AuditReport(
        story_format="Glulx",
        total_bytes=total_len,
        mapped_bytes=mapped_count,
        unmapped_bytes=unmapped_count,
        coverage_pct=coverage_pct,
        regions=regions,
        unmapped_gaps=unmapped_gaps,
        category_summary=category_summary,
        data=data
    )
    report._glulx_ramstart = story.ramstart

    return report


def audit_story(data: bytes) -> AuditReport:
    """Analyze memory coverage for any story binary (raw Z-code/Glulx or Blorb wrapped)."""
    # Check Blorb IFF header
    if len(data) >= 12 and data[:4] == b"FORM" and data[8:12] == b"IFRS":
        pkg = parse_blorb(data)
        if pkg.story_data:
            data = pkg.story_data

    # Check Z-machine version (byte 0 in 3..8)
    if len(data) > 64 and data[0] in (3, 4, 5, 6, 7, 8):
        return audit_zcode(data)
    elif len(data) > 36 and data[:4] == b"Glul":
        return audit_glulx(data)
    else:
        raise ValueError("Unsupported or unrecognized story format (expected Z-machine or Glulx)")


@dataclass
class OpcodeInstruction:
    addr: int
    opcode: str
    category: str  # 'lifted', 'structural', 'dropped'
    detail: str = ""


@dataclass
class RoutineOpcodeAudit:
    heading: str
    addr: int
    instructions: List[OpcodeInstruction]
    lifted_count: int
    structural_count: int
    dropped_count: int
    total_count: int

    @property
    def handled_count(self) -> int:
        return self.lifted_count + self.structural_count

    @property
    def handled_pct(self) -> float:
        return (self.handled_count / self.total_count * 100.0) if self.total_count > 0 else 100.0

    @property
    def lifted_pct(self) -> float:
        return (self.lifted_count / self.total_count * 100.0) if self.total_count > 0 else 0.0


@dataclass
class OpcodeCoverageReport:
    story_format: str
    total_instructions: int
    lifted_instructions: int
    structural_instructions: int
    dropped_instructions: int
    lifted_pct: float
    structural_pct: float
    dropped_pct: float
    handled_pct: float
    dropped_by_opcode: Dict[str, int]
    lifted_by_opcode: Dict[str, int]
    structural_by_opcode: Dict[str, int]
    routines: List[RoutineOpcodeAudit]

    def format_cli(self, top_n: int = 15) -> str:
        lines = [
            f"=== Opcode-Level Lifting Coverage: {self.story_format} ===",
            f"Total Rule Instructions: {self.total_instructions:,}",
            f"  Lifted (Semantic I7):  {self.lifted_instructions:,} ({self.lifted_pct:.1f}%)",
            f"  Structural (CFG/Flow): {self.structural_instructions:,} ({self.structural_pct:.1f}%)",
            f"  Dropped (Unhandled):   {self.dropped_instructions:,} ({self.dropped_pct:.1f}%)",
            f"Handled Instruction Rate: {self.handled_pct:.1f}%",
            "",
            "Top Dropped Opcodes:"
        ]
        for op, cnt in sorted(self.dropped_by_opcode.items(), key=lambda kv: kv[1], reverse=True)[:top_n]:
            pct = (cnt / self.total_instructions * 100.0) if self.total_instructions > 0 else 0
            lines.append(f"  {op:18s}: {cnt:5,d} ({pct:5.1f}%)")
        if not self.dropped_by_opcode:
            lines.append("  (None! 100% of instructions handled)")
        lines.append("")
        lines.append("Top Lifted Opcodes:")
        for op, cnt in sorted(self.lifted_by_opcode.items(), key=lambda kv: kv[1], reverse=True)[:top_n]:
            pct = (cnt / self.total_instructions * 100.0) if self.total_instructions > 0 else 0
            lines.append(f"  {op:18s}: {cnt:5,d} ({pct:5.1f}%)")
        return "\n".join(lines)

    def format_markdown(self, top_n: int = 20) -> str:
        lines = [
            f"# Opcode-Level Lifting Coverage Report: {self.story_format}",
            "",
            f"- **Total Rule Instructions**: {self.total_instructions:,}",
            f"- **Lifted Instructions**: {self.lifted_instructions:,} ({self.lifted_pct:.1f}%)",
            f"- **Structural Instructions**: {self.structural_instructions:,} ({self.structural_pct:.1f}%)",
            f"- **Dropped Instructions**: {self.dropped_instructions:,} ({self.dropped_pct:.1f}%)",
            f"- **True Handled Rate**: {self.handled_pct:.1f}%",
            "",
            "## Top Dropped Opcodes Breakdown",
            "",
            "| Opcode | Dropped Count | % of All Instructions | Description |",
            "| :--- | :---: | :---: | :--- |"
        ]
        for op, cnt in sorted(self.dropped_by_opcode.items(), key=lambda kv: kv[1], reverse=True)[:top_n]:
            pct = (cnt / self.total_instructions * 100.0) if self.total_instructions > 0 else 0
            lines.append(f"| `{op}` | {cnt:,} | {pct:.1f}% | Unhandled in rule bodies |")
        lines.extend([
            "",
            "## Top Lifted Opcodes Breakdown",
            "",
            "| Opcode | Lifted Count | % of All Instructions |",
            "| :--- | :---: | :---: |"
        ])
        for op, cnt in sorted(self.lifted_by_opcode.items(), key=lambda kv: kv[1], reverse=True)[:top_n]:
            pct = (cnt / self.total_instructions * 100.0) if self.total_instructions > 0 else 0
            lines.append(f"| `{op}` | {cnt:,} | {pct:.1f}% |")
        return "\n".join(lines)


def audit_opcode_lifting(data: bytes, story: Optional[Any] = None) -> OpcodeCoverageReport:
    """
    Audits opcode lifting coverage across all rule routines in a story file.
    Classifies every instruction as Lifted (semantic Inform 7 code action or branch condition),
    Structural (subroutine returns, unconditional jumps to exit/merge, presentation spacing),
    or Dropped (skipped without extraction).
    """
    if len(data) >= 12 and data[:4] == b"FORM" and data[8:12] == b"IFRS":
        pkg = parse_blorb(data)
        if pkg.story_data:
            data = pkg.story_data

    from collections import Counter
    from uninform.bytecode import get_zcode_op_name

    is_zcode = len(data) > 64 and data[0] in (3, 4, 5, 6, 7, 8)
    is_glulx = len(data) > 36 and data[:4] == b"Glul"

    if is_zcode:
        from uninform.zcode import parse_zcode_to_story
        from uninform.bytecode import ZCodeLifter
        story_obj = story if story is not None else parse_zcode_to_story(data)
        lifter = ZCodeLifter(story_obj)
        parser = lifter.parser
        scale = lifter.scale
        version = parser.version

        routines: List[RoutineOpcodeAudit] = []
        dropped_by_op: Counter = Counter()
        lifted_by_op: Counter = Counter()
        structural_by_op: Counter = Counter()

        total_inst = 0
        total_lifted = 0
        total_structural = 0
        total_dropped = 0

        for heading, r_addr in getattr(story_obj, "rule_routines", {}).items():
            if r_addr < parser.high_mem or r_addr >= len(data) - 4:
                continue

            curr = r_addr + 1 if version >= 5 else r_addr + 1 + 2 * data[r_addr]
            limit = min(r_addr + 350, len(data) - 2)

            r_insts: List[OpcodeInstruction] = []
            r_lifted = 0
            r_structural = 0
            r_dropped = 0

            while curr < limit:
                b0 = data[curr]
                next_pc = lifter.step_instruction(curr)
                if next_pc <= curr:
                    break

                op_name = get_zcode_op_name(b0, curr, data, version)
                cat = "dropped"
                detail = ""

                # 1. Structural returns and jumps
                if b0 in (0xb0, 0xb1, 0xb8, 0x8b, 0xab):  # rtrue, rfalse, ret_popped, ret
                    cat = "structural"
                    detail = "return"
                elif b0 == 0xb3:  # print_ret
                    cat = "lifted"
                    detail = "print_ret"
                elif b0 == 0x8c or (b0 in (0x80, 0x90, 0xa0) and op_name == "jump"):  # jump
                    cat = "structural"
                    detail = "jump"
                elif b0 == 0xbb:  # new_line
                    cat = "structural"
                    detail = "new_line"

                # 2. String prints
                elif b0 in (0xb2, 0x8d):  # print, print_paddr
                    cat = "lifted"
                    detail = "print"

                # 3. Attributes
                elif b0 in (0x0b, 0x2b, 0x4b, 0x6b):  # set_attr
                    cat = "lifted"
                    detail = "set_attr"
                elif b0 in (0x0c, 0x2c, 0x4c, 0x6c):  # clear_attr
                    cat = "lifted"
                    detail = "clear_attr"

                # 4. Movement
                elif b0 in (0x0e, 0x2e, 0x4e, 0x6e):  # insert_obj
                    cat = "lifted"
                    detail = "move"
                elif b0 in (0x89, 0x99, 0xa9):  # remove_obj
                    cat = "lifted"
                    detail = "remove"

                # 5. Routine calls
                elif b0 in (0xfa, 0xec):  # call_vn2, call_vs2
                    cat = "lifted" if (lifter.try_action_addr or lifter.action_names) else "dropped"
                    detail = "call_action" if cat == "lifted" else "unhandled_call"
                elif b0 == 0xda:  # call_2n
                    cat = "lifted" if (lifter.adj_setters) else "dropped"
                    detail = "call_setter" if cat == "lifted" else "unhandled_call"
                elif b0 == 0x88:  # call_1s
                    cat = "lifted"
                    detail = "call_query"

                # 6. Branch / comparisons
                elif op_name in ("je", "jz", "test_attr", "jin", "jl", "jg", "test"):
                    cat = "lifted"
                    detail = f"branch_{op_name}"

                # 7. Mutations / variables
                elif op_name in ("put_prop", "store", "inc", "dec", "add", "sub"):
                    cat = "lifted"
                    detail = f"mutation_{op_name}"

                if cat == "lifted":
                    r_lifted += 1
                    lifted_by_op[op_name] += 1
                elif cat == "structural":
                    r_structural += 1
                    structural_by_op[op_name] += 1
                else:
                    r_dropped += 1
                    dropped_by_op[op_name] += 1

                r_insts.append(OpcodeInstruction(addr=curr, opcode=op_name, category=cat, detail=detail))

                if b0 in (0xb0, 0xb1, 0xb8, 0xb3, 0x8b, 0xab):
                    break
                curr = next_pc

            total_r = len(r_insts)
            total_inst += total_r
            total_lifted += r_lifted
            total_structural += r_structural
            total_dropped += r_dropped

            routines.append(RoutineOpcodeAudit(
                heading=heading,
                addr=r_addr,
                instructions=r_insts,
                lifted_count=r_lifted,
                structural_count=r_structural,
                dropped_count=r_dropped,
                total_count=total_r
            ))

        lifted_pct = (total_lifted / total_inst * 100.0) if total_inst > 0 else 0.0
        structural_pct = (total_structural / total_inst * 100.0) if total_inst > 0 else 0.0
        dropped_pct = (total_dropped / total_inst * 100.0) if total_inst > 0 else 0.0
        handled_pct = ((total_lifted + total_structural) / total_inst * 100.0) if total_inst > 0 else 100.0

        return OpcodeCoverageReport(
            story_format=f"Z-Code (v{version})",
            total_instructions=total_inst,
            lifted_instructions=total_lifted,
            structural_instructions=total_structural,
            dropped_instructions=total_dropped,
            lifted_pct=lifted_pct,
            structural_pct=structural_pct,
            dropped_pct=dropped_pct,
            handled_pct=handled_pct,
            dropped_by_opcode=dict(dropped_by_op),
            lifted_by_opcode=dict(lifted_by_op),
            structural_by_opcode=dict(structural_by_op),
            routines=routines
        )

    elif is_glulx:
        from uninform.glulx import parse_glulx
        from uninform.bytecode import GlulxLifter, GLULX_OPCODES
        story_obj = story if story is not None else parse_glulx(data)
        lifter = GlulxLifter(story_obj)

        routines: List[RoutineOpcodeAudit] = []
        dropped_by_op: Counter = Counter()
        lifted_by_op: Counter = Counter()
        structural_by_op: Counter = Counter()

        total_inst = 0
        total_lifted = 0
        total_structural = 0
        total_dropped = 0

        for heading, r_addr in getattr(story_obj, "rule_routines", {}).items():
            if r_addr < story_obj.ramstart and r_addr >= len(data):
                continue

            try:
                insts = lifter.disassemble_routine(r_addr)
            except Exception:
                insts = []

            r_insts: List[OpcodeInstruction] = []
            r_lifted = 0
            r_structural = 0
            r_dropped = 0

            for gi in insts:
                op_name = gi.name
                cat = "dropped"
                detail = ""

                if op_name in ("return", "nop"):
                    cat = "structural"
                    detail = op_name
                elif op_name in ("jump",) and (not gi.operands or gi.operands[0].val > gi.addr):
                    cat = "structural"
                    detail = "jump_forward"
                elif op_name in ("streamstr", "streamchar", "streamunichar", "streamnum"):
                    cat = "lifted"
                    detail = "stream_text"
                elif op_name in ("callf", "callfi", "callfii", "callfiii", "call"):
                    cat = "lifted"
                    detail = "routine_call"
                elif op_name in ("jz", "jnz", "jeq", "jne", "jlt", "jge", "jgt", "jle", "jltu", "jgeu", "jgtu", "jleu"):
                    cat = "lifted"
                    detail = f"branch_{op_name}"
                elif op_name in ("copy", "copys", "copyb", "aload", "astore", "add", "sub"):
                    cat = "lifted"
                    detail = f"variable_{op_name}"

                if cat == "lifted":
                    r_lifted += 1
                    lifted_by_op[op_name] += 1
                elif cat == "structural":
                    r_structural += 1
                    structural_by_op[op_name] += 1
                else:
                    r_dropped += 1
                    dropped_by_op[op_name] += 1

                r_insts.append(OpcodeInstruction(addr=gi.addr, opcode=op_name, category=cat, detail=detail))

            total_r = len(r_insts)
            total_inst += total_r
            total_lifted += r_lifted
            total_structural += r_structural
            total_dropped += r_dropped

            routines.append(RoutineOpcodeAudit(
                heading=heading,
                addr=r_addr,
                instructions=r_insts,
                lifted_count=r_lifted,
                structural_count=r_structural,
                dropped_count=r_dropped,
                total_count=total_r
            ))

        lifted_pct = (total_lifted / total_inst * 100.0) if total_inst > 0 else 0.0
        structural_pct = (total_structural / total_inst * 100.0) if total_inst > 0 else 0.0
        dropped_pct = (total_dropped / total_inst * 100.0) if total_inst > 0 else 0.0
        handled_pct = ((total_lifted + total_structural) / total_inst * 100.0) if total_inst > 0 else 100.0

        return OpcodeCoverageReport(
            story_format="Glulx",
            total_instructions=total_inst,
            lifted_instructions=total_lifted,
            structural_instructions=total_structural,
            dropped_instructions=total_dropped,
            lifted_pct=lifted_pct,
            structural_pct=structural_pct,
            dropped_pct=dropped_pct,
            handled_pct=handled_pct,
            dropped_by_opcode=dict(dropped_by_op),
            lifted_by_opcode=dict(lifted_by_op),
            structural_by_opcode=dict(structural_by_op),
            routines=routines
        )

    else:
        raise ValueError("Unsupported format for opcode lifting audit (expected Z-machine or Glulx)")


@dataclass
class RuleStubEntry:
    heading: str
    addr: int
    classification: str  # 'substantive', 'author_do_nothing', 'fallback_stub'
    instruction_count: int
    summary: str
    dropped_opcodes: List[str] = field(default_factory=list)


_RAW_PHRASE_RE = re.compile(r"\b(?:run\s+phrase_[0-9a-fA-F]+|phrase_[0-9a-fA-F]+)\b")
_RAW_FN_RE = re.compile(r"\bfn_[0-9a-fA-F]+\b")
_RAW_GLOBAL_RE = re.compile(r"\b(?:global_\d+|gvar_\d+|ram_[0-9a-fA-F]+)\b")
_RAW_LOCAL_RE = re.compile(r"\blocal_\d+\b")
_TAUTOLOGY_RE = re.compile(r"\bif\s+(0|1|\S+)\s+is\s+(?:not\s+)?\1\s*:", re.IGNORECASE)
_DEGEN_LOOP_RE = re.compile(
    r"\brepeat\s+with\s+\S+\s+running\s+from\s+(?:(\d+)\s+to\s+\1|1\s+to\s+0)\s*:",
    re.IGNORECASE,
)


def _scan_rule_quality(lifted: Any) -> Dict[str, int]:
    """Count low-level fallback tokens and semantic artifacts in a lifted Rule."""
    counts = {
        "raw_phrase_calls": 0,
        "raw_fn_calls": 0,
        "raw_globals": 0,
        "raw_locals": 0,
        "tautologies": 0,
        "degenerate_loops": 0,
    }
    if not lifted:
        return counts
    chunks: List[str] = []
    if getattr(lifted, "multiline_body", None):
        chunks.extend(lifted.multiline_body)
    if getattr(lifted, "body_text", None):
        chunks.append(lifted.body_text)
    if getattr(lifted, "code_actions", None):
        chunks.extend(lifted.code_actions)
    for line in chunks:
        if not line:
            continue
        counts["raw_phrase_calls"] += len(_RAW_PHRASE_RE.findall(line))
        counts["raw_fn_calls"] += len(_RAW_FN_RE.findall(line))
        counts["raw_globals"] += len(_RAW_GLOBAL_RE.findall(line))
        counts["raw_locals"] += len(_RAW_LOCAL_RE.findall(line))
        if _TAUTOLOGY_RE.search(line):
            counts["tautologies"] += 1
        if _DEGEN_LOOP_RE.search(line):
            counts["degenerate_loops"] += 1
    return counts


@dataclass
class RuleStubAuditReport:
    story_format: str
    total_rules: int
    substantive_count: int
    author_do_nothing_count: int
    fallback_stub_count: int
    substantive_pct: float
    author_do_nothing_pct: float
    fallback_stub_pct: float
    entries: List[RuleStubEntry]
    clean_high_level_count: int = 0
    clean_high_level_pct: float = 0.0
    partially_lowered_count: int = 0
    partially_lowered_pct: float = 0.0
    fallback_token_counts: Dict[str, int] = field(default_factory=dict)

    def format_cli(self, show_fallbacks: bool = True) -> str:
        lines = [
            f"=== Rule Stub & Semantic Coverage Audit: {self.story_format} ===",
            f"Total Story Rules:         {self.total_rules:,}",
            f"Substantive Rules:         {self.substantive_count:,} ({self.substantive_pct:.1f}%)",
            f"  - Clean High-Level:      {self.clean_high_level_count:,} ({self.clean_high_level_pct:.1f}%)",
            f"  - Partially Lowered:     {self.partially_lowered_count:,} ({self.partially_lowered_pct:.1f}%)",
            f"Author Genuine Do-Nothing: {self.author_do_nothing_count:,} ({self.author_do_nothing_pct:.1f}%)",
            f"Decompiler Fallback Stubs: {self.fallback_stub_count:,} ({self.fallback_stub_pct:.1f}%)",
        ]
        nonzero_tokens = {k: v for k, v in self.fallback_token_counts.items() if v > 0}
        if nonzero_tokens:
            lines.append("")
            lines.append("Fallback / Semantic Quality Signals:")
            for k, v in nonzero_tokens.items():
                lines.append(f"  - {k}: {v:,}")
        if show_fallbacks and self.fallback_stub_count > 0:
            lines.append("")
            lines.append("Flagged Decompiler Fallback Stubs:")
            for e in self.entries:
                if e.classification == "fallback_stub":
                    ops = ", ".join(e.dropped_opcodes[:6])
                    lines.append(f"  - 0x{e.addr:x} [{e.instruction_count} insts]: {e.heading} (ops: {ops})")
        return "\n".join(lines)

    def format_markdown(self) -> str:
        lines = [
            f"# Rule Stub & Semantic Coverage Audit Report: {self.story_format}",
            "",
            f"- **Total Story Rules**: {self.total_rules:,}",
            f"- **Substantive Rules**: {self.substantive_count:,} ({self.substantive_pct:.1f}%)",
            f"  - **Clean High-Level**: {self.clean_high_level_count:,} ({self.clean_high_level_pct:.1f}%)",
            f"  - **Partially Lowered**: {self.partially_lowered_count:,} ({self.partially_lowered_pct:.1f}%)",
            f"- **Author Genuine Do-Nothing**: {self.author_do_nothing_count:,} ({self.author_do_nothing_pct:.1f}%)",
            f"- **Decompiler Fallback Stubs**: {self.fallback_stub_count:,} ({self.fallback_stub_pct:.1f}%)",
        ]
        nonzero_tokens = {k: v for k, v in self.fallback_token_counts.items() if v > 0}
        if nonzero_tokens:
            lines.append("")
            lines.append("## Fallback & Semantic Quality Signals")
            lines.append("")
            lines.append("| Signal | Count |")
            lines.append("| :--- | :---: |")
            for k, v in nonzero_tokens.items():
                lines.append(f"| `{k}` | {v:,} |")
        lines.extend([
            "",
            "## Flagged Decompiler Fallback Stubs",
            "",
            "| Heading | Address | Status | Inst Count | Dropped Opcodes |",
            "| :--- | :---: | :---: | :---: | :--- |"
        ])
        fallbacks = [e for e in self.entries if e.classification == "fallback_stub"]
        if not fallbacks:
            lines.append("| *None* | - | *Zero Fallback Stubs* | 0 | Clean semantic coverage |")
        else:
            for e in fallbacks:
                ops = ", ".join(e.dropped_opcodes[:6])
                lines.append(f"| `{e.heading}` | `0x{e.addr:x}` | **FALLBACK STUB** | {e.instruction_count} | `{ops}` |")
        return "\n".join(lines)


def audit_rule_stubs(data: bytes, story=None, model=None) -> RuleStubAuditReport:
    """Audit rule lifting coverage, classifying every rule into substantive, author do-nothing, or fallback stub."""
    is_blorb_pkg = is_blorb(data)
    story_format = ""
    if is_blorb_pkg:
        pkg = parse_blorb(data)
        data = pkg.story_data
        story_format = "Glulx Blorb" if pkg.story_format == "glulx" else "Z-Code Blorb"
        is_glulx = pkg.story_format == "glulx"
        is_zcode = not is_glulx
    else:
        is_glulx = data.startswith(b"Glul")
        is_zcode = len(data) > 0 and 1 <= data[0] <= 8
        story_format = "Glulx" if is_glulx else f"Z-Code (v{data[0]})"

    if is_glulx:
        from uninform.glulx import parse_glulx
        from uninform.bytecode import GlulxLifter
        from uninform.analyzer import StoryAnalyzer
        story_obj = story if story is not None else parse_glulx(data)
        if model is None:
            analyzer = StoryAnalyzer(story_obj)
            model = analyzer.analyze()
        lifter = GlulxLifter(story_obj, model)

        entries: List[RuleStubEntry] = []
        substantive_cnt = 0
        clean_hl_cnt = 0
        partial_cnt = 0
        author_dn_cnt = 0
        fallback_stub_cnt = 0
        token_totals: Dict[str, int] = {
            "raw_phrase_calls": 0,
            "raw_fn_calls": 0,
            "raw_globals": 0,
            "raw_locals": 0,
            "tautologies": 0,
            "degenerate_loops": 0,
        }

        for heading, r_addr in getattr(story_obj, "rule_routines", {}).items():
            if r_addr < story_obj.ramstart and r_addr >= len(data):
                continue
            try:
                insts = lifter.disassemble_routine(r_addr)
            except Exception:
                insts = []

            try:
                lifted = lifter.lift_rule(heading, r_addr)
            except Exception:
                lifted = None

            is_substantive = False
            if lifted:
                is_substantive = bool(
                    lifted.multiline_body
                    or lifted.end_story
                    or lifted.is_unlikely
                    or lifted.body_text
                    or (lifted.code_actions and lifted.code_actions != ["do nothing"])
                )

            body_start = lifter._find_body_start_index(insts)
            body_insts = insts[body_start:]
            trivial = all(gi.name in ("return", "nop") for gi in body_insts) and len(body_insts) <= 2
            dropped_ops = [gi.name for gi in body_insts if gi.name not in ("return", "nop")]

            if is_substantive:
                classification = "substantive"
                substantive_cnt += 1
                q = _scan_rule_quality(lifted)
                for k, v in q.items():
                    token_totals[k] += v
                if any(v > 0 for v in q.values()):
                    partial_cnt += 1
                    summary = "Partially lowered rule (contains fallback tokens)"
                else:
                    clean_hl_cnt += 1
                    summary = "Clean high-level semantic statement(s)"
            elif trivial:
                classification = "author_do_nothing"
                author_dn_cnt += 1
                summary = "Genuine author empty rule"
            else:
                classification = "fallback_stub"
                fallback_stub_cnt += 1
                summary = f"Stub fallback with {len(body_insts)} unlifted instruction(s)"

            entries.append(RuleStubEntry(
                heading=heading,
                addr=r_addr,
                classification=classification,
                instruction_count=len(body_insts),
                summary=summary,
                dropped_opcodes=dropped_ops
            ))

        total = len(entries)
        sub_pct = (substantive_cnt / total * 100.0) if total > 0 else 0.0
        clean_pct = (clean_hl_cnt / total * 100.0) if total > 0 else 0.0
        part_pct = (partial_cnt / total * 100.0) if total > 0 else 0.0
        adn_pct = (author_dn_cnt / total * 100.0) if total > 0 else 0.0
        fall_pct = (fallback_stub_cnt / total * 100.0) if total > 0 else 0.0

        return RuleStubAuditReport(
            story_format=story_format,
            total_rules=total,
            substantive_count=substantive_cnt,
            author_do_nothing_count=author_dn_cnt,
            fallback_stub_count=fallback_stub_cnt,
            substantive_pct=sub_pct,
            author_do_nothing_pct=adn_pct,
            fallback_stub_pct=fall_pct,
            entries=entries,
            clean_high_level_count=clean_hl_cnt,
            clean_high_level_pct=clean_pct,
            partially_lowered_count=partial_cnt,
            partially_lowered_pct=part_pct,
            fallback_token_counts=token_totals,
        )

    elif is_zcode:
        from uninform.zcode import parse_zcode_to_story
        from uninform.bytecode import ZCodeLifter, get_zcode_op_name
        from uninform.analyzer import StoryAnalyzer
        story_obj = story if story is not None else parse_zcode_to_story(data)
        if model is None:
            analyzer = StoryAnalyzer(story_obj)
            model = analyzer.analyze()
        lifter = ZCodeLifter(story_obj, model)

        entries: List[RuleStubEntry] = []
        substantive_cnt = 0
        clean_hl_cnt = 0
        partial_cnt = 0
        author_dn_cnt = 0
        fallback_stub_cnt = 0
        token_totals: Dict[str, int] = {
            "raw_phrase_calls": 0,
            "raw_fn_calls": 0,
            "raw_globals": 0,
            "raw_locals": 0,
            "tautologies": 0,
            "degenerate_loops": 0,
        }

        from uninform.analyzer import STANDARD_RULES
        for heading, r_addr in getattr(story_obj, "rule_routines", {}).items():
            if r_addr < story_obj.ramstart or r_addr >= len(data):
                continue
            if heading.strip().lower() in STANDARD_RULES:
                continue

            try:
                lifted = lifter.lift_rule(heading, r_addr)
            except Exception:
                lifted = None

            is_substantive = False
            if lifted:
                is_substantive = bool(
                    lifted.multiline_body
                    or lifted.end_story
                    or lifted.is_unlikely
                    or lifted.body_text
                    or (lifted.code_actions and lifted.code_actions != ["do nothing"])
                )

            curr = r_addr + 1
            # Skip compiler DB_Rule tracing preamble: [je G32, 0x3c;] jz G80; call_vn DB_Rule; jump +16; jg G80, 1; call_vn DB_Rule
            if data[curr:curr+3] == b"\x61\x42\x3c":
                curr = lifter.step_instruction(curr)
            if data[curr:curr+3] == b"\xa0\x90\xca" and data[curr+3] == 0xf9:
                after_call1 = lifter.step_instruction(curr + 3)
                if data[after_call1] == 0x8c:
                    j_off = struct.unpack(">h", data[after_call1+1:after_call1+3])[0]
                    curr = after_call1 + 3 + j_off - 2

            inst_count = 0
            dropped_ops = []
            is_trivial = True
            for _ in range(50):
                if curr >= len(data):
                    break
                b0 = data[curr]
                op_name = get_zcode_op_name(b0, curr, data, story_obj.version)
                inst_count += 1
                if b0 not in (0xb0, 0xb1, 0xb8):
                    dropped_ops.append(op_name)
                    is_trivial = False
                if b0 in (0xb0, 0xb1, 0xb8, 0xb3, 0x8b, 0xab):
                    break
                next_pc = lifter.step_instruction(curr)
                if next_pc <= curr:
                    break
                curr = next_pc

            if is_substantive:
                classification = "substantive"
                substantive_cnt += 1
                q = _scan_rule_quality(lifted)
                for k, v in q.items():
                    token_totals[k] += v
                if any(v > 0 for v in q.values()):
                    partial_cnt += 1
                    summary = "Partially lowered rule (contains fallback tokens)"
                else:
                    clean_hl_cnt += 1
                    summary = "Clean high-level semantic statement(s)"
            elif is_trivial and inst_count <= 2:
                classification = "author_do_nothing"
                author_dn_cnt += 1
                summary = "Genuine author empty rule"
            else:
                classification = "fallback_stub"
                fallback_stub_cnt += 1
                summary = f"Stub fallback with {inst_count} unlifted instruction(s)"

            entries.append(RuleStubEntry(
                heading=heading,
                addr=r_addr,
                classification=classification,
                instruction_count=inst_count,
                summary=summary,
                dropped_opcodes=dropped_ops
            ))

        total = len(entries)
        sub_pct = (substantive_cnt / total * 100.0) if total > 0 else 0.0
        clean_pct = (clean_hl_cnt / total * 100.0) if total > 0 else 0.0
        part_pct = (partial_cnt / total * 100.0) if total > 0 else 0.0
        adn_pct = (author_dn_cnt / total * 100.0) if total > 0 else 0.0
        fall_pct = (fallback_stub_cnt / total * 100.0) if total > 0 else 0.0

        return RuleStubAuditReport(
            story_format=story_format,
            total_rules=total,
            substantive_count=substantive_cnt,
            author_do_nothing_count=author_dn_cnt,
            fallback_stub_count=fallback_stub_cnt,
            substantive_pct=sub_pct,
            author_do_nothing_pct=adn_pct,
            fallback_stub_pct=fall_pct,
            entries=entries,
            clean_high_level_count=clean_hl_cnt,
            clean_high_level_pct=clean_pct,
            partially_lowered_count=partial_cnt,
            partially_lowered_pct=part_pct,
            fallback_token_counts=token_totals,
        )

    else:
        raise ValueError("Unsupported format for rule stub audit (expected Z-machine or Glulx)")
