"""
Glulx virtual machine story file parser and semantic extractor.

Implements decoding of Glulx VM headers, Huffman string decompression,
object tables, property tables, attribute tables, symbol tables,
and Inform 7 data representations.
"""

from dataclasses import dataclass, field
import struct
import re
from typing import Any, Dict, List, Optional, Tuple, Set


# Standard Inform 7 attributes when symbol table is not available
STANDARD_I7_ATTRIBUTES = [
    "absent", "animate", "clothing", "concealed", "container", "door",
    "edible", "enterable", "light", "lockable", "locked", "moved",
    "on", "open", "openable", "scenery", "static", "supporter",
    "switchable", "talkable", "transparent", "visited", "worn",
    "male", "female", "neuter", "pluralname", "ambigpluralname",
    "proper", "remove_proper", "privately_named", "mentioned",
    "pushable", "mark_as_room", "mark_as_thing", "workflag", "workflag2"
]

# Standard Inform 7 direction names in canonical IK3_Count order
STANDARD_DIRECTIONS = [
    "north", "northeast", "northwest", "south", "southeast", "southwest",
    "east", "west", "up", "down", "inside", "outside"
]

OPPOSITE_DIRECTIONS = {
    "north": "south", "south": "north",
    "east": "west", "west": "east",
    "northeast": "southwest", "southwest": "northeast",
    "northwest": "southeast", "southeast": "northwest",
    "up": "down", "down": "up",
    "inside": "outside", "outside": "inside"
}

# Standard Inform 7 property mappings (fallback if symbol table is omitted)
STANDARD_I7_COMMON_PROPS = {
    1: "name",
    5: "article",
    6: "capacity",
    10: "description",
    11: "door_dir",
    12: "door_to",
    13: "found_in",
    14: "initial",
    15: "list_together",
    18: "plural",
    20: "room_index",
    21: "short_name",
    22: "vector",
    23: "with_key",
    24: "KD_Count",
    25: "IK1_Count",
    26: "IK2_Count",
    27: "IK4_Count",
    28: "IK5_Count",
    29: "IK6_Count",
    30: "IK8_Count",
    31: "IK1_link",
    32: "IK2_link",
    33: "IK5_link",
    34: "IK6_link",
    35: "IK8_link",
    38: "inside_description",
    39: "short_name_indef",
}

STANDARD_I7_INDIV_PROPS = {
    267: "action_bitmap",
    268: "before",
    270: "IK3_Count",
    271: "IK3_Link",
    272: "saved_short_name",
    273: "cap_short_name",
    274: "IK4_Link",
}


@dataclass
class GlulxProperty:
    prop_id: int
    name: str
    words: List[int]
    flags: int


@dataclass
class GlulxObject:
    addr: int
    obj_index: int
    hardware_name: str
    parent: int
    sibling: int
    child: int
    attributes: bytes
    attribute_names: Set[str] = field(default_factory=set)
    properties: Dict[int, GlulxProperty] = field(default_factory=dict)
    props_by_name: Dict[str, GlulxProperty] = field(default_factory=dict)
    dict_words: List[str] = field(default_factory=list)

    @property
    def short_name(self) -> str:
        # Check decoded short_name property
        if "short_name" in self.props_by_name:
            p = self.props_by_name["short_name"]
            if hasattr(p, "decoded_text") and p.decoded_text:
                return p.decoded_text
        if self.hardware_name:
            return self.hardware_name
        if self.dict_words:
            for w in self.dict_words:
                clean_w = re.sub(r"^\d+-", "", w)
                if clean_w and not clean_w.isdigit():
                    return clean_w
            return self.dict_words[0]
        return ""


@dataclass
class GlulxStory:
    version: int
    ramstart: int
    extstart: int
    endmem: int
    stringtable: int
    inform_version: str
    release: int
    serial: str
    objects: List[GlulxObject]
    objects_by_addr: Dict[int, GlulxObject]
    common_props: Dict[int, str]
    indiv_props: Dict[int, str]
    attribute_names: List[str]
    action_names: List[str]
    rule_strings: List[Tuple[int, str]]
    all_strings: Dict[int, str]
    map_storage_addr: Optional[int] = None
    map_storage: List[List[int]] = field(default_factory=list)
    direction_names: List[str] = field(default_factory=list)
    custom_directions: List[Tuple[str, Optional[str], List[str]]] = field(default_factory=list)
    custom_attributes: Dict[int, str] = field(default_factory=dict)
    grammar_directives: List[Tuple[str, str, Optional[str]]] = field(default_factory=list)
    rule_routines: Dict[str, int] = field(default_factory=dict)
    rule_addr_to_name: Dict[int, str] = field(default_factory=dict)
    custom_kinds: List[Tuple[str, str]] = field(default_factory=list)
    action_arities: Dict[str, str] = field(default_factory=dict)
    out_of_world_actions: List[str] = field(default_factory=list)
    raw_data: bytes = field(default=b"", repr=False)
    is_inform10: bool = False
    z_strings_offset: int = 0
    compiler_origin: Optional[Any] = None


class GlulxError(Exception):
    pass


class GlulxParser:
    def __init__(self, data: bytes):
        if len(data) < 36:
            raise GlulxError("Data too short for Glulx header")
        if data[:4] != b"Glul":
            raise GlulxError("Invalid Glulx magic number")

        self.data = data
        (
            self.magic,
            self.version,
            self.ramstart,
            self.extstart,
            self.endmem,
            self.stacksize,
            self.startfunc,
            self.stringtable,
            self.checksum
        ) = struct.unpack(">4sIIIIIIII", data[:36])

        # Inform 6 static data (offset 36 / 0x24)
        self.inform_version = "unknown"
        self.release = 0
        self.serial = ""
        if len(data) >= 60 and data[36:40] == b"Info":
            _, fmt, iver, gver, rel, ser = struct.unpack(">4sI4s4sH6s", data[36:60])
            self.inform_version = iver.decode("latin1", errors="ignore").strip("\x00")
            self.release = rel
            self.serial = ser.decode("latin1", errors="ignore")

        # Parse string table if available
        self.huff_root = 0
        if self.stringtable and self.stringtable + 12 <= len(data):
            _, _, self.huff_root = struct.unpack(">III", data[self.stringtable:self.stringtable+12])

        # Cache for decoded strings
        self._str_cache: Dict[int, str] = {}
        
        # Symbol table mappings with standard Inform 7 fallbacks
        self.common_props: Dict[int, str] = dict(STANDARD_I7_COMMON_PROPS)
        self.indiv_props: Dict[int, str] = dict(STANDARD_I7_INDIV_PROPS)
        self.attribute_names: List[str] = list(STANDARD_I7_ATTRIBUTES)
        self.custom_attributes: Dict[int, str] = {}
        self.action_names: List[str] = []

    def decode_string(self, addr: int) -> str:
        """Decode a Glulx string at the given address."""
        if addr < 0x40 or addr >= len(self.data):
            return ""
        if addr in self._str_cache:
            return self._str_cache[addr]

        stype = self.data[addr]
        if stype == 0xE0:
            # Null-terminated Latin-1
            end = self.data.find(b"\x00", addr + 1)
            if end == -1:
                end = len(self.data)
            res = self.data[addr+1:end].decode("latin1", errors="replace")
            self._str_cache[addr] = res
            return res
        elif stype == 0xE2:
            # Null-terminated UTF-32 (big-endian)
            chars = []
            pos = addr + 1
            while pos + 4 <= len(self.data):
                cp = struct.unpack(">I", self.data[pos:pos+4])[0]
                if cp == 0:
                    break
                if 0 <= cp <= 0x10FFFF:
                    chars.append(chr(cp))
                pos += 4
            res = "".join(chars)
            self._str_cache[addr] = res
            return res
        elif stype == 0xE1:
            # Huffman compressed string
            if not self.huff_root or self.huff_root >= len(self.data):
                return ""
            chars = []
            bit_pos = 0
            byte_pos = addr + 1
            curr_node = self.huff_root

            while byte_pos < len(self.data):
                cur_byte = self.data[byte_pos]
                ntype = self.data[curr_node]

                if ntype == 0:
                    # Branch node: left child (0), right child (1)
                    bit = (cur_byte >> bit_pos) & 1
                    bit_pos += 1
                    if bit_pos == 8:
                        bit_pos = 0
                        byte_pos += 1

                    if bit == 0:
                        curr_node = struct.unpack(">I", self.data[curr_node+1:curr_node+5])[0]
                    else:
                        curr_node = struct.unpack(">I", self.data[curr_node+5:curr_node+9])[0]
                elif ntype == 1:
                    # End of string
                    break
                elif ntype == 2:
                    # Single Latin-1 char
                    chars.append(chr(self.data[curr_node+1]))
                    curr_node = self.huff_root
                elif ntype == 3:
                    # Null-terminated Latin-1 string
                    end = self.data.find(b"\x00", curr_node + 1)
                    if end != -1:
                        chars.append(self.data[curr_node+1:end].decode("latin1", errors="replace"))
                    curr_node = self.huff_root
                elif ntype == 4:
                    # Single Unicode char
                    cp = struct.unpack(">I", self.data[curr_node+1:curr_node+5])[0]
                    if 0 <= cp <= 0x10FFFF:
                        chars.append(chr(cp))
                    curr_node = self.huff_root
                elif ntype == 5:
                    # Null-terminated Unicode string
                    pos = curr_node + 1
                    while pos + 4 <= len(self.data):
                        cp = struct.unpack(">I", self.data[pos:pos+4])[0]
                        if cp == 0:
                            break
                        if 0 <= cp <= 0x10FFFF:
                            chars.append(chr(cp))
                        pos += 4
                    curr_node = self.huff_root
                elif ntype == 8:
                    # Indirect reference
                    ref = struct.unpack(">I", self.data[curr_node+1:curr_node+5])[0]
                    chars.append(self.decode_string(ref))
                    curr_node = self.huff_root
                elif ntype == 9:
                    # Double-indirect reference
                    ref = struct.unpack(">I", self.data[curr_node+1:curr_node+5])[0]
                    if 0 <= ref + 4 <= len(self.data):
                        target = struct.unpack(">I", self.data[ref:ref+4])[0]
                        chars.append(self.decode_string(target))
                    curr_node = self.huff_root
                else:
                    break

            res = "".join(chars)
            self._str_cache[addr] = res
            return res

        return ""

    def parse_identifiers_table(self) -> None:
        """Locate and parse #identifiers_table from RAM."""
        # Find 8-word identifier descriptor:
        # [addr_cp, num_cp, addr_ip, num_ip, addr_attr, num_attr, addr_act, num_act]
        search_limit = min(self.ramstart + 0x80000, len(self.data) - 32)
        for pos in range(self.ramstart, search_limit, 1):
            num_cp = struct.unpack(">I", self.data[pos+4:pos+8])[0]
            num_attr = struct.unpack(">I", self.data[pos+20:pos+24])[0]
            if num_attr in (56, 48) and 10 < num_cp < 256:
                addr_cp = struct.unpack(">I", self.data[pos:pos+4])[0]
                addr_ip = struct.unpack(">I", self.data[pos+8:pos+12])[0]
                num_ip = struct.unpack(">I", self.data[pos+12:pos+16])[0]
                addr_attr = struct.unpack(">I", self.data[pos+16:pos+20])[0]
                addr_act = struct.unpack(">I", self.data[pos+24:pos+28])[0]
                num_act = struct.unpack(">I", self.data[pos+28:pos+32])[0]

                if not (self.ramstart <= addr_cp < len(self.data)):
                    continue

                # Verify attribute names (in 6M62 attr 0 is 'absent'; in earlier I7/I6 it is 'animate')
                attr_test = struct.unpack(">I", self.data[addr_attr:addr_attr+4])[0]
                if self.decode_string(attr_test) in ("absent", "animate"):
                    # Clear fallback mappings so actual identifiers table takes precedence
                    self.common_props.clear()
                    self.indiv_props.clear()
                    # Successfully found table!
                    # Parse common properties
                    for i in range(num_cp):
                        saddr = struct.unpack(">I", self.data[addr_cp+i*4:addr_cp+(i+1)*4])[0]
                        name = self.decode_string(saddr)
                        if name:
                            self.common_props[i] = name

                    # Parse individual properties
                    for i in range(num_ip):
                        saddr = struct.unpack(">I", self.data[addr_ip+i*4:addr_ip+(i+1)*4])[0]
                        name = self.decode_string(saddr)
                        if name:
                            self.indiv_props[256 + i] = name

                    # Parse attribute names
                    attrs = []
                    self.custom_attributes = {}
                    for i in range(num_attr):
                        saddr = struct.unpack(">I", self.data[addr_attr+i*4:addr_attr+(i+1)*4])[0]
                        name = self.decode_string(saddr)
                        attrs.append(name if name else f"attr_{i}")
                        if name and name.startswith("p") and "_" in name:
                            parts = name.split("_", 1)
                            if parts[0][1:].isdigit():
                                self.custom_attributes[i] = parts[1]
                    self.attribute_names = attrs

                    # Parse actions
                    actions = []
                    for i in range(num_act):
                        saddr = struct.unpack(">I", self.data[addr_act+i*4:addr_act+(i+1)*4])[0]
                        name = self.decode_string(saddr)
                        actions.append(name if name else f"action_{i}")
                    self.action_names = actions
                    return

    def find_first_object(self) -> int:
        """Find the memory address of the first object (Class)."""
        # Method 1: Look for accelparam 2 (Class)
        # Sequence: 0x8181 31 02 <class_addr>
        needle = b"\x81\x81\x31\x02"
        idx = self.data.find(needle)
        if idx != -1 and idx + 8 <= len(self.data):
            class_addr = struct.unpack(">I", self.data[idx+4:idx+8])[0]
            if self.ramstart <= class_addr < len(self.data) and self.data[class_addr] == 0x70:
                return class_addr

        # Method 2: Scan RAM for object starting with 0x70 and hardware name 'Class'
        for pos in range(self.ramstart, len(self.data) - 32, 4):
            if self.data[pos] == 0x70:
                hw_name_ptr = struct.unpack(">I", self.data[pos+12:pos+16])[0]
                if self.decode_string(hw_name_ptr) == "Class":
                    return pos

        # Method 3: First valid object in RAM
        for pos in range(self.ramstart, len(self.data) - 32, 4):
            if self.data[pos] == 0x70:
                nxt, name, prop, parent, sib, child = struct.unpack(">IIIIII", self.data[pos+8:pos+32])
                if 0 < prop < len(self.data):
                    num_props = struct.unpack(">I", self.data[prop:prop+4])[0]
                    if 0 < num_props < 100:
                        return pos

        raise GlulxError("Could not locate first object in Glulx binary")

    def parse_property_table(self, prop_addr: int) -> Dict[int, GlulxProperty]:
        """Parse property table entries for an object."""
        if not (0 < prop_addr < len(self.data) - 4):
            return {}

        num_props = struct.unpack(">I", self.data[prop_addr:prop_addr+4])[0]
        if num_props > 300:
            return {}

        props: Dict[int, GlulxProperty] = {}
        pos = prop_addr + 4

        for _ in range(num_props):
            if pos + 10 > len(self.data):
                break
            pid, plen, paddr, flags = struct.unpack(">HHIH", self.data[pos:pos+10])
            pos += 10

            # plen is word count
            val_bytes = self.data[paddr:paddr + plen * 4]
            words = [struct.unpack(">I", val_bytes[i:i+4])[0] for i in range(0, plen * 4, 4)]

            # Resolve property name
            pname = self.common_props.get(pid, self.indiv_props.get(pid, f"prop_{pid}"))

            prop_obj = GlulxProperty(
                prop_id=pid,
                name=pname,
                words=words,
                flags=flags
            )

            # Check if this property contains packed Inform 7 text storage or direct string
            if words and 0 < words[0] < len(self.data):
                if words[0] < len(self.data) - 8:
                    block_head = struct.unpack(">I", self.data[words[0]:words[0]+4])[0]
                    if block_head in (0x23, 0x24, 0x22):
                        str_ptr = struct.unpack(">I", self.data[words[0]+4:words[0]+8])[0]
                        text = self.decode_string(str_ptr)
                        setattr(prop_obj, "decoded_text", text)
                    elif block_head == 0x61:
                        tgt_ptr = struct.unpack(">I", self.data[words[0]+4:words[0]+8])[0]
                        if 0 < tgt_ptr < len(self.data) and self.data[tgt_ptr] in (0xe0, 0xe1, 0xe2):
                            text = self.decode_string(tgt_ptr)
                            setattr(prop_obj, "decoded_text", text)
                        elif pid != 21 and 0 < tgt_ptr < len(self.data) - 4 and self.data[tgt_ptr] in (0xc0, 0xc1):
                            rout_ptr = tgt_ptr
                            for rp in range(rout_ptr, min(rout_ptr + 120, len(self.data) - 4)):
                                rw = struct.unpack(">I", self.data[rp:rp+4])[0]
                                if 0 < rw < len(self.data) and self.data[rw] in (0xe0, 0xe1, 0xe2):
                                    st = self.decode_string(rw)
                                    if st and len(st) > 1 and not st.startswith(" "):
                                        setattr(prop_obj, "decoded_text", st)
                                        break
                # If words[0] points directly to a Glulx routine header (0xc0/0xc1)
                if not hasattr(prop_obj, "decoded_text") and 0x40 <= words[0] < len(self.data) and self.data[words[0]] in (0xc0, 0xc1):
                    rout_ptr = words[0]
                    for rp in range(rout_ptr, min(rout_ptr + 140, len(self.data) - 4)):
                        rw = struct.unpack(">I", self.data[rp:rp+4])[0]
                        if 0x40 <= rw < len(self.data) and self.data[rw] in (0xe0, 0xe1, 0xe2):
                            st = self.decode_string(rw)
                            if st and len(st) > 1 and not st.startswith(" "):
                                setattr(prop_obj, "decoded_text", st)
                                break
                if not hasattr(prop_obj, "decoded_text") and 0x40 <= words[0] < len(self.data) and self.data[words[0]] in (0xe0, 0xe1, 0xe2):
                    text = self.decode_string(words[0])
                    if text:
                        setattr(prop_obj, "decoded_text", text)

            props[pid] = prop_obj

        return props

    def parse_objects(self) -> List[GlulxObject]:
        """Traverse the global linked list of objects."""
        first_obj_addr = self.find_first_object()
        objects: List[GlulxObject] = []
        cur_addr = first_obj_addr
        obj_index = 0

        while cur_addr != 0 and cur_addr < len(self.data) - 32:
            if self.data[cur_addr] != 0x70:
                break

            attrs = self.data[cur_addr+1:cur_addr+8]
            nxt, name_ptr, prop_addr, parent, sib, child = struct.unpack(
                ">IIIIII", self.data[cur_addr+8:cur_addr+32]
            )

            hw_name = self.decode_string(name_ptr)
            props = self.parse_property_table(prop_addr)
            props_by_name = {p.name: p for p in props.values()}

            # Decode attribute bit flags (in Glulx, least to most significant bit)
            attr_names: Set[str] = set()
            for attr_idx, attr_name in enumerate(self.attribute_names):
                byte_offset = attr_idx // 8
                bit_offset = attr_idx % 8
                if byte_offset < len(attrs):
                    if (attrs[byte_offset] >> bit_offset) & 1:
                        attr_names.add(attr_name)

            # Decode dictionary words from name property
            dict_words: List[str] = []
            if "name" in props_by_name:
                for w in props_by_name["name"].words:
                    if 0 < w < len(self.data) and self.data[w] == 0x60:
                        end = self.data.find(b"\x00", w + 1)
                        if end != -1:
                            dict_words.append(self.data[w+1:end].decode("latin1", errors="replace"))

            obj = GlulxObject(
                addr=cur_addr,
                obj_index=obj_index,
                hardware_name=hw_name,
                parent=parent,
                sibling=sib,
                child=child,
                attributes=attrs,
                attribute_names=attr_names,
                properties=props,
                props_by_name=props_by_name,
                dict_words=dict_words
            )
            objects.append(obj)
            cur_addr = nxt
            obj_index += 1

        return objects

    def locate_map_storage(self, rooms: List[GlulxObject], num_dirs: int = 12, objects_by_addr: Optional[Dict[int, GlulxObject]] = None) -> Optional[int]:
        """Locate Map_Storage table in array memory."""
        if not rooms:
            return None

        obj_addrs = set(objects_by_addr.keys()) if objects_by_addr else {r.addr for r in rooms}
        stride = num_dirs * 4
        total_bytes = len(rooms) * stride
        search_end = len(self.data) - total_bytes

        # Collect candidate array pointers directly referenced by code
        candidates = set()
        for p in range(0, self.ramstart - 4):
            val = struct.unpack(">I", self.data[p:p+4])[0]
            if self.ramstart <= val <= search_end:
                candidates.add(val)

        best_candidate = None
        best_exits = 0

        for pos in candidates:
            valid = True
            total_exits = 0
            for r_idx in range(len(rooms)):
                row_pos = pos + r_idx * stride
                if row_pos + stride > len(self.data):
                    valid = False
                    break
                row_words = struct.unpack(f">{num_dirs}I", self.data[row_pos:row_pos+stride])
                for w in row_words:
                    if w != 0:
                        if w not in obj_addrs:
                            valid = False
                            break
                        total_exits += 1
                if not valid:
                    break

            if valid and total_exits > best_exits:
                best_exits = total_exits
                best_candidate = pos

        return best_candidate

    def scan_rule_strings(self) -> List[Tuple[int, str]]:
        """Scan string area for Inform 7 rule headings and names."""
        rule_strings: List[Tuple[int, str]] = []
        rule_prefixes = (
            "Instead of ", "After ", "Before ", "Check ", "Carry out ",
            "Report ", "Every turn", "When ", "At the time when ", "Rule for ", "For ", "Does the player mean",
            "Persuasion ", "A persuasion ", "Unsuccessful attempt", "An unsuccessful attempt",
            "Setting action variables "
        )

        # Glulx strings area typically ends at ramstart
        scan_end = min(self.ramstart, len(self.data))
        # Strings start after string table
        scan_start = max(0x100, self.stringtable + 16 if self.stringtable else 0x1000)

        for pos in range(scan_start, scan_end):
            if self.data[pos] in (0xE0, 0xE1):
                s = self.decode_string(pos)
                if s and (any(s.startswith(p) for p in rule_prefixes) or re.match(r"^At\s+\d{1,2}:\d{2}\s*(?:AM|PM)\b", s, re.IGNORECASE)):
                    if "\n" in s or len(s) > 140:
                        continue
                    # Genuine Inform 7 rule headings in Glulx binaries never end with a period or punctuation
                    if s.strip().endswith(".") or s.endswith(" ") or s.endswith(",") or s.endswith(";"):
                        continue
                    # Filter narrative story prose starting with After a / After some / After several
                    if re.match(r"^After\s+(?:a|some|several)\b", s, re.IGNORECASE):
                        continue
                    # Filter narrative story prose starting with personal pronouns
                    if re.match(r"^(?:Before|Instead of|After|Check|Carry out|Report)\s+(?:he|she|they|it|you|I|we)\b", s, re.IGNORECASE):
                        continue
                    if s.startswith("When "):
                        s_clean = s.strip()
                        if not re.search(r"\b(?:begins|ends)\b", s_clean):
                            continue
                    if ", you " in s or " you " in s or ", I " in s:
                        continue
                    if s.strip().endswith(":"):
                        continue
                    # Avoid duplicated substrings from Huffman shifts
                    if not any(s == existing[1] for existing in rule_strings):
                        rule_strings.append((pos, s))

        return rule_strings

    def parse(self) -> GlulxStory:
        """Parse the complete Glulx story file."""
        self.parse_identifiers_table()
        objects = self.parse_objects()
        objects_by_addr = {obj.addr: obj for obj in objects}

        # 1. Directions detection from compass object
        compass = next((o for o in objects if o.hardware_name == "compass" or o.short_name == "compass"), None)
        dir_objs: List[GlulxObject] = []
        if compass:
            cur = compass.child
            while cur != 0 and cur in objects_by_addr:
                co = objects_by_addr[cur]
                dir_objs.append(co)
                cur = co.sibling

        num_dirs = max(12, len(dir_objs))
        direction_names = [d.short_name for d in dir_objs] if dir_objs else list(STANDARD_DIRECTIONS)
        while len(direction_names) < num_dirs:
            direction_names.append(f"dir_{len(direction_names)}")

        # Custom directions (indices >= 12)
        custom_dirs: List[Tuple[str, Optional[str], List[str]]] = []
        for d_obj in dir_objs[12:]:
            d_name = d_obj.short_name
            opp_name = None
            if "p10_opposite" in d_obj.props_by_name:
                opp_w = d_obj.props_by_name["p10_opposite"].words
                if opp_w and opp_w[0] in objects_by_addr:
                    opp_name = objects_by_addr[opp_w[0]].short_name
            elif "IK3_Link" in d_obj.props_by_name:
                opp_w = d_obj.props_by_name["IK3_Link"].words
                if opp_w and opp_w[0] in objects_by_addr:
                    opp_name = objects_by_addr[opp_w[0]].short_name

            aliases = []
            if "name" in d_obj.props_by_name:
                for nw in d_obj.props_by_name["name"].words:
                    if self.ramstart <= nw < len(self.data) and self.data[nw] == 0x60:
                        entry = self.data[nw:nw+16]
                        word = entry[1:10].decode("latin1", errors="replace").rstrip("\x00")
                        if word and not word.startswith("directio") and word != d_name[:9].lower() and word not in aliases:
                            aliases.append(word)
            custom_dirs.append((d_name, opp_name, aliases))

        # 2. Filter room objects to locate Map_Storage
        rooms = [
            obj for obj in objects
            if "mark_as_room" in obj.attribute_names
            or any("room" in p.name.lower() for p in obj.properties.values())
        ]
        def get_ik1(r: GlulxObject) -> int:
            if "IK1_Count" in r.props_by_name:
                w = r.props_by_name["IK1_Count"].words
                if w:
                    return w[0]
            return r.obj_index

        rooms.sort(key=get_ik1)

        map_addr = self.locate_map_storage(rooms, num_dirs=num_dirs, objects_by_addr=objects_by_addr)
        map_storage: List[List[int]] = []
        stride = num_dirs * 4
        if map_addr:
            for r_idx in range(len(rooms)):
                row_pos = map_addr + r_idx * stride
                row_words = list(struct.unpack(f">{num_dirs}I", self.data[row_pos:row_pos+stride]))
                map_storage.append(row_words)

        rule_strings = self.scan_rule_strings()

        # 3. Extract rule routine pairings from PrintRule
        rule_routines: Dict[str, int] = {}
        rule_addr_to_name: Dict[int, str] = {}
        for p in range(0, min(self.ramstart, len(self.data) - 6)):
            if self.data[p] == 0x72 and self.data[p+1] == 0x03:
                s_addr = struct.unpack(">I", self.data[p+2:p+6])[0]
                if s_addr in self._str_cache:
                    heading = self._str_cache[s_addr]
                    if "\n" in heading or ("." in heading.rstrip(".") and len(heading) > 60):
                        continue
                    matched_cw = None
                    for b in range(1, 15):
                        if p - b >= 0:
                            cw = struct.unpack(">I", self.data[p-b:p-b+4])[0]
                            if 0x1000 <= cw < self.ramstart and self.data[cw] in (0xc0, 0xc1):
                                matched_cw = cw
                                break
                    if matched_cw is not None:
                        if matched_cw not in rule_addr_to_name and 2 <= len(heading) <= 120:
                            rule_addr_to_name[matched_cw] = heading
                        if any(heading.startswith(x) for x in (
                            "Instead", "After", "Before", "Check", "Carry out",
                            "Report", "Every turn", "Does the player mean", "When", "At ",
                            "Rule for ", "For ", "Persuasion ", "A persuasion ",
                            "Unsuccessful attempt", "An unsuccessful attempt"
                        )):
                            rule_routines[heading] = matched_cw
                            clean_h = re.sub(r"\b(Before|Instead of|After|Check|Carry out|Report)\s+trying\s+", r"\1 ", heading, flags=re.I)
                            if clean_h != heading:
                                rule_routines[clean_h] = matched_cw

        # 4. Extract grammar / understand directives
        dict_addr = None
        num_dict = 0
        for pos in range(0x1000, len(self.data) - 200, 1):
            num = struct.unpack(">I", self.data[pos:pos+4])[0]
            if 50 <= num < 30000:
                if pos + 4 + min(5, num) * 16 <= len(self.data):
                    if all(self.data[pos + 4 + i*16] == 0x60 for i in range(min(5, num))):
                        words = [self.data[pos + 4 + i*16 + 1 : pos + 4 + i*16 + 10] for i in range(min(5, num))]
                        if all(all(c == 0 or 32 <= c <= 126 for c in w) for w in words):
                            if all(words[i] <= words[i+1] for i in range(len(words)-1)):
                                dict_addr = pos
                                num_dict = num
                                break

        grammar_directives: List[Tuple[str, str, Optional[str]]] = []
        if dict_addr:
            dict_words = {}
            verb_words: Dict[int, List[str]] = {}
            for i in range(num_dict):
                p = dict_addr + 4 + i * 16
                entry = self.data[p : p + 16]
                word = entry[1:10].decode("latin1", errors="replace").rstrip("\x00")
                dict_words[p] = word
                if len(entry) >= 14 and (entry[11] & 1):
                    raw_v = struct.unpack(">H", entry[12:14])[0]
                    vnum = (0xffff - raw_v) if raw_v > 0xf000 else (0xff - raw_v)
                    verb_words.setdefault(vnum, []).append(word)

            num_v = len(verb_words)
            grammar_addr = None
            for pos in range(0x1000, len(self.data) - (num_v + 1) * 4, 1):
                val = struct.unpack(">I", self.data[pos:pos+4])[0]
                if val == num_v:
                    valid = True
                    for i in range(1, min(6, num_v + 1)):
                        ptr = struct.unpack(">I", self.data[pos + i*4 : pos + (i+1)*4])[0]
                        if not (0x1000 <= ptr < len(self.data)):
                            valid = False
                            break
                        num_lines = self.data[ptr]
                        if not (1 <= num_lines <= 32):
                            valid = False
                            break
                    if valid:
                        grammar_addr = pos
                        break

            if grammar_addr:
                STANDARD_ACT_NAMES = {
                    "Version": "requesting the story file version",
                    "Quit": "quitting the game",
                    "Restart": "restarting the story",
                    "Restore": "restoring the story",
                    "Save": "saving the story",
                    "Verify": "verifying the story",
                    "ScriptOn": "switching the story transcript on",
                    "ScriptOff": "switching the story transcript off",
                    "NotifyOn": "switching score notification on",
                    "NotifyOff": "switching score notification off",
                    "Places": "taking inventory",
                    "Objects": "taking inventory",
                    "Answer": "answering it that",
                    "Ask": "asking it about",
                    "AskFor": "asking it for",
                    "Attack": "attacking",
                    "Burn": "burning",
                    "Buy": "buying",
                    "Climb": "climbing",
                    "Close": "closing",
                    "Consult": "consulting it about",
                    "Cut": "cutting",
                    "Dig": "digging",
                    "Disrobe": "taking off",
                    "Drink": "drinking",
                    "Drop": "dropping",
                    "Eat": "eating",
                    "Empty": "emptying",
                    "EmptyT": "emptying",
                    "Enter": "entering",
                    "Examine": "examining",
                    "Exit": "exiting",
                    "GetOff": "getting off",
                    "Give": "giving it to",
                    "Go": "going",
                    "GoIn": "going inside",
                    "Insert": "inserting it into",
                    "Inv": "taking inventory",
                    "Jump": "jumping",
                    "JumpOver": "jumping over",
                    "Kiss": "kissing",
                    "Listen": "listening to",
                    "Lock": "locking",
                    "Look": "looking",
                    "LookUnder": "looking under",
                    "Open": "opening",
                    "Pull": "pulling",
                    "Push": "pushing",
                    "PushDir": "pushing it to",
                    "PutOn": "putting it on",
                    "Read": "examining",
                    "Remove": "removing it from",
                    "Rub": "rubbing",
                    "Search": "searching",
                    "Set": "setting it to",
                    "SetTo": "setting it to",
                    "Show": "showing it to",
                    "Sing": "singing",
                    "Sleep": "sleeping",
                    "Smell": "smelling",
                    "Sorry": "saying sorry",
                    "Squeeze": "squeezing",
                    "Stand": "exiting",
                    "Strong": "taking inventory",
                    "Swim": "swimming",
                    "Swing": "swinging",
                    "SwitchOff": "switching off",
                    "SwitchOn": "switching on",
                    "Taste": "tasting",
                    "Tell": "telling it about",
                    "Tie": "tying it to",
                    "Touch": "touching",
                    "Turn": "turning",
                    "Unlock": "unlocking",
                    "Wait": "waiting",
                    "Wake": "waking up",
                    "WakeOther": "waking",
                    "Wave": "waving",
                    "WaveHands": "waving hands",
                    "Wear": "wearing",
                    "Yes": "saying yes",
                    "No": "saying no",
                    "Take": "taking",
                    "Think": "thinking",
                    "ThrowAt": "throwing it at",
                    "ThrownAt": "throwing it at",
                    "Pray": "praying",
                    "Blow": "blowing",
                    "Fill": "filling",
                    "Mild": "saying sorry",
                    "Transfer": "transferring",
                    "AskTo": "asking it to",
                    "MistakeAction": "not understood",
                    "GiveR": "giving it to",
                    "ShowR": "showing it to",
                    "LetGo": "dropping",
                    "Receive": "inserting it into",
                    "Order": "ordering",
                    "TheSame": "taking inventory",
                    "PluralFound": "taking inventory",
                    "ListMiscellany": "taking inventory",
                    "Miscellany": "taking inventory",
                    "Prompt": "taking inventory",
                    "NotUnderstood": "not understood",
                    "FullScore": "requesting the score",
                    "Score": "requesting the score",
                    "CommandsOff": "switching the story transcript off",
                    "CommandsOn": "switching the story transcript on",
                    "CommandsRead": "switching the story transcript on",
                    "LMode1": "preferring abbreviated room descriptions",
                    "LMode2": "preferring unabbreviated room descriptions",
                    "LMode3": "preferring sometimes abbreviated room descriptions",
                    "VagueGo": "going",
                }
                action_map = {}
                for i, act_name in enumerate(self.action_names):
                    clean = act_name.lstrip("#")
                    if clean in STANDARD_ACT_NAMES:
                        action_map[i] = STANDARD_ACT_NAMES[clean]
                    elif clean.startswith("A") and "_" in clean:
                        parts = clean.split("_", 1)
                        if parts[0][1:].isdigit():
                            action_map[i] = parts[1].replace("_", " ")
                    elif clean.endswith("ing") or clean.endswith("Sub"):
                        c = clean[:-3] if clean.endswith("Sub") else clean
                        action_map[i] = c.lower()
                    else:
                        action_map[i] = clean.lower()

                # Scan RAM class objects early so grammar GPR tokens can resolve custom kinds like [relic]
                ram_classes: Dict[int, str] = {}
                cls_idx = self.ramstart
                while True:
                    cp = self.data.find(b"\x70\x00\x00\x00", cls_idx)
                    if cp == -1:
                        break
                    cls_idx = cp + 1
                    if cp + 32 <= len(self.data):
                        cs_ptr = struct.unpack(">I", self.data[cp+12:cp+16])[0]
                        cname = self.decode_string(cs_ptr)
                        if cname and cname.startswith("K") and "_" in cname:
                            knum_s = cname[1:].split("_", 1)[0]
                            if knum_s.isdigit() and int(knum_s) > 15:
                                c_clean = cname.split("_", 1)[1].replace("_", " ")
                                c_hyphen = cname.split("_", 1)[1].replace("_", "-")
                                if any(len(w) == 1 for w in c_clean.split()) or c_hyphen in self._str_cache.values():
                                    c_clean = c_hyphen
                                ram_classes[cp] = c_clean

                for vnum, words in sorted(verb_words.items()):
                    offset = grammar_addr + (vnum + 1) * 4
                    if offset + 4 > len(self.data):
                        continue
                    syntax_ptr = struct.unpack(">I", self.data[offset : offset + 4])[0]
                    if syntax_ptr >= len(self.data):
                        continue
                    num_lines = self.data[syntax_ptr]
                    line_ptr = syntax_ptr + 1
                    for l_idx in range(num_lines):
                        if line_ptr + 3 > len(self.data):
                            break
                        act = struct.unpack(">H", self.data[line_ptr:line_ptr+2])[0]
                        flags = self.data[line_ptr + 2]
                        tok_ptr = line_ptr + 3
                        tokens = []
                        prev_was_alt = False
                        has_slash_gpr = False
                        cond_room = None
                        mistake_tok_info = None
                        raw_act_name_pre = self.action_names[act].lstrip("#") if act < len(self.action_names) else ""
                        while tok_ptr + 5 <= len(self.data) and self.data[tok_ptr] != 0x0f:
                            raw_tt = self.data[tok_ptr]
                            ttype = raw_tt & 0x0f
                            tdata = struct.unpack(">I", self.data[tok_ptr+1:tok_ptr+5])[0]
                            if ttype == 0:
                                tokens.append("[something]")
                            elif ttype == 1:
                                if tdata == 6:
                                    tokens.append("[someone]")
                                elif tdata == 8:
                                    tokens.append("[number]")
                                elif tdata == 9:
                                    tokens.append("[text]")
                                elif tdata in (2, 3, 4, 5):
                                    tokens.append("[things]")
                                else:
                                    tokens.append("[something]")
                            elif ttype == 2:
                                w = dict_words.get(tdata, "")
                                if w:
                                    if (prev_was_alt or (raw_tt & 0x10)) and tokens and not tokens[-1].startswith("["):
                                        tokens[-1] = f"{tokens[-1]}/{w}"
                                    else:
                                        tokens.append(w)
                                prev_was_alt = bool(raw_tt & 0x20)
                            elif ttype == 3:
                                matched_kind = None
                                if 0x100 <= tdata < self.ramstart and ram_classes:
                                    rout_slice = self.data[tdata : min(tdata + 96, len(self.data))]
                                    for c_addr, c_kind in ram_classes.items():
                                        if struct.pack(">I", c_addr) in rout_slice:
                                            matched_kind = c_kind
                                            break
                                tokens.append(f"[{matched_kind}]" if matched_kind else "[things]")
                            elif ttype == 4:
                                tokens.append("[things]")
                            elif ttype == 5:  # SCOPE_TT (e.g. [any room], [any thing])
                                scope_k = "something"
                                if 0x100 <= tdata < self.ramstart:
                                    r_sl = self.data[tdata : min(tdata + 180, len(self.data))]
                                    for o_addr, o_obj in objects_by_addr.items():
                                        sn_o = o_obj.short_name or ""
                                        if sn_o.startswith("K") and "_" in sn_o:
                                            if struct.pack(">I", o_addr) in r_sl:
                                                k_cl = sn_o.split("_", 1)[1].replace("_", " ").lower()
                                                scope_k = f"any {k_cl}"
                                                break
                                tokens.append(f"[{scope_k}]")
                            elif ttype == 6:
                                if 0x100 <= tdata < self.ramstart:
                                    gpr_sl = self.data[tdata : min(tdata + 120, len(self.data))]
                                    if len(gpr_sl) >= 3 and gpr_sl[1] == 4 and gpr_sl[2] >= 8 and b"\x27\x10" in gpr_sl:
                                        tokens.append("[number]")
                                    else:
                                        for gp in range(tdata, min(tdata + 20, len(self.data) - 4)):
                                            gw = struct.unpack(">I", self.data[gp:gp+4])[0]
                                            if gw in objects_by_addr:
                                                obj = objects_by_addr[gw]
                                                if "mark_as_room" in obj.attribute_names:
                                                    cond_room = obj.short_name
                                                    break
                                        # Check Mistake_Token_*: copy const N -> ram understand_as_mistake_number, return 0
                                        if raw_act_name_pre == "MistakeAction":
                                            small_m = self.data[tdata : min(tdata + 24, len(self.data))]
                                            for mp in range(len(small_m) - 4):
                                                if small_m[mp] == 0x40:
                                                    md = small_m[mp + 1]
                                                    src_m = md & 0x0f
                                                    dst_m = (md >> 4) & 0x0f
                                                    if src_m in (1, 2) and dst_m in (13, 14, 15):
                                                        s_len = 1 if src_m == 1 else 2
                                                        d_len = {13: 1, 14: 2, 15: 4}[dst_m]
                                                        if mp + 2 + s_len + d_len <= len(small_m):
                                                            m_val = small_m[mp+2] if s_len == 1 else struct.unpack(">H", small_m[mp+2:mp+4])[0]
                                                            d_off_b = small_m[mp+2+s_len : mp+2+s_len+d_len]
                                                            m_ram = self.ramstart + int.from_bytes(d_off_b, "big")
                                                            if m_val > 0:
                                                                mistake_tok_info = (m_val, m_ram)
                                                                break
                                        # Check SlashGPR_* (e.g. "up/--"): compares NextWordStopped() against dict word(s) and returns GPR_PREPOSITION (-1)
                                        if cond_room is None and mistake_tok_info is None and raw_act_name_pre != "MistakeAction":
                                            gpr_w = self.data[tdata : min(tdata + 96, len(self.data))]
                                            if b"\x31\x00" in gpr_w or b"\x31\x01\xff" in gpr_w:
                                                slash_words: List[str] = []
                                                for gp_i in range(0, len(gpr_w) - 4):
                                                    dw_cand = struct.unpack(">I", gpr_w[gp_i : gp_i + 4])[0]
                                                    dw_s = dict_words.get(dw_cand, "")
                                                    if dw_s and dw_s not in slash_words and not dw_s.startswith("//"):
                                                        slash_words.append(dw_s)
                                                if slash_words:
                                                    tokens.append("/".join(slash_words) + "/--")
                                                    has_slash_gpr = True
                                prev_was_alt = False
                            elif ttype == 7:
                                tokens.append("[someone]")
                            elif ttype in (8, 10):
                                tokens.append("[text]")
                            elif ttype == 9:
                                tokens.append("[number]")
                            tok_ptr += 5
                        line_ptr = tok_ptr + 1

                        if act in action_map:
                            target_action = action_map[act]
                            primary_verb = "say" if vnum == 37 and tokens == ["ah"] else (words[0] if words else "")
                            SYSTEM_VERBS = {
                                "version", "script", "transcript", "transcri", "superbrief", "superbri",
                                "short", "verbose", "long", "brief", "normal", "notify", "pronouns",
                                "score", "fullscore", "quit", "restart", "restore", "save", "verify",
                                "places", "objects", "no.verb"
                            }
                            if primary_verb and primary_verb.lower() not in SYSTEM_VERBS and "no.verb" not in [primary_verb.lower()] + [t.lower() for t in tokens]:
                                clean_pv = primary_verb
                                if len(clean_pv) == 9 and target_action.startswith(clean_pv[:8]) and target_action.endswith("ing"):
                                    stem = target_action[:-3]
                                    if len(stem) >= 10 and stem.startswith(clean_pv):
                                        clean_pv = stem
                                phrase = " ".join([clean_pv] + tokens)
                                raw_act_name = self.action_names[act].lstrip("#") if act < len(self.action_names) else ""
                                is_standard = (raw_act_name in STANDARD_ACT_NAMES)
                                is_custom_v = (vnum >= 78) and (raw_act_name not in ("NotifyOn", "NotifyOff", "Pronouns", "ScriptOn", "ScriptOff"))
                                is_custom_phrase = (vnum == 37 and tokens == ["ah"]) or (cond_room is not None) or has_slash_gpr
                                is_custom_act = not is_standard and ((act >= 78) or ("_" in raw_act_name))
                                if raw_act_name == "MistakeAction" and mistake_tok_info is not None:
                                    m_id, m_ram = mistake_tok_info
                                    m_text = None
                                    # Locate MistakeActionSub via RAM reference (m_ram - ramstart) in ROM
                                    ram_off = m_ram - self.ramstart
                                    ram_pat = struct.pack(">H", ram_off) if ram_off < 0x10000 else struct.pack(">I", ram_off)
                                    id_pat2 = struct.pack(">H", m_id)
                                    id_pat1 = bytes([m_id]) if m_id < 256 else None
                                    scan_p = 0
                                    while scan_p < self.ramstart:
                                        hit = self.data.find(ram_pat, scan_p, self.ramstart)
                                        if hit == -1:
                                            break
                                        win = self.data[hit : min(hit + 1200, self.ramstart)]
                                        id_pos = win.find(id_pat2)
                                        if id_pos == -1 and id_pat1 is not None:
                                            id_pos = win.find(id_pat1)
                                        if id_pos != -1:
                                            # Look right after id_pos for a 4-byte RAM TEXT_TY pointer or ROM string pointer
                                            sub_w = win[id_pos : min(id_pos + 28, len(win))]
                                            for sp_i in range(len(sub_w) - 4):
                                                cand_p = struct.unpack(">I", sub_w[sp_i:sp_i+4])[0]
                                                if self.ramstart <= cand_p < len(self.data) - 8:
                                                    tag_m = struct.unpack(">I", self.data[cand_p:cand_p+4])[0]
                                                    if tag_m in (0x23, 0x24, 0x60, 0x61):
                                                        s_ptr_m = struct.unpack(">I", self.data[cand_p+4:cand_p+8])[0]
                                                        dec_m = self._str_cache.get(s_ptr_m) or self.decode_string(s_ptr_m)
                                                        if dec_m:
                                                            m_text = dec_m.strip()
                                                            break
                                                elif cand_p in self._str_cache and len(self._str_cache[cand_p]) > 3:
                                                    m_text = self._str_cache[cand_p].strip()
                                                    break
                                            if m_text:
                                                break
                                        scan_p = hit + 2
                                    if m_text:
                                        grammar_directives.append((phrase, f'a mistake ("{m_text}")', cond_room))
                                elif is_custom_phrase or is_custom_act or is_custom_v:
                                    rev_cond = "(with nouns reversed)" if (flags & 1) else cond_room
                                    grammar_directives.append((phrase, target_action, rev_cond))

            # 4b. Extract Understand object synonyms from post-kind dict_words in Glulx objects
            KIND_MARKERS_G = {
                "thing", "things", "object", "objects", "room", "rooms", "door", "doors",
                "supporter", "supporters", "container", "containers", "person", "people",
                "man", "men", "woman", "women", "animal", "animals", "device", "devices",
                "vehicle", "vehicles", "backdrop", "backdrops", "region", "regions", "direction", "directions",
            }
            for g_obj in objects:
                sn_g = g_obj.short_name or g_obj.hardware_name or ""
                if not sn_g or sn_g.startswith(("(", "K")) or g_obj.hardware_name in ("compass", "yourself", "player"):
                    continue
                if "person" in g_obj.attribute_names or "animate" in g_obj.attribute_names:
                    pass
                dwords_g = getattr(g_obj, "dict_words", [])
                ks_idx = next((idx_w for idx_w, dw in enumerate(dwords_g) if dw.lower() in KIND_MARKERS_G), -1)
                if ks_idx < 0:
                    continue
                name_ws = set(re.findall(r"\w+", sn_g.lower()))
                for dw in dwords_g[ks_idx + 1:]:
                    dw_l = dw.lower().strip()
                    if (
                        len(dw_l) > 1
                        and not dw_l.startswith("//")
                        and dw_l not in name_ws
                        and dw_l not in KIND_MARKERS_G
                        and not any(nw.startswith(dw_l) and len(dw_l) == 9 for nw in name_ws)
                    ):
                        tup_d = (dw_l, sn_g, None)
                        if tup_d not in grammar_directives:
                            grammar_directives.append(tup_d)

        # 5. Extract custom kinds from 0x70000000 class nodes in RAM
        custom_kinds: List[Tuple[str, str]] = []
        idx = self.ramstart
        target = b"\x70\x00\x00\x00"
        classes: Dict[int, Tuple[str, int]] = {}
        while True:
            p = self.data.find(target, idx)
            if p == -1:
                break
            idx = p + 1
            if p + 32 <= len(self.data):
                s_ptr = struct.unpack(">I", self.data[p+12:p+16])[0]
                name = self.decode_string(s_ptr)
                if name:
                    prop_ptr = struct.unpack(">I", self.data[p+16:p+20])[0]
                    classes[p] = (name, prop_ptr)

        STANDARD_KIND_NAMES = {
            "kind", "room", "thing", "direction", "door", "container",
            "supporter", "backdrop", "person", "region", "man", "woman",
            "animal", "device", "vehicle", "player_s_holdall"
        }
        for addr, (kname, prop_ptr) in classes.items():
            if kname.startswith("K") and "_" in kname:
                knum_str = kname[1:].split("_", 1)[0]
                if knum_str.isdigit() and int(knum_str) > 15:
                    clean_kind = kname.split("_", 1)[1].replace("_", " ")
                    hyphen_kind = kname.split("_", 1)[1].replace("_", "-")
                    if any(len(w) == 1 for w in clean_kind.split()) or hyphen_kind in self._str_cache.values() or any(hyphen_kind in s for _, s in rule_strings):
                        clean_kind = hyphen_kind
                    if clean_kind not in STANDARD_KIND_NAMES:
                        parent_kind = "thing"
                        try:
                            props = self.parse_property_table(prop_ptr)
                            p2 = props.get(2)
                            if p2 and len(p2.words) >= 2:
                                parent_addr = p2.words[1]
                                if parent_addr in classes:
                                    p_name = classes[parent_addr][0]
                                    if p_name.startswith("K") and "_" in p_name:
                                        p_clean = p_name.split("_", 1)[1].replace("_", " ")
                                        p_hyphen = p_name.split("_", 1)[1].replace("_", "-")
                                        if any(len(w) == 1 for w in p_clean.split()) or p_hyphen in self._str_cache.values() or any(p_hyphen in s for _, s in rule_strings):
                                            p_clean = p_hyphen
                                        if p_clean in STANDARD_KIND_NAMES or p_clean != clean_kind:
                                            parent_kind = p_clean
                        except Exception:
                            pass
                        custom_kinds.append((clean_kind, parent_kind))

        return GlulxStory(
            version=self.version,
            ramstart=self.ramstart,
            extstart=self.extstart,
            endmem=self.endmem,
            stringtable=self.stringtable,
            inform_version=self.inform_version,
            release=self.release,
            serial=self.serial,
            objects=objects,
            objects_by_addr=objects_by_addr,
            common_props=self.common_props,
            indiv_props=self.indiv_props,
            attribute_names=self.attribute_names,
            action_names=self.action_names,
            rule_strings=rule_strings,
            all_strings=self._str_cache,
            map_storage_addr=map_addr,
            map_storage=map_storage,
            direction_names=direction_names,
            custom_directions=custom_dirs,
            custom_attributes=self.custom_attributes,
            grammar_directives=grammar_directives,
            rule_routines=rule_routines,
            rule_addr_to_name=rule_addr_to_name,
            custom_kinds=custom_kinds,
            raw_data=self.data,
            is_inform10=(
                _is_i10 := any(
                    o.hardware_name == "(selfobj)" or (o.hardware_name.startswith("(I_") and "_U" in o.hardware_name)
                    for o in objects
                )
            ),
            compiler_origin=__import__("uninform.origin", fromlist=["detect_glulx_origin"]).detect_glulx_origin(
                self.data, objects=objects, strings=self.all_strings.values(), is_inform10=_is_i10
            ),
        )


def parse_glulx(data: bytes) -> GlulxStory:
    """Parse a Glulx story file from raw bytes."""
    parser = GlulxParser(data)
    return parser.parse()
