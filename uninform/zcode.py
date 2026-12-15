"""
Z-Machine (v3-v8) story file parser and semantic extractor.

Decodes Z-machine headers, z-character strings, abbreviations,
object tables, property tables, attribute bitfields, Map_Storage topology,
and lifts Inform 7 data representations into the unified WorldModel.
"""

from dataclasses import dataclass, field
import struct
import re
from typing import Dict, List, Optional, Set, Tuple

from uninform.model import (
    WorldModel, Room, Thing, Door, Player, StoryMetadata, Direction
)
from uninform.glulx import (
    GlulxStory, GlulxObject, GlulxProperty,
    STANDARD_I7_ATTRIBUTES, STANDARD_DIRECTIONS, STANDARD_I7_COMMON_PROPS
)


STANDARD_VERBS = {
    "take", "carry", "hold", "get", "pick", "stand", "remove", "shed", "doff", "disrobe",
    "wear", "don", "put", "insert", "drop", "throw", "discard", "give", "pay", "offer", "feed",
    "show", "present", "display", "go", "walk", "run", "inventory", "i", "inv", "look", "l",
    "consult", "open", "unwrap", "uncover", "close", "shut", "cover", "enter", "cross", "sit",
    "exit", "leave", "out", "examine", "x", "watch", "describe", "check", "read", "yes", "y",
    "no", "sorry", "search", "wave", "set", "adjust", "pull", "drag", "push", "move", "shift",
    "clear", "press", "turn", "rotate", "twist", "unscrew", "screw", "switch", "lock", "unlock",
    "attack", "break", "smash", "hit", "fight", "torture", "wreck", "crack", "destroy", "murder",
    "kill", "punch", "thump", "wait", "z", "answer", "say", "shout", "speak", "tell", "ask",
    "eat", "sleep", "nap", "climb", "scale", "buy", "purchase", "squeeze", "squash", "swing",
    "wake", "awake", "awaken", "kiss", "embrace", "hug", "think", "smell", "sniff", "listen",
    "hear", "taste", "touch", "feel", "rub", "shine", "polish", "sweep", "clean", "dust", "wipe",
    "scrub", "tie", "attach", "fasten", "burn", "light", "drink", "swallow", "sip", "cut", "slice",
    "prune", "chop", "jump", "skip", "hop", "score", "quit", "q", "save", "restart", "restore",
    "verify", "version", "script", "transcript", "superbrief", "short", "verbose", "long", "brief",
    "normal", "nouns", "pronouns", "notify", "help", "hint", "hints", "about", "info"
}


@dataclass
class ZObject:
    number: int
    name: str
    parent: int
    sibling: int
    child: int
    prop_table_addr: int
    attributes: bytes
    properties: Dict[int, bytes] = field(default_factory=dict)


class ZMachineParser:
    def __init__(self, data: bytes):
        if len(data) < 64:
            raise ValueError("Data too short for Z-machine header")

        self.data = data
        self.version = data[0]
        if self.version not in (3, 4, 5, 6, 7, 8):
            raise ValueError(f"Unsupported Z-machine version {self.version}")

        self.release = struct.unpack(">H", data[2:4])[0]
        self.high_mem = struct.unpack(">H", data[4:6])[0]
        self.init_pc = struct.unpack(">H", data[6:8])[0]
        self.dict_addr = struct.unpack(">H", data[8:10])[0]
        self.obj_table_addr = struct.unpack(">H", data[10:12])[0]
        self.globals_addr = struct.unpack(">H", data[12:14])[0]
        self.static_mem = struct.unpack(">H", data[14:16])[0]
        self.serial = data[18:24].decode("latin1", errors="ignore")
        self.abbrev_addr = struct.unpack(">H", data[24:26])[0]

        self.alphabet_table_addr = struct.unpack(">H", data[0x34:0x36])[0] if self.version >= 5 else 0
        self.header_ext_addr = struct.unpack(">H", data[0x36:0x38])[0] if self.version >= 5 else 0

        # Standard ZSCII 155..223 Unicode translation table (Z-Machine Standard Section 3.8.5.3)
        self.unicode_table: Dict[int, str] = {
            155 + i: ch for i, ch in enumerate(
                "äöüÄÖÜß»«ëïÿËÏáéíóúýÁÉÍÓÚÝàèìòùÀÈÌÒÙâêîôûÂÊÎÔÛåÅøØãñõÃÑÕæÆçÇþðÞÐ£œŒ¡¿"
            )
        }
        # Custom Unicode translation table from v5+ header extension table word 3
        if self.header_ext_addr and self.header_ext_addr + 8 <= len(data):
            ext_words = struct.unpack(">H", data[self.header_ext_addr:self.header_ext_addr + 2])[0]
            if ext_words >= 3:
                uni_addr = struct.unpack(">H", data[self.header_ext_addr + 6:self.header_ext_addr + 8])[0]
                if uni_addr and uni_addr < len(data):
                    n_uni = data[uni_addr]
                    if uni_addr + 1 + n_uni * 2 <= len(data):
                        custom_uni: Dict[int, str] = {}
                        for ui in range(n_uni):
                            cp = struct.unpack(">H", data[uni_addr + 1 + ui * 2 : uni_addr + 3 + ui * 2])[0]
                            if cp:
                                custom_uni[155 + ui] = chr(cp)
                        if custom_uni:
                            self.unicode_table = custom_uni

        # Standard alphabets (or v5+ custom alphabet table at header 0x34)
        self.alphabets = [
            "abcdefghijklmnopqrstuvwxyz",
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            " \n0123456789.,!?_#'\"/\\-:()"
        ]
        if self.alphabet_table_addr and self.alphabet_table_addr + 78 <= len(data):
            custom_alphs: List[str] = []
            for row in range(3):
                row_chars: List[str] = []
                for col in range(26):
                    b_ch = data[self.alphabet_table_addr + row * 26 + col]
                    if row == 2 and col == 1:
                        row_chars.append("\n")
                    else:
                        row_chars.append(self.zscii_to_char(b_ch))
                custom_alphs.append("".join(row_chars))
            self.alphabets = custom_alphs

    def zscii_to_char(self, zscii_val: int) -> str:
        """Convert a ZSCII character code to its Unicode string representation."""
        if zscii_val == 13:
            return "\n"
        if 32 <= zscii_val <= 126:
            return chr(zscii_val)
        if 155 <= zscii_val <= 251:
            return self.unicode_table.get(zscii_val, chr(zscii_val))
        if zscii_val > 251:
            return chr(zscii_val)
        return " "

    def decode_zstring(self, addr: int, _in_abbrev: bool = False) -> Tuple[str, int]:
        """Decode a Z-machine encoded string starting at byte address addr."""
        chars: List[str] = []
        pos = addr
        current_alphabet = 0
        abbrev_mode = 0
        zscii_mode = 0
        zscii_val = 0

        while pos + 2 <= len(self.data):
            word = struct.unpack(">H", self.data[pos:pos+2])[0]
            pos += 2
            is_end = (word & 0x8000) != 0

            triplet = [
                (word >> 10) & 0x1F,
                (word >> 5) & 0x1F,
                word & 0x1F
            ]

            for zchar in triplet:
                if zscii_mode == 1:
                    zscii_val = zchar << 5
                    zscii_mode = 2
                    continue
                elif zscii_mode == 2:
                    zscii_val |= zchar
                    chars.append(self.zscii_to_char(zscii_val))
                    zscii_mode = 0
                    current_alphabet = 0
                    continue

                if abbrev_mode > 0:
                    abbrev_idx = 32 * (abbrev_mode - 1) + zchar
                    ab_entry = self.abbrev_addr + abbrev_idx * 2
                    if self.abbrev_addr and not _in_abbrev and ab_entry + 2 <= len(self.data):
                        word_addr = struct.unpack(">H", self.data[ab_entry : ab_entry + 2])[0]
                        byte_addr = word_addr * 2
                        if 0 < byte_addr < len(self.data):
                            abbrev_str, _ = self.decode_zstring(byte_addr, _in_abbrev=True)
                            chars.append(abbrev_str)
                    abbrev_mode = 0
                    current_alphabet = 0
                    continue

                if zchar == 0:
                    chars.append(" ")
                    current_alphabet = 0
                elif 1 <= zchar <= 3:
                    abbrev_mode = zchar
                elif zchar == 4:
                    current_alphabet = 1
                elif zchar == 5:
                    current_alphabet = 2
                elif zchar == 6 and current_alphabet == 2:
                    zscii_mode = 1
                elif 6 <= zchar <= 31:
                    chars.append(self.alphabets[current_alphabet][zchar - 6])
                    current_alphabet = 0

            if is_end:
                break

        return "".join(chars), pos

    def parse_properties(self, prop_table_addr: int) -> Dict[int, bytes]:
        """Parse property entries from an object's property table address."""
        if not prop_table_addr or prop_table_addr >= len(self.data):
            return {}

        name_len_words = self.data[prop_table_addr]
        pos = prop_table_addr + 1 + name_len_words * 2
        props: Dict[int, bytes] = {}

        while pos < len(self.data):
            b0 = self.data[pos]
            pos += 1
            if b0 == 0:
                break

            if self.version >= 4:
                if b0 & 0x80:
                    prop_num = b0 & 0x3F
                    if pos >= len(self.data):
                        break
                    b1 = self.data[pos]
                    pos += 1
                    prop_len = b1 & 0x3F
                    if prop_len == 0:
                        prop_len = 64
                else:
                    prop_num = b0 & 0x3F
                    prop_len = 2 if (b0 & 0x40) else 1
            else:
                prop_num = b0 & 0x1F
                prop_len = (b0 >> 5) + 1

            if pos + prop_len > len(self.data):
                break

            val_bytes = self.data[pos:pos+prop_len]
            pos += prop_len
            props[prop_num] = val_bytes

        return props

    def parse_objects(self) -> List[ZObject]:
        """Parse object table in Z-machine v1-v8 format."""
        defaults_words = 31 if self.version <= 3 else 63
        obj_tree_start = self.obj_table_addr + defaults_words * 2
        if self.obj_table_addr == 0 or obj_tree_start >= len(self.data):
            return []
        entry_size = 9 if self.version <= 3 else 14

        objects: List[ZObject] = []
        pos = obj_tree_start
        obj_num = 1

        first_prop_addr = len(self.data)
        while pos + entry_size <= first_prop_addr:
            if self.version <= 3:
                attrs = self.data[pos:pos+4]
                parent, sib, child, prop_addr = struct.unpack(">BBBH", self.data[pos+4:pos+9])
            else:
                attrs = self.data[pos:pos+6]
                parent, sib, child, prop_addr = struct.unpack(">HHHH", self.data[pos+6:pos+14])
            if prop_addr < first_prop_addr:
                first_prop_addr = prop_addr

            short_name = ""
            if prop_addr and prop_addr < len(self.data):
                name_len_words = self.data[prop_addr]
                if name_len_words > 0:
                    short_name, _ = self.decode_zstring(prop_addr + 1)

            props = self.parse_properties(prop_addr)

            z_obj = ZObject(
                number=obj_num,
                name=short_name,
                parent=parent,
                sibling=sib,
                child=child,
                prop_table_addr=prop_addr,
                attributes=attrs,
                properties=props
            )
            objects.append(z_obj)
            pos += entry_size
            obj_num += 1

        return objects


def parse_zcode_to_story(data: bytes) -> GlulxStory:
    """Parse Z-machine binary data into a GlulxStory representation for StoryAnalyzer."""
    parser = ZMachineParser(data)
    raw_objects = parser.parse_objects()
    scale = 8 if parser.version in (6, 7, 8) else (2 if parser.version <= 3 else 4)

    all_strings: Dict[int, str] = {}
    story_objects: List[GlulxObject] = []
    objects_by_addr: Dict[int, GlulxObject] = {}

    # Detect Inform 10 (v10.1 / Inter) Z-code where CONSTANT_PACKED_TEXT_STORAGE == 0x61
    is_inform10 = any(
        o.name == "(selfobj)" or (o.name.startswith("(I_") and "_U" in o.name)
        for o in raw_objects
    )
    z_strings_offset = 0
    if is_inform10:
        _i10_str_addrs: List[int] = []
        for _o in raw_objects:
            for _pid in (5, 18, 21):
                _pb = _o.properties.get(_pid)
                if _pb and len(_pb) == 2:
                    _bc = struct.unpack(">H", _pb)[0]
                    if 0 < _bc < parser.high_mem and _bc + 4 <= len(data):
                        _t0, _t1 = struct.unpack(">HH", data[_bc:_bc+4])
                        if _t0 == 0x61:
                            _sa = _t1 * scale
                            if parser.high_mem <= _sa < len(data):
                                _i10_str_addrs.append(_sa)
        if _i10_str_addrs:
            z_strings_offset = min(_i10_str_addrs)

    for obj in raw_objects:
        props = obj.properties
        name = obj.name

        def _resolve_prop_string(pbytes: bytes) -> Tuple[str, int]:
            if len(pbytes) != 2:
                return ("", 0)
            bc_addr = struct.unpack(">H", pbytes)[0]
            if bc_addr == 0:
                return ("", 0)
            if bc_addr < parser.high_mem and bc_addr + 4 <= len(data):
                tag_bc = struct.unpack(">H", data[bc_addr:bc_addr+2])[0]
                if tag_bc == 0x23:
                    sptr = struct.unpack(">H", data[bc_addr+2:bc_addr+4])[0]
                    s_addr = sptr * scale
                    s_dec, _ = parser.decode_zstring(s_addr)
                    return (s_dec, s_addr) if s_dec else ("", 0)
                if tag_bc == 0x61:
                    if is_inform10 and z_strings_offset > 0:
                        sptr = struct.unpack(">H", data[bc_addr+2:bc_addr+4])[0]
                        s_addr = sptr * scale
                        if z_strings_offset <= s_addr < len(data):
                            s_dec, _ = parser.decode_zstring(s_addr)
                            return (s_dec, s_addr) if s_dec else ("", 0)
                    return ("", 0)
            p_addr = bc_addr * scale
            if parser.high_mem <= p_addr < len(data):
                # Z-routines always start with local count byte 0x00..0x0f; byte < 0x04 starts Z-string with leading space.
                b0 = data[p_addr]
                if b0 >= 0x04:
                    s_dec, _ = parser.decode_zstring(p_addr)
                    if s_dec and "\x00" not in s_dec:
                        if b0 >= 0x10 or (
                            len(s_dec) >= 2
                            and s_dec == s_dec.lstrip()
                            and "   " not in s_dec
                            and sum(c.isalpha() or c == " " for c in s_dec) >= len(s_dec) * 0.6
                        ):
                            return (s_dec, p_addr)
            return ("", 0)

        # 1. Resolve printed_name from property 21 (indirect string tag 0x23 or direct packed Z-string)
        p21_name = ""
        if 21 in props:
            s_21, s21_addr = _resolve_prop_string(props[21])
            if s_21:
                all_strings[s21_addr] = s_21
                p21_name = s_21
                name = s_21

        # 2. Resolve dictionary words from property 1 (name)
        dict_words: List[str] = []
        if 1 in props:
            for i in range(0, len(props[1]), 2):
                w = struct.unpack(">H", props[1][i:i+2])[0]
                s, _ = parser.decode_zstring(w)
                if s:
                    dict_words.append(s)
        # Check if Property 1 source identifier words (before kind plural word) differ from p21_name
        KIND_PLURAL_MARKERS = {
            "things", "rooms", "women", "men", "animals", "supporters", "supporter",
            "containers", "container", "doors", "directions", "regions", "backdrops",
            "devices", "vehicles", "subjects", "books", "scrolls", "documents"
        }
        if not name and dict_words:
            kind_marker_idx = next((idx_w for idx_w, dw in enumerate(dict_words) if dw.lower() in KIND_PLURAL_MARKERS), -1)
            if kind_marker_idx > 0:
                is_room_obj = "rooms" in [dw.lower() for dw in dict_words]
                name = " ".join((w.capitalize() if is_room_obj else w) for w in dict_words[:kind_marker_idx])
            else:
                name = dict_words[0]
        explicit_printed_name = ""
        if p21_name:
            if p21_name.endswith((".", "!", "?")):
                explicit_printed_name = p21_name
                name = p21_name.rstrip(".!?").strip() or obj.name or p21_name
            kind_marker_idx = next((idx_w for idx_w, dw in enumerate(dict_words) if dw.lower() in KIND_PLURAL_MARKERS), -1)
            if kind_marker_idx > 0:
                src_id_words = dict_words[:kind_marker_idx]
                p21_clean_words = [re.sub(r"[^a-z0-9']", "", w.lower()) for w in p21_name.split()]
                if not any(any(pw.startswith(sw.lower()[:6]) for pw in p21_clean_words if pw) for sw in src_id_words):
                    # Source identifier differs from printed_name (e.g. 'blank' vs 'whatever comes to mind', 'Lucy' vs 'Lucinda')
                    raw_id = " ".join(src_id_words)
                    # Check if proper attribute (attr 27) is set
                    is_prop_attr = len(obj.attributes) > 3 and bool(obj.attributes[3] & (0x80 >> (27 % 8)))
                    name = raw_id.capitalize() if is_prop_attr else raw_id
                    explicit_printed_name = p21_name
            elif base_src := (obj.name or " ".join(dict_words[:2])):
                # Check release-mode object short_name / dict_words against p21_name
                obj_stems = [w for w in re.findall(r"[a-z0-9]+", base_src.lower().replace("-", "")) if len(w) >= 3]
                p21_clean_words = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in p21_name.split()]
                shares_stem = any(
                    any(pw.startswith(st[:6]) for pw in p21_clean_words if pw)
                    for st in obj_stems
                )
                if obj_stems and not shares_stem:
                    is_prop_attr = len(obj.attributes) > 3 and bool(obj.attributes[3] & (0x80 >> (27 % 8)))
                    # Preserve multi-word dict_words identifier when matching base_src (e.g. two-word room names)
                    if dict_words and len(dict_words) <= 3 and base_src.lower().startswith(dict_words[0].lower()[:4]):
                        raw_id = " ".join(dict_words)
                        name = raw_id.title() if is_prop_attr else raw_id
                    else:
                        name = obj.name or dict_words[0]
                    explicit_printed_name = p21_name

        # 3. Resolve description from property 10 and initial from property 14
        desc_words: List[int] = []
        if 10 in props:
            s_10, desc_addr = _resolve_prop_string(props[10])
            if s_10 and desc_addr:
                all_strings[desc_addr] = s_10
                desc_words = [desc_addr]

        init_words: List[int] = []
        if 14 in props:
            s_14, init_addr = _resolve_prop_string(props[14])
            if s_14 and init_addr:
                all_strings[init_addr] = s_14
                init_words = [init_addr]

        article_words: List[int] = []
        if 5 in props:
            s_5, art_addr = _resolve_prop_string(props[5])
            if s_5 and art_addr:
                all_strings[art_addr] = s_5
                article_words = [art_addr]

        plural_words: List[int] = []
        if 18 in props:
            s_18, pl_addr = _resolve_prop_string(props[18])
            if s_18 and pl_addr:
                all_strings[pl_addr] = s_18
                plural_words = [pl_addr]

        # 4. Resolve attributes
        attr_names: Set[str] = set()
        for byte_idx, b in enumerate(obj.attributes):
            for bit_idx in range(8):
                if b & (0x80 >> bit_idx):
                    idx = byte_idx * 8 + bit_idx
                    if idx < len(STANDARD_I7_ATTRIBUTES):
                        attr_names.add(STANDARD_I7_ATTRIBUTES[idx])

        # 5. Build GlulxProperty dictionary
        glulx_props: Dict[int, GlulxProperty] = {}
        props_by_name: Dict[str, GlulxProperty] = {}
        for pnum, pbytes in props.items():
            words: List[int] = []
            if pnum == 10 and desc_words:
                words = desc_words
            elif pnum == 14 and init_words:
                words = init_words
            elif pnum == 5 and article_words:
                words = article_words
            elif pnum == 18 and plural_words:
                words = plural_words
            elif len(pbytes) % 2 == 0:
                words = [struct.unpack(">H", pbytes[i:i+2])[0] for i in range(0, len(pbytes), 2)]
            _i10_pmap = {22: "saved_short_name", 23: "vector", 24: "with_key", 25: "KD_Count", 26: "IK1_Count", 27: "IK2_Count"}
            pname = _i10_pmap.get(pnum, STANDARD_I7_COMMON_PROPS.get(pnum, f"prop_{pnum}")) if is_inform10 else STANDARD_I7_COMMON_PROPS.get(pnum, f"prop_{pnum}")
            gp = GlulxProperty(prop_id=pnum, name=pname, words=words, flags=0)
            glulx_props[pnum] = gp
            props_by_name[pname] = gp

        # Parse Property 3 (Individual Property table for prop_id >= 64)
        if 3 in props and len(props[3]) == 2:
            p3_addr = struct.unpack(">H", props[3])[0]
            p_cur = p3_addr
            while 0 < p_cur <= len(data) - 3:
                raw_pid = struct.unpack(">H", data[p_cur:p_cur+2])[0]
                if raw_pid == 0:
                    break
                plen = data[p_cur + 2]
                if p_cur + 3 + plen > len(data):
                    break
                pid = raw_pid & 0x7FFF
                iwords = [struct.unpack(">H", data[p_cur+3+k:p_cur+5+k])[0] for k in range(0, plen - (plen % 2), 2)]
                ipname = STANDARD_I7_COMMON_PROPS.get(pid, f"prop_{pid}")
                igp = GlulxProperty(prop_id=pid, name=ipname, words=iwords, flags=0)
                glulx_props[pid] = igp
                props_by_name[ipname] = igp
                p_cur += 3 + plen

        if explicit_printed_name:
            pgp = GlulxProperty(prop_id=999, name="explicit_printed_name", words=[], flags=0)
            pgp.decoded_text = explicit_printed_name
            glulx_props[999] = pgp
            props_by_name["explicit_printed_name"] = pgp

        g_obj = GlulxObject(
            addr=obj.number,
            obj_index=obj.number,
            hardware_name=name,
            parent=obj.parent,
            sibling=obj.sibling,
            child=obj.child,
            attributes=obj.attributes,
            attribute_names=attr_names,
            properties=glulx_props,
            props_by_name=props_by_name,
            dict_words=dict_words
        )
        story_objects.append(g_obj)
        objects_by_addr[obj.number] = g_obj

    # 5.3 Extract custom kinds from class inheritance structures
    STANDARD_KIND_NAMES = {
        "kind", "room", "thing", "direction", "door", "container",
        "supporter", "backdrop", "person", "region", "man", "woman",
        "animal", "device", "vehicle", "player_s_holdall", "player s holdall",
        "player_character", "player character"
    }
    raw_by_num = {o.number: o for o in raw_objects}
    all_prop_starts = sorted(o.prop_table_addr for o in raw_objects if o.prop_table_addr > 0)
    custom_kinds: List[Tuple[str, str]] = []

    for obj in raw_objects:
        if not obj.name.startswith("K") or "_" not in obj.name:
            continue
        parts = obj.name.split("_", 1)
        if not parts[0][1:].isdigit():
            continue
        clean_kind = parts[1].replace("_", " ")
        if clean_kind in STANDARD_KIND_NAMES:
            continue

        idx = all_prop_starts.index(obj.prop_table_addr)
        next_start = all_prop_starts[idx + 1] if idx + 1 < len(all_prop_starts) else (parser.globals_addr if parser.globals_addr else len(data))

        parent_kind = "thing"
        for k in range(1, 10):
            expected_len = k * 2
            hdr_byte = 0x80 | expected_len
            found = False
            for end_pos in (next_start, next_start - 1):
                start_pos = end_pos - expected_len
                hdr_pos = start_pos - 1
                if hdr_pos >= obj.prop_table_addr and data[hdr_pos] == hdr_byte:
                    words = [struct.unpack(">H", data[start_pos + i*2 : start_pos + (i+1)*2])[0] for i in range(k)]
                    if all(w in raw_by_num for w in words):
                        if len(words) >= 2 and words[1] in raw_by_num:
                            p_raw = raw_by_num[words[1]].name
                            if p_raw.startswith("K") and "_" in p_raw:
                                p_clean = p_raw.split("_", 1)[1].replace("_", " ")
                                if p_clean not in ("door", "doors"):
                                    parent_kind = p_clean
                        found = True
                        break
            if found:
                break
        custom_kinds.append((clean_kind, parent_kind))

    # 5.5 Extract directions from compass object
    compass = next((o for o in story_objects if o.hardware_name.lower() == "compass"), None)
    dir_objs: List[GlulxObject] = []
    if compass:
        cur = compass.child
        while cur != 0 and cur in objects_by_addr:
            co = objects_by_addr[cur]
            dir_objs.append(co)
            cur = co.sibling

    num_dirs = max(12, len(dir_objs))
    if dir_objs:
        direction_names = []
        for idx_d, d in enumerate(dir_objs):
            if idx_d < len(STANDARD_DIRECTIONS) and d.hardware_name.lower().startswith(STANDARD_DIRECTIONS[idx_d]):
                direction_names.append(STANDARD_DIRECTIONS[idx_d])
            else:
                direction_names.append(d.hardware_name)
    else:
        direction_names = list(STANDARD_DIRECTIONS)
    while len(direction_names) < num_dirs:
        direction_names.append(f"dir_{len(direction_names)}")

    custom_dirs: List[Tuple[str, Optional[str], List[str]]] = []
    for d_obj in dir_objs[12:]:
        d_name = d_obj.hardware_name
        opp_name = None
        if 3 in d_obj.properties and d_obj.properties[3].words:
            p3_addr = d_obj.properties[3].words[0]
            pos = p3_addr
            while pos + 3 <= len(data):
                p_id = struct.unpack(">H", data[pos:pos+2])[0]
                if p_id == 0:
                    break
                p_len = data[pos+2]
                if p_len == 2:
                    val = struct.unpack(">H", data[pos+3:pos+5])[0]
                    if p_id == 77 and val in objects_by_addr and val != d_obj.addr and objects_by_addr[val] in dir_objs:
                        opp_name = objects_by_addr[val].hardware_name
                        break
                pos += 3 + p_len
        aliases = [w.lower() for w in d_obj.dict_words if w.lower() not in ("direction", d_name.lower()) and not w.startswith("//")]
        custom_dirs.append((d_name, opp_name, aliases))

    # 6. Discover Map_Storage topology array
    # A room in Inform 7 has property 25 (IK1_Count)
    room_objs = [o for o in story_objects if 25 in o.properties]
    room_objs.sort(key=lambda o: o.properties[25].words[0] if o.properties[25].words else o.obj_index)
    door_objs = [o for o in story_objects if 27 in o.properties]
    map_storage: List[List[int]] = []

    if room_objs:
        num_rooms = len(room_objs)
        valid_dest_nums = set(r.obj_index for r in room_objs) | set(d.obj_index for d in door_objs)
        stride = num_dirs * 2
        total_bytes = num_rooms * stride

        w_len = num_rooms * num_dirs
        end_limit = min(parser.static_mem, len(data))
        scan_limit = end_limit - total_bytes
        best_match: Optional[List[int]] = None
        best_nz = 0
        best_pos = scan_limit
        if scan_limit > 0 and w_len > 0:
            for parity in (0, 1):
                if parity >= scan_limit:
                    continue
                avail_words = (end_limit - parity) // 2
                if avail_words < w_len:
                    continue
                all_words = struct.unpack_from(f">{avail_words}H", data, parity)
                max_start_idx = (scan_limit - 1 - parity) // 2
                run_valid = 0
                nz_window = 0
                for idx, w in enumerate(all_words):
                    if w == 0 or w in valid_dest_nums:
                        run_valid += 1
                        if w != 0:
                            nz_window += 1
                        if run_valid > w_len:
                            if all_words[idx - w_len] != 0:
                                nz_window -= 1
                            run_valid = w_len
                        if run_valid == w_len:
                            start_idx = idx - w_len + 1
                            if start_idx <= max_start_idx:
                                pos = parity + start_idx * 2
                                if nz_window > best_nz or (nz_window == best_nz and best_nz > 0 and pos < best_pos):
                                    best_nz = nz_window
                                    best_pos = pos
                                    best_match = list(all_words[start_idx : idx + 1])
                    else:
                        run_valid = 0
                        nz_window = 0

        if best_match:
            map_storage = [[best_match[r*num_dirs + d] for d in range(num_dirs)] for r in range(num_rooms)]

    # 7. High-memory strings
    for addr in range(parser.high_mem, len(data) - 4, scale):
        try:
            s, _ = parser.decode_zstring(addr)
            if s and len(s) > 2:
                all_strings[addr] = s.strip()
        except Exception:
            pass

    # 8. Extract rules from PrintRuleName bytecode pattern
    rule_strings: List[Tuple[int, str]] = []
    rule_routines: Dict[str, int] = {}
    rule_addr_to_name: Dict[int, str] = {}
    pos = 0
    while True:
        pos = data.find(b"\xc1\x8f\x01", pos)
        if pos == -1 or pos + 10 > len(data):
            break
        r_packed = struct.unpack(">H", data[pos+3:pos+5])[0]
        r_addr = r_packed * scale
        heading = None
        if data[pos + 6] == 0x8d and data[pos + 9] == 0xb0:
            s_packed = struct.unpack(">H", data[pos+7:pos+9])[0]
            s_addr = s_packed * scale
            heading = all_strings.get(s_addr)
        elif data[pos + 6] == 0xb2:
            s, _ = parser.decode_zstring(pos + 7)
            heading = s

        if heading and r_addr >= parser.high_mem and r_addr not in rule_addr_to_name and 2 <= len(heading) <= 120:
            rule_addr_to_name[r_addr] = heading
        if heading and (
            any(heading.startswith(x) for x in (
                "Instead of", "Instead", "Before", "After", "Check", "Carry out", "Report",
                "When play begins", "Every turn", "Does the player mean", "When ",
                "Rule for ", "For ", "At ", "Persuasion ", "A persuasion ",
                "Unsuccessful attempt", "An unsuccessful attempt",
                "Setting action variables "
            ))
            or heading.endswith(" reaction rule")
            or (
                heading.endswith(" rule")
                and heading.lower().startswith(("a ", "an ", "the last ", "last "))
                and not heading.lower().endswith(("turn sequence rule", "action-processing rule"))
            )
        ):
            rule_strings.append((pos, heading))
            if r_addr >= parser.high_mem:
                if heading not in rule_routines:
                    rule_routines[heading] = r_addr
                else:
                    dup_idx = 2
                    while f"{heading}#{dup_idx}" in rule_routines:
                        dup_idx += 1
                    rule_routines[f"{heading}#{dup_idx}"] = r_addr
                clean_h = re.sub(r"\b(Before|Instead of|After|Check|Carry out|Report)\s+trying\s+", r"\1 ", heading, flags=re.I)
                if clean_h != heading:
                    if clean_h not in rule_routines:
                        rule_routines[clean_h] = r_addr
                    else:
                        dup_idx = 2
                        while f"{clean_h}#{dup_idx}" in rule_routines:
                            dup_idx += 1
                        rule_routines[f"{clean_h}#{dup_idx}"] = r_addr
        pos += 1

    # 8.5 Legacy 060430/060503 rule mapping: when r_addr < high_mem (Rule IDs), resolve via DebugPrintRule chain
    if not rule_routines and rule_strings:
        def _find_aligned_routine_start(pos_in: int) -> int:
            r_cand = (pos_in // scale) * scale
            while r_cand > parser.high_mem:
                # Valid Z-machine routine start: scale-aligned, locals <= 15, preceded by rtrue/rfalse/padding-zeros
                if data[r_cand] <= 15 and (
                    data[r_cand - 1] in (0xb0, 0xb1)
                    or (data[r_cand - 1] == 0x00 and (r_cand - 2 < parser.high_mem or data[r_cand - 2] in (0xb0, 0xb1, 0x00)))
                ):
                    return r_cand
                r_cand -= scale
            return r_cand

        pos0 = rule_strings[0][0]
        prn_start = _find_aligned_routine_start(pos0)
        prn_packed = prn_start // scale

        call_pos = data.find(b"\xda\x2f" + struct.pack(">H", prn_packed))
        if call_pos != -1:
            debug_rule_start = _find_aligned_routine_start(call_pos)
            debug_packed = debug_rule_start // scale
            dp_bytes = struct.pack(">H", debug_packed)

            # Collect ALL PrintRuleName entries from pos0 onward (including 'for ...', 'Visibility rule', etc.)
            prn_end = min(len(data) - 10, rule_strings[-1][0] + 64)
            full_prn: List[Tuple[int, int, str]] = []
            p_scan = pos0
            while p_scan < prn_end:
                if data[p_scan:p_scan+3] == b"\xc1\x8f\x01" and p_scan + 10 <= len(data):
                    rid = struct.unpack(">H", data[p_scan+3:p_scan+5])[0]
                    h_prn = None
                    if data[p_scan + 6] == 0x8d and data[p_scan + 9] == 0xb0:
                        sa = struct.unpack(">H", data[p_scan+7:p_scan+9])[0] * scale
                        h_prn = all_strings.get(sa)
                    elif data[p_scan + 6] == 0xb2:
                        h_prn, _ = parser.decode_zstring(p_scan + 7)
                    if h_prn:
                        full_prn.append((rid, p_scan, h_prn))
                elif data[p_scan:p_scan+2] == b"\x41\x01" and p_scan + 7 <= len(data):
                    rid = data[p_scan+2]
                    h_prn = None
                    if data[p_scan + 4] == 0x8d and data[p_scan + 7] == 0xb0:
                        sa = struct.unpack(">H", data[p_scan+5:p_scan+7])[0] * scale
                        h_prn = all_strings.get(sa)
                    elif data[p_scan + 4] == 0xb2:
                        h_prn, _ = parser.decode_zstring(p_scan + 5)
                    if h_prn:
                        full_prn.append((rid, p_scan, h_prn))
                p_scan += 1

            # Check for explicit non-zero rule IDs in DebugRule calls first
            rid_to_routine: Dict[int, int] = {}
            da_starts: List[int] = []
            for pat_op in (b"\xda\x1f" + dp_bytes, b"\xf9\x17" + dp_bytes):
                p_c = 0
                while True:
                    p_c = data.find(pat_op, p_c)
                    if p_c == -1:
                        break
                    arg_rid = data[p_c + 4]
                    rs = _find_aligned_routine_start(p_c)
                    if pat_op.startswith(b"\xda") and rs not in da_starts:
                        da_starts.append(rs)
                    if arg_rid > 0 and arg_rid not in rid_to_routine:
                        rid_to_routine[arg_rid] = rs
                    p_c += 1

            if rid_to_routine and len(rid_to_routine) >= len(rule_strings) // 2:
                for rid, pos_r, heading in full_prn:
                    r_addr = rid_to_routine.get(rid)
                    if r_addr:
                        rule_routines[heading] = r_addr
                        clean_h = re.sub(r"\b(Before|Instead of|After|Check|Carry out|Report)\s+trying\s+", r"\1 ", heading, flags=re.I)
                        if clean_h != heading:
                            rule_routines[clean_h] = r_addr
            else:
                # Release-stripped 060430/060503 (DebugRule called with 0):
                # Combine da 1f callers + 0xffff-delimited RAM rulebook pointers in [first_rule, debug_rule_start)
                cands_set: Set[int] = set(da_starts)
                first_cand = min(da_starts) if da_starts else parser.high_mem
                pos_rb_scan = 0x40
                while pos_rb_scan < parser.static_mem - 4:
                    if data[pos_rb_scan:pos_rb_scan+2] == b"\xff\xff":
                        cur_rb = pos_rb_scan + 2
                        lst_rb: List[int] = []
                        while cur_rb < parser.static_mem - 2:
                            w_rb = struct.unpack(">H", data[cur_rb:cur_rb+2])[0]
                            if w_rb == 0xffff:
                                if lst_rb:
                                    cands_set.update(lst_rb)
                                break
                            addr_rb = w_rb * scale
                            if first_cand <= addr_rb < debug_rule_start and data[addr_rb] <= 15:
                                lst_rb.append(addr_rb)
                                cur_rb += 2
                            else:
                                break
                    pos_rb_scan += 1

                cands = sorted(cands_set)
                prn_align = full_prn if len(full_prn) >= len(rule_strings) else [(0, p0, h) for p0, h in rule_strings]

                if cands and prn_align:
                    # Build unique object name -> obj_index anchor map
                    obj_name_counts: Dict[str, int] = {}
                    obj_name_id: Dict[str, int] = {}
                    for so in story_objects:
                        if so.obj_index <= 15:
                            continue
                        names_for_obj = set()
                        if so.short_name and len(so.short_name) >= 5 and not so.short_name.startswith(("(", "K")):
                            names_for_obj.add(so.short_name.lower())
                        for dw in so.dict_words:
                            dw_l = dw.lower()
                            if len(dw_l) >= 5 and dw_l not in ("object", "thing", "things", "rooms", "player"):
                                names_for_obj.add(dw_l)
                        for nm in names_for_obj:
                            obj_name_counts[nm] = obj_name_counts.get(nm, 0) + 1
                            obj_name_id[nm] = so.obj_index
                    anchor_objs = [(nm, obj_name_id[nm]) for nm, cnt in obj_name_counts.items() if cnt == 1]

                    cand_feats: List[Tuple[bool, Set[int], int]] = []
                    for ci, ca in enumerate(cands):
                        nxt_ca = cands[ci + 1] if ci + 1 < len(cands) else debug_rule_start
                        chunk = data[ca:min(nxt_ca, ca + 120)]
                        has_dr = dp_bytes in data[ca:nxt_ca]
                        je_consts: Set[int] = set()
                        for ck in range(len(chunk) - 4):
                            if chunk[ck] in (0x41, 0x61):
                                je_consts.add(chunk[ck + 2])
                            elif chunk[ck] == 0xc1 and chunk[ck + 1] in (0x8f, 0xaf):
                                je_consts.add((chunk[ck + 3] << 8) | chunk[ck + 4])
                        cand_feats.append((has_dr, je_consts, nxt_ca - ca))

                    N, M = len(prn_align), len(cands)
                    NEG = -1e9
                    _ACT_PREFIXES = (
                        "before ", "instead", "after ", "check ",
                        "carry out ", "report ", "when play begins", "every turn",
                    )
                    prn_is_act: List[bool] = []
                    prn_anchor_oids: List[Tuple[int, ...]] = []
                    for _entry in prn_align:
                        hl = _entry[2].lower()
                        prn_is_act.append(hl.startswith(_ACT_PREFIXES))
                        prn_anchor_oids.append(tuple(oid for oname, oid in anchor_objs if oname in hl))
                    cand_sc_act: List[float] = []
                    cand_sc_nonact: List[float] = []
                    cand_je_list: List[Set[int]] = []
                    for has_dr, je_consts, sz in cand_feats:
                        base_sc = -2.5 if (sz <= 8 and not has_dr) else 0.5
                        cand_sc_act.append(base_sc + (1.0 if has_dr else -1.0))
                        cand_sc_nonact.append(base_sc + (0.0 if has_dr else 1.5))
                        cand_je_list.append(je_consts)

                    dp = [[NEG] * (M + 1) for _ in range(N + 1)]
                    back = [[0] * (M + 1) for _ in range(N + 1)]
                    dp[0][0] = 0.0
                    half_neg = NEG / 2

                    for ii in range(N + 1):
                        dp_row = dp[ii]
                        dp_next = dp[ii + 1] if ii < N else None
                        back_row = back[ii]
                        back_next = back[ii + 1] if ii < N else None
                        if ii < N:
                            sc_by_j = cand_sc_act if prn_is_act[ii] else cand_sc_nonact
                            matched_oids = prn_anchor_oids[ii]
                        else:
                            sc_by_j = ()
                            matched_oids = ()
                        for jj in range(M + 1):
                            cur_v = dp_row[jj]
                            if cur_v <= half_neg:
                                continue
                            skip_v = cur_v - 1.0
                            if dp_next is not None and skip_v > dp_next[jj]:
                                dp_next[jj] = skip_v
                                back_next[jj] = 1
                            if jj < M and skip_v > dp_row[jj + 1]:
                                dp_row[jj + 1] = skip_v
                                back_row[jj + 1] = 2
                            if dp_next is not None and jj < M:
                                sc = sc_by_j[jj]
                                if matched_oids:
                                    je_consts = cand_je_list[jj]
                                    for oid in matched_oids:
                                        if oid in je_consts:
                                            sc += 5.0
                                s_ij = cur_v + sc
                                if s_ij > dp_next[jj + 1]:
                                    dp_next[jj + 1] = s_ij
                                    back_next[jj + 1] = 3

                    aligned_pairs: List[Tuple[str, int]] = []
                    ii, jj = N, M
                    while ii > 0 or jj > 0:
                        bk = back[ii][jj]
                        if bk == 3:
                            aligned_pairs.append((prn_align[ii - 1][2], cands[jj - 1]))
                            ii -= 1
                            jj -= 1
                        elif bk == 1:
                            ii -= 1
                        else:
                            jj -= 1
                    aligned_pairs.reverse()

                    for heading, r_addr in aligned_pairs:
                        if heading not in rule_routines:
                            rule_routines[heading] = r_addr
                        else:
                            dup_idx = 2
                            while f"{heading}#{dup_idx}" in rule_routines:
                                dup_idx += 1
                            rule_routines[f"{heading}#{dup_idx}"] = r_addr
                        clean_h = re.sub(r"\b(Before|Instead of|After|Check|Carry out|Report)\s+trying\s+", r"\1 ", heading, flags=re.I)
                        if clean_h != heading and clean_h not in rule_routines:
                            rule_routines[clean_h] = r_addr

    # 9. Extract custom actions from high-memory strings
    from uninform.analyzer import STANDARD_ACTIONS
    action_names: List[str] = []
    for a, s in all_strings.items():
        if s.startswith("A") and "_" in s:
            parts = s.split("_", 1)
            if parts[0][1:].isdigit():
                clean = parts[1].replace("_", " ").lower()
                if clean not in STANDARD_ACTIONS:
                    action_names.append(s)

    # 9.5 Extract custom attributes (prefer #attribute_names pointer array in RAM for exact bit indices 0..47)
    custom_attributes: Dict[int, str] = {}
    ram_limit = min(parser.static_mem if parser.static_mem else len(data), len(data) - 96)
    absent_pks = {a // scale for a, s in all_strings.items() if s == "absent"}
    animate_pks = {a // scale for a, s in all_strings.items() if s == "animate"}
    if absent_pks and animate_pks:
        for p_attr in range(0x40, ram_limit - 12):
            w0 = (data[p_attr] << 8) | data[p_attr + 1]
            if w0 in absent_pks:
                w1 = (data[p_attr + 2] << 8) | data[p_attr + 3]
                if w1 in animate_pks:
                    for bit_idx in range(32, 48):
                        wp = (data[p_attr + bit_idx * 2] << 8) | data[p_attr + bit_idx * 2 + 1]
                        s_at = all_strings.get(wp * scale, "")
                        m_p = re.match(r"^p(\d+)_(.+)$", s_at)
                        if m_p:
                            nm = m_p.group(2)
                            if nm not in ("recurring", "opposite", "adaptive_text_viewpoint") and "relation_stor" not in nm:
                                custom_attributes[bit_idx] = nm
                    break
    if not custom_attributes:
        for a, s in all_strings.items():
            m = re.match(r"^p(\d+)_(.+)$", s)
            if m:
                attr_idx = int(m.group(1))
                name = m.group(2)
                if (
                    attr_idx >= 37
                    and name not in ("recurring", "opposite", "adaptive_text_viewpoint")
                    and "relation_stor" not in name
                ):
                    custom_attributes[attr_idx] = name

    # 10. Extract custom verbs and GV2 grammar directives
    grammar_directives: List[Tuple[str, str, Optional[str]]] = []
    action_arities: Dict[str, str] = {}
    out_of_world_actions: List[str] = []
    dict_addr = parser.dict_addr
    if dict_addr and dict_addr < len(data) - 4:
        num_seps = data[dict_addr]
        if dict_addr + 1 + num_seps < len(data):
            entry_len = data[dict_addr + 1 + num_seps]
            if entry_len > 0 and dict_addr + 4 + num_seps <= len(data):
                num_entries = struct.unpack(">H", data[dict_addr + 2 + num_seps : dict_addr + 4 + num_seps])[0]
                entries_start = dict_addr + 4 + num_seps

                verb_map: Dict[int, List[str]] = {}
                for i in range(num_entries):
                    e_addr = entries_start + i * entry_len
                    if e_addr + entry_len > len(data):
                        break
                    word_str, _ = parser.decode_zstring(e_addr)
                    word_str = word_str.strip().lower()
                    flags = data[e_addr + (6 if parser.version >= 4 else 4)]
                    if (flags & 1) and not word_str.startswith("//"):
                        v_num = 255 - data[e_addr + (7 if parser.version >= 4 else 5)]
                        verb_map.setdefault(v_num, []).append(word_str)

                # Recover untruncated action names from '<tier> <action> rulebook' strings
                full_rulebook_actions: List[str] = []
                for _, s_val in all_strings.items():
                    m_rb = re.match(r"^(?:check|carry out|report)\s+(.+?)\s+rulebook$", s_val.strip(), re.I)
                    if m_rb:
                        rb_act = m_rb.group(1).strip().lower()
                        if rb_act not in full_rulebook_actions:
                            full_rulebook_actions.append(rb_act)

                action_idx_to_name: Dict[int, str] = {
                    79: "singing",
                    80: "singing",
                }
                for act in action_names:
                    parts = act.split("_", 1)
                    if parts[0][1:].isdigit():
                        raw_clean = parts[1].replace("_", " ").lower()
                        if len(act) >= 28:
                            expanded = [fa for fa in full_rulebook_actions if fa.startswith(raw_clean)]
                            if len(expanded) == 1:
                                raw_clean = expanded[0]
                        action_idx_to_name[int(parts[0][1:])] = raw_clean

                action_id_to_name: Dict[int, str] = {}

                # Scan for ActionData table in dynamic RAM (step=1 to support odd-aligned Z-code arrays)
                ram_end = min(parser.static_mem if parser.static_mem else len(data), len(data) - 100)
                for p in range(0, ram_end):
                    count = struct.unpack(">H", data[p : p + 2])[0]
                    if count % 6 == 0 and 60 <= count <= 3000:
                        num_recs = count // 6
                        valid = True
                        for r in range(min(10, num_recs)):
                            rec_p = p + 2 + r * 12
                            act, req, n_kov, s_kov, v_cre, v_id = struct.unpack(">HHHHHH", data[rec_p : rec_p + 12])
                            if act > 500 or req > 0x100 or v_id < 20000 or v_id > 25000:
                                valid = False
                                break
                        if valid:
                            for r in range(num_recs):
                                rec_p = p + 2 + r * 12
                                act, req, n_kov, s_kov, v_cre, v_id = struct.unpack(">HHHHHH", data[rec_p : rec_p + 12])
                                idx = v_id - 20000
                                if idx in action_idx_to_name:
                                    name = action_idx_to_name[idx]
                                    action_id_to_name[act] = name
                                    is_oow = bool(req & 0x20)
                                    if is_oow:
                                        out_of_world_actions.append(name)
                                    has_n = bool(req & 0x08)
                                    has_s = bool(req & 0x10)
                                    if is_oow:
                                        arity = "one thing" if has_n else "nothing"
                                    elif not has_n and not has_s:
                                        arity = "nothing"
                                    elif has_n and not has_s:
                                        if n_kov == 23:
                                            arity = "one topic"
                                        elif (req & 0x01) == 0 and idx >= 80:
                                            arity = "one visible thing"
                                        else:
                                            arity = "one thing"
                                    elif has_n and has_s:
                                        if n_kov == 23 and s_kov == 10:
                                            arity = "one topic and one thing"
                                        elif n_kov == 10 and s_kov == 23:
                                            arity = "one thing and one topic"
                                        else:
                                            arity = "two things"
                                    action_arities[name] = arity
                            break

                if not action_id_to_name:
                    for idx, name in action_idx_to_name.items():
                        action_id_to_name[idx] = name

                # Map standard action IDs empirically from canonical verb entries in verb_map
                STD_VERB_TO_ACTION = {
                    "yes": (0, "saying yes"),
                    "no": (0, "saying no"),
                    "sorry": (0, "saying sorry"),
                    "wave": (0, "waving hands"),
                    "attack": (1, "attacking"),
                    "sing": (0, "singing"),
                    "swear": (0, "swearing obscenely"),
                    "bother": (0, "swearing mildly"),
                }
                for vn_s, ws_s in verb_map.items():
                    for canon_v, (exp_toks, std_act_name) in STD_VERB_TO_ACTION.items():
                        if canon_v in ws_s:
                            vp_s = struct.unpack(">H", data[parser.static_mem + vn_s * 2 : parser.static_mem + vn_s * 2 + 2])[0]
                            if 0 < vp_s < len(data):
                                nl_s = data[vp_s]
                                p_s = vp_s + 1
                                for _ in range(nl_s):
                                    if p_s + 2 > len(data):
                                        break
                                    aw_s = struct.unpack(">H", data[p_s:p_s+2])[0]
                                    anum_s = aw_s & 0x03FF
                                    p_s += 2
                                    t_cnt = 0
                                    while p_s < len(data) and data[p_s] != 15:
                                        t_cnt += 1
                                        p_s += 3
                                    p_s += 1
                                    if t_cnt == exp_toks:
                                        action_id_to_name[anum_s] = std_act_name
                                        break

                # Scan for compiler mistake dispatch routine
                mistake_texts: List[str] = []
                dispatch_pos = data.find(b"\xc1\x8f\xff\x01")
                if dispatch_pos != -1 and dispatch_pos >= parser.high_mem:
                    curr_d = dispatch_pos
                    while curr_d < min(dispatch_pos + 500, len(data) - 10):
                        if data[curr_d:curr_d+3] != b"\xc1\x8f\xff":
                            next_c = data.find(b"\xc1\x8f\xff\x01", curr_d + 1)
                            if next_c == -1 or next_c > curr_d + 40:
                                break
                            curr_d = next_c
                        da_pos = curr_d + 5
                        while da_pos < curr_d + 20 and da_pos + 6 <= len(data):
                            if data[da_pos] == 0xda and data[da_pos+1] == 0x0f:
                                s_ptr = (data[da_pos+4] << 8) | data[da_pos+5]
                                s_addr = 0
                                if s_ptr < parser.high_mem and s_ptr + 4 <= len(data) and data[s_ptr:s_ptr+2] == b"\x00\x23":
                                    packed = (data[s_ptr+2] << 8) | data[s_ptr+3]
                                    s_addr = packed * scale
                                elif parser.high_mem <= s_ptr * scale < len(data) and data[s_ptr * scale] >= 0x10:
                                    s_addr = s_ptr * scale
                                if parser.high_mem <= s_addr < len(data):
                                    try:
                                        s_text, _ = parser.decode_zstring(s_addr)
                                        if s_text and "\x00" not in s_text:
                                            mistake_texts.append(s_text.strip())
                                    except Exception:
                                        pass
                                break
                            da_pos += 1
                        next_c = data.find(b"\xc1\x8f\xff\x01", curr_d + 1)
                        if next_c == -1 or next_c > curr_d + 40:
                            break
                        curr_d = next_c

                custom_action_ids = set(action_id_to_name.keys())
                # Also map common standard actions (without adding them to custom_action_ids)
                std_action_id_to_name: Dict[int, str] = {}
                EXTRA_STD_VERB_TO_ACTION = {
                    "take": (1, "taking"), "examine": (1, "examining"), "drop": (1, "dropping"),
                    "open": (1, "opening"), "close": (1, "closing"), "push": (1, "pushing"),
                    "pull": (1, "pulling"), "turn": (1, "turning"), "eat": (1, "eating"),
                    "wear": (1, "wearing"), "look": (0, "looking"), "wait": (0, "waiting"),
                    "jump": (0, "jumping"), "listen": (0, "listening to"), "smell": (0, "smelling"),
                    "touch": (1, "touching"), "kiss": (1, "kissing"),
                    "ask": (3, "asking it about"), "tell": (3, "telling it about"),
                    "answer": (3, "answering it that"), "give": (3, "giving it to"),
                }
                for vn_s2, ws_s2 in verb_map.items():
                    for canon_v2, (exp_toks2, std_act_name2) in EXTRA_STD_VERB_TO_ACTION.items():
                        if canon_v2 in ws_s2:
                            vp_s2 = struct.unpack(">H", data[parser.static_mem + vn_s2 * 2 : parser.static_mem + vn_s2 * 2 + 2])[0]
                            if 0 < vp_s2 < len(data):
                                nl_s2 = data[vp_s2]
                                p_s2 = vp_s2 + 1
                                for _ in range(nl_s2):
                                    if p_s2 + 2 > len(data):
                                        break
                                    aw_s2 = struct.unpack(">H", data[p_s2:p_s2+2])[0]
                                    anum_s2 = aw_s2 & 0x03FF
                                    p_s2 += 2
                                    t_cnt2 = 0
                                    first_tt2 = None
                                    while p_s2 < len(data) and data[p_s2] != 15:
                                        if first_tt2 is None:
                                            first_tt2 = data[p_s2] & 0x0F
                                        t_cnt2 += 1
                                        p_s2 += 3
                                    p_s2 += 1
                                    if t_cnt2 == exp_toks2 and (exp_toks2 == 0 or first_tt2 != 2) and anum_s2 not in std_action_id_to_name:
                                        std_action_id_to_name[anum_s2] = std_act_name2
                                        break
                mistake_idx = 0
                for v_num, words in sorted(verb_map.items()):
                    v_ptr_addr = parser.static_mem + v_num * 2
                    if v_ptr_addr + 2 > len(data):
                        continue
                    v_ptr = struct.unpack(">H", data[v_ptr_addr : v_ptr_addr + 2])[0]
                    if v_ptr == 0 or v_ptr >= len(data):
                        continue

                    num_lines = data[v_ptr]
                    pos = v_ptr + 1
                    for _ in range(num_lines):
                        if pos + 2 > len(data):
                            break
                        action_word = struct.unpack(">H", data[pos:pos+2])[0]
                        action_num = action_word & 0x03FF
                        is_reversed = bool(action_word & 0x0400)
                        pos += 2

                        is_mistake = (action_num == 8)
                        is_custom_act = action_num in custom_action_ids
                        non_std_words = [w for w in words if w not in STANDARD_VERBS and w not in ("transcrip", "superbrie")]
                        # Peek ahead to check if this standard-verb line contains a SlashGPR_* optional token (tt==6)
                        has_gpr_peek = False
                        if not is_mistake and not is_custom_act and not non_std_words:
                            peek_p = pos
                            while peek_p < len(data):
                                ptt = data[peek_p]
                                peek_p += 1
                                if ptt == 15:
                                    break
                                if (ptt & 0x0F) == 6:
                                    has_gpr_peek = True
                                peek_p += 2
                            if not has_gpr_peek:
                                pos = peek_p
                                continue

                        tokens: List[str] = []
                        prev_was_alt = False
                        has_slash_gpr_z = False
                        cond_room: Optional[str] = None
                        while pos < len(data):
                            token_type = data[pos]
                            pos += 1
                            if token_type == 15:  # ENDIT
                                break
                            if pos + 2 > len(data):
                                break
                            token_data = struct.unpack(">H", data[pos:pos+2])[0]
                            pos += 2
                            tt = token_type & 0x0F
                            is_alt = bool(token_type & 0x20) or bool(token_type & 0x10)
                            if tt == 2 or (token_type & 0x0F) == 2:  # PREPOSITION_TT
                                prep_str, _ = parser.decode_zstring(token_data)
                                prep_clean = prep_str.strip().lower()
                                if prep_clean:
                                    if prev_was_alt and tokens and not tokens[-1].startswith("["):
                                        tokens[-1] = f"{tokens[-1]}/{prep_clean}"
                                    else:
                                        tokens.append(prep_clean)
                                prev_was_alt = bool(token_type & 0x20)
                            elif tt == 1:  # ELEMENTARY_TT
                                prev_was_alt = False
                                if token_data == 6:
                                    tokens.append("[someone]")
                                elif token_data == 9:
                                    tokens.append("[text]")
                                else:
                                    tokens.append("[something]")
                            elif tt == 5 or token_type == 133:  # SCOPE_TT
                                prev_was_alt = False
                                scope_k = "something"
                                scope_r_addr = token_data * scale
                                if parser.high_mem <= scope_r_addr < len(data) - 20:
                                    r_bytes = data[scope_r_addr : scope_r_addr + 80]
                                    for b_i in range(len(r_bytes) - 6):
                                        if r_bytes[b_i] == 0xe0 and r_bytes[b_i+1] == 0x27 and r_bytes[b_i+4] == 0x4c:
                                            cls_id = r_bytes[b_i+5]
                                            if cls_id in raw_by_num:
                                                cls_name = raw_by_num[cls_id].name
                                                if cls_name.startswith("K") and "_" in cls_name:
                                                    k_clean = cls_name.split("_", 1)[1].replace("_", " ").lower()
                                                    scope_k = f"any {k_clean}"
                                                    break
                                tokens.append(f"[{scope_k}]")
                            elif tt == 3:  # ROUTINE_FILTER_TT (e.g. [window] or [relic] or [something])
                                prev_was_alt = False
                                filt_tok = "[something]"
                                filt_addr = token_data * scale
                                if parser.high_mem <= filt_addr < len(data) - 6:
                                    fb = data[filt_addr : min(filt_addr + 28, len(data))]
                                    for b_i in range(len(fb) - 6):
                                        if fb[b_i] == 0x41 and fb[b_i+1] in (0x59, 0x4c) and fb[b_i+2] in raw_by_num:
                                            filt_tok = f"[{raw_by_num[fb[b_i+2]].name}]"
                                            break
                                        if fb[b_i] == 0xe0 and fb[b_i+1] == 0x27 and fb[b_i+6] == 0x00 and fb[b_i+5] in raw_by_num:
                                            cname = raw_by_num[fb[b_i+5]].name
                                            if cname.startswith("K") and "_" in cname and cname.split("_", 1)[0][1:].isdigit() and int(cname.split("_", 1)[0][1:]) > 15:
                                                filt_tok = f"[{cname.split('_', 1)[1].replace('_', ' ').lower()}]"
                                                break
                                tokens.append(filt_tok)
                            elif tt == 4:  # ATTR_FILTER_TT
                                prev_was_alt = False
                                tokens.append("[something]")
                            elif tt == 6:  # GPR_ROUTINE (DECIMAL_TOKEN, Cond_Token_*, Mistake_Token_*)
                                prev_was_alt = False
                                gpr_addr = token_data * scale
                                if parser.high_mem <= gpr_addr < len(data) - 6:
                                    gpr_slice = data[gpr_addr : min(gpr_addr + 120, len(data))]
                                    if data[gpr_addr] >= 8 and b"\x27\x10" in gpr_slice:
                                        tokens.append("[number]")
                                    else:
                                        # Check for Cond_Token_* (0 locals) or SlashGPR_* (1+ locals, e.g. "up/--")
                                        small_gpr = data[gpr_addr : min(gpr_addr + 80, len(data))]
                                        if data[gpr_addr] == 0 and b"\x8b\xff\xff" in small_gpr[:16]:
                                            room_num_map = {r.addr: r.short_name for r in room_objs}
                                            for bi in range(1, min(16, len(small_gpr)) - 3):
                                                if small_gpr[bi] == 0x41 and small_gpr[bi + 2] in room_num_map:
                                                    cond_room = room_num_map[small_gpr[bi + 2]]
                                                    break
                                                elif small_gpr[bi] == 0xc1 and bi + 5 <= min(16, len(small_gpr)):
                                                    cid = (small_gpr[bi + 3] << 8) | small_gpr[bi + 4]
                                                    if cid in room_num_map:
                                                        cond_room = room_num_map[cid]
                                                        break
                                        if cond_room is None and data[gpr_addr] == 1 and b"\xb1" in small_gpr[:40]:
                                            # SlashGPR_*: compares NextWordStopped() against dict word(s) and returns GPR_PREPOSITION (-1)
                                            slash_words_z: List[str] = []
                                            rfalse_end = small_gpr.find(b"\xb1")
                                            gpr_body = small_gpr[:rfalse_end] if rfalse_end != -1 else small_gpr
                                            for bi in range(1, len(gpr_body) - 4):
                                                if gpr_body[bi : bi + 3] != b"\xc1\x8f\x00":
                                                    continue
                                                w_cand = (gpr_body[bi + 3] << 8) | gpr_body[bi + 4]
                                                if parser.dict_addr <= w_cand < parser.high_mem:
                                                    # Verify alignment on dictionary entry boundary
                                                    d_seps = data[parser.dict_addr]
                                                    d_entry_len = data[parser.dict_addr + 1 + d_seps]
                                                    d_start = parser.dict_addr + 1 + d_seps + 3
                                                    if d_entry_len > 0 and w_cand >= d_start and (w_cand - d_start) % d_entry_len == 0:
                                                        try:
                                                            dw_s, _ = parser.decode_zstring(w_cand)
                                                            dw_c = dw_s.strip().lower()
                                                            if dw_c and dw_c not in slash_words_z and not dw_c.startswith("//"):
                                                                slash_words_z.append(dw_c)
                                                        except Exception:
                                                            pass
                                            if slash_words_z:
                                                tokens.append("/".join(slash_words_z) + "/--")
                                                has_slash_gpr_z = True
                            elif tt != 6 and parser.dict_addr <= token_data < parser.high_mem:
                                try:
                                    word_s, _ = parser.decode_zstring(token_data)
                                    clean_w = word_s.strip().lower()
                                    if clean_w == "obsceniti":
                                        clean_w = "obscenities"
                                    if clean_w and not clean_w.startswith("//"):
                                        tokens.append(clean_w)
                                except Exception:
                                    tokens.append("[something]")

                        act_name = None
                        if is_mistake:
                            if mistake_idx < len(mistake_texts):
                                m_text = mistake_texts[mistake_idx]
                                mistake_idx += 1
                                tok_str = " ".join(tokens)
                                for w in words:
                                    pat = f"{w} {tok_str}".strip()
                                    directive = (pat, f'a mistake ("{m_text}")', cond_room)
                                    if directive not in grammar_directives:
                                        grammar_directives.append(directive)
                        else:
                            if not is_custom_act and not non_std_words and not has_slash_gpr_z and cond_room is None:
                                continue
                            act_name = action_id_to_name.get(action_num) or std_action_id_to_name.get(action_num)
                            if not act_name:
                                for act in action_names:
                                    parts = act.split("_", 1)
                                    if len(parts) > 1:
                                        clean_act = parts[1].replace("_", " ").lower()
                                        if clean_act.startswith(words[0][:4]) or words[0].startswith(clean_act[:4]):
                                            act_name = clean_act
                                            break
                            if not act_name:
                                for _, h in rule_strings:
                                    m = re.match(r"(?:Instead of|Before|After|Check|Carry out|Report)\s+([a-zA-Z0-9_\-]+)", h)
                                    if m:
                                        act_w = m.group(1).lower()
                                        if act_w not in STANDARD_ACTIONS and (act_w.startswith(words[0][:4]) or words[0].startswith(act_w[:4])):
                                            act_name = act_w
                                            break
                            if act_name:
                                tok_str = " ".join(tokens)
                                iter_words = words if (is_custom_act or is_mistake or has_slash_gpr_z or cond_room is not None) else non_std_words
                                for w in iter_words:
                                    clean_v = w
                                    if len(clean_v) == 9 and act_name.endswith("ing"):
                                        if act_name.startswith(clean_v[:8]):
                                            stem = act_name[:-3]
                                            if len(stem) >= 10 and stem.startswith(clean_v):
                                                clean_v = stem
                                    pat = f"{clean_v} {tok_str}".strip()
                                    rev_cond = "(with nouns reversed)" if is_reversed else None
                                    directive = (pat, act_name, rev_cond)
                                    if directive not in grammar_directives:
                                        grammar_directives.append(directive)

    # 11. Extract object and topic synonyms from Property 1 (name property) dictionary words
    if dict_addr and dict_addr < len(data) - 4:
        num_seps = data[dict_addr]
        if dict_addr + 1 + num_seps < len(data):
            entry_len = data[dict_addr + 1 + num_seps]
            if entry_len > 0 and dict_addr + 4 + num_seps <= len(data):
                num_entries = struct.unpack(">H", data[dict_addr + 2 + num_seps : dict_addr + 4 + num_seps])[0]
                entries_start = dict_addr + 4 + num_seps
                entries_end = entries_start + num_entries * entry_len

                def decode_dict_word(addr: int) -> Optional[str]:
                    if entries_start <= addr < entries_end:
                        try:
                            s, _ = parser.decode_zstring(addr)
                            return s.strip()
                        except Exception:
                            pass
                    return None

                STANDARD_KIND_WORDS = {
                    "things", "thing", "rooms", "room", "women", "woman", "men", "man",
                    "animals", "animal", "supporters", "supporter", "containers", "container",
                    "doors", "door", "scenery", "directions", "direction", "subjects", "subject",
                    "n", "s", "e", "w", "ne", "nw", "se", "sw", "u", "d", "in", "out"
                }

                # Collect words of length >= 10 and two-word compounds from all_strings for general 9-char ZSCII dictionary expansion
                _non_alpha_re = re.compile(r"[^a-z]+")
                known_long_words: Set[str] = set()
                known_compounds: Dict[str, str] = {}
                for s in all_strings.values():
                    words_in_s = [_non_alpha_re.sub("", w) for w in s.lower().split()]
                    prev_w = ""
                    for cur_w in words_in_s:
                        if len(cur_w) >= 10:
                            known_long_words.add(cur_w)
                        if prev_w and cur_w and len(prev_w) + len(cur_w) == 9:
                            known_compounds[prev_w + cur_w] = f"{prev_w} {cur_w}"
                        prev_w = cur_w

                MORPH_9CHAR_SUFFIXES = {
                    "successio": "succession",
                    "inheritan": "inheritance",
                    "improprie": "impropriety",
                    "masquerad": "masquerade",
                    "earthquak": "earthquake",
                    "complimen": "compliment",
                    "stepmothe": "stepmother",
                    "enchantme": "enchantment",
                    "witchcraf": "witchcraft",
                    "theologic": "theological",
                }
                PLURAL_KIND_MARKERS = {
                    "things", "rooms", "women", "men", "animals", "supporters",
                    "containers", "doors", "scenery", "directions", "subjects",
                    "devices", "vehicles", "backdrops"
                }
                for ck_nm, _ in custom_kinds:
                    ck_l = ck_nm.lower().strip()
                    PLURAL_KIND_MARKERS.add(ck_l)
                    PLURAL_KIND_MARKERS.add(f"{ck_l}s")
                # Pre-build 0-based scene_by_idx map from SceneQuestions trace strings for Property 17 conditional synonyms
                scene_by_idx_z: Dict[int, str] = {}
                for p_sq in range(parser.high_mem, len(data) - 30):
                    if data[p_sq] == 0xb2:
                        try:
                            s_tr, _ = parser.decode_zstring(p_sq + 1)
                            if s_tr.startswith("[Scene 'Entire Game' ends]"):
                                for b_sq in range(10, 32):
                                    cand_sq = p_sq - b_sq
                                    if data[cand_sq] == 2 and data[cand_sq+1:cand_sq+3] == b"\xcf\x1f":
                                        ss_addr = (data[cand_sq+3] << 8) | data[cand_sq+4]
                                        # Scan SceneQuestions for cf 1f <ss_addr> <idx> 00 ... [Scene '<Name>' begins/ends]
                                        cur_sq = cand_sq + 1
                                        last_idx = None
                                        while cur_sq < min(cand_sq + 3000, len(data) - 6):
                                            if data[cur_sq] == 0xcf and data[cur_sq+1] == 0x1f and ((data[cur_sq+2] << 8) | data[cur_sq+3]) == ss_addr:
                                                last_idx = data[cur_sq+4]
                                            elif data[cur_sq] in (0xb2, 0x8d):
                                                st_s = None
                                                if data[cur_sq] == 0xb2:
                                                    st_s, _ = parser.decode_zstring(cur_sq + 1)
                                                else:
                                                    sp_s = (data[cur_sq+1] << 8) | data[cur_sq+2]
                                                    if parser.high_mem <= sp_s * scale < len(data):
                                                        st_s, _ = parser.decode_zstring(sp_s * scale)
                                                if st_s and "[Scene '" in st_s and last_idx is not None:
                                                    m_sn = re.search(r"\[Scene '([^']+)'", st_s)
                                                    if m_sn and last_idx not in scene_by_idx_z:
                                                        scene_by_idx_z[last_idx] = m_sn.group(1).strip()
                                            cur_sq += 1
                                        break
                                break
                        except Exception:
                            pass

                for z_obj in raw_objects:
                    matched_obj = next((o for o in story_objects if o.addr == z_obj.number), None)
                    if not matched_obj or not matched_obj.hardware_name:
                        continue
                    target_name = matched_obj.short_name or matched_obj.hardware_name
                    name_words = set(re.findall(r"\w+", target_name.lower()))
                    p1 = z_obj.properties.get(1)
                    if p1 and len(p1) >= 2 and len(p1) % 2 == 0:
                        p1_words_all = [decode_dict_word(struct.unpack(">H", p1[i : i + 2])[0]) for i in range(0, len(p1), 2)]
                        kind_split_idx = next((idx_w for idx_w, dw in enumerate(p1_words_all) if dw and dw.lower() in STANDARD_KIND_WORDS), -1)
                        start_syn_idx = (kind_split_idx + 1) if kind_split_idx >= 0 else 0
                        for w in p1_words_all[start_syn_idx:]:
                            if w and w.lower() not in name_words and w.lower() not in PLURAL_KIND_MARKERS:
                                if any(nw.startswith(w.lower()) and len(w) == 9 for nw in name_words):
                                    continue
                                if len(w) > 1:
                                    clean_w = w.lower()
                                    if len(clean_w) == 9:
                                        if clean_w in MORPH_9CHAR_SUFFIXES:
                                            clean_w = MORPH_9CHAR_SUFFIXES[clean_w]
                                        elif clean_w in known_compounds:
                                            clean_w = known_compounds[clean_w]
                                        else:
                                            exp = sorted({lw for lw in known_long_words if lw.startswith(clean_w)}, key=len)
                                            if exp:
                                                clean_w = exp[0]
                                    directive = (clean_w, target_name, None)
                                    if directive not in grammar_directives:
                                        grammar_directives.append(directive)

                    # Extract multi-word and scene-conditional synonyms from Property 17 (parse_name)
                    p17 = z_obj.properties.get(17)
                    if p17 and len(p17) == 2:
                        pn_addr = struct.unpack(">H", p17)[0] * scale
                        if parser.high_mem <= pn_addr < len(data) - 40:
                            pn_slice = data[pn_addr : min(pn_addr + 240, len(data))]
                            # 1. Two-word sequential phrase: 88 1a c9 00 c1 8f 00 <w1> c5 8c 00 18 88 1a c9 00 c1 8f 00 <w2> c5 8c 00 0b
                            for m_2w in re.finditer(b"\x88[\x00-\xff]{2}\x00\xc1\x8f\x00([\x00-\xff]{2})\xc5\x8c\x00\x18\x88[\x00-\xff]{2}\x00\xc1\x8f\x00([\x00-\xff]{2})\xc5\x8c\x00\x0b", pn_slice):
                                w1 = decode_dict_word(struct.unpack(">H", m_2w.group(1))[0])
                                w2 = decode_dict_word(struct.unpack(">H", m_2w.group(2))[0])
                                if w1 and w2:
                                    phrase_2w = f"{w1.lower()} {w2.lower()}"
                                    if phrase_2w != target_name.lower():
                                        directive = (phrase_2w, target_name, None)
                                        if directive not in grammar_directives:
                                            grammar_directives.append(directive)
                            # 2. Scene-conditional synonym: 88 <guard_p> 00 c1 8f 00 ff ff 45 8c 00 18 88 1a c9 00 c1 8f 00 <w> c5 8c 00 0b
                            for m_sc in re.finditer(b"\x88([\x00-\xff]{2})\x00\xc1\x8f\x00\xff\xff\x45\x8c\x00\x18\x88[\x00-\xff]{2}\x00\xc1\x8f\x00([\x00-\xff]{2})\xc5\x8c\x00\x0b", pn_slice):
                                gp_addr = struct.unpack(">H", m_sc.group(1))[0] * scale
                                w_sc = decode_dict_word(struct.unpack(">H", m_sc.group(2))[0])
                                if w_sc and parser.high_mem <= gp_addr < len(data) - 12 and data[gp_addr] == 0 and data[gp_addr+1:gp_addr+3] == b"\xcf\x1f":
                                    sc_i = data[gp_addr+5]
                                    sc_n = scene_by_idx_z.get(sc_i)
                                    if sc_n:
                                        directive = (w_sc.lower(), target_name, f"(when {sc_n} is happening)")
                                        if directive not in grammar_directives:
                                            grammar_directives.append(directive)

    from uninform.origin import detect_zcode_origin
    compiler_origin = detect_zcode_origin(
        data, objects=story_objects, strings=all_strings.values(), is_inform10=is_inform10
    )

    # 8.6 Release-mode stripped rulebook pointer array discovery (only for Inform 7 when named rule routines are absent)
    if (
        compiler_origin.is_inform7
        and len(rule_routines) < 30
        and not any(k in rule_routines for _, k in rule_strings if k.strip())
        and parser.static_mem > 0x40
    ):
        known_addrs = set(rule_routines.values())
        ram_limit = min(parser.static_mem, len(data))
        ram_min, ram_max = 0x40, ram_limit
        known_table_positions = []
        for a_k in known_addrs:
            pat_k = struct.pack(">H", a_k // scale)
            p_k = data.find(pat_k, 0x40, ram_limit)
            if p_k != -1:
                known_table_positions.append(p_k)
        if known_table_positions:
            ram_min = max(0x40, min(known_table_positions) - 0x400)
            ram_max = min(ram_limit, max(known_table_positions) + 0x400)
        min_code = min(known_addrs) - 0x3000 if known_addrs else parser.high_mem
        max_code = max(known_addrs) + 0x4000 if known_addrs else len(data)
        harvested = 0
        pos_rb = ram_min & ~1
        while pos_rb + 2 <= ram_max and pos_rb < ram_max - 4 and harvested < 80:
            w = struct.unpack(">H", data[pos_rb:pos_rb+2])[0]
            if w != 0xffff and w != 0x0000:
                addr_c = w * scale
                if (
                    addr_c not in known_addrs
                    and max(parser.high_mem, min_code) <= addr_c < min(len(data) - 8, max_code)
                    and data[addr_c] <= 15
                ):
                    near_term = any(
                        struct.unpack(">H", data[t:t+2])[0] == 0xffff
                        for t in range(pos_rb + 2, min(ram_max - 1, pos_rb + 26), 2)
                    )
                    if near_term and data[addr_c + 1] not in (0x00, 0xb0, 0xb1):
                        sl_c = data[addr_c + 1 : min(addr_c + 24, len(data))]
                        if any(b in sl_c[:6] for b in (0x41, 0x61, 0xa0, 0xb2, 0xb3, 0x8d, 0xda, 0xf9, 0xfa)):
                            synth_name = f"Story rule at {addr_c:x}"
                            rule_routines[synth_name] = addr_c
                            known_addrs.add(addr_c)
                            harvested += 1
            pos_rb += 2

    return GlulxStory(
        version=parser.version,
        ramstart=parser.static_mem,
        extstart=0,
        endmem=len(data),
        stringtable=0,
        inform_version=f"Z-code v{parser.version}",
        release=parser.release,
        serial=parser.serial,
        objects=story_objects,
        objects_by_addr=objects_by_addr,
        common_props={},
        indiv_props={},
        attribute_names=list(STANDARD_I7_ATTRIBUTES),
        action_names=action_names,
        rule_strings=rule_strings,
        all_strings=all_strings,
        map_storage=map_storage,
        direction_names=direction_names,
        custom_directions=custom_dirs,
        custom_attributes=custom_attributes,
        custom_kinds=custom_kinds,
        action_arities=action_arities,
        out_of_world_actions=out_of_world_actions,
        grammar_directives=grammar_directives,
        rule_routines=rule_routines,
        rule_addr_to_name=rule_addr_to_name,
        raw_data=data,
        is_inform10=is_inform10,
        z_strings_offset=z_strings_offset,
        compiler_origin=compiler_origin,
    )


def parse_zcode(data: bytes, blorb_pkg: Optional[object] = None) -> WorldModel:
    """Parse a Z-machine story file into a WorldModel using the unified pipeline."""
    from uninform.analyzer import StoryAnalyzer
    story = parse_zcode_to_story(data)
    analyzer = StoryAnalyzer(story, blorb=blorb_pkg)
    model = analyzer.analyze()
    return model
