"""
Story analyzer reconstructing Inform 7 domain abstractions from Glulx/Z-machine VM.

Maps objects, attribute tables, and property tables to high-level Inform 7 constructs:
Rooms, Topology, Doors, Things, Supporters, Containers, People, Player, and Rules.
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple
import re
import struct

from uninform.model import (
    WorldModel, Room, Door, Thing, Player, Rule, StoryMetadata,
    Direction, UnderstandDirective, Table, TableColumn, STANDARD_ACTIONS,
    canonical_kind_name,
)
from uninform.glulx import GlulxStory, GlulxObject, STANDARD_DIRECTIONS, OPPOSITE_DIRECTIONS
from uninform.blorb import BlorbPackage
from uninform.bytecode import GlulxLifter, ZCodeLifter


STANDARD_RULES = {
    "does the player mean taking off something worn",
    "does the player mean taking something which is carried by the player",
    "read the final answer rule",
    "standard issuing the response text rule",
    "quit the game rule", "save the game rule", "restore the game rule",
    "restart the game rule", "verify the story file rule",
    "switch the story transcript on rule", "switch the story transcript off rule",
    "announce the story file version rule", "announce the score rule",
    "prefer abbreviated room descriptions rule", "standard report preferring abbreviated room descriptions rule",
    "prefer unabbreviated room descriptions rule", "standard report preferring unabbreviated room descriptions rule",
    "prefer sometimes abbreviated room descriptions rule", "standard report preferring sometimes abbreviated room descriptions rule",
    "switch score notification on rule", "standard report switching score notification on rule",
    "switch score notification off rule", "standard report switching score notification off rule",
    "announce the pronoun meanings rule", "a first turn sequence rule", "a last turn sequence rule",
    "last specific action-processing rule", "setting action variables for exiting",
    "setting action variables for looking"
}

STANDARD_ADJS = {
    "a", "an", "the", "in", "on", "not", "greater", "less",
    "valid", "dead", "empty", "off", "open", "closed", "locked",
    "unlocked", "lit", "lighted", "unlit", "switched", "wearable",
    "worn", "scenery", "touchable", "proper", "static", "general",
    "north", "south", "east", "west", "northeast", "northwest",
    "southeast", "southwest", "up", "down", "inside", "outside",
    "happening", "happens", "began", "ends",
    "true", "false", "zero", "going towards", "going", "holder",
    "built-in", "built in", "custom"
}


BUILTIN_THING_ADJS = {
    "edible", "wearable", "scenery", "held", "carried", "worn",
    "fixed in place", "portable", "open", "closed", "openable",
    "unopenable", "locked", "unlocked", "lockable", "lit", "unlit",
    "switched on", "switched off", "enterable", "transparent", "opaque",
    "handled", "unhandled", "mentioned", "unmentioned",
    "plural-named", "singular-named", "proper-named", "improper-named",
    "privately-named", "publicly-named", "touchable", "untouchable",
    "visible", "invisible", "pushable between rooms", "visited", "unvisited",
    "dark", "lighted", "female", "male", "neuter",
}


def _clean_entity_name(name: str, fallback_idx: int = 0) -> str:
    name = name.rstrip(".").replace("(", "").replace(")", "").strip()
    if not name:
        return f"object_{fallback_idx}"
    return name


def _clean_rule_str(s: str) -> str:
    s = s.strip()
    if s.startswith('"') and s.endswith('"') and len(s) >= 2:
        s = s[1:-1]
    return s.replace('"', "'")


class StoryAnalyzer:
    def __init__(self, story: GlulxStory, blorb: Optional[BlorbPackage] = None):
        self.story = story
        self.blorb = blorb
        self.objects_by_addr = story.objects_by_addr
        self._zcode_lifter: Optional[ZCodeLifter] = None

    def analyze(self) -> WorldModel:
        """Run high-level semantic analysis to produce WorldModel."""
        model = WorldModel()

        # 1. Metadata
        model.metadata = self._extract_metadata()
        origin = getattr(self.story, "compiler_origin", None)
        if origin is not None:
            model.metadata.compiler = origin.compiler
            model.metadata.vm_format = origin.vm_format
            model.metadata.vm_version = origin.vm_version
            model.metadata.inform6_version = origin.inform6_version
            model.metadata.inform7_version = origin.inform7_version
            model.metadata.library_version = origin.library_version
            model.metadata.compiler_warning = origin.warning
        if self.blorb:
            if self.blorb.cover_image:
                model.has_cover_art = True
            seen_figs, seen_snds = set(), set()
            for res in self.blorb.resources:
                if res.is_picture and res.number not in seen_figs:
                    if self.blorb.frontispiece_num is not None and res.number == self.blorb.frontispiece_num:
                        continue
                    seen_figs.add(res.number)
                    model.figures.append((res.number, f"Figure {res.number}{res.extension}", res.description))
                elif res.is_sound and res.number not in seen_snds:
                    seen_snds.add(res.number)
                    model.sounds.append((res.number, f"Sound {res.number}{res.extension}", res.description))

        # 2. Custom Directions
        for c_name, c_opp, c_aliases in self.story.custom_directions:
            model.directions[c_name] = Direction(
                name=c_name,
                opposite=c_opp,
                aliases=c_aliases
            )

        # 3. Classify raw objects
        kind_addrs: Dict[str, int] = {}
        for obj in self.story.objects:
            name = obj.short_name or obj.hardware_name
            if name.startswith("K") and "_" in name:
                parts = name.split("_", 1)
                if parts[0][1:].isdigit():
                    kind_addrs[parts[1]] = obj.addr

        def inherits_from(obj: GlulxObject, kind_name: str) -> bool:
            target = kind_addrs.get(kind_name)
            if not target:
                return False
            for pname in ("prop_2", "i7_kind"):
                p = obj.props_by_name.get(pname)
                if p and target in p.words:
                    return True
            return False

        compass = next((o for o in self.story.objects if o.hardware_name == "compass" or o.short_name == "compass"), None)
        compass_children = set()
        if compass:
            cur = compass.child
            while cur != 0 and cur in self.objects_by_addr:
                compass_children.add(cur)
                cur = self.objects_by_addr[cur].sibling

        raw_rooms: List[GlulxObject] = []
        raw_doors: List[GlulxObject] = []
        raw_things: List[GlulxObject] = []
        raw_regions: List[GlulxObject] = []
        player_obj: Optional[GlulxObject] = None

        for obj in self.story.objects:
            if obj.hardware_name in ("Class", "Object", "Routine", "String", "compass", "(darkness object)",
                                     "(Inform Parser)", "(Inform Library)", "(Library Extensions)",
                                     "(LibraryMessages)", "(I7_property_numberspace_forcer)", "(Value_Property_Holder)"):
                continue
            # Skip Kind prototype objects
            if obj.short_name.startswith("K") and "_" in obj.short_name and obj.short_name.split("_")[0][1:].isdigit():
                continue
            if obj.hardware_name.startswith("K") and "_" in obj.hardware_name and obj.hardware_name.split("_")[0][1:].isdigit():
                continue
            # Skip compass directions
            if obj.addr in compass_children or (compass and obj.addr == compass.addr):
                continue
            if obj.short_name.lower() in ("player", "yourself", "selfobj") or obj.hardware_name.strip("()").lower() == "selfobj":
                player_obj = obj
                continue

            if ("mark_as_room" in obj.attribute_names or inherits_from(obj, "room")) and not (inherits_from(obj, "quip") or inherits_from(obj, "thing") or inherits_from(obj, "region")):
                raw_rooms.append(obj)
            elif ("door" in obj.attribute_names or inherits_from(obj, "door")) and not (inherits_from(obj, "quip") or inherits_from(obj, "region")):
                raw_doors.append(obj)
            elif inherits_from(obj, "region") or "regional_found_in" in obj.props_by_name:
                raw_regions.append(obj)
            elif "mark_as_thing" in obj.attribute_names or inherits_from(obj, "thing") or inherits_from(obj, "quip"):
                raw_things.append(obj)

        # Sort rooms by IK1_Count
        def get_ik1(r: GlulxObject) -> int:
            if "IK1_Count" in r.props_by_name:
                w = r.props_by_name["IK1_Count"].words
                if w:
                    return w[0]
            return r.obj_index

        raw_rooms.sort(key=get_ik1)

        # 4. Create Room & Region domain models
        reg_by_addr: Dict[int, str] = {}
        for reg_obj in raw_regions:
            reg_name = _clean_entity_name(reg_obj.short_name, reg_obj.obj_index)
            if reg_name:
                reg_by_addr[reg_obj.addr] = reg_name
                if reg_name not in model.regions:
                    model.regions.append(reg_name)
        for reg_obj in raw_regions:
            reg_name = reg_by_addr.get(reg_obj.addr)
            if reg_name and reg_obj.parent in reg_by_addr and reg_obj.parent != reg_obj.addr:
                model.region_parents[reg_name] = reg_by_addr[reg_obj.parent]

        def _extract_custom_conds(obj: GlulxObject, sorted_attrs: List[Tuple[int, str]], pool: List[GlulxObject], kind_name: str, owner_map: Dict[str, str], is_room_pool: bool = False) -> Tuple[List[str], Dict[str, bool]]:
            c_list: List[str] = []
            c_state: Dict[str, bool] = {}
            for idx_ca, (attr_idx, cond_name) in enumerate(sorted_attrs):
                clean_cn = cond_name.replace("_", " ")
                owner_raw = owner_map.get(cond_name, "")
                owner_kind = canonical_kind_name(owner_raw, self.story.custom_kinds) if (owner_raw.startswith("K") and "_" in owner_raw) else ""
                if is_room_pool and owner_kind and owner_kind not in ("room",) and owner_kind != kind_name.lower() and not any(rk.lower() == owner_kind and pk.lower() == "room" for rk, pk in self.story.custom_kinds):
                    continue
                if not is_room_pool and owner_kind in ("room",) or (not is_room_pool and owner_kind and any(rk.lower() == owner_kind and "room" in pk.lower() for rk, pk in self.story.custom_kinds)):
                    continue
                bit_num = (37 + idx_ca) if (is_zcode_early and attr_idx >= 48 and 37 + idx_ca < 48) else (37 + idx_ca if is_zcode_early and attr_idx == 37 + idx_ca else attr_idx)
                byte_offset = bit_num // 8
                bit_idx = bit_num % 8
                is_set = False
                if not is_zcode_early and (clean_cn in obj.attribute_names or any(an == f"p{bit_num}_{cond_name}" or (an.startswith("p") and an.endswith(f"_{cond_name}")) for an in obj.attribute_names)):
                    is_set = True
                elif byte_offset < len(obj.attributes):
                    is_set = bool(obj.attributes[byte_offset] & (0x80 >> bit_idx)) if is_zcode_early else bool((obj.attributes[byte_offset] >> bit_idx) & 1)
                maj_true = False
                if is_zcode_early and len(pool) >= 4 and byte_offset < 6:
                    true_cnt = sum(1 for rt in pool if byte_offset < len(rt.attributes) and bool(rt.attributes[byte_offset] & (0x80 >> bit_idx)))
                    maj_true = (true_cnt > len(pool) // 2)
                if is_set != maj_true:
                    if clean_cn not in c_list:
                        c_list.append(clean_cn)
                    c_state[clean_cn] = is_set
            return c_list, c_state

        is_zcode_early = self.story.inform_version.startswith("Z-code")
        scale_early = 8 if getattr(self.story, "version", 0) in (6, 7, 8) else (2 if getattr(self.story, "version", 0) <= 3 else 4)
        early_cond_owners: Dict[str, str] = {}
        for attr_idx_e, cond_name_e in self.story.custom_attributes.items():
            for sa_e in [a for a, s in self.story.all_strings.items() if s == cond_name_e]:
                ndl_e = struct.pack(">H", sa_e // scale_early) if is_zcode_early else struct.pack(">I", sa_e)
                stride_e = 2 if is_zcode_early else 4
                pos_e = 0
                while True:
                    idx_e = self.story.raw_data.find(ndl_e, pos_e)
                    if idx_e == -1:
                        break
                    pos_e = idx_e + 1
                    if idx_e + stride_e * 2 <= len(self.story.raw_data):
                        nw_e = struct.unpack(">H" if is_zcode_early else ">I", self.story.raw_data[idx_e+stride_e:idx_e+stride_e*2])[0]
                        if nw_e in self.objects_by_addr:
                            early_cond_owners[cond_name_e] = self.objects_by_addr[nw_e].short_name
                            break

        sorted_custom_attrs_early = sorted(self.story.custom_attributes.items())
        room_custom_kinds = {
            k.lower() for k, p in self.story.custom_kinds
            if p.lower() == "room" or "room" in p.lower()
        }

        room_rename_map: Dict[str, str] = {}
        for r_obj in raw_rooms:
            orig_r_name = _clean_entity_name(r_obj.short_name, r_obj.obj_index)
            clean_r_name = orig_r_name
            if "," in clean_r_name:
                clean_r_name = re.sub(r",\s*", "-", clean_r_name).replace(" ", "-")
            if " and " in clean_r_name:
                clean_r_name = clean_r_name.replace(" and ", "-and-")
            printed_name = self._get_text_prop(r_obj, "explicit_printed_name") or (orig_r_name if clean_r_name != orig_r_name else "")
            if clean_r_name != orig_r_name:
                room_rename_map[orig_r_name] = clean_r_name
            desc = self._get_text_prop(r_obj, "description")
            is_proper = "proper" in r_obj.attribute_names
            room_region = ""
            for p_reg in (r_obj.props_by_name.get("map_region"), r_obj.props_by_name.get("prop_16")):
                if p_reg and p_reg.words and p_reg.words[0] in reg_by_addr:
                    room_region = reg_by_addr[p_reg.words[0]]
                    break
            r_kind = "room"
            for pname in ("prop_2", "i7_kind"):
                p2 = r_obj.props_by_name.get(pname)
                if p2:
                    for w in p2.words:
                        ko = self.objects_by_addr.get(w)
                        if ko and ko.short_name.startswith("K") and "_" in ko.short_name:
                            kn_l = canonical_kind_name(ko.short_name, self.story.custom_kinds)
                            if kn_l in room_custom_kinds:
                                r_kind = kn_l
                                break
                    if r_kind != "room":
                        break
            r_conds, r_state = _extract_custom_conds(r_obj, sorted_custom_attrs_early, raw_rooms, r_kind, early_cond_owners, is_room_pool=True)
            model.rooms[clean_r_name] = Room(
                name=clean_r_name,
                description=desc,
                kind=r_kind,
                is_proper_named=is_proper,
                can_be_conditions=r_conds,
                conditions_state=r_state,
                printed_name=printed_name,
                region=room_region,
                is_dark="light" not in r_obj.attribute_names,
            )

        # Check for room-room, room-region, and room-adjective collisions
        room_keys = list(model.rooms.keys())
        reg_keys_lower = {reg.lower() for reg in model.regions}
        for r1 in room_keys:
            r1_l = r1.lower()
            needs_rename = False
            if r1_l in reg_keys_lower or r1_l in STANDARD_ADJS:
                needs_rename = True
            else:
                for r2 in room_keys:
                    if r1 != r2:
                        r2_l = r2.lower()
                        if r1_l == r2_l or r2_l.startswith(r1_l + " ") or r2_l.endswith(" " + r1_l) or r2_l.endswith(" - " + r1_l):
                            needs_rename = True
                            break
            if needs_rename:
                alias_r = f"{r1}-room"
                room_rename_map[r1] = alias_r
                room = model.rooms.pop(r1)
                orig_pn = room.printed_name or room.name
                room.name = alias_r
                room.printed_name = orig_pn
                model.rooms[alias_r] = room

        # 5. Map connections from Map_Storage or directional properties
        door_addrs = {d.addr: d for d in raw_doors}
        door_connections: Dict[int, Dict[str, str]] = {d.addr: {} for d in raw_doors}
        dir_names = self.story.direction_names if self.story.direction_names else STANDARD_DIRECTIONS

        if self.story.map_storage:
            for r_idx, row in enumerate(self.story.map_storage):
                if r_idx < len(raw_rooms):
                    raw_r_name = _clean_entity_name(raw_rooms[r_idx].short_name, raw_rooms[r_idx].obj_index)
                    current_room_name = room_rename_map.get(raw_r_name, raw_r_name)
                    if current_room_name not in model.rooms:
                        continue
                    current_room = model.rooms[current_room_name]
                    for dir_idx, dest_addr in enumerate(row):
                        if dest_addr != 0 and dir_idx < len(dir_names):
                            dir_name = dir_names[dir_idx]
                            if dest_addr in self.objects_by_addr:
                                dest_obj = self.objects_by_addr[dest_addr]
                                target_name = _clean_entity_name(dest_obj.short_name, dest_obj.obj_index)
                                target_name = room_rename_map.get(target_name, target_name)
                                current_room.exits[dir_name] = target_name

                                if dest_addr in door_addrs:
                                    door_connections[dest_addr][dir_name] = current_room.name
        else:
            dir_prop_map = {
                "n_to": "north", "s_to": "south", "e_to": "east", "w_to": "west",
                "ne_to": "northeast", "nw_to": "northwest", "se_to": "southeast", "sw_to": "southwest",
                "u_to": "up", "d_to": "down", "in_to": "inside", "out_to": "outside"
            }
            for r_obj in raw_rooms:
                if r_obj.short_name not in model.rooms:
                    continue
                current_room = model.rooms[r_obj.short_name]
                for p_dir, dir_name in dir_prop_map.items():
                    p = r_obj.props_by_name.get(p_dir)
                    if p and p.words and p.words[0] != 0:
                        dest_addr = p.words[0]
                        if dest_addr in self.objects_by_addr:
                            dest_obj = self.objects_by_addr[dest_addr]
                            target_name = dest_obj.short_name
                            current_room.exits[dir_name] = target_name
                            if dest_addr in door_addrs:
                                door_connections[dest_addr][dir_name] = current_room.name

        # 6. Create Door domain models
        for d_obj in raw_doors:
            d_name = _clean_entity_name(d_obj.short_name, d_obj.obj_index)
            door = Door(
                name=d_name,
                description=self._get_text_prop(d_obj, "description"),
                is_proper_named="proper" in d_obj.attribute_names,
                is_open="open" in d_obj.attribute_names,
                is_openable="openable" in d_obj.attribute_names,
                is_locked="locked" in d_obj.attribute_names,
                is_lockable="lockable" in d_obj.attribute_names,
            )

            if "with_key" in d_obj.props_by_name:
                kw = d_obj.props_by_name["with_key"].words
                if kw and kw[0] in self.objects_by_addr:
                    door.matching_key = _clean_entity_name(self.objects_by_addr[kw[0]].short_name, kw[0])

            found_rooms = []
            if "found_in" in d_obj.props_by_name:
                for w in d_obj.props_by_name["found_in"].words:
                    if w in self.objects_by_addr:
                        rn = _clean_entity_name(self.objects_by_addr[w].short_name, w)
                        found_rooms.append(room_rename_map.get(rn, rn))

            dir_name_map = {dn.lower(): dn for dn in dir_names}
            if len(found_rooms) >= 2:
                door.room_a = found_rooms[0]
                door.room_b = found_rooms[1]
                if "door_dir" in d_obj.props_by_name and d_obj.props_by_name["door_dir"].words:
                    dd = d_obj.props_by_name["door_dir"].words[0]
                    dirs_found = []
                    data = self.story.raw_data
                    if self.story.inform_version.startswith("Z-code"):
                        z_sc = 8 if self.story.version in (6, 7, 8) else (2 if self.story.version <= 3 else 4)
                        dd_z = dd * z_sc
                        for i in range(dd_z + 1, min(dd_z + 60, len(data) - 2)):
                            w_z = None
                            if data[i] == 0x9b:
                                w_z = data[i + 1]
                            elif data[i] == 0x8b and i + 2 < len(data):
                                w_z = (data[i + 1] << 8) | data[i + 2]
                            if w_z is not None and w_z in self.objects_by_addr:
                                name = self.objects_by_addr[w_z].short_name.lower()
                                if name in dir_name_map and dir_name_map[name] not in dirs_found:
                                    dirs_found.append(dir_name_map[name])
                    else:
                        for i in range(dd, min(dd + 80, len(data) - 4)):
                            w = struct.unpack(">I", data[i:i+4])[0]
                            if w in self.objects_by_addr:
                                name = self.objects_by_addr[w].short_name.lower()
                                if name in dir_name_map and dir_name_map[name] not in dirs_found:
                                    dirs_found.append(dir_name_map[name])
                    if len(dirs_found) >= 2:
                        door.dir_from_a = dirs_found[0]
                        door.dir_from_b = dirs_found[1]
            elif d_obj.parent in self.objects_by_addr and "door_to" in d_obj.props_by_name:
                parent_obj = self.objects_by_addr[d_obj.parent]
                to_words = d_obj.props_by_name["door_to"].words
                if to_words and to_words[0] in self.objects_by_addr:
                    ra = _clean_entity_name(parent_obj.short_name, parent_obj.obj_index)
                    door.room_a = room_rename_map.get(ra, ra)
                    to_obj = self.objects_by_addr[to_words[0]]
                    rb = _clean_entity_name(to_obj.short_name, to_obj.obj_index)
                    door.room_b = room_rename_map.get(rb, rb)
                    if "door_dir" in d_obj.props_by_name and d_obj.props_by_name["door_dir"].words:
                        dd = d_obj.props_by_name["door_dir"].words[0]
                        if dd in self.objects_by_addr:
                            dname = self.objects_by_addr[dd].short_name.lower()
                            if dname in dir_name_map:
                                door.dir_from_a = dir_name_map[dname]
            elif d_obj.addr in door_connections and len(door_connections[d_obj.addr]) >= 2:
                dirs = list(door_connections[d_obj.addr].keys())
                door.room_a = door_connections[d_obj.addr][dirs[0]]
                door.dir_from_a = dirs[0]
                door.room_b = door_connections[d_obj.addr][dirs[1]]
                door.dir_from_b = dirs[1]

            if door.room_a and not door.dir_from_a and door.room_a in model.rooms:
                for exit_dir, exit_target in model.rooms[door.room_a].exits.items():
                    if exit_target == door.name:
                        door.dir_from_a = exit_dir
                        break

            if door.room_b and not door.dir_from_b and door.room_b in model.rooms:
                for exit_dir, exit_target in model.rooms[door.room_b].exits.items():
                    if exit_target == door.name:
                        door.dir_from_b = exit_dir
                        break

            if door.room_a and door.room_b:
                model.doors[d_name] = door
            else:
                raw_things.append(d_obj)

        # 7. Create Thing domain models
        # Find owners of custom conditions
        cond_owners: Dict[str, str] = {}
        is_zcode = self.story.inform_version.startswith("Z-code")
        scale = 8 if getattr(self.story, "version", 0) in (6, 7, 8) else (2 if getattr(self.story, "version", 0) <= 3 else 4)
        for attr_idx, cond_name in self.story.custom_attributes.items():
            s_addrs = [a for a, s in self.story.all_strings.items() if s == cond_name]
            for sa in s_addrs:
                if is_zcode:
                    needle = struct.pack(">H", sa // scale)
                    stride = 2
                else:
                    needle = struct.pack(">I", sa)
                    stride = 4
                pos = 0
                while True:
                    idx = self.story.raw_data.find(needle, pos)
                    if idx == -1:
                        break
                    pos = idx + 1
                    if idx + stride * 2 <= len(self.story.raw_data):
                        if is_zcode:
                            next_w = struct.unpack(">H", self.story.raw_data[idx+stride:idx+stride*2])[0]
                        else:
                            next_w = struct.unpack(">I", self.story.raw_data[idx+stride:idx+stride*2])[0]
                        if next_w in self.objects_by_addr:
                            cond_owners[cond_name] = self.objects_by_addr[next_w].short_name
                            break

        all_rule_text = " ".join(s for _, s in self.story.rule_strings).lower()
        rule_nouns = set()
        explicit_rule_actions = set()
        known_multi_acts = sorted(
            [a for a in getattr(self.story, "action_arities", {}).keys() if " " in a],
            key=lambda x: -len(x)
        )
        for pos, s in self.story.rule_strings:
            norm_s = s.strip().lower()
            if norm_s.endswith(" rulebook") or norm_s.endswith(" rule"):
                continue
            if not re.match(r"^(?:Instead of|Before|After|Check|Carry out|Report)\b", s, re.IGNORECASE):
                continue
            s_tail = re.sub(r"^(?:Instead of|(?:Before|After|Check|Carry out|Report)(?:\s+of)?)\s+(?:trying\s+)?", "", s, flags=re.IGNORECASE).strip()
            if s_tail.lower().startswith(("reading a command", "doing something", "doing anything")):
                continue
            matched_multi = None
            for ma in known_multi_acts:
                if s_tail.lower().startswith(ma) and (len(s_tail) == len(ma) or s_tail[len(ma)] in (" ", ":", ",", ";", ".")):
                    matched_multi = ma
                    break
            if matched_multi:
                explicit_rule_actions.add(matched_multi)
                n = s_tail[len(matched_multi):].strip()
                n = re.split(r"\b(?:when|while|for)\b", n)[0].strip()
                if n and not n.endswith(" thing"):
                    rule_nouns.add(n)
                continue

            m = re.match(r"^([a-zA-Z0-9_\-]+(?:\s+[a-z]+ly)?)(?:\s+(?:it\s+about\s+the\s+[a-zA-Z0-9_\-]+|it\s+about|it\s+for|it\s+to|to|about|for|from|with|at|on|upon|into|off|through|under|over|inside|behind)\b)?\s*(.*)", s_tail)
            if m:
                first_w = m.group(1).lower().strip()
                all_obj_words = {w for t in self.story.objects for w in getattr(t, 'short_name', '').lower().split() if len(w) > 2}
                all_obj_names = {getattr(t, 'short_name', '').lower() for t in self.story.objects if getattr(t, 'short_name', None)}
                if (
                    first_w in ("someone", "actor", "anyone", "anybody", "animal", "person", "player", "yourself", "the player", "current interlocutor", "doing", "reading")
                    or first_w in all_obj_words
                    or first_w in all_obj_names
                    or any(name.startswith(first_w) for name in all_obj_names)
                ):
                    continue
                act_name = m.group(1).lower().strip()
                if act_name.split()[0] not in STANDARD_ACTIONS and act_name not in ("rulebook", "the", "a", "an", "doing", "reading"):
                    explicit_rule_actions.add(act_name)
                n = m.group(2).strip()
                n = re.split(r"\b(?:when|while|for)\b", n)[0].strip()
                if n and not n.endswith(" thing"):
                    rule_nouns.add(n)

        BUILTIN_NAMES = {
            "door", "room", "thing", "container", "supporter", "backdrop",
            "person", "man", "woman", "device", "vehicle", "region", "direction",
            "north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest", "up", "down", "inside", "outside",
            "fixed thing", "scenery", "off something worn", "something", "scope",
            "somewhere", "anywhere", "nowhere", "everywhere",
            "noun", "second noun", "item", "actor", "player", "yourself", "location", "name",
            "topic", "text", "number", "truth state", "time", "action", "storage", "variable", "condition", "phrase"
        }
        # Recover Inform 7 source names for release-mode objects whose printed name differs
        # from their source identifier (e.g. 'cracked' vs 'cracked eggshell', 'bird' vs 'fetus',
        # 'tall stalk' vs 'fake stalk') by matching 'the <phrase>' in rule headings against
        # dict_words and confirming the object's index/address in the rule's bytecode.
        recovered_source_names: Dict[int, str] = {}
        known_short_names = {
            _clean_entity_name(t.short_name, t.obj_index).lower()
            for t in raw_things
            if getattr(t, "short_name", "")
        }
        known_kind_names = {k.lower() for k, _ in model.custom_kinds} | {r.lower() for r in model.rooms} | {rg.lower() for rg in model.regions} | BUILTIN_NAMES
        raw_story_bytes = getattr(self.story, "raw_data", b"")
        is_z_vm = getattr(self.story, "is_zcode", False) or (
            bool(raw_story_bytes) and not raw_story_bytes.startswith(b"Glul")
        )
        rule_phrases: Dict[str, List[Tuple[str, int]]] = {}
        for r_head, r_addr in (getattr(self.story, "rule_routines", {}).items() if is_z_vm else ()):
            for m_ph in re.finditer(
                r"\bthe\s+([a-z][a-z\-]*(?:\s+[a-z][a-z\-]*){0,3}?)(?=\s+(?:while|when|for|with|in|into|on|upon|to|from|at|is|are|does|carries|contains|and|or)\b|$)",
                r_head.lower(),
            ):
                ph = m_ph.group(1).strip()
                if ph and ph not in known_short_names and ph not in known_kind_names and ph not in ("player", "location", "noun", "second noun", "first time"):
                    rule_phrases.setdefault(ph, []).append((r_head, r_addr))
        for ph, hits in sorted(rule_phrases.items(), key=lambda kv: -len(kv[0].split())):
            ph_words = ph.split()
            cands = []
            for t_cand in raw_things:
                dw_low = [dw.lower() for dw in getattr(t_cand, "dict_words", [])]
                if not dw_low or not all(w in dw_low for w in ph_words):
                    continue
                cur_words = set(_clean_entity_name(t_cand.short_name, t_cand.obj_index).lower().split())
                if all(w in cur_words for w in ph_words):
                    continue
                cands.append(t_cand)
            if len(cands) == 1:
                t_cand = cands[0]
                confirmed = False
                if raw_story_bytes:
                    for _, r_addr in hits:
                        if 0 < r_addr < len(raw_story_bytes):
                            r_slice = raw_story_bytes[r_addr : min(r_addr + 240, len(raw_story_bytes))]
                            if is_z_vm:
                                needle1 = bytes([t_cand.obj_index]) if t_cand.obj_index < 256 else b""
                                needle2 = struct.pack(">H", t_cand.obj_index)
                                if (needle1 and needle1 in r_slice) or (needle2 in r_slice):
                                    confirmed = True
                                    break
                            else:
                                needle4 = struct.pack(">I", t_cand.addr)
                                if needle4 in r_slice:
                                    confirmed = True
                                    break
                else:
                    confirmed = True
                if confirmed and t_cand.obj_index not in recovered_source_names:
                    recovered_source_names[t_cand.obj_index] = ph

        things_dict: Dict[int, Thing] = {}
        thing_rename_map: Dict[str, str] = {}
        alias_rename_map: Dict[str, str] = {}
        seen_nouns = set()

        for t_obj in raw_things:
            orig_t_name = _clean_entity_name(t_obj.short_name, t_obj.obj_index)
            t_name = orig_t_name
            printed_name = self._get_text_prop(t_obj, "explicit_printed_name")
            best_rn = None
            for rn in rule_nouns:
                words = rn.lower().split()
                if len(words) >= len(t_name.split()) and all(w in t_obj.dict_words for w in words):
                    if words[0] in ("my", "your") or any("'" in w for w in words) or len(words) > len(t_name.split()):
                        if not best_rn or len(words) > len(best_rn.split()):
                            best_rn = rn

            if t_obj.obj_index in recovered_source_names:
                rec_name = recovered_source_names[t_obj.obj_index]
                if not printed_name and orig_t_name.lower() != rec_name.lower():
                    printed_name = orig_t_name
                t_name = rec_name
            elif not printed_name and best_rn and best_rn.lower() != t_name.lower():
                printed_name = t_name
                t_name = best_rn

            kind = self._determine_kind(t_obj)
            clean_name = t_name
            needs_alias = False

            if "," in clean_name:
                clean_name = re.sub(r",\s*", "-", clean_name).replace(" ", "-")
                needs_alias = True
            if " and " in clean_name:
                clean_name = clean_name.replace(" and ", "-and-")
                needs_alias = True
            if " with " in clean_name:
                clean_name = clean_name.replace(" with ", "-with-")
                needs_alias = True

            if kind == "quip" or (" " in clean_name and any(v in clean_name.lower().split() for v in ("is", "are", "was", "were", "called", "never", "has", "have", "not", "part"))):
                clean_name = clean_name.strip().replace(" ", "-")
                needs_alias = True

            if clean_name.lower() in BUILTIN_NAMES:
                clean_name = f"{clean_name}-item"
                needs_alias = True

            _STD_ADJECTIVES = {
                "visible", "invisible", "open", "closed", "locked", "unlocked",
                "lit", "unlit", "empty", "full", "fixed", "scenery", "edible",
                "wearable", "worn", "carried", "held", "touchable", "untouchable",
                "hidden", "described", "undescribed", "transparent", "opaque",
            }
            _all_kind_words = {k.lower() for k, _ in self.story.custom_kinds} | BUILTIN_NAMES
            _cn_words = clean_name.lower().split()
            if len(_cn_words) >= 2 and _cn_words[0] in _STD_ADJECTIVES and _cn_words[-1] in _all_kind_words:
                clean_name = clean_name.strip().replace(" ", "-")
                needs_alias = True

            clean_low = clean_name.lower()
            if clean_low.startswith("the "):
                clean_low = clean_low[4:]
            for r_name in model.rooms:
                r_low = r_name.lower()
                if r_low.startswith("the "):
                    r_low = r_low[4:]
                if clean_low == r_low:
                    clean_name = f"{clean_name}-obj"
                    needs_alias = True
                    break

            for reg_name in model.regions:
                reg_low = reg_name.lower()
                if reg_low.startswith("the "):
                    reg_low = reg_low[4:]
                if clean_low == reg_low:
                    clean_name = f"{clean_name}-item"
                    needs_alias = True
                    break

            if clean_name.lower() in seen_nouns:
                idx = 2
                disambig_name = f"{clean_name}-{idx}"
                while disambig_name.lower() in seen_nouns:
                    idx += 1
                    disambig_name = f"{clean_name}-{idx}"
                clean_name = disambig_name
                needs_alias = True

            if needs_alias:
                thing_rename_map[orig_t_name] = clean_name
                thing_rename_map[t_name] = clean_name
                if t_name.lower() != clean_name.lower() and " " in t_name:
                    alias_rename_map[t_name] = clean_name
                if not printed_name:
                    printed_name = orig_t_name
                alias_pats = [re.sub(r",\s*", " ", orig_t_name.lower()).strip()]
                _stop_w = {"the", "a", "an", "and", "of", "with", "in", "on", "to", "for", "by"}
                for _tok_w in re.findall(r"[a-z0-9']+", orig_t_name.lower()):
                    if len(_tok_w) >= 2 and _tok_w not in _stop_w and _tok_w not in alias_pats:
                        alias_pats.append(_tok_w)
                model.understand_directives.append(UnderstandDirective(patterns=alias_pats, target=clean_name))
                t_name = clean_name

            if t_obj.obj_index in recovered_source_names or (needs_alias and orig_t_name.lower() != t_name.lower()):
                t_obj.hardware_name = t_name

            seen_nouns.add(t_name.lower())

            kind = self._determine_kind(t_obj)
            is_proper = "proper" in t_obj.attribute_names
            thing = Thing(
                name=t_name,
                kind=kind,
                description=self._get_text_prop(t_obj, "description"),
                initial_appearance=self._get_text_prop(t_obj, "initial"),
                is_proper_named=is_proper,
                is_enterable="enterable" in t_obj.attribute_names,
                is_fixed_in_place="static" in t_obj.attribute_names,
                is_open="open" in t_obj.attribute_names,
                is_openable="openable" in t_obj.attribute_names,
                is_locked="locked" in t_obj.attribute_names,
                is_lockable="lockable" in t_obj.attribute_names,
                is_lit="light" in t_obj.attribute_names,
                is_scenery="scenery" in t_obj.attribute_names,
                is_transparent=("transparent" in t_obj.attribute_names and kind == "container"),
                is_undescribed="concealed" in t_obj.attribute_names,
                is_wearable="clothing" in t_obj.attribute_names,
                is_worn="worn" in t_obj.attribute_names,
                is_edible="edible" in t_obj.attribute_names,
                is_switchable="switchable" in t_obj.attribute_names,
                is_switched_on="on" in t_obj.attribute_names,
                is_pushable_between_rooms="pushable" in t_obj.attribute_names,
                printed_name=printed_name,
                dict_words=list(getattr(t_obj, "dict_words", [])),
                is_plural_named="pluralname" in t_obj.attribute_names,
                is_ambiguously_plural="ambigpluralname" in t_obj.attribute_names,
                indefinite_article=self._get_text_prop(t_obj, "article"),
                printed_plural_name=self._get_custom_plural_prop(t_obj),
            )

            # Custom conditions (Z-code stores custom either/or attributes at bit 37 + idx in the 48-bit header)
            sorted_custom_attrs = sorted(self.story.custom_attributes.items())
            for idx_ca, (attr_idx, cond_name) in enumerate(sorted_custom_attrs):
                clean_cn = cond_name.replace("_", " ")
                bit_num = (37 + idx_ca) if (is_zcode and attr_idx >= 48 and 37 + idx_ca < 48) else attr_idx
                byte_offset = bit_num // 8
                bit_idx = bit_num % 8
                is_set = False
                if byte_offset < len(t_obj.attributes):
                    is_set = bool(t_obj.attributes[byte_offset] & (0x80 >> bit_idx)) if is_zcode else bool((t_obj.attributes[byte_offset] >> bit_idx) & 1)
                # Compute majority default across raw_things for bit_num
                maj_true = False
                if is_zcode and len(raw_things) >= 4 and byte_offset < 6:
                    true_cnt = sum(1 for rt in raw_things if byte_offset < len(rt.attributes) and bool(rt.attributes[byte_offset] & (0x80 >> bit_idx)))
                    maj_true = (true_cnt > len(raw_things) // 2)

                if (is_set != maj_true) or (cond_owners.get(cond_name) == t_name):
                    if clean_cn not in thing.can_be_conditions:
                        thing.can_be_conditions.append(clean_cn)
                    thing.conditions_state[clean_cn] = is_set

            things_dict[t_obj.addr] = thing
            model.things[t_name] = thing

        # Promote shared custom-kind printed_plural_name to model.kind_printed_plural_names
        for ck_name, _ in model.custom_kinds:
            ck_things = [th for th in model.things.values() if th.kind.lower() == ck_name.lower()]
            if ck_things:
                pl_vals = {th.printed_plural_name for th in ck_things if th.printed_plural_name}
                if len(pl_vals) == 1 and all(th.printed_plural_name for th in ck_things):
                    shared_pl = next(iter(pl_vals))
                    model.kind_printed_plural_names[ck_name] = shared_pl
                    for th in ck_things:
                        th.printed_plural_name = ""

        # Resolve thing containment locations and component part_of parents (Property 8)
        for t_obj in raw_things:
            thing = things_dict[t_obj.addr]
            parent_addr = t_obj.parent
            if parent_addr == 0 and 8 in t_obj.properties and t_obj.properties[8].words and t_obj.properties[8].words[0] in self.objects_by_addr:
                comp_parent = self.objects_by_addr[t_obj.properties[8].words[0]]
                cp_name = _clean_entity_name(comp_parent.short_name, comp_parent.addr)
                cp_name = thing_rename_map.get(cp_name, cp_name)
                if comp_parent.addr in things_dict:
                    cp_name = things_dict[comp_parent.addr].name
                thing.part_of = cp_name
            if "with_key" in t_obj.props_by_name:
                kw = t_obj.props_by_name["with_key"].words
                if kw and kw[0] in things_dict:
                    thing.matching_key = things_dict[kw[0]].name
                elif kw and kw[0] in self.objects_by_addr:
                    k_nm = _clean_entity_name(self.objects_by_addr[kw[0]].short_name, kw[0])
                    thing.matching_key = thing_rename_map.get(k_nm, k_nm)
            if parent_addr in self.objects_by_addr:
                parent_obj = self.objects_by_addr[parent_addr]
                parent_name = _clean_entity_name(parent_obj.short_name, parent_addr)
                parent_name = room_rename_map.get(parent_name, parent_name)
                parent_name = thing_rename_map.get(parent_name, parent_name)
                if parent_addr in things_dict:
                    parent_name = things_dict[parent_addr].name
                if parent_name.lower() != thing.name.lower():
                    thing.location = parent_name
                    if parent_name in model.rooms:
                        model.rooms[parent_name].things.append(thing)
                    elif parent_addr in things_dict:
                        things_dict[parent_addr].contents.append(thing)

            # Backdrop found_in placement (explicit room list, regional routine, or everywhere)
            if thing.kind == "backdrop" and "found_in" in t_obj.props_by_name and self.story.raw_data:
                fw = t_obj.props_by_name["found_in"].words
                room_hits: List[str] = []
                for w_f in fw:
                    if w_f in self.objects_by_addr:
                        rm_cand = _clean_entity_name(self.objects_by_addr[w_f].short_name, w_f)
                        rm_cand = room_rename_map.get(rm_cand, rm_cand)
                        if rm_cand in model.rooms and rm_cand not in room_hits:
                            room_hits.append(rm_cand)
                if room_hits:
                    thing.backdrop_rooms = room_hits
                elif len(fw) == 1 and fw[0] not in self.objects_by_addr:
                    fn_w = fw[0]
                    if is_zcode_early:
                        from uninform.zcode_cfg import decode_z_inst
                        r_addr_f = fn_w * scale_early
                        if 0 < r_addr_f < len(self.story.raw_data) - 2 and self.story.raw_data[r_addr_f] <= 8:
                            pc_f = r_addr_f + 1
                            z_dummy = ZCodeLifter.__new__(ZCodeLifter)
                            z_dummy.data = self.story.raw_data
                            z_dummy.scale = scale_early
                            first_f = decode_z_inst(z_dummy, pc_f)
                            if first_f and first_f.op == "rtrue":
                                thing.is_everywhere = True
                            else:
                                for _ in range(10):
                                    zi_f = decode_z_inst(z_dummy, pc_f)
                                    if not zi_f:
                                        break
                                    if zi_f.op.startswith("call") and zi_f.ops:
                                        for op_f in zi_f.ops[1:]:
                                            if isinstance(op_f, int) and op_f in reg_by_addr:
                                                thing.backdrop_region = reg_by_addr[op_f]
                                                break
                                    if thing.backdrop_region or zi_f.op in ("rtrue", "rfalse"):
                                        break
                                    pc_f = zi_f.next_pc
                    else:
                        if 0x100 <= fn_w < self.story.ramstart and self.story.raw_data[fn_w] in (0xc0, 0xc1):
                            gl_dummy = GlulxLifter.__new__(GlulxLifter)
                            gl_dummy.data = self.story.raw_data
                            gl_dummy.ramstart = self.story.ramstart
                            ins_f = gl_dummy.disassemble_routine(fn_w, max_instructions=10)
                            if ins_f and ins_f[0].name == "return" and ins_f[0].operands and ins_f[0].operands[0].val == 1:
                                thing.is_everywhere = True
                            else:
                                for si_f in ins_f:
                                    if si_f.name.startswith("call"):
                                        for op_f in si_f.operands[1:-1]:
                                            if op_f.kind == "const" and op_f.val in reg_by_addr:
                                                thing.backdrop_region = reg_by_addr[op_f.val]
                                                break
                                    if thing.backdrop_region:
                                        break

        # 8. Player position
        if player_obj and player_obj.parent in self.objects_by_addr:
            parent_name = _clean_entity_name(self.objects_by_addr[player_obj.parent].short_name, player_obj.parent)
            parent_name = room_rename_map.get(parent_name, parent_name)
            parent_name = thing_rename_map.get(parent_name, parent_name)
            model.player.start_location = parent_name
        elif raw_rooms:
            raw_first_room = _clean_entity_name(raw_rooms[0].short_name, raw_rooms[0].obj_index)
            model.player.start_location = room_rename_map.get(raw_first_room, raw_first_room)
        if player_obj and 6 in player_obj.properties and player_obj.properties[6].words:
            cap_val = player_obj.properties[6].words[0]
            if 0 < cap_val < 100:
                model.player.carrying_capacity = cap_val

        # 9. Understand directives
        grouped_directives = defaultdict(list)
        for phrase, target, cond_room in self.story.grammar_directives:
            if phrase not in grouped_directives[(target, cond_room)]:
                grouped_directives[(target, cond_room)].append(phrase)

        for (target, cond_room), phrases in grouped_directives.items():
            if cond_room and cond_room.startswith("(") and cond_room.endswith(")"):
                cond_str = cond_room
            elif cond_room:
                cond_str = f"when location is {cond_room}"
            else:
                cond_str = None
            model.understand_directives.append(UnderstandDirective(
                patterns=phrases,
                target=target,
                condition=cond_str
            ))

        # 10. Rules deferred until all custom actions, kinds, and entities are analyzed

        # 11. Custom kinds
        custom_kinds = list(self.story.custom_kinds)
        STANDARD_BASE_KINDS = {
            "thing", "things", "door", "doors", "room", "rooms", "container", "containers",
            "supporter", "supporters", "person", "persons", "people", "man", "men",
            "woman", "women", "animal", "animals", "backdrop", "backdrops", "device", "devices",
            "vehicle", "vehicles", "region", "regions", "direction", "directions", "item", "items",
            "kind", "kinds", "player s holdall", "player's holdall", "player holdall"
        }
        if is_zcode:
            for obj in self.story.objects:
                m_k = re.match(r"^K\d+_([a-zA-Z0-9_\-]+)$", getattr(obj, "short_name", ""))
                if m_k:
                    k_name = m_k.group(1).lower().replace("_", " ")
                    if k_name not in STANDARD_BASE_KINDS and not any(k_name == ck[0].replace("-", " ").lower() for ck in custom_kinds):
                        custom_kinds.append((k_name, "thing"))

        if not custom_kinds:
            discovered = {}
            for pos, s in self.story.rule_strings:
                for m in re.finditer(r"\bAfter printing the name of (?:a|an)\s+([a-zA-Z0-9_\-\s]+?)(?:\s*\(|\s+when|\s+while|:|$|\.)", s):
                    raw = m.group(1).strip()
                    words = raw.split()
                    if words:
                        k = words[-1] if len(words) == 1 or words[-1] != "container" else " ".join(words[-2:])
                        k_low = k.lower()
                        if k_low not in STANDARD_BASE_KINDS and len(k_low) > 2:
                            parent = "container" if "container" in k_low else ("supporter" if any(w in k_low for w in ["supporter", "bed", "display", "floor"]) else "thing")
                            discovered[k_low] = parent
                for m in re.finditer(r"\b(?:Instead of|Before|Carry out)\s+(?:attacking|looking under|filling|locking|unlocking|touching)\s+(?:a|an)\s+([a-zA-Z0-9_\-\s]+?)(?:\s+when|\s+while|\s+in|:|$|\.)", s):
                    raw = m.group(1).strip()
                    words = raw.split()
                    if words and len(words) <= 2:
                        k_low = words[-1].lower()
                        if k_low not in STANDARD_BASE_KINDS and len(k_low) > 2:
                            parent = "container" if "container" in k_low else ("supporter" if any(w in k_low for w in ["supporter", "bed", "display", "floor"]) else "thing")
                            discovered[k_low] = parent
            for k, p in sorted(discovered.items()):
                custom_kinds.append((k, p))
        model.custom_kinds = custom_kinds

        # 11b. Extract kinds of value (KOV)
        BUILTIN_KOVS = {
            "scene", "figure name", "sound name", "external file", "natural language",
            "command parser error", "grammatical tense", "narrative viewpoint",
            "grammatical case", "grammatical gender", "object number", "relation",
            "verbosity", "truth state", "number", "text", "unicode character", "time", "real number"
        }
        raw_data = getattr(self.story, "raw_data", None)
        raw_kovs: Dict[str, List[str]] = {}
        if raw_data:
            hdr = bytes([0xc1, 0x04, 0x01, 0x00, 0x00])
            for pos, s in sorted(self.story.all_strings.items()):
                m = re.match(r"^<illegal\s+([a-zA-Z0-9_\-\s]+)>$", s.strip())
                if not m:
                    continue
                kov_name = m.group(1).strip()
                if kov_name in BUILTIN_KOVS or kov_name.endswith(" condition"):
                    continue
                pos_bytes = pos.to_bytes(4, "big")
                ref_idx = raw_data.find(pos_bytes)
                if ref_idx == -1:
                    continue
                func_start = raw_data.rfind(hdr, 0, ref_idx)
                if func_start == -1 or ref_idx - func_start > 4096:
                    continue
                vals = []
                i = func_start
                while i < ref_idx:
                    if raw_data[i] == 0x72 and raw_data[i+1] == 0x03:
                        s_addr = int.from_bytes(raw_data[i+2:i+6], "big")
                        val_str = self.story.all_strings.get(s_addr)
                        if val_str and not val_str.startswith("<illegal"):
                            vals.append(val_str)
                        i += 6
                    else:
                        i += 1
                if vals:
                    raw_kovs[kov_name] = vals

        active_kovs: Dict[str, List[str]] = {}
        all_kov_values = set()
        # Discover KOVs used in rule actions or properties
        for kname, kvals in raw_kovs.items():
            is_used = False
            for val in kvals:
                if any(re.search(rf"\b[a-zA-Z0-9_\-]+ing\s+(?:the\s+|a\s+|an\s+|some\s+)?{re.escape(val)}\s+(?:with|to|at|on|from)\b", s, re.I) for _, s in self.story.rule_strings):
                    is_used = True
                    break
                if any(re.search(rf"\bof\s+.+?\s+is\s+{re.escape(val)}\b", s, re.I) for _, s in self.story.rule_strings):
                    is_used = True
                    break
            if is_used:
                active_kovs[kname] = kvals
                all_kov_values.update(v.lower() for v in kvals)
        model.kinds_of_value = active_kovs

        # 12. Extract scenes
        scenes = set()
        for pos, s in self.story.rule_strings:
            m = re.match(r"When\s+(.*?)\s+(?:begins|ends)", s, re.IGNORECASE)
            if m:
                sc = m.group(1).strip()
                if sc.lower() not in ("play", "scene", "a scene", "the scene"):
                    scenes.add(sc)
            for m in re.finditer(r"\b([a-zA-Z0-9_\-\s]+?)\s+is\s+happening\b", s):
                raw = m.group(1).strip()
                sc = re.split(r"\b(?:when|while|for|if|and|or)\b|:|,|\.", raw)[-1].strip()
                if sc and sc.lower() != "play" and len(sc.split()) <= 4:
                    scenes.add(sc)
            for m in re.finditer(r"\bduring\s+(?:the\s+)?([a-zA-Z0-9_\-\s]+)", s):
                raw = m.group(1).strip()
                sc = re.split(r"\b(?:when|while|for|if|and|or)\b|:|,|\.", raw)[0].strip()
                if sc and sc.lower() not in ("play", "taking", "dropping", "entering", "going", "examining", "looking") and not sc.lower().endswith("ing") and len(sc.split()) <= 4:
                    scenes.add(sc)
        # Deduplicate scenes case-insensitively, preferring properly cased version
        scene_map: Dict[str, str] = {}
        for sc in scenes:
            k = sc.lower()
            if k == "the prologue":
                k = "prologue"
            if k not in scene_map:
                scene_map[k] = sc
            else:
                existing = scene_map[k]
                if sum(1 for c in sc if c.isupper()) > sum(1 for c in existing if c.isupper()):
                    scene_map[k] = sc
        final_scenes = []
        for k, sc in scene_map.items():
            if k == "prologue":
                final_scenes.append("The Prologue")
            else:
                final_scenes.append(sc)
        model.scenes = sorted(final_scenes)

        # 13. Extract quips
        quips = set()
        for pos, s in self.story.rule_strings:
            for m in re.finditer(r"\b(?:current|previous)\s+quip\s+is\s+(?:not\s+)?([a-zA-Z0-9_\-\s]+)", s):
                raw_q = m.group(1).strip()
                cand = re.split(r"\b(?:or|and|while|when|if|during|before|after)\b|:|,|\.", raw_q)[0].strip()
                if cand.lower().startswith("not "):
                    cand = cand[4:].strip()
                if cand and not cand.endswith("-ended") and cand.lower() not in ("restrictive", "dead-ended", "weak") and cand.lower() not in all_kov_values and len(cand.split()) <= 6:
                    quips.add(cand)
            for m in re.finditer(r"\b([a-zA-Z0-9_\-]+)\s+is\s+flagged-ready\b", s):
                if m.group(1).lower() not in all_kov_values:
                    quips.add(m.group(1))
            for m in re.finditer(r"\b(?:knows|recollects|directly-follow)\s+([a-zA-Z0-9_\-]+)", s):
                cand = m.group(1)
                if cand.lower() not in all_kov_values and cand not in ("the", "a", "an", "noun", "second noun", "item", "player", "yourself", "what", "how", "if", "why", "that", "whether", "when", "where", "someone", "not"):
                    quips.add(cand)
        model.custom_quips = sorted(quips)

        # 14. Extract active flags (excluding words that already match a declared thing such as 'old lady')
        active_flags = set()
        thing_words_end = {t.lower().split()[-1] for t in model.things if t.strip()}
        for pos, s in self.story.rule_strings:
            for f in re.findall(r"\b([A-Za-z0-9_\-]+)\s+is active\b", s):
                if f not in scenes and f.lower() not in thing_words_end:
                    active_flags.add(f)
        model.active_flags = sorted(active_flags)

        # 15. Extract either-or properties
        quips_lower = {q.lower() for q in quips}
        scenes_lower = {sc.lower() for sc in scenes}
        active_lower = {f.lower() for f in active_flags}
        things_lower = {t.lower() for t in model.things}
        rooms_lower = {r.lower() for r in model.rooms}
        doors_lower = {d.lower() for d in model.doors}
        kinds_lower = {k[0].lower() for k in model.custom_kinds}

        BAD_ADJ_WORD = re.compile(
            r"\b(which|that|who|whom|whose|what|where|when|why|how|is|are|was|were|"
            r"has|have|had|do|does|did|not|no|never|into|called|named)\b",
            re.IGNORECASE,
        )
        BAD_ADJ_PREFIX = re.compile(
            r"^(a|an|the|some|in|on|at|to|from|with|by|under|over|behind|through|about|for|"
            r"against|between|off|out|outside|carrying|wearing|holding|enclosed|other than|part of|new)\b",
            re.IGNORECASE,
        )

        def is_valid_adjective(cand: str) -> bool:
            cand = cand.strip()
            if not (len(cand) > 2 and 1 <= len(cand.split()) <= 5):
                return False
            if cand[0].isdigit() or re.search(r"\b(?:minute|second|hour|turn|day)s?\b", cand, re.IGNORECASE):
                return False
            if BAD_ADJ_WORD.search(cand) or BAD_ADJ_PREFIX.search(cand) or " by " in cand.lower():
                return False
            cand_low = cand.lower()
            if cand_low.startswith(("less than ", "greater than ", "more than ", "at least ", "at most ")) or re.search(r"\b\d+\b", cand_low):
                return False
            if cand_low in STANDARD_ADJS or cand_low in STANDARD_ACTIONS:
                return False
            if cand_low in quips_lower or cand_low in scenes_lower or cand_low in active_lower:
                return False
            if cand_low in things_lower or cand_low in rooms_lower or cand_low in doors_lower or cand_low in kinds_lower:
                return False
            if cand_low in all_kov_values:
                return False
            return True

        either_or = set()
        kind_eops: Dict[str, List[str]] = {}
        kind_eop_opps: Dict[str, Dict[str, str]] = {}
        for attr in self.story.custom_attributes.values():
            clean_attr = attr.replace("_", " ")
            if clean_attr in ("ambiguously plural",) or clean_attr.startswith(("new-", "new ")) or not is_valid_adjective(clean_attr):
                continue
            owner_raw = early_cond_owners.get(attr, cond_owners.get(attr, ""))
            owner_kind = ""
            if owner_raw.startswith("K") and "_" in owner_raw:
                owner_kind = canonical_kind_name(owner_raw, model.custom_kinds)
            elif owner_raw in model.rooms:
                owner_kind = model.rooms[owner_raw].kind.lower()
            elif owner_raw in model.things:
                owner_kind = model.things[owner_raw].kind.lower()
            elif any(clean_attr in getattr(rm, "can_be_conditions", []) for rm in model.rooms.values()):
                rm_with = next(rm for rm in model.rooms.values() if clean_attr in rm.can_be_conditions)
                owner_kind = rm_with.kind.lower()
            if owner_kind and owner_kind != "thing":
                lst = kind_eops.setdefault(owner_kind, [])
                if clean_attr not in lst:
                    lst.append(clean_attr)
            else:
                either_or.add(clean_attr)

        for pos, s in self.story.rule_strings:
            for m in re.finditer(r"\b(?:is|is not|which is not|that is not)\s+([a-zA-Z0-9_\-]+able)\b", s):
                adj = m.group(1).lower()
                if adj not in ("wearable", "lockable", "openable", "enterable") and is_valid_adjective(adj):
                    either_or.add(adj)
            for m in re.finditer(r"\b(?:current\s+quip\s+is|quip\s+is)\s+(?:not\s+)?([a-zA-Z0-9_\-]+)\b", s):
                adj = m.group(1).lower()
                if adj.endswith("-ended") or adj in ("restrictive", "dead-ended", "weak"):
                    if is_valid_adjective(adj):
                        either_or.add(adj)
            for m in re.finditer(r"\b(?:discussing|examining)\s+(?:a|an)\s+([a-zA-Z0-9_\-]+(?:\s+[a-zA-Z0-9_\-]+)*)\s+quip\b", s):
                for word in m.group(1).lower().split():
                    if is_valid_adjective(word):
                        either_or.add(word)

        for pos, s in self.story.rule_strings:
            clauses = re.split(r"\b(?:when|while|for|if|and|or|during|before|after)\b|:|,|\.", s)
            for cl in clauses:
                cl = cl.strip()
                m = re.search(r"\b(?:is not|is)\s+([a-zA-Z0-9_\-\s]+)", cl)
                if m:
                    rest = m.group(1).strip()
                    before = cl[:m.start()].strip().lower()
                    if before.endswith(("direction", "time", "number", "score", "location")):
                        continue
                    if is_valid_adjective(rest):
                        either_or.add(rest)

            for m in re.finditer(r"\b(?:who is|which is|that is)\s+([a-zA-Z0-9_\-\s]+)", s):
                raw = m.group(1).strip()
                rest = re.split(r"\b(?:when|while|where|during|before|after)\b|:|,|\.", raw)[0].strip()
                if is_valid_adjective(rest):
                    either_or.add(rest)

            # Adjectives before custom kind nouns (supporting both spaced and hyphenated forms)
            for k_name in sorted(kinds_lower):
                k_variants = {k_name}
                if " " in k_name:
                    k_variants.add(k_name.replace(" ", "-"))
                if "-" in k_name:
                    k_variants.add(k_name.replace("-", " "))
                s_low = s.lower()
                for kv in k_variants:
                    if kv not in s_low:
                        continue
                    adj_matches = [
                        m.group(1).lower()
                        for m in re.finditer(rf"\b(?:a|an)\s+([a-zA-Z0-9_\-]+)\s+{re.escape(kv)}\b", s, re.IGNORECASE)
                    ] + [
                        m.group(1).lower()
                        for m in re.finditer(rf"\b{re.escape(kv)}\s+(?:which|that)\s+is\s+(?:not\s+)?([a-zA-Z0-9_\-]+)\b", s, re.IGNORECASE)
                    ]
                    for adj in adj_matches:
                        if not is_valid_adjective(adj):
                            continue
                        owner_k = next(
                            (ek for ek in (k_name, k_name.replace("-", " "), k_name.replace(" ", "-")) if ek in kind_eops),
                            k_name,
                        )
                        existing_props = kind_eops.get(owner_k, [])
                        existing_opps = kind_eop_opps.get(owner_k, {})
                        if adj in {ep.lower() for ep in existing_props} or adj in {eo.lower() for eo in existing_opps.values()}:
                            continue
                        unpaired = [ep for ep in existing_props if ep not in existing_opps and ep.lower() not in existing_opps]
                        if len(unpaired) == 1:
                            kind_eop_opps.setdefault(owner_k, {})[unpaired[0]] = adj
                        elif len(unpaired) > 1:
                            morph = [
                                ep for ep in unpaired
                                if adj in (f"un{ep.lower()}", f"in{ep.lower()}", f"non-{ep.lower()}", f"dis{ep.lower()}")
                                or ep.lower() in (f"un{adj}", f"in{adj}", f"non-{adj}", f"dis{adj}")
                            ]
                            if len(morph) == 1:
                                kind_eop_opps.setdefault(owner_k, {})[morph[0]] = adj
                            else:
                                kind_eops.setdefault(owner_k, []).append(adj)
                        else:
                            kind_eops.setdefault(owner_k, []).append(adj)

            # Adjectives before built-in kind nouns: e.g. "a werespider-infested room", "an ascending labyrinth room"
            for k_name in {"room", "door", "person", "man", "woman", "thing", "container", "supporter", "monster", "hazard", "weapon", "armour"}:
                if k_name in s.lower():
                    for m in re.finditer(rf"\b(?:a|an)\s+([a-zA-Z0-9_\-]+)\s+{re.escape(k_name)}\b", s, re.IGNORECASE):
                        adj = m.group(1).lower()
                        if is_valid_adjective(adj):
                            either_or.add(adj)

            # Adjectives preceding known things: e.g. "the wakeful green-scaled wyvern"
            for t_lower in things_lower:
                if len(t_lower) >= 4 and t_lower in s.lower():
                    for m in re.finditer(rf"\b(?:the|a|an)\s+([a-zA-Z0-9_\-]+)\s+{re.escape(t_lower)}\b", s, re.IGNORECASE):
                        adj = m.group(1).lower()
                        if is_valid_adjective(adj):
                            either_or.add(adj)

            for m in re.finditer(r"\bsomething\s+([a-zA-Z0-9_\-\s]+)", s):
                raw = m.group(1).strip()
                rest = re.split(r"\b(?:while|when|where|during|in|on|at|before|after|with|to|from|by|for)\b|:|,|\.", raw)[0].strip()
                if is_valid_adjective(rest):
                    either_or.add(rest)

        model.kind_either_or_properties = kind_eops
        model.kind_either_or_opposites = kind_eop_opps
        kind_owned_set = {p.lower() for ps in kind_eops.values() for p in ps} | {
            o.lower() for opps in kind_eop_opps.values() for o in opps.values()
        }
        model.either_or_properties = sorted({p for p in either_or if is_valid_adjective(p) and p.lower() not in kind_owned_set})

        # Extract decision phrases from "when [phrase]"
        cond_phrases = set()
        for pos, s in self.story.rule_strings:
            for m in re.finditer(r"\bwhen\s+([a-zA-Z0-9_\-\s]+)", s):
                raw = m.group(1).strip()
                phrase = re.split(r"\b(?:and|or|while|during|before|after)\b|:|,|\.", raw)[0].strip()
                words = phrase.lower().split()
                if (
                    2 <= len(words) <= 5
                    and words[0] not in ("in", "on", "at", "we")
                    and "is" not in words
                    and "was" not in words
                    and "carries" not in words
                    and "carried" not in words
                    and "has" not in words
                    and phrase.lower() not in scenes_lower
                    and phrase.lower() not in things_lower
                    and phrase.lower() not in rooms_lower
                ):
                    cond_phrases.add(phrase)

            for m in re.finditer(r"\bthe\s+player\s+knows\s+([a-zA-Z0-9_\-]+)\b", s):
                target = m.group(1).strip()
                cond_phrases.add(f"the player knows {target}")
                if target.lower() not in things_lower and target.lower() not in kinds_lower and target.lower() not in all_kov_values:
                    model.things[target] = Thing(name=target, kind="thing")

        model.condition_phrases = sorted(cond_phrases)

        # 16. Extract player & thing numeric properties
        player_props = set()
        thing_props = set()
        thing_obj_props = set()
        has_rating = False
        for pos, s in self.story.rule_strings:
            if re.search(r"\brating of (?:the player|yourself)\b", s):
                has_rating = True
            for m in re.finditer(r"\b([a-zA-Z_]+)\s+of\s+(?:the\s+player|yourself)\b", s):
                prop = m.group(1).lower()
                if prop not in ["location", "rating", "holder", "parent", "child", "sibling", "name", "possessions", "number", "list", "scope", "capacity", "description", "printed name", "initial appearance"]:
                    player_props.add(prop)
            clauses = re.split(r"\b(?:when|while|and|or)\b", s)
            for cl in clauses:
                m = re.search(r"\b([a-zA-Z_]+)\s+of\s+(.+?)\s+(?:is|is not|>|<|is greater than|is less than)\s+\d+", cl)
                if m:
                    prop = m.group(1).lower()
                    subj = m.group(2).strip().lower()
                    if subj in ["the player", "yourself"]:
                        if prop not in ["location", "rating", "holder", "parent", "child", "sibling", "name", "possessions", "number", "list", "scope", "capacity", "description", "printed name", "initial appearance"]:
                            player_props.add(prop)
                    elif prop not in ["location", "rating", "holder", "parent", "child", "sibling", "name", "possessions", "number", "list"]:
                        thing_props.add(prop)
                m2 = re.search(r"\b([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)\s+of\s+(.+?)\s+is\s+([a-zA-Z0-9_\-\s]+)", cl)
                if m2:
                    prop = m2.group(1).lower().strip()
                    if prop.startswith("the "):
                        prop = prop[4:].strip()
                    subj = m2.group(2).strip().lower()
                    if subj in ["the player", "yourself", "player"]:
                        continue
                    if prop in ("instead", "before", "after", "check", "carry out", "report", "rule", "out", "none", "front", "ahead", "kind", "part", "not part", "location", "description", "holder", "parent", "child", "sibling", "printed name", "initial appearance", "capacity", "matching key", "name", "rating", "time"):
                        continue
                    val_str = m2.group(3).strip()
                    if val_str.lower().startswith(("less than", "greater than", "at least", "at most", "not ")):
                        continue
                    val = re.split(r"\b(?:for|when|while|if|which|that|who)\b|:|,|\.", val_str)[0].strip()
                    val_low = val.lower()
                    if val_low.startswith(("not ", "in ", "on ", "at ", "to ", "from ", "with ", "into ", "part of ", "after ", "before ", "greater ", "less ", "at least ", "at most ")):
                        continue
                    if val_low in STANDARD_ADJS or val_low in STANDARD_ACTIONS:
                        continue
                    val_kov = None
                    for kname, kvals in model.kinds_of_value.items():
                        if any(val.lower() == kv.lower() for kv in kvals):
                            val_kov = kname
                            break
                    if val_kov:
                        model.thing_kov_properties[prop] = val_kov
                    elif not val.isdigit() and 1 <= len(val.split()) <= 4:
                        if val.lower().startswith("part of "):
                            continue
                        thing_obj_props.add(prop)
                        either_or_lower = {p.lower() for p in either_or}
                        if val.lower() not in things_lower and val.lower() not in kinds_lower and val.lower() not in either_or_lower and val.lower() not in all_kov_values and val.lower() not in ["nothing", "it", "them"]:
                            model.things[val] = Thing(name=val, kind="thing")
                m3 = re.search(r"\b(?:is|is not)\s+(?:the\s+)?([a-zA-Z_]+(?:\s+[a-zA-Z_]+)?)\s+of\s+(.+?)\b", cl)
                if m3:
                    prop = m3.group(1).lower().strip()
                    subj = m3.group(2).strip().lower()
                    if subj in ["the player", "yourself", "player"]:
                        continue
                    if prop not in ["part", "not part", "location", "description", "holder", "parent", "child", "sibling", "printed name", "initial appearance", "capacity", "matching key", "name", "kind", "rating"]:
                        thing_obj_props.add(prop)
        thing_obj_props = {
            p for p in thing_obj_props
            if p not in player_props and p not in thing_props and p not in ("rating", "score", "time", "location")
        }
        model.player_properties = sorted(player_props)
        model.thing_properties = sorted(thing_props)
        model.thing_object_properties = sorted(thing_obj_props)
        model.has_rating_property = has_rating
        val_props_lower = {p.lower() for p in (player_props | thing_props | thing_obj_props)}
        entity_names_lower = (
            {r.lower() for r in model.rooms}
            | {d.lower() for d in model.doors}
            | {reg.lower() for reg in model.regions}
            | {t.lower() for t in model.things}
        )
        model.either_or_properties = [
            p for p in model.either_or_properties
            if (
                not p.lower().startswith("not ")
                and p.lower() not in val_props_lower
                and p.lower() not in entity_names_lower
                and p.lower() not in all_kov_values
                and p.lower() not in BUILTIN_THING_ADJS
                and p.lower() not in kind_owned_set
            )
        ]

        # 17. Extract variables
        var_names = set()
        truth_var_names = set()
        thing_var_names = set()
        time_var_names = set()
        RESERVED_VAR_NAMES = {
            "player", "yourself", "location", "item", "noun", "second noun",
            "score", "time of day", "turn count", "here", "it", "they", "them",
            "him", "her", "nothing", "true", "false", "story", "headline", "current quip", "holder",
            "current action", "action", "action name", "began", "started", "ended", "time since",
            "count", "letter", "turn", "message"
        }
        for pos, s in self.story.rule_strings:
            clauses = re.split(r"\b(?:when|while|and|or)\b", s)
            for cl in clauses:
                if "time since" in cl.lower():
                    continue
                # Truth state variables
                for m in re.finditer(r"\b(?:the\s+)?([a-zA-Z0-9_\-]+(?:\s+[a-zA-Z0-9_\-]+){0,3})\s+is\s+(true|false)\b", cl, re.IGNORECASE):
                    v = m.group(1).strip()
                    if (
                        v not in scenes and v not in quips and v not in active_flags and v not in either_or
                        and v.lower() not in RESERVED_VAR_NAMES
                        and v.lower() not in things_lower and v.lower() not in rooms_lower and v.lower() not in kinds_lower
                    ):
                        truth_var_names.add(v)

                # Number variables
                for m in re.finditer(r"\b(?:the\s+)?([a-zA-Z0-9_\-]+(?:\s+[a-zA-Z0-9_\-]+)?)\s+(?:is|is not|>|<|is greater than|is less than)\s+(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\b", cl, re.IGNORECASE):
                    v = m.group(1).strip()
                    if (
                        v not in scenes and v not in quips and v not in active_flags and v not in either_or
                        and v.lower() not in RESERVED_VAR_NAMES
                        and v.lower() not in things_lower and v.lower() not in rooms_lower and v.lower() not in kinds_lower
                    ):
                        var_names.add(v)

                for m in re.finditer(r"\bthe\s+([a-zA-Z0-9_\-\s]+?)\s+(?:is|is not|>|<|is greater than|is less than)\s+(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\b", cl, re.IGNORECASE):
                    v = m.group(1).strip()
                    if " of " in v:
                        continue
                    v_words = v.lower().split()
                    if not any(w in ("player", "yourself", "location", "rating", "score", "time", "holder", "of") for w in v_words):
                        if (
                            v not in scenes and v not in quips and v not in active_flags and v not in either_or
                            and v.lower() not in RESERVED_VAR_NAMES
                            and v.lower() not in things_lower and v.lower() not in rooms_lower and v.lower() not in kinds_lower
                        ):
                            var_names.add(v)
            for m in re.finditer(r"\bthe\s+(current|target|last)\s+([a-zA-Z0-9_\-]+)\s+is\b", s, re.IGNORECASE):
                cv = f"{m.group(1).lower()} {m.group(2).lower()}"
                if cv not in RESERVED_VAR_NAMES:
                    thing_var_names.add(cv)
            for m_t in re.finditer(r"\btime of day\s+is\s+(?:after|before|is)\s+(?:the\s+)?([a-zA-Z][a-zA-Z0-9_\-\s]*)", s, re.IGNORECASE):
                raw_tv = re.split(r"\b(?:when|while|and|or|if)\b|:|,|\.", m_t.group(1).strip())[0].strip()
                if (
                    raw_tv
                    and len(raw_tv.split()) <= 3
                    and raw_tv.lower() not in RESERVED_VAR_NAMES
                    and raw_tv.lower() not in things_lower
                    and not re.match(r"^\d+:\d+", raw_tv)
                ):
                    time_var_names.add(raw_tv)

        table_var_names = set()

        vars_list = [(v, "number that varies", "0") for v in sorted(var_names)]
        for tv in sorted(truth_var_names):
            vars_list.append((tv, "truth state that varies", "false"))
        for tv in sorted(thing_var_names):
            vars_list.append((tv, "thing that varies", "nothing"))
        for tv in sorted(time_var_names):
            vars_list.append((tv, "time that varies", "9:00 AM"))
        for tb in sorted(table_var_names):
            vars_list.append((tb, "table-name that varies", ""))
        model.variables = vars_list

        # 18. Extract custom actions
        custom_acts = dict(getattr(self.story, "action_arities", {}))
        model.out_of_world_actions = list(getattr(self.story, "out_of_world_actions", []))
        # From action_names
        for act in self.story.action_names:
            if act.startswith("A") and "_" in act:
                parts = act.split("_", 1)
                if parts[0][1:].isdigit():
                    clean = parts[1].replace("_", " ").lower()
                    if clean not in STANDARD_ACTIONS and clean not in custom_acts:
                        if re.search(r"\bit\s+(?:at|to|with|on|upon|into|from|for|under|behind)\b", clean):
                            custom_acts[clean] = "two things"
                        elif "it" in clean or "on" in clean or "to" in clean or "about" in clean or "for" in clean:
                            custom_acts[clean] = "one thing"
                        else:
                            custom_acts[clean] = "nothing"

        # Collect dynamically referenced NPC actors (e.g. from "asking <NPC> to try ...")
        npc_actors = set()
        for _, s in self.story.rule_strings:
            m_ask = re.search(r"\basking\s+(?:the\s+)?([a-zA-Z0-9_\-]+)\s+to\s+try\b", s, re.IGNORECASE)
            if m_ask:
                cand_npc = m_ask.group(1).strip()
                if cand_npc.lower() not in ("someone", "anyone", "anybody", "player", "yourself", "actor"):
                    npc_actors.add(cand_npc)
        for npc in npc_actors:
            if npc.lower() not in {t.lower() for t in model.things}:
                model.things[npc] = Thing(name=npc, kind="person")

        # Dynamic universe of known actor phrases
        obj_names = {getattr(t, "short_name", "").lower() for t in self.story.objects if getattr(t, "short_name", None)}
        the_obj_names = {"the " + name for name in obj_names}
        thing_names = {t.lower() for t in model.things}
        the_thing_names = {"the " + t for t in thing_names}
        the_npc = {"the " + a.lower() for a in npc_actors}
        known_actors = sorted(
            {"the player", "player", "yourself", "someone", "anyone", "anybody", "actor", "an actor",
             "an animal", "a animal", "an person", "a person", "an man", "a man", "an woman", "a woman",
             "the current interlocutor", "current interlocutor"}
            | obj_names
            | the_obj_names
            | thing_names
            | the_thing_names
            | {a.lower() for a in npc_actors}
            | the_npc
            | {k[0].lower() for k in model.custom_kinds}
            | {f"an {k[0].lower()}" for k in model.custom_kinds}
            | {f"a {k[0].lower()}" for k in model.custom_kinds},
            key=len,
            reverse=True
        )
        known_actors = [p for p in known_actors if p and p not in STANDARD_ACTIONS]

        # From rule_strings
        for pos, s in self.story.rule_strings:
            norm_s = s.strip().lower()
            if norm_s.endswith(" rulebook") or norm_s.endswith(" rule"):
                continue
            m_special = re.match(r"^(?:Instead of|Before|After|Check|Carry out|Report)\s+(?:trying\s+)?(a\s+[a-zA-Z0-9_\-]+(?:\s+[a-zA-Z0-9_\-]+)?|making\s+a\s+rumpus)\b", s, re.IGNORECASE)
            if m_special:
                act_special = m_special.group(1).strip()
                custom_acts[act_special] = "nothing"
                continue

            m_rule_start = re.match(r"^(?:Instead of|(?:Before|After|Check|Carry out|Report)(?:\s+of)?|Does the player mean)\s+(?:trying\s+)?", s, re.IGNORECASE)
            if not m_rule_start:
                continue

            rule_tail = s[m_rule_start.end():].strip()
            tail_low = rule_tail.lower()

            for cand in known_actors:
                if tail_low == cand or tail_low.startswith(cand + " "):
                    rule_tail = rule_tail[len(cand):].strip()
                    break

            if rule_tail.lower().startswith("trying "):
                rule_tail = rule_tail[7:].strip()

            tail_act_low = rule_tail.lower()
            if tail_act_low.startswith(("reading a command", "doing something", "doing anything")):
                continue

            matched_custom = None
            for c_act in sorted(custom_acts.keys(), key=len, reverse=True):
                if tail_act_low == c_act or tail_act_low.startswith(c_act + " ") or tail_act_low.startswith(c_act + ":"):
                    matched_custom = c_act
                    break

            if matched_custom:
                w = matched_custom
                base_w = matched_custom
                after = rule_tail[len(matched_custom):].strip()
            else:
                m_act = re.match(r"^([a-zA-Z0-9_\-]+)", rule_tail)
                if not m_act:
                    continue

                base_w = m_act.group(1).lower()
                after = rule_tail[m_act.end():].strip()

                if base_w in ("something", "anything", "nothing", "everything", "during", "rulebook", "the", "a", "an", "trying", "doing", "reading", "speech", "aimed", "directed", "jungle"):
                    continue
                if any(c.startswith(base_w + " ") for c in custom_acts):
                    continue

                if base_w == "saying":
                    m_say = re.match(r"^(hello\s+to|goodbye\s+to)\b", after)
                    if m_say:
                        w = f"saying {m_say.group(1)}"
                        custom_acts[w] = "one thing"
                        continue
                w = base_w
            m_turn = re.match(r"^([a-zA-Z0-9_\-]+)\s+for\s+the\s+[a-z0-9_\-]+\s+(?:turn|time)\b", after)
            if m_turn:
                if base_w in STANDARD_ACTIONS:
                    continue
                cand_sub = m_turn.group(1).lower()
                all_obj_words = {w for t in self.story.objects for w in getattr(t, 'short_name', '').lower().split() if len(w) > 2}
                all_obj_names = {getattr(t, 'short_name', '').lower() for t in self.story.objects if getattr(t, 'short_name', None)}
                if cand_sub not in things_lower and cand_sub not in all_obj_words and cand_sub not in all_obj_names:
                    w = f"{w} {m_turn.group(1)}"
                    after = after[len(m_turn.group(1)):].strip()
                    if w not in STANDARD_ACTIONS:
                        custom_acts[w] = "nothing"
                    continue

            prep_m = re.match(r"^(?:(it)\s+)?(to|about|for|from|with|at|on|upon|into|off|through|under|over|inside|behind|out|[a-z]+ly)\b", after)
            if prep_m:
                matched_prep = prep_m.group(2)
                if base_w in STANDARD_ACTIONS and not matched_prep.endswith("ly"):
                    continue
                it_str = "it " if prep_m.group(1) else ""
                w = f"{w} {it_str}{matched_prep}"
                after = after[prep_m.end():].strip()
            elif base_w in STANDARD_ACTIONS:
                continue

            if w in STANDARD_ACTIONS:
                continue

            if w not in ["rulebook", "the", "a", "an", "all", "some"]:
                if " it " in w:
                    custom_acts[w] = "two things"
                else:
                    has_arg = bool(after and not after.startswith(("when", "while", "where", "during", "in ", "for ", ":", ",", ".")))
                    if w not in custom_acts:
                        custom_acts[w] = "one thing" if has_arg else "nothing"
                    elif has_arg and custom_acts[w] == "nothing":
                        custom_acts[w] = "one thing"

        # Actions applying to two things (e.g. using it with, igniting it with, cutting it with, feeding it to)
        STANDARD_VERB_PARTICIPLES = {
            "taking", "dropping", "wearing", "looking", "examining",
            "searching", "opening", "closing", "locking", "unlocking",
            "switching", "asking", "saying", "listening", "smelling", "tasting",
            "entering", "exiting", "going", "reaching", "beginning", "ending",
            "trying", "doing", "quipping", "getting"
        }
        for _, s in self.story.rule_strings:
            if not re.match(r"^(?:Instead of|Before|After|Check|Carry out|Report)\b", s, re.IGNORECASE):
                continue
            head = re.split(r"\b(?:when|while|where|during|if|for the)\b|:|,|\.", s)[0].strip()
            for m in re.finditer(r"\b([a-zA-Z0-9_\-]+ing)\s+(?:the\s+|a\s+|an\s+|some\s+)?([a-zA-Z0-9_\-\'\s]+?)\s+\b(with|to|at|on|from|into)\b\s*(?:the\s+|a\s+|an\s+|some\s+)?([a-zA-Z0-9_\-]*)", head):
                verb = m.group(1).lower()
                first_noun = m.group(2).strip().lower()
                prep = m.group(3).lower()
                if verb in STANDARD_VERB_PARTICIPLES or verb.startswith("quip-"):
                    continue
                if re.search(r"\b(when|while|where|during|if|is|are|was|were|rule|rulebook|activity)\b", first_noun):
                    continue
                two_act = f"{verb} it {prep}"
                if two_act not in STANDARD_ACTIONS:
                    matched_kov = None
                    for kname, kvals in model.kinds_of_value.items():
                        if any(first_noun == kv.lower() for kv in kvals):
                            matched_kov = kname
                            break
                    if matched_kov:
                        custom_acts[two_act] = f"one {matched_kov} and one thing"
                        if verb in custom_acts and verb not in explicit_rule_actions:
                            custom_acts[verb] = f"one {matched_kov}"
                    else:
                        if two_act not in custom_acts or custom_acts[two_act] == "two things":
                            custom_acts[two_act] = "two things"
                    if verb in custom_acts and verb not in explicit_rule_actions and not matched_kov:
                        del custom_acts[verb]

        # Untying action
        if any(re.search(r"\buntying\b", s) for _, s in self.story.rule_strings):
            custom_acts["untying"] = "one thing"

        # Explicit digit-prefixed custom actions from rule headings (e.g. 2talking to)
        for pos, s in self.story.rule_strings:
            m = re.match(r"(?:Instead of|Before|After|Check|Carry out|Report)\s+(?:trying\s+)?([a-zA-Z0-9_\-]+(?:\s+(?:to|about|for|from|with|at|on|upon|into|off|through|under|over|inside|behind)\b)?)", s)
            if m:
                act_c = m.group(1).strip()
                if act_c and act_c[0].isdigit():
                    custom_acts[act_c] = "one thing"

        # Specific compound and special actions found in rules
        for special_act, arity in [
            ("asking for help", "nothing"),
            ("turning on tutorial mode", "nothing"),
            ("finding critical facts", "nothing"),
            ("swearing mildly", "nothing"),
            ("swearing obscenely", "nothing"),
            ("going home", "nothing"),
            ("going onward to", "one thing"),
        ]:
            if any(special_act in s.lower() for _, s in self.story.rule_strings):
                custom_acts[special_act] = arity
        if "going nowhere" in custom_acts:
            del custom_acts["going nowhere"]

        # Remove any action names that are actually entities, actors, or grammar keywords
        entity_names_lower = {t.lower() for t in model.things}
        for act in list(custom_acts.keys()):
            if (act in entity_names_lower and not act.endswith("ing")) or act in ("trying", "listing", "someone", "actor", "person", "the", "a", "an", "reading", "doing"):
                del custom_acts[act]

        # Restore explicit single-word actions if used directly in rules
        for act in explicit_rule_actions:
            if act not in STANDARD_ACTIONS and act not in custom_acts and act not in ("reading", "doing"):
                if act.endswith("ing") or act not in entity_names_lower:
                    if act not in ("trying", "listing", "someone", "actor", "person", "the", "a", "an", "reading", "doing"):
                        custom_acts[act] = "nothing"

        # Remove single-word action if prepositional or compound variant exists (unless explicitly targeted in grammar)
        for act in list(custom_acts.keys()):
            if " " in act:
                base = act.split()[0]
                if base in custom_acts and not any(t == base for _, t, _ in self.story.grammar_directives):
                    del custom_acts[base]

        # Reconcile truncated symbol table action names with rule headings
        for pos, s in self.story.rule_strings:
            m = re.match(r"(?:Instead of|Before|After|Check|Carry out|Report)\s+(?:trying\s+)?([a-zA-Z0-9_\-]+(?:\s+(?:it\s+about\s+the\s+[a-zA-Z0-9_\-]+|it\s+about|it\s+for|it\s+to|to|about|for|from|with|at|on|upon|into|off|through|under|over|inside|behind)\b)?)", s)
            if m:
                full_act = m.group(1).lower().strip()
                for cand in list(custom_acts.keys()):
                    if cand != full_act and full_act.startswith(cand) and cand not in explicit_rule_actions:
                        orig_arity = custom_acts.pop(cand)
                        if full_act not in custom_acts:
                            custom_acts[full_act] = orig_arity
                        elif orig_arity != "nothing" and custom_acts[full_act] == "nothing":
                            custom_acts[full_act] = orig_arity
                        for u in model.understand_directives:
                            if u.target.lower() == cand.lower():
                                u.target = full_act

        # Arity refinement for topic actions and visible thing actions
        for act in list(custom_acts.keys()):
            base = act.split()[0]
            if any(re.search(rf"\b{re.escape(base)}\s+\"[^\"]+\"", s, re.IGNORECASE) for _, s in self.story.rule_strings):
                if " " in act:
                    custom_acts[act] = "one topic and one thing"
                else:
                    custom_acts[act] = "one topic"
            elif any(re.search(rf"\b{re.escape(act)}\s+(?:a\s+)?topic\b", s, re.IGNORECASE) for _, s in self.story.rule_strings):
                custom_acts[act] = "one topic"
            elif any(re.search(rf"\b{re.escape(act)}\s+the\s+current\b", s, re.IGNORECASE) for _, s in self.story.rule_strings):
                custom_acts[act] = "one visible thing"
            elif any(re.search(rf"\b{re.escape(act)}\s+(?:the\s+|a\s+|an\s+)?([A-Z][a-zA-Z0-9_\-\'\s]+)", s) for _, s in self.story.rule_strings):
                for _, s in self.story.rule_strings:
                    m = re.search(rf"\b{re.escape(act)}\s+(?:the\s+|a\s+|an\s+)?([A-Z][a-zA-Z0-9_\-\'\s]+)", s)
                    if m:
                        cand = m.group(1).split()[0].lower()
                        if any(cand == r.lower() or r.lower().startswith(cand) for r in model.rooms):
                            custom_acts[act] = "one visible thing"
                            break

        if model.custom_quips:
            custom_acts["quipping"] = "nothing"
        if "listing" in custom_acts:
            del custom_acts["listing"]

        # Reconcile custom action arity from grammar directives
        target_max_args = {}
        target_has_text = set()
        target_has_number = set()
        target_has_any = set()
        for phrase, raw_target, cond in self.story.grammar_directives:
            target = raw_target
            for cand in custom_acts:
                if cand.startswith(raw_target) or raw_target.startswith(cand):
                    target = cand
                    break
            if target in custom_acts:
                num_args = len(re.findall(r"\[.*?\]", phrase))
                target_max_args[target] = max(target_max_args.get(target, 0), num_args)
                pl = phrase.lower()
                if "[text]" in pl:
                    target_has_text.add(target)
                if "[number]" in pl:
                    target_has_number.add(target)
                if "[any " in pl:
                    target_has_any.add(target)

        # Collect actions that are used with an argument in rule headings
        actions_with_rule_args = set()
        for pos, s in self.story.rule_strings:
            for act in custom_acts:
                if re.match(
                    rf"^(?:Instead of|Before|After|Check|Carry out|Report)\s+(?:trying\s+)?{re.escape(act)}\s+(?:the\s+|a\s+|an\s+|some\s+|someone\b|something\b|[A-Z])",
                    s,
                    re.IGNORECASE,
                ):
                    actions_with_rule_args.add(act.lower())

        story_arities = getattr(self.story, "action_arities", {})
        target_text_second = {
            t for phrase, rt, _ in self.story.grammar_directives
            for t in [next((c for c in custom_acts if c.startswith(rt) or rt.startswith(c)), rt)]
            if t in custom_acts and "[text]" in phrase.lower() and re.search(r"\[(?:some|any)[^\]]+\].*\[text\]", phrase, re.I)
        }
        for target, max_args in target_max_args.items():
            if target in target_has_text:
                if max_args == 1:
                    custom_acts[target] = "one topic"
                else:
                    custom_acts[target] = "one thing and one topic" if target in target_text_second else "one topic and one thing"
                continue
            if target in target_has_number and max_args == 1:
                custom_acts[target] = "one number"
                continue
            if target in target_has_any and max_args == 1:
                custom_acts[target] = "one visible thing"
                continue
            if target in story_arities:
                custom_acts[target] = story_arities[target]
                continue
            if max_args == 0:
                if target not in actions_with_rule_args and custom_acts[target] not in ("one topic", "one topic and one thing"):
                    custom_acts[target] = "nothing"
            elif max_args == 1:
                if custom_acts[target] not in ("one topic", "one topic and one thing") and " and one " not in custom_acts[target]:
                    custom_acts[target] = "one thing"
            elif max_args >= 2:
                if custom_acts[target] != "one topic and one thing" and " and one " not in custom_acts[target]:
                    custom_acts[target] = "two things"

        model.custom_actions = sorted(custom_acts.items())


        # 19. Synthesize missing rooms referenced in rules
        regions_lower = {reg.lower() for reg in model.regions}
        all_kinds_lower = {k[0].lower() for k in model.custom_kinds} | {"room", "labyrinth room", "marsh room", "shoreline room"}

        def _add_or_upgrade_room(clean_r: str) -> None:
            cr_low = clean_r.lower()
            if not cr_low or cr_low in ["the", "a", "an", "here", "room", "location", "it", "them"] or cr_low in {t.lower() for t in model.things} or cr_low in regions_lower or cr_low in STANDARD_ADJS or cr_low in all_kinds_lower:
                return
            words = clean_r.split()
            if len(words) > 5 or any(w in ["is", "was", "are", "were", "closed", "open", "locked", "presence"] for w in words):
                return
            for existing_rm in list(model.rooms.keys()):
                ex_low = existing_rm.lower()
                if clean_r.lower() == ex_low:
                    return
                ex_base = ex_low[:-5].strip() if ex_low.endswith(" room") else ex_low
                if (
                    clean_r.lower() == f"{ex_low} room"
                    or clean_r.lower().startswith(ex_low + " ")
                    or (len(ex_low) >= 7 and clean_r.lower().startswith(ex_low))
                    or (len(ex_base) >= 6 and clean_r.lower().startswith(ex_base))
                ):
                    if len(clean_r) > len(existing_rm):
                        room_rename_map[existing_rm] = clean_r
                        rm_obj = model.rooms.pop(existing_rm)
                        rm_obj.name = clean_r
                        model.rooms[clean_r] = rm_obj
                        if model.player and model.player.start_location == existing_rm:
                            model.player.start_location = clean_r
                        for d in model.doors.values():
                            if d.room_a == existing_rm:
                                d.room_a = clean_r
                            if d.room_b == existing_rm:
                                d.room_b = clean_r
                        for ro in model.rooms.values():
                            for edir, edest in list(ro.exits.items()):
                                if edest == existing_rm:
                                    ro.exits[edir] = clean_r
                        for th in model.things.values():
                            if th.location == existing_rm:
                                th.location = clean_r
                            if existing_rm in th.backdrop_rooms:
                                th.backdrop_rooms = [clean_r if r_b == existing_rm else r_b for r_b in th.backdrop_rooms]
                    return
            if is_zcode and model.rooms:
                return
            model.rooms[clean_r] = Room(name=clean_r)
            for t_name in list(model.things.keys()):
                if t_name.lower() == clean_r.lower():
                    del model.things[t_name]

        for pos, s in self.story.rule_strings:
            for m in re.finditer(r"\bplayer is in\s+([a-zA-Z0-9_\-\'\s]+)", s):
                raw = m.group(1).strip()
                r = re.split(r"\b(?:when|while|for|if|and|or|with)\b|:|,|\.|\(", raw)[0].strip()
                clean_r = r.lower()
                if clean_r.startswith(("the ", "a ", "an ")):
                    clean_r = clean_r.split(" ", 1)[1]
                _add_or_upgrade_room(clean_r)

            for m in re.finditer(r"\bgoing\s+(?:[a-zA-Z_\-]+\s+)?(?:to|from)\s+([a-zA-Z0-9_\-\'\s]+)", s):
                raw = m.group(1).strip()
                r = re.split(r"\b(?:when|while|for|if|and|or|with|from|to)\b|:|,|\.|\(", raw)[0].strip()
                is_indefinite = r.lower().startswith(("a ", "an "))
                clean_r = r.lower()
                if clean_r.startswith(("the ", "a ", "an ")):
                    clean_r = clean_r.split(" ", 1)[1]
                if is_indefinite and any(clean_r == k or clean_r.endswith(" " + k) for k in all_kinds_lower):
                    continue
                _add_or_upgrade_room(clean_r)

            for m in re.finditer(r"\bfrom\s+the\s+([A-Z][a-zA-Z0-9_\-\'\s]+)", s):
                raw = m.group(1).strip()
                r = re.split(r"\b(?:when|while|for|if|and|or|with)\b|:|,|\.|\(", raw)[0].strip()
                clean_r = r.lower()
                _add_or_upgrade_room(clean_r)

            for m in re.finditer(r"\bin\s+(?:the\s+)?([A-Za-z0-9_\-\'\s]+?\broom\b)", s):
                raw = m.group(1).strip()
                r = re.split(r"\b(?:when|while|for|if|and|or|with)\b|:|,|\.|\(", raw)[0].strip()
                clean_r = r.lower()
                if clean_r not in ("a dark room", "a lit room", "a visited room", "an unvisited room", "a room", "the room", "dark room", "lit room", "visited room", "unvisited room"):
                    _add_or_upgrade_room(clean_r)

            for m in re.finditer(r"\bgoing\s+(?:up|down|north|south|east|west|northeast|northwest|southeast|southwest|in|out|inside|outside)\s+in\s+(?:the\s+)?([A-Z][a-zA-Z0-9_\-\'\s]+)", s):
                raw = m.group(1).strip()
                r = re.split(r"\b(?:when|while|for|if|and|or|with)\b|:|,|\.|\(", raw)[0].strip()
                clean_r = r.lower()
                _add_or_upgrade_room(clean_r)

            for m in re.finditer(r"\bthe\s+([a-zA-Z0-9_\-]+)\s+door\b", s, re.IGNORECASE):
                cand_door = f"{m.group(1).lower()} door"
                if cand_door not in ("closed door", "open door", "locked door", "unlocked door"):
                    if not any(cand_door == d.lower() or cand_door.replace("-", " ") in d.lower().replace("-", " ") or d.lower().replace("-", " ") in cand_door.replace("-", " ") for d in model.doors):
                        model.doors[cand_door] = Door(name=cand_door)
                        for t_name in list(model.things.keys()):
                            if t_name.lower() == cand_door:
                                del model.things[t_name]

            for m in re.finditer(r"\bgoing through\s+(?:the\s+|a\s+|an\s+)?([a-zA-Z0-9_\-\'\s]+)", s):
                raw = m.group(1).strip()
                d_name = re.split(r"\b(?:when|while|for|if|and|or|with|during|where)\b|:|,|\.|\(", raw)[0].strip()
                if d_name:
                    clean_d = d_name.lower()
                    if clean_d.startswith(("the ", "a ", "an ")):
                        clean_d = clean_d.split(" ", 1)[1]
                    if clean_d in ("door", "doors", "closed door", "open door", "locked door", "unlocked door") or (clean_d.endswith(" door") and clean_d.split()[0] in ("closed", "open", "locked", "unlocked")):
                        continue
                    if not any(clean_d == d.lower() or clean_d.replace("-", " ") in d.lower().replace("-", " ") or d.lower().replace("-", " ") in clean_d.replace("-", " ") for d in model.doors):
                        model.doors[d_name] = Door(name=d_name)
                    for t_name in list(model.things.keys()):
                        if t_name.lower() == clean_d:
                            del model.things[t_name]

            # Location clauses like "Instead of swimming in the Deep Pool Environs"
            for m in re.finditer(r"\b(?:in|into)\s+the\s+([A-Z][a-zA-Z0-9_\-\'\s]+)", s):
                raw = m.group(1).strip()
                r = re.split(r"\b(?:when|while|for|if|and|or|in the presence)\b|:|,|\.", raw)[0].strip()
                clean_r = r.strip()
                clean_r_low = clean_r.lower()
                things_lower = {t.lower() for t in model.things}
                rooms_lower = {rm.lower() for rm in model.rooms}
                doors_lower = {d.lower() for d in model.doors}
                regions_lower = {reg.lower() for reg in model.regions}
                all_kinds_lower = {k[0].lower() for k in model.custom_kinds} | {"room", "labyrinth room", "marsh room", "shoreline room"}
                if (
                    clean_r_low
                    and not clean_r_low.startswith("table of")
                    and clean_r_low not in doors_lower
                ):
                    _add_or_upgrade_room(clean_r)

            for m in re.finditer(r"\blocation is\s+(?:the\s+)?([a-zA-Z0-9_\-\'\s]+)", s):
                raw = m.group(1).strip()
                r = re.split(r"\b(?:when|while|for|if|and|or|during)\b|:|,|\.", raw)[0].strip()
                clean_r = r.lower()
                if clean_r.startswith(("the ", "a ", "an ")):
                    clean_r = clean_r.split(" ", 1)[1]
                _add_or_upgrade_room(clean_r)

        # 20. Synthesize missing things referenced in rules (and upgrade truncated Z-code object names)
        obj_rename_map: Dict[str, str] = {}
        kinds_lower = {
            v for k, _ in model.custom_kinds
            for v in (k.lower(), k.lower().replace(" ", "-"), k.lower().replace("-", " "))
        }
        I7_KINDS = {
            "thing", "things", "door", "doors", "room", "rooms", "container", "containers",
            "supporter", "supporters", "person", "persons", "people", "man", "men",
            "woman", "women", "animal", "animals", "backdrop", "backdrops", "device", "devices",
            "vehicle", "vehicles", "region", "regions", "direction", "directions", "quip", "quips",
            "object", "objects", "item", "items"
        }
        all_dict_words = {w.lower() for o in getattr(self.story, "objects", []) for w in getattr(o, "dict_words", [])}
        either_or_prefixes = (
            tuple(f"{p.lower()} " for p in model.either_or_properties)
            + tuple(f"{p.lower()} " for ps in model.kind_either_or_properties.values() for p in ps)
            + tuple(f"{o.lower()} " for opps in model.kind_either_or_opposites.values() for o in opps.values())
            + tuple(f"{c.lower()} " for c in self.story.custom_attributes.values())
        )
        standard_meta_nouns = {"inventory", "command", "score", "turns", "wait", "look", "rules", "objects", "transcript", "room", "thing", "fixed", "present", "absent", "location"}

        def _upgrade_zcode_entity(cand: str) -> bool:
            cand_l = cand.lower()
            if (
                not cand_l
                or " " in cand_l and len(cand_l.split()) > 3
                or cand_l in {r.lower() for r in model.rooms}
                or cand_l in {p.lower() for p in model.either_or_properties}
                or cand_l in kinds_lower
                or cand_l in I7_KINDS
                or cand_l in STANDARD_ACTIONS
            ):
                return False
            for d_key in list(model.doors.keys()):
                dk_l = d_key.lower()
                if len(dk_l) >= 7 and len(cand_l) > len(dk_l) and cand_l.startswith(dk_l) and " " not in cand_l:
                    if cand_l not in {x.lower() for x in model.doors}:
                        d_obj = model.doors.pop(d_key)
                        d_obj.name = cand_l
                        model.doors[cand_l] = d_obj
                        for rm_o in model.rooms.values():
                            for ed, ev in list(rm_o.exits.items()):
                                if ev == d_key:
                                    rm_o.exits[ed] = cand_l
                        for ud in model.understand_directives:
                            if ud.target == d_key:
                                ud.target = cand_l
                        obj_rename_map[d_key] = cand_l
                    return True
            for t_key in list(model.things.keys()):
                tk_l = t_key.lower()
                if (
                    (tk_l.endswith("-") or len(tk_l) == 9)
                    and len(cand_l) > len(tk_l)
                    and cand_l.startswith(tk_l)
                    and " " not in cand_l
                ):
                    if cand_l not in {x.lower() for x in model.things}:
                        t_obj = model.things.pop(t_key)
                        t_obj.name = cand_l
                        model.things[cand_l] = t_obj
                        for ot in model.things.values():
                            if ot.location == t_key:
                                ot.location = cand_l
                            if getattr(ot, "part_of", None) == t_key:
                                ot.part_of = cand_l
                            if ot.matching_key == t_key:
                                ot.matching_key = cand_l
                        for d_o in model.doors.values():
                            if d_o.matching_key == t_key:
                                d_o.matching_key = cand_l
                        for ud in model.understand_directives:
                            if ud.target == t_key:
                                ud.target = cand_l
                        obj_rename_map[t_key] = cand_l
                    return True
            return False

        for pos, s in self.story.rule_strings:
            for pat in [
                r"\b(?:taking or pushing or pulling or turning|switching on or switching off|switching off or switching on|opening or closing|closing or opening|locking or unlocking|unlocking or locking|pushing or pulling|pulling or pushing|pushing or turning|turning or pushing|taking or pushing|eating or drinking|switching on|switching off|taking off|hinting about|looking toward|looking under|taking|examining|giving|climbing|using|opening|closing|locking|unlocking|touching|dropping|putting|inserting|removing|searching|wearing|fitting|eating|drinking|tasting|consuming|smelling|burning|attacking|rubbing|pulling|pushing|turning|entering|filling|consulting|scrying|reading|blowing|switching|mentioning)\s+(?:the\s+|a\s+|an\s+|some\s+)?([a-zA-Z0-9_\-\'\s]+)",
                r"\bto try\s+(?:consuming|drinking|eating|taking|examining|touching|kissing|rubbing)\s+(?:the\s+|a\s+|an\s+|some\s+)?([a-zA-Z0-9_\-\'\s]+)",
                r"\bin the presence of\s+(?:the\s+|a\s+|an\s+|some\s+)?([a-zA-Z0-9_\-\'\s]+)",
                r"\b(?:with|to|into|on)\s+(?:the\s+|a\s+|an\s+|some\s+)?([a-zA-Z0-9_\-\'\s]+)",
                r"\bthe\s+current\s+[a-zA-Z0-9_\-]+\s+is\s+([a-zA-Z0-9_\-\'\s]+)"
            ]:
                for m in re.finditer(pat, s):
                    raw = m.group(1).strip()
                    raw_clean = raw.split('"')[0].strip()
                    item = re.split(r"\b(?:when|while|during|where|for|if|and|or|with|to|into|on|from|in|by|at|that|about|which|who|whom|through|listed)\b|:|,|\.", raw_clean)[0].strip()
                    item = re.sub(r"\s+(?:for\s+)?the\s+(?:first|second|third)\s+time$", "", item, flags=re.IGNORECASE).strip()
                    if item.lower().startswith(("the ", "a ", "an ", "some ")):
                        item = item.split(" ", 1)[1]
                    if item.lower().startswith("trying "):
                        item = item[7:].strip()
                    if (
                        any(item.lower().startswith(p) for p in ("under ", "behind ", "inside ", "outside ", "part of ", "trying ", "try ", "not ", "something", "someone", "anything", "everything", "nothing", "scope"))
                        or any(item.lower().endswith(p) for p in (" something", " someone", " nothing", " anything", " everything", " worn", " held", " carried", " enclosed", " touched", " scope"))
                        or " to try " in raw_clean.lower()
                        or "asking someone to try" in raw_clean.lower()
                    ):
                        continue
                    if is_zcode and (model.things or model.doors):
                        _upgrade_zcode_entity(item)
                        if model.things:
                            continue
                    item_clean_low = item.lower()
                    if item_clean_low.startswith("the "):
                        item_clean_low = item_clean_low[4:]
                    if item_clean_low.startswith(("try ", "trying ", "ask ", "asking ", "say ", "saying ", "tell ", "telling ", "answer ", "answering ", "swear ", "swearing ", "do ", "doing ")):
                        continue
                    # Skip if item is already a multi-word suffix/substring of an existing thing or vice versa
                    if any(item_clean_low in t.lower().split() or item_clean_low in t.lower() for t in model.things):
                        continue
                    words = item_clean_low.split()
                    if not words:
                        continue
                    if words[-1] in I7_KINDS or words[-1] in kinds_lower:
                        if "'s " not in item and (len(words) > 1 or words[-1] in ("thing", "things", "item", "items", "door", "room", "direction")):
                            continue
                    if any(item_clean_low.startswith(p) for p in ("closed ", "open ", "locked ", "unlocked ", "dark ", "lit ", "lighted ", "empty ", "other than ", "trying ", "part of ", "carried by ", "worn by ", "such as ")):
                        continue
                    if any(item_clean_low.startswith(p) for p in either_or_prefixes):
                        continue
                    if item_clean_low in standard_meta_nouns:
                        continue
                    if item_clean_low.endswith("ing") or item_clean_low in STANDARD_ACTIONS:
                        continue
                    if any(item_clean_low == (r[4:].lower() if r.lower().startswith("the ") else r.lower()) for r in model.rooms):
                        continue
                    rooms_lower = {r.lower() for r in model.rooms}
                    things_lower = {t.lower() for t in model.things}
                    doors_lower = {d.lower() for d in model.doors}
                    regions_lower = {reg.lower() for reg in model.regions}
                    if (
                        item and len(words) <= 4
                        and item.lower() not in ["it", "them", "nothing", "something", "someone", "anything", "everything", "yourself", "player", "storage"]
                        and item.lower() not in BUILTIN_NAMES
                        and item.lower() not in things_lower
                        and item.lower() not in kinds_lower
                        and item.lower() not in rooms_lower
                        and item.lower() not in doors_lower
                        and item.lower() not in regions_lower
                        and item_clean_low not in regions_lower
                        and item.lower() not in all_kov_values
                        and not any(item_clean_low == (reg[4:].lower() if reg.lower().startswith("the ") else reg.lower()) for reg in regions_lower)
                        and item.lower() not in {p.lower() for p in model.either_or_properties}
                        and not any(r == item.lower() or r.replace("-", " ") == item.lower().replace("-", " ") for r in rooms_lower)
                        and not any(d == item.lower() or d.replace("-", " ") == item.lower().replace("-", " ") or item.lower() in d for d in doors_lower)
                        and not any(item.lower() == a[0].lower() or a[0].lower().endswith(" " + item.lower()) for a in model.custom_actions)
                        and not any(item.lower() == d for d in STANDARD_DIRECTIONS)
                        and not item.lower().endswith(" room")
                        and item.split()[0].lower() not in {p.lower() for p in model.either_or_properties} | {"ruined", "whole", "snoring", "silent", "lit", "unlit"}
                    ):
                        matched_verb = m.group(0).split()[0].lower()
                        if "switch" in matched_verb:
                            kind = "device"
                        elif "on " in s and (f"on the {item}" in s or f"on {item}" in s):
                            kind = "supporter"
                        else:
                            kind = "thing"
                        is_proper = not raw.lower().startswith(("the ", "a ", "an ", "some ")) and not item.lower().startswith(("the ", "a ", "an ", "some "))
                        model.things[item] = Thing(name=item, kind=kind, is_proper_named=is_proper)

        # 21. Extract author-defined tables
        try:
            raw = getattr(self.story, "raw_data", b"")
            if len(raw) > 64 and raw[0] in (3, 4, 5, 6, 7, 8):
                from uninform.tables import extract_tables_from_zcode
                model.tables = extract_tables_from_zcode(self.story)
            else:
                from uninform.tables import extract_tables_from_glulx
                model.tables = extract_tables_from_glulx(self.story)
        except Exception:
            pass

        # Reconcile table column names from rule references like "a display listed in the Table of Archivist Reactions"
        for pos, s in self.story.rule_strings:
            for m in re.finditer(r"\b(?:a|an)\s+([a-zA-Z0-9_\-]+)\s+(?:listed\s+in|in)\s+(?:the\s+)?(Table\s+of\s+[a-zA-Z0-9_\-\s]+)", s, re.IGNORECASE):
                col_name = m.group(1).strip().lower()
                raw_tbl = m.group(2).strip()
                tbl_name = re.split(r"\b(?:to|about|for|from|with|at|when|while|if)\b|:|,|\.", raw_tbl)[0].strip()
                matched_tbl = None
                for tbl in model.tables:
                    if tbl.name.lower() == tbl_name.lower():
                        matched_tbl = tbl
                        break
                if not matched_tbl:
                    col_type = "topic" if col_name == "topic" else ("a thing" if col_name == "display" else "text")
                    val = '"something"' if col_type in ("topic", "text") else "the player"
                    matched_tbl = Table(name=tbl_name, columns=[TableColumn(name=col_name, col_type=col_type, values=[val])])
                    model.tables.append(matched_tbl)
                if matched_tbl.columns:
                    matched_tbl.columns[0].name = col_name
                    if col_name == "topic":
                        matched_tbl.columns[0].col_type = "topic"
                        matched_tbl.columns[0].values = [f'"topic-{i+1}"' if not str(v).startswith('"') else v for i, v in enumerate(matched_tbl.columns[0].values)]
                    elif col_name == "display":
                        matched_tbl.columns[0].col_type = "a thing"
                        matched_tbl.columns[0].values = [str(v).strip('"') for v in matched_tbl.columns[0].values]

        # 21b. Extract custom relations from Rel_Record structures in RAM
        if is_zcode and self.story.raw_data:
            raw_b = self.story.raw_data
            rel_sig = b"\x05\x0d\x00\x1e\x7f\xff\xff\xff\xff\xff"
            r_pos = 0
            rel_idx = 0
            while True:
                r_pos = raw_b.find(rel_sig, r_pos)
                if r_pos == -1 or r_pos + 22 > len(raw_b):
                    break
                if rel_idx >= 17:  # After the 17 built-in Standard Rules relations
                    name_p = struct.unpack(">H", raw_b[r_pos+10:r_pos+12])[0]
                    data_addr = struct.unpack(">H", raw_b[r_pos+14:r_pos+16])[0]
                    decl_p = struct.unpack(">H", raw_b[r_pos+20:r_pos+22])[0]
                    rel_name = self.story.all_strings.get(name_p * scale, "")
                    decl_str = self.story.all_strings.get(decl_p * scale, "")
                    edges: List[Tuple[str, str]] = []
                    if 0 < data_addr < 256:
                        for o in self.story.objects:
                            if data_addr in o.properties and o.properties[data_addr].words:
                                rhs_id = o.properties[data_addr].words[0]
                                if rhs_id in self.objects_by_addr:
                                    rhs_name = self.objects_by_addr[rhs_id].short_name or self.objects_by_addr[rhs_id].hardware_name
                                    lhs_name = o.short_name or o.hardware_name
                                    if lhs_name and rhs_name and rhs_name.lower() != "blank":
                                        if re.search(r"\brelates\s+one\b.+?\bto\s+various\b", decl_str, re.I):
                                            edges.append((rhs_name, lhs_name))
                                        else:
                                            edges.append((lhs_name, rhs_name))
                    elif data_addr >= 256 and data_addr + 14 < len(raw_b):
                        ik_prop = struct.unpack(">H", raw_b[data_addr:data_addr+2])[0]
                        ik2_prop = struct.unpack(">H", raw_b[data_addr+2:data_addr+4])[0]
                        dom1 = struct.unpack(">H", raw_b[data_addr+4:data_addr+6])[0]
                        dom2 = struct.unpack(">H", raw_b[data_addr+6:data_addr+8])[0]
                        idx1_to_obj = {}
                        idx2_to_obj = {}
                        for o in self.story.objects:
                            if ik_prop in o.properties and o.properties[ik_prop].words:
                                idx1_to_obj[o.properties[ik_prop].words[0]] = o.short_name or o.hardware_name
                            if ik2_prop in o.properties and o.properties[ik2_prop].words:
                                idx2_to_obj[o.properties[ik2_prop].words[0]] = o.short_name or o.hardware_name
                        is_sym = "each other" in decl_str.lower()
                        for i1 in range(dom1):
                            for i2 in range((i1 + 1) if is_sym else 0, dom2):
                                bit_num = i1 * dom2 + i2
                                w_off = data_addr + 16 + (bit_num // 16) * 2
                                if w_off + 2 <= len(raw_b):
                                    w_val = struct.unpack(">H", raw_b[w_off:w_off+2])[0]
                                    if w_val & (1 << (bit_num % 16)):
                                        if i1 in idx1_to_obj and i2 in idx2_to_obj:
                                            l_n = "the player" if idx1_to_obj[i1] == "yourself" else idx1_to_obj[i1]
                                            r_n = "the player" if idx2_to_obj[i2] == "yourself" else idx2_to_obj[i2]
                                            edges.append((l_n, r_n))
                    if decl_str:
                        model.custom_relations.append((rel_name, decl_str, edges))
                rel_idx += 1
                r_pos += 22

        elif not is_zcode and self.story.raw_data and self.story.raw_data.startswith(b"Glul"):
            raw_b = self.story.raw_data
            rel_sig_g = struct.pack(">IIIII", 0x060D0000, 0x1E, 0x7FFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
            r_pos = self.story.ramstart
            rel_idx = 0
            while True:
                r_pos = raw_b.find(rel_sig_g, r_pos)
                if r_pos == -1 or r_pos + 44 > len(raw_b):
                    break
                if rel_idx >= 17:
                    name_p, _perms, data_addr, _kd, _handler, decl_p = struct.unpack(">IIIIII", raw_b[r_pos+20:r_pos+44])
                    rel_name = self.story.all_strings.get(name_p, "")
                    decl_str = self.story.all_strings.get(decl_p, "")
                    edges_g: List[Tuple[str, str]] = []
                    if 0 < data_addr < 0x1000:
                        for o in self.story.objects:
                            if data_addr in o.properties and o.properties[data_addr].words:
                                rhs_id = o.properties[data_addr].words[0]
                                if rhs_id in self.objects_by_addr:
                                    rhs_name = self.objects_by_addr[rhs_id].short_name or self.objects_by_addr[rhs_id].hardware_name
                                    lhs_name = o.short_name or o.hardware_name
                                    if lhs_name and rhs_name and rhs_name.lower() != "blank":
                                        if re.search(r"\brelates\s+one\b.+?\bto\s+various\b", decl_str, re.I):
                                            edges_g.append((rhs_name, lhs_name))
                                        else:
                                            edges_g.append((lhs_name, rhs_name))
                    elif self.story.ramstart <= data_addr < len(raw_b) - 32:
                        ik_prop, ik2_prop, dom1, dom2 = struct.unpack(">IIII", raw_b[data_addr:data_addr+16])
                        if 0 < dom1 <= 512 and 0 < dom2 <= 512:
                            idx1_to_obj = {}
                            idx2_to_obj = {}
                            for o in self.story.objects:
                                if ik_prop in o.properties and o.properties[ik_prop].words:
                                    idx1_to_obj[o.properties[ik_prop].words[0]] = o.short_name or o.hardware_name
                                if ik2_prop in o.properties and o.properties[ik2_prop].words:
                                    idx2_to_obj[o.properties[ik2_prop].words[0]] = o.short_name or o.hardware_name
                            is_sym = "each other" in decl_str.lower()
                            for i1 in range(dom1):
                                for i2 in range((i1 + 1) if is_sym else 0, dom2):
                                    bit_num = i1 * dom2 + i2
                                    w_off = data_addr + 32 + (bit_num // 32) * 4
                                    if w_off + 4 <= len(raw_b):
                                        w_val = struct.unpack(">I", raw_b[w_off:w_off+4])[0]
                                        if w_val & (1 << (bit_num % 32)):
                                            if i1 in idx1_to_obj and i2 in idx2_to_obj:
                                                l_n = "the player" if idx1_to_obj[i1] == "yourself" else idx1_to_obj[i1]
                                                r_n = "the player" if idx2_to_obj[i2] == "yourself" else idx2_to_obj[i2]
                                                edges_g.append((l_n, r_n))
                    if decl_str:
                        model.custom_relations.append((rel_name, decl_str, edges_g))
                rel_idx += 1
                r_pos += 44

        # Sync upgraded Z-code room/door/thing names onto story.objects before rule lifting
        if is_zcode and (room_rename_map or obj_rename_map):
            combined_renames = {}
            for k_r, v_r in room_rename_map.items():
                combined_renames[k_r.lower()] = v_r
            for k_o, v_o in obj_rename_map.items():
                combined_renames[k_o.lower()] = v_o
            for st_obj in getattr(self.story, "objects", []):
                cur_n = (st_obj.short_name or st_obj.hardware_name or "").lower()
                if cur_n in combined_renames:
                    new_n = combined_renames[cur_n]
                    st_obj.hardware_name = new_n
                    if "short_name" in getattr(st_obj, "props_by_name", {}):
                        st_obj.props_by_name["short_name"].decoded_text = new_n

        # Normalize truncated Z-code hyphenated stems (e.g. 'tinsel-s' / 'garland-') in rule headings
        if is_zcode:
            known_entities_lower = (
                {r.lower() for r in model.rooms}
                | {d.lower() for d in model.doors}
                | {t.lower() for t in model.things}
                | {k[0].lower() for k in model.custom_kinds}
                | {a[0].lower() for a in model.custom_actions}
                | set(STANDARD_DIRECTIONS)
            )
            custom_kind_hyph_map: Dict[str, str] = {}
            for k_name, _ in model.custom_kinds:
                k_low = k_name.lower()
                if " " in k_low:
                    custom_kind_hyph_map[k_low.replace(" ", "-")] = k_low
                elif "-" in k_low:
                    custom_kind_hyph_map[k_low] = k_low
            stem_map: Dict[str, str] = {}
            for _, rh in self.story.rule_strings:
                for tok in re.findall(r"\b([a-zA-Z]+-[a-zA-Z\-]+)\b", rh):
                    tok_l = tok.lower()
                    if tok_l in known_entities_lower or tok_l in stem_map:
                        continue
                    if tok_l in custom_kind_hyph_map:
                        stem_map[tok_l] = custom_kind_hyph_map[tok_l]
                        continue
                    matched_kind = next(
                        (
                            k_decl for kh, k_decl in custom_kind_hyph_map.items()
                            if (len(tok_l) >= 6 and kh.startswith(tok_l))
                            or (len(kh) >= 8 and tok_l.startswith(kh[:8]))
                        ),
                        None,
                    )
                    if matched_kind:
                        stem_map[tok_l] = matched_kind
                        continue
                    best_dw_len = 0
                    best_target = None
                    for st_obj in getattr(self.story, "objects", []):
                        target_n = st_obj.hardware_name or st_obj.short_name or ""
                        if not target_n or target_n.lower() not in known_entities_lower:
                            continue
                        for dw in getattr(st_obj, "dict_words", []):
                            dw_l = dw.lower()
                            if (("-" in dw_l and len(dw_l) >= 6) or len(dw_l) >= 8) and tok_l.startswith(dw_l):
                                if len(dw_l) > best_dw_len:
                                    best_dw_len = len(dw_l)
                                    best_target = target_n
                    if best_target:
                        stem_map[tok_l] = best_target
            if stem_map:
                new_rs: List[Tuple[int, str]] = []
                for pos, rh in self.story.rule_strings:
                    upd = rh
                    for tok_l, tgt in stem_map.items():
                        upd = re.sub(rf"\b{re.escape(tok_l)}\b", tgt, upd, flags=re.IGNORECASE)
                    new_rs.append((pos, upd))
                self.story.rule_strings = new_rs
                if getattr(self.story, "rule_routines", None):
                    new_rr: Dict[str, int] = {}
                    for rh, raddr in self.story.rule_routines.items():
                        upd = rh
                        for tok_l, tgt in stem_map.items():
                            upd = re.sub(rf"\b{re.escape(tok_l)}\b", tgt, upd, flags=re.IGNORECASE)
                        new_rr[upd] = raddr
                    self.story.rule_routines = new_rr

        # Rules extraction with fully populated domain model
        model.rules = self._extract_rules(model)
        _room_lookup = {r_k.lower(): r_k for r_k in model.rooms}
        _plural_to_sing = {}
        for _k_name, _ in model.custom_kinds:
            _plural_to_sing[_k_name.lower() + "s"] = _k_name.lower()
        for _k_name, _pl in getattr(model, "kind_plural_names", {}).items():
            if _pl:
                _plural_to_sing[_pl.lower()] = _k_name.lower()
        for _t_obj in model.things:
            if getattr(_t_obj, "printed_plural_name", ""):
                _plural_to_sing[_t_obj.printed_plural_name.lower()] = _t_obj.kind.lower()
        for _r in model.rules:
            _h = _r.heading
            if not _h:
                continue
            _h = re.sub(r"^(Before|After|Check|Carry out|Report)\s+of\s+", r"\1 ", _h, flags=re.IGNORECASE)
            if re.match(r"^(?:Instead of|Before|After|Check|Carry out|Report)\b", _h, re.IGNORECASE):
                _h = re.sub(r"^(Before|Instead of|After|Check|Carry out|Report)\s+doing anything\s+(?:while\s+)?in\s+", r"\1 doing anything when the location is ", _h, flags=re.IGNORECASE)
                _h = re.sub(r"\bwhile\s+in\s+", "in ", _h, flags=re.IGNORECASE)
                _h = re.sub(r"\bwhile\s+", "when ", _h, flags=re.IGNORECASE)
                _h = re.sub(r"\blistening\s+in\s+", "listening when the player is in ", _h, flags=re.IGNORECASE)
                _m_ent = re.match(r"^(After)\s+entering\s+(?:the\s+)?([a-zA-Z0-9_\-\s]+?)(\s+(?:when|for|during)\b.*|$)", _h, re.IGNORECASE)
                if _m_ent:
                    _cand_rm = _m_ent.group(2).strip().lower()
                    if _cand_rm in _room_lookup:
                        _h = f"{_m_ent.group(1)} going to the {_room_lookup[_cand_rm]}{_m_ent.group(3)}"
                for _pl_k, _sg_k in _plural_to_sing.items():
                    _art = "an" if _sg_k[0] in "aeiou" else "a"
                    _h_parts = re.split(r"(\b(?:when|while|for the|during)\b)", _h, maxsplit=1, flags=re.IGNORECASE)
                    _h_parts[0] = re.sub(
                        rf"\b(?:two|three|four|five)\s+{re.escape(_pl_k)}\b",
                        f"{_art} {_sg_k}",
                        _h_parts[0],
                        flags=re.IGNORECASE,
                    )
                    _h = "".join(_h_parts)
            elif _h.lower().startswith("every turn "):
                _h = re.sub(r"\b(the\s+[a-zA-Z0-9_\-]+(?:\s+[a-zA-Z0-9_\-]+){0,2})\s+in\s+the\s+location\b", lambda m: m.group(0) if re.search(r"\b(?:is|are|was|were)\b", m.group(1), re.I) else f"{m.group(1)} is in the location", _h, flags=re.IGNORECASE)
            for _src_nm, _dst_nm in alias_rename_map.items():
                if _src_nm.lower() in _h.lower():
                    _h = re.sub(rf"\b{re.escape(_src_nm)}\b", _dst_nm, _h, flags=re.IGNORECASE)
            _r.heading = _h

        # Any action targeted by Before/Instead/After cannot be an out-of-world action
        oow_low = {a.lower(): a for a in model.out_of_world_actions}
        for rule in model.rules:
            m_oow = re.match(r"^(?:Before|Instead of|After)\s+([a-z][a-z \-]+?)(?:\s+(?:when|while|for|in|from|with|:)|$)", rule.heading, re.IGNORECASE)
            if m_oow:
                act_cand = m_oow.group(1).strip().lower()
                if act_cand in oow_low:
                    orig_a = oow_low.pop(act_cand)
                    if orig_a in model.out_of_world_actions:
                        model.out_of_world_actions.remove(orig_a)
                    if not any(a[0].lower() == act_cand for a in model.custom_actions):
                        model.custom_actions.append((orig_a, "nothing"))

        # Declare off-stage holder things for unknown 'when the <subj> is <either_or_adj>' rule subjects
        eop_lower = {p.lower() for p in model.either_or_properties}
        known_subjs = (
            {r.lower() for r in model.rooms}
            | {d.lower() for d in model.doors}
            | {t.lower() for t in model.things}
            | {v[0].lower() for v in model.variables if isinstance(v, tuple) and v}
            | {"player", "noun", "second noun", "location", "person asked", "something", "someone"}
        )
        for rule in model.rules:
            for m_w in re.finditer(r"\bwhen\s+(?:the\s+)?([a-z][a-z ]+?)\s+is\s+(?:not\s+)?([a-z][a-z\-]*)\b", rule.heading, re.IGNORECASE):
                subj = m_w.group(1).strip()
                adj = m_w.group(2).strip().lower()
                if adj in eop_lower and subj.lower() not in known_subjs and len(subj.split()) <= 3:
                    model.things[subj] = Thing(name=subj, kind="thing", location="")
                    known_subjs.add(subj.lower())

        def _register_lifted_text_prop(label: str, pid: int, r_addr: int, l_res: Any, sub_cache: Dict[int, str], used_subs: Set[str]) -> Optional[str]:
            if not l_res:
                return None
            if l_res.body_text and (len(re.findall(r"\[if\s+", l_res.body_text)) <= 1 or not l_res.multiline_body):
                return l_res.body_text
            if l_res.multiline_body:
                if r_addr in sub_cache:
                    return sub_cache[r_addr]
                prop_suffix = {10: "description", 14: "initial appearance", 21: "printed name"}.get(pid, f"prop {pid}")
                base_lbl = re.sub(r"_p\d+$", "", label)
                clean_lbl = re.sub(r"[^a-z0-9]+", " ", f"{base_lbl} {prop_suffix} text".lower()).strip()
                sub_name = clean_lbl or f"prop text {pid}"
                idx_sub = 2
                while f"to say {sub_name}" in used_subs:
                    sub_name = f"{clean_lbl} {idx_sub}"
                    idx_sub += 1
                used_subs.add(f"to say {sub_name}")
                from uninform.model import Rule
                cleaned_body = [
                    ln for ln in l_res.multiline_body
                    if ln.strip(" .;").lower() not in ("stop the action", "continue the action", "rule succeeds", "rule fails")
                ]
                if cleaned_body:
                    model.rules.append(Rule(heading=f"To say {sub_name}", rule_type="To say", multiline_body=cleaned_body))
                    sub_cache[r_addr] = f"[{sub_name}]"
                    return f"[{sub_name}]"
            return None

        def _apply_kov_metadata(lifter_obj: Any, word_mask: int, word_sign_bit: int) -> None:
            kov_map = getattr(lifter_obj, "kov_enums", {})
            prop_kovs = getattr(lifter_obj, "prop_id_to_kov", {})
            prop_names = getattr(lifter_obj, "prop_id_to_name", {})
            rule_blob = "\n".join(
                (r.heading + " " + (r.body_text or "") + " " + " ".join(r.code_actions) + " " + " ".join(r.multiline_body or []))
                for r in model.rules
            ).lower()
            for kn, kvals_d in kov_map.items():
                if kn == "quip" or kn in BUILTIN_KOVS:
                    continue
                is_act = (
                    kn in model.kinds_of_value
                    or ("enum", kn) in prop_kovs.values()
                    or any(v.lower() in rule_blob for v in kvals_d.values())
                )
                if is_act and kvals_d:
                    model.kinds_of_value[kn] = [v for _, v in sorted(kvals_d.items())]
            # Reconcile any property in thing_properties whose name matches a discovered enum KOV
            kov_by_low = {kn.lower(): (kn, kov_map[kn]) for kn in model.kinds_of_value if kn in kov_map}
            for p_nm_chk in list(model.thing_properties):
                if p_nm_chk.lower() in kov_by_low:
                    kn_m, e_map_m = kov_by_low[p_nm_chk.lower()]
                    model.thing_properties.remove(p_nm_chk)
                    model.thing_kov_properties[p_nm_chk] = kn_m
                    for _th_obj in things_dict.values():
                        raw_kv = _th_obj.kov_properties.get(p_nm_chk)
                        if raw_kv is not None and re.fullmatch(r"-?\d+", str(raw_kv)):
                            iv = int(raw_kv)
                            if iv in e_map_m:
                                _th_obj.kov_properties[p_nm_chk] = e_map_m[iv]
            for pid, (ktype, kval) in prop_kovs.items():
                p_nm = prop_names.get(pid)
                if not p_nm:
                    continue
                if p_nm in model.thing_properties:
                    model.thing_properties.remove(p_nm)
                if p_nm in model.thing_object_properties:
                    model.thing_object_properties.remove(p_nm)
                if ktype == "enum":
                    model.thing_kov_properties[p_nm] = kval
                    e_map = kov_map.get(kval, {})
                    for t_o in raw_things:
                        if t_o.addr in things_dict and pid in t_o.properties and t_o.properties[pid].words:
                            wv = t_o.properties[pid].words[0]
                            if wv in e_map:
                                things_dict[t_o.addr].kov_properties[p_nm] = e_map[wv]
                elif ktype == "unit":
                    u_kov = f"{p_nm}-unit"
                    if (u_kov, kval) not in model.unit_kovs:
                        model.unit_kovs.append((u_kov, kval))
                    model.thing_kov_properties[p_nm] = u_kov
                    for t_o in raw_things:
                        if t_o.addr in things_dict and pid in t_o.properties and t_o.properties[pid].words:
                            wv = t_o.properties[pid].words[0]
                            sv = wv - (word_mask + 1) if (wv & word_sign_bit) else wv
                            things_dict[t_o.addr].kov_properties[p_nm] = f"{sv} {kval}"
            # Normalize raw integer literals in rule comparisons/assignments for enum KOV properties
            # that were lifted before model.thing_kov_properties was populated.
            if model.thing_kov_properties:
                _kov_prop_maps: List[Tuple[re.Pattern, Dict[int, str]]] = []
                for _kp_nm, _kp_kov in model.thing_kov_properties.items():
                    _e_dict = kov_map.get(_kp_kov)
                    if not _e_dict and _kp_kov in model.kinds_of_value:
                        _e_dict = {idx + 1: v for idx, v in enumerate(model.kinds_of_value[_kp_kov])}
                    if _e_dict:
                        _kp_pat = re.compile(
                            rf"(\bthe\s+{re.escape(_kp_nm)}\s+of\s+[^\"'\n:;]+?\s+is\s+(?:not\s+)?)(\d+)\b",
                            re.IGNORECASE,
                        )
                        _kov_prop_maps.append((_kp_pat, _e_dict))
                if _kov_prop_maps:
                    def _norm_kov_line(ln: str) -> str:
                        for _kp_pat, _e_dict in _kov_prop_maps:
                            ln = _kp_pat.sub(
                                lambda m, ed=_e_dict: (
                                    m.group(1) + ed[int(m.group(2))]
                                    if int(m.group(2)) in ed
                                    else m.group(0)
                                ),
                                ln,
                            )
                        return ln
                    for _r_kv in model.rules:
                        if _r_kv.body_text:
                            _r_kv.body_text = _norm_kov_line(_r_kv.body_text)
                        if _r_kv.multiline_body:
                            _r_kv.multiline_body = [_norm_kov_line(ln) for ln in _r_kv.multiline_body]
                        if _r_kv.code_actions:
                            _r_kv.code_actions = [_norm_kov_line(ln) for ln in _r_kv.code_actions]
            # Promote custom properties compared/assigned as integers in rules (e.g. unprinted enum KOVs or numeric props).
            reserved_props = {
                "opposite", "recurring", "adaptive text viewpoint", "relation storage",
                "specification", "description", "initial appearance", "printed name",
                "indefinite appearance", "list grouping key", "carrying capacity",
                "matching key", "map region", "scenery", "enterable",
            }
            for pid, p_nm in prop_names.items():
                if (
                    pid in prop_kovs
                    or not p_nm
                    or p_nm.lower() in reserved_props
                    or p_nm in model.thing_properties
                    or p_nm in model.thing_kov_properties
                    or p_nm in model.thing_object_properties
                    or p_nm in model.player_properties
                ):
                    continue
                is_num_ref = bool(re.search(
                    rf"\bthe\s+{re.escape(p_nm.lower())}\s+of\b",
                    rule_blob,
                ))
                num_vals_found: List[Tuple[int, int]] = []
                non_num_val = False
                for t_o in raw_things:
                    if t_o.addr in things_dict and pid in t_o.properties and t_o.properties[pid].words:
                        wv = t_o.properties[pid].words[0]
                        sv = wv - (word_mask + 1) if (wv & word_sign_bit) else wv
                        if sv in self.objects_by_addr or sv in self.story.all_strings:
                            non_num_val = True
                        elif -32000 <= sv <= 32000 and sv != 0:
                            num_vals_found.append((t_o.addr, sv))
                if (is_num_ref and not non_num_val) or (num_vals_found and not non_num_val):
                    model.thing_properties.append(p_nm)
                    for t_addr_n, sv in num_vals_found:
                        things_dict[t_addr_n].kov_properties[p_nm] = str(sv)

        # Skip Inform 7 bytecode rule/phrase lifting on confirmed non-Inform-7 binaries
        _is_non_i7 = origin is not None and not origin.is_inform7
        # Extract SceneQuestions triggers and helper decision phrases in Z-code stories
        if is_zcode and self.story.raw_data and not _is_non_i7:
            try:
                z_lifter = self._get_zcode_lifter(model)
                _z_rule_blob = "\n".join(
                    (r.heading or "") + " " + (r.body_text or "") + " " + " ".join(r.multiline_body or []) + " " + " ".join(r.code_actions or [])
                    for r in model.rules
                ).lower()
                for _zpid, _zpnm in getattr(z_lifter, "prop_id_to_name", {}).items():
                    if (
                        not _zpnm
                        or _zpnm.lower() in {"name", "description", "initial", "short name", "plural", "printed name", "printed plural name", "indefinite article", "carrying capacity", "matching key", "list together", "article", "parse name", "before", "after", "life", "react before", "react after", "describe", "invent", "add to scope", "with key", "door to", "door dir", "found in", "capacity", "time left", "time out", "each turn", "map region", "specification", "regional found in", "printed name", "description", "initial appearance", "matching key", "carrying capacity"}
                        or _zpnm in model.thing_properties
                        or _zpnm in model.thing_kov_properties
                        or _zpnm in model.thing_object_properties
                        or _zpnm in model.player_properties
                    ):
                        continue
                    _z_is_ref = bool(re.search(rf"\bthe\s+{re.escape(_zpnm.lower())}\s+of\b", _z_rule_blob))
                    _z_vals: List[Tuple[int, int]] = []
                    _z_non_num = False
                    for _to_z in raw_things:
                        if _to_z.addr not in things_dict:
                            continue
                        _wv_z = None
                        if _zpid in _to_z.properties and _to_z.properties[_zpid].words:
                            _wv_z = _to_z.properties[_zpid].words[0]
                        elif _zpid >= 64 and 3 in _to_z.properties and _to_z.properties[3].words:
                            # Z-code individual property table at prop 3
                            _ipt = _to_z.properties[3].words[0]
                            _rd_z = self.story.raw_data
                            while _rd_z and 0 < _ipt < len(_rd_z) - 3:
                                _ip_id = (_rd_z[_ipt] << 8) | _rd_z[_ipt + 1]
                                if _ip_id == 0:
                                    break
                                _ip_len = _rd_z[_ipt + 2]
                                if _ip_id == _zpid and _ip_len >= 2 and _ipt + 5 <= len(_rd_z):
                                    _wv_z = (_rd_z[_ipt + 3] << 8) | _rd_z[_ipt + 4]
                                    break
                                _ipt += 3 + _ip_len
                        if _wv_z is not None:
                            _sv_z = _wv_z - 0x10000 if (_wv_z & 0x8000) else _wv_z
                            if _sv_z in self.story.all_strings:
                                _z_non_num = True
                            elif -32000 <= _sv_z <= 32000 and _sv_z != 0:
                                _z_vals.append((_to_z.addr, _sv_z))
                    if (_z_is_ref and not _z_non_num) or (_z_vals and not _z_non_num):
                        model.thing_properties.append(_zpnm)
                        for _tza, _sv_z in _z_vals:
                            things_dict[_tza].kov_properties[_zpnm] = str(_sv_z)
                sc_triggers, sc_phrases = z_lifter.extract_scene_triggers()
                model.scene_triggers = sc_triggers
                if getattr(z_lifter, "recurring_scenes", None):
                    model.recurring_scenes = list(z_lifter.recurring_scenes)
                if getattr(z_lifter, "max_score_val", None) and model.maximum_score is None:
                    model.maximum_score = z_lifter.max_score_val
                _apply_kov_metadata(z_lifter, 0xFFFF, 0x8000)
                for scp in sc_phrases:
                    if scp not in model.condition_phrases:
                        model.condition_phrases.append(scp)
                for apb in getattr(z_lifter, "author_phrase_blocks", []):
                    if apb not in model.condition_phrases:
                        model.condition_phrases.append(apb)
                for adef in getattr(z_lifter, "author_definitions", []):
                    if adef not in model.condition_phrases:
                        model.condition_phrases.append(adef)
                # Upgrade dynamic tag == 0x0061 or direct packed Z-routine text properties on rooms and things
                raw_b = self.story.raw_data
                z_high_mem = struct.unpack(">H", raw_b[4:6])[0] if len(raw_b) >= 6 else self.story.ramstart

                ztext_sub_cache: Dict[int, str] = {}
                used_sub_names: Set[str] = {r.heading.lower() for r in model.rules if r.heading}

                def _lift_ztext_prop(obj_ref: GlulxObject, pid: int, label: str) -> Optional[str]:
                    if pid not in obj_ref.properties or not obj_ref.properties[pid].words:
                        return None
                    w_p = obj_ref.properties[pid].words[0]
                    if w_p in self.story.all_strings:
                        return None
                    r_addr = None
                    if 0 < w_p < z_high_mem and w_p + 4 <= len(raw_b):
                        tag_w, ptr_w = struct.unpack(">HH", raw_b[w_p:w_p+4])
                        if tag_w == 0x0023:
                            return None
                        if tag_w == 0x0061 and self.story.ramstart <= ptr_w * scale < len(raw_b):
                            _z_str_off = getattr(self.story, "z_strings_offset", 0)
                            if getattr(self.story, "is_inform10", False) and _z_str_off > 0 and ptr_w * scale >= _z_str_off:
                                return None
                            if raw_b[ptr_w * scale] <= 15:
                                r_addr = ptr_w * scale
                    if r_addr is None and z_high_mem <= w_p * scale < len(raw_b) and raw_b[w_p * scale] <= 15:
                        r_addr = w_p * scale
                    if r_addr is None:
                        return None
                    l_res = z_lifter.lift_rule(label, r_addr)
                    return _register_lifted_text_prop(label, pid, r_addr, l_res, ztext_sub_cache, used_sub_names)

                for r_obj in raw_rooms:
                    r_key = room_rename_map.get(_clean_entity_name(r_obj.short_name, r_obj.obj_index), _clean_entity_name(r_obj.short_name, r_obj.obj_index))
                    if r_key in model.rooms:
                        for pid, attr_f in ((10, "description"), (21, "printed_name")):
                            if attr_f == "printed_name" and getattr(model.rooms[r_key], attr_f, ""):
                                continue
                            l_txt = _lift_ztext_prop(r_obj, pid, f"{r_key}_p{pid}")
                            if l_txt:
                                setattr(model.rooms[r_key], attr_f, l_txt)
                model.custom_text_props = []
                # Dynamically discover custom text properties from Z-machine #identifiers_table (anchored on description=10, initial=14)
                custom_tp_map: Dict[int, str] = {}
                desc_addrs = [a for a, s in self.story.all_strings.items() if s == "description"]
                init_addrs = [a for a, s in self.story.all_strings.items() if s == "initial"]
                prop_base = None
                for da in desc_addrs:
                    pk_d = struct.pack(">H", da // scale)
                    p_scan = 0
                    while True:
                        p_scan = raw_b.find(pk_d, p_scan)
                        if p_scan == -1:
                            break
                        if p_scan + 8 < len(raw_b):
                            w_init = struct.unpack(">H", raw_b[p_scan+8:p_scan+10])[0] * scale
                            if w_init in init_addrs:
                                prop_base = p_scan - 2 * 10
                                break
                        p_scan += 1
                    if prop_base is not None:
                        break
                g_addr_z = struct.unpack(">H", raw_b[12:14])[0] if len(raw_b) >= 14 else 0x100
                if prop_base is not None:
                    for pid_c in range(64, 128):
                        off_c = prop_base + 2 * pid_c
                        if off_c + 2 <= len(raw_b):
                            s_a = struct.unpack(">H", raw_b[off_c:off_c+2])[0] * scale
                            s_v = self.story.all_strings.get(s_a)
                            if s_v and re.match(r"^p\d+_", s_v) and not any(k in s_v for k in ("recurring", "adaptive_text", "opposite", "relation_stor")):
                                # Only treat as text property if values point to RAM/high-mem text blocks (not small KOV/unit ints)
                                p_vals = [
                                    o.properties[pid_c].words[0]
                                    for o in self.story.objects
                                    if pid_c in o.properties and o.properties[pid_c].words
                                ]
                                has_small_int = any(0 < w < g_addr_z for w in p_vals)
                                has_text_blk = any(
                                    w >= g_addr_z
                                    and w + 4 <= len(raw_b)
                                    and (
                                        struct.unpack(">H", raw_b[w:w+2])[0] in (0x0023, 0x0061, 0x0024)
                                        or z_lifter.resolve_string_block(w) is not None
                                    )
                                    for w in p_vals
                                )
                                if p_vals and has_text_blk and not has_small_int:
                                    clean_p = re.sub(r"^p\d+_", "", s_v).replace("_", " ").strip()
                                    custom_tp_map[pid_c] = clean_p
                self.story.custom_text_prop_names = custom_tp_map
                # Emit declarations & defaults for discovered custom text properties
                tp_defaults: Dict[int, str] = {}
                for pid_c, p_label in sorted(custom_tp_map.items()):
                    # Check class/default object properties first
                    def_val_c = None
                    owner_kind = "thing"
                    for obj_c in self.story.objects:
                        if pid_c in obj_c.properties and obj_c.properties[pid_c].words:
                            sn_c = (obj_c.short_name or "")
                            if sn_c.startswith("K") and "_" in sn_c:
                                k_nm = canonical_kind_name(sn_c, model.custom_kinds)
                                w_c = obj_c.properties[pid_c].words[0]
                                if 0 < w_c < len(raw_b) - 4:
                                    tw_c, pw_c = struct.unpack(">HH", raw_b[w_c:w_c+4])
                                    if tw_c == 0x0061 and self.story.ramstart <= pw_c * scale < len(raw_b):
                                        lr_c = z_lifter.lift_rule(f"{k_nm}_p{pid_c}", pw_c * scale)
                                        v_c = lr_c.body_text if lr_c else None
                                    else:
                                        v_c = z_lifter.resolve_string_block(w_c)
                                    if v_c:
                                        def_val_c = v_c
                                        owner_kind = k_nm
                                        break
                    if def_val_c:
                        tp_defaults[pid_c] = def_val_c
                        model.custom_text_props.append(f'A {owner_kind} has some text called {p_label}. The {p_label} of a {owner_kind} is usually "{def_val_c}".')
                has_custom_tp = bool(custom_tp_map)
                for t_obj in raw_things:
                    if t_obj.addr not in things_dict:
                        continue
                    th_m = things_dict[t_obj.addr]
                    for pid, attr_f in ((10, "description"), (14, "initial_appearance"), (21, "printed_name")):
                        if attr_f == "printed_name" and getattr(th_m, attr_f, ""):
                            continue
                        l_txt = _lift_ztext_prop(t_obj, pid, f"{th_m.name}_p{pid}")
                        if l_txt:
                            setattr(th_m, attr_f, l_txt)
                        elif pid == 14 and pid in t_obj.properties and t_obj.properties[pid].words:
                            w_p = t_obj.properties[pid].words[0]
                            if 0 < w_p < len(raw_b) - 4 and struct.unpack(">H", raw_b[w_p:w_p+2])[0] == 0x0023:
                                val_s = z_lifter.resolve_string_block(w_p)
                                if val_s:
                                    setattr(th_m, attr_f, val_s)
                    if has_custom_tp:
                        for pid, p_label in sorted(custom_tp_map.items()):
                            def_val = tp_defaults.get(pid)
                            if pid in t_obj.properties and t_obj.properties[pid].words:
                                w_p = t_obj.properties[pid].words[0]
                                val_s = z_lifter.resolve_string_block(w_p)
                                if val_s and val_s != def_val:
                                    model.custom_text_props.append(f'The {p_label} of {th_m.name} is "{val_s}".')
                if player_obj and has_custom_tp:
                    for pid, p_label in sorted(custom_tp_map.items()):
                        def_val = tp_defaults.get(pid)
                        if pid in player_obj.properties and player_obj.properties[pid].words:
                            p_val = z_lifter.resolve_string_block(player_obj.properties[pid].words[0])
                            if p_val and p_val != def_val:
                                model.custom_text_props.append(f'The {p_label} of the player is "{p_val}".')
                # Check Global_Vars slot 3 (initial time of day) at gv_base + 6
                g_addr = struct.unpack(">H", raw_b[12:14])[0]
                gv_hdr = struct.pack(">HHH", player_obj.addr if player_obj else 44, 0, raw_rooms[0].addr if raw_rooms else 49)
                gv_pos = raw_b.find(gv_hdr, g_addr)
                if gv_pos != -1 and gv_pos + 8 <= len(raw_b):
                    t_mins = struct.unpack(">H", raw_b[gv_pos + 6 : gv_pos + 8])[0]
                    if 0 < t_mins < 1440 and t_mins != 540:
                        hr24, mn = divmod(t_mins, 60)
                        ampm = "AM" if hr24 < 12 else "PM"
                        hr12 = hr24 % 12 or 12
                        model.initial_time_of_day = f"{hr12}:{mn:02d} {ampm}"
            except Exception:
                pass
        elif not is_zcode and self.story.raw_data:
            try:
                g_lifter = GlulxLifter(self.story, model)
                sc_triggers_g, sc_phrases_g = g_lifter.extract_scene_triggers()
                if sc_triggers_g and not model.scene_triggers:
                    model.scene_triggers = sc_triggers_g
                if getattr(g_lifter, "recurring_scenes", None):
                    model.recurring_scenes = list(g_lifter.recurring_scenes)
                if getattr(g_lifter, "max_score_val", None) and model.maximum_score is None:
                    model.maximum_score = g_lifter.max_score_val
                _apply_kov_metadata(g_lifter, 0xFFFFFFFF, 0x80000000)
                raw_b = self.story.raw_data
                gtext_sub_cache: Dict[int, str] = {}
                used_gsub_names: Set[str] = {r.heading.lower() for r in model.rules if r.heading}

                def _lift_gtext_prop(obj_ref: GlulxObject, pid: int, label: str) -> Optional[str]:
                    if pid not in obj_ref.properties or not obj_ref.properties[pid].words:
                        return None
                    w_p = obj_ref.properties[pid].words[0]
                    if w_p in self.story.all_strings:
                        return None
                    r_addr = None
                    if self.story.ramstart <= w_p < len(raw_b) - 8:
                        tag_w, ptr_w = struct.unpack(">II", raw_b[w_p:w_p+8])
                        if tag_w == 0x23:
                            return None
                        if tag_w == 0x61 and 0 < ptr_w < self.story.ramstart:
                            if ptr_w in self.story.all_strings or raw_b[ptr_w] not in (0xc0, 0xc1):
                                return None
                            r_addr = ptr_w
                    elif 0 < w_p < self.story.ramstart and raw_b[w_p] in (0xc0, 0xc1):
                        r_addr = w_p
                    if r_addr is None:
                        return None
                    l_res = g_lifter.lift_rule(label, r_addr)
                    return _register_lifted_text_prop(label, pid, r_addr, l_res, gtext_sub_cache, used_gsub_names)

                for r_obj in raw_rooms:
                    r_key = room_rename_map.get(_clean_entity_name(r_obj.short_name, r_obj.obj_index), _clean_entity_name(r_obj.short_name, r_obj.obj_index))
                    if r_key in model.rooms:
                        for pid, attr_f in ((10, "description"), (21, "printed_name")):
                            if attr_f == "printed_name" and getattr(model.rooms[r_key], attr_f, ""):
                                continue
                            l_txt = _lift_gtext_prop(r_obj, pid, f"{r_key}_p{pid}")
                            if l_txt:
                                setattr(model.rooms[r_key], attr_f, l_txt)
                for t_obj in raw_things:
                    if t_obj.addr not in things_dict:
                        continue
                    th_m = things_dict[t_obj.addr]
                    for pid, attr_f in ((10, "description"), (14, "initial_appearance"), (21, "printed_name")):
                        if attr_f == "printed_name" and getattr(th_m, attr_f, ""):
                            continue
                        l_txt = _lift_gtext_prop(t_obj, pid, f"{th_m.name}_p{pid}")
                        if l_txt:
                            setattr(th_m, attr_f, l_txt)
                # Extract Glulx InitialSituation[3] (initial time of day)
                gv_pos = None
                p_addr = player_obj.addr if player_obj else 0
                for rm_init in raw_rooms:
                    gv_hdr = struct.pack(">III", p_addr, 0, rm_init.addr)
                    pos_cand = raw_b.find(gv_hdr, self.story.ramstart)
                    if pos_cand != -1:
                        gv_pos = pos_cand
                        break
                if gv_pos is not None and gv_pos + 16 <= len(raw_b):
                    t_mins = struct.unpack(">I", raw_b[gv_pos + 12 : gv_pos + 16])[0]
                    if 0 < t_mins < 1440 and t_mins != 540:
                        hr24, mn = divmod(t_mins, 60)
                        ampm = "AM" if hr24 < 12 else "PM"
                        hr12 = hr24 % 12 or 12
                        model.initial_time_of_day = f"{hr12}:{mn:02d} {ampm}"
            except Exception:
                pass

        # Filter out 'when <action> <noun>' and relation clauses from condition_phrases
        known_act_First = {a[0].lower().split()[0] for a in model.custom_actions} | {sa.lower().split()[0] for sa in STANDARD_ACTIONS}
        rel_verbs = {"affects", "protects", "resembles", "mentions", "underlies", "suggests"}
        model.condition_phrases = [
            cp for cp in model.condition_phrases
            if cp.startswith(("To ", "Definition:"))
            or cp.endswith(" is speech.")
            or (cp.split()[0].lower() not in known_act_First and not any(rv in cp.lower().split() for rv in rel_verbs))
        ]

        # Dynamic variable discovery from lifted rule mutations
        known_vars = {v[0].lower() for v in model.variables}
        for r in model.rules:
            all_lines = list(r.code_actions) + (r.multiline_body or [])
            for line in all_lines:
                m_tbl = re.search(r"\bnow\s+([a-zA-Z0-9_\-\s]+?)\s+is\s+(Table\s+of\s+[a-zA-Z0-9_\-]+)", line)
                if m_tbl:
                    v_name = m_tbl.group(1).strip()
                    if v_name.lower().startswith("the "):
                        v_name = v_name[4:].strip()
                    if v_name.lower() not in known_vars:
                        model.variables.append((v_name, "table-name that varies", ""))
                        known_vars.add(v_name.lower())
                m_subj = re.search(r"\bnow\s+(?:the\s+)?(target\s+subject|last\s+subject)\s+is\b", line)
                if m_subj:
                    v_name = m_subj.group(1).strip()
                    if v_name.lower() not in known_vars:
                        model.variables.append((v_name, "thing that varies", "nothing"))
                        known_vars.add(v_name.lower())
                m_txt = re.search(r'\bnow\s+(?:the\s+)?(current\s+action)\s+is\s+"', line)
                if m_txt:
                    v_name = m_txt.group(1).strip()
                    if v_name.lower() not in known_vars:
                        model.variables.append((v_name, "text that varies", '""'))
                        known_vars.add(v_name.lower())
                m_inc = re.search(r"\bincrease\s+([a-zA-Z0-9_\-]+)\s+by\s+1\b", line)
                if m_inc:
                    v_name = m_inc.group(1).strip()
                    if v_name.lower() not in known_vars:
                        model.variables.append((v_name, "number that varies", "0"))
                        known_vars.add(v_name.lower())

        # Resolve initial values of Global_Vars in Z-code RAM (slots 10..14)
        if is_zcode and self.story.raw_data:
            raw_b = self.story.raw_data
            # Find Global_Vars base address from cf 1f <gv_hi> <gv_lo> 0a
            m_gv = re.search(b"\xcf\x1f([\x00-\xff]{2})\x0a", raw_b[self.story.ramstart:])
            if m_gv:
                gv_base = struct.unpack(">H", m_gv.group(1))[0]
                if 0 < gv_base + 30 <= len(raw_b):
                    z_lifter_gv = self._get_zcode_lifter(model)
                    tbl_by_ram = {t.ram_address: t.name for t in model.tables if t.ram_address}
                    slot_map = {}
                    updated_vars = []
                    for vn, vt, vinit in model.variables:
                        vn_clean = vn.lower().removeprefix("the ").strip()
                        slot_idx = slot_map.get(vn_clean)
                        if slot_idx is not None:
                            w_val = struct.unpack(">H", raw_b[gv_base + slot_idx * 2 : gv_base + slot_idx * 2 + 2])[0]
                            if slot_idx in (10, 11, 12) and w_val in self.objects_by_addr:
                                o_name = self.objects_by_addr[w_val].short_name or self.objects_by_addr[w_val].hardware_name
                                if o_name:
                                    vinit = o_name
                            elif slot_idx == 13 and w_val in tbl_by_ram:
                                vinit = tbl_by_ram[w_val]
                            elif slot_idx == 14:
                                s_init = z_lifter_gv.resolve_string_block(w_val)
                                if s_init:
                                    vinit = f'"{s_init}"'
                        updated_vars.append((vn, vt, vinit))
                    model.variables = updated_vars

        # Recursively lift & declare ALL referenced phrase_<hex>, fn_<hex>, rule_<hex>, action_N, and global_N symbols
        if not _is_non_i7 and (getattr(self.story, "is_zcode", False) or getattr(self.story, "inform_version", "").startswith("Z-code")):
            lifter = self._get_zcode_lifter(model)
            from uninform.zcode_cfg import lift_routine_via_cfg
            existing_headings = {r.heading for r in model.rules}
            ref_phrases: set[tuple[int, int]] = set()
            ref_fns: set[int] = set()
            ref_fn_types: Dict[int, str] = {}
            ref_rules: set[int] = set()
            ref_events: set[int] = set()
            ref_action_arities: Dict[int, Set[Tuple[str, str]]] = {}
            ref_globals: set[int] = set()
            rooms_l = {r.lower() for r in model.rooms}
            things_l = {t.lower() for t in model.things} | {d.lower() for d in model.doors}
            kind_names_l = {k[0].lower() for k in model.custom_kinds} | {
                "thing", "person", "animal", "container", "supporter", "door", "weapon", "object", "room", "direction"
            }

            def _scan_lines(lines_to_scan: List[str]) -> None:
                for ln in lines_to_scan:
                    no_q_ln = re.sub(r'"[^"]*"', '""', ln)
                    interp_ln = " ".join(re.findall(r"\[[^\]]+\]", ln))
                    fn_scan_ln = no_q_ln + " " + interp_ln
                    for m_e in re.finditer(r"\bevent_([0-9a-f]+)\s+triggers\s+in\b", no_q_ln):
                        ref_events.add(int(m_e.group(1), 16))
                    for m_p in re.finditer(r"\bphrase_([0-9a-f]+)\b", no_q_ln):
                        p_hex = int(m_p.group(1), 16)
                        m_w = re.search(rf"\bphrase_{m_p.group(1)}\s+with\s+([^;.:]+)", no_q_ln)
                        if m_w:
                            parts_w = [x for x in re.split(r"\s+and\s+|,", m_w.group(1)) if x.strip()]
                            arity = len(parts_w)
                        else:
                            arity = 0
                        ref_phrases.add((p_hex, arity))
                    for m_f in re.finditer(r"\bfn_([0-9a-f]+)\b", fn_scan_ln):
                        fid = int(m_f.group(1), 16)
                        ref_fns.add(fid)
                        if fid not in ref_fn_types:
                            hx = m_f.group(1)
                            m_cmp1 = re.search(rf"\bresult of fn_{hx}\s+for\s+.+?\)?\s+is\s+(?:not\s+)?(?:the\s+|a\s+|an\s+)?([A-Za-z0-9_\- ]+)", no_q_ln)
                            m_cmp2 = re.search(rf"\b(?:if\s+|while\s+)?(?:the\s+)?([A-Za-z0-9_\- ]+?)\s+is\s+(?:not\s+)?\(?result of fn_{hx}\b", no_q_ln)
                            cand_rhs = (m_cmp1.group(1) if m_cmp1 else (m_cmp2.group(1) if m_cmp2 else "")).strip().lower()
                            if cand_rhs in rooms_l or re.search(rf"\bmove\s+[^.;\n]+?\s+to\s+\(?result\s+of\s+fn_{hx}\b", no_q_ln):
                                ref_fn_types[fid] = "room"
                            elif cand_rhs in things_l or cand_rhs == "player":
                                ref_fn_types[fid] = "thing"
                            elif cand_rhs in kind_names_l or re.search(rf"\[(?:the|The|a|A)\s+result\s+of\s+fn_{hx}\b", interp_ln):
                                ref_fn_types[fid] = "object"
                    for m_r in re.finditer(r"\brule_([0-9a-f]+)\b", no_q_ln):
                        ref_rules.add(int(m_r.group(1), 16))
                    for m_a in re.finditer(r"\btry\s+action_(\d+)(?:\s+([^;.:]+))?", no_q_ln):
                        aid = int(m_a.group(1))
                        tail = (m_a.group(2) or "").strip()
                        if tail and " to " in tail:
                            ref_action_arities.setdefault(aid, set()).add(("two things", "to"))
                        elif tail:
                            ref_action_arities.setdefault(aid, set()).add(("one thing", ""))
                        else:
                            ref_action_arities.setdefault(aid, set()).add(("nothing", ""))
                    for m_g in re.finditer(r"\bglobal_(\d+)\b", no_q_ln):
                        ref_globals.add(int(m_g.group(1)))

            for r in model.rules:
                _scan_lines(([r.body_text] if r.body_text else []) + list(r.code_actions or []) + list(r.multiline_body or []))
            _prop_texts = []
            for _t_p in model.things.values():
                for _pt in (_t_p.description, _t_p.initial_appearance, _t_p.printed_name):
                    if _pt and "[" in _pt:
                        _prop_texts.append(_pt)
            for _r_p in model.rooms.values():
                if _r_p.description and "[" in _r_p.description:
                    _prop_texts.append(_r_p.description)
            if _prop_texts:
                _scan_lines(_prop_texts)

            def _phrase_head(pp: int, arity: int) -> str:
                if arity == 0:
                    return f"To run phrase_{pp:x}"
                args_decl = " and ".join(f"(a{k} - a value)" for k in range(1, arity + 1))
                return f"To run phrase_{pp:x} with {args_decl}"

            # 1. Emit To run phrase_<hex> definitions for every referenced (phrase, arity)
            lifted_bodies = 0
            for p_packed, arity in sorted(ref_phrases):
                p_head = _phrase_head(p_packed, arity)
                if p_head in existing_headings:
                    continue
                p_lines: List[str] = []
                p_addr = p_packed * lifter.scale
                if lifted_bodies < 60 and lifter.parser.high_mem <= p_addr < len(lifter.data) - 4:
                    try:
                        cand = lift_routine_via_cfg(lifter, p_head, p_addr + 1, min(p_addr + 320, len(lifter.data)))
                        is_i6_kit_routine = bool(
                            cand and any(
                                "*** Fatal programming error" in ln or "[stopped:" in ln
                                for ln in cand
                            )
                        )
                        if cand and len(cand) <= 35 and not is_i6_kit_routine:
                            p_lines = cand
                            lifted_bodies += 1
                    except Exception:
                        pass
                if p_lines:
                    out_p = [
                        lp if lp.rstrip().endswith((":", ";", ".")) else (f"{lp}." if idx_p == len(p_lines) - 1 else f"{lp};")
                        for idx_p, lp in enumerate(p_lines)
                    ]
                    _scan_lines(out_p)
                else:
                    out_p = ["do nothing."]
                model.rules.append(Rule(heading=p_head, multiline_body=out_p))
                existing_headings.add(p_head)

            # 1b. Closure pass: declare any nested phrase_<hex> referenced inside lifted phrase bodies
            for p_packed, arity in sorted(ref_phrases):
                p_head = _phrase_head(p_packed, arity)
                if p_head not in existing_headings:
                    model.rules.append(Rule(heading=p_head, multiline_body=["do nothing."]))
                    existing_headings.add(p_head)

            # 2. Emit To decide which <kind> is result of fn_<hex> for (x - a value) for every referenced fn_<hex>
            first_room_val = next(iter(model.rooms), "nowhere")
            def _fn_decl(fp: int) -> Tuple[str, str]:
                fk = ref_fn_types.get(fp, "number")
                if fk == "room":
                    for r in model.rules:
                        if r.multiline_body:
                            r.multiline_body = [
                                re.sub(rf"\b(result of fn_{fp:x} for [^\n:;]+?)\s+is\s+(not\s+)?0\b", r"\1 is \2nowhere", ln)
                                for ln in r.multiline_body
                            ]
                    return f"To decide which room is result of fn_{fp:x} for (x - a value)", f"decide on {first_room_val}."
                if fk == "thing":
                    for r in model.rules:
                        if r.multiline_body:
                            r.multiline_body = [
                                re.sub(rf"\b(result of fn_{fp:x} for [^\n:;]+?)\s+is\s+(not\s+)?0\b", r"\1 is \2nothing", ln)
                                for ln in r.multiline_body
                            ]
                    return f"To decide which thing is result of fn_{fp:x} for (x - a value)", "decide on the player."
                return f"To decide which number is result of fn_{fp:x} for (x - a value)", "decide on 0."

            for f_packed in sorted(ref_fns):
                f_head, f_body = _fn_decl(f_packed)
                if f_head not in existing_headings:
                    f_lines: List[str] = []
                    f_addr = f_packed * lifter.scale
                    if lifter.parser.high_mem <= f_addr < len(lifter.data) - 4:
                        try:
                            cand_f = lift_routine_via_cfg(lifter, f_head, f_addr + 1, min(f_addr + 320, len(lifter.data)))
                            is_kit_f = bool(
                                cand_f and any(
                                    "*** Fatal programming error" in ln or "[stopped:" in ln
                                    for ln in cand_f
                                )
                            )
                            has_decide = bool(cand_f and any("decide on " in ln or "decide yes" in ln or "decide no" in ln for ln in cand_f))
                            has_bad_f = bool(cand_f and any("__" in ln or "local_" in ln or "('var'" in ln or "(\"var\"" in ln for ln in cand_f))
                            if cand_f and len(cand_f) <= 35 and has_decide and not is_kit_f and not has_bad_f:
                                f_lines = cand_f
                        except Exception:
                            pass
                    if f_lines:
                        out_f = [
                            lf if lf.rstrip().endswith((":", ";", ".")) else (f"{lf}." if idx_f == len(f_lines) - 1 else f"{lf};")
                            for idx_f, lf in enumerate(f_lines)
                        ]
                        _scan_lines(out_f)
                    else:
                        out_f = [f_body]
                    model.rules.append(Rule(heading=f_head, multiline_body=out_f))
                    existing_headings.add(f_head)

            # 3. Emit named rule declarations for every referenced rule_<hex>
            for r_packed in sorted(ref_rules):
                r_head = f"This is the rule_{r_packed:x} rule"
                if r_head not in existing_headings:
                    r_addr = r_packed * lifter.scale
                    r_lines: List[str] = []
                    if lifter.parser.high_mem <= r_addr < len(lifter.data) - 4:
                        try:
                            cand_r = lift_routine_via_cfg(lifter, r_head, r_addr + 1, min(r_addr + 256, len(lifter.data)))
                            if cand_r and len(cand_r) <= 30:
                                r_lines = cand_r
                        except Exception:
                            pass
                    if r_lines:
                        out_r = [
                            lr if lr.rstrip().endswith((":", ";", ".")) else (f"{lr}." if idx_r == len(r_lines) - 1 else f"{lr};")
                            for idx_r, lr in enumerate(r_lines)
                        ]
                        _scan_lines(out_r)
                    else:
                        out_r = ["do nothing."]
                    model.rules.append(Rule(heading=r_head, multiline_body=out_r))
                    existing_headings.add(r_head)

            # 3b. Emit timed-event handlers for every referenced event_<hex> triggers in N turns from now
            seen_events: set[int] = set()
            while ref_events - seen_events:
                for ev_packed in sorted(ref_events - seen_events):
                    seen_events.add(ev_packed)
                    ev_head = f"At the time when event_{ev_packed:x} triggers"
                    if ev_head not in existing_headings:
                        ev_addr = lifter.unwrap_blkvalue_wrapper(ev_packed * lifter.scale)
                        ev_lines: List[str] = []
                        if lifter.parser.high_mem <= ev_addr < len(lifter.data) - 4:
                            try:
                                cand_ev = lift_routine_via_cfg(lifter, ev_head, ev_addr + 1, min(ev_addr + 256, len(lifter.data)))
                                if cand_ev and len(cand_ev) <= 35:
                                    ev_lines = cand_ev
                            except Exception:
                                pass
                        if ev_lines:
                            out_ev = [
                                le if le.rstrip().endswith((":", ";", ".")) else (f"{le}." if idx_e == len(ev_lines) - 1 else f"{le};")
                                for idx_e, le in enumerate(ev_lines)
                            ]
                            _scan_lines(out_ev)
                        else:
                            out_ev = ["do nothing."]
                        model.rules.append(Rule(heading=ev_head, multiline_body=out_ev))
                        existing_headings.add(ev_head)

            # 3c. Final closure for any nested phrase_*/fn_* referenced inside lifted rule_<hex>/event_<hex> bodies
            for p_packed, arity in sorted(ref_phrases):
                p_head = _phrase_head(p_packed, arity)
                if p_head not in existing_headings:
                    model.rules.append(Rule(heading=p_head, multiline_body=["do nothing."]))
                    existing_headings.add(p_head)
            for f_packed in sorted(ref_fns):
                f_head, f_body = _fn_decl(f_packed)
                if f_head not in existing_headings:
                    model.rules.append(Rule(heading=f_head, multiline_body=[f_body]))
                    existing_headings.add(f_head)

            # 4. Auto-declare or disambiguate arity for any referenced action_N custom actions
            act_idx_map = {a[0].lower(): i for i, a in enumerate(model.custom_actions) if isinstance(a, tuple) and a}
            multi_arity_rewrites: Dict[int, Dict[str, str]] = {}
            for aid, arities in sorted(ref_action_arities.items()):
                base_name = f"action_{aid}"
                if len(arities) == 1:
                    arity_str, prep = next(iter(arities))
                    decl_name = f"{base_name} it {prep}" if prep else base_name
                    if base_name in act_idx_map:
                        model.custom_actions[act_idx_map[base_name]] = (decl_name, arity_str)
                    elif decl_name not in act_idx_map:
                        act_idx_map[decl_name] = len(model.custom_actions)
                        model.custom_actions.append((decl_name, arity_str))
                else:
                    rew: Dict[str, str] = {}
                    for arity_str, prep in sorted(arities):
                        if arity_str == "nothing":
                            sname = base_name
                        elif arity_str == "one thing":
                            sname = f"{base_name}_one"
                            rew["one"] = sname
                        else:
                            sname = f"{base_name}_two"
                            rew["two"] = sname
                        decl_name = f"{sname} it {prep}" if prep else sname
                        if sname == base_name and base_name in act_idx_map:
                            model.custom_actions[act_idx_map[base_name]] = (decl_name, arity_str)
                        elif decl_name not in act_idx_map:
                            act_idx_map[decl_name] = len(model.custom_actions)
                            model.custom_actions.append((decl_name, arity_str))
                    if rew:
                        multi_arity_rewrites[aid] = rew

            if multi_arity_rewrites:
                def _rewrite_action_ln(ln: str) -> str:
                    for aid_r, rw_map in multi_arity_rewrites.items():
                        if "two" in rw_map:
                            ln = re.sub(rf"\btry\s+action_{aid_r}\s+([^;.:]+?\s+to\s+[^;.:]+)", rf"try {rw_map['two']} \1", ln)
                        if "one" in rw_map:
                            ln = re.sub(rf"\btry\s+action_{aid_r}\s+(?!to\b)([^;.:]+)", rf"try {rw_map['one']} \1", ln)
                    return ln
                for r in model.rules:
                    r.code_actions = [_rewrite_action_ln(x) for x in r.code_actions]
                    if r.multiline_body:
                        r.multiline_body = [_rewrite_action_ln(x) for x in r.multiline_body]

            # 5. Auto-declare any remaining referenced global_N variables with inferred kind
            existing_vars = {v[0] for v in model.variables if isinstance(v, tuple) and v}
            all_rule_blob = "\n".join(
                ((r.body_text or "") + "\n" + "\n".join(r.code_actions) + "\n" + "\n".join(r.multiline_body or []))
                for r in model.rules
            ) + "\n" + "\n".join(getattr(model, "scene_triggers", []))
            for gn in sorted(ref_globals):
                gname = f"global_{gn}"
                if gname not in existing_vars:
                    gkind = "number"
                    ginit = "0"
                    if re.search(rf"\b{gname}\s+is\s+(?:the\s+player|a\s+person)\b", all_rule_blob):
                        gkind = "person"
                        ginit = "yourself"
                    elif re.search(rf"\b{gname}\s+is\s+(?:the\s+location|a\s+room)\b", all_rule_blob):
                        gkind = "room"
                        ginit = next(iter(model.rooms), "room")
                    elif re.search(rf"\b(?:the\s+(?:noun|second\s+noun|player|location)\s+is\s+{gname}|{gname}\s+is\s+(?:nothing|a\s+thing|an\s+object|the\s+noun))\b", all_rule_blob):
                        gkind = "object"
                        ginit = "nothing"
                    model.variables.append((gname, gkind, ginit))
                    existing_vars.add(gname)

            # 5b. Sync named variables and auto-declare referenced gvar_N (Global_Vars slots) with binary types/values
            gv_info = getattr(lifter, "gv_var_info", {})
            if gv_info:
                _new_vars = []
                for vn, vt, vi in model.variables:
                    if vn in gv_info:
                        _g_vt, _g_vi = gv_info[vn]
                        if vt == "truth state that varies" and _g_vt == "number that varies" and _g_vi in ("0", "1"):
                            _new_vars.append((vn, vt, "true" if _g_vi == "1" else "false"))
                        else:
                            _new_vars.append((vn, _g_vt, _g_vi))
                    else:
                        _new_vars.append((vn, vt, vi))
                model.variables = _new_vars
            for m_gv in re.finditer(r"\bgvar_(\d+)\b", all_rule_blob):
                gv_name = f"gvar_{m_gv.group(1)}"
                if gv_name not in existing_vars:
                    vt_g, vi_g = gv_info.get(gv_name, ("number that varies", "0"))
                    model.variables.append((gv_name, vt_g, vi_g))
                    existing_vars.add(gv_name)

            # 5b2. Infer 'object that varies' for gvar_N used in move/object comparisons, and normalize 0/1/obj_idx/off-stage
            _obj_idx_names = {}
            for _oi, _oo in getattr(self.story, "objects_by_addr", {}).items():
                _onm = getattr(_oo, "hardware_name", "") or getattr(_oo, "short_name", "")
                if _onm and not _onm.startswith(("(", "Class", "Object", "Routine", "String", "VPH_", "K")):
                    _obj_idx_names[_oi] = _onm
            _obj_gvars = set()
            _thing_room_names = {t.lower() for t in model.things} | {r.lower() for r in model.rooms} | {d.lower() for d in model.doors} | {"the noun", "the second noun", "the player", "yourself", "nothing"}
            _kind_names_low = {k[0].lower() for k in model.custom_kinds} | {"thing", "person", "animal", "container", "supporter", "door", "weapon", "object"}
            for _gv_m in re.finditer(r"\bmove\s+(gvar_\d+)\s+to\b", all_rule_blob):
                _obj_gvars.add(_gv_m.group(1))
            for _gv_m in re.finditer(r"\b(?:now|if)\s+(gvar_\d+)\s+is\s+(?:not\s+)?(?:(?:a|an|the)\s+)?([a-zA-Z0-9_\- ]+?)(?=[:;\n.]|\s+(?:and|or)\b|$)", all_rule_blob):
                _gvn, _rhs_v = _gv_m.group(1), _gv_m.group(2).strip().lower()
                if _rhs_v in _thing_room_names or _rhs_v in _kind_names_low or ("the " + _rhs_v) in _thing_room_names:
                    _obj_gvars.add(_gvn)
            _obj_fn_ids = set()
            if _obj_gvars:
                _retyped_vars = []
                for _vn, _vt, _vi in model.variables:
                    if _vn in _obj_gvars:
                        _new_vi = _vi
                        if _vi in ("0", "", '""'):
                            _new_vi = "nothing"
                        elif _vi.isdigit() and int(_vi) in _obj_idx_names:
                            _new_vi = _obj_idx_names[int(_vi)]
                        _retyped_vars.append((_vn, "object that varies", _new_vi))
                    else:
                        _retyped_vars.append((_vn, _vt, _vi))
                model.variables = _retyped_vars
                pass
                for _ogv in _obj_gvars:
                    for _mf in re.finditer(rf"\bnow\s+{re.escape(_ogv)}\s+is\s+\(?result\s+of\s+fn_([0-9a-f]+)\b", all_rule_blob):
                        _obj_fn_ids.add(_mf.group(1))
            for _fid, _fvt in ref_fn_types.items():
                if _fvt in ("object", "thing", "room"):
                    _obj_fn_ids.add(f"{_fid:x}")
            if _obj_fn_ids:
                for _r in model.rules:
                    for _ofn in _obj_fn_ids:
                        if _r.heading.startswith(f"To decide which number is result of fn_{_ofn} "):
                            _r.heading = _r.heading.replace("To decide which number is ", "To decide which object is ", 1)
                            if _r.multiline_body == ["decide on 0."]:
                                _r.multiline_body = ["decide on nothing."]

            _truth_vars = [vn for vn, vt, _ in model.variables if "truth state" in vt]
            _text_vars = [vn for vn, vt, _ in model.variables if "text" in vt]
            _known_obj_names = {t.lower() for t in model.things} | {d.lower() for d in model.doors} | {"the player", "yourself", "the noun", "the second noun"}
            model.condition_phrases = [
                re.sub(r"\bplay\s+is\s+happening\b", "entire game is happening", cp)
                for cp in model.condition_phrases
            ]
            for _r in model.rules:
                if not _r.multiline_body:
                    continue
                _new_body = []
                for _ln in _r.multiline_body:
                    # location of X is [not] 0 -> off-stage / nothing
                    _ln = re.sub(
                        r"\b(?:the\s+)?location\s+of\s+the\s+location\s+is\s+(not\s+)?0\b",
                        lambda m: f"the location is {'not ' if m.group(1) else ''}nothing",
                        _ln,
                    )
                    _ln = re.sub(
                        r"\b(?:the\s+)?location\s+of\s+([a-zA-Z0-9_\- ]+?)\s+is\s+(not\s+)?0\b",
                        lambda m: f"{m.group(1).strip()} is {'not ' if m.group(2) else ''}off-stage",
                        _ln,
                    )
                    for _ogv in _obj_gvars:
                        if _ogv in _ln:
                            _ln = re.sub(
                                rf"\bnow\s+{re.escape(_ogv)}\s+is\s+(\d+)\b",
                                lambda m, _o=_ogv: f"now {_o} is {'nothing' if int(m.group(1)) == 0 else _obj_idx_names.get(int(m.group(1)), m.group(1))}",
                                _ln,
                            )
                            _ln = re.sub(
                                rf"\b{re.escape(_ogv)}\s+is\s+(not\s+)?(\d+)\b",
                                lambda m, _o=_ogv: f"{_o} is {'not ' if m.group(1) else ''}{'nothing' if int(m.group(2)) == 0 else _obj_idx_names.get(int(m.group(2)), m.group(2))}",
                                _ln,
                            )
                    for _tv in _truth_vars:
                        if _tv in _ln:
                            _ln = re.sub(rf"\bnow\s+{re.escape(_tv)}\s+is\s+0\b", f"now {_tv} is false", _ln)
                            _ln = re.sub(rf"\bnow\s+{re.escape(_tv)}\s+is\s+1\b", f"now {_tv} is true", _ln)
                            _ln = re.sub(rf"\b{re.escape(_tv)}\s+is\s+not\s+0\b", f"{_tv} is true", _ln)
                            _ln = re.sub(rf"\b{re.escape(_tv)}\s+is\s+0\b", f"{_tv} is false", _ln)
                            _ln = re.sub(rf"\b{re.escape(_tv)}\s+is\s+not\s+1\b", f"{_tv} is false", _ln)
                            _ln = re.sub(rf"\b{re.escape(_tv)}\s+is\s+1\b", f"{_tv} is true", _ln)
                    _ln = re.sub(r"\bplay\s+is\s+happening\b", "entire game is happening", _ln)
                    # Rewrite <known_obj> is [not] 0 -> <known_obj> is [not] nothing
                    _m_o0 = re.search(r"\b(if|while)\s+([a-zA-Z0-9_\- ]+?)\s+is\s+(not\s+)?0\b", _ln)
                    if _m_o0 and _m_o0.group(2).strip().lower() in _known_obj_names:
                        _ln = _ln[:_m_o0.start()] + f"{_m_o0.group(1)} {_m_o0.group(2).strip()} is {'not ' if _m_o0.group(3) else ''}nothing" + _ln[_m_o0.end():]
                    for _ofn in _obj_fn_ids:
                        if f"fn_{_ofn}" in _ln:
                            _ln = re.sub(
                                rf"(\(?result\s+of\s+fn_{re.escape(_ofn)}\b[^)\n]*\)?)\s+is\s+(not\s+)?0\b",
                                lambda m: f"{m.group(1)} is {'not ' if m.group(2) else ''}nothing",
                                _ln,
                            )
                    for _tgv in _text_vars:
                        if _tgv in _ln:
                            def _res_txt_addr(m):
                                addr_i = int(m.group(1))
                                s_dec = lifter.resolve_string_block(addr_i)
                                if not s_dec and lifter.parser.high_mem <= addr_i * lifter.scale < len(lifter.data):
                                    try:
                                        s_dec, _ = lifter.parser.decode_zstring(addr_i * lifter.scale)
                                    except Exception:
                                        s_dec = None
                                if s_dec is not None:
                                    s_esc = s_dec.replace('"', "'")
                                    return f'now {_tgv} is "{s_esc}"'
                                return f'now {_tgv} is ""'
                            _ln = re.sub(rf"\bnow\s+{re.escape(_tgv)}\s+is\s+(\d+)\b", _res_txt_addr, _ln)
                    _new_body.append(_ln)
                _r.multiline_body = _new_body
                if _r.heading.startswith("To run phrase_"):
                    _b_txt = " ".join(_new_body)
                    if "*** Run-time problem P" in _b_txt:
                        _r.multiline_body = ["do nothing."]
                    elif "(a1 - a value)" in _r.heading and any(k in _b_txt for k in ("a1 is not the player", "a1 is not a door", "move a1 to", "remove a1 from play")):
                        _r.heading = _r.heading.replace("(a1 - a value)", "(a1 - an object)")
                if _r.heading.startswith("To decide which ") and " is result of fn_" in _r.heading:
                    _b_txt = " ".join(_new_body)
                    _fn_m = re.search(r"\bresult of (fn_[0-9a-f]+)\b", _r.heading)
                    _fn_tok = _fn_m.group(1) if _fn_m else ""
                    _called_with_zero = bool(_fn_tok and re.search(rf"\bresult of {re.escape(_fn_tok)}\s+for\s+0\b", all_rule_blob))
                    _called_with_obj = bool(_fn_tok and re.search(rf"\bresult of {re.escape(_fn_tok)}\s+for\s+(?!0\b)", all_rule_blob))
                    if _r.heading.startswith("To decide which object "):
                        _r.multiline_body = ["decide on nothing."]
                    elif _called_with_obj and ("x is not 0" in _b_txt or "x is less than 0" in _b_txt or "x is 0" in _b_txt):
                        _r.multiline_body = ["decide on 0."]
                    elif _called_with_zero and ("holder of x" in _b_txt or "x is an " in _b_txt or "x is a " in _b_txt):
                        _r.multiline_body = ["decide on 0."]

            # 5c. Ensure To run phrase_... parameters compared against 0 use 'nothing' if called with or acting on objects
            obj_phrases: Set[str] = set()
            for m_call in re.finditer(r"run\s+(phrase_[0-9a-f]+)\s+with\s+([^;\n.]+)", all_rule_blob):
                p_name, arg_s = m_call.group(1), m_call.group(2)
                if re.search(r"\b(?:the\s+(?:noun|second\s+noun|player)|yourself)\b", arg_s):
                    obj_phrases.add(p_name)
            for r in model.rules:
                if r.heading.startswith("To run phrase_") and r.multiline_body:
                    body_s = "\n".join(r.multiline_body)
                    is_obj_body = bool(re.search(r"\b(?:remove\s+a\d+\s+from\s+play|move\s+a\d+\s+to|a\d+\s+is\s+(?:not\s+)?(?:the\s+player|a\s+door|a\s+thing))\b", body_s))
                    pname_m = re.match(r"To run (phrase_[0-9a-f]+)", r.heading)
                    if is_obj_body or (pname_m and pname_m.group(1) in obj_phrases):
                        r.multiline_body = [
                            re.sub(r"\bif\s+(a\d+)\s+is\s+(not\s+)?0\b", r"if \1 is \2nothing", ln)
                            for ln in r.multiline_body
                        ]

            _kov_val_set = {v.lower() for vs in model.kinds_of_value.values() for v in vs}
            if _kov_val_set:
                model.either_or_properties = [p for p in model.either_or_properties if p.lower() not in _kov_val_set]
                for _th_obj in things_dict.values():
                    if _th_obj.can_be_conditions:
                        _th_obj.can_be_conditions = [c for c in _th_obj.can_be_conditions if c.lower() not in _kov_val_set]

            # 6. Auto-declare inferred test_attr_setters predicates (like 'concealing') if used in rules
            eop_cur = {p.lower() for p in model.either_or_properties} | kind_owned_set
            cond_blob = "\n".join(model.condition_phrases).lower()
            for pred_adj in set(getattr(lifter, "test_attr_setters", {}).values()):
                pl = pred_adj.lower()
                if pl not in eop_cur and pl not in cond_blob and pl not in BUILTIN_THING_ADJS and re.search(rf"\bis\s+(?:not\s+)?{re.escape(pl)}\b", all_rule_blob):
                    model.either_or_properties.append(pred_adj)
                    eop_cur.add(pl)

        elif getattr(self.story, "raw_data", None) and self.story.raw_data.startswith(b"Glul"):
            glx_lifter = GlulxLifter(self.story, model)
            existing_vars_g = {v[0] for v in model.variables if isinstance(v, tuple) and v}
            all_rule_blob_g = "\n".join(
                ((r.body_text or "") + "\n" + "\n".join(r.code_actions) + "\n" + "\n".join(r.multiline_body or []))
                for r in model.rules
            ) + "\n" + "\n".join(getattr(model, "scene_triggers", []))
            gv_info_g = getattr(glx_lifter, "gv_var_info", {})
            if gv_info_g:
                model.variables = [
                    (vn, gv_info_g[vn][0], gv_info_g[vn][1]) if vn in gv_info_g else (vn, vt, vi)
                    for vn, vt, vi in model.variables
                ]
            for m_gv in re.finditer(r"\bgvar_(\d+)\b", all_rule_blob_g):
                gv_name = f"gvar_{m_gv.group(1)}"
                if gv_name not in existing_vars_g:
                    vt_g, vi_g = gv_info_g.get(gv_name, ("number that varies", "0"))
                    model.variables.append((gv_name, vt_g, vi_g))
                    existing_vars_g.add(gv_name)

            # Lift referenced Glulx phrase_<hex> and fn_<hex> user helper routines
            from uninform.glulx_cfg import lift_glulx_routine_via_cfg
            existing_headings_g = {r.heading for r in model.rules}
            ref_phrases_g: set[tuple[int, int]] = set()
            ref_fns_g: set[int] = set()

            def _scan_glx_lines(lines_g: List[str]) -> None:
                for ln in lines_g:
                    no_q = re.sub(r'"[^"]*"', '""', ln)
                    interp = " ".join(re.findall(r"\[[^\]]+\]", ln))
                    for m_p in re.finditer(r"\bphrase_([0-9a-f]+)\b", no_q):
                        p_addr = int(m_p.group(1), 16)
                        m_w = re.search(rf"\bphrase_{m_p.group(1)}\s+with\s+([^;.:]+)", no_q)
                        arity = len([x for x in re.split(r"\s+and\s+|,", m_w.group(1)) if x.strip()]) if m_w else 0
                        ref_phrases_g.add((p_addr, arity))
                    for m_f in re.finditer(r"\bfn_([0-9a-f]+)\b", no_q + " " + interp):
                        ref_fns_g.add(int(m_f.group(1), 16))

            for r in model.rules:
                _scan_glx_lines(([r.body_text] if r.body_text else []) + list(r.code_actions or []) + list(r.multiline_body or []))

            for p_addr, arity in sorted(ref_phrases_g):
                if arity == 0:
                    p_head = f"To run phrase_{p_addr:x}"
                else:
                    args_decl = " and ".join(f"(a{k} - a value)" for k in range(1, arity + 1))
                    p_head = f"To run phrase_{p_addr:x} with {args_decl}"
                if p_head in existing_headings_g:
                    continue
                p_lines_g: List[str] = []
                if 0x100 <= p_addr < glx_lifter.ramstart:
                    try:
                        sub_i = glx_lifter.disassemble_routine(p_addr, max_instructions=80, strict_return=False)
                        cand_g = lift_glulx_routine_via_cfg(glx_lifter, p_head, sub_i)
                        if cand_g and len(cand_g) <= 35 and not any("ram_" in ln or "local_" in ln or "__" in ln for ln in cand_g):
                            p_lines_g = cand_g
                    except Exception:
                        pass
                if p_lines_g:
                    out_pg = [
                        lp if lp.rstrip().endswith((":", ";", ".")) else (f"{lp}." if idx_p == len(p_lines_g) - 1 else f"{lp};")
                        for idx_p, lp in enumerate(p_lines_g)
                    ]
                    _scan_glx_lines(out_pg)
                else:
                    out_pg = ["do nothing."]
                model.rules.append(Rule(heading=p_head, multiline_body=out_pg))
                existing_headings_g.add(p_head)

            for f_addr in sorted(ref_fns_g):
                f_head = f"To decide which number is result of fn_{f_addr:x} for (x - a value)"
                if f_head in existing_headings_g:
                    continue
                f_lines_g: List[str] = []
                if 0x100 <= f_addr < glx_lifter.ramstart:
                    try:
                        sub_i = glx_lifter.disassemble_routine(f_addr, max_instructions=80, strict_return=False)
                        cand_fg = lift_glulx_routine_via_cfg(glx_lifter, f_head, sub_i)
                        has_dec = bool(cand_fg and any("decide on " in ln for ln in cand_fg))
                        if cand_fg and len(cand_fg) <= 35 and has_dec and not any("ram_" in ln or "local_" in ln or "__" in ln for ln in cand_fg):
                            f_lines_g = cand_fg
                    except Exception:
                        pass
                if f_lines_g:
                    out_fg = [
                        lf if lf.rstrip().endswith((":", ";", ".")) else (f"{lf}." if idx_f == len(f_lines_g) - 1 else f"{lf};")
                        for idx_f, lf in enumerate(f_lines_g)
                    ]
                else:
                    out_fg = ["decide on 0."]
                model.rules.append(Rule(heading=f_head, multiline_body=out_fg))
                existing_headings_g.add(f_head)

        # Batch 10: promote shared custom-kind printed_plural_name to kind_printed_plural_names
        for ck_name, _ in model.custom_kinds:
            ck_things = [th for th in model.things.values() if th.kind.lower() == ck_name.lower()]
            if ck_things:
                pl_vals = {th.printed_plural_name for th in ck_things if th.printed_plural_name}
                if len(pl_vals) == 1 and all(th.printed_plural_name for th in ck_things):
                    shared_pl = next(iter(pl_vals))
                    model.kind_printed_plural_names[ck_name] = shared_pl
                    for th in ck_things:
                        th.printed_plural_name = ""

        # Batch 10: populate custom activities and custom rulebooks (with ordered rules) from active lifter
        _b10_lifter = locals().get("z_lifter") or locals().get("glx_lifter")
        if _b10_lifter is not None:
            if getattr(_b10_lifter, "use_undo_prevention", False):
                model.use_undo_prevention = True
            _all_rule_blob = " ".join(
                (r.heading or "") + " " + " ".join(r.code_actions) + " " + " ".join(r.multiline_body or [])
                for r in model.rules
            ).lower()
            for _aid, _aname in sorted(getattr(_b10_lifter, "custom_activities", {}).items()):
                if re.fullmatch(r"activity_\d+", _aname.lower()) and _aname.lower() not in _all_rule_blob:
                    continue
                if all(ca[0].lower() != _aname.lower() for ca in model.custom_activities):
                    model.custom_activities.append((_aname, None))

            _existing_h = {r.heading for r in model.rules}
            for _rb_id, (_rb_name, _ordered_rules) in sorted(getattr(_b10_lifter, "discovered_custom_rulebooks", {}).items()):
                if _rb_name not in model.custom_rulebooks:
                    model.custom_rulebooks.append(_rb_name)
                _rb_art = "An" if _rb_name[:1].lower() in "aeiou" else "A"
                for _r_addr, _r_name in _ordered_rules:
                    _r_head = f"{_rb_art} {_rb_name} rule (this is the {_r_name})" if _r_name else f"{_rb_art} {_rb_name} rule"
                    if _r_head in _existing_h:
                        continue
                    # Detect `does nothing` rule (starts with unconditional rfalse / return 0)
                    _is_noop = False
                    if is_zcode:
                        from uninform.zcode_cfg import decode_z_inst
                        _zi0 = decode_z_inst(_b10_lifter, _r_addr + 1)
                        if _zi0 and (
                            _zi0.op == "rfalse"
                            or (_zi0.op == "jz" and _zi0.ops == [1] and _zi0.branch_on_true is False and _zi0.branch_target == 0)
                        ):
                            _is_noop = True
                    else:
                        _gi0 = _b10_lifter.disassemble_routine(_r_addr, max_instructions=3, strict_return=False)
                        if _gi0 and _gi0[0].name in ("return", "jump") and _gi0[0].operands and _gi0[0].operands[0].val == 0:
                            _is_noop = True
                    if _is_noop:
                        model.rules.append(Rule(heading=_r_head, rule_type="General", multiline_body=["do nothing."]))
                        _existing_h.add(_r_head)
                        continue
                    _lifted_r = _b10_lifter.lift_rule(_r_head, _r_addr)
                    if _lifted_r:
                        model.rules.append(_lifted_r)
                        _existing_h.add(_r_head)

        from uninform.extensions import detect_and_filter_extensions
        detect_and_filter_extensions(model, self.story)

        return model

    def _extract_metadata(self) -> StoryMetadata:
        meta = StoryMetadata()
        if self.blorb and self.blorb.metadata:
            b_meta = self.blorb.metadata
            meta.title = b_meta.get("title", "Untitled")
            meta.author = b_meta.get("author", "Anonymous")
            meta.headline = b_meta.get("headline", "")
            meta.ifid = b_meta.get("ifid", "")
            meta.first_published = b_meta.get("firstpublished", "")
            meta.genre = b_meta.get("genre", "")
            meta.description = b_meta.get("description", "")
            if b_meta.get("release") and str(b_meta["release"]).isdigit():
                meta.release_number = int(b_meta["release"])
        else:
            meta.title = "Untitled"
            meta.author = "Anonymous"
        if meta.release_number is None and self.story.raw_data and len(self.story.raw_data) >= 0x36:
            raw_d = self.story.raw_data
            if raw_d[:4] == b"Glul":
                rel_v = struct.unpack(">H", raw_d[0x34:0x36])[0]
            elif raw_d[0] in (3, 4, 5, 6, 7, 8):
                rel_v = struct.unpack(">H", raw_d[2:4])[0]
            else:
                rel_v = 1
            if 1 < rel_v < 10000:
                meta.release_number = rel_v
        return meta

    def _is_kind(self, obj: GlulxObject, kind_keyword: str) -> bool:
        if kind_keyword in obj.attribute_names:
            return True
        for p in obj.properties.values():
            if p.name == "name":
                for w in p.words:
                    if 0 < w < len(self.story.all_strings):
                        pass
        return False

    def _determine_kind(self, obj: GlulxObject) -> str:
        attrs = obj.attribute_names
        p2_words = []
        for pname in ("prop_2", "i7_kind"):
            p = obj.props_by_name.get(pname)
            if p:
                p2_words.extend(p.words)

        def inherits(kname: str) -> bool:
            for w in p2_words:
                target_obj = self.objects_by_addr.get(w)
                if target_obj:
                    tname = target_obj.short_name or target_obj.hardware_name
                    if tname.startswith("K") and "_" in tname and tname.split("_", 1)[1] == kname:
                        return True
            return False

        # Check custom kinds first, preferring the most specific (deepest) sub-kind
        matched_ck = [
            custom_k
            for custom_k, _ in self.story.custom_kinds
            if inherits(custom_k.replace(" ", "_").replace("-", "_"))
        ]
        if matched_ck:
            if len(matched_ck) == 1:
                return matched_ck[0]
            parent_map = {ck.lower(): pk.lower() for ck, pk in self.story.custom_kinds}
            ancestors_of_matched: Set[str] = set()
            for mk in matched_ck:
                cur_k = parent_map.get(mk.lower())
                seen_k: Set[str] = set()
                while cur_k and cur_k not in seen_k:
                    seen_k.add(cur_k)
                    ancestors_of_matched.add(cur_k)
                    cur_k = parent_map.get(cur_k)
            leaves = [mk for mk in matched_ck if mk.lower() not in ancestors_of_matched]
            return leaves[-1] if leaves else matched_ck[-1]

        if inherits("vehicle"):
            return "vehicle"
        elif "container" in attrs or inherits("container"):
            return "container"
        elif "supporter" in attrs or inherits("supporter"):
            return "supporter"
        elif inherits("animal"):
            return "animal"
        elif "animate" in attrs or "person" in attrs or inherits("person") or inherits("man") or inherits("woman"):
            if "female" in attrs or inherits("woman"):
                return "woman"
            elif "male" in attrs or inherits("man"):
                return "man"
            return "person"
        elif "switchable" in attrs or inherits("device"):
            return "device"
        elif inherits("backdrop"):
            return "backdrop"
        return "thing"

    _DEFAULT_KIND_PLURALS = {
        "things", "rooms", "containers", "supporters", "people", "men", "women",
        "animals", "devices", "doors", "backdrops", "vehicles", "directions",
        "regions", "player's holdalls", "objects", "values", "kinds",
    }

    def _get_custom_plural_prop(self, obj: GlulxObject) -> str:
        pl = self._get_text_prop(obj, "plural").strip()
        if not pl:
            # Check inherited class plural property (Z-code stores kind plural on class object)
            for pname in ("prop_2", "i7_kind"):
                p = obj.props_by_name.get(pname)
                if p:
                    for w in p.words:
                        cls_obj = self.objects_by_addr.get(w)
                        if cls_obj:
                            cpl = self._get_text_prop(cls_obj, "plural").strip()
                            if cpl:
                                pl = cpl
                                break
                if pl:
                    break
        if pl and pl.lower() not in self._DEFAULT_KIND_PLURALS:
            return pl
        return ""

    def _get_text_prop(self, obj: GlulxObject, prop_name: str) -> str:
        if prop_name in obj.props_by_name:
            p = obj.props_by_name[prop_name]
            if hasattr(p, "decoded_text") and p.decoded_text:
                return p.decoded_text
            if p.words and p.words[0] in self.story.all_strings:
                return self.story.all_strings[p.words[0]]
        return ""

    def _get_zcode_lifter(self, model: Optional[WorldModel] = None) -> ZCodeLifter:
        """Return a cached ZCodeLifter for this story, updating its model reference."""
        if self._zcode_lifter is None:
            self._zcode_lifter = ZCodeLifter(self.story, model)
        else:
            self._zcode_lifter.model = model
            if model is not None:
                self._zcode_lifter.ram_to_table = {
                    t.ram_address: t for t in getattr(model, "tables", []) if getattr(t, "ram_address", None)
                }
        return self._zcode_lifter

    def _extract_rules(self, model: Optional[WorldModel] = None) -> List[Rule]:
        rules: List[Rule] = []
        raw = self.story.raw_data
        is_glulx = hasattr(self.story, "raw_data") and self.story.raw_data and self.story.raw_data.startswith(b"Glul")
        is_zcode = self.story.inform_version.startswith("Z-code")
        lifter = GlulxLifter(self.story, model) if is_glulx else (self._get_zcode_lifter(model) if is_zcode else None)

        if lifter and getattr(lifter, "quip_to_name", None):
            for q in lifter.quip_to_name.values():
                if q not in model.custom_quips and q not in ("the", "a", "an", "noun", "second noun"):
                    model.custom_quips.append(q)
            model.custom_quips.sort()

        seen_heading_counts: Dict[str, int] = {}
        used_rw_addrs: Set[int] = set()
        for pos, heading in self.story.rule_strings:
            norm_heading = heading.strip().lower()
            is_custom_rb_rule = (
                norm_heading.endswith(" rule")
                and (
                    norm_heading.endswith(" reaction rule")
                    or (
                        norm_heading.startswith(("a ", "an ", "the last ", "last "))
                        and not norm_heading.endswith(("turn sequence rule", "action-processing rule"))
                    )
                )
            )
            if norm_heading.endswith(" rulebook") or (norm_heading.endswith(" rule") and not is_custom_rb_rule):
                continue
            if norm_heading in STANDARD_RULES:
                continue
            if "moving blanks" in norm_heading or "nameless rule" in norm_heading:
                continue

            raw_heading = heading
            # Strip internal compiler "trying " from rule headings
            heading = re.sub(r"\b(Before|Instead of|After|Check|Carry out|Report)\s+trying\s+", r"\1 ", heading)

            rule_type = "Instead"
            for r_t in ("Instead", "After", "Before", "Check", "Carry out", "Report", "Every turn", "Does the player mean", "Persuasion", "A persuasion", "Unsuccessful attempt", "An unsuccessful attempt"):
                if heading.startswith(r_t):
                    rule_type = r_t
                    break

            cnt = seen_heading_counts.get(heading, 0) + 1
            seen_heading_counts[heading] = cnt
            lookup_key = heading if cnt == 1 else f"{heading}#{cnt}"
            raw_lookup_key = raw_heading if cnt == 1 else f"{raw_heading}#{cnt}"
            rw = self.story.rule_routines.get(lookup_key) or self.story.rule_routines.get(raw_lookup_key) or self.story.rule_routines.get(heading) or self.story.rule_routines.get(raw_heading)
            if not rw and is_glulx and lifter:
                rw = lifter._find_rule_routine_by_name(heading) or lifter._find_rule_routine_by_name(raw_heading)
            is_unlikely = False
            say_instead = False
            end_story = False
            body_text: Optional[str] = None
            code_actions: List[str] = []
            multiline_body: Optional[List[str]] = None

            end_story_saying: Optional[str] = None
            end_story_finally = False

            if rw and lifter:
                used_rw_addrs.add(rw)
                lifted = lifter.lift_rule(heading, rw)
                body_text = lifted.body_text
                code_actions = lifted.code_actions
                multiline_body = lifted.multiline_body
                end_story = lifted.end_story
                end_story_saying = getattr(lifted, "end_story_saying", None)
                end_story_finally = getattr(lifted, "end_story_finally", False)
                is_unlikely = lifted.is_unlikely
                say_instead = getattr(lifted, "say_instead", False)
                if "does the player mean" in norm_heading:
                    _dtpm_outcomes = ("it is very likely", "it is likely", "it is possible", "it is unlikely", "it is very unlikely")
                    _has_dtpm = any(
                        any(o in ln.lower() for o in _dtpm_outcomes)
                        for ln in (multiline_body or []) + (code_actions or [])
                    )
                    if not _has_dtpm:
                        body_text = None
                        code_actions = []
                        multiline_body = None
                        is_unlikely = True
                elif not body_text and not code_actions and not multiline_body:
                    raw_body = self._find_rule_body_text(pos, heading)
                    if raw_body:
                        body_text, multiline_body = self._parse_rule_raw_body(raw_body)
            elif "does the player mean" in norm_heading:
                is_unlikely = True
            elif False:
                used_rw_addrs.add(rw)
                lifted = lifter.lift_rule(heading, rw)
                body_text = lifted.body_text
                code_actions = lifted.code_actions
                multiline_body = lifted.multiline_body
                end_story = lifted.end_story
                end_story_saying = getattr(lifted, "end_story_saying", None)
                end_story_finally = getattr(lifted, "end_story_finally", False)
                is_unlikely = lifted.is_unlikely
                say_instead = getattr(lifted, "say_instead", False)
                if not body_text and not code_actions and not multiline_body:
                    raw_body = self._find_rule_body_text(pos, heading)
                    if raw_body:
                        body_text, multiline_body = self._parse_rule_raw_body(raw_body)
            else:
                if rw and self.story.inform_version.startswith("Z-code"):
                    for cp in range(rw, min(rw + 100, len(raw) - 4)):
                        if (raw[cp] == 0x0d and raw[cp+1] == 0x31 and raw[cp+2] == 0x00) or \
                           (raw[cp] == 0xcd and raw[cp+1] == 0x4f and raw[cp+2] == 0x30):
                            end_story = True
                            break
                raw_body = self._find_rule_body_text(pos, heading)
                if raw_body:
                    body_text, multiline_body = self._parse_rule_raw_body(raw_body)

            rule = Rule(
                heading=heading,
                rule_type=rule_type,
                body_text=body_text,
                code_actions=code_actions,
                end_story=end_story,
                end_story_saying=end_story_saying,
                end_story_finally=end_story_finally,
                is_unlikely=is_unlikely,
                say_instead=say_instead,
                multiline_body=multiline_body
            )
            rules.append(rule)

        # Fallback for release-mode Z-code stories where PrintRuleName strings were stripped
        if is_zcode and lifter and getattr(self.story, "rule_routines", None):
            for r_heading, rw in self.story.rule_routines.items():
                if not rw or rw in used_rw_addrs:
                    continue
                if r_heading.strip().lower() in STANDARD_RULES:
                    continue
                used_rw_addrs.add(rw)
                lifted = lifter.lift_rule(r_heading, rw)
                is_substantive = bool(
                    lifted.multiline_body
                    or lifted.end_story
                    or lifted.is_unlikely
                    or lifted.body_text
                    or (lifted.code_actions and lifted.code_actions != ["do nothing"])
                )
                if not is_substantive:
                    continue
                out_heading = r_heading
                m_synth = re.match(r"^Story rule at ([0-9a-fA-F]+)$", r_heading)
                if m_synth:
                    out_heading = f"This is the rule_{m_synth.group(1).lower()} rule"
                rules.append(Rule(
                    heading=out_heading,
                    rule_type="General",
                    body_text=lifted.body_text,
                    code_actions=lifted.code_actions,
                    end_story=lifted.end_story,
                    end_story_saying=getattr(lifted, "end_story_saying", None),
                    end_story_finally=getattr(lifted, "end_story_finally", False),
                    is_unlikely=lifted.is_unlikely,
                    say_instead=getattr(lifted, "say_instead", False),
                    multiline_body=lifted.multiline_body,
                ))

        if is_glulx and lifter:
            existing_glulx_heads = {r.heading for r in rules}
            ref_glulx_ev: Set[int] = set()
            for r in rules:
                for ln in list(r.code_actions or []) + (r.multiline_body or []):
                    for m_ev in re.finditer(r"\bevent_([0-9a-f]+)\s+triggers\s+in\b", ln, re.IGNORECASE):
                        ref_glulx_ev.add(int(m_ev.group(1), 16))
            seen_glulx_ev: Set[int] = set()
            while ref_glulx_ev - seen_glulx_ev:
                for ev_addr in sorted(ref_glulx_ev - seen_glulx_ev):
                    seen_glulx_ev.add(ev_addr)
                    ev_head = f"At the time when event_{ev_addr:x} triggers"
                    if ev_head in existing_glulx_heads:
                        continue
                    lifted_ev = lifter.lift_rule(ev_head, ev_addr)
                    for ln in list(lifted_ev.code_actions or []) + (lifted_ev.multiline_body or []):
                        for m_ev in re.finditer(r"\bevent_([0-9a-f]+)\s+triggers\s+in\b", ln, re.IGNORECASE):
                            ref_glulx_ev.add(int(m_ev.group(1), 16))
                    rules.append(Rule(
                        heading=ev_head,
                        rule_type="General",
                        body_text=lifted_ev.body_text,
                        code_actions=lifted_ev.code_actions,
                        end_story=lifted_ev.end_story,
                        end_story_saying=getattr(lifted_ev, "end_story_saying", None),
                        end_story_finally=getattr(lifted_ev, "end_story_finally", False),
                        is_unlikely=lifted_ev.is_unlikely,
                        say_instead=getattr(lifted_ev, "say_instead", False),
                        multiline_body=lifted_ev.multiline_body or (None if (lifted_ev.body_text or lifted_ev.code_actions or lifted_ev.end_story) else ["do nothing."]),
                    ))
                    existing_glulx_heads.add(ev_head)

        seen_rule_sigs: Set[Tuple[str, Optional[str], Tuple[str, ...], Tuple[str, ...], bool]] = set()
        dedup_rules: List[Rule] = []
        for r in rules:
            sig = (
                r.heading.strip().lower(),
                r.body_text,
                tuple(r.code_actions),
                tuple(r.multiline_body or ()),
                bool(r.end_story),
            )
            if sig not in seen_rule_sigs:
                seen_rule_sigs.add(sig)
                dedup_rules.append(r)
        return dedup_rules

    def _parse_rule_raw_body(self, raw_body: str) -> Tuple[Optional[str], Optional[List[str]]]:
        """Parse raw body text found from strings or rule metadata.
        Handles Inform 7 compiler phrase tracing annotations like '[1: ...]' or '[1: say "..."]'.
        Returns (body_text, multiline_body).
        """
        raw_body = raw_body.strip()
        phrase_m = re.match(r'^\s*\[\d+:\s*(.*?)\s*\]\s*$', raw_body, re.DOTALL)
        if phrase_m:
            inner = phrase_m.group(1).strip()
            say_m = re.match(r'^say\s+["\'](.*)["\']$', inner, re.DOTALL)
            if say_m:
                return _clean_rule_str(say_m.group(1)), None
            else:
                term = "." if not inner.endswith((".", ";")) else ""
                return None, [inner + term]
        if raw_body.startswith("["):
            return None, None
        return _clean_rule_str(raw_body), None

    def _find_rule_body_text(self, heading_pos: int, heading: str) -> Optional[str]:
        raw = self.story.raw_data
        if not raw:
            return None

        # Z-machine routine string extraction
        if self.story.inform_version.startswith("Z-code"):
            scale = 8 if self.story.version in (6, 7, 8) else (2 if self.story.version <= 3 else 4)
            rw = self.story.rule_routines.get(heading)
            if rw:
                for cp in range(rw, min(rw + 120, len(raw) - 4)):
                    if raw[cp] == 0xcd and raw[cp+1] == 0x4f and raw[cp+2] == 0x30:
                        addr = struct.unpack(">H", raw[cp+3:cp+5])[0]
                        if addr + 4 <= len(raw):
                            tag = struct.unpack(">H", raw[addr:addr+2])[0]
                            if tag == 0x0061:
                                s_packed = struct.unpack(">H", raw[addr+2:addr+4])[0]
                                s_byte = s_packed * scale
                                if s_byte in self.story.all_strings:
                                    return self.story.all_strings[s_byte]
                    elif raw[cp] == 0x8d:
                        s_packed = struct.unpack(">H", raw[cp+1:cp+3])[0]
                        s_byte = s_packed * scale
                        if s_byte in self.story.all_strings:
                            cand = self.story.all_strings[s_byte]
                            if cand and len(cand) > 2 and not any(cand.startswith(x) for x in (
                                "Instead", "Before", "After", "Check", "Carry out", "Report", "When", "Every turn", "(nameless"
                            )):
                                return cand
            return None

        packed_pos = struct.pack(">I", heading_pos)
        ref_idx = raw.find(packed_pos)
        if ref_idx == -1:
            return None

        for b in range(1, 15):
            if ref_idx - b < 0:
                break
            rw = struct.unpack(">I", raw[ref_idx-b:ref_idx-b+4])[0]
            if 0x1000 <= rw < self.story.ramstart and raw[rw] in (0xc0, 0xc1):
                for code_p in range(rw, rw + 100):
                    if code_p + 4 <= len(raw):
                        cw = struct.unpack(">I", raw[code_p:code_p+4])[0]
                        if cw in self.story.all_strings:
                            cs = self.story.all_strings[cw]
                            if cs and len(cs) > 2 and not any(cs.startswith(x) for x in ("Instead", "After", "Before", "Every turn", "Check", "(nameless")):
                                return cs
                        elif self.story.ramstart <= cw < len(raw) - 8:
                            tag = struct.unpack(">I", raw[cw:cw+4])[0]
                            if tag in (0x23, 0x24, 0x61):
                                s_ptr = struct.unpack(">I", raw[cw+4:cw+8])[0]
                                if s_ptr in self.story.all_strings:
                                    return self.story.all_strings[s_ptr]
                break
        return None
