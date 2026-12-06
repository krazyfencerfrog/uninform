"""
Automated Inform 7 game solver and multi-path walkthrough generator.

Analyzes the decompiled WorldModel to identify story goals, victory conditions,
topological paths, obstacle dependencies (keys, doors, postures), and rule triggers,
then searches the state space to produce diverse walkthrough paths:
1. Shortest / Speedrun Path (direct route to winning/terminal state)
2. Completionist Path (explores all rooms, gathers items, maximizes score)
3. Branching / Alternative Paths (different puzzle/dialogue choices and endings)
"""

from collections import deque
from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Set, Tuple

from uninform.model import WorldModel, Room, Thing, Door, Rule


@dataclass
class Walkthrough:
    """A playable sequence of commands from start to a defined goal."""
    name: str
    description: str
    commands: List[str]
    goal_type: str  # "speedrun", "completionist", "alternate_ending", "dialogue_branch"
    target: Optional[str] = None
    rooms_visited: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class GameState:
    """Immutable game state for breadth-first state-space exploration."""
    room: str
    posture: Optional[str] = None
    inventory: Tuple[str, ...] = ()
    open_doors: Tuple[str, ...] = ()
    unlocked_doors: Tuple[str, ...] = ()
    dropped_items: Tuple[Tuple[str, str], ...] = ()  # ((item_name, room_name), ...)
    rule_flags: Tuple[str, ...] = ()


class Inform7Solver:
    """Solves Inform 7 game models and finds distinct solution walkthroughs."""

    def _is_person_kind(self, kind: str) -> bool:
        """Check if kind is person, man, woman, animal, or transitively derived from them."""
        kind_low = kind.lower()
        if kind_low in ("person", "man", "woman", "animal"):
            return True
        parent_map = {k.lower(): p.lower() for k, p in self.model.custom_kinds}
        visited = set()
        curr = kind_low
        while curr in parent_map and curr not in visited:
            visited.add(curr)
            curr = parent_map[curr]
            if curr in ("person", "man", "woman", "animal"):
                return True
        return False

    def __init__(self, model: WorldModel):
        self.model = model
        self.start_room, self.start_posture = self._resolve_start_state()
        self.key_door_map = self._build_key_door_map()
        self.door_open_verbs = self._build_door_open_verbs()
        self.terminal_rooms = self._find_terminal_rooms()
        self.terminal_items = self._find_terminal_items()
        self.carrying_capacity = self._detect_carrying_capacity()
        self.initially_hidden_items: Set[str] = {
            tname for tname, t in self.model.things.items()
            if t.conditions_state.get("hidden")
        }
        self.blocked_take_items: Set[str] = self._build_blocked_take_items()

        # Precompute item-to-room mappings for fast graph traversal
        self._item_room_cache: Dict[str, Optional[str]] = {}
        for tname in self.model.things:
            self._item_room_cache[tname] = self._resolve_item_room(tname)

        # Precompute room item inventories
        self._reachable_items_cache: Dict[str, List[Thing]] = {}
        self._all_things_cache: Dict[str, List[Thing]] = {}
        for rname in self.model.rooms:
            r_lower = rname.lower()
            self._reachable_items_cache[r_lower] = [
                thing for tname, thing in self.model.things.items()
                if not thing.is_fixed_in_place and not thing.is_scenery
                and not self._is_person_kind(thing.kind)
                and thing.kind not in ("backdrop", "room", "door")
                and tname not in self.initially_hidden_items
                and tname not in self.blocked_take_items
                and (self._item_room_cache.get(tname) or "").lower() == r_lower
            ]
            self._all_things_cache[r_lower] = [
                thing for tname, thing in self.model.things.items()
                if thing.kind not in ("room", "door", "direction")
                and (self._item_room_cache.get(tname) or "").lower() == r_lower
            ]

        self.movement_rule_items = self._find_movement_rule_items()
        self.rule_relevant_items = self._find_rule_relevant_items()
        self.state_defaults, self.rule_actions, self.auto_turn_rules, self.teleport_only_doors = (
            self._analyze_rule_state_graph()
        )

    def _resolve_item_room(self, thing_name: str) -> Optional[str]:
        """Resolve the top-level room containing this thing (traversing parent containers/supporters)."""
        curr = thing_name
        visited = set()
        while curr in self.model.things and curr not in visited:
            visited.add(curr)
            parent = self.model.things[curr].location
            if parent in self.model.rooms:
                return parent
            for rname in self.model.rooms:
                if rname.lower() == parent.lower():
                    return rname
            curr = parent
        return None

    def _find_item_room(self, thing_name: str) -> Optional[str]:
        """Find the room containing this thing."""
        if hasattr(self, "_item_room_cache") and thing_name in self._item_room_cache:
            return self._item_room_cache[thing_name]
        return self._resolve_item_room(thing_name)

    def _get_reachable_items(self, room_name: str) -> List[Thing]:
        """Find all portable items reachable in room_name."""
        if hasattr(self, "_reachable_items_cache"):
            return self._reachable_items_cache.get(room_name.lower(), [])
        items = []
        r_lower = room_name.lower()
        for tname, thing in self.model.things.items():
            if thing.is_fixed_in_place or thing.is_scenery or self._is_person_kind(thing.kind) or thing.kind in ("backdrop", "room", "door"):
                continue
            item_rm = self._find_item_room(tname)
            if item_rm and item_rm.lower() == r_lower:
                items.append(thing)
        return items

    def _get_all_things_in_room(self, room_name: str) -> List[Thing]:
        """Find all things located in room_name (portable, fixed, scenery, containers, supporters, people)."""
        if hasattr(self, "_all_things_cache"):
            return self._all_things_cache.get(room_name.lower(), [])
        things = []
        r_lower = room_name.lower()
        for tname, thing in self.model.things.items():
            if thing.kind in ("room", "door", "direction"):
                continue
            item_rm = self._find_item_room(tname)
            if item_rm and item_rm.lower() == r_lower:
                things.append(thing)
        return things

    def _find_movement_rule_items(self) -> Set[str]:
        """Identify items required or referenced by movement rules."""
        items = set()
        for r in self.model.rules:
            if any(k in r.heading.lower() for k in ("going", "exiting", "entering")):
                for tname in self.model.things:
                    if re.search(r"\b" + re.escape(tname.lower()) + r"\b", r.heading.lower()):
                        items.add(tname)
        return items

    def _find_rule_relevant_items(self) -> Set[str]:
        """Identify items explicitly referenced across all rules."""
        items = set(self.key_door_map.keys())
        for r in self.model.rules:
            text = f"{r.heading} {r.body_text or ''}".lower()
            for tname in self.model.things:
                if re.search(r"\b" + re.escape(tname.lower()) + r"\b", text):
                    items.add(tname)
        return items

    def _get_rule_items(self, rule: Rule) -> Set[str]:
        """Identify items explicitly referenced in a specific rule."""
        text = f"{rule.heading} {rule.body_text or ''}".lower()
        items = set()
        for tname in self.model.things:
            if re.search(r"\b" + re.escape(tname.lower()) + r"\b", text):
                items.add(tname)
        return items

    def _can_drop_item(self, item_name: str, room_name: str) -> bool:
        """Check if dropping this item in this room could satisfy any rule."""
        item_lower = item_name.lower()
        room_lower = room_name.lower()
        for r in self.model.rules:
            body = r.body_text or ""
            text = f"{r.heading} {body}".lower()
            if ("drop" in text or "dropping" in text) and item_lower in text:
                return True
            if item_lower in text and room_lower in text:
                return True
        return False

    def _rule_has_end_story(self, rule: Rule) -> bool:
        """Return True if rule unconditionally or conditionally executes 'end the story'."""
        if rule.end_story:
            return True
        lines = list(rule.code_actions or []) + list(rule.multiline_body or [])
        return any("end the story" in ln.lower() for ln in lines)

    def _detect_carrying_capacity(self) -> Optional[int]:
        """Detect player carrying capacity limit if constrained by properties or rules."""
        for r in self.model.rules:
            txt = f"{r.heading} {r.body_text or ''} {' '.join(r.multiline_body or [])}".lower()
            if "carrying capacity" in txt or "carry" in txt:
                m_num = re.search(r"carrying capacity of (?:the )?player is (\d+)", txt)
                if m_num:
                    return int(m_num.group(1))
                if "only carry one" in txt or "carry 1 thing" in txt:
                    return 1
        return None

    def _resolve_target_entity(self, raw_name: str, prefer: str = "any") -> Optional[Tuple[str, str]]:
        """Resolve an Inform 7 phrase target to (kind_bucket, canonical_name)."""
        cleaned = re.sub(r"^(?:the|a|an)\s+", "", raw_name.strip(), flags=re.IGNORECASE).strip()
        if not cleaned or cleaned.lower() in ("something", "someone", "nothing", "anything", "noun", "second noun"):
            return None
        cand_l = cleaned.lower()

        if prefer == "room":
            buckets: List[Tuple[str, Dict[str, object]]] = [("room", self.model.rooms), ("door", self.model.doors), ("thing", self.model.things)]
        elif prefer == "door":
            buckets = [("door", self.model.doors), ("thing", self.model.things), ("room", self.model.rooms)]
        else:
            buckets = [("thing", self.model.things), ("door", self.model.doors), ("room", self.model.rooms)]

        for bname, mapping in buckets:
            for k in mapping:
                if k.lower() == cand_l:
                    return bname, k

        word_matches: List[Tuple[int, int, int, str, str]] = []
        for b_idx, (bname, mapping) in enumerate(buckets):
            for k, obj in mapping.items():
                words = [w for w in re.split(r"[\s\-]+", k.lower()) if w]
                if cand_l in words:
                    is_scn = 1 if getattr(obj, "is_scenery", False) else 0
                    word_matches.append((is_scn, b_idx, len(k), bname, k))
        if word_matches:
            word_matches.sort()
            _, _, _, bname, k = word_matches[0]
            return bname, k
        return None

    def _build_blocked_take_items(self) -> Set[str]:
        """Identify items whose 'taking' action is unconditionally rejected by a rule."""
        blocked: Set[str] = set()
        for rule in self.model.rules:
            h = rule.heading.strip()
            m_t = re.match(
                r"^(?:Instead of|Check)\s+taking\s+(.+?)(?:\s+(?:when|while|if|for)\b.*)?$",
                h,
                re.IGNORECASE,
            )
            if not m_t or re.search(r"\b(?:when|while|for the)\b", h, re.IGNORECASE):
                continue
            res = self._resolve_target_entity(m_t.group(1).strip(), prefer="thing")
            if not res or res[0] != "thing":
                continue
            lines = list(rule.code_actions or []) + list(rule.multiline_body or [])
            if any(ln.lstrip().lower().startswith(("if ", "unless ")) for ln in lines):
                continue
            blob = " ".join(lines).lower()
            if "try taking" in blob or "move " in blob or "rule succeeds" in blob:
                continue
            blocked.add(res[1])
        return blocked

    def _parse_cond_expr(self, expr: str) -> Optional[Tuple[str, str, bool]]:
        """Parse '<subject> is [not] <adjective>' into canonical (subj, attr, want_true)."""
        clean = expr.strip().rstrip(":;.,").strip()
        m_c = re.match(r"^(?:the\s+|a\s+|an\s+)?([A-Za-z0-9_ \-']+?)\s+is\s+(not\s+)?([a-z][a-z\-]*)$", clean, re.IGNORECASE)
        if not m_c:
            return None
        subj_raw = m_c.group(1).strip()
        is_neg = bool(m_c.group(2))
        attr_raw = m_c.group(3).strip().lower()
        if attr_raw in ("in", "0", "1", "a", "an", "nothing", "true", "false"):
            return None

        subj_l = subj_raw.lower()
        if subj_l in ("player", "yourself", "me"):
            subj = "player"
        else:
            resolved = self._resolve_target_entity(subj_raw, prefer="any")
            subj = resolved[1].lower() if resolved else subj_l

        want_true = not is_neg
        norm_opposites = {
            "closed": ("open", False),
            "dry": ("wet", False),
            "visible": ("hidden", False),
            "unlocked": ("locked", False),
        }
        if attr_raw in norm_opposites:
            base_attr, base_val = norm_opposites[attr_raw]
            return subj, base_attr, (base_val if want_true else not base_val)
        return subj, attr_raw, want_true

    def _extract_rule_conditions(self, rule: Rule) -> List[Tuple[str, str, bool]]:
        """Extract prerequisite state conditions from a rule's heading and leading guards."""
        conds: List[Tuple[str, str, bool]] = []
        m_w = re.search(r"\b(?:when|while)\s+(.+?)(?:\s+for\s+the\s+.*)?$", rule.heading, re.IGNORECASE)
        if m_w:
            for part in re.split(r"\s+and\s+", m_w.group(1), flags=re.IGNORECASE):
                parsed = self._parse_cond_expr(part)
                if parsed and parsed not in conds:
                    conds.append(parsed)
        for ln in list(rule.multiline_body or []):
            s = ln.strip()
            if s.lower().startswith("if "):
                parsed = self._parse_cond_expr(s[3:].rstrip(":").strip())
                if parsed and parsed not in conds:
                    conds.append(parsed)
            elif "end the story" in s.lower() or s.lower().startswith(("say ", "now ", "move ", "remove ")):
                break
        return conds

    def _analyze_rule_state_graph(
        self,
    ) -> Tuple[Dict[Tuple[str, str], bool], List[Dict[str, object]], List[Dict[str, object]], Set[Tuple[str, str]]]:
        """Extract initial state defaults, rule side effects, every-turn updates, and teleport-gated doors."""
        defaults: Dict[Tuple[str, str], bool] = {}
        for dname, door in self.model.doors.items():
            dl = dname.lower()
            defaults[(dl, "open")] = bool(door.is_open)
            defaults[(dl, "locked")] = bool(door.is_locked)
        for tname, thing in self.model.things.items():
            tl = tname.lower()
            for attr, val in thing.conditions_state.items():
                al = attr.lower()
                if al in ("closed", "dry", "visible", "unlocked"):
                    parsed = self._parse_cond_expr(f"{tname} is {'' if val else 'not '}{al}")
                    if parsed:
                        defaults[(parsed[0], parsed[1])] = parsed[2]
                else:
                    defaults[(tl, al)] = bool(val)

        set_true_seen: Set[Tuple[str, str]] = set()
        set_false_seen: Set[Tuple[str, str]] = set()
        rule_actions: List[Dict[str, object]] = []
        auto_turn_rules: List[Dict[str, object]] = []
        teleport_doors: Set[Tuple[str, str]] = set()

        for rule in self.model.rules:
            all_lines = list(rule.code_actions or []) + list(rule.multiline_body or [])
            effects: List[Tuple[str, str, bool]] = []
            teleport_room: Optional[str] = None
            for ln in all_lines:
                s = ln.strip().rstrip(";.")
                if s.lower().startswith("now "):
                    eff = self._parse_cond_expr(s[4:])
                    if eff:
                        effects.append(eff)
                        (set_true_seen if eff[2] else set_false_seen).add((eff[0], eff[1]))
                m_mv = re.match(r"^move\s+(?:the\s+)?player\s+to\s+(.+)$", s, re.IGNORECASE)
                if m_mv:
                    r_res = self._resolve_target_entity(m_mv.group(1), prefer="room")
                    if r_res and r_res[0] == "room":
                        teleport_room = r_res[1]
                m_rm = re.match(r"^remove\s+(.+?)\s+from\s+play$", s, re.IGNORECASE)
                if m_rm:
                    o_res = self._resolve_target_entity(m_rm.group(1), prefer="any")
                    if o_res:
                        effects.append((o_res[1].lower(), "removed", True))

            if rule.heading.strip().lower().startswith("every turn"):
                if effects:
                    auto_turn_rules.append({
                        "conds": self._extract_rule_conditions(rule),
                        "effects": effects,
                    })
                continue

            if not effects and not teleport_room:
                continue

            cmd, req_room = self._parse_rule_trigger(rule)
            if not cmd:
                continue
            conds = self._extract_rule_conditions(rule)

            if teleport_room:
                for dname, door in self.model.doors.items():
                    if dname.lower() in cmd.lower():
                        if door.room_a == teleport_room and door.room_b:
                            req_room = door.room_b
                            teleport_doors.add((door.room_b, dname))
                        elif door.room_b == teleport_room and door.room_a:
                            req_room = door.room_a
                            teleport_doors.add((door.room_a, dname))

            rule_actions.append({
                "cmd": cmd,
                "req_room": req_room,
                "conds": conds,
                "effects": effects,
                "teleport_room": teleport_room,
            })

        for key in set_false_seen:
            if key not in defaults and key not in set_true_seen:
                defaults[key] = True

        return defaults, rule_actions, auto_turn_rules, teleport_doors

    def _state_flag_value(self, state: GameState, subj: str, attr: str) -> Optional[bool]:
        """Look up boolean flag value in GameState.rule_flags, falling back to state_defaults."""
        prefix = f"{subj}:{attr}="
        for entry in state.rule_flags:
            if entry.startswith(prefix):
                return entry.endswith("=1")
        return self.state_defaults.get((subj, attr))

    def _with_rule_flags(self, state: GameState, effects: List[Tuple[str, str, bool]], new_room: Optional[str] = None) -> GameState:
        """Return updated GameState after applying rule effects and auto-turn updates."""
        flag_map: Dict[Tuple[str, str], bool] = {}
        for entry in state.rule_flags:
            k_part, v_part = entry.rsplit("=", 1)
            subj, attr = k_part.split(":", 1)
            flag_map[(subj, attr)] = (v_part == "1")
        for subj, attr, val in effects:
            flag_map[(subj, attr)] = val

        def _get_val(s: str, a: str) -> Optional[bool]:
            return flag_map.get((s, a), self.state_defaults.get((s, a)))

        changed = True
        while changed:
            changed = False
            for tr in getattr(self, "auto_turn_rules", []):
                conds = tr["conds"]
                if conds and all(_get_val(s, a) is w for s, a, w in conds):
                    for s, a, v in tr["effects"]:
                        if _get_val(s, a) is not v:
                            flag_map[(s, a)] = v
                            changed = True

        open_doors = set(state.open_doors)
        for (s, a), v in flag_map.items():
            if a == "open":
                for dname in self.model.doors:
                    if dname.lower() == s:
                        if v:
                            open_doors.add(dname)
                        else:
                            open_doors.discard(dname)

        encoded_flags = tuple(sorted(f"{s}:{a}={'1' if v else '0'}" for (s, a), v in flag_map.items()))
        return GameState(
            room=new_room if new_room else state.room,
            posture=None if new_room else state.posture,
            inventory=state.inventory,
            open_doors=tuple(sorted(open_doors)),
            unlocked_doors=state.unlocked_doors,
            dropped_items=state.dropped_items,
            rule_flags=encoded_flags,
        )

    def _find_terminal_rooms(self) -> Set[str]:
        """Identify rooms where entry causes story termination."""
        terms = set()
        clean = lambda s: re.sub(r"^(?:the|a|an)\s+", "", s.strip(), flags=re.IGNORECASE).lower()
        for r in self.model.rules:
            if r.end_story:
                m_go = re.search(r"going to\s+([A-Za-z0-9_ -]+)", r.heading, re.IGNORECASE)
                if m_go:
                    dest = m_go.group(1).strip()
                    for rname in self.model.rooms:
                        if clean(rname) == clean(dest):
                            terms.add(rname)
        return terms

    def _find_terminal_items(self) -> Set[str]:
        """Identify items where taking them ends the story or triggers traps."""
        terms = set()
        clean = lambda s: re.sub(r"^(?:the|a|an)\s+", "", s.strip(), flags=re.IGNORECASE).lower()
        for r in self.model.rules:
            if r.end_story:
                m_take = re.search(r"taking\s+(?:the\s+|a\s+|an\s+)?([A-Za-z0-9_ -]+)", r.heading, re.IGNORECASE)
                if m_take:
                    tname = m_take.group(1).strip()
                    for item_name in self.model.things:
                        if clean(item_name) == clean(tname):
                            terms.add(item_name)
        for tname, thing in self.model.things.items():
            if thing.conditions_state.get("trapped"):
                terms.add(tname)
        return terms

    def _resolve_start_state(self) -> Tuple[str, Optional[str]]:
        """Resolve initial player room and posture."""
        loc = self.model.player.start_location
        if loc in self.model.rooms:
            return loc, None
        # Start location might be a container/supporter inside a room
        if loc in self.model.things:
            thing = self.model.things[loc]
            parent = thing.location
            if parent in self.model.rooms:
                return parent, loc
        if self.model.rooms:
            first_room = list(self.model.rooms.keys())[0]
            return first_room, None
        return "the start", None

    def _build_door_open_verbs(self) -> Dict[str, str]:
        """Find doors opened via non-'open' actions (e.g., 'Instead of pushing the door ... now the door is open')."""
        door_verbs: Dict[str, str] = {}
        doors_lower = {d.lower(): d for d in self.model.doors}
        for rule in self.model.rules:
            m_h = re.match(
                r"^(?:Instead of|Before)\s+([a-z]+ing)\s+(?:the\s+)?(.+?)(?:\s+(?:when|while)\s+.*)?$",
                rule.heading.strip(),
                re.IGNORECASE,
            )
            if not m_h:
                continue
            participle = m_h.group(1).lower()
            if participle == "opening":
                continue
            target = m_h.group(2).strip().lower()
            matched_door = doors_lower.get(target)
            if not matched_door:
                res = self._resolve_target_entity(target, prefer="door")
                if res and res[0] == "door":
                    matched_door = res[1]
            if not matched_door:
                continue
            body_lines = list(rule.code_actions or []) + list(rule.multiline_body or [])
            if any(
                re.search(rf"\bnow\s+(?:the\s+)?(?:{re.escape(target)}|{re.escape(matched_door.lower())})\s+is\s+open\b", ln, re.IGNORECASE)
                for ln in body_lines
            ):
                base = participle[:-3]
                if base.endswith(("sh", "ch", "ss", "x", "z")) or len(base) <= 3:
                    imp = base
                elif base + "e" in ("close", "move", "slide", "rotate", "raise", "shake", "take", "use"):
                    imp = base + "e"
                else:
                    imp = base
                door_verbs[matched_door] = imp
        return door_verbs

    def _build_key_door_map(self) -> Dict[str, str]:
        """Map key items to the door names they unlock."""
        m = {}
        for dname, door in self.model.doors.items():
            if door.matching_key:
                m[door.matching_key] = dname
            else:
                for tname in self.model.things:
                    if "key" in tname.lower():
                        m[tname] = dname
        return m

    def find_all_walkthroughs(self, mode: str = "all", seed: int = 42, max_fuzz_turns: int = 40) -> List[Walkthrough]:
        """Find solution walkthroughs according to the specified pathfinding mode.

        Modes:
        - 'all': Comprehensive test suite combining minimal, dialogue, expansive, adversarial, and fuzz paths.
        - 'minimal': Shortest path directly to winning or terminal conditions.
        - 'expansive': Deep inspection visiting all rooms, examining all things, testing containers.
        - 'adversarial': Stress tests boundary conditions, blocked exits, immovable things, locked doors.
        - 'dialogue': Conversation and dialogue branches.
        - 'fuzz': Seeded pseudorandom stress walk.
        """
        mode_clean = mode.lower().strip()
        walkthroughs: List[Walkthrough] = []

        terminal_rules = [r for r in self.model.rules if self._rule_has_end_story(r)]
        dialogue_rules = [r for r in self.model.rules if not self._rule_has_end_story(r) and ("saying" in r.heading or "answering" in r.heading)]

        if mode_clean in ("minimal", "speedrun", "all"):
            # Goal A: Shortest / Direct solution
            shortest = self._solve_shortest_path(terminal_rules)
            if shortest:
                walkthroughs.append(shortest)

            # Goal B: Alternative Endings
            for rule in terminal_rules:
                if not shortest or rule.heading != shortest.target:
                    alt = self._solve_rule_goal(rule, f"Alternate Ending: {rule.heading}")
                    if alt:
                        walkthroughs.append(alt)

        if mode_clean in ("dialogue", "all"):
            # Goal C: Dialogue Branches
            for d_rule in dialogue_rules:
                d_walk = self._solve_dialogue_goal(d_rule)
                if d_walk and not any(w.commands == d_walk.commands for w in walkthroughs):
                    walkthroughs.append(d_walk)

        if mode_clean in ("expansive", "coverage", "all"):
            # Goal D: Expansive Inspection & Maximum Coverage
            expansive = self._solve_expansive_coverage()
            if expansive and not any(w.commands == expansive.commands for w in walkthroughs):
                walkthroughs.append(expansive)

        if mode_clean in ("adversarial", "boundary", "negative", "all"):
            # Goal E: Adversarial & Boundary Stress Test
            adversarial = self._solve_adversarial_paths()
            if adversarial and not any(w.commands == adversarial.commands for w in walkthroughs):
                walkthroughs.append(adversarial)

        if mode_clean in ("fuzz", "stress", "all"):
            # Goal F: Deterministic Pseudorandom Fuzz Walk
            fuzz = self._solve_fuzz_path(max_turns=max_fuzz_turns, seed=seed)
            if fuzz and not any(w.commands == fuzz.commands for w in walkthroughs):
                walkthroughs.append(fuzz)

        # Fallback if no goal found: basic topological tour
        if not walkthroughs:
            tour = self._solve_topological_tour()
            if tour:
                walkthroughs.append(tour)

        # Secondary fallback if still no goal found (e.g. single-room story with no exits/terminal rules)
        if not walkthroughs:
            for d_rule in dialogue_rules:
                d_walk = self._solve_dialogue_goal(d_rule)
                if d_walk:
                    walkthroughs.append(d_walk)
                    break
            if not walkthroughs:
                room_things = self._get_reachable_items(self.start_room)
                cmds: List[str] = ["look", "inventory"]
                for t in room_things[:3]:
                    if t.is_enterable:
                        cmds.append(f"enter {t.name}")
                        cmds.append("get out" if t.kind == "container" else "get off")
                    elif not t.is_fixed_in_place:
                        cmds.append(f"take {t.name}")
                        cmds.append(f"drop {t.name}")
                    else:
                        cmds.append(f"examine {t.name}")
                walkthroughs.append(Walkthrough(
                    name="Room Exploration Tour",
                    description="Inspection and interaction with local room elements",
                    commands=cmds,
                    goal_type="exploration",
                    target=self.start_room,
                    rooms_visited=[self.start_room]
                ))

        return walkthroughs

    def _get_initial_state(self) -> GameState:
        """Create the initial game state."""
        unlocked = []
        open_d = []
        for dname, door in self.model.doors.items():
            if not door.is_locked:
                unlocked.append(dname)
            if door.is_open:
                open_d.append(dname)
        return GameState(
            room=self.start_room,
            posture=self.start_posture,
            inventory=(),
            open_doors=tuple(sorted(open_d)),
            unlocked_doors=tuple(sorted(unlocked)),
            dropped_items=(),
            rule_flags=()
        )

    def _solve_shortest_path(self, terminal_rules: List[Rule]) -> Optional[Walkthrough]:
        """Find the shortest winning walkthrough."""
        if terminal_rules:
            # Solve for first terminal rule
            for rule in terminal_rules:
                w = self._solve_rule_goal(rule, "Shortest Victory Path")
                if w:
                    return w

        # If no explicit terminal rule, target deepest destination room
        deepest = self._find_deepest_room()
        if deepest and deepest != self.start_room:
            return self._solve_room_goal(deepest, f"Destination Victory: Reach {deepest}")

        return None

    def _find_deepest_room(self) -> Optional[str]:
        """Find the room furthest from start location."""
        queue = deque([(self.start_room, 0)])
        visited = {self.start_room}
        deepest = self.start_room
        max_dist = 0

        while queue:
            curr, dist = queue.popleft()
            if dist > max_dist:
                max_dist = dist
                deepest = curr

            room_obj = self.model.rooms.get(curr)
            if not room_obj:
                continue
            for exit_dir, dest in room_obj.exits.items():
                target_room = dest
                if dest in self.model.doors:
                    d = self.model.doors[dest]
                    target_room = d.room_b if d.room_a == curr else d.room_a
                if target_room in self.model.rooms and target_room not in visited:
                    visited.add(target_room)
                    queue.append((target_room, dist + 1))

        return deepest if max_dist > 0 else None

    def _solve_room_goal(self, target_room: str, name: str, max_states: int = 1000) -> Optional[Walkthrough]:
        """Search state space for path to target room."""
        init_state = self._get_initial_state()
        queue = deque([(init_state, [], [init_state.room])])
        visited: Set[GameState] = {init_state}
        key_items = set(self.key_door_map.keys()) | self.movement_rule_items

        while queue:
            if len(visited) > max_states:
                break
            state, cmds, r_path = queue.popleft()
            if state.room == target_room and state.posture is None:
                return Walkthrough(
                    name=name,
                    description=f"Direct shortest route to reach {target_room}",
                    commands=cmds,
                    goal_type="speedrun",
                    target=target_room,
                    rooms_visited=r_path
                )

            for next_state, cmd in self._get_transitions(state, candidate_items=key_items):
                if next_state not in visited:
                    visited.add(next_state)
                    next_r_path = r_path if next_state.room == state.room else r_path + [next_state.room]
                    queue.append((next_state, cmds + [cmd], next_r_path))

        return None

    def _solve_rule_goal(self, rule: Rule, name: str, max_states: int = 1500) -> Optional[Walkthrough]:
        """Search state space for triggering a specific terminal or goal rule."""
        target_action, required_room = self._parse_rule_trigger(rule)
        rule_conds = self._extract_rule_conditions(rule)
        if not target_action and not required_room:
            return None

        init_state = self._get_initial_state()
        queue = deque([(init_state, [], [init_state.room])])
        visited: Set[GameState] = {init_state}

        rule_items = self._get_rule_items(rule)
        cand_items = set(self.key_door_map.keys()) | self.movement_rule_items | rule_items

        while queue:
            if len(visited) > max_states:
                break
            state, cmds, r_path = queue.popleft()

            # Check if current state triggers the rule
            if self._state_triggers_rule(state, target_action, required_room, rule_conds):
                final_cmds = list(cmds)
                if target_action and (not cmds or cmds[-1] != target_action):
                    final_cmds.append(target_action)
                if not final_cmds:
                    return None
                return Walkthrough(
                    name=name,
                    description=f"Path leading to rule: {rule.heading}",
                    commands=final_cmds,
                    goal_type="speedrun" if self._rule_has_end_story(rule) else "rule_trigger",
                    target=rule.heading,
                    rooms_visited=r_path
                )

            for next_state, cmd in self._get_transitions(
                state,
                candidate_items=cand_items,
                allow_rule_actions=True,
                allow_terminal=True,
            ):
                if next_state not in visited:
                    visited.add(next_state)
                    next_r_path = r_path if next_state.room == state.room else r_path + [next_state.room]
                    queue.append((next_state, cmds + [cmd], next_r_path))

        return None

    def _solve_dialogue_goal(self, rule: Rule) -> Optional[Walkthrough]:
        """Generate a path for dialogue branches (e.g. saying yes/no)."""
        target_action, required_room = self._parse_rule_trigger(rule)
        if not target_action:
            if "saying yes" in rule.heading:
                target_action = "say yes"
            elif "saying no" in rule.heading:
                target_action = "say no"
            else:
                return None

        # Check if rule heading mentions presence of someone
        presence_match = re.search(r"presence of (?:the )?([A-Za-z0-9_ -]+)", rule.heading, re.IGNORECASE)
        person_name = presence_match.group(1).strip() if presence_match else None
        if person_name:
            # Find which room this person is in
            for rname, room in self.model.rooms.items():
                for t in room.things:
                    if t.name.lower() == person_name.lower():
                        required_room = rname
                        break

        init_state = self._get_initial_state()
        queue = deque([(init_state, [], [init_state.room])])
        visited: Set[GameState] = {init_state}
        key_items = set(self.key_door_map.keys()) | self.movement_rule_items

        # Check for enterable exam table / furniture in required room
        needs_posture = None
        for r in self.model.rules:
            if "entering" in r.heading and required_room:
                m_t = re.search(r"entering (?:the )?([A-Za-z0-9_ -]+)", r.heading, re.IGNORECASE)
                if m_t:
                    needs_posture = m_t.group(1).strip()

        while queue:
            if len(visited) > 1000:
                break
            state, cmds, r_path = queue.popleft()
            if (not required_room or state.room == required_room):
                cur_cmds = list(cmds)
                if needs_posture and state.posture != needs_posture:
                    cur_cmds.append(f"get on {needs_posture}")
                cur_cmds.append(target_action)
                return Walkthrough(
                    name=f"Dialogue: {target_action}",
                    description=f"Interact via {target_action}",
                    commands=cur_cmds,
                    goal_type="dialogue_branch",
                    target=rule.heading,
                    rooms_visited=r_path
                )

            for next_state, cmd in self._get_transitions(state, candidate_items=key_items):
                if next_state not in visited:
                    visited.add(next_state)
                    next_r_path = r_path if next_state.room == state.room else r_path + [next_state.room]
                    queue.append((next_state, cmds + [cmd], next_r_path))

        return None

    def _solve_completionist_path(self) -> Optional[Walkthrough]:
        """Explore all rooms, gather all portable items, and unlock all doors."""
        all_rooms = set(self.model.rooms.keys())

        init_state = self._get_initial_state()
        # Greedy exploration planner
        cur_state = init_state
        commands: List[str] = []
        rooms_visited = [init_state.room]

        # 1. Stand up if initially seated
        if cur_state.posture:
            commands.append("get off")
            cur_state = GameState(
                room=cur_state.room,
                posture=None,
                inventory=cur_state.inventory,
                open_doors=cur_state.open_doors,
                unlocked_doors=cur_state.unlocked_doors,
                dropped_items=cur_state.dropped_items,
                rule_flags=cur_state.rule_flags
            )

        # 2. Iterate to visit unvisited rooms and collect uncollected items
        safe_rooms = all_rooms - self.terminal_rooms
        unvisited = safe_rooms - {cur_state.room}
        all_items = {t.name for r in all_rooms for t in self._get_reachable_items(r)}
        uncollected = set(all_items)

        for _ in range(len(all_rooms) * 3):
            # Check items in current room to take
            for t in self._get_reachable_items(cur_state.room):
                if t.name in uncollected:
                    commands.append(f"take {t.name}")
                    cur_state = GameState(
                        room=cur_state.room,
                        posture=cur_state.posture,
                        inventory=tuple(sorted(list(cur_state.inventory) + [t.name])),
                        open_doors=cur_state.open_doors,
                        unlocked_doors=cur_state.unlocked_doors,
                        dropped_items=cur_state.dropped_items,
                        rule_flags=cur_state.rule_flags
                    )
                    uncollected.discard(t.name)

            if not unvisited:
                break

            # Find shortest path to nearest unvisited room
            step = self._find_path_to_predicate(cur_state, lambda s: s.room in unvisited, allow_terminal=False)
            if not step:
                break
            step_cmds, cur_state = step
            commands.extend(step_cmds)
            unvisited.discard(cur_state.room)
            if cur_state.room not in rooms_visited:
                rooms_visited.append(cur_state.room)

        # 3. If terminal rooms exist and remain unvisited, finish by entering one
        if self.terminal_rooms:
            step = self._find_path_to_predicate(cur_state, lambda s: s.room in self.terminal_rooms, allow_terminal=True)
            if step:
                step_cmds, cur_state = step
                commands.extend(step_cmds)
                if cur_state.room not in rooms_visited:
                    rooms_visited.append(cur_state.room)

        if len(rooms_visited) > 1 or commands:
            return Walkthrough(
                name="Completionist Tour",
                description="Explore all reachable locations and collect available items",
                commands=commands,
                goal_type="completionist",
                target="all_rooms",
                rooms_visited=rooms_visited
            )
        return None

    def _solve_topological_tour(self) -> Optional[Walkthrough]:
        """Simple traversal of accessible rooms."""
        init_state = self._get_initial_state()
        commands: List[str] = []
        if init_state.posture:
            commands.append("get off")

        curr = init_state.room
        visited = {curr}
        room_path = [curr]

        for _ in range(len(self.model.rooms)):
            r = self.model.rooms.get(curr)
            if not r:
                break
            moved = False
            for d, dest in r.exits.items():
                if dest in self.model.rooms and dest not in visited:
                    commands.append(d)
                    curr = dest
                    visited.add(curr)
                    room_path.append(curr)
                    moved = True
                    break
            if not moved:
                break

        if commands:
            return Walkthrough(
                name="Topological Tour",
                description="Basic traversal of adjacent rooms",
                commands=commands,
                goal_type="exploration",
                target=curr,
                rooms_visited=room_path
            )
        return None

    def _solve_expansive_coverage(self) -> Optional[Walkthrough]:
        """Explore all rooms, deeply examine all things and doors, test containers, and collect portable items."""
        all_rooms = set(self.model.rooms.keys())
        init_state = self._get_initial_state()
        cur_state = init_state
        commands: List[str] = []
        rooms_visited = [init_state.room]

        # 1. Posture resolution
        if cur_state.posture:
            commands.append("get off")
            cur_state = GameState(
                room=cur_state.room,
                posture=None,
                inventory=cur_state.inventory,
                open_doors=cur_state.open_doors,
                unlocked_doors=cur_state.unlocked_doors,
                dropped_items=cur_state.dropped_items,
                rule_flags=cur_state.rule_flags
            )

        commands.append("look")
        commands.append("inventory")

        safe_rooms = all_rooms - self.terminal_rooms
        unvisited = safe_rooms - {cur_state.room}
        examined_things = set()
        opened_containers = set()
        all_portable_items = {
            t.name for r in all_rooms for t in self._get_reachable_items(r)
            if t.name not in self.terminal_items
        }
        uncollected = set(all_portable_items)

        def inspect_current_room():
            nonlocal cur_state
            rname = cur_state.room

            # 1. Examine doors connecting to this room
            for dname, door in self.model.doors.items():
                if door.room_a == rname or door.room_b == rname:
                    if dname not in examined_things:
                        commands.append(f"examine {dname}")
                        examined_things.add(dname)

            # 2. Examine all visible things located in this room
            room_things = self._get_all_things_in_room(rname)
            for thing in room_things:
                if thing.name in self.initially_hidden_items:
                    continue
                if thing.name not in examined_things:
                    commands.append(f"examine {thing.name}")
                    examined_things.add(thing.name)

                # Inspect openable containers
                if thing.kind == "container":
                    if thing.is_openable and not thing.is_open and thing.name not in opened_containers and not thing.conditions_state.get("trapped"):
                        commands.append(f"open {thing.name}")
                        opened_containers.add(thing.name)
                    if thing.is_open or thing.name in opened_containers:
                        commands.append(f"look in {thing.name}")

                # Collect reachable portable items (respecting carrying capacity if constrained)
                if (
                    thing.name in uncollected
                    and thing.name not in self.terminal_items
                    and not thing.is_fixed_in_place
                    and not thing.is_scenery
                    and not self._is_person_kind(thing.kind)
                    and not thing.conditions_state.get("trapped")
                ):
                    inv_list = list(cur_state.inventory)
                    dropped_list = list(cur_state.dropped_items)
                    if self.carrying_capacity is not None and len(inv_list) >= self.carrying_capacity:
                        drop_cand = next((it for it in inv_list if it not in self.key_door_map), inv_list[0])
                        commands.append(f"drop {drop_cand}")
                        inv_list.remove(drop_cand)
                        dropped_list.append((drop_cand, rname))
                    commands.append(f"take {thing.name}")
                    cur_state = GameState(
                        room=cur_state.room,
                        posture=cur_state.posture,
                        inventory=tuple(sorted(inv_list + [thing.name])),
                        open_doors=cur_state.open_doors,
                        unlocked_doors=cur_state.unlocked_doors,
                        dropped_items=tuple(sorted(dropped_list)),
                        rule_flags=cur_state.rule_flags
                    )
                    uncollected.discard(thing.name)

        inspect_current_room()

        for _ in range(len(all_rooms) * 3):
            if not unvisited and not uncollected:
                break
            step = self._find_path_to_predicate(
                cur_state,
                lambda s: s.room in unvisited or any(t.name in uncollected for t in self._get_reachable_items(s.room)),
                allow_terminal=False
            )
            if not step:
                break
            step_cmds, cur_state = step
            commands.extend(step_cmds)
            unvisited.discard(cur_state.room)
            if cur_state.room not in rooms_visited:
                rooms_visited.append(cur_state.room)
            inspect_current_room()

        if self.terminal_rooms:
            step = self._find_path_to_predicate(cur_state, lambda s: s.room in self.terminal_rooms, allow_terminal=True)
            if step:
                step_cmds, cur_state = step
                commands.extend(step_cmds)
                if cur_state.room not in rooms_visited:
                    rooms_visited.append(cur_state.room)

        return Walkthrough(
            name="Expansive Coverage Tour",
            description="Deep inspection of all reachable rooms, things, containers, doors, and inventory",
            commands=commands,
            goal_type="expansive",
            target="all_elements",
            rooms_visited=rooms_visited
        )

    def _solve_adversarial_paths(self) -> Optional[Walkthrough]:
        """Stress tests engine boundary conditions: blocked exits, immovable things, locked doors, and drop cycles."""
        init_state = self._get_initial_state()
        commands: List[str] = []
        rooms_visited = [init_state.room]

        # 1. Posture boundary: attempt moving while seated if starting in posture
        if init_state.posture:
            commands.append("north")
            commands.append("get off")

        cur_room_obj = self.model.rooms.get(init_state.room)
        all_dirs = ["north", "south", "east", "west", "up", "down"]

        # 2. Blocked direction tests in starting room
        if cur_room_obj:
            blocked_dirs = [d for d in all_dirs if d not in cur_room_obj.exits]
            for bd in blocked_dirs[:2]:
                commands.append(bd)

        # 3. Immovable thing / Scenery / Person take boundary
        for thing in self._get_all_things_in_room(init_state.room):
            if thing.is_fixed_in_place or thing.is_scenery or thing.kind in ("man", "woman", "person"):
                commands.append(f"take {thing.name}")
                break

        # 4. Non-enterable object enter boundary
        for thing in self._get_all_things_in_room(init_state.room):
            if thing.name in self.initially_hidden_items:
                continue
            if not thing.is_enterable and thing.kind not in ("man", "woman", "person"):
                commands.append(f"enter {thing.name}")
                break

        # 5. Locked door test: attempt opening locked door without key
        for dname, door in self.model.doors.items():
            if door.is_locked and (door.room_a == init_state.room or door.room_b == init_state.room):
                commands.append(f"open {dname}")
                for exit_dir, target in (cur_room_obj.exits.items() if cur_room_obj else []):
                    if target == dname:
                        commands.append(exit_dir)
                break

        # 6. Portable item Take-Drop-Take cycle
        portable = [t for t in self._get_reachable_items(init_state.room) if t.name not in self.terminal_items]
        if portable:
            item = portable[0].name
            commands.append(f"take {item}")
            commands.append(f"drop {item}")
            commands.append(f"take {item}")
        else:
            commands.append("drop nothing")

        # 7. Player reflection boundaries
        commands.append("examine me")
        commands.append("take me")

        # 8. Follow shortest path to completion
        terminal_rules = [r for r in self.model.rules if self._rule_has_end_story(r)]
        shortest = self._solve_shortest_path(terminal_rules)
        if shortest:
            commands.extend(shortest.commands)
            rooms_visited.extend(shortest.rooms_visited)

        return Walkthrough(
            name="Adversarial Boundary Suite",
            description="Stress tests engine boundary conditions: blocked exits, immovable things, locked doors, and drop cycles",
            commands=commands,
            goal_type="adversarial",
            target="boundary_validation",
            rooms_visited=list(dict.fromkeys(rooms_visited))
        )

    def _solve_fuzz_path(self, max_turns: int = 40, seed: int = 42) -> Optional[Walkthrough]:
        """Generate a deterministic pseudorandom stress walkthrough with action mixing."""
        import random
        rng = random.Random(seed)

        init_state = self._get_initial_state()
        cur_room = init_state.room
        inventory = list(init_state.inventory)
        open_doors = set(init_state.open_doors)
        unlocked_doors = set(init_state.unlocked_doors)
        commands: List[str] = []
        rooms_visited = [cur_room]

        if init_state.posture:
            commands.append("get off")

        for _ in range(max_turns):
            room_obj = self.model.rooms.get(cur_room)
            if not room_obj:
                break

            candidates: List[Tuple[str, str, Optional[str]]] = []  # (command, type, next_room)

            candidates.append(("look", "look", None))
            candidates.append(("inventory", "inventory", None))
            candidates.append(("examine me", "examine", None))

            for exit_dir, dest in room_obj.exits.items():
                if dest in self.model.rooms:
                    if dest not in self.terminal_rooms or len(commands) >= max_turns - 2:
                        candidates.append((exit_dir, "move", dest))
                elif dest in self.model.doors:
                    if (cur_room, dest) in getattr(self, "teleport_only_doors", set()):
                        continue
                    door = self.model.doors[dest]
                    other = door.room_b if door.room_a == cur_room else door.room_a
                    if dest in open_doors or door.is_open:
                        candidates.append((exit_dir, "move_door", other))
                    elif dest in unlocked_doors or not door.is_locked:
                        open_cmd = f"{self.door_open_verbs.get(dest, 'open')} {dest}"
                        candidates.append((open_cmd, "open_door", dest))
                    elif door.is_locked and door.matching_key in inventory:
                        candidates.append((f"unlock {dest} with {door.matching_key}", "unlock_door", None))
                    else:
                        candidates.append((f"open {dest}", "boundary", None))

            for ra in getattr(self, "rule_actions", []):
                if ra["teleport_room"] and (not ra["req_room"] or ra["req_room"].lower() == cur_room.lower()):
                    t_rm = str(ra["teleport_room"])
                    if t_rm not in self.terminal_rooms or len(commands) >= max_turns - 2:
                        candidates.append((str(ra["cmd"]), "move", t_rm))

            reachable = self._get_reachable_items(cur_room)
            for t in reachable:
                if t.name not in inventory:
                    if t.name not in self.terminal_items or len(commands) >= max_turns - 2:
                        candidates.append((f"take {t.name}", "take", None))
                candidates.append((f"examine {t.name}", "examine", None))

            for it in inventory:
                candidates.append((f"drop {it}", "drop", None))

            blocked = [d for d in ["north", "south", "east", "west", "up", "down"] if d not in room_obj.exits]
            if blocked:
                candidates.append((rng.choice(blocked), "boundary", None))

            if not candidates:
                break

            cmd, act_type, next_rm = rng.choice(candidates)
            commands.append(cmd)

            if act_type in ("move", "move_door") and next_rm:
                cur_room = next_rm
                if cur_room not in rooms_visited:
                    rooms_visited.append(cur_room)
                if cur_room in self.terminal_rooms:
                    break
            elif act_type == "open_door":
                dname = next_rm if next_rm else cmd[5:]
                open_doors.add(dname)
            elif act_type == "unlock_door":
                dname = cmd.split(" with ")[0][7:]
                unlocked_doors.add(dname)
            elif act_type == "take":
                tname = cmd[5:]
                if tname not in inventory:
                    inventory.append(tname)
                if tname in self.terminal_items:
                    break
            elif act_type == "drop":
                tname = cmd[5:]
                if tname in inventory:
                    inventory.remove(tname)

        if commands:
            return Walkthrough(
                name=f"Fuzz Stress Walk (seed={seed})",
                description=f"Deterministic {len(commands)}-turn stress walkthrough with random action mixing",
                commands=commands,
                goal_type="fuzz",
                target="stability_verification",
                rooms_visited=rooms_visited
            )
        return None

    def _find_path_to_predicate(self, start_state: GameState, pred, allow_terminal: bool = True) -> Optional[Tuple[List[str], GameState]]:
        """BFS search from start_state to first state satisfying predicate."""
        queue = deque([(start_state, [])])
        visited = {start_state}
        key_items = set(self.key_door_map.keys()) | self.movement_rule_items

        while queue:
            if len(visited) > 1000:
                break
            state, cmds = queue.popleft()
            if pred(state):
                return cmds, state

            for next_state, cmd in self._get_transitions(state, allow_terminal=allow_terminal, candidate_items=key_items):
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, cmds + [cmd]))
        return None

    def _get_transitions(
        self,
        state: GameState,
        allow_terminal: bool = True,
        candidate_items: Optional[Set[str]] = None,
        allow_rule_actions: bool = False,
    ) -> List[Tuple[GameState, str]]:
        """Generate legal transitions from the current state."""
        transitions: List[Tuple[GameState, str]] = []

        if candidate_items is None:
            candidate_items = set(self.key_door_map.keys()) | self.movement_rule_items

        # 1. Posture transitions: get off / stand up
        if state.posture:
            new_state = GameState(
                room=state.room,
                posture=None,
                inventory=state.inventory,
                open_doors=state.open_doors,
                unlocked_doors=state.unlocked_doors,
                dropped_items=state.dropped_items,
                rule_flags=state.rule_flags
            )
            transitions.append((new_state, "get off"))
            return transitions

        room_obj = self.model.rooms.get(state.room)
        if not room_obj:
            return []

        # 2. Movement transitions
        for exit_dir, dest in room_obj.exits.items():
            if not allow_terminal and dest in self.terminal_rooms:
                continue

            # Direct room transition
            if dest in self.model.rooms:
                new_state = self._with_rule_flags(state, [], new_room=dest)
                transitions.append((new_state, exit_dir))

            # Door transition
            elif dest in self.model.doors:
                if (state.room, dest) in getattr(self, "teleport_only_doors", set()):
                    continue
                door = self.model.doors[dest]
                other_room = door.room_b if door.room_a == state.room else door.room_a
                if not allow_terminal and other_room in self.terminal_rooms:
                    continue

                # If door is open, move through
                if dest in state.open_doors or door.is_open:
                    new_state = self._with_rule_flags(state, [], new_room=other_room)
                    transitions.append((new_state, exit_dir))

                # If door is closed but unlocked, open it
                elif dest in state.unlocked_doors or not door.is_locked:
                    new_state = self._with_rule_flags(state, [(dest.lower(), "open", True)])
                    open_cmd = f"{self.door_open_verbs.get(dest, 'open')} {dest}"
                    transitions.append((new_state, open_cmd))

                # If door is locked, check if player has key
                elif door.is_locked and dest not in state.unlocked_doors:
                    candidate_keys = []
                    if door.matching_key and door.matching_key in state.inventory:
                        candidate_keys.append(door.matching_key)
                    elif not door.matching_key:
                        candidate_keys = [k for k in state.inventory if "key" in k.lower()]
                    for key in candidate_keys:
                        new_state = GameState(
                            room=state.room,
                            posture=None,
                            inventory=state.inventory,
                            open_doors=state.open_doors,
                            unlocked_doors=tuple(sorted(list(state.unlocked_doors) + [dest])),
                            dropped_items=state.dropped_items,
                            rule_flags=state.rule_flags
                        )
                        transitions.append((new_state, f"unlock {dest} with {key}"))

        # 2b. State-changing rule transitions (teleports and attribute updates)
        for ra in getattr(self, "rule_actions", []):
            req_r = ra["req_room"]
            if req_r and req_r.lower() != state.room.lower():
                continue
            if not allow_rule_actions and not ra["teleport_room"]:
                continue
            conds = ra["conds"]
            if conds and not all(self._state_flag_value(state, s, a) is w for s, a, w in conds):
                continue
            next_room = ra["teleport_room"]
            if next_room and not allow_terminal and next_room in self.terminal_rooms:
                continue
            new_state = self._with_rule_flags(state, ra["effects"], new_room=next_room)
            if new_state != state:
                transitions.append((new_state, str(ra["cmd"])))

        # 3. Item collection transitions (respecting carrying capacity if present)
        can_carry_more = self.carrying_capacity is None or len(state.inventory) < self.carrying_capacity
        if can_carry_more:
            for t in self._get_reachable_items(state.room):
                if t.name in candidate_items and t.name not in state.inventory:
                    if not any(it == t.name and rm != state.room for it, rm in state.dropped_items):
                        new_state = GameState(
                            room=state.room,
                            posture=None,
                            inventory=tuple(sorted(list(state.inventory) + [t.name])),
                            open_doors=state.open_doors,
                            unlocked_doors=state.unlocked_doors,
                            dropped_items=state.dropped_items,
                            rule_flags=state.rule_flags
                        )
                        transitions.append((new_state, f"take {t.name}"))

            # Dropped candidate items in current room
            for it, rm in state.dropped_items:
                if rm == state.room and it not in state.inventory and it in candidate_items:
                    new_dropped = tuple((i, r) for i, r in state.dropped_items if i != it)
                    new_state = GameState(
                        room=state.room,
                        posture=None,
                        inventory=tuple(sorted(list(state.inventory) + [it])),
                        open_doors=state.open_doors,
                        unlocked_doors=state.unlocked_doors,
                        dropped_items=new_dropped,
                        rule_flags=state.rule_flags
                    )
                    transitions.append((new_state, f"take {it}"))

        # 4. Item dropping transitions (for puzzle rules or carrying capacity)
        for it in state.inventory:
            needs_capacity_drop = (
                self.carrying_capacity is not None
                and len(state.inventory) >= self.carrying_capacity
                and not any(i == it for i, _ in state.dropped_items)
            )
            if self._can_drop_item(it, state.room) or needs_capacity_drop:
                new_inv = tuple(x for x in state.inventory if x != it)
                new_dropped = tuple(sorted(list(state.dropped_items) + [(it, state.room)]))
                new_state = GameState(
                    room=state.room,
                    posture=None,
                    inventory=new_inv,
                    open_doors=state.open_doors,
                    unlocked_doors=state.unlocked_doors,
                    dropped_items=new_dropped,
                    rule_flags=state.rule_flags
                )
                transitions.append((new_state, f"drop {it}"))

        # 5. Enterable posture transitions
        for t in room_obj.things:
            if t.is_enterable and state.posture is None:
                new_state = GameState(
                    room=state.room,
                    posture=t.name,
                    inventory=state.inventory,
                    open_doors=state.open_doors,
                    unlocked_doors=state.unlocked_doors,
                    dropped_items=state.dropped_items,
                    rule_flags=state.rule_flags
                )
                transitions.append((new_state, f"enter {t.name}"))

        return transitions

    def _parse_rule_trigger(self, rule: Rule) -> Tuple[Optional[str], Optional[str]]:
        """Extract action command and required room from rule heading."""
        h = rule.heading
        clean = h.split(":")[0].strip()
        clean = re.sub(r"^(?:Instead of|Before|After|Check|Carry out|Report)\s+", "", clean, flags=re.I).strip()
        req_room = None

        m_from = re.search(r"\bfrom\s+(?:the\s+)?([A-Za-z0-9_ -]+?)(?=\s+(?:when|during|while|in)|$)", clean, re.I)
        if m_from:
            cand = m_from.group(1).strip()
            for rname in self.model.rooms:
                if rname.lower() == cand.lower():
                    req_room = rname
                    break

        m_in = re.search(r"\bin\s+(?:the\s+)?([A-Za-z0-9_ -]+?)(?=\s+(?:when|during|while|from)|$)", clean, re.I)
        if m_in and not req_room:
            cand = m_in.group(1).strip()
            for rname in self.model.rooms:
                if rname.lower() == cand.lower():
                    req_room = rname
                    break

        core = re.split(r"\s+(?:when|during|while|from|in)\s+", clean, flags=re.I)[0].strip()
        if core.lower().startswith("going nowhere"):
            return None, None

        dirs = {"north", "south", "east", "west", "up", "down", "northeast", "northwest", "southeast", "southwest", "in", "out"}
        m_dir = re.match(r"^going\s+([a-z]+)$", core, re.I)
        if m_dir and m_dir.group(1).lower() in dirs:
            return m_dir.group(1).lower(), req_room

        m_goto = re.match(r"^going\s+(?:to\s+)?(.*)$", core, re.I)
        if m_goto:
            dest = m_goto.group(1).strip()
            if dest.lower() in dirs:
                return dest.lower(), req_room
            for rname, r in self.model.rooms.items():
                for d, target in r.exits.items():
                    if target.lower() == dest.lower():
                        return d, rname
                    if target in self.model.doors:
                        door = self.model.doors[target]
                        other = door.room_b if door.room_a == rname else door.room_a
                        if other.lower() == dest.lower():
                            return d, rname
            return None, None

        # Answering / Dialogue
        m_ans = re.search(r"answering\s+.*?that\s+\"([^\"]+)\"", h, re.IGNORECASE)
        if m_ans:
            return f"say {m_ans.group(1)}", req_room

        # Standard intransitive actions
        actions = {
            "jumping": "jump", "waiting": "wait", "listening": "listen",
            "sleeping": "sleep", "singing": "sing", "praying": "pray",
            "waking up": "wake up", "exiting": "exit",
            "saying yes": "say yes", "saying no": "say no", "saying sorry": "say sorry"
        }
        if core.lower() in actions:
            return actions[core.lower()], req_room

        # Check model understand directives for custom verbs
        for ud in self.model.understand_directives:
            if ud.target.lower() == core.lower():
                for pat in ud.patterns:
                    clean_pat = re.sub(r"\[.*?\]", "", pat).strip()
                    if clean_pat:
                        return clean_pat, req_room

        # Standard transitive actions
        for act_v, verb in [
            ("taking", "take"), ("dropping", "drop"), ("examining", "examine"),
            ("opening", "open"), ("closing", "close"), ("entering", "enter"),
            ("looking under", "look under"), ("looking in", "look in"), ("searching", "search"),
            ("pushing", "push"), ("pulling", "pull"), ("turning", "turn"),
            ("touching", "touch"), ("rubbing", "rub"), ("attacking", "attack"),
            ("kissing", "kiss"), ("eating", "eat"), ("drinking", "drink"),
            ("switching on", "switch on"), ("switching off", "switch off"),
            ("wearing", "wear")
        ]:
            m = re.match(rf"^{act_v}\s+(?:the\s+|a\s+|an\s+)?(.*)$", core, re.I)
            if m:
                obj_arg = re.sub(r"^(?:the|a|an)\s+", "", m.group(1).strip(), flags=re.I).strip()
                resolved = self._resolve_target_entity(obj_arg, prefer="thing")
                if not resolved:
                    return None, None
                bname, canonical = resolved
                if bname == "thing":
                    item_rm = self._find_item_room(canonical)
                    if not item_rm:
                        return None, None
                    if not req_room:
                        req_room = item_rm
                    return f"{verb} {canonical}", req_room
                if bname == "door":
                    door = self.model.doors[canonical]
                    if not req_room:
                        req_room = door.room_b or door.room_a
                    return f"{verb} {canonical}", req_room

        return None, req_room

    def _state_triggers_rule(
        self,
        state: GameState,
        target_action: Optional[str],
        required_room: Optional[str],
        rule_conds: Optional[List[Tuple[str, str, bool]]] = None,
    ) -> bool:
        """Check if current state matches the preconditions of a rule."""
        if not target_action and not required_room:
            return False
        if required_room and state.room.lower() != required_room.lower():
            return False
        if rule_conds:
            for s, a, want in rule_conds:
                cur_val = self._state_flag_value(state, s, a)
                if cur_val is not None and cur_val is not want:
                    return False
                if cur_val is None and any(a == eff_a and s == eff_s for ra in getattr(self, "rule_actions", []) for eff_s, eff_a, _ in ra["effects"]):
                    return False
        if target_action and target_action.startswith("drop "):
            item = target_action[5:]
            if item not in state.inventory:
                return False
        # If target action is an exit direction leading to a door, door must be open
        room_obj = self.model.rooms.get(state.room)
        if room_obj and target_action in room_obj.exits:
            dest = room_obj.exits[target_action]
            if dest in self.model.doors:
                door = self.model.doors[dest]
                if dest not in state.open_doors and not door.is_open:
                    return False
        return True
