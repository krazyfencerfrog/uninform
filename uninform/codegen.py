"""
Inform 7 source code generator.

Transforms a WorldModel into clean, canonical, compiling Inform 7 source code.
"""

from typing import List, Optional, Set, Tuple
import re
from uninform.model import WorldModel, Room, Door, Thing, Rule, Direction, UnderstandDirective, STANDARD_ACTIONS


OPPOSITE_DIRECTIONS = {
    "north": "south", "south": "north",
    "east": "west", "west": "east",
    "northeast": "southwest", "southwest": "northeast",
    "northwest": "southeast", "southeast": "northwest",
    "up": "down", "down": "up",
    "inside": "outside", "outside": "inside"
}


def _capitalize_name(name: str) -> str:
    """Format name with appropriate initial article capitalization."""
    name = name.strip()
    if not name:
        return ""
    if name.lower().startswith("the "):
        return "The " + name[4:]
    elif name.lower().startswith("a "):
        return "A " + name[2:]
    elif name.lower().startswith("an "):
        return "An " + name[3:]
    return name[0].upper() + name[1:]


def _format_name(name: str, is_proper: bool = False, leading_the: bool = False) -> str:
    """Format name with or without 'the' depending on proper naming and position."""
    name = name.rstrip(".").replace("(", "").replace(")", "").replace('"', "").strip()
    if not name:
        return ""
    low = name.lower()
    if low.startswith(("the ", "a ", "an ", "her ", "his ", "my ", "your ", "its ")):
        return _capitalize_name(name) if leading_the else name
    if is_proper:
        return _capitalize_name(name)
    if leading_the:
        return f"The {_capitalize_name(name)}"
    return f"the {name}"


def _safe_i7_string(s: str) -> str:
    """Format string for Inform 7 string literal.
    Escapes double quotes to single quotes, collapses blank lines to [paragraph break],
    and escapes invalid or unbalanced bracketed sequences as [bracket] / [close bracket]
    so they are not misinterpreted as malformed Inform 7 text substitutions.
    """
    if not s:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    s = re.sub(r"\n{2,}", "[paragraph break]", s)
    s = s.replace("\n", "[line break]")
    s = s.replace('"', "'")

    res = []
    in_bracket = False
    bracket_content = []
    for ch in s:
        if ch == '[':
            if in_bracket:
                res.append("[bracket]")
                res.extend(bracket_content)
                bracket_content = []
            else:
                in_bracket = True
        elif ch == ']':
            if in_bracket:
                content = "".join(bracket_content)
                if any(c in content for c in (':', ';', '.')) or re.match(r'^\d+\s*:', content):
                    res.append(f"[bracket]{content}[close bracket]")
                else:
                    res.append(f"[{content}]")
                in_bracket = False
                bracket_content = []
            else:
                res.append("[close bracket]")
        else:
            if in_bracket:
                bracket_content.append(ch)
            else:
                res.append(ch)
    if in_bracket:
        res.append("[bracket]")
        res.extend(bracket_content)
    return "".join(res)


class Inform7CodeGenerator:
    def __init__(self, model: WorldModel, include_headings: bool = True):
        self.model = model
        self.include_headings = include_headings
        self.lines: List[str] = []
        self._chapter_count: int = 0
        self.adj_kind_map: Dict[str, str] = {}
        self._indist_thing_names: Set[str] = set()
        either_or_lower = {p.lower() for p in self.model.either_or_properties}
        all_kinds = {"thing", "door", "container", "supporter", "room", "person", "man", "woman", "backdrop", "vehicle", "device"} | {k[0].lower() for k in self.model.custom_kinds}
        for t in self.model.things:
            w = t.lower().split()
            if len(w) == 2 and w[0] in either_or_lower and w[1] in all_kinds:
                hyphen_id = f"{w[0]}-{w[1]}"
                self.adj_kind_map[t.lower()] = hyphen_id

    def _emit_chapter(self, title: str) -> None:
        if not self.include_headings:
            return
        self._chapter_count += 1
        self.lines.append(f"Chapter {self._chapter_count} - {title}")
        self.lines.append("")

    def _emit_section(self, title: str) -> None:
        if not self.include_headings:
            return
        self.lines.append(f"Section - {title}")
        self.lines.append("")

    def generate(self) -> str:
        self.lines = []
        self._chapter_count = 0

        if self.model.metadata.compiler_warning:
            warn_clean = self.model.metadata.compiler_warning.replace("[", "(").replace("]", ")")
            self.lines.append(f"[WARNING: {warn_clean}]")
            self.lines.append("")

        # 1. Title and bibliographic header
        title = self.model.metadata.title or "Untitled"
        author = self.model.metadata.author or "Anonymous"
        self.lines.append(f'"{title}" by {author}')
        self.lines.append("")

        meta_lines = []
        if self.model.metadata.headline:
            meta_lines.append(f'The story headline is "{_safe_i7_string(self.model.metadata.headline)}".')
        if self.model.metadata.genre:
            meta_lines.append(f'The story genre is "{_safe_i7_string(self.model.metadata.genre)}".')
        if self.model.metadata.release_number and self.model.metadata.release_number > 1:
            meta_lines.append(f"The release number is {self.model.metadata.release_number}.")
        if self.model.metadata.description:
            meta_lines.append(f'The story description is "{_safe_i7_string(self.model.metadata.description)}".')
        if meta_lines:
            self.lines.extend(meta_lines)
            self.lines.append("")

        # 1a0. Standard extensions required by lifted phrases (e.g. Basic Screen Effects)
        BSE_PHRASES = (
            "clear the screen",
            "clear only the main screen",
            "clear only the status line",
            "wait for any key",
            "wait for the space key",
            "pause the game",
            "stop the game abruptly",
        )
        uses_bse = any(
            any(p in re.sub(r'"[^"]*"', '""', line).lower() for p in BSE_PHRASES)
            for r in self.model.rules
            for line in (list(r.code_actions) + list(r.multiline_body or []))
        )
        ext_includes = list(getattr(self.model, "included_extensions", []))
        if uses_bse and "Basic Screen Effects by Emily Short" not in ext_includes and "Basic Help Menu by Emily Short" not in ext_includes and "Menus by Emily Short" not in ext_includes:
            ext_includes.append("Basic Screen Effects by Emily Short")
        if ext_includes:
            for ext_name in ext_includes:
                self.lines.append(f"Include {ext_name}.")
            self.lines.append("")

        # 1a. Scoring option
        has_scoring = (
            getattr(self.model, "use_scoring", False)
            or getattr(self.model, "maximum_score", None) is not None
            or any(t.name.lower() == "table of rankings" for t in self.model.tables)
            or any("score" in trig.lower() for trig in getattr(self.model, "scene_triggers", []))
            or any(
                "score" in (r.heading + " " + " ".join(r.code_actions) + " " + " ".join(r.multiline_body or [])).lower()
                for r in self.model.rules
            )
        )
        if has_scoring:
            self.lines.append("Use scoring.")
            if getattr(self.model, "maximum_score", None) is not None and self.model.maximum_score > 0:
                self.lines.append(f"The maximum score is {self.model.maximum_score}.")
            self.lines.append("")

        if getattr(self.model, "use_undo_prevention", False):
            self.lines.append("Use undo prevention.")
            self.lines.append("")

        # 1a2. Blorb Multimedia Resources (Figures, Sounds, Cover Art)
        if self.model.has_cover_art or self.model.figures or self.model.sounds:
            if self.model.has_cover_art:
                self.lines.append("Release along with cover art.")
            for fig_num, fig_file, fig_desc in sorted(self.model.figures, key=lambda x: x[0]):
                comment = f' [{fig_desc.replace("[", "(").replace("]", ")")}]' if fig_desc else ""
                self.lines.append(f'Figure of Figure {fig_num} is the file "{fig_file}".{comment}')
            for snd_num, snd_file, snd_desc in sorted(self.model.sounds, key=lambda x: x[0]):
                comment = f' [{snd_desc.replace("[", "(").replace("]", ")")}]' if snd_desc else ""
                self.lines.append(f'Sound of Sound {snd_num} is the file "{snd_file}".{comment}')
            self.lines.append("")

        # 1b. Custom kinds, actions, variables, active flags, quips, scenes, custom directions
        has_decls = bool(
            self.model.custom_kinds or self.model.custom_actions or
            getattr(self.model, "action_variables", None) or
            self.model.has_rating_property or self.model.player_properties or
            self.model.thing_properties or self.model.either_or_properties or
            self.model.kind_either_or_properties or
            self.model.kinds_of_value or self.model.thing_kov_properties or
            self.model.thing_object_properties or
            self.model.variables or self.model.active_flags or
            self.model.scenes or self.model.custom_quips or self.model.directions or
            self.model.custom_say_phrases or self.model.has_exact_verb
        )
        if has_decls:
            self._emit_chapter("Declarations and Mechanics")
            self._generate_declarations()
            self._generate_directions()

        # 2. Rooms and topology
        if self.model.rooms:
            self._emit_chapter("World Geography")
            self._generate_rooms()
            if self.model.player.start_location:
                loc = self.model.player.start_location
                is_prop = loc in self.model.rooms and self.model.rooms[loc].is_proper_named
                self.lines.append(f"The player is in {_format_name(loc, is_proper=is_prop)}.")
            if getattr(self.model.player, "carrying_capacity", None) is not None:
                self.lines.append(f"The carrying capacity of the player is {self.model.player.carrying_capacity}.")
            if self.model.player.start_location or getattr(self.model.player, "carrying_capacity", None) is not None:
                self.lines.append("")

        # 3. Doors
        if self.model.doors:
            self._emit_chapter("Doors and Passages")
            self._generate_doors()

        # 4. Things, Containers, Supporters, People
        if self.model.things:
            self._emit_chapter("Things and Scenery")
            self._generate_things()

        # 5. Rules
        # Deduplicate To say say_fn_<hex> helpers against To run phrase_<hex> stubs
        say_fn_hexes = {
            r.heading[len("To say say_fn_"):].strip().lower()
            for r in self.model.rules
            if r.heading and r.heading.startswith("To say say_fn_")
        }
        if say_fn_hexes:
            filtered_rules = []
            for r in self.model.rules:
                if r.heading and r.heading.startswith("To run phrase_"):
                    hx = r.heading[len("To run phrase_"):].split()[0].rstrip(":").lower()
                    if hx in say_fn_hexes:
                        continue
                if r.multiline_body:
                    new_body = []
                    for ln in r.multiline_body:
                        m_rp = re.match(r'^(\t*)run phrase_([0-9a-fA-F]+)([;.]?)$', ln)
                        if m_rp and m_rp.group(2).lower() in say_fn_hexes:
                            new_body.append(f'{m_rp.group(1)}say "[say_fn_{m_rp.group(2).lower()}]"{m_rp.group(3)}')
                        else:
                            new_body.append(ln)
                    r.multiline_body = new_body
                filtered_rules.append(r)
            self.model.rules = filtered_rules

        if self.model.rules:
            self._emit_chapter("Story Rules")
            self._generate_rules()

        # 6. Understand directives
        valid_u = [u for u in self.model.understand_directives if any("no.verb" not in p.lower() for p in u.patterns)]
        if valid_u:
            self._emit_chapter("Vocabulary and Grammar")
            self._generate_understand()

        # 7. Tables
        if self.model.tables:
            self._emit_chapter("Data Tables")
            self._generate_tables()

        return "\n".join(self.lines).rstrip() + "\n"

    def _generate_declarations(self) -> None:
        has_decls = False
        # Custom kinds
        for k_name, parent_kind in self.model.custom_kinds:
            self.lines.append(f"{_capitalize_name(k_name)} is a kind of {_capitalize_name(parent_kind)}.")
            if k_name.lower() == "fluid container":
                self.lines.append("A fluid container can be full or empty.")
            elif k_name.lower() == "passkey":
                self.lines.append("A passkey can be identified or unidentified.")
            has_decls = True

        # Kinds of value
        for kov, vals in sorted(self.model.kinds_of_value.items()):
            if kov.endswith("y") and len(kov) > 1 and kov[-2] not in "aeiou":
                plural_kov = kov[:-1] + "ies"
            elif not kov.endswith("s"):
                plural_kov = f"{kov}s"
            else:
                plural_kov = kov
            clean_vals = [f'"{v}"' if any(c in v for c in (',', ';', ':')) else v for v in vals]
            self.lines.append(f"A {kov} is a kind of value. The {plural_kov} are {', '.join(clean_vals)}.")
            has_decls = True

        # Numeric unit kinds of value (e.g. "10 kg specifies a mass-unit.")
        for uk_name, uk_unit in sorted(getattr(self.model, "unit_kovs", [])):
            self.lines.append(f"A {uk_name} is a kind of value. 10 {uk_unit} specifies a {uk_name}.")
            has_decls = True

        # Kind-level printed plural names
        for ck_name, pl_name in sorted(getattr(self.model, "kind_printed_plural_names", {}).items()):
            art = "an" if ck_name[:1].lower() in "aeiou" else "a"
            self.lines.append(f'The printed plural name of {art} {ck_name.lower()} is "{_safe_i7_string(pl_name)}".')
            has_decls = True

        _all_headings_low = " ".join(r.heading.lower() for r in self.model.rules if r.heading)
        if re.search(r"\ban?\s+empty\s+[a-z]", _all_headings_low) and "empty" not in {p.lower() for p in self.model.either_or_properties}:
            self.lines.append("Definition: a container is empty if it contains nothing.")
            has_decls = True

        # Custom activities
        _custom_act_names = set()
        for ca_name, ca_domain in getattr(self.model, "custom_activities", []):
            _custom_act_names.add(ca_name.lower())
            cap_ca = _capitalize_name(ca_name)
            if ca_domain:
                self.lines.append(f"{cap_ca} something is an activity on {ca_domain}.")
            else:
                self.lines.append(f"{cap_ca} is an activity.")
            has_decls = True

        # Action variables (MStack-backed per-action variables)
        for av_act, av_name, av_kind in getattr(self.model, "action_variables", []):
            art = "an" if av_kind[:1].lower() in "aeiou" else "a"
            self.lines.append(f"The {av_act} action has {art} {av_kind} called {av_name}.")
            has_decls = True

        # Custom rulebooks
        for crb_name in getattr(self.model, "custom_rulebooks", []):
            self.lines.append(f"The {crb_name} rules is a rulebook.")
            has_decls = True

        # Custom actions
        for act_name, arity in self.model.custom_actions:
            if act_name.lower() in _custom_act_names:
                continue
            cap_name = _capitalize_name(act_name)
            if act_name in self.model.out_of_world_actions:
                if arity == "nothing":
                    self.lines.append(f"{cap_name} is an action out of world.")
                else:
                    self.lines.append(f"{cap_name} is an action out of world applying to {arity}.")
            else:
                self.lines.append(f"{cap_name} is an action applying to {arity}.")
            has_decls = True

        # Custom rating property
        if self.model.has_rating_property:
            self.lines.append("Rating is a kind of value. The ratings are G, PG, and R.")
            self.lines.append("The player has a rating.")
            has_decls = True

        # Custom player properties
        for prop in self.model.player_properties:
            self.lines.append(f"The player has a number called {prop}.")
            has_decls = True

        # Custom thing properties
        for prop in self.model.thing_properties:
            if prop not in self.model.thing_kov_properties:
                self.lines.append(f"A thing has a number called {prop}.")
                has_decls = True

        for prop, kov in sorted(self.model.thing_kov_properties.items()):
            art_k = "an" if kov[:1].lower() in "aeiou" else "a"
            if prop.lower() == kov.lower():
                self.lines.append(f"A thing has {art_k} {kov}.")
            else:
                self.lines.append(f"A thing has {art_k} {kov} called {prop}.")
            has_decls = True

        for prop in self.model.thing_object_properties:
            if (
                prop not in self.model.thing_kov_properties
                and prop not in self.model.thing_properties
                and prop not in self.model.player_properties
                and prop != "rating"
            ):
                self.lines.append(f"A thing has a thing called {prop}.")
                has_decls = True

        # Kind-scoped either-or properties (e.g. "A crypt can be flooded.")
        kind_opps = getattr(self.model, "kind_either_or_opposites", {})
        for k_owner, k_props in sorted(getattr(self.model, "kind_either_or_properties", {}).items()):
            opps_for_k = kind_opps.get(k_owner, {})
            for k_prop in k_props:
                pl_k = k_prop.lower()
                if pl_k.startswith("not "):
                    continue
                art_k = "An" if k_owner[0].lower() in "aeiou" else "A"
                opp = opps_for_k.get(k_prop) or opps_for_k.get(pl_k)
                if opp:
                    self.lines.append(f"{art_k} {k_owner.lower()} can be {k_prop} or {opp}.")
                else:
                    self.lines.append(f"{art_k} {k_owner.lower()} can be {k_prop}.")
                has_decls = True

        # Custom either-or properties
        antonym_pairs = {"damp": "dry", "wet": "dry", "hot": "cold", "warm": "cold", "full": "empty"}
        eop_set = {p.lower() for p in self.model.either_or_properties}
        kind_owned_eop = {p.lower() for ps in getattr(self.model, "kind_either_or_properties", {}).values() for p in ps} | {
            o.lower() for opps in kind_opps.values() for o in opps.values()
        }
        _rooms_low = {rk.lower() for rk in self.model.rooms}
        _all_bodies_low = "\n".join(
            "\n".join(r.multiline_body or []) for r in self.model.rules
        ).lower()
        value_prop_names_low = (
            {p.lower() for p in self.model.thing_kov_properties}
            | {p.lower() for p in self.model.thing_properties}
            | {p.lower() for p in getattr(self.model, "thing_object_properties", [])}
            | {k.lower() for k in self.model.kinds_of_value}
        )
        handled_eop: Set[str] = set()
        for prop in self.model.either_or_properties:
            pl = prop.lower()
            if pl.startswith("not ") or pl in handled_eop or pl in kind_owned_eop or pl in value_prop_names_low:
                continue
            _used_on_room = any(
                re.search(rf"\b(?:if|now)\s+(?:the\s+)?{re.escape(rm)}\s+is\s+(?:not\s+)?{re.escape(pl)}\b", _all_bodies_low)
                for rm in _rooms_low
            )
            _eop_owner = "An object" if _used_on_room else "A thing"
            if pl == "examined":
                self.lines.append(f"{_eop_owner} can be examined or unexamined.")
            elif pl == "solved":
                self.lines.append(f"{_eop_owner} can be solved or unsolved.")
            elif pl == "active":
                self.lines.append("A thing can be active.")
                self.lines.append("A room can be active or inactive.")
            elif pl in antonym_pairs and antonym_pairs[pl] in eop_set:
                opp = antonym_pairs[pl]
                self.lines.append(f"{_eop_owner} can be {prop} or {opp}.")
                handled_eop.add(opp)
            elif any(pos in eop_set and neg == pl for pos, neg in antonym_pairs.items()):
                continue
            else:
                self.lines.append(f"{_eop_owner} can be {prop}.")
            handled_eop.add(pl)
            has_decls = True

        # Custom relations detected in rule headings
        all_rules_text = " ".join(r.heading for r in self.model.rules)
        if re.search(r"\bis divisible by\b", all_rules_text, re.IGNORECASE):
            self.lines.append(
                "To decide whether (N - a number) is divisible by (D - a number): "
                "if the remainder after dividing N by D is 0, decide yes; decide no."
            )
            has_decls = True
        if re.search(r"\bexplains\b", all_rules_text):
            self.lines.append("Explaining relates various things to one thing. The verb to explain implies the explaining relation.")
            has_decls = True
        if re.search(r"\brequires\b", all_rules_text):
            self.lines.append("Requiring relates various things to one thing. The verb to require implies the requiring relation.")
            has_decls = True
        has_mention_rel = any(r_n.lower().startswith("reference") or "mention" in r_n.lower() for r_n, _, _ in getattr(self.model, "custom_relations", []))
        if re.search(r"\bmentions\b", all_rules_text) and not has_mention_rel:
            self.lines.append("Mentioning relates various things to various things. The verb to mention implies the mentioning relation.")
            has_decls = True
        if re.search(r"\bdirectly-follow\b", all_rules_text):
            self.lines.append("Directly-following relates various things to various things. The verb to directly-follow implies the directly-following relation.")
            has_decls = True
        if re.search(r"\bfollows\b", all_rules_text):
            self.lines.append("Following relates various things to various things. The verb to follow implies the following relation.")
            has_decls = True
        if re.search(r"\bknows\b", all_rules_text):
            self.lines.append("Knowing relates various people to various things. The verb to know implies the knowing relation.")
            has_decls = True
        if re.search(r"\brecollects\b", all_rules_text):
            self.lines.append("Recollecting relates various people to various things. The verb to recollect implies the recollecting relation.")
            has_decls = True

        # Binary-extracted custom relations
        REL_VERB_MAP = {
            "affecting": ("affect", "affects"),
            "protection": ("protect", "protects"),
            "similarity": ("resemble", "resembles"),
            "reference": ("mention", "mentions"),
            "underlying": ("underlie", "underlies"),
            "suggestion": ("suggest", "suggests"),
        }
        for rel_name, decl_str, edges in getattr(self.model, "custom_relations", []):
             verb_root = rel_name.replace(" relation", "").strip().lower()
             if verb_root in REL_VERB_MAP:
                 verb_inf, verb_3s = REL_VERB_MAP[verb_root]
             elif verb_root.endswith("ation"):
                 verb_inf = verb_root[:-3] + "e"
                 verb_3s = verb_inf + "s"
             elif verb_root.endswith("ion"):
                 verb_inf = verb_root[:-3]
                 verb_3s = verb_inf + "s"
             elif verb_root.endswith("ing"):
                 verb_inf = verb_root[:-3]
                 verb_3s = verb_inf + "s"
             else:
                 verb_inf = verb_root
                 verb_3s = verb_root + "s"
             self.lines.append(f"{decl_str}. The verb to {verb_inf} implies the {rel_name}.")
             for lhs, rhs in edges:
                 self.lines.append(f"{_capitalize_name(lhs)} {verb_3s} {rhs}.")
             has_decls = True

        # Condition and author helper phrases
        for phrase in self.model.condition_phrases:
            if phrase.startswith(("To ", "Definition:")) or phrase.endswith(" is speech."):
                self.lines.append(phrase)
                self.lines.append("")
            else:
                body_decide = "decide no."
                m_pc = re.match(r"^(?:the\s+)?(.+?)\s+(?:is|are)\s+(not\s+)?([a-z][a-z\-]*)$", phrase.strip(), re.IGNORECASE)
                if m_pc:
                    s_raw = m_pc.group(1).strip().lower()
                    neg_s = m_pc.group(2) or ""
                    adj_s = m_pc.group(3).strip().lower()
                    eop_l = {e.lower() for e in self.model.either_or_properties} | {"open", "closed", "locked", "unlocked"}
                    if adj_s in eop_l:
                        ent_cands = list(self.model.doors.keys()) + list(self.model.things.keys())
                        matched_ent = next((e for e in ent_cands if s_raw in re.split(r"[\s\-]+", e.lower())), None)
                        if matched_ent:
                            body_decide = f"if the {matched_ent} is {neg_s}{adj_s}, decide yes; decide no."
                self.lines.append(f"To decide whether {phrase}: {body_decide}")
            has_decls = True

        # Custom regions
        reg_decl_map = {}
        room_names_low = {r.lower() for r in self.model.rooms}
        for reg in self.model.regions:
            reg_decl = f"{reg}-region" if reg.lower() in ("great", "haunted", "stinky", "old", "enclosed", "main", "dark", "empty", "open", "closed") or reg.lower() in room_names_low else reg
            reg_decl_map[reg] = reg_decl
            self.lines.append(f"{reg_decl} is a region.")
            has_decls = True
        for child_reg, parent_reg in getattr(self.model, "region_parents", {}).items():
            c_decl = reg_decl_map.get(child_reg, child_reg)
            p_decl = reg_decl_map.get(parent_reg, parent_reg)
            self.lines.append(f"{c_decl} is in {p_decl}.")
            has_decls = True

        # Custom text properties and initial time of day
        for tp_line in getattr(self.model, "custom_text_props", []):
            self.lines.append(tp_line)
            has_decls = True
        if getattr(self.model, "initial_time_of_day", None):
            self.lines.append(f"The time of day is {self.model.initial_time_of_day}.")
            has_decls = True

        # Custom variables
        for var_name, var_type, init_val in self.model.variables:
            v_decl = var_name if var_name.lower().startswith("the ") else f"The {var_name}"
            vt_decl = var_type if "that varies" in var_type.lower() else f"{var_type} that varies"
            art_v = "an" if vt_decl[:1].lower() in "aeiou" else "a"
            if init_val and init_val not in ("nothing", '""', "0"):
                self.lines.append(f"{v_decl} is {art_v} {vt_decl}. {v_decl} is {init_val}.")
            else:
                self.lines.append(f"{v_decl} is {art_v} {vt_decl}.")
            has_decls = True

        # Active flags
        for flag in self.model.active_flags:
            self.lines.append(f"{flag} is a thing. {flag} can be active.")
            has_decls = True

        # Custom scenes
        recurring_set = {s.lower() for s in getattr(self.model, "recurring_scenes", [])}
        for scene in self.model.scenes:
            if scene.lower() in recurring_set:
                self.lines.append(f"{scene} is a recurring scene.")
            else:
                self.lines.append(f"{scene} is a scene.")
            has_decls = True

        # Emit binary-extracted SceneQuestions triggers when present; otherwise fallback to rule-heading outcome declarations
        if getattr(self.model, "scene_triggers", None):
            for trig in self.model.scene_triggers:
                self.lines.append(trig)
                has_decls = True
        else:
            declared_outcomes = set()
            for r in self.model.rules:
                m = re.match(r"^When\s+(.+?)\s+ends in\s+(.+?)(?::|$)", r.heading, re.IGNORECASE)
                if m:
                    sc_name = m.group(1).strip()
                    outcome = m.group(2).strip()
                    sc_key = next((s for s in self.model.scenes if s.lower() == sc_name.lower() or s.lower() == f"the {sc_name.lower()}"), None)
                    if sc_key and (sc_key, outcome) not in declared_outcomes:
                        declared_outcomes.add((sc_key, outcome))
                        self.lines.append(f"{sc_key} ends in {outcome} when {sc_key} ends.")
                        has_decls = True

        # Custom activities from rules like "Rule for dead body disposal of..." or "For calculating combat modifiers of..."
        STANDARD_ACTIVITIES = {
            "printing the name", "printing the plural name", "printing room description details",
            "printing inventory details", "listing contents", "grouping together",
            "deciding whether all includes", "clarifying the parser's choice",
            "deciding the concealed possessions", "printing a refusal to act in the dark",
            "printing the banner", "printing the banner text", "printing the announcement of light",
            "printing the announcement of darkness", "reading a command",
            "printing the description of a dark room",
            "amusing a victorious player", "printing the player's obituary", "constructing the status line",
            "printing a parser error", "supplying a missing noun", "supplying a missing second noun",
            "asking which do you mean", "deciding the scope", "deciding the scope of",
            "writing a paragraph about", "starting up", "shutting down", "issuing the response text"
        }
        activities = set()
        for r in self.model.rules:
            m = re.match(r"^(?:Rule for|For)\s+(.+?)(?:\s+(?:when|while|during)|:|$|\.)", r.heading)
            if m:
                full_act = m.group(1).strip().lower()
                if any(full_act == sa or full_act.startswith(sa + " ") or full_act.endswith(" rulebook") or full_act.endswith(" rule") for sa in STANDARD_ACTIVITIES):
                    continue
                m_of = re.match(r"^([a-zA-Z0-9_\-\s]+?)\s+of\b", m.group(1).strip())
                if m_of:
                    act = m_of.group(1).strip()
                    if not act.endswith(" rulebook") and not act.endswith(" rule") and act.lower() not in STANDARD_ACTIVITIES:
                        activities.add(act)
        for act in sorted(activities):
            self.lines.append(f"{_capitalize_name(act)} of something is an activity.")
            has_decls = True

        # Built-in or custom directions
        if any("built-in direction" in r.heading or "custom direction" in r.heading for r in self.model.rules):
            self.lines.append("A direction can be built-in or custom.")
            self.lines.append("North, south, east, west, northeast, northwest, southeast, southwest, up, down, inside, outside are built-in.")
            has_decls = True

        # Custom rulebooks and activities without arguments
        custom_rulebooks = set()
        custom_noarg_activities = set()
        has_before = {
            m.group(1).strip().lower()
            for r in self.model.rules
            for m in [re.match(r"^Before\s+([a-zA-Z0-9_\-\s]+?)(?:\s+(?:when|while|during)|:|$|\.)", r.heading)]
            if m
        }
        has_after = {
            m.group(1).strip().lower()
            for r in self.model.rules
            for m in [re.match(r"^After\s+([a-zA-Z0-9_\-\s]+?)(?:\s+(?:when|while|during)|:|$|\.)", r.heading)]
            if m
        }
        for act in (has_before & has_after):
            if act.startswith("listing "):
                custom_noarg_activities.add(act)
        has_before_or_after = has_before | has_after
        for r in self.model.rules:
            m = re.match(r"^Rule for\s+([a-zA-Z0-9_\-\s]+?)(?:\s+(?:when|while|during)|:|$|\.)", r.heading)
            if m:
                target = m.group(1).strip()
                t_low = target.lower()
                if (
                    " of " not in target
                    and t_low not in STANDARD_ACTIVITIES
                    and not any(t_low.startswith(sa) for sa in STANDARD_ACTIVITIES)
                    and not target.endswith(" rulebook")
                    and not target.endswith(" rule")
                    and not target.endswith(" activity")
                    and not t_low.startswith("quip-introducing")
                ):
                    words = t_low.split()
                    if t_low in has_before_or_after or (words and words[0].endswith("ing")):
                        custom_noarg_activities.add(target)
                    else:
                        custom_rulebooks.add(target)

            m_while = re.search(r"\bwhile\s+([a-zA-Z0-9_\-\'\s]+?)(?:\s+(?:when|during)|:|$|\.)", r.heading)
            h_low = r.heading.lower()
            if m_while and not (
                "supplying a missing noun" in h_low
                or "supplying a missing second noun" in h_low
            ):
                w_act = m_while.group(1).strip()
                w_low = w_act.lower()
                all_actions = set(STANDARD_ACTIONS) | {a[0].lower() for a in self.model.custom_actions}
                action_stems = set(all_actions)
                for sa in all_actions:
                    stem = re.sub(r"\s+it(?:\s+.*)?$", "", sa).strip()
                    if stem:
                        action_stems.add(stem)
                if (
                    w_low not in STANDARD_ACTIVITIES
                    and not any(w_low.startswith(sa) for sa in STANDARD_ACTIVITIES)
                    and w_low not in {s.lower() for s in self.model.scenes}
                    and not w_low.startswith("quip-")
                    and w_low not in action_stems
                    and not any(
                        w_low.startswith(sa + " ") or w_low.endswith(" " + sa)
                        for sa in action_stems
                    )
                    and any(w.endswith("ing") for w in w_low.split()[:2])
                    and not w_low.startswith("in ")
                    and not re.search(r"\b(?:is|are|was|were|has|have|carries|contains|does|do)\b", w_low)
                ):
                    custom_noarg_activities.add(w_act)

        if any("quip-introducing" in r.heading.lower() for r in self.model.rules):
            self.lines.append("Quip-introducing something is an activity.")
            has_decls = True

        for act in sorted(custom_noarg_activities):
            self.lines.append(f"{_capitalize_name(act)} is an activity.")
            has_decls = True

        for rb in sorted(custom_rulebooks):
            self.lines.append(f"{_capitalize_name(rb)} is a rulebook.")
            has_decls = True

        # Custom quips
        either_or_lower = {p.lower() for p in self.model.either_or_properties}
        quips_to_emit = []
        for q in self.model.custom_quips:
            q_low = q.lower()
            if q_low in either_or_lower:
                continue
            if q_low not in ("noun", "second noun", "item", "player", "yourself"):
                quips_to_emit.append(q)

        if quips_to_emit:
            self.lines.append("A quip is a kind of thing.")
            self.lines.append("A quip can be available.")
            self.lines.append("The current quip is a quip that varies.")
            self.lines.append("The previous quip is a quip that varies.")
            for q in quips_to_emit:
                self.lines.append(f"{q} is a quip.")
            has_decls = True

        # Custom say phrases and low-level I6 helper phrases
        if self.model.has_exact_verb:
            self.lines.append("To say exact verb:\n\t(- print (address) verb_word; -).\n")
            has_decls = True
        if any("strip punctuation" in (l or "") for r in self.model.rules for l in (list(r.code_actions) + (r.multiline_body or []))):
            self.lines.append("To strip punctuation:\n\tdo nothing.\n")
            has_decls = True

        emitted_phrases = set()
        for sp in self.model.custom_say_phrases:
            if sp.name not in emitted_phrases:
                emitted_phrases.add(sp.name)
                self.lines.append(
                    f"To say {sp.name}:\n"
                    f"\tchoose a random row in the {sp.table_name};\n"
                    f'\tsay "[{sp.column_name} entry]".\n'
                )
                has_decls = True

        if has_decls:
            self.lines.append("")

    def _generate_directions(self) -> None:
        if not self.model.directions:
            return
        self.lines.append("A direction has a direction called an opposite.")
        for d_name in self.model.directions:
            self.lines.append(f"{d_name} is a direction.")
        for d_name, d_obj in self.model.directions.items():
            parts = []
            if d_obj.opposite:
                parts.append(f"The opposite of {d_name} is {d_obj.opposite}.")
            for alias in d_obj.aliases:
                parts.append(f'Understand "{alias}" as {d_name}.')
            if parts:
                self.lines.append(" ".join(parts))
        self.lines.append("")

    def _generate_rooms(self) -> None:
        processed_connections: Set[Tuple[str, str, str]] = set()

        for r_name, room in self.model.rooms.items():
            cap_name = _format_name(r_name, is_proper=room.is_proper_named, leading_the=True)

            # Check declared room kind first, fallback to name match
            room_kind = getattr(room, "kind", "room").lower() or "room"
            if room_kind == "room":
                for k_name, p_kind in self.model.custom_kinds:
                    if p_kind.lower() in ("room", "labyrinth room") or "room" in p_kind.lower():
                        if k_name.lower() in r_name.lower():
                            room_kind = k_name.lower()
                            break

            # Emit room declaration
            has_kind_collision = any(kn.lower() in r_name.lower() for kn, _ in self.model.custom_kinds)
            is_plural = r_name.lower().endswith(("chambers", "barracks", "quarters", "grounds", "ruins", "gardens", "remains", "depths", "heights"))
            rk_art = "an" if room_kind[0] in "aeiou" else "a"
            Rk_Art = "An" if room_kind[0] in "aeiou" else "A"
            if r_name.lower().startswith(("in ", "on ", "at ")) or " with " in r_name.lower() or is_plural:
                call_target = r_name if room.is_proper_named else (r_name if r_name.lower().startswith("the ") else f"the {r_name}")
                room_line = f"{Rk_Art} {room_kind} called {call_target} is {rk_art} {room_kind}."
            elif room_kind != "room":
                room_line = f"{cap_name} is {rk_art} {room_kind}."
            elif has_kind_collision:
                call_target = r_name if room.is_proper_named else (r_name if r_name.lower().startswith("the ") else f"the {r_name}")
                room_line = f"A room called {call_target} is a room."
            else:
                room_line = f"{cap_name} is a room."
            if room.description:
                desc = _safe_i7_string(room.description.strip())
                if desc.endswith((".", "!", "?")) and not room.printed_name:
                    room_line += f' "{desc}"'
                    self.lines.append(room_line)
                else:
                    self.lines.append(room_line)
                    self.lines.append(f'The description of {cap_name} is "{desc}".')
            else:
                self.lines.append(room_line)
            active_r_conds = (["dark"] if getattr(room, "is_dark", False) else []) + [
                c for c in getattr(room, "can_be_conditions", [])
                if getattr(room, "conditions_state", {}).get(c, False)
            ]
            if active_r_conds:
                self.lines.append(f"It is {' and '.join(active_r_conds)}.")
            if room.printed_name:
                self.lines.append(f'The printed name of {cap_name} is "{room.printed_name}".')
            if getattr(room, "region", ""):
                reg_decl = f"{room.region}-region" if room.region.lower() in ("great", "haunted", "stinky", "old", "enclosed", "main", "dark", "empty", "open", "closed") or room.region.lower() in {rn.lower() for rn in self.model.rooms} else room.region
                self.lines.append(f"{cap_name} is in {reg_decl}.")

            # Emit direct room-to-room exits (ignoring doors which are handled separately)
            compass_8 = {"north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest"}
            for exit_dir, target in room.exits.items():
                if target in self.model.rooms:
                    dir_low = exit_dir.lower()
                    opp_dir = OPPOSITE_DIRECTIONS.get(dir_low)
                    if not opp_dir and exit_dir in self.model.directions:
                        opp_dir = self.model.directions[exit_dir].opposite
                    elif not opp_dir:
                        for dn, dobj in self.model.directions.items():
                            if dn.lower() == dir_low:
                                opp_dir = dobj.opposite
                                break

                    conn_key = tuple(sorted([r_name, target]) + [dir_low if r_name < target else (opp_dir or "").lower()])
                    if conn_key in processed_connections:
                        continue
                    processed_connections.add(conn_key)

                    prep = "of" if dir_low in compass_8 else "from"
                    target_room = self.model.rooms[target]
                    target_fmt = _format_name(target, is_proper=target_room.is_proper_named, leading_the=True)
                    curr_fmt = _format_name(r_name, is_proper=room.is_proper_named, leading_the=False)

                    prep_starts = ("in ", "on ", "inside ", "outside ", "under ", "behind ", "at ", "through ", "north ", "south ", "east ", "west ", "up ", "down ")
                    is_bidir = bool(opp_dir and (target_room.exits.get(opp_dir) == r_name or target_room.exits.get(opp_dir.lower()) == r_name))
                    if is_bidir and not target_fmt.lower().startswith(prep_starts):
                        self.lines.append(
                            f"{target_fmt} is {dir_low} {prep} {curr_fmt}."
                        )
                    elif dir_low not in compass_8 and dir_low not in ("up", "down", "inside", "outside"):
                        self.lines.append(
                            f"{target_fmt} is {dir_low} {prep} {curr_fmt}."
                        )
                        if opp_dir and not is_bidir:
                            t_ref = _format_name(target, is_proper=target_room.is_proper_named, leading_the=False)
                            self.lines.append(f"Nowhere is {opp_dir.lower()} from {t_ref}.")
                    else:
                        self.lines.append(
                            f"{exit_dir.capitalize()} {prep} {curr_fmt} is {target_fmt}."
                        )

            self.lines.append("")

    def _generate_doors(self) -> None:
        rms = list(self.model.rooms.keys())
        fallback_idx = 0
        compass_8 = {"north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest"}
        for d_name, door in self.model.doors.items():
            cap_name = _format_name(d_name, is_proper=door.is_proper_named, leading_the=True)
            door_state = "open" if door.is_open else "closed"
            state_art = "an" if door.is_open else "a"
            unop = " unopenable" if not door.is_openable else ""
            d_lower = d_name.lower()
            if d_lower in ("door", "doors", "closed door", "open door", "locked door", "unlocked door"):
                door_line = f"A door called the {d_name} is {state_art} {door_state}{unop} door."
            else:
                door_line = f"{cap_name} is {state_art} {door_state}{unop} door."

            room_a = door.room_a
            room_b = door.room_b
            is_one_way = bool(room_a and room_b and door.dir_from_a and not door.dir_from_b)
            dir_a = door.dir_from_a or "inside"
            dir_b = door.dir_from_b or "outside"
            if not (room_a and room_b) and len(rms) >= 2:
                r1 = rms[(fallback_idx * 2) % len(rms)]
                r2 = rms[(fallback_idx * 2 + 1) % len(rms)]
                if r1 == r2:
                    r2 = rms[(fallback_idx * 2 + 2) % len(rms)]
                room_a = room_a or r1
                room_b = room_b or r2
                fallback_idx += 1

            if room_a and room_b:
                ra_prop = room_a in self.model.rooms and self.model.rooms[room_a].is_proper_named
                rb_prop = room_b in self.model.rooms and self.model.rooms[room_b].is_proper_named
                dir_a_low = dir_a.lower()
                dir_b_low = dir_b.lower()
                prep_a = "of" if dir_a_low in compass_8 else "from"
                prep_b = "of" if dir_b_low in compass_8 else "from"
                if is_one_way:
                    door_line += (
                        f" It is {dir_a_low} {prep_a} {_format_name(room_a, is_proper=ra_prop)}."
                        f" Through it is {_format_name(room_b, is_proper=rb_prop, leading_the=False)}."
                    )
                else:
                    door_line += (
                        f" It is {dir_a_low} {prep_a} {_format_name(room_a, is_proper=ra_prop)} "
                        f"and {dir_b_low} {prep_b} {_format_name(room_b, is_proper=rb_prop)}."
                    )

            self.lines.append(door_line)

            traits = []
            if door.is_lockable:
                traits.append("lockable")
            if door.is_locked:
                traits.append("locked")
            elif door.is_lockable and not door.is_locked:
                traits.append("unlocked")

            if traits:
                subj_t = cap_name if is_one_way else "It"
                self.lines.append(f"{subj_t} is {' and '.join(traits)}.")

            if door.matching_key:
                k_prop = door.matching_key in self.model.things and self.model.things[door.matching_key].is_proper_named
                self.lines.append(
                    f"The matching key of {door.name} is {_format_name(door.matching_key, is_proper=k_prop)}."
                )

            if door.description:
                desc = _safe_i7_string(door.description)
                self.lines.append(f'The description of {door.name} is "{desc}".')

            self.lines.append("")

    def _generate_things(self) -> None:
        # Topologically sort things so containers/holders are declared before contents
        ordered_things = {}
        visited = set()
        visiting = set()

        def visit(name: str) -> None:
            if name in visited or name in visiting:
                return
            visiting.add(name)
            if name in self.model.things:
                th = self.model.things[name]
                if th.location and th.location in self.model.things:
                    visit(th.location)
                if getattr(th, "part_of", None) and th.part_of in self.model.things:
                    visit(th.part_of)
                visited.add(name)
                ordered_things[name] = th
            visiting.remove(name)

        for name in list(self.model.things.keys()):
            visit(name)

        def is_person_kind(k: str) -> bool:
            if k in ("person", "man", "woman", "animal"):
                return True
            cur = k
            while cur:
                parent = next((p for kn, p in self.model.custom_kinds if kn.lower() == cur.lower()), None)
                if not parent:
                    break
                if parent.lower() in ("person", "man", "woman", "animal"):
                    return True
                cur = parent
            return False

        door_names = {d.lower() for d in self.model.doors}
        quips_lower = {q.lower() for q in self.model.custom_quips}
        for t_name, thing in ordered_things.items():
            if t_name.lower() in door_names or t_name.lower() in quips_lower or thing.name.lower() in quips_lower:
                continue
            cap_name = _format_name(t_name, is_proper=thing.is_proper_named, leading_the=True)

            is_held_by_person = False
            holder_phrase = ""
            if thing.location:
                if thing.location.lower() in ("player", "yourself"):
                    is_held_by_person = True
                    act = "worn by the player" if getattr(thing, "is_worn", False) else "carried by the player"
                    holder_phrase = f" {act}"
                elif thing.location in self.model.things and is_person_kind(self.model.things[thing.location].kind):
                    is_held_by_person = True
                    loc_th = self.model.things[thing.location]
                    holder = _format_name(thing.location, is_proper=loc_th.is_proper_named, leading_the=True)
                    act = f"worn by {holder}" if getattr(thing, "is_worn", False) else f"carried by {holder}"
                    holder_phrase = f" {act}"

            if is_held_by_person:
                loc_str = holder_phrase
            else:
                prep = "in"
                loc_obj = self.model.things.get(thing.location)
                if loc_obj:
                    loc_kind = loc_obj.kind.lower()
                    supporter_kinds = {"supporter"} | {kn.lower() for kn, pk in self.model.custom_kinds if pk.lower() == "supporter"}
                    if loc_kind in supporter_kinds:
                        prep = "on"
                    else:
                        prep = "in"
                else:
                    prep = "in"

                loc_prop = False
                if thing.location in self.model.rooms and self.model.rooms[thing.location].is_proper_named:
                    loc_prop = True
                elif thing.location in self.model.things and self.model.things[thing.location].is_proper_named:
                    loc_prop = True

                loc_name = thing.location
                if loc_name and loc_name.lower() in ("storage", "variable", "condition", "phrase", "action"):
                    loc_name = f"{loc_name}-obj"
                if loc_name and (loc_name.lower() == t_name.lower() or loc_name.lower() == thing.name.lower()):
                    loc_str = ""
                elif getattr(thing, "part_of", None):
                    p_prop = thing.part_of in self.model.things and self.model.things[thing.part_of].is_proper_named
                    loc_str = f" part of {_format_name(thing.part_of, is_proper=p_prop)}"
                else:
                    loc_str = f" {prep} {_format_name(loc_name, is_proper=loc_prop)}" if loc_name else ""

            # Reserved entity names that Inform 7 forbids as object identifiers
            if t_name.lower() in ("storage", "variable", "condition", "phrase", "action"):
                orig_raw_name = t_name
                t_name = f"{t_name}-obj"
                if not thing.printed_name:
                    thing.printed_name = orig_raw_name
                cap_name = _capitalize_name(t_name)

            # Check for noun / reserved word collisions
            RESERVED_COLLISION_WORDS = {
                "climbing", "climb", "taking", "take", "dropping", "drop",
                "looking", "look", "waiting", "wait", "listening", "listen",
                "touching", "touch", "open", "closed", "locked", "unlocked",
                "restart", "quit", "undo", "save", "restore", "score", "history",
                "map", "storage", "variable", "condition", "phrase", "action"
            }
            has_name_conflict = (
                t_name.lower() in RESERVED_COLLISION_WORDS or
                any(
                    r.lower() == t_name.lower() or
                    r.lower().startswith(t_name.lower() + " ") or
                    r.lower().endswith(" " + t_name.lower()) or
                    (" " + t_name.lower() + " ") in r.lower()
                    for r in self.model.rooms
                ) or
                any(
                    other_name.lower() != t_name.lower() and (
                        other_name.lower().startswith(t_name.lower() + " ") or
                        other_name.lower().endswith(" " + t_name.lower()) or
                        (" " + t_name.lower() + " ") in other_name.lower() or
                        t_name.lower().startswith(other_name.lower() + " ") or
                        t_name.lower().endswith(" " + other_name.lower()) or
                        (" " + other_name.lower() + " ") in t_name.lower()
                    )
                    for other_name in self.model.things
                )
            )

            # Kind declaration
            kind_names_lower = {k[0].lower() for k in self.model.custom_kinds}
            is_same_as_kind = t_name.lower() in kind_names_lower
            if is_same_as_kind:
                kind_str = t_name.lower()
                has_name_conflict = True
            elif thing.kind.lower() in kind_names_lower:
                kind_str = thing.kind.lower()
            else:
                kind_str = thing.kind if thing.kind != "thing" else "thing"

            if t_name.lower() in self.adj_kind_map:
                hyphen_id = self.adj_kind_map[t_name.lower()]
                article = "an" if kind_str[0].lower() in "aeiou" else "a"
                if loc_str:
                    line = f"The {hyphen_id} is {article} {kind_str}{loc_str}."
                else:
                    line = f"The {hyphen_id} is {article} {kind_str}."
                self.lines.append(line)
                self.lines.append(f'The printed name of the {hyphen_id} is "{t_name}".')
                self.lines.append(f'Understand "{t_name}" as the {hyphen_id}.')
                has_things = True
                continue

            ALL_KINDS = {"thing", "door", "container", "supporter", "room", "person", "man", "woman", "backdrop", "vehicle", "device"} | kind_names_lower
            if any(kn in t_name.lower() for kn in kind_names_lower) or (len(t_name.split()) > 1 and t_name.lower().split()[-1] in ALL_KINDS):
                has_name_conflict = True

            # Also check if words of t_name are a subset of words of any room (e.g. Icefinger Source vs Source of the Icefinger)
            t_words = set(t_name.lower().split())
            if any(len(t_words) > 1 and t_words.issubset(set(r.lower().split())) for r in self.model.rooms):
                has_name_conflict = True

            article = "an" if kind_str[0].lower() in "aeiou" else "a"
            Article = "An" if kind_str[0].lower() in "aeiou" else "A"
            _is_indist_inst = (
                kind_str.lower() in kind_names_lower
                and bool(loc_str)
                and (t_name.lower() == kind_str.lower() or bool(re.fullmatch(re.escape(kind_str.lower()) + r"-\d+", t_name.lower())))
                and not thing.description
                and not thing.initial_appearance
                and not thing.is_proper_named
                and not getattr(thing, "is_plural_named", False)
                and not getattr(thing, "is_ambiguously_plural", False)
                and not getattr(thing, "indefinite_article", "")
                and not getattr(thing, "printed_plural_name", "")
                and not getattr(thing, "kov_properties", {})
                and not thing.matching_key
                and sum(1 for _t2 in self.model.things.values() if _t2.kind.lower() == kind_str.lower()) >= 2
                and not any(t_name.lower() in (r.heading or "").lower() for r in self.model.rules)
            )
            if _is_indist_inst:
                self._indist_thing_names.add(t_name.lower())
                _loc_clean = loc_str.strip()
                line = f"{_loc_clean[0].upper() + _loc_clean[1:]} is {article} {kind_str}."
            elif is_same_as_kind or has_name_conflict:
                call_target = t_name if thing.is_proper_named or t_name.lower().startswith(("the ", "a ", "an ")) else f"the {t_name}"
                if loc_str:
                    line = f"{Article} {kind_str} called {call_target} is{loc_str}."
                else:
                    line = f"{Article} {kind_str} called {call_target} is {article} {kind_str}."
            elif kind_str == "thing" and not thing.is_enterable and not thing.is_fixed_in_place:
                if loc_str:
                    line = f"{cap_name} is{loc_str}."
                else:
                    line = f"{cap_name} is a thing."
            else:
                line = f"{cap_name} is {article} {kind_str}{loc_str}."

            # Qualities
            is_backdrop_k = kind_str.lower() == "backdrop" or any(kn.lower() == kind_str.lower() and pk.lower() == "backdrop" for kn, pk in self.model.custom_kinds)
            is_vehicle_k = kind_str.lower() == "vehicle" or any(kn.lower() == kind_str.lower() and pk.lower() == "vehicle" for kn, pk in self.model.custom_kinds)
            qualities = []
            if thing.is_enterable and not is_vehicle_k:
                qualities.append("enterable")
            if thing.is_fixed_in_place and not is_backdrop_k and not is_vehicle_k:
                qualities.append("fixed in place")
            if thing.is_scenery and not is_backdrop_k:
                qualities.append("scenery")
            if thing.is_undescribed:
                qualities.append("undescribed")
            if thing.is_lit:
                qualities.append("lit")
            if thing.is_edible:
                qualities.append("edible")
            if getattr(thing, "is_pushable_between_rooms", False):
                qualities.append("pushable between rooms")
            if getattr(thing, "is_switchable", False) and thing.kind != "device":
                qualities.append("switchable")
            if getattr(thing, "is_switched_on", False):
                qualities.append("switched on")
            if thing.is_wearable:
                qualities.append("wearable")

            backdrop_loc_line = ""
            if is_backdrop_k:
                if getattr(thing, "is_everywhere", False):
                    backdrop_loc_line = " It is everywhere."
                elif getattr(thing, "backdrop_region", ""):
                    reg_b = thing.backdrop_region
                    reg_b_decl = f"{reg_b}-region" if reg_b.lower() in ("great", "haunted", "stinky", "old", "enclosed", "main", "dark", "empty", "open", "closed") or reg_b.lower() in {rn.lower() for rn in self.model.rooms} else reg_b
                    backdrop_loc_line = f" It is in {reg_b_decl}."
                elif getattr(thing, "backdrop_rooms", []):
                    rm_strs = [
                        _format_name(rm, is_proper=(rm in self.model.rooms and self.model.rooms[rm].is_proper_named))
                        for rm in thing.backdrop_rooms
                    ]
                    if len(rm_strs) == 1:
                        joined_rms = rm_strs[0]
                    elif len(rm_strs) == 2:
                        joined_rms = f"{rm_strs[0]} and {rm_strs[1]}"
                    else:
                        joined_rms = ", ".join(rm_strs[:-1]) + f", and {rm_strs[-1]}"
                    backdrop_loc_line = f" It is in {joined_rms}."

            if thing.kind == "container" or (is_vehicle_k and (thing.is_transparent or thing.is_openable or not thing.is_open or thing.is_lockable)):
                if thing.is_transparent:
                    qualities.append("transparent")
                if thing.is_openable:
                    qualities.append("openable")
                    if thing.is_open:
                        qualities.append("open")
                    else:
                        qualities.append("closed")
                elif not thing.is_open and not thing.is_enterable:
                    qualities.append("closed")
                if thing.is_lockable:
                    qualities.append("lockable")
                    if thing.is_locked:
                        qualities.append("locked")
                    else:
                        qualities.append("unlocked")

            if getattr(thing, "is_plural_named", False):
                qualities.append("plural-named")
            if getattr(thing, "is_ambiguously_plural", False):
                qualities.append("ambiguously plural")
            if qualities:
                line += f" It is {' and '.join(qualities)}."
            if backdrop_loc_line:
                line += backdrop_loc_line

            # Custom conditions
            if thing.can_be_conditions:
                from uninform.extensions import extension_provided_either_or
                global_eops = {p.lower() for p in self.model.either_or_properties} | {
                    p.lower() for ps in getattr(self.model, "kind_either_or_properties", {}).values() for p in ps
                } | {
                    o.lower() for opps in getattr(self.model, "kind_either_or_opposites", {}).values() for o in opps.values()
                } | extension_provided_either_or(getattr(self.model, "included_extensions", []))
                subj_ref = _format_name(thing.name, is_proper=thing.is_proper_named, leading_the=True)
                for cond in thing.can_be_conditions:
                    is_set = thing.conditions_state.get(cond, False)
                    if cond.lower() not in global_eops:
                        line += f" {subj_ref} can be {cond}."
                        state_str = f"is {cond}" if is_set else f"is not {cond}"
                        line += f" {subj_ref} {state_str}."
                    elif is_set:
                        line += f" {subj_ref} is {cond}."

            self.lines.append(line)

            if thing.matching_key:
                k_th = self.model.things.get(thing.matching_key)
                k_prop = bool(k_th and k_th.is_proper_named)
                k_ref = _format_name(thing.matching_key, is_proper=k_prop)
                t_ref = _format_name(thing.name, is_proper=thing.is_proper_named)
                self.lines.append(f"The matching key of {t_ref} is {k_ref}.")

            clean_name = _format_name(thing.name, is_proper=thing.is_proper_named)
            if thing.description:
                desc = _safe_i7_string(thing.description)
                self.lines.append(f'The description of {clean_name} is "{desc}".')

            if thing.printed_name and thing.printed_name != thing.name and not _is_indist_inst:
                self.lines.append(f'The printed name of {clean_name} is "{thing.printed_name}".')

            if getattr(thing, "indefinite_article", ""):
                self.lines.append(f'The indefinite article of {clean_name} is "{_safe_i7_string(thing.indefinite_article)}".')

            if getattr(thing, "printed_plural_name", ""):
                self.lines.append(f'The printed plural name of {clean_name} is "{_safe_i7_string(thing.printed_plural_name)}".')

            if thing.initial_appearance:
                init = _safe_i7_string(thing.initial_appearance)
                self.lines.append(f'The initial appearance of {clean_name} is "{init}".')

            for prop_n, prop_v in sorted(getattr(thing, "kov_properties", {}).items()):
                self.lines.append(f"The {prop_n} of {clean_name} is {prop_v}.")

            self.lines.append("")

    def _generate_rules(self) -> None:
        setup_rules: List[Rule] = []
        action_rules: List[Rule] = []
        ending_rules: List[Rule] = []
        other_rules: List[Rule] = []

        for rule in self.model.rules:
            if not rule.heading or not rule.heading.strip():
                continue
            h_low = rule.heading.lower()
            if rule.end_story or any(k in h_low for k in ("after dying", "when play ends", "obituary")):
                ending_rules.append(rule)
            elif h_low.startswith("when play begins") or h_low.startswith("every turn") or " begins" in h_low or " ends" in h_low:
                setup_rules.append(rule)
            elif h_low.startswith(("before", "instead", "after", "check", "carry out", "report")) or rule.is_unlikely:
                action_rules.append(rule)
            else:
                other_rules.append(rule)

        buckets = [
            ("Story Setup", setup_rules),
            ("Action Interceptions", action_rules),
            ("Story Endings", ending_rules),
            ("General Rules", other_rules),
        ]
        active_buckets = [(title, r_list) for title, r_list in buckets if r_list]

        use_sections = self.include_headings and len(active_buckets) > 1 and len(self.model.rules) >= 3

        for title, r_list in active_buckets:
            if use_sections:
                self._emit_section(title)
            for rule in r_list:
                self._emit_single_rule(rule)

    def _resolve_rule_heading_entities(self, heading: str) -> str:
        """
        Generic token-similarity entity resolver.
        Resolves descriptive rule arguments (quips, topics, subjects)
        to their canonical object identifiers in the world model.
        """
        candidate_objects = [t for t in self.model.things.keys() if "-" in t] + [q for q in self.model.custom_quips if "-" in q]
        if not candidate_objects:
            return heading

        # 1. Exact hyphenated quip name replacement
        for q_name in sorted(candidate_objects, key=len, reverse=True):
            if "-" in q_name:
                spaced = q_name.replace("-", " ")
                if spaced.lower() in heading.lower() and not heading.lower().startswith(spaced.lower()):
                    heading = re.sub(rf"\b{re.escape(spaced)}\b", q_name, heading, flags=re.IGNORECASE)

        # 2. Argument clause pattern matching with fuzzy resolution
        patterns = [
            r"\b(quip-introducing\s+)([a-zA-Z0-9_\-'\s]+?)(?::|$|\bwhen\b|\bwhile\b)",
            r"(\bwhen\s+the\s+player\s+recollects\s+)([a-zA-Z0-9_\-'\s]+?)(?::|$|\bor\b|\band\b)",
            r"(\bwhen\s+the\s+player\s+knows\s+)([a-zA-Z0-9_\-'\s]+?)(?::|$|\bor\b|\band\b)",
            r"(\bwhen\s+the\s+current\s+quip\s+is\s+)([a-zA-Z0-9_\-'\s]+?)(?::|$|\bor\b|\band\b)",
            r"(\bDoes\s+the\s+player\s+mean\s+discussing\s+)([a-zA-Z0-9_\-'\s]+?)(?::|$|\.)",
            r"(\bInstead\s+of\s+[a-zA-Z0-9_\-'\s]+\s+discussing\s+)([a-zA-Z0-9_\-'\s]+?)(?::|$|\bwhen\b|\bwhile\b)",
        ]

        stopwords = {"a", "an", "the", "in", "on", "at", "to", "of", "by", "for", "with", "is", "her", "his", "he", "she", "it", "that", "this", "or", "and"}

        for pat in patterns:
            for m in re.finditer(pat, heading, re.IGNORECASE):
                prefix = m.group(1)
                raw_arg = m.group(2).strip()
                if raw_arg in candidate_objects or len(raw_arg.split()) < 2:
                    continue

                p_clean = raw_arg.lower().replace("-", " ")
                p_words = set(re.findall(r"[a-z0-9']+", p_clean))
                p_sig = p_words - stopwords or p_words

                best_cand = None
                best_score = 0.0
                runner_up = 0.0

                for cand in candidate_objects:
                    c_clean = cand.lower().replace("-", " ")
                    c_words = set(re.findall(r"[a-z0-9']+", c_clean))
                    c_sig = c_words - stopwords or c_words

                    shared_sig = p_sig & c_sig
                    if not shared_sig:
                        continue

                    shared_all = p_words & c_words
                    jaccard_sig = len(shared_sig) / max(len(p_sig | c_sig), 1)
                    jaccard_all = len(shared_all) / max(len(p_words | c_words), 1)
                    score = 0.6 * jaccard_sig + 0.4 * jaccard_all

                    if score > best_score:
                        runner_up = best_score
                        best_score = score
                        best_cand = cand
                    elif score > runner_up:
                        runner_up = score

                if best_cand and best_score >= 0.50 and (best_score - runner_up >= 0.10 or best_score >= 0.70):
                    heading = heading[:m.start()] + f"{prefix}{best_cand}" + heading[m.end():]

        # 3. Generic body part possession normalization:
        # e.g. "when the eyes is part of Snow White" -> "when Snow White's eyes is part of Snow White"
        m_part = re.search(r"\bwhen\s+the\s+([a-zA-Z0-9_\-]+)\s+is\s+part\s+of\s+([a-zA-Z0-9_\-\s]+?)(?::|$|\.|\bwhen\b|\bwhile\b)", heading, flags=re.IGNORECASE)
        if m_part:
            part_name = m_part.group(1).strip()
            owner_name = m_part.group(2).strip()
            poss_name = f"{owner_name}'s {part_name}"
            if any(poss_name.lower() == t.lower() for t in self.model.things):
                heading = heading[:m_part.start()] + f"when {poss_name} is part of {owner_name}" + heading[m_part.end():]

        return heading

    def _emit_single_rule(self, rule: Rule) -> None:
        heading = rule.heading
        for orig_t, hyphen_id in self.adj_kind_map.items():
            heading = re.sub(rf"\b(the\s+|a\s+|an\s+)?{re.escape(orig_t)}\b", f"the {hyphen_id}", heading, flags=re.IGNORECASE)

        # Normalize the <kind> (called <var>) -> a/an <kind> (called <var>)
        heading = re.sub(
            r"\bthe\s+([a-zA-Z0-9_\-]+)\s*\(\s*called\b",
            lambda m: ("an " if m.group(1).lower()[0] in "aeiou" else "a ") + m.group(1) + " ( called",
            heading
        )

        heading = re.sub(r"\bis in storage\b", "is off-stage", heading, flags=re.IGNORECASE)
        heading = re.sub(r"\bis not in storage\b", "is not off-stage", heading, flags=re.IGNORECASE)
        heading = re.sub(r"\bare active\b", "is active", heading, flags=re.IGNORECASE)
        heading = re.sub(r"\bwhen\s+illuminated(?:\s+more\s+than\s+once)?\b", "when the noun is lit", heading, flags=re.IGNORECASE)
        heading = re.sub(r"\bwhich\s+supports\s+([a-zA-Z0-9_\-\'\s]+?)\s+when\b", r"when \1 is on the noun and", heading, flags=re.IGNORECASE)
        heading = re.sub(r"\bwhich\s+supports\s+([a-zA-Z0-9_\-\'\s]+)", r"when \1 is on the noun", heading, flags=re.IGNORECASE)

        # Normalize in <Room> to in the <Room>
        for r_name in self.model.rooms:
            if len(r_name) >= 4 and f" in {r_name}" in heading:
                heading = heading.replace(f" in {r_name}", f" in the {r_name}")
            if len(r_name) >= 4 and f" in the the {r_name}" in heading:
                heading = heading.replace(f" in the the {r_name}", f" in the {r_name}")

        # Normalize smelling/listening in room
        m_smell = re.match(r"^(Instead of|Before|After|Check|Carry out|Report)\s+(smelling|listening to)\s+(?:the\s+)?([a-zA-Z0-9_\-\'\s]+)", heading, re.IGNORECASE)
        if m_smell:
            target_obj = m_smell.group(3).strip()
            matched_rm = None
            for r in self.model.rooms:
                if target_obj.lower() == r.lower() or target_obj.lower() == f"{r.lower()} room" or target_obj.lower().startswith(r.lower() + " ") or r.lower().startswith(target_obj.lower() + " "):
                    matched_rm = r
                    break
            if matched_rm:
                heading = f"{m_smell.group(1)} {m_smell.group(2).split()[0]} in the {matched_rm}" + heading[m_smell.end():]

        # In Inform 7, rules on actor kinds require 'trying': e.g. Instead of an animal barking -> Instead of an animal trying barking
        all_actor_kinds = {k[0].lower() for k in self.model.custom_kinds} | {"animal", "person", "actor", "man", "woman"}
        m_actor_kind = re.match(r"^(Instead of|Before|After|Check|Carry out|Report)\s+(an?\s+([a-zA-Z0-9_\-]+))\s+([a-zA-Z0-9_\-]+ing\b)", heading)
        if m_actor_kind and m_actor_kind.group(3).lower() in all_actor_kinds:
            heading = f"{m_actor_kind.group(1)} {m_actor_kind.group(2)} trying {m_actor_kind.group(4)}" + heading[m_actor_kind.end():]

        heading = self._resolve_rule_heading_entities(heading)
        heading = re.sub(r"\bwhen\s+parser\s+error\s+is\s+([a-zA-Z0-9_\-\'\s]+)\b", r"when the latest parser error is the \1 error", heading, flags=re.IGNORECASE)
        if heading.lower().endswith(" reaction rule") and not heading.lower().startswith("this is "):
            heading = f"This is the {heading}"
        elif heading.lower().startswith("last ") and heading.lower().endswith(" rule"):
            heading = f"The {heading}"

        if rule.is_unlikely:
            self.lines.append(f"{heading}: it is very unlikely.")
        elif rule.multiline_body:
            self.lines.append(f"{heading}:")
            saying = rule.end_story_saying
            fin = " finally" if getattr(rule, "end_story_finally", False) else ""
            for i, line in enumerate(rule.multiline_body):
                line = re.sub(r"\n{2,}", "[paragraph break]", line.replace("\r\n", "\n").replace("\r", "\n"))
                if rule.end_story and i == len(rule.multiline_body) - 1 and not any("end the story" in l for l in rule.multiline_body):
                    l_clean = line.rstrip(";.")
                    self.lines.append(f"\t{l_clean};")
                    if saying:
                        self.lines.append(f'\tend the story{fin} saying "{saying}".')
                    else:
                        self.lines.append(f'\tend the story.')
                else:
                    self.lines.append(f"\t{line}")
        elif rule.end_story:
            saying = rule.end_story_saying
            fin = " finally" if getattr(rule, "end_story_finally", False) else ""
            if rule.body_text and saying:
                desc = _safe_i7_string(rule.body_text)
                self.lines.append(f"{heading}:")
                self.lines.append(f'\tsay "{desc}";')
                self.lines.append(f'\tend the story{fin} saying "{saying}".')
            elif saying:
                self.lines.append(f'{heading}: end the story{fin} saying "{saying}".')
            elif rule.body_text:
                desc = _safe_i7_string(rule.body_text)
                self.lines.append(f'{heading}: end the story{fin} saying "{desc}".')
            else:
                self.lines.append(f'{heading}: end the story.')
        elif rule.body_text or rule.code_actions:
            instead_str = " instead" if getattr(rule, "say_instead", False) else ""
            if heading.startswith(("Before", "Instead", "After")) and not rule.code_actions and rule.body_text:
                desc = _safe_i7_string(rule.body_text)
                if instead_str:
                    self.lines.append(f'{heading}: say "{desc}"{instead_str}.')
                else:
                    self.lines.append(f'{heading}, say "{desc}".')
            else:
                self.lines.append(f"{heading}:")
                if rule.body_text:
                    desc = _safe_i7_string(rule.body_text)
                    term = ";" if rule.code_actions else f"{instead_str}."
                    self.lines.append(f'\tsay "{desc}"{term}')
                for i, action in enumerate(rule.code_actions):
                    for orig_t, hyphen_id in self.adj_kind_map.items():
                        action = re.sub(rf"\b(the\s+|a\s+|an\s+)?{re.escape(orig_t)}\b", f"the {hyphen_id}", action, flags=re.IGNORECASE)
                    term = "." if i == len(rule.code_actions) - 1 else ";"
                    act = action.rstrip(";.")
                    self.lines.append(f"\t{act}{term}")
        else:
            self.lines.append(f"{heading}: do nothing.")
        self.lines.append("")

    def _generate_understand(self) -> None:
        RESERVED_I7_COMMANDS = {
            "rules", "actions", "scenes", "test", "purloin", "abstract", "tree", "scope", "showme", "trace"
        }
        SYSTEM_VERB_TARGETS = {
            "pronouns", "notifyon", "notifyoff", "scripton", "scriptoff",
            "objects", "places", "score", "version", "restart", "restore", "save", "quit"
        } | RESERVED_I7_COMMANDS
        action_arities = {act.lower(): arity for act, arity in self.model.custom_actions}
        for u in self.model.understand_directives:
            if u.target.lower() in SYSTEM_VERB_TARGETS or u.target.lower() in self._indist_thing_names:
                continue
            valid_patterns = [
                p for p in u.patterns
                if "no.verb" not in p.lower()
                and (p.strip().lower().split()[0] if p.strip() else "") not in RESERVED_I7_COMMANDS
            ]
            if not valid_patterns:
                continue
            target_name = u.target
            target_low = target_name.lower()
            if target_low in ("n", "s", "e", "w", "ne", "nw", "se", "sw", "u", "d", "in", "out",
                              "north", "south", "east", "west", "northeast", "northwest",
                              "southeast", "southwest", "up", "down", "inside", "outside",
                              "storage", "stinky", "old", "main", "enclosed"):
                continue
            from uninform.model import STANDARD_ACTIONS
            std_actions_lower = {sa.lower() for sa in STANDARD_ACTIONS}
            if target_low not in action_arities and target_low not in std_actions_lower:
                prefix_matches = [act for act in action_arities if act.startswith(target_low + " ")]
                if prefix_matches:
                    target_name = prefix_matches[0]
                    target_low = target_name.lower()

            is_mistake = target_low.startswith("a mistake (")
            is_action = target_low in action_arities or target_low in std_actions_lower
            is_object = any(target_low == t.lower() for t in self.model.things) or any(target_low == r.lower() for r in self.model.rooms) or any(target_low == q.lower() for q in self.model.custom_quips)
            if not is_action and not is_object and not is_mistake:
                continue
            if is_mistake:
                patterns_str = " or ".join(f'"{p}"' for p in valid_patterns)
                cond_str = f" {u.condition}" if u.condition else ""
                self.lines.append(f"Understand {patterns_str} as {target_name}{cond_str}.")
                continue
            if not is_action and is_object:
                valid_patterns = [p for p in valid_patterns if "[" not in p]
                if not valid_patterns:
                    continue
            if target_name.lower() == "reading" and "reading" not in action_arities:
                target_name = "examining"
            elif target_name.lower() == "remove":
                target_name = "removing it from"
            target_arity = action_arities.get(target_name.lower(), "")
            refined_patterns = []
            for p in valid_patterns:
                if target_arity == "nothing":
                    if "[" in p:
                        continue
                    refined_patterns.append(p)
                elif " and " in target_arity:
                    parts = target_arity.split(" and ")
                    first_k = parts[0].replace("one ", "").strip()
                    if "[" not in p:
                        continue
                    if first_k in ("topic", "text"):
                        p = p.replace("[something]", "[text]", 1)
                    elif first_k not in ("thing",):
                        p = p.replace("[something]", f"[{first_k}]", 1)
                    refined_patterns.append(p)
                elif target_arity == "one topic":
                    if "[" not in p:
                        continue
                    refined_patterns.append(p.replace("[something]", "[text]"))
                else:
                    has_missing_noun_rule = any(
                        ("supplying a missing noun" in r.heading.lower() or "supplying a missing second noun" in r.heading.lower())
                        and (target_name.lower() in r.heading.lower() or "while " not in r.heading.lower())
                        for r in self.model.rules
                    )
                    if target_arity != "" and "[" not in p and not has_missing_noun_rule:
                        continue
                    refined_patterns.append(p)
            if not refined_patterns:
                continue
            patterns_str = " or ".join(f'"{p}"' for p in refined_patterns)
            raw_c = u.condition or ""
            if raw_c.startswith("(when ") and raw_c.endswith(")"):
                raw_c = raw_c[1:-1]
            cond_str = f" {raw_c}" if raw_c else ""
            self.lines.append(f"Understand {patterns_str} as {target_name}{cond_str}.")
        if self.model.understand_directives:
            self.lines.append("")

    def _generate_tables(self) -> None:
        for tab in self.model.tables:
            self.lines.append(tab.name)
            col_headers = []
            for col in tab.columns:
                if col.col_type == "topic" and "topic" not in col_headers:
                    col_headers.append("topic")
                else:
                    col_headers.append(f"{col.name} ({col.col_type})")
            self.lines.append("\t".join(col_headers))
            num_rows = max((len(col.values) for col in tab.columns), default=0)
            for r in range(num_rows):
                row_items = []
                for col in tab.columns:
                    val = col.values[r] if r < len(col.values) else "--"
                    if len(val) >= 2 and val.startswith('"') and val.endswith('"'):
                        val = f'"{_safe_i7_string(val[1:-1])}"'
                    row_items.append(val)
                self.lines.append("\t".join(row_items))
            self.lines.append("")


def decompile_to_source(model: WorldModel, include_headings: bool = True) -> str:
    """Generate Inform 7 source code string from a WorldModel."""
    generator = Inform7CodeGenerator(model, include_headings=include_headings)
    src = generator.generate()
    # Normalize any residual internal I6 system object refs or C-style `not (...)` outside quotes
    out_lines = []
    for ln in src.splitlines():
        if '"' not in ln:
            ln = re.sub(r"\bthe \([A-Za-z0-9_ ]+\)", "the story", ln)
            ln = re.sub(r"^(\s*(?:if|while)\s+)not \(([^)]+)\):$", r"\1\2 is false:", ln)
        out_lines.append(ln)
    return "\n".join(out_lines) + "\n"
