"""Standard Inform 7 extension detection and boilerplate filtering.

Detects widely used built-in Inform 7 extensions (Emily Short, Eric Eve,
Graham Nelson) from compiled binary signatures, records `Include ...`
directives on the WorldModel, and strips extension-owned boilerplate
(kinds, properties, relations, actions, rules, grammar, and tables) so
only the story author's own code is emitted.
"""

from dataclasses import dataclass, field
import re
from typing import Any, List, Optional, Set, Tuple

from uninform.model import WorldModel


@dataclass(frozen=True)
class ExtensionSpec:
    """Signature and boilerplate specification for a standard Inform 7 extension."""

    include_name: str
    implies: Tuple[str, ...] = ()
    kinds: Tuple[str, ...] = ()
    kind_plurals: Tuple[str, ...] = ()
    thing_either_or: Tuple[str, ...] = ()
    kind_either_or: Tuple[Tuple[str, str], ...] = ()
    kovs: Tuple[str, ...] = ()
    relations: Tuple[str, ...] = ()
    actions: Tuple[str, ...] = ()
    tables: Tuple[str, ...] = ()
    grammar_actions: Tuple[str, ...] = ()
    grammar_patterns: Tuple[str, ...] = ()
    rule_heading_prefixes: Tuple[str, ...] = ()


STANDARD_EXTENSIONS: Tuple[ExtensionSpec, ...] = (
    ExtensionSpec(
        include_name="Epistemology by Eric Eve",
        kinds=("subject",),
        kind_plurals=("subject",),
        thing_either_or=("seen", "unseen", "familiar", "unfamiliar"),
        actions=("requesting epistemic status of", "requesting epistemic sta"),
        grammar_actions=("requesting epistemic status of", "requesting epistemic sta"),
        grammar_patterns=('"epistat [any thing]"',),
        rule_heading_prefixes=(
            "check requesting epistemic status",
            "carry out requesting epistemic status",
            "report requesting epistemic status",
        ),
    ),
    ExtensionSpec(
        include_name="Locksmith by Emily Short",
        kinds=("passkey", "keychain"),
        kind_plurals=("passkey", "keychain"),
        kind_either_or=(("passkey", "identified"), ("passkey", "unidentified")),
        relations=("unbolting",),
        actions=("unlocking keylessly", "locking keylessly", "universal unlocking"),
        grammar_actions=("unlocking keylessly", "locking keylessly", "universal unlocking"),
        grammar_patterns=(
            '"unlockall"',
            '"open [something] with [something]"',
            '"open [things] with [something]"',
        ),
        rule_heading_prefixes=(
            "check locking it with",
            "check unlocking it with",
            "check unlocking keylessly",
            "carry out unlocking keylessly",
            "check locking keylessly",
            "carry out locking keylessly",
            "carry out universal unlocking",
        ),
    ),
    ExtensionSpec(
        include_name="Rideable Vehicles by Graham Nelson",
        kinds=("rideable vehicle", "rideable animal"),
        kind_plurals=("rideable vehicle", "rideable animal"),
        actions=("mounting", "dismounting"),
        grammar_actions=("mounting", "dismounting"),
        grammar_patterns=(
            '"ride [something]"',
            '"mount [something]"',
            '"dismount"',
        ),
        rule_heading_prefixes=(
            "before an actor entering a rideable animal",
            "before an actor trying entering a rideable animal",
            "before an actor entering a rideable vehicle",
            "before an actor trying entering a rideable vehicle",
            "before an actor getting off a rideable animal",
            "before an actor trying getting off a rideable animal",
            "before an actor getting off a rideable vehicle",
            "before an actor trying getting off a rideable vehicle",
            "before asking a rideable animal",
            "check mounting",
            "carry out mounting",
            "report mounting",
            "check dismounting",
            "carry out dismounting",
            "report dismounting",
        ),
    ),
    ExtensionSpec(
        include_name="Basic Help Menu by Emily Short",
        implies=("Menus by Emily Short", "Basic Screen Effects by Emily Short"),
        kovs=("verbosity",),
        actions=("asking for help",),
        tables=(
            "table of basic help options",
            "table of instruction options",
            "table of stuckness advice",
            "table of if elements",
            "table of setting options",
        ),
        grammar_actions=("asking for help",),
        rule_heading_prefixes=(
            "carry out asking for help",
            "check asking for help",
            "report asking for help",
        ),
    ),
    ExtensionSpec(
        include_name="Menus by Emily Short",
        implies=("Basic Screen Effects by Emily Short",),
        tables=(
            "table of sample options",
            "table of menu commands",
            "table of shallow menu status",
            "table of deep menu status",
            "table of sample hints",
        ),
    ),
    ExtensionSpec(
        include_name="Basic Screen Effects by Emily Short",
        tables=("table of ordinary status",),
    ),
    ExtensionSpec(
        include_name="Complex Listing by Emily Short",
        kovs=("articulation style", "list style"),
        tables=("table of scored listing", "table of list style assignments"),
    ),
    ExtensionSpec(
        include_name="Inanimate Listeners by Emily Short",
        thing_either_or=("addressable",),
    ),
    ExtensionSpec(
        include_name="Punctuation Removal by Emily Short",
    ),
    ExtensionSpec(
        include_name="Skeleton Keys by Emily Short",
        relations=("lock-fitting",),
    ),
    ExtensionSpec(
        include_name="Glulx Entry Points by Emily Short",
        kovs=("g-event",),
    ),
    ExtensionSpec(
        include_name="Glulx Text Effects by Emily Short",
        kovs=("glulx text style", "text justification", "font weight"),
        tables=("table of user styles",),
    ),
)

_SPEC_BY_NAME = {spec.include_name: spec for spec in STANDARD_EXTENSIONS}


def detect_standard_extensions(model: WorldModel, story: Optional[Any] = None) -> List[str]:
    """Detect which standard Inform 7 extensions were compiled into the story."""
    kind_names = {k.lower() for k, _ in model.custom_kinds}
    action_names = {a.lower() for a, _ in model.custom_actions} | {
        a.lower() for a in model.out_of_world_actions
    }
    table_names = {t.name.lower() for t in model.tables}
    rel_names = {r[0].lower() for r in model.custom_relations}
    kov_names = {k.lower() for k in model.kinds_of_value}
    eo_names = {p.lower() for p in model.either_or_properties}
    grammar_blob = "\n".join(
        f'"{pat}" as {u.target}'
        for u in model.understand_directives
        for pat in (u.patterns or [])
    ).lower()
    rule_headings = {r.heading.lower() for r in model.rules if r.heading}
    story_rule_names = set()
    if story is not None:
        story_rule_names = {k.lower() for k in getattr(story, "rule_routines", {}).keys()}

    detected: List[str] = []

    # 1. Epistemology by Eric Eve
    if (
        "subject" in kind_names
        and (
            {"seen", "familiar"} <= eo_names
            or any("epistemic" in a for a in action_names)
            or '"epistat ' in grammar_blob
        )
    ):
        detected.append("Epistemology by Eric Eve")

    # 2. Locksmith by Emily Short
    if (
        ({"passkey", "keychain"} <= kind_names)
        or ("unlocking keylessly" in action_names and "locking keylessly" in action_names)
        or ("unbolting" in rel_names and "passkey" in kind_names)
    ):
        detected.append("Locksmith by Emily Short")

    # 3. Rideable Vehicles by Graham Nelson
    if (
        ({"rideable vehicle", "rideable animal"} & kind_names)
        and ({"mounting", "dismounting"} & action_names)
    ):
        detected.append("Rideable Vehicles by Graham Nelson")

    # 4. Basic Help Menu by Emily Short
    if (
        "table of basic help options" in table_names
        or ("asking for help" in action_names and "table of instruction options" in table_names)
    ):
        detected.append("Basic Help Menu by Emily Short")

    # 5. Menus by Emily Short (only if not already implied by Basic Help Menu)
    if "Basic Help Menu by Emily Short" not in detected and (
        "table of menu commands" in table_names
        or ({"table of sample options", "table of sample hints"} <= table_names)
    ):
        detected.append("Menus by Emily Short")

    # 6. Basic Screen Effects by Emily Short (table signature; phrase usage handled in codegen too)
    if (
        "Basic Help Menu by Emily Short" not in detected
        and "Menus by Emily Short" not in detected
        and "table of ordinary status" in table_names
    ):
        detected.append("Basic Screen Effects by Emily Short")

    # 7. Complex Listing by Emily Short
    if (
        "table of scored listing" in table_names
        or {"articulation style", "list style"} <= kov_names
    ):
        detected.append("Complex Listing by Emily Short")

    # 8. Inanimate Listeners by Emily Short
    if "addressable" in eo_names:
        detected.append("Inanimate Listeners by Emily Short")

    # 9. Punctuation Removal by Emily Short
    if any("removing stray punctuation" in rh or "punctuation removal" in rh for rh in (rule_headings | story_rule_names)):
        detected.append("Punctuation Removal by Emily Short")

    # 10. Skeleton Keys by Emily Short
    if "lock-fitting" in rel_names:
        detected.append("Skeleton Keys by Emily Short")

    # 11. Glulx Entry Points by Emily Short
    if "g-event" in kov_names:
        detected.append("Glulx Entry Points by Emily Short")

    # 12. Glulx Text Effects by Emily Short
    if (
        "table of user styles" in table_names
        or {"glulx text style", "text justification"} <= kov_names
    ):
        detected.append("Glulx Text Effects by Emily Short")

    return detected


def detect_and_filter_extensions(model: WorldModel, story: Optional[Any] = None) -> List[str]:
    """Detect standard Inform 7 extensions, record them on model, and strip their boilerplate."""
    detected = detect_standard_extensions(model, story=story)
    if not detected:
        return []

    for ext in detected:
        if ext not in model.included_extensions:
            model.included_extensions.append(ext)

    # Expand transitive implications for boilerplate stripping
    active_names: Set[str] = set(detected)
    queue = list(detected)
    while queue:
        cur = queue.pop()
        spec = _SPEC_BY_NAME.get(cur)
        if spec:
            for imp in spec.implies:
                if imp not in active_names:
                    active_names.add(imp)
                    queue.append(imp)

    active_specs = [_SPEC_BY_NAME[n] for n in active_names if n in _SPEC_BY_NAME]

    strip_kinds: Set[str] = set()
    strip_kind_plurals: Set[str] = set()
    strip_thing_eo: Set[str] = set()
    strip_kind_eo: Set[Tuple[str, str]] = set()
    strip_kovs: Set[str] = set()
    strip_rels: Set[str] = set()
    strip_actions: Set[str] = set()
    strip_tables: Set[str] = set()
    strip_gram_actions: Set[str] = set()
    strip_gram_patterns: Set[str] = set()
    strip_rule_prefixes: List[str] = []

    for spec in active_specs:
        strip_kinds.update(spec.kinds)
        strip_kind_plurals.update(spec.kind_plurals)
        strip_thing_eo.update(spec.thing_either_or)
        strip_kind_eo.update(spec.kind_either_or)
        strip_kovs.update(spec.kovs)
        strip_rels.update(spec.relations)
        strip_actions.update(spec.actions)
        strip_tables.update(spec.tables)
        strip_gram_actions.update(spec.grammar_actions)
        strip_gram_patterns.update(spec.grammar_patterns)
        strip_rule_prefixes.extend(spec.rule_heading_prefixes)

    # 1. Strip extension-owned kinds and printed plurals
    model.custom_kinds = [
        (k, p) for k, p in model.custom_kinds if k.lower() not in strip_kinds
    ]
    for k_rm in list(model.kind_printed_plural_names.keys()):
        if k_rm.lower() in strip_kind_plurals:
            del model.kind_printed_plural_names[k_rm]

    # 2. Strip extension-owned either-or properties
    model.either_or_properties = [
        p for p in model.either_or_properties if p.lower() not in strip_thing_eo
    ]

    for k_eo in list(model.kind_either_or_properties.keys()):
        rem = [
            p for p in model.kind_either_or_properties[k_eo]
            if (k_eo.lower(), p.lower()) not in strip_kind_eo
        ]
        if rem:
            model.kind_either_or_properties[k_eo] = rem
        else:
            del model.kind_either_or_properties[k_eo]
    for k_eo in list(model.kind_either_or_opposites.keys()):
        rem_opp = {
            p: opp for p, opp in model.kind_either_or_opposites[k_eo].items()
            if (k_eo.lower(), p.lower()) not in strip_kind_eo
        }
        if rem_opp:
            model.kind_either_or_opposites[k_eo] = rem_opp
        else:
            del model.kind_either_or_opposites[k_eo]

    # 3. Strip extension-owned KOVs and relations
    for k_rm in list(model.kinds_of_value.keys()):
        if k_rm.lower() in strip_kovs:
            del model.kinds_of_value[k_rm]
    model.custom_relations = [
        r for r in model.custom_relations if r[0].lower() not in strip_rels
    ]

    # 4. Strip extension-owned actions
    model.custom_actions = [
        (a, s) for a, s in model.custom_actions if a.lower() not in strip_actions
    ]
    model.out_of_world_actions = [
        a for a in model.out_of_world_actions if a.lower() not in strip_actions
    ]

    # 5. Strip extension-owned tables
    model.tables = [
        t for t in model.tables if t.name.lower() not in strip_tables
    ]

    # 6. Strip extension-owned grammar directives
    strip_gram_pats_bare = {p.strip('"').lower() for p in strip_gram_patterns}
    new_understand = []
    for u in model.understand_directives:
        tgt_l = (u.target or "").lower().strip()
        pats_l = [p.lower().strip() for p in (u.patterns or [])]
        if tgt_l in strip_gram_actions:
            continue
        if pats_l and all(p in strip_gram_pats_bare for p in pats_l):
            continue
        # Rideable Vehicles injects Understand "rideable" as <thing> via kind plural/name
        if "Rideable Vehicles by Graham Nelson" in active_names and pats_l == ["rideable"]:
            continue
        # Locksmith overrides open [something] / open [something] with [something]
        if "Locksmith by Emily Short" in active_names and (
            (tgt_l == "opening" and set(pats_l) <= {"open [something]", "uncover [something]"})
            or (tgt_l == "unlocking" and set(pats_l) <= {"open [things] with [something]", "open [something] with [something]"})
        ):
            continue
        new_understand.append(u)
    model.understand_directives = new_understand

    # 7. Strip extension-owned boilerplate rules
    new_rules = []
    for r in model.rules:
        full_head = (r.heading or "").lower().strip().rstrip(":")
        if any(full_head.startswith(pref) for pref in strip_rule_prefixes):
            continue
        # Rideable Vehicles' exiting rule checks rideable animal / rideable vehicle
        if "Rideable Vehicles by Graham Nelson" in active_names and full_head in ("before an actor exiting", "before an actor trying exiting"):
            body_l = " ".join(list(r.code_actions) + list(r.multiline_body or [])).lower()
            if "rideable" in body_l or "dismounting" in body_l or "action_" in body_l:
                continue
        new_rules.append(r)
    model.rules = new_rules

    # 8. Prune synthetic action_<N> declarations that are no longer referenced by any remaining rule
    remaining_rule_text = "\n".join(
        " ".join([r.heading or ""] + list(r.code_actions) + list(r.multiline_body or []))
        for r in model.rules
    ).lower()
    model.custom_actions = [
        (a, s) for a, s in model.custom_actions
        if not (re.match(r"^action_\d+$", a.lower()) and a.lower() not in remaining_rule_text)
    ]

    return detected


def extension_provided_either_or(included_extensions: List[str]) -> Set[str]:
    """Return the set of either-or property names already defined by included standard extensions."""
    props: Set[str] = set()
    for ext in included_extensions:
        spec = _SPEC_BY_NAME.get(ext)
        if spec:
            props.update(p.lower() for p in spec.thing_either_or)
            props.update(p.lower() for _, p in spec.kind_either_or)
    return props
