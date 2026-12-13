"""
Domain models for decompiled Inform 7 interactive fiction stories.
"""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple


STANDARD_ACTIONS = {
    "taking", "take", "taking inventory", "removing", "remove", "removing it from",
    "dropping", "drop", "putting", "put", "putting it on",
    "inserting", "insert", "inserting it into", "eating", "eat",
    "drinking", "drink", "entering", "enter", "exiting", "exit",
    "getting", "get", "getting off", "looking", "look", "looking under",
    "examining", "examine", "searching", "search", "consulting", "consult",
    "consulting it about", "opening", "open", "closing", "close",
    "locking", "lock", "locking it with", "unlocking", "unlock", "unlocking it with",
    "switching", "switch", "switching on", "switching off", "wearing", "wear",
    "taking off", "giving", "give", "giving it to", "showing", "show", "showing it to",
    "waking", "wake", "waking up", "kissing", "kiss", "touching", "touch",
    "waving", "wave", "waving hands", "pulling", "pull", "pushing", "push",
    "pushing it to", "turning", "turn", "squeezing", "squeeze",
    "saying", "say", "saying yes", "saying no", "saying sorry",
    "burning", "burn", "sleeping", "sleep", "attacking", "attack",
    "jumping", "jump", "climbing", "climb", "tying", "tie", "tying it to",
    "waiting", "wait", "answering", "answer", "answering it that",
    "telling", "tell", "telling it about", "asking", "ask", "asking it about", "asking it for",
    "listening", "listen", "listening to", "tasting", "taste", "smelling", "smell",
    "going", "go", "printing", "deciding", "quipping", "thinking", "think",
    "cutting", "cut", "swinging", "swing", "rubbing", "rub",
    "setting it to", "buying", "buy", "throwing it at",
    "switching it on", "switching it off", "asking it to", "saying it to",
    "singing", "sing", "swearing obscenely", "swearing mildly"
}


@dataclass
class StoryMetadata:
    title: str = "Untitled"
    author: str = "Anonymous"
    headline: str = ""
    ifid: str = ""
    first_published: str = ""
    genre: str = ""
    description: str = ""
    release_number: Optional[int] = None
    compiler: str = ""
    vm_format: str = ""
    vm_version: str = ""
    inform6_version: str = ""
    inform7_version: str = ""
    library_version: str = ""
    compiler_warning: str = ""


@dataclass
class Direction:
    name: str
    opposite: Optional[str] = None
    aliases: List[str] = field(default_factory=list)


@dataclass
class UnderstandDirective:
    patterns: List[str] = field(default_factory=list)  # e.g. ["ah", "say ah"]
    target: str = ""  # e.g. "saying yes"
    condition: Optional[str] = None  # e.g. "when location is Exam Room"


@dataclass
class Thing:
    name: str
    kind: str = "thing"  # thing, container, supporter, person, backdrop, device, vehicle
    location: str = ""  # Parent room or container name
    description: str = ""
    initial_appearance: str = ""
    is_proper_named: bool = False
    is_enterable: bool = False
    is_fixed_in_place: bool = False
    is_open: bool = False
    is_openable: bool = False
    is_locked: bool = False
    is_lockable: bool = False
    is_lit: bool = False
    is_scenery: bool = False
    is_transparent: bool = False
    is_undescribed: bool = False
    is_wearable: bool = False
    is_worn: bool = False
    is_edible: bool = False
    is_switchable: bool = False
    is_switched_on: bool = False
    is_pushable_between_rooms: bool = False
    can_be_conditions: List[str] = field(default_factory=list)  # e.g. ["befriended"]
    conditions_state: Dict[str, bool] = field(default_factory=dict)  # {"befriended": False}
    matching_key: Optional[str] = None
    contents: List["Thing"] = field(default_factory=list)
    printed_name: str = ""
    dict_words: List[str] = field(default_factory=list)
    kov_properties: Dict[str, str] = field(default_factory=dict)  # prop_name -> formatted value (e.g. "cobalt", "15 kg")
    backdrop_rooms: List[str] = field(default_factory=list)
    backdrop_region: str = ""
    is_everywhere: bool = False
    is_plural_named: bool = False
    is_ambiguously_plural: bool = False
    indefinite_article: str = ""
    printed_plural_name: str = ""


@dataclass
class Door:
    name: str
    room_a: str = ""
    dir_from_a: str = ""
    room_b: str = ""
    dir_from_b: str = ""
    is_proper_named: bool = False
    is_open: bool = False
    is_openable: bool = True
    is_locked: bool = False
    is_lockable: bool = False
    matching_key: Optional[str] = None
    description: str = ""


@dataclass
class Room:
    name: str
    description: str = ""
    kind: str = "room"
    is_proper_named: bool = False
    exits: Dict[str, str] = field(default_factory=dict)  # direction -> target room/door name
    things: List[Thing] = field(default_factory=list)
    can_be_conditions: List[str] = field(default_factory=list)
    conditions_state: Dict[str, bool] = field(default_factory=dict)
    printed_name: str = ""
    dict_words: List[str] = field(default_factory=list)
    kov_properties: Dict[str, str] = field(default_factory=dict)  # prop_name -> formatted value (e.g. "cobalt", "15 kg")
    backdrop_rooms: List[str] = field(default_factory=list)
    backdrop_region: str = ""
    is_everywhere: bool = False
    region: str = ""
    is_dark: bool = False


@dataclass
class Player:
    start_location: str = ""  # room or container name
    inventory: List[Thing] = field(default_factory=list)
    carrying_capacity: Optional[int] = None


@dataclass
class TableColumn:
    name: str
    col_type: str = "text"  # text, number, thing, etc.
    values: List[str] = field(default_factory=list)


@dataclass
class Table:
    name: str  # e.g. "Table of Daily Specials"
    columns: List[TableColumn] = field(default_factory=list)
    ram_address: Optional[int] = None


@dataclass
class CustomSayPhrase:
    name: str  # e.g. "random-awwkwardness"
    table_name: str  # e.g. "Table of Awwkwardness"
    column_name: str  # e.g. "awwkwardness_c1"
    routine_addr: int = 0


@dataclass
class Rule:
    heading: str
    rule_type: str = "Instead"  # Instead, After, Before, Check, Carry out, Report, Every turn, Does the player mean
    body_text: Optional[str] = None  # text printed by say
    code_actions: List[str] = field(default_factory=list)  # e.g. "move player to Engineering North"
    end_story: bool = False  # e.g. "end the story saying ..."
    end_story_saying: Optional[str] = None  # specific ending text
    end_story_finally: bool = False  # "end the story finally saying ..."
    is_unlikely: bool = False  # e.g. "it is very unlikely."
    say_instead: bool = False  # e.g. "say ... instead."
    multiline_body: Optional[List[str]] = None  # Full formatted block lines if complex


@dataclass
class WorldModel:
    metadata: StoryMetadata = field(default_factory=StoryMetadata)
    directions: Dict[str, Direction] = field(default_factory=dict)
    rooms: Dict[str, Room] = field(default_factory=dict)
    doors: Dict[str, Door] = field(default_factory=dict)
    things: Dict[str, Thing] = field(default_factory=dict)
    player: Player = field(default_factory=Player)
    rules: List[Rule] = field(default_factory=list)
    understand_directives: List[UnderstandDirective] = field(default_factory=list)
    custom_kinds: List[Tuple[str, str]] = field(default_factory=list)  # (kind_name, parent_kind)
    custom_actions: List[Tuple[str, str]] = field(default_factory=list)  # (action_name, arity)
    out_of_world_actions: List[str] = field(default_factory=list)  # action names applying out of world
    scenes: List[str] = field(default_factory=list)  # scene names
    variables: List[Tuple[str, str, str]] = field(default_factory=list)  # (var_name, var_type, init_val)
    active_flags: List[str] = field(default_factory=list)  # flag names for "X can be active."
    custom_quips: List[str] = field(default_factory=list)  # quip names
    either_or_properties: List[str] = field(default_factory=list)  # properties for "A thing can be X."
    kind_either_or_properties: Dict[str, List[str]] = field(default_factory=dict)
    kind_either_or_opposites: Dict[str, Dict[str, str]] = field(default_factory=dict)
    player_properties: List[str] = field(default_factory=list)  # numeric properties for "The player has a number called X."
    thing_properties: List[str] = field(default_factory=list)  # numeric properties for "A thing has a number called X."
    has_rating_property: bool = False  # whether player has a rating kind of value
    tables: List[Table] = field(default_factory=list)
    condition_phrases: List[str] = field(default_factory=list)
    thing_object_properties: List[str] = field(default_factory=list)
    kinds_of_value: Dict[str, List[str]] = field(default_factory=dict)  # kov_name -> list of values
    thing_kov_properties: Dict[str, str] = field(default_factory=dict)  # prop_name -> kov_name
    regions: List[str] = field(default_factory=list)
    region_parents: Dict[str, str] = field(default_factory=dict)  # child region -> parent region
    custom_say_phrases: List[CustomSayPhrase] = field(default_factory=list)
    has_exact_verb: bool = False
    scene_triggers: List[str] = field(default_factory=list)
    recurring_scenes: List[str] = field(default_factory=list)
    use_scoring: bool = False
    use_undo_prevention: bool = False
    maximum_score: Optional[int] = None
    unit_kovs: List[Tuple[str, str]] = field(default_factory=list)  # (kov_name, unit_suffix)
    custom_relations: List[Tuple[str, str, List[Tuple[str, str]]]] = field(default_factory=list)
    figures: List[Tuple[int, str, Optional[str]]] = field(default_factory=list)  # (num, filename, alt_text)
    sounds: List[Tuple[int, str, Optional[str]]] = field(default_factory=list)   # (num, filename, alt_text)
    has_cover_art: bool = False
    kind_printed_plural_names: Dict[str, str] = field(default_factory=dict)
    custom_activities: List[Tuple[str, Optional[str]]] = field(default_factory=list)
    custom_rulebooks: List[str] = field(default_factory=list)
    action_variables: List[Tuple[str, str, str]] = field(default_factory=list)  # (action_name, var_name, kind)
    included_extensions: List[str] = field(default_factory=list)


def canonical_kind_name(raw_name: str, custom_kinds: Iterable[Tuple[str, str]]) -> str:
    """Resolve an I6 class name (e.g. 'K16_lab_chamber') or kind string to its canonical custom_kinds spelling."""
    base = raw_name.strip()
    if base.startswith("K") and "_" in base and base[1:].split("_", 1)[0].isdigit():
        base = base.split("_", 1)[1]
    spaced = base.replace("_", " ").replace("-", " ").lower()
    for ck, _ in custom_kinds:
        if ck.replace("_", " ").replace("-", " ").lower() == spaced:
            return ck.lower()
    return base.replace("_", " ").lower()
