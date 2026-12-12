import pytest
from uninform.model import WorldModel, StoryMetadata, Room, Door, Thing, Rule
from uninform.codegen import decompile_to_source


def test_codegen_basic_world():
    model = WorldModel()
    model.metadata = StoryMetadata(title="The Attic", author="Dave")
    model.rooms["bedroom"] = Room(
        name="bedroom",
        description="A quiet bedroom.",
        exits={"north": "hallway"}
    )
    model.rooms["hallway"] = Room(
        name="hallway",
        description="A dark hallway.",
        exits={"south": "bedroom"}
    )
    model.things["bed"] = Thing(
        name="bed",
        kind="container",
        location="bedroom",
        is_enterable=True,
        is_fixed_in_place=True
    )
    model.player.start_location = "bedroom"

    src = decompile_to_source(model)
    assert '"The Attic" by Dave' in src
    assert "The Bedroom is a room. \"A quiet bedroom.\"" in src
    assert "The Hallway is a room. \"A dark hallway.\"" in src
    assert "Hallway is north of the bedroom." in src
    assert "The Bed is a container in the bedroom. It is enterable and fixed in place." in src
    assert "The player is in the bedroom." in src


def test_codegen_door():
    model = WorldModel()
    model.doors["heavy door"] = Door(
        name="heavy door",
        room_a="hallway",
        dir_from_a="east",
        room_b="vault",
        dir_from_b="west",
        is_open=False,
        is_lockable=True,
        is_locked=True,
        matching_key="iron key"
    )

    src = decompile_to_source(model)
    assert "The Heavy door is a closed door. It is east of the hallway and west of the vault." in src
    assert "It is lockable and locked." in src
    assert "The matching key of heavy door is the iron key." in src


def test_codegen_rule():
    model = WorldModel()
    model.rules.append(Rule(
        heading="Instead of taking the golden idol",
        body_text="It is far too heavy to budge."
    ))

    src = decompile_to_source(model)
    assert 'Instead of taking the golden idol, say "It is far too heavy to budge.". ' in src or \
           'Instead of taking the golden idol, say "It is far too heavy to budge.".' in src


def test_codegen_safe_brackets_and_end_story():
    model = WorldModel()
    model.rules.append(Rule(
        heading="Instead of touching the orb",
        body_text="Notice: [1: warning: touch carefully]!",
        end_story=True
    ))

    src = decompile_to_source(model)
    assert '[bracket]1: warning: touch carefully[close bracket]' in src
    assert 'end the story saying' in src


def test_codegen_chapters_and_sections():
    model = WorldModel()
    model.metadata = StoryMetadata(title="The Manor", author="Author")
    model.custom_actions.append(("jumping", "nothing"))
    model.rooms["foyer"] = Room(name="foyer", description="An entrance hall.")
    model.doors["front door"] = Door(
        name="front door", room_a="foyer", dir_from_a="south",
        room_b="porch", dir_from_b="north"
    )
    model.things["painting"] = Thing(name="painting", location="foyer")
    model.rules.append(Rule(heading="When play begins", body_text="Welcome to the manor."))
    model.rules.append(Rule(heading="Instead of taking the painting", body_text="It is bolted to the wall."))
    model.rules.append(Rule(heading="After opening the front door", end_story=True, body_text="You escape into the night."))

    src = decompile_to_source(model)
    assert "Chapter 1 - Declarations and Mechanics" in src
    assert "Jumping is an action applying to nothing." in src
    assert "Chapter 2 - World Geography" in src
    assert "The Foyer is a room." in src
    assert "Chapter 3 - Doors and Passages" in src
    assert "The Front door is a closed door." in src
    assert "Chapter 4 - Things and Scenery" in src
    assert "The Painting is in the foyer." in src
    assert "Chapter 5 - Story Rules" in src
    assert "Section - Story Setup" in src
    assert "Section - Action Interceptions" in src
    assert "Section - Story Endings" in src


def test_codegen_headings_toggle():
    model = WorldModel()
    model.metadata = StoryMetadata(title="Simple", author="Author")
    model.rooms["room"] = Room(name="room", description="A room.")
    model.things["box"] = Thing(name="box", location="room")

    src_with_headings = decompile_to_source(model, include_headings=True)
    assert "Chapter 1 - World Geography" in src_with_headings
    assert "Chapter 2 - Things and Scenery" in src_with_headings

    src_without_headings = decompile_to_source(model, include_headings=False)
    assert "Chapter 1" not in src_without_headings
    assert "Chapter 2" not in src_without_headings
    assert "The Room is a room." in src_without_headings
    assert "The Box is in the room." in src_without_headings


def test_custom_action_preposition_handling():
    from uninform.analyzer import StoryAnalyzer
    from uninform.glulx import GlulxStory
    story = GlulxStory(
        version=0x00030102,
        ramstart=0,
        extstart=0,
        endmem=0,
        stringtable=0,
        inform_version="6L38",
        release=1,
        serial="261108",
        objects=[],
        objects_by_addr={},
        common_props={},
        indiv_props={},
        attribute_names=[],
        action_names=["A10_photographing", "A11_dancing"],
        rule_strings=[
            (0, "Instead of going through the heavy iron gate"),
            (10, "Instead of going into the dark cave"),
            (20, "Instead of looking inside the wooden box"),
            (30, "Instead of crawling under the bed"),
            (40, "Instead of talking to the baker"),
        ],
        all_strings={},
    )
    analyzer = StoryAnalyzer(story)
    model = analyzer.analyze()
    action_dict = dict(model.custom_actions)

    # Standard actions with prepositions must NOT be synthesized as custom actions
    assert "going" not in action_dict
    assert "going through" not in action_dict
    assert "going into" not in action_dict
    assert "looking inside" not in action_dict

    # Genuine custom actions with or without prepositions MUST be synthesized
    assert "photographing" in action_dict
    assert "dancing" in action_dict
    assert "crawling under" in action_dict
    assert "talking to" in action_dict


def test_builtin_properties_and_redundant_can_be_suppressed():
    from uninform.analyzer import StoryAnalyzer
    from uninform.codegen import decompile_to_source
    from uninform.glulx import GlulxStory
    from uninform.model import WorldModel, Room, Thing, Player

    # 1. Thing-level suppression of already-declared either-or properties & default false state
    model = WorldModel(
        rooms={"Lab": Room(name="Lab")},
        things={
            "lantern": Thing(
                name="lantern",
                location="Lab",
                can_be_conditions=["charged", "sealed"],
                conditions_state={"charged": True, "sealed": False},
            ),
            "compass": Thing(
                name="compass",
                location="Lab",
                can_be_conditions=["charged"],
                conditions_state={"charged": False},
            ),
        },
        either_or_properties=["charged"],
        player=Player(start_location="Lab"),
    )
    src = decompile_to_source(model)
    assert "A thing can be charged." in src
    assert "The Lantern is charged." in src
    assert "The Lantern can be charged." not in src
    assert "The Compass can be charged." not in src
    assert "The Compass is not charged." not in src
    # Local non-global condition keeps explicit declaration
    assert "The Lantern can be sealed." in src
    assert "The Lantern is not sealed." in src

    # 2. Analyzer filters built-in Standard Rules properties & player scope/capacity
    story = GlulxStory(
        version=0x00030102,
        ramstart=0,
        extstart=0,
        endmem=0,
        stringtable=0,
        inform_version="6M62",
        release=1,
        serial="261206",
        objects=[],
        objects_by_addr={},
        common_props={},
        indiv_props={},
        attribute_names=[],
        action_names=[],
        rule_strings=[
            (0, "Before wearing something that is not wearable"),
            (10, "Instead of eating something that is not edible"),
            (20, "Instead of taking scenery"),
            (30, "Instead of pushing or pulling something held by the player"),
            (40, "After deciding the scope of the player while the location is Lab"),
            (50, "Instead of jumping when the lantern is charged"),
        ],
        all_strings={},
    )
    analyzed = StoryAnalyzer(story).analyze()
    assert "edible" not in analyzed.either_or_properties
    assert "wearable" not in analyzed.either_or_properties
    assert "scenery" not in analyzed.either_or_properties
    assert "held" not in analyzed.either_or_properties
    assert "charged" in analyzed.either_or_properties
    assert "scope" not in analyzed.player_properties
    assert "capacity" not in analyzed.player_properties


def test_duplicate_dpm_rule_deduplicated():
    import struct
    from uninform.analyzer import StoryAnalyzer
    from uninform.glulx import GlulxStory

    raw = bytearray(0x400)
    raw[0] = 8
    struct.pack_into(">H", raw, 0x04, 0x100)  # high_mem
    struct.pack_into(">H", raw, 0x06, 0x100)  # initial PC
    struct.pack_into(">H", raw, 0x0E, 0x080)  # static/ramstart
    raw[0x200] = 0x00  # locals=0
    raw[0x201] = 0xB1  # rfalse

    story = GlulxStory(
        version=0x08000000,
        ramstart=0x080,
        extstart=0x100,
        endmem=0x400,
        stringtable=0,
        inform_version="Z-code v8 (I7)",
        release=1,
        serial="261206",
        objects=[],
        objects_by_addr={},
        common_props={},
        indiv_props={},
        attribute_names=[],
        action_names=[],
        rule_strings=[(0x200, "Does the player mean examining the player")],
        all_strings={},
        rule_routines={"Does the player mean examining the player": 0x200},
        raw_data=bytes(raw),
    )
    analyzed = StoryAnalyzer(story).analyze()
    dpm = [r for r in analyzed.rules if r.heading == "Does the player mean examining the player"]
    assert len(dpm) == 1
    assert dpm[0].is_unlikely is True


def test_codegen_transparent_undescribed_and_container_matching_key():
    from uninform.codegen import decompile_to_source
    from uninform.model import WorldModel, Room, Thing, Player

    model = WorldModel(
        rooms={"Hall": Room(name="Hall")},
        things={
            "display case": Thing(
                name="display case",
                kind="container",
                location="Hall",
                is_transparent=True,
                is_openable=True,
                is_open=False,
                is_lockable=True,
                is_locked=True,
                matching_key="silver key",
            ),
            "silver key": Thing(name="silver key", location="Hall"),
            "secret note": Thing(name="secret note", location="Hall", is_undescribed=True),
        },
        player=Player(start_location="Hall"),
    )
    src = decompile_to_source(model)
    assert "transparent" in src
    assert "The matching key of the display case is the silver key." in src
    assert "The Secret note is in the Hall. It is undescribed." in src
    assert "The Silver key is" not in src or "matching key of the display case is The Silver key" not in src


def test_codegen_room_kind_switchable_pushable_and_kind_eops():
    from uninform.codegen import decompile_to_source
    from uninform.model import WorldModel, Room, Thing, Player

    model = WorldModel(
        custom_kinds=[("crypt", "room"), ("relic", "thing")],
        kind_either_or_properties={"crypt": ["flooded"], "relic": ["blessed"]},
        either_or_properties=["flooded", "blessed"],
        rooms={
            "Lower Tomb": Room(
                name="Lower Tomb",
                kind="crypt",
                can_be_conditions=["flooded"],
                conditions_state={"flooded": True},
            ),
        },
        things={
            "warning beacon": Thing(
                name="warning beacon",
                kind="device",
                location="Lower Tomb",
                is_switchable=True,
                is_switched_on=True,
            ),
            "rolling crate": Thing(
                name="rolling crate",
                kind="thing",
                location="Lower Tomb",
                is_pushable_between_rooms=True,
            ),
            "carved chalice": Thing(
                name="carved chalice",
                kind="relic",
                location="Lower Tomb",
            ),
        },
        player=Player(start_location="Lower Tomb"),
    )
    src = decompile_to_source(model)
    assert "Crypt is a kind of Room." in src
    assert "Relic is a kind of Thing." in src
    assert "A crypt can be flooded." in src
    assert "A relic can be blessed." in src
    assert "A thing can be flooded." not in src
    assert "A thing can be blessed." not in src
    assert "The Lower Tomb is a crypt." in src
    assert "It is flooded." in src
    assert "The Warning beacon is a device in the Lower Tomb. It is switched on." in src
    assert "The Rolling crate is in the Lower Tomb. It is pushable between rooms." in src
    assert "The Carved chalice is a relic in the Lower Tomb." in src


def test_codegen_batch5_spatial_constructs():
    """Verify Batch 5 spatial codegen: dark rooms, 1-way & custom-dir doors, backdrops, vehicles, directions."""
    from uninform.model import Direction, Player
    model = WorldModel(
        regions=["Upper Deck", "Lower Deck"],
        directions={
            "Portside": Direction(name="Portside", opposite="Starboard", aliases=["ps"]),
            "Starboard": Direction(name="Starboard", opposite="Portside", aliases=["sb"]),
        },
        rooms={
            "Quarterdeck": Room(name="Quarterdeck", region="Upper Deck", exits={"down": "hatchway", "Portside": "chute"}),
            "Galley": Room(name="Galley", region="Lower Deck", is_dark=True, exits={"up": "hatchway", "Portside": "Tunnel"}),
            "Tunnel": Room(name="Tunnel", region="Lower Deck", is_dark=True, exits={"Starboard": "Galley"}),
        },
        doors={
            "hatchway": Door(name="hatchway", room_a="Quarterdeck", dir_from_a="down", room_b="Galley", dir_from_b="up", is_open=False, is_lockable=True, is_locked=True, matching_key="brass key"),
            "chute": Door(name="chute", room_a="Quarterdeck", dir_from_a="Portside", room_b="Galley", dir_from_b="", is_open=True, is_openable=False),
        },
        things={
            "brass key": Thing(name="brass key", location="Quarterdeck"),
            "mine cart": Thing(name="mine cart", kind="vehicle", location="Galley", is_enterable=True, is_fixed_in_place=True),
            "sky": Thing(name="sky", kind="backdrop", backdrop_region="Upper Deck", is_fixed_in_place=True, is_scenery=True),
            "mist": Thing(name="mist", kind="backdrop", backdrop_rooms=["Galley", "Tunnel"], is_fixed_in_place=True, is_scenery=True),
            "air": Thing(name="air", kind="backdrop", is_everywhere=True, is_fixed_in_place=True, is_scenery=True),
        },
        player=Player(start_location="Quarterdeck"),
    )
    src = decompile_to_source(model)
    assert "A direction has a direction called an opposite." in src
    assert "The opposite of Portside is Starboard." in src
    assert 'Understand "ps" as Portside.' in src
    assert "The Galley is a room.\nIt is dark." in src
    assert "The Tunnel is portside from the Galley." in src
    assert "The Hatchway is a closed door. It is down from the Quarterdeck and up from the Galley." in src
    assert "The Chute is an open unopenable door. It is portside from the Quarterdeck. Through it is the Galley." in src
    assert "The Mine cart is a vehicle in the Galley." in src
    assert "It is fixed in place" not in src.split("Mine cart")[1].splitlines()[0]
    assert "The Sky is a backdrop. It is in Upper Deck." in src
    assert "The Mist is a backdrop. It is in the Galley and the Tunnel." in src
    assert "The Air is a backdrop. It is everywhere." in src


def test_codegen_batch6_scenes_scoring_time_and_kovs():
    """Verify Batch 6 emission: scoring, recurring scenes, KOVs/units, and initial time."""
    model = WorldModel()
    model.metadata = StoryMetadata(title="Shift Log", author="Tester")
    model.rooms["workshop"] = Room(name="workshop")
    model.player.start_location = "workshop"

    model.use_scoring = True
    model.maximum_score = 20

    model.scenes = ["Morning Shift", "Evening Shift"]
    model.recurring_scenes = ["Morning Shift"]
    model.scene_triggers = [
        "Morning Shift begins when play begins.",
        "Morning Shift ends happily when score is 10.",
        "Evening Shift begins when Morning Shift ends happily.",
    ]

    model.initial_time_of_day = "8:58 AM"
    model.variables = [("chime time", "time", "9:01 AM")]

    model.kinds_of_value = {"colour": ["red", "blue", "green"]}
    model.unit_kovs = [("mass-unit", "kg")]
    model.thing_properties = ["tint", "mass", "serial"]
    model.thing_kov_properties = {"tint": "colour", "mass": "mass-unit"}

    model.things["brass gear"] = Thing(
        name="brass gear",
        location="workshop",
        kov_properties={"tint": "blue", "mass": "15 kg"},
    )

    src = decompile_to_source(model)
    assert "Use scoring." in src
    assert "The maximum score is 20." in src
    assert "A colour is a kind of value. The colours are red, blue, green." in src
    assert "A mass-unit is a kind of value. 10 kg specifies a mass-unit." in src
    assert "A thing has a colour called tint." in src
    assert "A thing has a mass-unit called mass." in src
    assert "A thing has a number called tint." not in src
    assert "A thing has a number called mass." not in src
    assert "A thing has a number called serial." in src
    assert "The tint of the brass gear is blue." in src
    assert "The mass of the brass gear is 15 kg." in src
    assert "The time of day is 8:58 AM." in src
    assert "The chime time is a time that varies. The chime time is 9:01 AM." in src
    assert "Morning Shift is a recurring scene." in src
    assert "Evening Shift is a scene." in src
    assert "Morning Shift ends happily when score is 10." in src
    assert "Evening Shift begins when Morning Shift ends happily." in src






def test_codegen_while_action_not_emitted_as_activity():
    """Verify two-noun action stems and supplying-a-missing-noun rules do not emit bogus activity declarations."""
    model = WorldModel()
    model.metadata = StoryMetadata(title="Rigging Test", author="Tester")
    model.rooms["deck"] = Room(name="deck")
    model.player.start_location = "deck"
    model.custom_actions = [("splicing it to", "two things")]
    model.rules = [
        Rule(
            heading="Rule for supplying a missing second noun while splicing",
            multiline_body=['say "You splice it to the spar."'],
        ),
        Rule(
            heading="Rule for supplying a missing noun while mooring",
            multiline_body=['say "You moor the skiff."'],
        ),
        Rule(
            heading="Before printing the name of something while splicing the rope",
            multiline_body=['say "frayed "'],
        ),
        Rule(
            heading="Before printing the name of something while setting the dial",
            multiline_body=['say "calibrated "'],
        ),
        Rule(
            heading="Before printing the name of something while cataloging cargo",
            multiline_body=['say "logged "'],
        ),
    ]

    src = decompile_to_source(model)
    assert "Splicing it to is an action applying to two things." in src
    assert "Splicing is an activity." not in src
    assert "Mooring is an activity." not in src
    assert "Splicing the rope is an activity." not in src
    assert "Setting the dial is an activity." not in src
    assert "Cataloging cargo is an activity." in src


def test_codegen_basic_screen_effects_include_only_for_code():
    """Verify Basic Screen Effects include is emitted for BSE code phrases and ignored inside quoted prose."""
    prose_model = WorldModel()
    prose_model.metadata = StoryMetadata(title="Prose Only", author="Tester")
    prose_model.rooms["hall"] = Room(name="hall")
    prose_model.player.start_location = "hall"
    prose_model.rules = [
        Rule(
            heading="Instead of jumping",
            multiline_body=['say "You wait for any key to clear the screen."'],
        )
    ]
    assert "Include Basic Screen Effects by Emily Short." not in decompile_to_source(prose_model)

    code_model = WorldModel()
    code_model.metadata = StoryMetadata(title="Screen FX", author="Tester")
    code_model.rooms["hall"] = Room(name="hall")
    code_model.player.start_location = "hall"
    code_model.rules = [
        Rule(
            heading="Instead of jumping",
            multiline_body=["clear only the status line;", "wait for any key;", 'say "Done."'],
        )
    ]
    assert "Include Basic Screen Effects by Emily Short." in decompile_to_source(code_model)
