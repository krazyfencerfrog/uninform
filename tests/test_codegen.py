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

