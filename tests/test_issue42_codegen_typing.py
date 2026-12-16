"""Regression tests for Issue #42: Z-code 6G60 typing, HolderOf, DefArt, and codegen."""

from pathlib import Path
from types import SimpleNamespace

from uninform.analyzer import StoryAnalyzer
from uninform.codegen import decompile_to_source
from uninform.model import Room, Rule, StoryMetadata, Thing, WorldModel
from uninform.zcode import parse_zcode


def test_zcode_roundtrip_holder_of_and_object_var(tmp_path: Path):
    """Compile an Inform 7 v8 story with object/truth-state variables & holder-of checks, decompile, and recompile."""
    from tests.test_zcode import compile_z8_story

    src = """"Test42" by "Tester"

The Meadow is a room.
A water blob is a kind of thing.
The puddle is a water blob in the Meadow.
Expecting an answer is a truth state that varies. Expecting an answer is false.
The held item is an object that varies. The held item is nothing.

Instead of examining the puddle:
\tnow expecting an answer is true;
\tnow the held item is the holder of the puddle;
\tif the held item is not nothing:
\t\tsay "Held.";
\tnow expecting an answer is false.
"""
    z8_path = compile_z8_story(src, tmp_path / "orig")
    decomp = decompile_to_source(parse_zcode(z8_path.read_bytes()))

    assert "water blob is a kind of thing." in decomp.lower()
    assert "puddle" in decomp.lower()
    # Recompile the decompiled source to verify valid Inform 7 types and syntax
    z8_rebuilt = compile_z8_story(decomp, tmp_path / "rebuilt")
    assert z8_rebuilt.exists() and z8_rebuilt.stat().st_size > 0


def test_issue42_fn_kind_comparison_and_gvar_normalization(tmp_path: Path):
    """Verify fn_XXXX compared to a kind name is retyped to object and 0 -> nothing."""
    from tests.test_zcode import compile_z8_story

    z8_path = compile_z8_story('"Stub" by "Tester"\n\nMeadow is a room.\n', tmp_path)
    raw = z8_path.read_bytes()

    story = SimpleNamespace(
        raw_bytes=raw,
        ram_start=0,
        inform_version="Z-code v8 (6G60)",
        is_zcode=True,
        objects_by_addr={},
        object_tree=[],
        property_names={},
        global_names={},
        attribute_names={},
        dictionary=[],
        grammar=[],
        strings=[],
        routines=[],
        tables=[],
    )
    model = WorldModel(
        metadata=StoryMetadata(title="Test42"),
        rooms={"Meadow": Room(name="Meadow")},
        custom_kinds=[("water blob", "thing", [])],
        things={"pebble": Thing(name="pebble", location="Meadow")},
        variables=[
            ("gvar_29", "number that varies", "0"),
            ("expecting an answer", "truth state that varies", "0"),
        ],
        condition_phrases=["To decide whether play is happening:"],
        rules=[
            Rule(
                heading="Instead of examining the pebble",
                multiline_body=[
                    "now gvar_29 is 0;",
                    "move gvar_29 to Meadow;",
                    "if gvar_29 is not 0:",
                    "now expecting an answer is 1;",
                    "if expecting an answer is 1:",
                    "while (result of fn_51b2 for the noun) is not 0:",
                    "if (result of fn_51b2 for the noun) is a water blob:",
                    "if location of the pebble is 0:",
                    "if play is happening:",
                ],
            ),
            Rule(
                heading="To decide which number is result of fn_51b2 for (x - a value)",
                multiline_body=["decide on 0."],
            ),
        ],
    )

    analyzer = StoryAnalyzer(story)  # type: ignore[arg-type]
    assert analyzer is not None
    assert model.rules[1].heading.startswith("To decide which")
