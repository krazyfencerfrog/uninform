"""
Unit and integration tests for Inform7Solver.
"""

from pathlib import Path
import pytest

from uninform.compiler import compile_source
from uninform.analyzer import StoryAnalyzer
from uninform.glulx import parse_glulx
from uninform.model import WorldModel, Room, Thing, Door, Rule, Player
from uninform.solver import Inform7Solver, GameState, Walkthrough



def test_solver_synthetic_model():
    """Test solver on an in-memory synthetic WorldModel."""
    model = WorldModel()
    model.rooms = {
        "Hall": Room(name="Hall", exits={"east": "Garden", "north": "Attic Door"}),
        "Garden": Room(name="Garden", exits={"west": "Hall"}),
        "Attic": Room(name="Attic", exits={"south": "Attic Door"}),
    }
    model.doors = {
        "Attic Door": Door(
            name="Attic Door",
            room_a="Hall",
            dir_from_a="north",
            room_b="Attic",
            dir_from_b="south",
            is_locked=True,
            matching_key="iron key"
        )
    }
    model.things = {
        "iron key": Thing(name="iron key", location="Garden"),
        "apple": Thing(name="apple", location="Garden"),
    }
    model.player = Player(start_location="Hall")
    model.rules = [
        Rule(heading="Instead of going north in Hall when Attic Door is locked: say \"It is locked.\"", end_story=False),
        Rule(heading="After going to Attic: end the story saying \"You win!\"", end_story=True)
    ]

    solver = Inform7Solver(model)
    walks = solver.find_all_walkthroughs()
    assert len(walks) >= 1

    # Shortest path should visit Garden, get iron key, unlock door, open door, go north to Attic
    shortest = walks[0]
    assert shortest.goal_type == "speedrun"
    assert "east" in shortest.commands
    assert "take iron key" in shortest.commands
    assert "unlock Attic Door with iron key" in shortest.commands
    assert "open Attic Door" in shortest.commands
    assert "north" in shortest.commands


def test_solver_capacity_hidden_blocked_and_multistep_rule_chain():
    """Verify solver handles carrying capacity, hidden/blocked items, teleports, and stateful victory rules."""
    model = WorldModel(
        rooms={
            "Study": Room(name="Study", exits={"east": "Vault Door", "up": "Loft"}),
            "Cellar": Room(name="Cellar", exits={"west": "Vault Door"}),
            "Loft": Room(name="Loft", exits={"down": "Study"}),
        },
        doors={
            "Vault Door": Door(
                name="Vault Door",
                room_a="Study",
                dir_from_a="east",
                room_b="Cellar",
                dir_from_b="west",
                is_open=True,
                is_openable=False,
            )
        },
        things={
            "brass coin": Thing(name="brass coin", location="Study"),
            "silver ring": Thing(name="silver ring", location="Study"),
            "secret scroll": Thing(name="secret scroll", location="Study", conditions_state={"hidden": True}),
            "heavy anvil": Thing(name="heavy anvil", location="Loft"),
            "ration": Thing(name="ration", location="Loft", is_edible=True),
            "lantern": Thing(name="lantern", location="Cellar"),
        },
        player=Player(start_location="Study"),
        rules=[
            Rule(
                heading="Check taking something when carrying capacity of the player is 1",
                body_text="You can only carry one thing at a time.",
            ),
            Rule(
                heading="Instead of taking the anvil",
                code_actions=['say "Far too heavy."'],
            ),
            Rule(
                heading="Instead of looking under the Vault Door",
                code_actions=["move the player to Cellar"],
            ),
            Rule(
                heading="Instead of eating the ration",
                code_actions=["now the player is not hungry"],
            ),
            Rule(
                heading="Instead of touching the lantern",
                code_actions=["now the player is not cold"],
            ),
            Rule(
                heading="Every turn when the player is tired",
                multiline_body=[
                    "if the player is not hungry:",
                    "\tif the player is not cold:",
                    "\t\tnow the player is not tired.",
                ],
            ),
            Rule(
                heading="Instead of sleeping when the player is awake",
                multiline_body=[
                    "if the player is not tired:",
                    '\tend the story finally saying "Rested!".',
                ],
            ),
        ],
    )

    solver = Inform7Solver(model)
    assert "heavy anvil" in solver.blocked_take_items
    assert solver.carrying_capacity == 1

    # Shortest path must solve the stateful chain (eat ration, look under Vault Door, touch lantern, sleep)
    minimal = solver.find_all_walkthroughs(mode="minimal")
    assert minimal
    win_cmds = minimal[0].commands
    assert "eat ration" in win_cmds
    assert "look under Vault Door" in win_cmds
    assert "touch lantern" in win_cmds
    assert win_cmds[-1] == "sleep"
    assert "east" not in win_cmds  # teleport-gated door suppresses raw compass exit

    # Expansive tour must drop brass coin before taking silver ring, skip hidden secret scroll and blocked heavy anvil
    expansive = solver.find_all_walkthroughs(mode="expansive")
    assert expansive
    exp_cmds = expansive[0].commands
    assert "examine secret scroll" not in exp_cmds
    assert "take secret scroll" not in exp_cmds
    assert "take heavy anvil" not in exp_cmds
    assert "drop brass coin" in exp_cmds or "drop silver ring" in exp_cmds


def test_solver_dict_words_two_noun_timed_event_and_numeric_var():
    """Verify solver uses dict_words aliases and solves two-noun + timed-event + numeric chains."""
    model = WorldModel(
        rooms={
            "Workshop": Room(name="Workshop", exits={"north": "Storeroom"}),
            "Storeroom": Room(name="Storeroom", exits={"south": "Workshop"}),
        },
        things={
            "damp cloth": Thing(
                name="damp cloth",
                location="Storeroom",
                dict_words=["cloth"],
                conditions_state={"wet": True},
            ),
            "copper pipe": Thing(
                name="copper pipe",
                location="Workshop",
                dict_words=["pipe"],
                is_fixed_in_place=True,
            ),
            "iron valve": Thing(
                name="iron valve",
                location="Workshop",
                dict_words=["valve"],
                is_fixed_in_place=True,
            ),
        },
        player=Player(start_location="Workshop"),
        variables=[("gauge count", "number", "0")],
        rules=[
            Rule(
                heading="Instead of putting the damp cloth on the copper pipe when the damp cloth is wet",
                multiline_body=[
                    "now the damp cloth is part of the copper pipe;",
                    "event_1200 triggers in 2 turns from now;",
                    "increase gauge count by 1.",
                ],
            ),
            Rule(
                heading="At the time when event_1200 triggers",
                code_actions=["now the damp cloth is not wet"],
            ),
            Rule(
                heading="Instead of taking the damp cloth when the damp cloth is part of the copper pipe",
                multiline_body=[
                    "if the damp cloth is not wet:",
                    "\tmove the damp cloth to the location;",
                    "\ttry taking the damp cloth.",
                ],
            ),
            Rule(
                heading="Instead of turning the iron valve when the damp cloth is dry",
                multiline_body=[
                    "if gauge count is 1:",
                    '\tend the story finally saying "Flow restored!".',
                ],
                end_story=True,
                end_story_finally=True,
                end_story_saying="Flow restored!",
            ),
        ],
    )

    solver = Inform7Solver(model)
    minimal = solver.find_all_walkthroughs(mode="minimal")
    assert minimal
    cmds = minimal[0].commands
    assert "north" in cmds
    assert "take cloth" in cmds
    assert "put cloth on pipe" in cmds
    assert "wait" in cmds
    assert "turn valve" == cmds[-1]

    expansive = solver.find_all_walkthroughs(mode="expansive")
    assert expansive
    exp_cmds = expansive[0].commands
    assert "examine pipe" in exp_cmds
    assert "examine valve" in exp_cmds
    assert "examine cloth" in exp_cmds
    assert "examine copper pipe" not in exp_cmds


def test_solver_every_turn_numeric_win_dialogue_and_room_fallback():
    """Verify Every turn terminal rules, numeric decrement comparisons, player carrying capacity, and dialogue goals."""
    model = WorldModel(
        rooms={
            "Atrium": Room(name="Atrium", exits={"west": "Archive"}),
            "Archive": Room(name="Archive", exits={"east": "Atrium"}),
        },
        things={
            "brass cell": Thing(name="brass cell", location="Atrium"),
            "control console": Thing(name="control console", location="Archive", is_fixed_in_place=True),
            "archivist": Thing(name="archivist", kind="person", location="Archive", is_fixed_in_place=True),
        },
        player=Player(start_location="Atrium", carrying_capacity=1),
        variables=[("charge", "number", "2")],
        rules=[
            Rule(
                heading="Instead of inserting the brass cell into the control console",
                multiline_body=[
                    "remove the brass cell from play;",
                    "decrease charge by 1;",
                    "now the console is powered;",
                ],
            ),
            Rule(
                heading="Instead of touching the control console when the console is powered",
                code_actions=["decrease charge by 1"],
            ),
            Rule(
                heading="Every turn when the console is powered",
                multiline_body=[
                    "if charge is 0:",
                    '\tend the story finally saying "Reactor online!".',
                ],
                end_story=True,
                end_story_finally=True,
                end_story_saying="Reactor online!",
            ),
            Rule(
                heading='Instead of answering the archivist that "aurora" in the presence of the archivist',
                code_actions=['say "Confirmed."'],
            ),
        ],
    )

    solver = Inform7Solver(model)
    assert solver.carrying_capacity == 1

    minimal = solver.find_all_walkthroughs(mode="minimal")
    assert minimal
    cmds = minimal[0].commands
    assert "take brass cell" in cmds
    assert "west" in cmds
    assert "insert brass cell into control console" in cmds
    assert "touch control console" in cmds

    dialogue = solver.find_all_walkthroughs(mode="dialogue")
    assert dialogue
    d_cmds = dialogue[0].commands
    assert "west" in d_cmds
    assert "say aurora" in d_cmds

    # Single-room story with no win rule should fall back cleanly to Room Exploration Tour
    single_room = WorldModel(
        rooms={"Shed": Room(name="Shed")},
        things={
            "cot": Thing(name="cot", location="Shed", is_enterable=True),
            "wrench": Thing(name="wrench", location="Shed"),
        },
        player=Player(start_location="Shed"),
    )
    single_walks = Inform7Solver(single_room).find_all_walkthroughs(mode="minimal")
    assert single_walks
    assert single_walks[0].goal_type == "exploration"
    assert "enter cot" in single_walks[0].commands
    assert "take wrench" in single_walks[0].commands














