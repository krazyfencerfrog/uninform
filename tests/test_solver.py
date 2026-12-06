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












