"""Unit tests for Batch 19 (#28): Standard Inform 7 extension detection and boilerplate filtering."""

from uninform.codegen import decompile_to_source
from uninform.extensions import detect_and_filter_extensions, detect_standard_extensions
from uninform.model import Rule, Table, Thing, UnderstandDirective, WorldModel


def test_batch19_detect_and_filter_epistemology_and_locksmith():
    model = WorldModel()
    model.custom_kinds = [
        ("Keychain", "Supporter"),
        ("Passkey", "Thing"),
        ("Subject", "Thing"),
        ("Relic", "Thing"),
    ]
    model.kind_printed_plural_names = {"subject": "subjects", "relic": "relics"}
    model.either_or_properties = ["familiar", "seen", "glowing"]
    model.kind_either_or_properties = {"passkey": ["identified"]}
    model.kind_either_or_opposites = {"passkey": {"identified": "unidentified"}}
    model.custom_relations = [("Unbolting", "one passkey to various things", [])]
    model.custom_actions = [
        ("Locking keylessly", "one thing"),
        ("Unlocking keylessly", "one thing"),
        ("Universal unlocking", "nothing"),
        ("Requesting epistemic status of", "one visible thing"),
        ("Chanting", "nothing"),
    ]
    model.understand_directives = [
        UnderstandDirective(patterns=["epistat [any thing]"], target="requesting epistemic status of"),
        UnderstandDirective(patterns=["unlockall"], target="universal unlocking"),
        UnderstandDirective(patterns=["chant"], target="chanting"),
    ]
    model.rules = [
        Rule(heading="Check locking it with", code_actions=["do nothing"]),
        Rule(heading="Instead of jumping", code_actions=['say "Boing."']),
    ]
    model.things["secret tome"] = Thing(
        name="secret tome",
        location="Vault",
        can_be_conditions=["familiar"],
        conditions_state={"familiar": True},
    )

    detected = detect_and_filter_extensions(model)
    assert detected == ["Epistemology by Eric Eve", "Locksmith by Emily Short"]
    assert model.included_extensions == detected

    # Extension boilerplate stripped; author items preserved
    assert model.custom_kinds == [("Relic", "Thing")]
    assert model.kind_printed_plural_names == {"relic": "relics"}
    assert model.either_or_properties == ["glowing"]
    assert model.kind_either_or_properties == {}
    assert model.custom_relations == []
    assert model.custom_actions == [("Chanting", "nothing")]
    assert len(model.understand_directives) == 1 and model.understand_directives[0].target == "chanting"
    assert len(model.rules) == 1 and model.rules[0].heading == "Instead of jumping"

    src = decompile_to_source(model)
    assert "Include Epistemology by Eric Eve." in src
    assert "Include Locksmith by Emily Short." in src
    assert "The Secret tome is familiar." in src
    assert "The Secret tome can be familiar." not in src


def test_batch19_detect_and_filter_rideable_and_help_menu_transitive():
    model = WorldModel()
    model.custom_kinds = [("Rideable vehicle", "Supporter"), ("Rideable animal", "Animal")]
    model.custom_actions = [
        ("Mounting", "one thing"),
        ("Dismounting", "nothing"),
        ("Asking for help", "nothing"),
        ("Action_78", "one thing"),
        ("Action_79", "nothing"),
    ]
    model.tables = [
        Table(name="Table of Sample Options"),
        Table(name="Table of Basic Help Options"),
        Table(name="Table of Instruction Options"),
        Table(name="Table of Clues"),
    ]
    model.rules = [
        Rule(heading="Before an actor entering a rideable vehicle ( called the conveyance )", code_actions=["try action_78 the conveyance", "stop the action"]),
        Rule(heading="Before an actor exiting", code_actions=["try action_79", "stop the action"]),
    ]

    detected = detect_and_filter_extensions(model)
    assert detected == ["Rideable Vehicles by Graham Nelson", "Basic Help Menu by Emily Short"]
    # Transitive Menus tables stripped without emitting redundant Include Menus
    assert [t.name for t in model.tables] == ["Table of Clues"]
    # Synthetic action_78/action_79 pruned once their extension rules were stripped
    assert model.custom_actions == []
    assert model.rules == []


def test_batch19_detect_additional_standard_extensions():
    model = WorldModel()
    model.either_or_properties = ["addressable"]
    model.custom_relations = [("Lock-fitting", "various things to various things", [])]
    model.kinds_of_value = {
        "g-event": ["null-event"],
        "glulx text style": ["normal-style"],
        "text justification": ["left-justified"],
        "articulation style": ["plain"],
        "list style": ["brief"],
    }
    model.tables = [
        Table(name="Table of Scored Listing"),
        Table(name="Table of User Styles"),
    ]
    detected = detect_standard_extensions(model)
    assert "Complex Listing by Emily Short" in detected
    assert "Inanimate Listeners by Emily Short" in detected
    assert "Skeleton Keys by Emily Short" in detected
    assert "Glulx Entry Points by Emily Short" in detected
    assert "Glulx Text Effects by Emily Short" in detected
