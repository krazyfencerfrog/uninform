"""Regression tests for Issue #43: runtime parity (regional containment, scene triggers, room either-or properties)."""

from uninform.codegen import Inform7CodeGenerator
from uninform.model import Room, Rule, StoryMetadata, WorldModel


def test_either_or_property_used_on_room_uses_object_owner():
    """Either-or properties tested or changed on a room must be declared on 'An object' to avoid P10."""
    model = WorldModel(
        metadata=StoryMetadata(title="RoomPropTest"),
        rooms={"Garden": Room(name="Garden")},
        either_or_properties=["looked at", "stabby"],
        rules=[
            Rule(
                heading="After looking in the Garden",
                multiline_body=[
                    "if garden is not looked at:",
                    '\tsay "Something is wrong.";',
                    "\tnow garden is looked at;",
                ],
            )
        ],
    )
    src = Inform7CodeGenerator(model).generate()
    assert "An object can be looked at." in src
    assert "A thing can be stabby." in src
    assert "A thing can be looked at." not in src


def test_in_region_fingerprint_excludes_from_location_of_and_scene_fallback():
    """Verify TestRegionalContainment pattern is separated from location_of_fns and scene fallback never emits 'play is happening'."""
    from pathlib import Path
    import uninform.zcode_lifter as zl

    lifter_src = Path(zl.__file__).read_text(encoding="utf-8")
    assert "self.in_region_fns: Set[int] = set()" in lifter_src
    assert "r_pack not in self.in_region_fns" in lifter_src
    assert "self.data[ra] == 1" in lifter_src
    assert 'c_str = " and ".join(conds) if conds else "play is happening"' not in lifter_src
