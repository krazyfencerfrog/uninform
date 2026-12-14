"""Regression tests for Issue #36: Glulx HolderOf, LocationOf, and Inform 10 WriteGProperty wrappers."""

import struct
from types import SimpleNamespace
from typing import Dict, List, Optional, Set, Tuple

from uninform.glulx_cfg import lift_glulx_routine_via_cfg
from uninform.glulx_lifter import GlulxInstruction, GlulxLifter, GlulxOperand
from uninform.model import Room, Thing, WorldModel


class _DummyGlulxLifter:
    _is_holder_of_routine = GlulxLifter._is_holder_of_routine
    discover_inform10_prop_setters = GlulxLifter.discover_inform10_prop_setters
    _format_attribute_action = GlulxLifter._format_attribute_action

    def __init__(self, data: bytearray, routines: Dict[int, List[GlulxInstruction]], rule_routines: Dict[str, int]) -> None:
        self.data = data
        self.ramstart = 0x600
        self.of_class_addr = 0x400
        self.write_gproperty_addr: Optional[int] = None
        self.holder_of_addr: Optional[int] = None
        self.adj_helpers: Dict[int, Tuple[int, bool]] = {}
        self.test_attr_helpers: Dict[int, int] = {}
        self.routines = routines

        sofa_obj = SimpleNamespace(addr=0x700, short_name="sofa", hardware_name="sofa")
        room_cls = SimpleNamespace(addr=0x720, short_name="K1_room", hardware_name="K1_room")
        living_room = SimpleNamespace(addr=0x740, short_name="Living Room", hardware_name="Living Room")
        lantern_obj = SimpleNamespace(addr=0x760, short_name="brass lantern", hardware_name="brass lantern")
        player_obj = SimpleNamespace(addr=0x780, short_name="yourself", hardware_name="selfobj")

        self.story = SimpleNamespace(
            inform_version="6.41",
            all_strings={0x500: "lighted", 0x520: "OK."},
            objects=[sofa_obj, room_cls, living_room, lantern_obj, player_obj],
            objects_by_addr={
                0x700: sofa_obj,
                0x720: room_cls,
                0x740: living_room,
                0x760: lantern_obj,
                0x780: player_obj,
            },
            custom_attributes={},
            attribute_names=[],
            rule_routines=rule_routines,
            raw_data=bytes(self.data),
            ramstart=self.ramstart,
        )
        self.model = WorldModel()
        self.model.things["brass lantern"] = Thing(name="brass lantern", kind="device")
        self.model.rooms["Living Room"] = Room(name="Living Room")
        self.gv_var_info: Dict[str, tuple[str, str]] = {}
        self.gv_slot_names: Dict[int, str] = {}
        self.ram_to_table: Dict[int, object] = {}
        self.global_names: Dict[int, str] = {}
        self.ram_to_obj = {
            0x700: sofa_obj,
            0x740: living_room,
            0x760: lantern_obj,
            0x780: player_obj,
        }

    def disassemble_routine(self, addr: int, max_instructions: int = 90, strict_return: bool = True) -> List[GlulxInstruction]:
        return self.routines.get(addr, [])[:max_instructions]

    def resolve_object_name(self, op: GlulxOperand, heading: str = "") -> Optional[str]:
        if op.kind == "const" and op.val in self.ram_to_obj:
            nm = self.ram_to_obj[op.val].short_name
            return "the player" if nm == "yourself" else (f"the {nm}" if nm != "Living Room" else nm)
        return None

    def resolve_operand(self, op: GlulxOperand, stack: Optional[List[str]] = None) -> Optional[str]:
        if op.kind == "const":
            obj_nm = self.resolve_object_name(op)
            return obj_nm if obj_nm else str(op.val)
        if op.kind == "local":
            return f"local_{op.val // 4}"
        if op.kind == "stack":
            return stack.pop() if stack else "0"
        return f"ram_{op.val:x}"


class TestGlulxHolderAndPropSetters:
    def test_glulx_holder_of_and_location_of_lifted_cleanly(self) -> None:
        """HolderOf (aload local:0, 5) and LocationOf (ofclass K1_room) lift without raw fn_ calls."""
        holder_fn = 0x200
        loc_fn = 0x240
        rule_addr = 0x100
        data = bytearray(0x900)

        routines: Dict[int, List[GlulxInstruction]] = {
            holder_fn: [
                GlulxInstruction(0x200, 0x48, "aload", [GlulxOperand(9, "local", 0), GlulxOperand(1, "const", 5), GlulxOperand(9, "local", 4)]),
                GlulxInstruction(0x204, 0x23, "jnz", [GlulxOperand(9, "local", 4), GlulxOperand(1, "const", 4)]),
                GlulxInstruction(0x208, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
            loc_fn: [
                GlulxInstruction(0x240, 0x162, "callfii", [
                    GlulxOperand(2, "const", 0x400),
                    GlulxOperand(9, "local", 0),
                    GlulxOperand(2, "const", 0x720),  # K1_room
                    GlulxOperand(8, "stack", 0),
                ]),
                GlulxInstruction(0x244, 0x22, "jz", [GlulxOperand(8, "stack", 0), GlulxOperand(1, "const", 8)]),
                GlulxInstruction(0x248, 0x31, "return", [GlulxOperand(9, "local", 0)]),
            ],
            rule_addr: [
                # if the holder of the player is the sofa:
                GlulxInstruction(0x100, 0x161, "callfi", [GlulxOperand(2, "const", holder_fn), GlulxOperand(2, "const", 0x780), GlulxOperand(8, "stack", 0)]),
                GlulxInstruction(0x104, 0x25, "jne", [GlulxOperand(2, "const", 0x700), GlulxOperand(8, "stack", 0), GlulxOperand(1, "const", 6)]),
                GlulxInstruction(0x108, 0x72, "streamstr", [GlulxOperand(2, "const", 0x520)]),
                # if the location of the player is Living Room:
                GlulxInstruction(0x10C, 0x161, "callfi", [GlulxOperand(2, "const", loc_fn), GlulxOperand(2, "const", 0x780), GlulxOperand(8, "stack", 0)]),
                GlulxInstruction(0x110, 0x25, "jne", [GlulxOperand(2, "const", 0x740), GlulxOperand(8, "stack", 0), GlulxOperand(1, "const", 6)]),
                GlulxInstruction(0x114, 0x72, "streamstr", [GlulxOperand(2, "const", 0x520)]),
                GlulxInstruction(0x118, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
        }

        lifter = _DummyGlulxLifter(data, routines, rule_routines={"test_rule": rule_addr})
        assert lifter._is_holder_of_routine(holder_fn)
        assert not lifter._is_holder_of_routine(loc_fn)

        lines = lift_glulx_routine_via_cfg(lifter, "Before testing:", routines[rule_addr])
        joined = "\n".join(lines)
        assert "fn_" not in joined
        assert "__HOLDER__" not in joined
        assert "__LOCATION__" not in joined
        assert "the holder of yourself is the sofa" in joined
        assert "the location of yourself is" in joined and "Living Room" in joined

    def test_glulx_inform10_write_gproperty_wrapper_fingerprinted(self) -> None:
        """Inform 10 1-arg WriteGProperty either-or wrappers register in adj_helpers and lift to 'now ... is lit/unlit'."""
        set_lit_fn = 0x280
        set_unlit_fn = 0x2C0
        wgp_fn = 0x480
        meta_addr = 0x640
        rule_addr = 0x100
        data = bytearray(0x900)
        # Inform 10 either-or property metadata array: tag=2, attr_id=8 (light), flags=1, name_ptr=0x500 ("lighted")
        struct.pack_into(">IIII", data, meta_addr, 2, 8, 1, 0x500)

        def _make_wrapper(base: int, val: int) -> List[GlulxInstruction]:
            return [
                GlulxInstruction(base, 0x22, "jz", [GlulxOperand(9, "local", 0), GlulxOperand(1, "const", 20)]),
                GlulxInstruction(base + 4, 0x40, "copy", [GlulxOperand(1, "const", val), GlulxOperand(8, "stack", 0)]),
                GlulxInstruction(base + 8, 0x40, "copy", [GlulxOperand(2, "const", meta_addr), GlulxOperand(8, "stack", 0)]),
                GlulxInstruction(base + 12, 0x40, "copy", [GlulxOperand(9, "local", 0), GlulxOperand(8, "stack", 0)]),
                GlulxInstruction(base + 16, 0x40, "copy", [GlulxOperand(1, "const", 23), GlulxOperand(8, "stack", 0)]),
                GlulxInstruction(base + 20, 0x30, "call", [GlulxOperand(2, "const", wgp_fn), GlulxOperand(1, "const", 4), GlulxOperand(8, "stack", 0)]),
                GlulxInstruction(base + 24, 0x31, "return", [GlulxOperand(8, "stack", 0)]),
            ]

        routines: Dict[int, List[GlulxInstruction]] = {
            set_lit_fn: _make_wrapper(set_lit_fn, 1),
            set_unlit_fn: _make_wrapper(set_unlit_fn, 0),
            rule_addr: [
                GlulxInstruction(0x100, 0x161, "callfi", [GlulxOperand(2, "const", set_lit_fn), GlulxOperand(2, "const", 0x760), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x104, 0x161, "callfi", [GlulxOperand(2, "const", set_unlit_fn), GlulxOperand(2, "const", 0x760), GlulxOperand(0, "const", 0)]),
                GlulxInstruction(0x108, 0x31, "return", [GlulxOperand(0, "const", 0)]),
            ],
        }

        lifter = _DummyGlulxLifter(data, routines, rule_routines={"test_rule": rule_addr})
        lifter.discover_inform10_prop_setters()

        assert lifter.adj_helpers[set_lit_fn] == (8, False)
        assert lifter.adj_helpers[set_unlit_fn] == (8, True)
        assert lifter.write_gproperty_addr == wgp_fn

        lines = lift_glulx_routine_via_cfg(lifter, "Carry out switching on the brass lantern:", routines[rule_addr])
        joined = "\n".join(lines)
        assert "now the brass lantern is lit" in joined
        assert "now the brass lantern is unlit" in joined
