"""Regression tests for Issue #40: Inform 7 syntax validity and declaration collisions."""

from uninform.codegen import decompile_to_source
from uninform.glulx_cfg import GlulxBasicBlock, lift_glulx_routine_via_cfg
from uninform.glulx_lifter import GlulxInstruction, GlulxOperand
from uninform.model import Thing, WorldModel
from uninform.zcode_cfg import collapse_say_one_of


def test_collapse_say_one_of_does_not_orphan_outer_otherwise() -> None:
    """Nested __SOO_MODE__ inside an outer if/otherwise must not strip the outer 'if'."""
    lines = [
        "if (result of fn_1234 for 0) is 0:",
        '\tsay "Outer then."',
        "otherwise:",
        "\tif (result of fn_5678 for the baby) is 0:",
        "\t\t__SOO_MODE__:stopping",
        "\t\tif ((remainder after dividing 0 by 2) - 1) is 0:",
        '\t\t\tsay "First."',
        "\t\totherwise:",
        "\t\t\tif ((remainder after dividing 0 by 2) - 1) is 1:",
        '\t\t\t\tsay "Second."',
        "otherwise:",
        '\tsay "Outer else."',
    ]
    out = collapse_say_one_of(lines)
    assert out[0] == "if (result of fn_1234 for 0) is 0:"
    assert any(ln.strip() == 'say "[one of]First.[or]Second.[stopping]"' for ln in out)
    # Every 'otherwise:' must have a matching 'if' at the same indentation before it
    for idx, ln in enumerate(out):
        if ln.strip() == "otherwise:":
            ind = len(ln) - len(ln.lstrip("\t"))
            has_if = any(
                (len(out[k]) - len(out[k].lstrip("\t"))) == ind and out[k].lstrip("\t").startswith("if ")
                for k in range(idx - 1, -1, -1)
            )
            assert has_if, f"Orphaned otherwise at line {idx}: {out}"


def test_glulx_cfg_infinite_loop_emits_while_1_is_1() -> None:
    """Unconditional back-edge loop must emit 'while 1 is 1:', never invalid bare 'repeat:'."""
    from types import SimpleNamespace

    class _DummyGlulx:
        story = SimpleNamespace(all_strings={}, objects=[], objects_by_addr={}, raw_data=b"\x00" * 64, ramstart=0x20)
        model = WorldModel()
        gv_var_info = {}
        gv_slot_names = {}
        ram_to_table = {}
        global_names = {}
        ram_to_obj = {}
        list_get_length_addr = None
        table_rows_addr = None

        def resolve_operand(self, op, stack=None):
            return str(op.val)

    # 0x10: streamnum 42; 0x14: jump -8 (back to 0x10)
    insts = [
        GlulxInstruction(0x10, 0x71, "streamnum", [GlulxOperand(1, "const", 42)]),
        GlulxInstruction(0x14, 0x20, "jump", [GlulxOperand(1, "const", -6)]),
    ]
    lines = lift_glulx_routine_via_cfg(_DummyGlulx(), "To run test_inf:", insts)
    assert "repeat:" not in lines
    assert "while 1 is 1:" in lines


def test_codegen_animal_containment_uses_carried_by() -> None:
    """Things located in an animal (or custom kind of animal) must be 'carried by', not 'in'."""
    model = WorldModel(
        custom_kinds=[("predator", "animal")],
        things={
            "stoat": Thing(name="stoat", kind="predator"),
            "egg": Thing(name="speckled eggshell", kind="thing", location="stoat"),
        },
    )
    src = decompile_to_source(model)
    assert "carried by " in src
    assert "in the stoat" not in src.lower()


def test_codegen_an_object_and_self_named_kov_property() -> None:
    """Variables of kind 'object' use 'an object that varies'; self-named KOV properties omit 'called'."""
    model = WorldModel(
        kinds_of_value={"baby condition": ["silent", "crying"]},
        thing_kov_properties={"baby condition": "baby condition"},
        variables=[("global_61", "object", "nothing")],
        things={"baby": Thing(name="baby", kind="person", kov_properties={"baby condition": "silent"})},
    )
    src = decompile_to_source(model)
    assert "The global_61 is an object that varies." in src
    assert "A thing has a baby condition." in src
    assert "A thing has a baby condition called baby condition." not in src
    assert "The baby condition of the baby is silent." in src
