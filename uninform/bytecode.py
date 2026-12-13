"""
Backwards-compatible bytecode lifter facade.

Re-exports shared lifter types from ``uninform.lifter_common``, Glulx
disassembly and lifting from ``uninform.glulx_lifter``, and Z-code
disassembly and lifting from ``uninform.zcode_lifter``.
"""

from uninform.lifter_common import (
    LiftedRule,
    ZERO_ARG_ACTIONS,
    _INVERT_CMP,
    _TENSE_NAMES,
    _VIEWPOINT_NAMES,
    _canonicalize_scene_name,
    _conjugate_verb_tag,
    _extract_recurring_scenes_from_vph,
    _format_i7_cond,
    _match_pronoun_strings,
    _merge_say_statements,
    _parse_scene_trace_string,
    _past_participle,
)
from uninform.glulx_lifter import (
    GLULX_OPCODES,
    GlulxInstruction,
    GlulxLifter,
    GlulxOperand,
)
from uninform.zcode_lifter import (
    ZCODE_0OP_NAMES,
    ZCODE_1OP_NAMES,
    ZCODE_2OP_NAMES,
    ZCODE_EXT_NAMES,
    ZCODE_VAR_NAMES,
    ZCodeLifter,
    get_zcode_op_name,
)

__all__ = [
    "GLULX_OPCODES",
    "GlulxInstruction",
    "GlulxLifter",
    "GlulxOperand",
    "LiftedRule",
    "ZCODE_0OP_NAMES",
    "ZCODE_1OP_NAMES",
    "ZCODE_2OP_NAMES",
    "ZCODE_EXT_NAMES",
    "ZCODE_VAR_NAMES",
    "ZERO_ARG_ACTIONS",
    "ZCodeLifter",
    "get_zcode_op_name",
    "_INVERT_CMP",
    "_TENSE_NAMES",
    "_VIEWPOINT_NAMES",
    "_canonicalize_scene_name",
    "_conjugate_verb_tag",
    "_extract_recurring_scenes_from_vph",
    "_format_i7_cond",
    "_match_pronoun_strings",
    "_merge_say_statements",
    "_parse_scene_trace_string",
    "_past_participle",
]
