"""Regression tests for Issue #44: 6G60 DB_Rule preamble stripping, GProperty OBJECT_TY=9, RemoveFromPlay, and article printers."""

from pathlib import Path
from types import SimpleNamespace

from uninform.codegen import decompile_to_source
from uninform.zcode import parse_zcode


def test_zcode_v8_roundtrip_remove_and_article_printers(tmp_path: Path):
    """Compile an Inform 7 v8 story with remove-from-play, printed name change, and article interpolations; verify clean roundtrip."""
    from tests.test_zcode import compile_z8_story

    src = """"Test44" by "Tester"

The Glade is a room.
The pebble is a thing in the Glade.
The moss is a thing in the Glade.

Instead of examining the pebble:
\tnow the printed name of the pebble is "shiny pebble";
\tsay "You see [the pebble] beside [the moss].";
\tremove the moss from play.
"""
    z8_path = compile_z8_story(src, tmp_path / "orig")
    decomp = decompile_to_source(parse_zcode(z8_path.read_bytes()))

    assert "remove " in decomp.lower() and "from play" in decomp.lower()
    assert "short_name" not in decomp
    z8_rebuilt = compile_z8_story(decomp, tmp_path / "rebuilt")
    assert z8_rebuilt.exists() and z8_rebuilt.stat().st_size > 0


def test_issue44_structural_guards():
    """Verify 6G60 OBJECT_TY=9, dynamic DB_Rule boundary, and article-wrapped fn_XXXX handling are present."""
    import uninform.zcode_cfg as zc
    import uninform.zcode_lifter as zl

    lifter_src = Path(zl.__file__).read_text(encoding="utf-8")
    cfg_src = Path(zc.__file__).read_text(encoding="utf-8")

    assert "zi_w.ops[1] in (9, 10)" in lifter_src
    assert "zi.ops[1] in (9, 10)" in cfg_src
    assert "c_args[0] in (9, 10)" in cfg_src
    assert "_m_db_dyn" in lifter_src
    assert "is_6g60_psn" in lifter_src
    assert 'if p_n == "short_name":' in cfg_src
    assert "(?!result of )" in cfg_src
