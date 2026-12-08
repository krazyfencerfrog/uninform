import pytest
from uninform.model import Table, TableColumn, WorldModel
from uninform.codegen import decompile_to_source
from uninform.tables import infer_col_kind_and_normalize


def test_infer_col_kind_and_normalize():
    # Numbers
    kind, vals = infer_col_kind_and_normalize(["1", "2", "3", "--"])
    assert kind == "number"
    assert vals == ["1", "2", "3", "--"]

    # Texts
    kind, vals = infer_col_kind_and_normalize(['"apple"', '"banana"', "--"])
    assert kind == "text"
    assert vals == ['"apple"', '"banana"', "--"]

    # Mixed with unquoted text
    kind, vals = infer_col_kind_and_normalize(["Hello world", "123", "--"])
    assert kind == "text"
    assert vals == ['"Hello world"', '"123"', "--"]


def test_table_codegen():
    model = WorldModel()
    tab = Table(
        name="Table of Daily Specials",
        columns=[
            TableColumn(name="specials_item", col_type="text", values=['"Soup"', '"Salad"']),
            TableColumn(name="specials_price", col_type="number", values=["5", "7"])
        ]
    )
    model.tables.append(tab)

    src = decompile_to_source(model)
    assert "Table of Daily Specials" in src
    assert "specials_item (text)\tspecials_price (number)" in src
    assert '"Soup"\t5' in src
    assert '"Salad"\t7' in src


from uninform.compiler import resolve_toolchain_paths

_NI_BIN, _, _I6_BIN = resolve_toolchain_paths()


@pytest.mark.skipif(_NI_BIN is None or _I6_BIN is None, reason="Inform 7 toolchain not found")
def test_table_glulx_extraction_sentinels(tmp_path):
    """Verify that Glulx table extraction normalizes TABLE_NOVALUE (0xdeadce11) into '--' and respects COL_HSIZE."""
    from uninform.compiler import compile_source
    from uninform.glulx import parse_glulx
    from uninform.tables import extract_tables_from_glulx

    src = """\"Table Test\" by Author

The Parlor is a room. \"A quiet parlor.\"
The player is in the Parlor.

Table of Greetings
name (text)\tgreeting (text)\tage (number)
\"Alice\"\t\"Hello\"\t30
\"Bob\"\t--\t25
--\t\"Hi\"\t--
"""
    ulx_path = compile_source(src, build_dir=tmp_path / "tab_test")
    story = parse_glulx(ulx_path.read_bytes())
    tables = extract_tables_from_glulx(story)

    greetings_tab = next((t for t in tables if t.name == "Table of Greetings"), None)
    assert greetings_tab is not None
    assert len(greetings_tab.columns) == 3

    # Col 0 (name): Alice, Bob, --
    assert greetings_tab.columns[0].values == ['"Alice"', '"Bob"', '--']
    # Col 1 (greeting): Hello, --, Hi
    assert greetings_tab.columns[1].values == ['"Hello"', '--', '"Hi"']
    # Col 2 (age): 30, 25, --
    assert greetings_tab.columns[2].values == ['30', '25', '--']
    # Verify no raw sentinel numbers leak through
    for col in greetings_tab.columns:
        assert '3735932433' not in col.values


def test_table_of_rankings_normalization():
    """Verify _normalize_table_column_names renames Table of Rankings columns to Score/Rank."""
    from uninform.tables import _normalize_table_column_names

    cols = [
        TableColumn(name="rankings_c0", col_type="number", values=["0", "5", "15"]),
        TableColumn(name="rankings_c1", col_type="text", values=['"Apprentice"', '"Journeyman"', '"Master"']),
    ]
    _normalize_table_column_names("Table of Rankings", cols)
    assert [c.name for c in cols] == ["Score", "Rank"]

    model = WorldModel()
    model.tables.append(Table(name="Table of Rankings", columns=cols))
    src = decompile_to_source(model)
    assert "Table of Rankings" in src
    assert "Score (number)\tRank (text)" in src
    assert '15\t"Master"' in src





