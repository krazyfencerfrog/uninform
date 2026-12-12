import struct
from pathlib import Path
import pytest
from uninform.blorb import parse_blorb, is_blorb, BlorbError, detect_image_extension, get_resource_extension


def test_is_blorb_detection():
    assert not is_blorb(b"")
    assert not is_blorb(b"Glul\x00\x03\x01\x02")
    fake_blorb = b"FORM\x00\x00\x00\x04IFRS"
    assert is_blorb(fake_blorb)


def test_parse_blorb_minimal_glulx():
    glulx_payload = b"Glul\x00\x03\x01\x00" + b"\x00" * 32
    glul_chunk = b"GLUL" + struct.pack(">I", len(glulx_payload)) + glulx_payload
    form_len = 4 + len(glul_chunk)
    blorb_data = b"FORM" + struct.pack(">I", form_len) + b"IFRS" + glul_chunk

    assert is_blorb(blorb_data)
    pkg = parse_blorb(blorb_data)
    assert pkg.story_format == "glulx"
    assert pkg.story_data == glulx_payload


def test_parse_blorb_with_metadata():
    glulx_payload = b"Glul\x00\x03\x01\x00" + b"\x00" * 32
    glul_chunk = b"GLUL" + struct.pack(">I", len(glulx_payload)) + glulx_payload

    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<ifindex version="1.0" xmlns="http://babel.ifarchive.org/protocol/iFiction/">
    <story>
        <bibliographic>
            <title>The Lost Temple</title>
            <author>Jane Explorer</author>
            <headline>A Pulp Adventure</headline>
        </bibliographic>
    </story>
</ifindex>"""
    xml_bytes = xml_text.encode("utf-8")
    ifmd_chunk = b"IFmd" + struct.pack(">I", len(xml_bytes)) + xml_bytes
    if len(xml_bytes) % 2 == 1:
        ifmd_chunk += b"\x00"

    form_len = 4 + len(glul_chunk) + len(ifmd_chunk)
    blorb_data = b"FORM" + struct.pack(">I", form_len) + b"IFRS" + glul_chunk + ifmd_chunk

    pkg = parse_blorb(blorb_data)
    assert pkg.story_format == "glulx"
    assert pkg.metadata.get("title") == "The Lost Temple"
    assert pkg.metadata.get("author") == "Jane Explorer"
    assert pkg.metadata.get("headline") == "A Pulp Adventure"


def test_parse_blorb_with_ridx_and_fspc():
    # Build synthetic Blorb with RIdx (Exec + Pict + Snd) and Fspc
    glulx_payload = b"Glul\x00\x03\x01\x00" + b"\x00" * 32
    png_payload = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20
    ogg_payload = b"OggS" + b"\x00" * 20

    # Chunks:
    # 0..11: FORM ... IFRS header (12 bytes)
    # Chunk 1: Fspc (4 bytes payload: resource 1)
    fspc_payload = struct.pack(">I", 1)
    fspc_chunk = b"Fspc" + struct.pack(">I", len(fspc_payload)) + fspc_payload
    # Chunk 2: GLUL chunk
    glul_chunk = b"GLUL" + struct.pack(">I", len(glulx_payload)) + glulx_payload
    # Chunk 3: PNG chunk
    png_chunk = b"PNG " + struct.pack(">I", len(png_payload)) + png_payload
    # Chunk 4: OGGV chunk
    ogg_chunk = b"OGGV" + struct.pack(">I", len(ogg_payload)) + ogg_payload

    # Offsets from start of file:
    # Header: 12
    # RIdx chunk header: 8 bytes
    # RIdx data: 4 bytes (count) + 3 * 12 bytes = 40 bytes
    # Total RIdx chunk = 48 bytes
    ridx_len = 4 + 3 * 12
    fspc_offset = 12 + 8 + ridx_len
    glul_offset = fspc_offset + len(fspc_chunk)
    png_offset = glul_offset + len(glul_chunk)
    ogg_offset = png_offset + len(png_chunk)

    ridx_payload = struct.pack(">I", 3)
    ridx_payload += struct.pack(">4sII", b"Exec", 0, glul_offset)
    ridx_payload += struct.pack(">4sII", b"Pict", 1, png_offset)
    ridx_payload += struct.pack(">4sII", b"Snd ", 2, ogg_offset)
    ridx_chunk = b"RIdx" + struct.pack(">I", len(ridx_payload)) + ridx_payload

    body = ridx_chunk + fspc_chunk + glul_chunk + png_chunk + ogg_chunk
    blorb_data = b"FORM" + struct.pack(">I", 4 + len(body)) + b"IFRS" + body

    pkg = parse_blorb(blorb_data)
    assert pkg.story_format == "glulx"
    assert pkg.story_data == glulx_payload
    assert pkg.frontispiece_num == 1
    assert pkg.cover_image == png_payload
    assert len(pkg.resources) == 3

    exec_res = next(r for r in pkg.resources if r.is_executable)
    assert exec_res.number == 0
    assert exec_res.chunk_type == "GLUL"
    assert exec_res.extension == ".ulx"

    pict_res = next(r for r in pkg.resources if r.is_picture)
    assert pict_res.number == 1
    assert pict_res.chunk_type == "PNG "
    assert pict_res.extension == ".png"

    snd_res = next(r for r in pkg.resources if r.is_sound)
    assert snd_res.number == 2
    assert snd_res.chunk_type == "OGGV"
    assert snd_res.extension == ".ogg"


def test_parse_blorb_error_handling():
    with pytest.raises(BlorbError, match="too small"):
        parse_blorb(b"short")

    with pytest.raises(BlorbError, match="Not a Blorb"):
        parse_blorb(b"FORM\x00\x00\x00\x04XXXX")

    with pytest.raises(BlorbError, match="No executable story"):
        # Valid Blorb container but no GLUL/ZCOD/Exec
        empty_blorb = b"FORM\x00\x00\x00\x04IFRS"
        parse_blorb(empty_blorb)




def test_batch11_blorb_metadata_roundtrip():
    """Batch 11 (#8): Verify Blorb IFmd metadata (title, author, headline, genre, release, description, IFID) emits cleanly."""
    import struct
    from uninform.analyzer import StoryAnalyzer
    from uninform.codegen import decompile_to_source
    from uninform.glulx import GlulxStory

    xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<ifindex version="1.0" xmlns="http://babel.ifarchive.org/protocol/iFiction/">'
        b'<story>'
        b'<identification><ifid>12345678-1234-1234-1234-1234567890AB</ifid></identification>'
        b'<bibliographic>'
        b'<title>Blorb Odyssey</title>'
        b'<author>Krazy</author>'
        b'<headline>A Blorb Metadata Test</headline>'
        b'<genre>Sci-Fi</genre>'
        b'<description>Verifies Treaty of Babel metadata roundtripping.</description>'
        b'</bibliographic>'
        b'<releases><attached><release><version>4</version></release></attached></releases>'
        b'</story>'
        b'</ifindex>'
    )
    # Build minimal Glulx executable chunk with release_number = 4 at offset 0x34
    glul_payload = bytearray(0x40)
    glul_payload[0:4] = b"Glul"
    struct.pack_into(">H", glul_payload, 0x34, 4)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        pad = b"\x00" if len(payload) % 2 == 1 else b""
        return tag + struct.pack(">I", len(payload)) + payload + pad

    ridx_payload = struct.pack(">I", 1) + b"Exec" + struct.pack(">II", 0, 12 + 8 + 16)
    body = b"IFRS" + _chunk(b"RIdx", ridx_payload) + _chunk(b"GLUL", bytes(glul_payload)) + _chunk(b"IFmd", xml)
    blorb_bytes = b"FORM" + struct.pack(">I", len(body)) + body

    blorb = parse_blorb(blorb_bytes)
    assert blorb.metadata.get("title") == "Blorb Odyssey"
    assert blorb.metadata.get("author") == "Krazy"
    assert blorb.metadata.get("headline") == "A Blorb Metadata Test"
    assert blorb.metadata.get("genre") == "Sci-Fi"
    assert blorb.metadata.get("ifid") == "12345678-1234-1234-1234-1234567890AB"

    story = GlulxStory(
        version=0x00030102,
        ramstart=0x40,
        extstart=0x40,
        endmem=0x40,
        stringtable=0,
        inform_version="6.36",
        release=4,
        serial="261212",
        objects=[],
        objects_by_addr={},
        common_props={},
        indiv_props={},
        attribute_names={},
        action_names={},
        rule_strings=[],
        all_strings={},
        raw_data=bytes(glul_payload),
    )
    model = StoryAnalyzer(story, blorb=blorb).analyze()
    assert model.metadata.release_number == 4
    src = decompile_to_source(model)
    assert '"Blorb Odyssey" by Krazy' in src
    assert 'The story headline is "A Blorb Metadata Test".' in src
    assert 'The story genre is "Sci-Fi".' in src
    assert "The release number is 4." in src
    assert 'The story description is "Verifies Treaty of Babel metadata roundtripping.".' in src
