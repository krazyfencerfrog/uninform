"""Self-contained unit tests for uninform core features (Blorb media, Glulx CFG, lint, CLI)."""

from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

from uninform.blorb import parse_blorb
from uninform.bytecode import GlulxInstruction, GlulxLifter, GlulxOperand
from uninform.codegen import decompile_to_source
from uninform.glulx_cfg import lift_glulx_routine_via_cfg
from uninform.lint import validate_i7_source
from uninform.model import Room, StoryMetadata, Thing, WorldModel
from uninform.package import export_project_bundle


REPO_ROOT = Path(__file__).resolve().parent.parent


def _chunk(ctype: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) % 2 == 1 else b""
    return ctype + struct.pack(">I", len(payload)) + payload + pad


def test_blorb_aiff_header_rdes_and_reso(tmp_path):
    """Verify Blorb preserves nested FORM-AIFF headers and parses RDes alt-text & Reso."""
    png1 = b"\x89PNG\r\n\x1a\ncover"
    png3 = b"\x89PNG\r\n\x1a\nfig3"
    aiff_inner = b"AIFFCOMM\x00\x00\x00\x04test"
    aiff_chunk = b"FORM" + struct.pack(">I", len(aiff_inner)) + aiff_inner
    zcod = b"\x08" + b"\x00" * 63

    d1 = b"A glowing lantern"
    rdes = struct.pack(">I", 1) + struct.pack(">4sII", b"Pict", 3, len(d1)) + d1
    reso = struct.pack(">6I", 600, 400, 300, 200, 1200, 800)
    fspc = struct.pack(">I", 1)

    c_fspc, c_rdes, c_reso = _chunk(b"Fspc", fspc), _chunk(b"RDes", rdes), _chunk(b"Reso", reso)
    c_zcod, c_png1, c_png3 = _chunk(b"ZCOD", zcod), _chunk(b"PNG ", png1), _chunk(b"PNG ", png3)
    c_aiff = aiff_chunk + (b"\x00" if len(aiff_chunk) % 2 == 1 else b"")

    ridx_sz = 8 + 4 + 4 * 12
    o_z = 12 + ridx_sz + len(c_fspc) + len(c_rdes) + len(c_reso)
    o_p1 = o_z + len(c_zcod)
    o_p3 = o_p1 + len(c_png1)
    o_a = o_p3 + len(c_png3)
    ridx = (
        struct.pack(">I", 4)
        + struct.pack(">4sII", b"Exec", 0, o_z)
        + struct.pack(">4sII", b"Pict", 1, o_p1)
        + struct.pack(">4sII", b"Pict", 3, o_p3)
        + struct.pack(">4sII", b"Snd ", 4, o_a)
    )
    body = b"IFRS" + _chunk(b"RIdx", ridx) + c_fspc + c_rdes + c_reso + c_zcod + c_png1 + c_png3 + c_aiff
    pkg = parse_blorb(b"FORM" + struct.pack(">I", len(body)) + body)

    assert pkg.frontispiece_num == 1
    assert pkg.resource_descriptions == {("Pict", 3): "A glowing lantern"}
    assert pkg.resolution_info["standard_window"] == (600, 400)
    aiff_res = next(r for r in pkg.resources if r.number == 4)
    assert aiff_res.extension == ".aiff"
    assert aiff_res.data[:4] == b"FORM" and aiff_res.data[8:12] == b"AIFF"

    wm = WorldModel(
        metadata=StoryMetadata(title="Media Demo", author="Test"),
        has_cover_art=True,
        figures=[(3, "Figure 3.png", "A glowing lantern")],
        sounds=[(4, "Sound 4.aiff", None)],
    )
    inf_dir, mat_dir = export_project_bundle(wm, tmp_path, blorb_pkg=pkg)
    src = (inf_dir / "Source" / "story.ni").read_text(encoding="utf-8")
    assert "Release along with cover art." in src
    assert 'Figure of Figure 3 is the file "Figure 3.png". [A glowing lantern]' in src
    assert (mat_dir / "Sounds" / "Sound 4.aiff").read_bytes()[:4] == b"FORM"


def test_glulx_cfg_if_otherwise_and_glk():
    """Verify Glulx CFG reconstructs structured if/otherwise branches and Glk calls."""
    gl = object.__new__(GlulxLifter)
    gl.story = SimpleNamespace(all_strings={0x1000: "The lamp flickers.", 0x2000: "Total darkness."})
    gl.ram_to_var = {0x500: "lamp_charge"}
    gl.ram_to_obj = {}
    gl.score_ram_addr = None

    C = lambda v: GlulxOperand(1, "const", v)
    R = lambda v: GlulxOperand(5, "ram", v)
    insts = [
        GlulxInstruction(0x10, 0x22, "jz", [R(0x500), C(8)]),
        GlulxInstruction(0x14, 0x71, "streamstr", [C(0x1000)]),
        GlulxInstruction(0x18, 0x20, "jump", [C(6)]),
        GlulxInstruction(0x1A, 0x71, "streamstr", [C(0x2000)]),
        GlulxInstruction(0x1E, 0x31, "return", [C(0)]),
    ]
    out = lift_glulx_routine_via_cfg(gl, "Every turn", insts)
    assert out == [
        "if lamp_charge is 0:",
        '\tsay "Total darkness."',
        "otherwise:",
        '\tsay "The lamp flickers."',
    ]


def test_lint_validates_clean_model():
    """Verify static compile-readiness linter passes clean generated Inform 7 source."""
    wm = WorldModel(
        metadata=StoryMetadata(title="Lint Demo", author="Test"),
        rooms={"Foyer": Room(name="Foyer", description="A quiet foyer.")},
        things={"brass key": Thing(name="brass key", location="Foyer")},
    )
    src = decompile_to_source(wm)
    report = validate_i7_source(src, "lint_demo.ni")
    assert report.is_clean, f"Unexpected lint issues: {report.issue_counts}"


def test_cli_version():
    """Verify `python -m uninform --version` runs cleanly."""
    res = subprocess.run([sys.executable, "-m", "uninform", "--version"], capture_output=True, text=True)
    assert res.returncode == 0
    assert "uninform" in res.stdout
