"""Unit and regression tests for compiler/origin detection and Z5 diagnostics (#30)."""

from pathlib import Path
import struct
import subprocess
import sys

import pytest

from uninform.codegen import decompile_to_source
from uninform.model import StoryMetadata, WorldModel
from uninform.origin import CompilerOrigin, detect_glulx_origin, detect_zcode_origin


def _make_zcode_header(
    version: int = 5,
    size: int = 32768,
    serial: bytes = b"260101",
    i6_ver: bytes = b"6.31",
) -> bytearray:
    buf = bytearray(size)
    buf[0] = version
    struct.pack_into(">H", buf, 2, 1)  # release
    struct.pack_into(">H", buf, 4, 0x1000)  # high_mem
    struct.pack_into(">H", buf, 6, 0x1000)  # init_pc
    struct.pack_into(">H", buf, 8, 0x0800)  # dict
    struct.pack_into(">H", buf, 10, 0x0200)  # obj table
    struct.pack_into(">H", buf, 12, 0x0100)  # globals
    struct.pack_into(">H", buf, 14, 0x0800)  # static_mem
    buf[18:24] = serial[:6].ljust(6, b"0")
    if i6_ver:
        buf[0x3C:0x40] = i6_ver[:4]
    return buf


def _make_glulx_header(
    size: int = 32768,
    info_sig: bytes = b"Info",
    i6_ver: bytes = b"6.36",
) -> bytearray:
    buf = bytearray(size)
    buf[0:4] = b"Glul"
    buf[4:8] = bytes([0, 3, 1, 2])  # Glulx 3.1.2
    struct.pack_into(">I", buf, 8, 0x1000)  # ramstart
    struct.pack_into(">I", buf, 12, size)  # extstart
    struct.pack_into(">I", buf, 16, size)  # endmem
    if info_sig:
        buf[0x24:0x28] = info_sig[:4]
    if i6_ver:
        buf[0x28:0x2C] = i6_ver[:4]
    return buf


class TestZCodeOriginDetection:
    def test_detects_inform7_z8_with_build_string(self) -> None:
        buf = bytes(_make_zcode_header(version=8, i6_ver=b"6.33"))
        origin = detect_zcode_origin(
            buf,
            objects=["Class", "Object", "K1_room", "K2_thing"],
            strings=["Inform 7 build 6M62", "*** Run-time problem P10"],
        )
        assert origin.compiler == "inform7"
        assert origin.is_inform7 is True
        assert origin.vm_format == "zcode"
        assert origin.vm_version == "Z-code v8"
        assert origin.inform6_version == "6.33"
        assert origin.inform7_version == "6M62"
        assert origin.warning == ""

    def test_detects_inform7_z5_with_kind_objects(self) -> None:
        buf = bytes(_make_zcode_header(version=5, i6_ver=b"6.31"))
        origin = detect_zcode_origin(
            buf,
            objects=["K1_room", "K2_thing"],
            strings=["Standard Rules"],
        )
        assert origin.compiler == "inform7"
        assert origin.is_inform7 is True
        assert origin.vm_version == "Z-code v5"
        assert origin.warning == ""

    def test_detects_inform6_z5_and_warns(self) -> None:
        buf = bytes(_make_zcode_header(version=5, i6_ver=b"6.31"))
        origin = detect_zcode_origin(
            buf,
            objects=["Class", "Object", "Routine", "String", "compass"],
            strings=["Release 1 / Serial number 070929 / Inform v6.31 Library 6/11 S"],
        )
        assert origin.compiler == "inform6"
        assert origin.is_inform7 is False
        assert origin.inform6_version == "6.31"
        assert origin.library_version == "Library 6/11 S"
        assert "Inform 6" in origin.warning
        assert "Z-code v5" in origin.warning

    def test_inform6_stdlib_objects_not_misclassified_as_inform7(self) -> None:
        """Inform 6 Standard Library includes (Inform Parser), CompassDirection, (darkness object)."""
        buf = bytes(_make_zcode_header(version=5, i6_ver=b"6.30"))
        origin = detect_zcode_origin(
            buf,
            objects=["Class", "Object", "CompassDirection", "(darkness object)", "(self object)", "(Inform Parser)"],
            strings=["Inform v", "Library error"],
        )
        assert origin.compiler == "inform6"
        assert origin.is_inform7 is False
        assert "Inform 6" in origin.warning

    def test_detects_punyinform_z5(self) -> None:
        buf = bytes(_make_zcode_header(version=5, i6_ver=b"6.41"))
        origin = detect_zcode_origin(
            buf,
            objects=["Class", "Object"],
            strings=["PunyInform v5.0"],
        )
        assert origin.compiler == "inform6"
        assert origin.is_inform7 is False
        assert origin.library_version == "PunyInform"
        assert origin.warning != ""

    def test_detects_infocom_zil_z3(self) -> None:
        buf = bytes(_make_zcode_header(version=3, serial=b"840726", i6_ver=b"\x00\x00\x00\x00"))
        origin = detect_zcode_origin(buf, objects=["West of House"], strings=["ZORK I"])
        assert origin.compiler == "infocom_zil"
        assert origin.is_inform7 is False
        assert origin.vm_version == "Z-code v3"
        assert "Infocom ZIL" in origin.warning

    def test_detects_dialog_z5(self) -> None:
        buf = bytes(_make_zcode_header(version=5, i6_ver=b"\x00\x00\x00\x00"))
        origin = detect_zcode_origin(buf, objects=[], strings=["Compiled with Dialog 0m/03"])
        assert origin.compiler == "dialog"
        assert origin.is_inform7 is False
        assert "Dialog" in origin.warning

    def test_small_synthetic_zcode_buffer_stays_permissive(self) -> None:
        buf = bytes(_make_zcode_header(version=5, size=256, i6_ver=b"\x00\x00\x00\x00"))
        origin = detect_zcode_origin(buf, objects=[], strings=[])
        assert origin.is_inform7 is True
        assert origin.confidence == "low"
        assert origin.warning == ""


class TestGlulxOriginDetection:
    def test_detects_inform7_glulx_v10(self) -> None:
        buf = bytes(_make_glulx_header(i6_ver=b"6.42"))
        origin = detect_glulx_origin(
            buf,
            objects=["K1_room"],
            strings=["Inform 7 v10.1.2"],
            is_inform10=True,
        )
        assert origin.compiler == "inform7"
        assert origin.is_inform7 is True
        assert origin.vm_version == "Glulx 3.1.2"
        assert origin.inform6_version == "6.42"
        assert origin.inform7_version == "10.1.2"
        assert origin.warning == ""

    def test_detects_inform6_glulx_and_warns(self) -> None:
        buf = bytes(_make_glulx_header(i6_ver=b"6.36"))
        origin = detect_glulx_origin(
            buf,
            objects=["Class", "Object"],
            strings=["Inform v6.36 Library 6/11"],
        )
        assert origin.compiler == "inform6"
        assert origin.is_inform7 is False
        assert origin.library_version == "Library 6/11"
        assert "Inform 6" in origin.warning

    def test_detects_non_inform_glulx(self) -> None:
        buf = bytes(_make_glulx_header(info_sig=b"\x00\x00\x00\x00", i6_ver=b""))
        origin = detect_glulx_origin(buf, objects=[], strings=[])
        assert origin.compiler == "unknown"
        assert origin.is_inform7 is False
        assert "non-Inform-7" in origin.warning


class TestWarningOutputAndCLI:
    def test_codegen_emits_warning_comment_header(self) -> None:
        model = WorldModel(
            metadata=StoryMetadata(
                title="Test",
                author="Tester",
                compiler="inform6",
                compiler_warning="Detected Inform 6 (6.31) binary, not Inform 7.",
            )
        )
        src = decompile_to_source(model)
        assert src.startswith("[WARNING: Detected Inform 6 (6.31) binary, not Inform 7.]\n")

    def test_cli_warns_on_stderr_and_info_for_inform6_z5(self, tmp_path: Path) -> None:
        # Build a valid minimal Inform 6 Z5 binary (>= 16 KB) so parse_zcode parses cleanly
        buf = _make_zcode_header(version=5, size=20480, i6_ver=b"6.31")
        # Minimal empty dictionary at 0x0800
        buf[0x0800] = 0  # 0 separators
        buf[0x0801] = 9  # entry length
        struct.pack_into(">H", buf, 0x0802, 0)  # 0 entries
        z5_path = tmp_path / "sample_i6.z5"
        z5_path.write_bytes(bytes(buf))

        info_res = subprocess.run(
            [sys.executable, "-m", "uninform", str(z5_path), "--info"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert info_res.returncode == 0
        assert "Compiler: inform6 / I6 6.31" in info_res.stdout
        assert "Warning:" in info_res.stdout

        dec_res = subprocess.run(
            [sys.executable, "-m", "uninform", str(z5_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert dec_res.returncode == 0
        assert "Warning:" in dec_res.stderr
        assert "[WARNING:" in dec_res.stdout
        assert "Story rule at" not in dec_res.stdout
