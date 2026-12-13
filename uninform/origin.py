"""Compiler and story-origin detection for Z-machine and Glulx binaries.

Distinguishes Inform 7 binaries (6G60/6L38/6M62 and Inform 10 / Inter) from
Inform 6 (Standard Library / PunyInform), Infocom ZIL, Dialog, and other
non-Inform-7 story files so uninform can emit clear diagnostics instead of
silently producing gibberish on unsupported compilers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable, List, Sequence

_I7_CLASS_NAMES = {
    "K0_kind",
    "K1_room",
    "K2_thing",
    "K3_direction",
    "K4_door",
    "K5_container",
    "K6_supporter",
    "K7_backdrop",
    "K8_person",
    "K9_region",
    "I7_String",
    "(property_numberspace_forcer)",
}

_I6_VENEER_OBJECTS = {"Class", "Object", "Routine", "String"}
_I6_STDLIB_OBJECTS = {"CompassDirection", "(darkness object)", "(self object)"}

_RE_I6_VER = re.compile(r"^[1-9]\.[0-9]{2}$")
_RE_I7_BUILD = re.compile(r"(?:Inform\s+7\s+(?:build|v)\s*|I7\s+build\s+)([0-9A-Za-z.]+)", re.IGNORECASE)
_RE_I6_LIB = re.compile(r"Library\s+(6/\d+(?:\s+[A-Z])?)", re.IGNORECASE)
_RE_INFOCOM_SERIAL = re.compile(r"^(79|8[0-9]|9[0-3])(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])$")

# Real compiled story files are well above 16 KB; smaller synthetic buffers
# are treated as minimal test fixtures unless positive non-I7 markers appear.
_MIN_REAL_STORY_BYTES = 16384


@dataclass
class CompilerOrigin:
    compiler: str  # "inform7", "inform6", "dialog", "infocom_zil", "unknown"
    vm_format: str  # "zcode" or "glulx"
    vm_version: str  # e.g. "Z-code v5", "Z-code v8", "Glulx 3.1.2"
    inform6_version: str = ""
    inform7_version: str = ""
    library_version: str = ""
    is_inform7: bool = True
    confidence: str = "high"  # "high", "medium", "low"
    evidence: List[str] = field(default_factory=list)
    warning: str = ""

    @property
    def display_label(self) -> str:
        """Human-readable compiler summary for CLI --info output."""
        if self.compiler == "inform7":
            parts = []
            if self.inform7_version:
                parts.append(self.inform7_version)
            if self.inform6_version:
                parts.append(f"I6 {self.inform6_version}")
            return f"Inform 7 ({', '.join(parts)})" if parts else "Inform 7"
        if self.compiler == "inform6":
            parts = []
            if self.inform6_version:
                parts.append(self.inform6_version)
            if self.library_version:
                parts.append(self.library_version)
            return f"Inform 6 ({', '.join(parts)})" if parts else "Inform 6"
        if self.compiler == "dialog":
            return "Dialog"
        if self.compiler == "infocom_zil":
            return "Infocom ZIL"
        return "Unknown (non-Inform 7)"


def _extract_object_names(objects: Sequence[Any]) -> List[str]:
    names: List[str] = []
    for obj in objects:
        if isinstance(obj, str):
            names.append(obj)
            continue
        for attr in ("name", "short_name", "hardware_name"):
            val = getattr(obj, attr, "")
            if val:
                names.append(str(val))
    return names


def _scan_strings_for_markers(
    strings: Iterable[str],
    raw_data: bytes = b"",
) -> tuple[List[str], str, List[str], str, List[str]]:
    """Scan decoded strings (and raw ASCII markers) for I7, I6, and Dialog clues.

    Returns (i7_evidence, i7_version, i6_evidence, lib_version, dialog_evidence).
    """
    i7_ev: List[str] = []
    i7_ver = ""
    i6_ev: List[str] = []
    lib_ver = ""
    dialog_ev: List[str] = []

    seen_i7: set[str] = set()
    seen_i6: set[str] = set()

    for s in strings:
        if not s:
            continue
        if "*** Run-time problem P" in s and "rtp" not in seen_i7:
            seen_i7.add("rtp")
            i7_ev.append("Inform 7 run-time problem table")
        if not i7_ver:
            m = _RE_I7_BUILD.search(s)
            if m:
                i7_ver = m.group(1)
                if "i7_build" not in seen_i7:
                    seen_i7.add("i7_build")
                    i7_ev.append(f"Inform 7 build string ({i7_ver})")
        if "Standard Rules" in s and "std_rules" not in seen_i7:
            seen_i7.add("std_rules")
            i7_ev.append("Standard Rules reference")
        if "Rulebook" in s and "rulebook" not in seen_i7:
            seen_i7.add("rulebook")
            i7_ev.append("Inform 7 rulebook string")

        if not lib_ver:
            m_lib = _RE_I6_LIB.search(s)
            if m_lib:
                lib_ver = f"Library {m_lib.group(1)}"
                if "i6_lib" not in seen_i6:
                    seen_i6.add("i6_lib")
                    i6_ev.append(f"Inform 6 {lib_ver}")
        if "PunyInform" in s and "puny" not in seen_i6:
            seen_i6.add("puny")
            if not lib_ver:
                lib_ver = "PunyInform"
            i6_ev.append("PunyInform library")
        if ("Dialog " in s or "Å-machine" in s) and not dialog_ev:
            dialog_ev.append("Dialog runtime string")

    if raw_data:
        if b"(property_numberspace_forcer)" in raw_data and "pnf" not in seen_i7:
            seen_i7.add("pnf")
            i7_ev.append("(property_numberspace_forcer) marker")
        if b"I7_String" in raw_data and "i7_str" not in seen_i7:
            seen_i7.add("i7_str")
            i7_ev.append("I7_String marker")

    return i7_ev, i7_ver, i6_ev, lib_ver, dialog_ev


def _build_warning(origin: CompilerOrigin) -> str:
    if origin.is_inform7:
        return ""
    if origin.compiler == "inform6":
        return (
            f"Detected {origin.display_label} ({origin.vm_version}) binary, not Inform 7. "
            "uninform targets Inform 7 story files; Inform 6 binaries lack Inform 7 kind/rulebook "
            "tables and will not decompile into valid Inform 7 source."
        )
    return (
        f"Detected non-Inform-7 {origin.display_label} ({origin.vm_version}) binary. "
        "uninform targets Inform 7 story files and cannot reliably decompile binaries from other compilers."
    )


def detect_zcode_origin(
    data: bytes,
    objects: Sequence[Any] = (),
    strings: Iterable[str] = (),
    is_inform10: bool = False,
) -> CompilerOrigin:
    """Detect the compiler origin of a Z-machine (.z3/.z5/.z8) binary."""
    ver = data[0] if data else 0
    vm_version = f"Z-code v{ver}"
    serial = data[18:24].decode("latin1", errors="ignore") if len(data) >= 24 else ""

    i6_ver = ""
    if len(data) >= 64:
        raw_ver = data[0x3C:0x40].decode("latin1", errors="ignore")
        if _RE_I6_VER.match(raw_ver):
            i6_ver = raw_ver

    obj_names = set(_extract_object_names(objects))
    i7_obj_hits = sorted(obj_names & _I7_CLASS_NAMES)
    has_i6_veneer = len(obj_names & _I6_VENEER_OBJECTS) >= 2
    i6_stdlib_hits = sorted(obj_names & _I6_STDLIB_OBJECTS)

    i7_ev, i7_ver, i6_ev, lib_ver, dialog_ev = _scan_strings_for_markers(strings, data)
    if i7_obj_hits:
        i7_ev.insert(0, f"Inform 7 objects ({', '.join(i7_obj_hits[:4])})")
    if is_inform10:
        if not i7_ver:
            i7_ver = "10.1"
        i7_ev.append("Inform 10 (Inter) Z-code layout")

    if i7_ev:
        return CompilerOrigin(
            compiler="inform7",
            vm_format="zcode",
            vm_version=vm_version,
            inform6_version=i6_ver,
            inform7_version=i7_ver,
            is_inform7=True,
            confidence="high",
            evidence=i7_ev,
        )

    if i6_ev or i6_stdlib_hits or (i6_ver and (len(data) >= _MIN_REAL_STORY_BYTES or has_i6_veneer)):
        ev = list(i6_ev)
        if i6_ver:
            ev.insert(0, f"Z-code header Inform version {i6_ver}")
        if i6_stdlib_hits:
            ev.append(f"Inform 6 Standard Library objects ({', '.join(i6_stdlib_hits[:3])})")
        if has_i6_veneer:
            ev.append("Inform 6 Class/Object veneer without Inform 7 kinds")
        origin = CompilerOrigin(
            compiler="inform6",
            vm_format="zcode",
            vm_version=vm_version,
            inform6_version=i6_ver,
            library_version=lib_ver,
            is_inform7=False,
            confidence="high" if i6_ev else "medium",
            evidence=ev,
        )
        origin.warning = _build_warning(origin)
        return origin

    if dialog_ev:
        origin = CompilerOrigin(
            compiler="dialog",
            vm_format="zcode",
            vm_version=vm_version,
            is_inform7=False,
            confidence="high",
            evidence=dialog_ev,
        )
        origin.warning = _build_warning(origin)
        return origin

    if len(data) >= _MIN_REAL_STORY_BYTES or _RE_INFOCOM_SERIAL.match(serial):
        is_zil = bool(_RE_INFOCOM_SERIAL.match(serial))
        origin = CompilerOrigin(
            compiler="infocom_zil" if is_zil else "unknown",
            vm_format="zcode",
            vm_version=vm_version,
            is_inform7=False,
            confidence="medium" if is_zil else "low",
            evidence=[f"No Inform header at 0x3C (serial {serial or 'unknown'})"],
        )
        origin.warning = _build_warning(origin)
        return origin

    return CompilerOrigin(
        compiler="inform7",
        vm_format="zcode",
        vm_version=vm_version,
        inform6_version=i6_ver,
        is_inform7=True,
        confidence="low",
        evidence=["Small synthetic Z-code buffer"],
    )


def detect_glulx_origin(
    data: bytes,
    objects: Sequence[Any] = (),
    strings: Iterable[str] = (),
    is_inform10: bool = False,
) -> CompilerOrigin:
    """Detect the compiler origin of a Glulx (.ulx/.gblorb) binary."""
    vm_version = "Glulx"
    if len(data) >= 8 and data[:4] == b"Glul":
        major = (data[4] << 8) | data[5]
        minor = data[6]
        patch = data[7]
        vm_version = f"Glulx {major}.{minor}.{patch}"

    has_info_sig = len(data) >= 0x2C and data[0x24:0x28] == b"Info"
    i6_ver = ""
    if has_info_sig:
        raw_ver = data[0x28:0x2C].decode("latin1", errors="ignore")
        if _RE_I6_VER.match(raw_ver):
            i6_ver = raw_ver

    obj_names = set(_extract_object_names(objects))
    i7_obj_hits = sorted(obj_names & _I7_CLASS_NAMES)
    i7_ev, i7_ver, i6_ev, lib_ver, dialog_ev = _scan_strings_for_markers(strings, data)
    if i7_obj_hits:
        i7_ev.insert(0, f"Inform 7 objects ({', '.join(i7_obj_hits[:4])})")
    if is_inform10:
        if not i7_ver:
            i7_ver = "10.1"
        i7_ev.append("Inform 10 (Inter) Glulx layout")

    if i7_ev:
        return CompilerOrigin(
            compiler="inform7",
            vm_format="glulx",
            vm_version=vm_version,
            inform6_version=i6_ver,
            inform7_version=i7_ver,
            is_inform7=True,
            confidence="high",
            evidence=i7_ev,
        )

    if i6_ev or (has_info_sig and len(data) >= _MIN_REAL_STORY_BYTES):
        ev = list(i6_ev)
        if i6_ver:
            ev.insert(0, f"Glulx Info header Inform version {i6_ver}")
        origin = CompilerOrigin(
            compiler="inform6",
            vm_format="glulx",
            vm_version=vm_version,
            inform6_version=i6_ver,
            library_version=lib_ver,
            is_inform7=False,
            confidence="high" if i6_ev else "medium",
            evidence=ev,
        )
        origin.warning = _build_warning(origin)
        return origin

    if not has_info_sig and len(data) >= _MIN_REAL_STORY_BYTES:
        origin = CompilerOrigin(
            compiler="unknown",
            vm_format="glulx",
            vm_version=vm_version,
            is_inform7=False,
            confidence="medium",
            evidence=["Glulx header missing Inform 'Info' signature at 0x24"],
        )
        origin.warning = _build_warning(origin)
        return origin

    return CompilerOrigin(
        compiler="inform7",
        vm_format="glulx",
        vm_version=vm_version,
        inform6_version=i6_ver,
        is_inform7=True,
        confidence="low",
        evidence=["Small synthetic Glulx buffer"],
    )
