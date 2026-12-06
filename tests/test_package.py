"""
Tests for standalone Inform 7 project bundle exporter and packager.
"""

from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import pytest

from uninform.cli import load_model
from uninform.compiler import compile_source
from uninform.model import WorldModel, StoryMetadata
from uninform.package import (
    sanitize_project_name,
    extract_uuid,
    generate_settings_plist,
    count_bundle_assets,
    export_project_bundle,
    UUID_REGEX
)




def test_sanitize_project_name():
    assert sanitize_project_name("The Airport") == "The Airport"
    assert sanitize_project_name("Rover: A Dog's Tale/Day?") == "Rover A Dog's TaleDay"
    assert sanitize_project_name('Test "Quoted" <Name> | Fun*') == "Test Quoted Name Fun"
    assert sanitize_project_name("...Hidden...") == "Hidden"
    assert sanitize_project_name("   ") == "Story"
    assert sanitize_project_name("Untitled") == "Story"
    assert sanitize_project_name("") == "Story"


def test_extract_uuid():
    # 1. From model metadata
    model = WorldModel()
    model.metadata.ifid = "UUID://CAB7B44A-5A2A-406A-850C-4C97AE60C171//"
    assert extract_uuid(model) == "CAB7B44A-5A2A-406A-850C-4C97AE60C171"

    model.metadata.ifid = "12345678-ABCD-EF01-2345-6789ABCDEF01"
    assert extract_uuid(model) == "12345678-ABCD-EF01-2345-6789ABCDEF01"

    # 2. From raw story data fallback
    empty_model = WorldModel()
    story_bytes = b"junk header UUID://98765432-1111-2222-3333-444455556666// trailing junk"
    assert extract_uuid(empty_model, story_data=story_bytes) == "98765432-1111-2222-3333-444455556666"

    # 3. Random UUID fallback
    fresh_uuid = extract_uuid(empty_model)
    assert UUID_REGEX.match(fresh_uuid) is not None


def test_generate_settings_plist():
    glulx_plist = generate_settings_plist("glulx")
    root = ET.fromstring(glulx_plist)
    dict_elem = root.find("dict")
    assert dict_elem is not None
    # Parse key-string pairs
    children = list(dict_elem)
    kv = {}
    for i in range(0, len(children), 2):
        kv[children[i].text] = children[i+1].text
    assert kv["IFCompilerVersion"] == "6M62"
    assert kv["IFFormat"] == "Glulx"
    assert kv["IFOutput"] == "Glulx"

    z8_plist = generate_settings_plist("z8")
    root_z8 = ET.fromstring(z8_plist)
    children_z8 = list(root_z8.find("dict"))
    kv_z8 = {children_z8[i].text: children_z8[i+1].text for i in range(0, len(children_z8), 2)}
    assert kv_z8["IFFormat"] == "Version 8"
    assert kv_z8["IFOutput"] == "Inform 6"












