__version__ = "0.1.0"
"""
uninform: Reverse-engineers Inform 7 packages (.gblorb, .ulx, .z8)
back into editable, canonical Inform 7 source code.
"""

from uninform.blorb import parse_blorb, is_blorb
from uninform.glulx import parse_glulx
from uninform.analyzer import StoryAnalyzer
from uninform.codegen import decompile_to_source
from uninform.package import export_project_bundle
from uninform.audit import (
    audit_story,
    AuditReport,
    MemoryRegion,
    audit_opcode_lifting,
    OpcodeCoverageReport,
    audit_rule_stubs,
    RuleStubAuditReport,
    RuleStubEntry,
)

__all__ = [
    "parse_blorb",
    "is_blorb",
    "parse_glulx",
    "StoryAnalyzer",
    "decompile_to_source",
    "decompile_file",
    "export_project_bundle",
    "audit_story",
    "AuditReport",
    "MemoryRegion",
    "audit_opcode_lifting",
    "OpcodeCoverageReport",
    "audit_rule_stubs",
    "RuleStubAuditReport",
    "RuleStubEntry",
]
