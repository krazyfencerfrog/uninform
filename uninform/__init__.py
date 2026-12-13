"""
uninform: Reverse-engineers Inform 7 packages (.zblorb, .gblorb, .ulx, .z8, .z5, .z3)
back into editable, canonical Inform 7 source code.
"""

__version__ = "0.2.0"

from uninform.blorb import parse_blorb, is_blorb
from uninform.glulx import parse_glulx
from uninform.zcode import parse_zcode
from uninform.analyzer import StoryAnalyzer
from uninform.codegen import decompile_to_source
from uninform.cli import decompile_file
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
    "__version__",
    "parse_blorb",
    "is_blorb",
    "parse_glulx",
    "parse_zcode",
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
