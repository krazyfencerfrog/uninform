"""
Inform 7 Compile-Readiness Static Validator (lint.py).

Audits generated Inform 7 source text (.ni) for syntax, operator, quoting,
and symbol-declaration issues that would block compilation under `ni`:
  - C-style function calls (`fn_xxxx(...)`)
  - Invalid comparison/negation operators (`<=`, `>=`, `not (...)`)
  - Raw Inform 6 parenthesized internal object names (`the (Inform Library)`)
  - Undeclared `phrase_<hex>`, `fn_<hex>`, `rule_<hex>`, `action_N`, or `global_N` references
  - Standalone malformed `;` lines or empty rule blocks
  - File-level unbalanced double quotes
"""

from dataclasses import dataclass, field
import re
from typing import Dict, List


@dataclass
class LintReport:
    story_name: str
    issue_counts: Dict[str, int] = field(default_factory=dict)
    total_issues: int = 0

    @property
    def is_clean(self) -> bool:
        return self.total_issues == 0


def validate_i7_source(source_text: str, story_name: str = "story.ni") -> LintReport:
    """Run static Inform 7 compile-readiness checks on generated source text."""
    lines = source_text.splitlines()
    no_q = re.sub(r'"[^"]*"', '""', source_text)

    # 1. C-style fn_<hex>(...) calls
    c_style_fns = len(re.findall(r"\bfn_[0-9a-f]+\([^)]*\)", no_q))

    # 2. Invalid I7 condition operators (<=, >=, not (...) in if/while)
    bad_ops = len(re.findall(r"(?m)^\s*(?:if|while)\s+.*(?:<=|>=|(?<!is )\bnot \()", no_q))

    # 3. Raw Inform 6 parenthesized internal object names
    raw_i6_objs = len(re.findall(r"\bthe \([A-Za-z0-9_ ]+\)", no_q))

    # 4. Undeclared phrase_<hex>
    phrase_defs = set(re.findall(r"(?m)^To run (phrase_[0-9a-f]+)", no_q))
    phrase_uses = set(re.findall(r"\b(phrase_[0-9a-f]+)\b", no_q))
    undef_phrases = len(phrase_uses - phrase_defs)

    # 5. Undeclared fn_<hex>
    fn_defs = set(re.findall(r"(?m)^To decide which [a-zA-Z0-9_ ]+ is result of (fn_[0-9a-f]+)", no_q))
    fn_uses = set(re.findall(r"\b(fn_[0-9a-f]+)\b", no_q))
    undef_fns = len(fn_uses - fn_defs)

    # 6. Undeclared rule_<hex>
    rule_defs = set(re.findall(r"(?m)^This is the (rule_[0-9a-f]+) rule", no_q))
    rule_uses = set(re.findall(r"\b(rule_[0-9a-f]+)\b", no_q))
    undef_rules = len(rule_uses - rule_defs)

    # 7. Undeclared action_N
    act_defs = {a.lower() for a in re.findall(r"(?m)^(action_\d+) is an action", no_q, re.IGNORECASE)}
    act_uses = {a.lower() for a in re.findall(r"\btry\s+(action_\d+)\b", no_q)}
    undef_actions = len(act_uses - act_defs)

    # 8. Undeclared global_N
    glob_defs = set(re.findall(r"(?m)^(?:The )?(global_\d+) is a ", no_q))
    glob_uses = set(re.findall(r"\b(global_\d+)\b", no_q))
    undef_globals = len(glob_uses - glob_defs)

    # 9. Standalone `;` lines & empty rule blocks
    standalone_semi = sum(1 for l in lines if l.strip() == ";")
    empty_rules = sum(
        1 for i in range(len(lines) - 1)
        if lines[i].rstrip().endswith(":") and not lines[i].startswith("\t") and lines[i + 1].strip() == ""
    )

    # 10. File-level unbalanced quotes & blank lines inside double-quoted strings
    unbalanced_file_quotes = 1 if (source_text.count('"') % 2 != 0) else 0
    blank_lines_in_quotes = sum(
        1 for lit in re.findall(r'"([^"]*)"', source_text) if re.search(r"\n[ \t]*\n", lit)
    )

    counts = {
        "c_style_fns": c_style_fns,
        "bad_i7_ops": bad_ops,
        "raw_i6_objs": raw_i6_objs,
        "undef_phrases": undef_phrases,
        "undef_fns": undef_fns,
        "undef_rules": undef_rules,
        "undef_actions": undef_actions,
        "undef_globals": undef_globals,
        "standalone_semi": standalone_semi,
        "empty_rules": empty_rules,
        "unbalanced_file_quotes": unbalanced_file_quotes,
        "blank_lines_in_quotes": blank_lines_in_quotes,
    }
    return LintReport(story_name=story_name, issue_counts=counts, total_issues=sum(counts.values()))
